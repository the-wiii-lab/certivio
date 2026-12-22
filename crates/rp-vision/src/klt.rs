use nalgebra::{Matrix3, Point3, Vector3};
use rp_domain::{
    BoundedVec, DeterministicRng, FrameId, GrayImageBuf, Keypoint, MAX_RANSAC_ITERATIONS,
    PinholeRadTan, Point3d, Pose3,
};

use crate::scratch::VisionScratch;

#[derive(Debug, Clone, Copy)]
pub struct KltConfig {
    pub patch_radius: isize,
    pub max_iterations: usize,
    pub fb_max_error_px: f32,
    pub min_eigenvalue: f32,
}

impl Default for KltConfig {
    fn default() -> Self {
        Self {
            patch_radius: 4,
            max_iterations: 6,
            fb_max_error_px: 1.35,
            min_eigenvalue: 10.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StereoConfig {
    pub patch_radius: isize,
    pub min_disparity_px: usize,
    pub max_disparity_px: usize,
    pub max_sad_per_pixel: u32,
    pub min_depth_m: f64,
    pub max_depth_m: f64,
    pub epipolar_dy_px: isize,
    pub epipolar_warp: crate::epipolar_manifold::EpipolarWarpModel,
}

impl Default for StereoConfig {
    fn default() -> Self {
        Self {
            patch_radius: 3,
            min_disparity_px: 2,
            max_disparity_px: 112,
            max_sad_per_pixel: 32,
            min_depth_m: 0.35,
            max_depth_m: 25.0,
            epipolar_dy_px: 0,
            epipolar_warp: crate::epipolar_manifold::EpipolarWarpModel::identity(),
        }
    }
}

pub fn track_klt_forward_backward(cfg: KltConfig, scratch: &mut VisionScratch) -> usize {
    let w = scratch.prev_undistorted.width();
    let h = scratch.prev_undistorted.height();
    let prev_px = scratch.prev_undistorted.as_slice();
    let curr_px = scratch.undistorted.as_slice();
    let prev_kps = scratch.prev_keypoints.as_slice();

    scratch.klt_tracked_curr.clear();
    let mut valid_count = 0_usize;

    for (idx, &kp) in prev_kps.iter().enumerate() {
        let mut tracked = kp;
        let mut ok = false;
        if let Some((nx, ny)) = lk_track_single(prev_px, curr_px, w, h, kp.x, kp.y, cfg)
            && let Some((bx, by)) = lk_track_single(curr_px, prev_px, w, h, nx, ny, cfg)
        {
            let dx = bx - kp.x;
            let dy = by - kp.y;
            if (dx * dx + dy * dy) <= cfg.fb_max_error_px * cfg.fb_max_error_px {
                tracked = Keypoint {
                    x: nx,
                    y: ny,
                    response: kp.response,
                };
                ok = true;
                valid_count += 1;
            }
        }
        if scratch.klt_tracked_curr.push(tracked).is_ok() {
            scratch.klt_valid_mask[idx] = u8::from(ok);
        }
    }
    valid_count
}

pub fn triangulate_stereo_keypoints(
    left: &GrayImageBuf,
    right: &GrayImageBuf,
    keypoints: &[Keypoint],
    rect_intrinsics: PinholeRadTan,
    baseline_m: f64,
    cfg: StereoConfig,
    out_cloud: &mut BoundedVec<Point3d>,
) -> usize {
    out_cloud.clear();
    let w = left.width();
    let h = left.height();
    if right.width() != w || right.height() != h {
        return 0;
    }
    let lpx = left.as_slice();
    let rpx = right.as_slice();
    let rad = cfg.patch_radius;
    let patch_side = (2 * rad + 1) as u32;
    let max_sad = cfg.max_sad_per_pixel * patch_side * patch_side;
    let f_b = rect_intrinsics.fx() * baseline_m;

    for &kp in keypoints {
        let x = kp.x.round() as isize;
        let y = kp.y.round() as isize;
        if y < rad + 1 || y >= (h as isize - rad - 1) || x < rad + (cfg.min_disparity_px as isize) {
            continue;
        }
        if x >= (w as isize - rad - 1) {
            continue;
        }
        let max_d = cfg.max_disparity_px.min((x - rad - 1).max(0) as usize);
        if max_d < cfg.min_disparity_px {
            continue;
        }

        let mut best_d = 0_usize;
        let mut best_sad = u32::MAX;
        let mut second_sad = u32::MAX;
        let mut sad_prev_d = u32::MAX;
        let mut sad_next_d = u32::MAX;

        for d in cfg.min_disparity_px..=max_d {
            let rx = x - (d as isize);
            let sad = patch_sad(lpx, rpx, w, x, rx, y, rad);
            if sad < best_sad {
                second_sad = best_sad;
                best_sad = sad;
                best_d = d;
            } else if sad < second_sad {
                second_sad = sad;
            }
        }

        if best_sad > max_sad || best_d == 0 {
            continue;
        }
        if best_sad * 10 > second_sad * 9 {
            continue;
        }

        if best_d > cfg.min_disparity_px {
            sad_prev_d = patch_sad(lpx, rpx, w, x, x - (best_d as isize) + 1, y, rad);
        }
        if best_d < max_d {
            sad_next_d = patch_sad(lpx, rpx, w, x, x - (best_d as isize) - 1, y, rad);
        }

        let mut disp = best_d as f64;
        if sad_prev_d != u32::MAX && sad_next_d != u32::MAX {
            let c1 = f64::from(sad_prev_d);
            let c2 = f64::from(best_sad);
            let c3 = f64::from(sad_next_d);
            let denom = 2.0 * (c1 - 2.0 * c2 + c3);
            if denom.abs() > 1e-6 {
                let delta = ((c1 - c3) / denom).clamp(-0.5, 0.5);
                disp += delta;
            }
        }

        if disp < 1.0 {
            continue;
        }
        let z = f_b / disp;
        if z < cfg.min_depth_m || z > cfg.max_depth_m {
            continue;
        }
        let px = (f64::from(kp.x) - rect_intrinsics.cx()) * z / rect_intrinsics.fx();
        let py = (f64::from(kp.y) - rect_intrinsics.cy()) * z / rect_intrinsics.fy();
        let _ = out_cloud.push(Point3d::new(px, py, z));
    }
    out_cloud.len()
}

#[derive(Debug, Clone, Copy)]
pub struct StereoKltRequest<'a> {
    pub left_prev: &'a GrayImageBuf,
    pub right_prev: &'a GrayImageBuf,
    pub left_curr: &'a GrayImageBuf,
    pub right_curr: &'a GrayImageBuf,
    pub prev_kps: &'a [Keypoint],
    pub curr_kps: &'a [Keypoint],
    pub valid_mask: &'a [u8],
    pub rect_intrinsics: PinholeRadTan,
    pub baseline_m: f64,
    pub stereo_cfg: StereoConfig,
    pub frame_id: FrameId,
    pub run_seed: u64,
}

#[must_use]
pub fn estimate_stereo_klt_pose(req: &StereoKltRequest<'_>) -> Option<(Pose3, usize)> {
    let left_prev = req.left_prev;
    let right_prev = req.right_prev;
    let left_curr = req.left_curr;
    let right_curr = req.right_curr;
    let prev_kps = req.prev_kps;
    let curr_kps = req.curr_kps;
    let valid_mask = req.valid_mask;
    let rect_intrinsics = req.rect_intrinsics;
    let baseline_m = req.baseline_m;
    let stereo_cfg = req.stereo_cfg;
    let frame_id = req.frame_id;
    let run_seed = req.run_seed;
    let mut pairs_prev = [Point3::<f64>::origin(); 256];
    let mut pairs_curr = [Point3::<f64>::origin(); 256];
    let mut pair_count = 0_usize;

    let w = left_prev.width();
    let h = left_prev.height();
    let rad = stereo_cfg.patch_radius;
    let patch_side = (2 * rad + 1) as u32;
    let max_sad = stereo_cfg.max_sad_per_pixel * patch_side * patch_side;
    let f_b = rect_intrinsics.fx() * baseline_m;

    for i in 0..prev_kps.len().min(curr_kps.len()).min(valid_mask.len()) {
        if valid_mask[i] == 0 || pair_count >= 256 {
            continue;
        }
        let Some(p1) = stereo_point_single(
            left_prev.as_slice(),
            right_prev.as_slice(),
            w,
            h,
            prev_kps[i],
            rect_intrinsics,
            f_b,
            stereo_cfg,
            max_sad,
        ) else {
            continue;
        };
        let Some(p2) = stereo_point_single(
            left_curr.as_slice(),
            right_curr.as_slice(),
            w,
            h,
            curr_kps[i],
            rect_intrinsics,
            f_b,
            stereo_cfg,
            max_sad,
        ) else {
            continue;
        };
        pairs_prev[pair_count] = p1;
        pairs_curr[pair_count] = p2;
        pair_count += 1;
    }

    if pair_count < 6 {
        return None;
    }

    let mut rng = DeterministicRng::from_seed(run_seed ^ 0x573E_0123, frame_id);
    let mut best_inliers = 0_usize;
    let mut best_pose = Pose3::identity();
    let mut best_mask = [0_u8; 256];

    for _ in 0..MAX_RANSAC_ITERATIONS.min(96) {
        let i0 = rng.gen_range_usize(pair_count);
        let i1 = rng.gen_range_usize(pair_count);
        let i2 = rng.gen_range_usize(pair_count);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let s_curr = [pairs_curr[i0], pairs_curr[i1], pairs_curr[i2]];
        let s_prev = [pairs_prev[i0], pairs_prev[i1], pairs_prev[i2]];
        let Some(cand) = kabsch_3pt(&s_curr, &s_prev) else {
            continue;
        };

        let mut inliers = 0_usize;
        let mut mask = [0_u8; 256];
        for j in 0..pair_count {
            let pred = cand.transform_point(pairs_curr[j]);
            let err_sq = (pred - pairs_prev[j]).norm_squared();
            if err_sq < 0.08 * 0.08 {
                mask[j] = 1;
                inliers += 1;
            }
        }
        if inliers > best_inliers {
            best_inliers = inliers;
            best_pose = cand;
            best_mask[..pair_count].copy_from_slice(&mask[..pair_count]);
        }
    }

    if best_inliers < 6 {
        return None;
    }

    // 3-step IRLS Geman-McClure refinement on all RANSAC inliers
    let mut refined = kabsch_masked(
        &pairs_curr[..pair_count],
        &pairs_prev[..pair_count],
        &best_mask[..pair_count],
    )
    .unwrap_or(best_pose);

    let kappa_sq = 0.05 * 0.05;
    for _ in 0..3 {
        if let Some(next_pose) = kabsch_weighted(
            &pairs_curr[..pair_count],
            &pairs_prev[..pair_count],
            &refined,
            kappa_sq,
        ) {
            refined = next_pose;
        }
    }

    Some((refined, best_inliers))
}

fn kabsch_weighted(
    src: &[Point3<f64>],
    dst: &[Point3<f64>],
    current: &Pose3,
    kappa_sq: f64,
) -> Option<Pose3> {
    let mut w_sum = 0.0_f64;
    let mut ms = Vector3::<f64>::zeros();
    let mut md = Vector3::<f64>::zeros();
    let mut weights = [0.0_f64; 256];
    let n = src.len().min(256);

    for i in 0..n {
        let err_sq = (current.transform_point(src[i]) - dst[i]).norm_squared();
        if err_sq > 0.12 * 0.12 {
            continue;
        }
        let d = kappa_sq + err_sq;
        let w = (kappa_sq * kappa_sq) / (d * d);
        weights[i] = w;
        ms += src[i].coords * w;
        md += dst[i].coords * w;
        w_sum += w;
    }
    if w_sum < 1e-9 {
        return None;
    }
    ms /= w_sum;
    md /= w_sum;

    let mut cov = Matrix3::<f64>::zeros();
    for i in 0..n {
        let w = weights[i];
        if w > 0.0 {
            cov += ((dst[i].coords - md) * (src[i].coords - ms).transpose()) * w;
        }
    }
    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let mut d = Matrix3::<f64>::identity();
    if (u * v_t).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let rot = u * d * v_t;
    let trans = md - rot * ms;
    Pose3::from_rotation_matrix_and_translation(rot, trans).ok()
}

#[allow(clippy::too_many_arguments)]
fn stereo_point_single(
    lpx: &[u8],
    rpx: &[u8],
    w: usize,
    h: usize,
    kp: Keypoint,
    rect_intrinsics: PinholeRadTan,
    f_b: f64,
    cfg: StereoConfig,
    max_sad: u32,
) -> Option<Point3<f64>> {
    let rad = cfg.patch_radius;
    let x = kp.x.round() as isize;
    let y = kp.y.round() as isize;
    if y < rad + 1
        || y >= (h as isize - rad - 1)
        || x < rad + (cfg.min_disparity_px as isize)
        || x >= (w as isize - rad - 1)
    {
        return None;
    }
    let max_d = cfg.max_disparity_px.min((x - rad - 1).max(0) as usize);
    if max_d < cfg.min_disparity_px {
        return None;
    }

    let mut best_d = 0_usize;
    let mut best_sad = u32::MAX;
    let mut second_sad = u32::MAX;
    for d in cfg.min_disparity_px..=max_d {
        let sad = patch_sad(lpx, rpx, w, x, x - (d as isize), y, rad);
        if sad < best_sad {
            second_sad = best_sad;
            best_sad = sad;
            best_d = d;
        } else if sad < second_sad {
            second_sad = sad;
        }
    }
    if best_sad > max_sad || best_d == 0 || best_sad * 10 > second_sad * 9 {
        return None;
    }

    let mut disp = best_d as f64;
    if best_d > cfg.min_disparity_px && best_d < max_d {
        let c1 = f64::from(patch_sad(lpx, rpx, w, x, x - (best_d as isize) + 1, y, rad));
        let c2 = f64::from(best_sad);
        let c3 = f64::from(patch_sad(lpx, rpx, w, x, x - (best_d as isize) - 1, y, rad));
        let denom = 2.0 * (c1 - 2.0 * c2 + c3);
        if denom.abs() > 1e-6 {
            disp += ((c1 - c3) / denom).clamp(-0.5, 0.5);
        }
    }
    let z = f_b / disp;
    if z < cfg.min_depth_m || z > cfg.max_depth_m {
        return None;
    }
    let px = (f64::from(kp.x) - rect_intrinsics.cx()) * z / rect_intrinsics.fx();
    let py = (f64::from(kp.y) - rect_intrinsics.cy()) * z / rect_intrinsics.fy();
    Some(Point3::new(px, py, z))
}

fn kabsch_3pt(src: &[Point3<f64>; 3], dst: &[Point3<f64>; 3]) -> Option<Pose3> {
    let mask = [1_u8; 3];
    kabsch_masked(src, dst, &mask)
}

fn kabsch_masked(src: &[Point3<f64>], dst: &[Point3<f64>], mask: &[u8]) -> Option<Pose3> {
    let mut n = 0.0_f64;
    let mut ms = Vector3::<f64>::zeros();
    let mut md = Vector3::<f64>::zeros();
    for i in 0..src.len() {
        if mask[i] == 0 {
            continue;
        }
        ms += src[i].coords;
        md += dst[i].coords;
        n += 1.0;
    }
    if n < 3.0 {
        return None;
    }
    ms /= n;
    md /= n;

    let mut cov = Matrix3::<f64>::zeros();
    for i in 0..src.len() {
        if mask[i] == 0 {
            continue;
        }
        cov += (dst[i].coords - md) * (src[i].coords - ms).transpose();
    }
    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let mut d = Matrix3::<f64>::identity();
    if (u * v_t).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let rot = u * d * v_t;
    let trans = md - rot * ms;
    Pose3::from_rotation_matrix_and_translation(rot, trans).ok()
}

#[inline]
fn patch_sad(lpx: &[u8], rpx: &[u8], w: usize, lx: isize, rx: isize, y: isize, rad: isize) -> u32 {
    let mut sum_l = 0_i32;
    let mut sum_r = 0_i32;
    let count = ((2 * rad + 1) * (2 * rad + 1)) as i32;
    for dy in -rad..=rad {
        let row = ((y + dy) as usize) * w;
        for dx in -rad..=rad {
            sum_l += i32::from(lpx[row + ((lx + dx) as usize)]);
            sum_r += i32::from(rpx[row + ((rx + dx) as usize)]);
        }
    }
    let bias = (sum_l - sum_r) / count;
    let mut sad = 0_u32;
    for dy in -rad..=rad {
        let row = ((y + dy) as usize) * w;
        for dx in -rad..=rad {
            let lv = i32::from(lpx[row + ((lx + dx) as usize)]);
            let rv = i32::from(rpx[row + ((rx + dx) as usize)]) + bias;
            sad += lv.abs_diff(rv);
        }
    }
    sad
}

#[inline]
fn sample_bilinear(img: &[u8], w: usize, h: usize, x: f32, y: f32) -> Option<f32> {
    if x < 0.0 || y < 0.0 || x >= ((w - 1) as f32) || y >= ((h - 1) as f32) {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - (x0 as f32);
    let fy = y - (y0 as f32);
    let idx = y0 * w + x0;
    let p00 = f32::from(img[idx]);
    let p10 = f32::from(img[idx + 1]);
    let p01 = f32::from(img[idx + w]);
    let p11 = f32::from(img[idx + w + 1]);
    let top = p00 + fx * (p10 - p00);
    let bot = p01 + fx * (p11 - p01);
    Some(top + fy * (bot - top))
}

fn lk_track_single(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    cfg: KltConfig,
) -> Option<(f32, f32)> {
    let rad = cfg.patch_radius;
    let margin = (rad + 2) as f32;
    if x0 < margin || y0 < margin || x0 >= (w as f32 - margin) || y0 >= (h as f32 - margin) {
        return None;
    }

    let mut gxx = 0.0_f32;
    let mut gxy = 0.0_f32;
    let mut gyy = 0.0_f32;
    let mut patch_t = [0.0_f32; 81];
    let mut patch_gx = [0.0_f32; 81];
    let mut patch_gy = [0.0_f32; 81];
    let mut k = 0_usize;

    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let px = x0 + (dx as f32);
            let py = y0 + (dy as f32);
            let t = sample_bilinear(prev, w, h, px, py)?;
            let ix = 0.5
                * (sample_bilinear(prev, w, h, px + 1.0, py)?
                    - sample_bilinear(prev, w, h, px - 1.0, py)?);
            let iy = 0.5
                * (sample_bilinear(prev, w, h, px, py + 1.0)?
                    - sample_bilinear(prev, w, h, px, py - 1.0)?);
            patch_t[k] = t;
            patch_gx[k] = ix;
            patch_gy[k] = iy;
            gxx += ix * ix;
            gxy += ix * iy;
            gyy += iy * iy;
            k += 1;
        }
    }

    let det = gxx * gyy - gxy * gxy;
    let trace = gxx + gyy;
    let disc = (trace * trace - 4.0 * det).max(0.0).sqrt();
    let min_eig = 0.5 * (trace - disc);
    if det.abs() < 1e-4 || min_eig < cfg.min_eigenvalue {
        return None;
    }
    let inv_det = 1.0 / det;

    let mut ux = 0.0_f32;
    let mut uy = 0.0_f32;
    for _ in 0..cfg.max_iterations {
        let mut bx = 0.0_f32;
        let mut by = 0.0_f32;
        let mut p_idx = 0_usize;
        for dy in -rad..=rad {
            for dx in -rad..=rad {
                let cx = x0 + ux + (dx as f32);
                let cy = y0 + uy + (dy as f32);
                let ic = sample_bilinear(curr, w, h, cx, cy)?;
                let diff = patch_t[p_idx] - ic;
                bx += diff * patch_gx[p_idx];
                by += diff * patch_gy[p_idx];
                p_idx += 1;
            }
        }
        let step_x = inv_det * (gyy * bx - gxy * by);
        let step_y = inv_det * (-gxy * bx + gxx * by);
        ux += step_x;
        uy += step_y;
        if step_x * step_x + step_y * step_y < 1e-4 {
            break;
        }
        if ux.abs() > 45.0 || uy.abs() > 45.0 {
            return None;
        }
    }

    let nx = x0 + ux;
    let ny = y0 + uy;
    if nx < margin || ny < margin || nx >= (w as f32 - margin) || ny >= (h as f32 - margin) {
        return None;
    }
    Some((nx, ny))
}
