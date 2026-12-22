use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{GrayImageBuf, PinholeRadTan, Pose3, se3_exp, skew3, so3_exp};

use crate::global_ba::minimal_gravity_alignment;
use crate::photometric::{MAX_PHOTO_SEMI_PTS, PhotoKeyframe, PhotoLoopDb, PhotoSemiPt};
use crate::place_db::PlaceKeyframe;
use crate::pyramid::PyramidHalfLevels;

#[derive(Debug, Clone, Copy)]
pub struct DirectPhotoAlignResult {
    pub t_curr_from_old: Pose3,
    pub zncc_l2: f64,
    pub zncc_l1: f64,
    pub affine_a: f64,
    pub valid_pts: usize,
    pub span_u: f64,
    pub span_v: f64,
    pub basin_drops: usize,
    pub min_trans_eig: f64,
    pub valid: bool,
}

impl Default for DirectPhotoAlignResult {
    fn default() -> Self {
        Self {
            t_curr_from_old: Pose3::identity(),
            zncc_l2: 0.0,
            zncc_l1: 0.0,
            affine_a: 1.0,
            valid_pts: 0,
            span_u: 0.0,
            span_v: 0.0,
            basin_drops: 0,
            min_trans_eig: 0.0,
            valid: false,
        }
    }
}

/// Runs multi-hypothesis coarse-to-fine (`L2 -> L1`) gravity-locked direct photometric alignment
/// between a stored historical `PhotoKeyframe` and the current image pyramid (`0` heap allocs).
/// Strictly gated by ZNCC, affine gain, sharp 3D photometric basin drop, and Fisher observability.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn align_direct_photometric_loop(
    old_photo: &PhotoKeyframe,
    old_t_wc: &Pose3,
    cur_t_wc: &Pose3,
    g_unit: Vector3<f64>,
    curr_half: &PyramidHalfLevels,
    rect_intr: PinholeRadTan,
    photo_shift_cols: i8,
    relocalize_mode: bool,
) -> DirectPhotoAlignResult {
    let pt_n = usize::from(old_photo.pt_count).min(MAX_PHOTO_SEMI_PTS);
    if pt_n < 36 {
        return DirectPhotoAlignResult::default();
    }
    let old_g_cam = (old_t_wc.rotation_matrix().transpose() * g_unit).normalize();
    let cur_g_cam = (cur_t_wc.rotation_matrix().transpose() * g_unit).normalize();
    let r_align = minimal_gravity_alignment(old_g_cam, cur_g_cam);

    let odom_dist = cur_t_wc.translation_error_m(old_t_wc);
    let t_co_odom = cur_t_wc.inverse().compose(old_t_wc);
    let r_delta = t_co_odom.rotation_matrix() * r_align.transpose();
    let yaw_odom = extract_yaw_around_axis(&r_delta, cur_g_cam);
    let shift_yaw = -f64::from(photo_shift_cols) * 0.095;

    let mut seeds = [Pose3::identity(); 7];
    let mut seed_n = 0_usize;
    let max_seed_dist = if relocalize_mode { 5.5 } else { 3.2 };
    if odom_dist <= max_seed_dist {
        let t0 = t_co_odom.translation();
        for dyaw in [0.0, -0.15, 0.15, -0.30, 0.30] {
            let r = so3_exp(cur_g_cam * (yaw_odom + dyaw)) * r_align;
            if let Ok(p) = Pose3::from_rotation_matrix_and_translation(r, t0) {
                seeds[seed_n] = p;
                seed_n += 1;
            }
        }
        if photo_shift_cols != 0 {
            let r = so3_exp(cur_g_cam * (yaw_odom + shift_yaw)) * r_align;
            if let Ok(p) = Pose3::from_rotation_matrix_and_translation(r, t0) {
                seeds[seed_n] = p;
                seed_n += 1;
            }
        }
    }
    if seed_n < 7 && (relocalize_mode || odom_dist > 1.8) {
        let r = so3_exp(cur_g_cam * shift_yaw) * r_align;
        if let Ok(p) = Pose3::from_rotation_matrix_and_translation(r, Vector3::zeros()) {
            seeds[seed_n] = p;
            seed_n += 1;
        }
    }
    if seed_n == 0 {
        return DirectPhotoAlignResult::default();
    }

    let mut seed_scores = [(-1.0_f64, 0_usize); 7];
    for (i, s) in seeds[..seed_n].iter().enumerate() {
        let (zncc, _, _, cnt, _, _) = eval_photo_level(
            &old_photo.pts[..pt_n],
            s,
            &curr_half.l2,
            rect_intr,
            0.25,
            1.0,
            true,
        );
        seed_scores[i] = if cnt >= 30 { (zncc, i) } else { (-1.0, i) };
    }
    for i in 0..seed_n {
        for j in (i + 1)..seed_n {
            if seed_scores[j].0 > seed_scores[i].0 {
                seed_scores.swap(i, j);
            }
        }
    }

    let mut best_res = DirectPhotoAlignResult::default();
    let max_trials = seed_n.min(2);
    for &(init_zncc, s_idx) in &seed_scores[..max_trials] {
        if init_zncc < 0.35 {
            continue;
        }
        let mut pose = seeds[s_idx];
        let _ = optimize_photo_level(
            &old_photo.pts[..pt_n],
            &mut pose,
            old_g_cam,
            cur_g_cam,
            &curr_half.l2,
            rect_intr,
            0.25,
            1.0,
            true,
            20.0,
            12,
        );
        let _ = optimize_photo_level(
            &old_photo.pts[..pt_n],
            &mut pose,
            old_g_cam,
            cur_g_cam,
            &curr_half.l1,
            rect_intr,
            0.5,
            2.0,
            false,
            16.0,
            8,
        );
        // Sub-pixel L1 final polish (step 1.0 px = 2x tighter local gradient lock)
        let min_eig_l1 = optimize_photo_level(
            &old_photo.pts[..pt_n],
            &mut pose,
            old_g_cam,
            cur_g_cam,
            &curr_half.l1,
            rect_intr,
            0.5,
            2.0,
            false,
            12.0,
            6,
        );

        let (zncc_l2, _, _, cnt_l2, _, _) = eval_photo_level(
            &old_photo.pts[..pt_n],
            &pose,
            &curr_half.l2,
            rect_intr,
            0.25,
            1.0,
            true,
        );
        let (zncc_l1, affine_a, _, cnt_l1, span_u, span_v) = eval_photo_level(
            &old_photo.pts[..pt_n],
            &pose,
            &curr_half.l1,
            rect_intr,
            0.5,
            2.0,
            false,
        );
        if cnt_l2 < 36 || cnt_l1 < 36 || zncc_l2 < 0.84 || zncc_l1 < 0.80 {
            continue;
        }
        if !(0.45..=2.20).contains(&affine_a) || span_u < 85.0 || span_v < 65.0 || min_eig_l1 < 7.5
        {
            continue;
        }
        if (pose.rotation_matrix() * old_g_cam).dot(&cur_g_cam) < 0.985 {
            continue;
        }
        let basin_drops = count_photometric_basin_drops(
            &old_photo.pts[..pt_n],
            &pose,
            cur_g_cam,
            &curr_half.l1,
            rect_intr,
            zncc_l1,
        );
        if basin_drops < 5 {
            continue;
        }
        if zncc_l1 > best_res.zncc_l1 {
            best_res = DirectPhotoAlignResult {
                t_curr_from_old: pose,
                zncc_l2,
                zncc_l1,
                affine_a,
                valid_pts: cnt_l1,
                span_u,
                span_v,
                basin_drops,
                min_trans_eig: min_eig_l1,
                valid: true,
            };
        }
    }

    best_res
}

fn count_photometric_basin_drops(
    pts: &[PhotoSemiPt],
    pose: &Pose3,
    cur_g_cam: Vector3<f64>,
    img_l1: &GrayImageBuf,
    intr: PinholeRadTan,
    base_zncc: f64,
) -> usize {
    let mut drops = 0_usize;
    let trans_offsets = [
        Vector3::new(0.18, 0.0, 0.0),
        Vector3::new(-0.18, 0.0, 0.0),
        Vector3::new(0.0, 0.18, 0.0),
        Vector3::new(0.0, -0.18, 0.0),
        Vector3::new(0.0, 0.0, 0.18),
        Vector3::new(0.0, 0.0, -0.18),
    ];
    for dt in trans_offsets {
        if let Ok(p) = Pose3::from_rotation_matrix_and_translation(
            pose.rotation_matrix(),
            pose.translation() + dt,
        ) {
            let (z, _, _, cnt, _, _) = eval_photo_level(pts, &p, img_l1, intr, 0.5, 2.0, false);
            if cnt < 24 || base_zncc - z >= 0.030 {
                drops += 1;
            }
        }
    }
    for dyaw in [-0.08_f64, 0.08_f64] {
        let r = so3_exp(cur_g_cam * dyaw) * pose.rotation_matrix();
        if let Ok(p) = Pose3::from_rotation_matrix_and_translation(r, pose.translation()) {
            let (z, _, _, cnt, _, _) = eval_photo_level(pts, &p, img_l1, intr, 0.5, 2.0, false);
            if cnt < 24 || base_zncc - z >= 0.030 {
                drops += 1;
            }
        }
    }
    drops
}

#[allow(clippy::too_many_arguments)]
fn optimize_photo_level(
    pts: &[PhotoSemiPt],
    pose: &mut Pose3,
    old_g_cam: Vector3<f64>,
    cur_g_cam: Vector3<f64>,
    img: &GrayImageBuf,
    intr: PinholeRadTan,
    scale: f64,
    patch_step: f64,
    use_l2: bool,
    huber_delta: f64,
    max_iters: usize,
) -> f64 {
    let fx = intr.fx() * scale;
    let fy = intr.fy() * scale;
    let cx = intr.cx() * scale;
    let cy = intr.cy() * scale;
    let w_g = 2.0e5_f64;
    let mut lambda = 1e-2_f64;
    let mut last_min_trans_eig = 0.0_f64;

    for _ in 0..max_iters {
        let (_, a, b, cnt_pts, _, _) =
            eval_photo_level(pts, pose, img, intr, scale, patch_step, use_l2);
        if cnt_pts < 24 {
            break;
        }
        let mut h = SMatrix::<f64, 6, 6>::zeros();
        let mut g = SVector::<f64, 6>::zeros();
        let mut h_tt = Matrix3::<f64>::zeros();
        let mut cost = 0.0_f64;
        let mut valid_samples = 0_usize;

        for pt in pts {
            if pt.valid == 0 {
                continue;
            }
            let p_c = pose.transform_point(Point3::new(
                f64::from(pt.pt_cam[0]),
                f64::from(pt.pt_cam[1]),
                f64::from(pt.pt_cam[2]),
            ));
            if !(0.35..=18.0).contains(&p_c.z) {
                continue;
            }
            let inv_z = 1.0 / p_c.z;
            let inv_z2 = inv_z * inv_z;
            let uc = fx * p_c.x * inv_z + cx;
            let vc = fy * p_c.y * inv_z + cy;
            let patch = if use_l2 { &pt.l2_patch } else { &pt.l1_patch };

            let mut k = 0_usize;
            for dy in [-1_i32, 0, 1] {
                for dx in [-1_i32, 0, 1] {
                    let u = uc + f64::from(dx) * patch_step;
                    let v = vc + f64::from(dy) * patch_step;
                    if let Some((val, gx, gy)) = sample_val_and_grad(img, u, v) {
                        let res = val - (a * f64::from(patch[k]) + b);
                        let abs_r = res.abs();
                        let wt = if abs_r <= huber_delta {
                            cost += 0.5 * res * res;
                            1.0
                        } else {
                            cost += huber_delta * (abs_r - 0.5 * huber_delta);
                            huber_delta / abs_r
                        };
                        let j_t = Vector3::new(
                            gx * fx * inv_z,
                            gy * fy * inv_z,
                            -(gx * fx * p_c.x + gy * fy * p_c.y) * inv_z2,
                        );
                        let j_r = p_c.coords.cross(&j_t);
                        let j = SVector::<f64, 6>::new(j_r.x, j_r.y, j_r.z, j_t.x, j_t.y, j_t.z);
                        h += (j * j.transpose()) * wt;
                        g += j * (wt * res);
                        h_tt += (j_t * j_t.transpose()) * wt;
                        valid_samples += 1;
                    }
                    k += 1;
                }
            }
        }
        if valid_samples < 160 {
            break;
        }
        last_min_trans_eig = sym3_min_eigenvalue(&(h_tt / (valid_samples as f64)));

        let r_old_g = pose.rotation_matrix() * old_g_cam;
        let r_g = r_old_g - cur_g_cam;
        cost += 0.5 * w_g * r_g.norm_squared();
        let j_g = -skew3(r_old_g);
        let h_gg = (j_g.transpose() * j_g) * w_g;
        let g_gg = (j_g.transpose() * r_g) * w_g;
        for r in 0..3 {
            g[r] += g_gg[r];
            for c in 0..3 {
                h[(r, c)] += h_gg[(r, c)];
            }
        }

        let mut h_damp = h;
        for d in 0..6 {
            h_damp[(d, d)] += lambda * (1.0 + h[(d, d)].abs()) + 1e-4;
        }
        let Some(chol) = h_damp.cholesky() else {
            lambda = (lambda * 10.0).min(1e6);
            continue;
        };
        let step = -chol.solve(&g);
        if !step.iter().all(|v| v.is_finite()) {
            lambda = (lambda * 10.0).min(1e6);
            continue;
        }
        let xi = [step[0], step[1], step[2], step[3], step[4], step[5]];
        let cand = se3_exp(&xi).compose(pose);
        let cand_cost = eval_photo_cost(
            pts,
            &cand,
            old_g_cam,
            cur_g_cam,
            img,
            intr,
            scale,
            patch_step,
            use_l2,
            a,
            b,
            huber_delta,
            w_g,
        );
        if cand_cost < cost {
            *pose = cand;
            lambda = (lambda * 0.35).max(1e-5);
            if step.norm_squared() < 1e-9 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    last_min_trans_eig
}

#[allow(clippy::too_many_arguments)]
fn eval_photo_cost(
    pts: &[PhotoSemiPt],
    pose: &Pose3,
    old_g_cam: Vector3<f64>,
    cur_g_cam: Vector3<f64>,
    img: &GrayImageBuf,
    intr: PinholeRadTan,
    scale: f64,
    patch_step: f64,
    use_l2: bool,
    a: f64,
    b: f64,
    huber_delta: f64,
    w_g: f64,
) -> f64 {
    let fx = intr.fx() * scale;
    let fy = intr.fy() * scale;
    let cx = intr.cx() * scale;
    let cy = intr.cy() * scale;
    let mut cost = 0.0_f64;
    let mut samples = 0_usize;

    for pt in pts {
        if pt.valid == 0 {
            continue;
        }
        let p_c = pose.transform_point(Point3::new(
            f64::from(pt.pt_cam[0]),
            f64::from(pt.pt_cam[1]),
            f64::from(pt.pt_cam[2]),
        ));
        if !(0.35..=18.0).contains(&p_c.z) {
            continue;
        }
        let inv_z = 1.0 / p_c.z;
        let uc = fx * p_c.x * inv_z + cx;
        let vc = fy * p_c.y * inv_z + cy;
        let patch = if use_l2 { &pt.l2_patch } else { &pt.l1_patch };
        let mut k = 0_usize;
        for dy in [-1_i32, 0, 1] {
            for dx in [-1_i32, 0, 1] {
                if let Some(val) = sample_bilinear(
                    img,
                    uc + f64::from(dx) * patch_step,
                    vc + f64::from(dy) * patch_step,
                ) {
                    let abs_r = (val - (a * f64::from(patch[k]) + b)).abs();
                    cost += if abs_r <= huber_delta {
                        0.5 * abs_r * abs_r
                    } else {
                        huber_delta * (abs_r - 0.5 * huber_delta)
                    };
                    samples += 1;
                }
                k += 1;
            }
        }
    }
    if samples < 160 {
        return f64::INFINITY;
    }
    let r_g = pose.rotation_matrix() * old_g_cam - cur_g_cam;
    cost + 0.5 * w_g * r_g.norm_squared()
}

fn eval_photo_level(
    pts: &[PhotoSemiPt],
    pose: &Pose3,
    img: &GrayImageBuf,
    intr: PinholeRadTan,
    scale: f64,
    patch_step: f64,
    use_l2: bool,
) -> (f64, f64, f64, usize, f64, f64) {
    let fx = intr.fx() * scale;
    let fy = intr.fy() * scale;
    let cx = intr.cx() * scale;
    let cy = intr.cy() * scale;
    let inv_s = 1.0 / scale;

    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_yy = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let mut n = 0_usize;
    let mut valid_pts = 0_usize;
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    for pt in pts {
        if pt.valid == 0 {
            continue;
        }
        let p_c = pose.transform_point(Point3::new(
            f64::from(pt.pt_cam[0]),
            f64::from(pt.pt_cam[1]),
            f64::from(pt.pt_cam[2]),
        ));
        if !(0.35..=18.0).contains(&p_c.z) {
            continue;
        }
        let inv_z = 1.0 / p_c.z;
        let uc = fx * p_c.x * inv_z + cx;
        let vc = fy * p_c.y * inv_z + cy;
        let patch = if use_l2 { &pt.l2_patch } else { &pt.l1_patch };
        let mut pt_ok = 0_usize;
        let mut k = 0_usize;
        for dy in [-1_i32, 0, 1] {
            for dx in [-1_i32, 0, 1] {
                if let Some(y) = sample_bilinear(
                    img,
                    uc + f64::from(dx) * patch_step,
                    vc + f64::from(dy) * patch_step,
                ) {
                    let x = f64::from(patch[k]);
                    sum_x += x;
                    sum_y += y;
                    sum_xx += x * x;
                    sum_yy += y * y;
                    sum_xy += x * y;
                    n += 1;
                    pt_ok += 1;
                }
                k += 1;
            }
        }
        if pt_ok == 9 {
            valid_pts += 1;
            let u0 = uc * inv_s;
            let v0 = vc * inv_s;
            min_u = min_u.min(u0);
            max_u = max_u.max(u0);
            min_v = min_v.min(v0);
            max_v = max_v.max(v0);
        }
    }
    if n < 120 || valid_pts < 20 {
        return (-1.0, 1.0, 0.0, valid_pts, 0.0, 0.0);
    }
    let nf = n as f64;
    let mx = sum_x / nf;
    let my = sum_y / nf;
    let vx = (sum_xx - nf * mx * mx).max(0.0);
    let vy = (sum_yy - nf * my * my).max(0.0);
    let cov = sum_xy - nf * mx * my;
    if vx < 1e-3 || vy < 1e-3 {
        return (-1.0, 1.0, 0.0, valid_pts, 0.0, 0.0);
    }
    let zncc = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
    let a = (cov / vx).clamp(0.40, 2.50);
    let b = my - a * mx;
    (
        zncc,
        a,
        b,
        valid_pts,
        (max_u - min_u).max(0.0),
        (max_v - min_v).max(0.0),
    )
}

#[inline]
fn extract_yaw_around_axis(r_delta: &Matrix3<f64>, axis_unit: Vector3<f64>) -> f64 {
    let ref_v = if axis_unit.x.abs() < 0.8 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let e = axis_unit.cross(&ref_v).normalize();
    let re = r_delta * e;
    axis_unit.cross(&e).dot(&re).atan2(e.dot(&re))
}

#[inline]
pub(crate) fn sample_bilinear(img: &GrayImageBuf, u: f64, v: f64) -> Option<f64> {
    let w = img.width();
    let h = img.height();
    if u < 1.0 || v < 1.0 || u >= (w as f64 - 2.0) || v >= (h as f64 - 2.0) {
        return None;
    }
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let fx = u - (x0 as f64);
    let fy = v - (y0 as f64);
    let px = img.as_slice();
    let r0 = y0 * w + x0;
    let r1 = (y0 + 1) * w + x0;
    let v00 = f64::from(px[r0]);
    let v10 = f64::from(px[r0 + 1]);
    let v01 = f64::from(px[r1]);
    let v11 = f64::from(px[r1 + 1]);
    Some((v00 + fx * (v10 - v00)) + fy * ((v01 + fx * (v11 - v01)) - (v00 + fx * (v10 - v00))))
}

#[inline]
pub(crate) fn sample_grad(img: &GrayImageBuf, u: f64, v: f64) -> Option<(f64, f64)> {
    let xm = sample_bilinear(img, u - 1.0, v)?;
    let xp = sample_bilinear(img, u + 1.0, v)?;
    let ym = sample_bilinear(img, u, v - 1.0)?;
    let yp = sample_bilinear(img, u, v + 1.0)?;
    Some((0.5 * (xp - xm), 0.5 * (yp - ym)))
}

#[inline]
fn sample_val_and_grad(img: &GrayImageBuf, u: f64, v: f64) -> Option<(f64, f64, f64)> {
    let val = sample_bilinear(img, u, v)?;
    let (gx, gy) = sample_grad(img, u, v)?;
    Some((val, gx, gy))
}

pub(crate) fn sample_patch_3x3(img: &GrayImageBuf, uc: f64, vc: f64, step: f64) -> Option<[u8; 9]> {
    let mut out = [0_u8; 9];
    let mut k = 0_usize;
    for dy in [-1_i32, 0, 1] {
        for dx in [-1_i32, 0, 1] {
            let val = sample_bilinear(img, uc + f64::from(dx) * step, vc + f64::from(dy) * step)?;
            out[k] = val.round().clamp(0.0, 255.0) as u8;
            k += 1;
        }
    }
    Some(out)
}

/// Exact deterministic symmetric 3x3 minimum eigenvalue via cyclic Jacobi rotations (`0` allocs).
#[must_use]
pub fn sym3_min_eigenvalue(m: &Matrix3<f64>) -> f64 {
    let mut a = [
        [
            m[(0, 0)],
            0.5 * (m[(0, 1)] + m[(1, 0)]),
            0.5 * (m[(0, 2)] + m[(2, 0)]),
        ],
        [
            0.5 * (m[(0, 1)] + m[(1, 0)]),
            m[(1, 1)],
            0.5 * (m[(1, 2)] + m[(2, 1)]),
        ],
        [
            0.5 * (m[(0, 2)] + m[(2, 0)]),
            0.5 * (m[(1, 2)] + m[(2, 1)]),
            m[(2, 2)],
        ],
    ];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-12 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
        }
    }
    a[0][0].min(a[1][1]).min(a[2][2])
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_direct_photo_candidates(
    photo_loop_db: &mut PhotoLoopDb,
    photo_thumb_db: &crate::photometric::PhotometricPlaceDb,
    keyframes: &[PlaceKeyframe],
    cur_pg_idx: usize,
    min_gap: usize,
    cur_t_wc: &Pose3,
    g_unit: Vector3<f64>,
    left_l0: &GrayImageBuf,
    curr_half: &PyramidHalfLevels,
    rect_intr: PinholeRadTan,
    relocalize_mode: bool,
) -> Option<(usize, usize, u64, Pose3, Pose3, DirectPhotoAlignResult)> {
    photo_loop_db.diag_funnel[0] += 1;
    let mut cand_kfs = [usize::MAX; 6];
    let mut cand_shifts = [0_i8; 6];
    let min_zncc = if relocalize_mode { 0.56 } else { 0.62 };
    let mut n = photo_thumb_db.query_top_candidates_with_shift(
        left_l0,
        cur_pg_idx,
        min_gap,
        min_zncc,
        &[],
        &mut cand_kfs[..4],
        &mut cand_shifts[..4],
    );
    let max_d = if relocalize_mode { 3.5 } else { 2.0 };
    let mut best_d = [f64::INFINITY; 2];
    let mut best_sp = [usize::MAX; 2];
    for (i, old) in keyframes.iter().enumerate() {
        if cur_pg_idx < usize::from(old.pg_node_idx) + min_gap || cand_kfs[..n].contains(&i) {
            continue;
        }
        let d = cur_t_wc.translation_error_m(&old.t_wc);
        if d > max_d {
            continue;
        }
        let vc = cur_t_wc
            .rotation_matrix()
            .column(2)
            .dot(&old.t_wc.rotation_matrix().column(2));
        if vc < 0.65 {
            continue;
        }
        if d < best_d[0] {
            best_d[1] = best_d[0];
            best_sp[1] = best_sp[0];
            best_d[0] = d;
            best_sp[0] = i;
        } else if d < best_d[1] {
            best_d[1] = d;
            best_sp[1] = i;
        }
    }
    for sp in best_sp {
        if sp != usize::MAX && n < 6 {
            cand_kfs[n] = sp;
            cand_shifts[n] = 0;
            n += 1;
        }
    }
    let (max_t, max_r) = if relocalize_mode {
        (2.8, 0.55)
    } else {
        (2.2, 0.45)
    };
    for i in 0..n {
        photo_loop_db.diag_funnel[1] += 1;
        let kf_idx = cand_kfs[i];
        let Some(old_photo) = photo_loop_db.keyframe(kf_idx) else {
            continue;
        };
        let old_kf = &keyframes[kf_idx];
        let res = align_direct_photometric_loop(
            old_photo,
            &old_kf.t_wc,
            cur_t_wc,
            g_unit,
            curr_half,
            rect_intr,
            cand_shifts[i],
            relocalize_mode,
        );
        photo_loop_db.diag_funnel[2] += 1;
        if !res.valid {
            continue;
        }
        let t_old_from_curr = res.t_curr_from_old.inverse();
        let implied_t_wc = old_kf.t_wc.compose(&t_old_from_curr);
        if cur_t_wc.translation_error_m(&implied_t_wc) > max_t
            || cur_t_wc.rotation_error_rad(&implied_t_wc) > max_r
        {
            continue;
        }
        photo_loop_db.diag_funnel[3] += 1;
        return Some((
            kf_idx,
            usize::from(old_kf.pg_node_idx),
            old_kf.kf_id,
            t_old_from_curr,
            implied_t_wc,
            res,
        ));
    }
    None
}
