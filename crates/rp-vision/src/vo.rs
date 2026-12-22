use nalgebra::{Matrix3, SMatrix, Vector3};
use rp_domain::{DeterministicRng, FrameId, MAX_RANSAC_ITERATIONS, PinholeRadTan, Pose3};

use crate::scratch::VisionScratch;

#[derive(Debug, Clone, Copy)]
pub struct VoConfig {
    pub ransac_iterations: usize,
    pub sampson_threshold_norm: f64,
    pub min_inliers: usize,
    pub run_seed: u64,
}

impl Default for VoConfig {
    fn default() -> Self {
        Self {
            ransac_iterations: 128,
            sampson_threshold_norm: 2.5e-5,
            min_inliers: 12,
            run_seed: 0x524F_424F_5045_5243,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoStepResult {
    pub delta_pose: Pose3,
    pub inlier_count: usize,
    pub valid: bool,
}

pub fn estimate_relative_pose(
    intrinsics: PinholeRadTan,
    frame_id: FrameId,
    cfg: VoConfig,
    metric_scale: f64,
    scratch: &mut VisionScratch,
) -> VoStepResult {
    scratch.norm_prev.clear();
    scratch.norm_curr.clear();

    let prev_kps = scratch.prev_keypoints.as_slice();
    let curr_kps = scratch.curr_keypoints.as_slice();

    for m in scratch.matches.as_slice() {
        let kp1 = prev_kps[usize::from(m.prev_idx)];
        let kp2 = curr_kps[usize::from(m.curr_idx)];
        let (x1, y1) = intrinsics.unproject_pinhole(f64::from(kp1.x), f64::from(kp1.y));
        let (x2, y2) = intrinsics.unproject_pinhole(f64::from(kp2.x), f64::from(kp2.y));
        if scratch.norm_prev.push([x1, y1]).is_ok() {
            let _ = scratch.norm_curr.push([x2, y2]);
        }
    }

    let n = scratch.norm_prev.len();
    if n < 8 || n < cfg.min_inliers {
        return VoStepResult {
            delta_pose: Pose3::identity(),
            inlier_count: 0,
            valid: false,
        };
    }

    let mut rng = DeterministicRng::from_seed(cfg.run_seed, frame_id);
    let max_iterations = cfg.ransac_iterations.min(MAX_RANSAC_ITERATIONS);
    let mut adaptive_limit = max_iterations;
    let min_adaptive_iters = 20_usize.min(max_iterations);

    let mut best_inliers = 0_usize;
    let mut best_essential = Matrix3::<f64>::zeros();
    scratch.best_inlier_mask[..n].fill(0);

    let pts1 = scratch.norm_prev.as_slice();
    let pts2 = scratch.norm_curr.as_slice();

    let mut iter = 0_usize;
    while iter < adaptive_limit {
        iter += 1;
        let mut sample = [0_usize; 8];
        let mut chosen = 0_usize;
        let mut guard = 0_usize;
        while chosen < 8 && guard < 128 {
            guard += 1;
            let cand = rng.gen_range_usize(n);
            if !sample[..chosen].contains(&cand) {
                sample[chosen] = cand;
                chosen += 1;
            }
        }
        if chosen < 8 {
            continue;
        }

        let mut s1 = [[0.0_f64; 2]; 8];
        let mut s2 = [[0.0_f64; 2]; 8];
        for i in 0..8 {
            s1[i] = pts1[sample[i]];
            s2[i] = pts2[sample[i]];
        }

        let Some(e_mat) = normalized_eight_point_essential(&s1, &s2) else {
            continue;
        };

        let mut inliers = 0_usize;
        for i in 0..n {
            let err = sampson_error_sq(&e_mat, pts1[i], pts2[i]);
            if err < cfg.sampson_threshold_norm {
                scratch.inlier_mask[i] = 1;
                inliers += 1;
            } else {
                scratch.inlier_mask[i] = 0;
            }
        }

        if inliers > best_inliers {
            best_inliers = inliers;
            best_essential = e_mat;
            scratch.best_inlier_mask[..n].copy_from_slice(&scratch.inlier_mask[..n]);

            // Hartley & Zisserman Algorithm 4.5 adaptive RANSAC early exit (p = 0.995, s = 8)
            let w = (best_inliers as f64) / (n as f64);
            let p_all_inliers = w.powi(8);
            if p_all_inliers > 1e-6 && p_all_inliers < 1.0 - 1e-9 {
                let needed = ((1.0_f64 - 0.995).ln() / (1.0 - p_all_inliers).ln()).ceil() as usize;
                adaptive_limit = needed.clamp(min_adaptive_iters, max_iterations);
            } else if p_all_inliers >= 1.0 - 1e-9 {
                adaptive_limit = min_adaptive_iters;
            }
        }
    }

    if best_inliers < cfg.min_inliers {
        return VoStepResult {
            delta_pose: Pose3::identity(),
            inlier_count: best_inliers,
            valid: false,
        };
    }

    let Some((rot, dir)) =
        recover_pose_cheirality(&best_essential, pts1, pts2, &scratch.best_inlier_mask[..n])
    else {
        return VoStepResult {
            delta_pose: Pose3::identity(),
            inlier_count: best_inliers,
            valid: false,
        };
    };

    let scale = if metric_scale.is_finite() && metric_scale >= 0.0 {
        metric_scale
    } else {
        1.0
    };
    let cam1_from_cam2_rot = rot.transpose();
    let cam1_from_cam2_trans = -(cam1_from_cam2_rot * (dir * scale));

    match Pose3::from_rotation_matrix_and_translation(cam1_from_cam2_rot, cam1_from_cam2_trans) {
        Ok(delta_pose) => VoStepResult {
            delta_pose,
            inlier_count: best_inliers,
            valid: true,
        },
        Err(_) => VoStepResult {
            delta_pose: Pose3::identity(),
            inlier_count: best_inliers,
            valid: false,
        },
    }
}

#[must_use]
pub fn normalized_eight_point_essential(
    p1: &[[f64; 2]; 8],
    p2: &[[f64; 2]; 8],
) -> Option<Matrix3<f64>> {
    let (n1, t1) = hartley_normalize_8(p1)?;
    let (n2, t2) = hartley_normalize_8(p2)?;

    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for i in 0..8 {
        let x1 = n1[i][0];
        let y1 = n1[i][1];
        let x2 = n2[i][0];
        let y2 = n2[i][1];
        let row = nalgebra::SVector::<f64, 9>::from_column_slice(&[
            x2 * x1,
            x2 * y1,
            x2,
            y2 * x1,
            y2 * y1,
            y2,
            x1,
            y1,
            1.0,
        ]);
        ata += row * row.transpose();
    }

    let eig = ata.symmetric_eigen();
    let mut min_idx = 0_usize;
    let mut min_val = f64::INFINITY;
    for idx in 0..9 {
        let v = eig.eigenvalues[idx];
        if v < min_val {
            min_val = v;
            min_idx = idx;
        }
    }

    let vec = eig.eigenvectors.column(min_idx);
    let f_norm = Matrix3::new(
        vec[0], vec[1], vec[2], vec[3], vec[4], vec[5], vec[6], vec[7], vec[8],
    );
    let e_raw = t2.transpose() * f_norm * t1;
    enforce_essential_manifold(&e_raw)
}

#[inline]
fn hartley_normalize_8(pts: &[[f64; 2]; 8]) -> Option<([[f64; 2]; 8], Matrix3<f64>)> {
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx *= 0.125;
    my *= 0.125;

    let mut mean_dist = 0.0_f64;
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        mean_dist += (dx * dx + dy * dy).sqrt();
    }
    mean_dist *= 0.125;
    if mean_dist < 1e-12 || !mean_dist.is_finite() {
        return None;
    }

    let scale = std::f64::consts::SQRT_2 / mean_dist;
    let mut out = [[0.0_f64; 2]; 8];
    for (dst, src) in out.iter_mut().zip(pts.iter()) {
        dst[0] = (src[0] - mx) * scale;
        dst[1] = (src[1] - my) * scale;
    }
    let t = Matrix3::new(
        scale,
        0.0,
        -scale * mx,
        0.0,
        scale,
        -scale * my,
        0.0,
        0.0,
        1.0,
    );
    Some((out, t))
}

#[inline]
fn enforce_essential_manifold(e_raw: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let svd = e_raw.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let sigma = 0.5 * (svd.singular_values[0] + svd.singular_values[1]);
    if sigma < 1e-12 || !sigma.is_finite() {
        return None;
    }
    let diag = Matrix3::from_diagonal(&Vector3::new(sigma, sigma, 0.0));
    Some(u * diag * v_t)
}

#[inline]
fn sampson_error_sq(e: &Matrix3<f64>, p1: [f64; 2], p2: [f64; 2]) -> f64 {
    let x1 = Vector3::new(p1[0], p1[1], 1.0);
    let x2 = Vector3::new(p2[0], p2[1], 1.0);
    let ex1 = e * x1;
    let etx2 = e.transpose() * x2;
    let num = x2.dot(&ex1);
    let denom = ex1.x * ex1.x + ex1.y * ex1.y + etx2.x * etx2.x + etx2.y * etx2.y;
    if denom < 1e-15 {
        return f64::INFINITY;
    }
    (num * num) / denom
}

fn recover_pose_cheirality(
    essential: &Matrix3<f64>,
    pts1: &[[f64; 2]],
    pts2: &[[f64; 2]],
    inlier_mask: &[u8],
) -> Option<(Matrix3<f64>, Vector3<f64>)> {
    let svd = essential.svd(true, true);
    let mut u = svd.u?;
    let mut v_t = svd.v_t?;

    if u.determinant() < 0.0 {
        u = -u;
    }
    if v_t.determinant() < 0.0 {
        v_t = -v_t;
    }

    let w = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let r1 = u * w * v_t;
    let r2 = u * w.transpose() * v_t;
    let t_pos = u.column(2).into_owned();
    let t_norm = t_pos.norm();
    if t_norm < 1e-12 {
        return None;
    }
    let t_unit = t_pos / t_norm;

    let candidates = [(r1, t_unit), (r1, -t_unit), (r2, t_unit), (r2, -t_unit)];

    let mut best_score = 0_usize;
    let mut best_cand = None;

    for (rot, trans) in candidates {
        if (rot.determinant() - 1.0).abs() > 1e-2 {
            continue;
        }
        let mut positive_depth = 0_usize;
        for i in 0..pts1.len() {
            if inlier_mask[i] == 0 {
                continue;
            }
            if let Some(p3d) = triangulate_linear(pts1[i], pts2[i], &rot, &trans) {
                let p_in_2 = rot * p3d + trans;
                if p3d.z > 1e-4 && p_in_2.z > 1e-4 && p3d.z < 500.0 && p_in_2.z < 500.0 {
                    positive_depth += 1;
                }
            }
        }
        if positive_depth > best_score {
            best_score = positive_depth;
            best_cand = Some((rot, trans));
        }
    }

    best_cand
}

#[inline]
fn triangulate_linear(
    p1: [f64; 2],
    p2: [f64; 2],
    r: &Matrix3<f64>,
    t: &Vector3<f64>,
) -> Option<Vector3<f64>> {
    let mut ata = SMatrix::<f64, 4, 4>::zeros();

    let rows = [
        nalgebra::SVector::<f64, 4>::new(-1.0, 0.0, p1[0], 0.0),
        nalgebra::SVector::<f64, 4>::new(0.0, -1.0, p1[1], 0.0),
        nalgebra::SVector::<f64, 4>::new(
            p2[0] * r[(2, 0)] - r[(0, 0)],
            p2[0] * r[(2, 1)] - r[(0, 1)],
            p2[0] * r[(2, 2)] - r[(0, 2)],
            p2[0] * t.z - t.x,
        ),
        nalgebra::SVector::<f64, 4>::new(
            p2[1] * r[(2, 0)] - r[(1, 0)],
            p2[1] * r[(2, 1)] - r[(1, 1)],
            p2[1] * r[(2, 2)] - r[(1, 2)],
            p2[1] * t.z - t.y,
        ),
    ];

    for row in rows {
        ata += row * row.transpose();
    }
    let eig = ata.symmetric_eigen();
    let mut min_idx = 0_usize;
    let mut min_val = f64::INFINITY;
    for i in 0..4 {
        if eig.eigenvalues[i] < min_val {
            min_val = eig.eigenvalues[i];
            min_idx = i;
        }
    }
    let h = eig.eigenvectors.column(min_idx);
    if h[3].abs() < 1e-12 || !h[3].is_finite() {
        return None;
    }
    Some(Vector3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3]))
}
