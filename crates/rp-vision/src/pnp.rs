use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, se3_exp, so3_log};

use crate::global_ba::ransac_1pt_stereo_given_rot;

pub const MAX_PNP_OBS: usize = 384;

#[derive(Debug, Clone, Copy)]
pub struct StereoObservation {
    pub landmark_idx: u16,
    pub world_pt: Point3<f64>,
    pub u_left: f64,
    pub v_left: f64,
    pub u_right: f64,
    pub has_stereo: bool,
    pub weight: f64,
}

impl Default for StereoObservation {
    fn default() -> Self {
        Self {
            landmark_idx: 0,
            world_pt: Point3::origin(),
            u_left: 0.0,
            v_left: 0.0,
            u_right: 0.0,
            has_stereo: false,
            weight: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StereoPnpConfig {
    pub max_iterations: usize,
    pub huber_delta_px: f64,
    pub chi2_mono_thresh: f64,
    pub chi2_stereo_thresh: f64,
    pub gyro_prior_weight: f64,
    pub min_inliers: usize,
}

impl Default for StereoPnpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 12,
            huber_delta_px: 2.2,
            chi2_mono_thresh: 5.991,
            chi2_stereo_thresh: 7.815,
            gyro_prior_weight: 120_000.0,
            min_inliers: 6,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PosePrior6D {
    pub t_cw_prior: Pose3,
    pub rot_weight: f64,
    pub trans_weight: f64,
    pub degeneracy_rot_crit: f64,
    pub degeneracy_trans_crit: f64,
    pub degeneracy_rot_boost: f64,
    pub degeneracy_trans_boost: f64,
}

impl PosePrior6D {
    #[must_use]
    pub fn from_se23_prediction(t_cw_prior: Pose3, dt_sec: f64) -> Self {
        Self::from_se23_prediction_with_elapsed(t_cw_prior, dt_sec, 0.0)
    }

    #[must_use]
    pub fn from_se23_prediction_with_elapsed(
        t_cw_prior: Pose3,
        dt_sec: f64,
        poor_elapsed_sec: f64,
    ) -> Self {
        let dt_clamped = dt_sec.clamp(0.02, 0.5);
        // Gentle translation prior on well-conditioned frames; full Schur eigen-degeneracy
        // inertial bridge through <=3.0s dark/blurred wall passes (attitude locked by crisp gyro),
        // decaying smoothly beyond 3.0s to prevent unbounded dead-reckoning drift.
        let excess = (poor_elapsed_sec - 3.0).max(0.0);
        let coherence = 1.0 / (1.0 + 2.5 * excess).powi(2);
        let base_t = ((30.0 / (dt_clamped * 20.0)).clamp(6.0, 45.0)) * coherence;
        let deg_t = (35_000.0 * coherence).max(600.0);
        Self {
            t_cw_prior,
            rot_weight: 2_500_000.0,
            trans_weight: base_t,
            degeneracy_rot_crit: 40_000.0,
            degeneracy_trans_crit: 2_500.0,
            degeneracy_rot_boost: 4_000_000.0,
            degeneracy_trans_boost: deg_t,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StereoPnpResult {
    pub t_cam_from_world: Pose3,
    pub inlier_count: usize,
    pub mean_reproj_px: f64,
    pub min_trans_info: f64,
    pub trans_info_eigs: [f64; 3],
    pub trans_info_mat: Matrix3<f64>,
    pub degeneracy_active: bool,
    pub valid: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn solve_stereo_pnp_gn(
    obs: &[StereoObservation],
    initial_t_cw: Pose3,
    rect_intrinsics: PinholeRadTan,
    baseline_m: f64,
    gyro_prior_r_cw: Option<Matrix3<f64>>,
    cfg: StereoPnpConfig,
    inlier_mask: &mut [u8],
) -> StereoPnpResult {
    solve_stereo_pnp_gn_with_prior(
        obs,
        initial_t_cw,
        rect_intrinsics,
        baseline_m,
        gyro_prior_r_cw,
        None,
        cfg,
        inlier_mask,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_stereo_pnp_gn_with_prior(
    obs: &[StereoObservation],
    initial_t_cw: Pose3,
    rect_intrinsics: PinholeRadTan,
    baseline_m: f64,
    gyro_prior_r_cw: Option<Matrix3<f64>>,
    pose_prior_6d: Option<PosePrior6D>,
    cfg: StereoPnpConfig,
    inlier_mask: &mut [u8],
) -> StereoPnpResult {
    let n = obs.len().min(inlier_mask.len());
    for m in &mut inlier_mask[..n] {
        *m = 0;
    }
    if n < 4 {
        return StereoPnpResult {
            t_cam_from_world: initial_t_cw,
            inlier_count: 0,
            mean_reproj_px: 0.0,
            min_trans_info: 0.0,
            trans_info_eigs: [0.0; 3],
            trans_info_mat: Matrix3::zeros(),
            degeneracy_active: pose_prior_6d.is_some(),
            valid: false,
        };
    }

    for m in &mut inlier_mask[..n] {
        *m = 1;
    }

    let mut t_cw = initial_t_cw;

    // Stage 1: robust Huber optimization over all observations to reach global basin.
    // Disable degeneracy translation boost in Stage 1 when >= 10 obs exist so a stale IMU
    // translation prediction cannot trap PnP away from the true visual basin.
    let stage1_prior = pose_prior_6d.map(|mut pr| {
        if n >= 10 {
            pr.degeneracy_trans_boost = 0.0;
        }
        pr
    });
    let (p1, mut t_eigs, mut s_tt, mut deg_active) = run_gn_stage(
        &obs[..n],
        t_cw,
        rect_intrinsics,
        baseline_m,
        gyro_prior_r_cw,
        stage1_prior,
        cfg.huber_delta_px * 1.6,
        cfg.gyro_prior_weight,
        cfg.max_iterations.min(8),
        &inlier_mask[..n],
    );
    t_cw = p1;

    // Stage 1 outlier rejection (relaxed 2.5x chi2 gate first)
    let mut inliers = update_inlier_mask(
        &obs[..n],
        &t_cw,
        rect_intrinsics,
        baseline_m,
        cfg.chi2_mono_thresh * 2.5,
        cfg.chi2_stereo_thresh * 2.5,
        &mut inlier_mask[..n],
    );

    if inliers < cfg.min_inliers {
        return StereoPnpResult {
            t_cam_from_world: t_cw,
            inlier_count: inliers,
            mean_reproj_px: 0.0,
            min_trans_info: t_eigs[0],
            trans_info_eigs: t_eigs,
            trans_info_mat: s_tt,
            degeneracy_active: deg_active,
            valid: false,
        };
    }

    // Stage 2: tight Huber optimization on inliers
    let (p2, info2, s_tt2, deg2) = run_gn_stage(
        &obs[..n],
        t_cw,
        rect_intrinsics,
        baseline_m,
        gyro_prior_r_cw,
        pose_prior_6d,
        cfg.huber_delta_px,
        cfg.gyro_prior_weight,
        cfg.max_iterations.min(6),
        &inlier_mask[..n],
    );
    t_cw = p2;
    t_eigs = info2;
    s_tt = s_tt2;
    deg_active = deg2;

    inliers = update_inlier_mask(
        &obs[..n],
        &t_cw,
        rect_intrinsics,
        baseline_m,
        cfg.chi2_mono_thresh,
        cfg.chi2_stereo_thresh,
        &mut inlier_mask[..n],
    );

    if inliers >= cfg.min_inliers {
        let (p3, info3, s_tt3, deg3) = run_gn_stage(
            &obs[..n],
            t_cw,
            rect_intrinsics,
            baseline_m,
            gyro_prior_r_cw,
            pose_prior_6d,
            cfg.huber_delta_px,
            cfg.gyro_prior_weight,
            4,
            &inlier_mask[..n],
        );
        t_cw = p3;
        t_eigs = info3;
        s_tt = s_tt3;
        deg_active = deg3;
    }

    let mean_reproj = compute_mean_reproj(
        &obs[..n],
        &t_cw,
        rect_intrinsics,
        baseline_m,
        &inlier_mask[..n],
    );

    StereoPnpResult {
        t_cam_from_world: t_cw,
        inlier_count: inliers,
        mean_reproj_px: mean_reproj,
        min_trans_info: t_eigs[0],
        trans_info_eigs: t_eigs,
        trans_info_mat: s_tt,
        degeneracy_active: deg_active,
        valid: inliers >= cfg.min_inliers,
    }
}

/// Solves visual-inertial stereo `PnP` with automatic deadlock recovery: if a stale `SE_2(3)`
/// velocity prediction traps `PnP` away from `>= 12` valid KLT tracks, retries from the
/// gyro-rotated previous pose with rotation-only prior (zero translation lock).
#[allow(clippy::too_many_arguments)]
pub fn solve_stereo_pnp_guarded(
    obs: &[StereoObservation],
    pred_t_cw: Pose3,
    prev_world_from_rect0: Pose3,
    pred_world_from_rect0: Pose3,
    rect_intrinsics: PinholeRadTan,
    baseline_m: f64,
    gyro_prior_r_cw: Option<Matrix3<f64>>,
    pose_prior_6d: Option<PosePrior6D>,
    cfg: StereoPnpConfig,
    inlier_mask: &mut [u8],
) -> StereoPnpResult {
    let mut res = solve_stereo_pnp_gn_with_prior(
        obs,
        pred_t_cw,
        rect_intrinsics,
        baseline_m,
        gyro_prior_r_cw,
        pose_prior_6d,
        cfg,
        inlier_mask,
    );
    if pose_prior_6d.is_some()
        && obs.len() >= 12
        && (!res.valid || res.inlier_count < 10)
        && let Ok(rot_only_wc) = Pose3::from_rotation_matrix_and_translation(
            pred_world_from_rect0.rotation_matrix(),
            prev_world_from_rect0.translation(),
        )
    {
        let rot_only_cw = rot_only_wc.inverse();
        let retry = solve_stereo_pnp_gn_with_prior(
            obs,
            rot_only_cw,
            rect_intrinsics,
            baseline_m,
            Some(rot_only_cw.rotation_matrix()),
            None,
            cfg,
            inlier_mask,
        );
        if retry.valid
            && retry.inlier_count >= res.inlier_count.saturating_add(4).max(10)
            && retry.mean_reproj_px <= 2.4
        {
            res = retry;
        } else if obs.len() >= 10 {
            // Final outlier-immune fallback: deterministic 3-point stereo translation consensus
            // locked to the crisp 200 Hz IMU rotation (1-pt/3-pt RANSAC in 0 B heap alloc).
            let r_cw = rot_only_cw.rotation_matrix();
            if let Some(t_ransac) =
                ransac_1pt_stereo_given_rot(obs, &r_cw, rect_intrinsics, baseline_m)
            {
                let ransac_res = solve_stereo_pnp_gn_with_prior(
                    obs,
                    t_ransac,
                    rect_intrinsics,
                    baseline_m,
                    Some(r_cw),
                    None,
                    cfg,
                    inlier_mask,
                );
                if ransac_res.valid
                    && ransac_res.inlier_count >= res.inlier_count.saturating_add(4).max(8)
                    && ransac_res.mean_reproj_px <= 2.4
                {
                    res = ransac_res;
                }
            }
        }
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn run_gn_stage(
    obs: &[StereoObservation],
    initial_t_cw: Pose3,
    intr: PinholeRadTan,
    baseline_m: f64,
    gyro_prior_r_cw: Option<Matrix3<f64>>,
    pose_prior_6d: Option<PosePrior6D>,
    huber_delta: f64,
    gyro_weight: f64,
    iters: usize,
    mask: &[u8],
) -> (Pose3, [f64; 3], Matrix3<f64>, bool) {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let mut t_cw = initial_t_cw;
    let mut lambda = 1e-3_f64;
    let mut last_trans_eigs = [0.0_f64; 3];
    let mut last_s_tt = Matrix3::<f64>::zeros();
    let mut last_deg_active = false;

    for _ in 0..iters {
        let mut h_mat = SMatrix::<f64, 6, 6>::zeros();
        let mut b_vec = SVector::<f64, 6>::zeros();
        let mut cost_before = 0.0_f64;
        let mut used = 0_usize;

        for (o, &active) in obs.iter().zip(mask.iter()) {
            if active == 0 {
                continue;
            }
            let p_c = t_cw.transform_point(o.world_pt);
            if p_c.z <= 0.15 {
                continue;
            }
            let x = p_c.x;
            let y = p_c.y;
            let z = p_c.z;
            let inv_z = 1.0 / z;
            let inv_z2 = inv_z * inv_z;

            let ru = fx * x * inv_z + cx - o.u_left;
            let rv = fy * y * inv_z + cy - o.v_left;

            if o.has_stereo {
                let x_r = x - baseline_m;
                let rur = fx * x_r * inv_z + cx - o.u_right;
                let err = (ru * ru + rv * rv + rur * rur).sqrt();
                let w = o.weight.max(0.1)
                    * if err <= huber_delta {
                        1.0
                    } else {
                        huber_delta / err
                    };
                cost_before += o.weight.max(0.1) * huber_cost(err, huber_delta);
                let ju = SVector::<f64, 6>::from_column_slice(&[
                    -fx * x * y * inv_z2,
                    fx * (1.0 + x * x * inv_z2),
                    -fx * y * inv_z,
                    fx * inv_z,
                    0.0,
                    -fx * x * inv_z2,
                ]);
                let jv = SVector::<f64, 6>::from_column_slice(&[
                    -fy * (1.0 + y * y * inv_z2),
                    fy * x * y * inv_z2,
                    fy * x * inv_z,
                    0.0,
                    fy * inv_z,
                    -fy * y * inv_z2,
                ]);
                let jur = SVector::<f64, 6>::from_column_slice(&[
                    -fx * x_r * y * inv_z2,
                    fx * (1.0 + x * x_r * inv_z2),
                    -fx * y * inv_z,
                    fx * inv_z,
                    0.0,
                    -fx * x_r * inv_z2,
                ]);
                h_mat += (ju * ju.transpose() + jv * jv.transpose() + jur * jur.transpose()) * w;
                b_vec += (ju * ru + jv * rv + jur * rur) * w;
            } else {
                let err = (ru * ru + rv * rv).sqrt();
                let w = o.weight.max(0.1)
                    * if err <= huber_delta {
                        1.0
                    } else {
                        huber_delta / err
                    };
                cost_before += o.weight.max(0.1) * huber_cost(err, huber_delta);
                let ju = SVector::<f64, 6>::from_column_slice(&[
                    -fx * x * y * inv_z2,
                    fx * (1.0 + x * x * inv_z2),
                    -fx * y * inv_z,
                    fx * inv_z,
                    0.0,
                    -fx * x * inv_z2,
                ]);
                let jv = SVector::<f64, 6>::from_column_slice(&[
                    -fy * (1.0 + y * y * inv_z2),
                    fy * x * y * inv_z2,
                    fy * x * inv_z,
                    0.0,
                    fy * inv_z,
                    -fy * y * inv_z2,
                ]);
                h_mat += (ju * ju.transpose() + jv * jv.transpose()) * w;
                b_vec += (ju * ru + jv * rv) * w;
            }
            used += 1;
        }

        if used < 4 {
            break;
        }

        // Unit-invariant Schur Eigen-Degeneracy Guard + 6-DoF SE2(3) IMU Prior
        let mut active_prior_mats: Option<(Matrix3<f64>, Matrix3<f64>)> = None;
        if let Some(pr) = pose_prior_6d {
            let (w_r, w_t, t_eigs, s_tt, deg_flag) = compute_degeneracy_stiffness(&h_mat, pr);
            last_trans_eigs = t_eigs;
            last_s_tt = s_tt;
            last_deg_active = deg_flag;
            let err_se3 = rp_domain::se3_log(&t_cw.compose(&pr.t_cw_prior.inverse()));
            let e_r = Vector3::new(err_se3[0], err_se3[1], err_se3[2]);
            let e_t = Vector3::new(err_se3[3], err_se3[4], err_se3[5]);
            cost_before += 0.5 * e_r.dot(&(w_r * e_r)) + 0.5 * e_t.dot(&(w_t * e_t));
            let mut h_rr = h_mat.fixed_view_mut::<3, 3>(0, 0);
            h_rr += w_r;
            let mut h_tt = h_mat.fixed_view_mut::<3, 3>(3, 3);
            h_tt += w_t;
            let gr = w_r * e_r;
            let gt = w_t * e_t;
            for d in 0..3 {
                b_vec[d] += gr[d];
                b_vec[d + 3] += gt[d];
            }
            active_prior_mats = Some((w_r, w_t));
        } else if let Some(r_prior) = gyro_prior_r_cw
            && gyro_weight > 0.0
        {
            let r_err_mat = t_cw.rotation_matrix() * r_prior.transpose();
            let r_err = so3_log(&r_err_mat);
            let r_norm = r_err.norm();
            let huber_r = 0.08;
            let w_r = gyro_weight
                * if r_norm <= huber_r {
                    1.0
                } else {
                    huber_r / r_norm
                };
            cost_before += gyro_weight * huber_cost(r_norm, huber_r);
            for d in 0..3 {
                h_mat[(d, d)] += w_r;
                b_vec[d] += w_r * r_err[d];
            }
        }

        for d in 0..6 {
            h_mat[(d, d)] += lambda * (1.0 + h_mat[(d, d)].abs());
        }
        let Some(chol) = h_mat.cholesky() else {
            lambda *= 10.0;
            continue;
        };
        let xi = chol.solve(&(-b_vec));
        let xi_arr = [xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]];
        if !xi_arr.into_iter().all(f64::is_finite) {
            break;
        }

        let cand = se3_exp(&xi_arr).compose(&t_cw);
        let cost_after = eval_stage_cost(
            obs,
            &cand,
            intr,
            baseline_m,
            gyro_prior_r_cw,
            pose_prior_6d,
            active_prior_mats,
            huber_delta,
            gyro_weight,
            mask,
        );

        if cost_after <= cost_before + 1e-9 {
            t_cw = cand;
            lambda = (lambda * 0.35).max(1e-6);
            if xi.norm() < 1e-6 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e4);
        }
    }

    (t_cw, last_trans_eigs, last_s_tt, last_deg_active)
}

/// Computes unit-invariant 3x3 rotation and Schur-projected 3x3 translation Fisher spectra
/// (Zhang-Kaess-Singh ICRA 2016 degeneracy projection) to selectively reinforce degenerate axes.
fn compute_degeneracy_stiffness(
    h_vis: &SMatrix<f64, 6, 6>,
    pr: PosePrior6D,
) -> (Matrix3<f64>, Matrix3<f64>, [f64; 3], Matrix3<f64>, bool) {
    let h_rr_raw = h_vis.fixed_view::<3, 3>(0, 0).into_owned();
    let h_rr = 0.5 * (h_rr_raw + h_rr_raw.transpose());
    let h_tt_raw = h_vis.fixed_view::<3, 3>(3, 3).into_owned();
    let h_rt = h_vis.fixed_view::<3, 3>(0, 3).into_owned();
    let h_tr = h_vis.fixed_view::<3, 3>(3, 0).into_owned();

    let h_rr_reg = h_rr + Matrix3::identity() * 1e-3;
    let s_tt_raw = if let Some(chol) = h_rr_reg.cholesky() {
        h_tt_raw - h_tr * chol.inverse() * h_rt
    } else {
        h_tt_raw
    };
    let s_tt = 0.5 * (s_tt_raw + s_tt_raw.transpose());

    let eig_r = h_rr.symmetric_eigen();
    let eig_t = s_tt.symmetric_eigen();

    let mut w_r = Matrix3::identity() * pr.rot_weight;
    let mut w_t = Matrix3::identity() * pr.trans_weight;
    let mut deg_active = false;
    let mut t_eigs = [0.0_f64; 3];

    for (m, eig_slot) in t_eigs.iter_mut().enumerate() {
        let lr = eig_r.eigenvalues[m].max(0.0);
        if lr < pr.degeneracy_rot_crit {
            let ratio = (pr.degeneracy_rot_crit - lr) / pr.degeneracy_rot_crit;
            let vr = eig_r.eigenvectors.column(m);
            w_r += (vr * vr.transpose()) * (ratio * pr.degeneracy_rot_boost);
            deg_active = true;
        }
        let lt = eig_t.eigenvalues[m].max(0.0);
        *eig_slot = lt;
        if lt < pr.degeneracy_trans_crit {
            let ratio = (pr.degeneracy_trans_crit - lt) / pr.degeneracy_trans_crit;
            let vt = eig_t.eigenvectors.column(m);
            w_t += (vt * vt.transpose()) * (ratio * pr.degeneracy_trans_boost);
            deg_active = true;
        }
    }
    if t_eigs[0] > t_eigs[1] {
        t_eigs.swap(0, 1);
    }
    if t_eigs[1] > t_eigs[2] {
        t_eigs.swap(1, 2);
    }
    if t_eigs[0] > t_eigs[1] {
        t_eigs.swap(0, 1);
    }
    (w_r, w_t, t_eigs, s_tt, deg_active)
}

#[inline]
fn huber_cost(err: f64, delta: f64) -> f64 {
    if err <= delta {
        0.5 * err * err
    } else {
        delta * (err - 0.5 * delta)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_stage_cost(
    obs: &[StereoObservation],
    t_cw: &Pose3,
    intr: PinholeRadTan,
    baseline_m: f64,
    gyro_prior_r_cw: Option<Matrix3<f64>>,
    pose_prior_6d: Option<PosePrior6D>,
    active_prior_mats: Option<(Matrix3<f64>, Matrix3<f64>)>,
    huber_delta: f64,
    gyro_weight: f64,
    mask: &[u8],
) -> f64 {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let mut cost = 0.0_f64;

    for (o, &active) in obs.iter().zip(mask.iter()) {
        if active == 0 {
            continue;
        }
        let p_c = t_cw.transform_point(o.world_pt);
        if p_c.z <= 0.15 {
            cost += 1e4;
            continue;
        }
        let inv_z = 1.0 / p_c.z;
        let ru = fx * p_c.x * inv_z + cx - o.u_left;
        let rv = fy * p_c.y * inv_z + cy - o.v_left;
        let err = if o.has_stereo {
            let rur = fx * (p_c.x - baseline_m) * inv_z + cx - o.u_right;
            (ru * ru + rv * rv + rur * rur).sqrt()
        } else {
            (ru * ru + rv * rv).sqrt()
        };
        cost += o.weight.max(0.1) * huber_cost(err, huber_delta);
    }

    if let (Some(pr), Some((w_r, w_t))) = (pose_prior_6d, active_prior_mats) {
        let err_se3 = rp_domain::se3_log(&t_cw.compose(&pr.t_cw_prior.inverse()));
        let e_r = Vector3::new(err_se3[0], err_se3[1], err_se3[2]);
        let e_t = Vector3::new(err_se3[3], err_se3[4], err_se3[5]);
        cost += 0.5 * e_r.dot(&(w_r * e_r)) + 0.5 * e_t.dot(&(w_t * e_t));
    } else if let Some(r_prior) = gyro_prior_r_cw
        && gyro_weight > 0.0
    {
        let r_err = so3_log(&(t_cw.rotation_matrix() * r_prior.transpose()));
        cost += gyro_weight * huber_cost(r_err.norm(), 0.08);
    }
    cost
}

fn update_inlier_mask(
    obs: &[StereoObservation],
    t_cw: &Pose3,
    intr: PinholeRadTan,
    baseline_m: f64,
    chi2_mono: f64,
    chi2_stereo: f64,
    mask: &mut [u8],
) -> usize {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let mut inliers = 0_usize;

    for (o, slot) in obs.iter().zip(mask.iter_mut()) {
        let p_c = t_cw.transform_point(o.world_pt);
        if p_c.z <= 0.2 {
            *slot = 0;
            continue;
        }
        let inv_z = 1.0 / p_c.z;
        let ru = fx * p_c.x * inv_z + cx - o.u_left;
        let rv = fy * p_c.y * inv_z + cy - o.v_left;
        let ok = if o.has_stereo {
            let rur = fx * (p_c.x - baseline_m) * inv_z + cx - o.u_right;
            (ru * ru + rv * rv + rur * rur) <= chi2_stereo
        } else {
            (ru * ru + rv * rv) <= chi2_mono
        };
        *slot = u8::from(ok);
        if ok {
            inliers += 1;
        }
    }
    inliers
}

fn compute_mean_reproj(
    obs: &[StereoObservation],
    t_cw: &Pose3,
    intr: PinholeRadTan,
    baseline_m: f64,
    mask: &[u8],
) -> f64 {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let mut sum = 0.0_f64;
    let mut count = 0_usize;

    for (o, &active) in obs.iter().zip(mask.iter()) {
        if active == 0 {
            continue;
        }
        let p_c = t_cw.transform_point(o.world_pt);
        if p_c.z <= 0.2 {
            continue;
        }
        let inv_z = 1.0 / p_c.z;
        let ru = fx * p_c.x * inv_z + cx - o.u_left;
        let rv = fy * p_c.y * inv_z + cy - o.v_left;
        let err = if o.has_stereo {
            let rur = fx * (p_c.x - baseline_m) * inv_z + cx - o.u_right;
            ((ru * ru + rv * rv + rur * rur) / 3.0).sqrt()
        } else {
            ((ru * ru + rv * rv) * 0.5).sqrt()
        };
        sum += err;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}
