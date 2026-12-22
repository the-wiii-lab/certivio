use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, se3_exp};

use crate::imu_se23::{PreintegratedImu, eval_imu_factor_cam_frame, eval_imu_residual_cam_frame};
use crate::local_ba::{
    KeyframeEntry, LOCAL_BA_MAX_KFS, LocalBaConfig, MAX_MAP_LANDMARKS, MapLandmark,
    solve_dense_cholesky,
};
use crate::vi_marg::ViMargPrior;

pub const VI_BA_MAX_DIM: usize = LOCAL_BA_MAX_KFS * 6 + LOCAL_BA_MAX_KFS * 3 + 6;

#[derive(Debug, Clone, Copy, Default)]
pub struct KeyframeViState {
    pub vel_w: Vector3<f64>,
    pub preint_from_prev: PreintegratedImu,
    pub has_preint: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ViBaConfig {
    pub visual: LocalBaConfig,
    pub imu_info_scale: f64,
    pub imu_huber_mahalanobis: f64,
    pub bg_prior_weight: f64,
    pub ba_prior_weight: f64,
}

impl Default for ViBaConfig {
    fn default() -> Self {
        Self {
            visual: LocalBaConfig::default(),
            imu_info_scale: 0.16,
            imu_huber_mahalanobis: 10.0,
            bg_prior_weight: 15_000.0,
            ba_prior_weight: 400.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ViLmRecord {
    pub(crate) lm_idx: usize,
    pub(crate) inv_hll: Matrix3<f64>,
    pub(crate) b_l: Vector3<f64>,
    pub(crate) obs_count: usize,
    pub(crate) pose_ords: [usize; LOCAL_BA_MAX_KFS],
    pub(crate) h_pl: [SMatrix<f64, 6, 3>; LOCAL_BA_MAX_KFS],
}

#[derive(Debug, Clone)]
pub struct ViBaScratch {
    pub(crate) s_mat: Vec<f64>,
    pub(crate) chol_l: Vec<f64>,
    pub(crate) chunk_s_mat: Vec<f64>,
    chunk_g_vec: [f64; VI_BA_MAX_DIM],
    pub(crate) chunk_records: Vec<ViLmRecord>,
    g_vec: [f64; VI_BA_MAX_DIM],
    delta_x: [f64; VI_BA_MAX_DIM],
    y_tmp: [f64; VI_BA_MAX_DIM],
    pub(crate) lm_records: Vec<ViLmRecord>,
    cand_poses: [Pose3; LOCAL_BA_MAX_KFS],
    cand_vels: [Vector3<f64>; LOCAL_BA_MAX_KFS],
    pub(crate) cand_pts: Vec<Point3<f64>>,
    pub(crate) lm_touched: Vec<u8>,
}

impl ViBaScratch {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s_mat: vec![0.0_f64; VI_BA_MAX_DIM * VI_BA_MAX_DIM],
            chol_l: vec![0.0_f64; VI_BA_MAX_DIM * VI_BA_MAX_DIM],
            chunk_s_mat: vec![0.0_f64; VI_BA_MAX_DIM * VI_BA_MAX_DIM],
            chunk_g_vec: [0.0; VI_BA_MAX_DIM],
            chunk_records: Vec::with_capacity(MAX_MAP_LANDMARKS),
            g_vec: [0.0; VI_BA_MAX_DIM],
            delta_x: [0.0; VI_BA_MAX_DIM],
            y_tmp: [0.0; VI_BA_MAX_DIM],
            lm_records: Vec::with_capacity(MAX_MAP_LANDMARKS),
            cand_poses: [Pose3::identity(); LOCAL_BA_MAX_KFS],
            cand_vels: [Vector3::zeros(); LOCAL_BA_MAX_KFS],
            cand_pts: vec![Point3::origin(); MAX_MAP_LANDMARKS],
            lm_touched: vec![0_u8; MAX_MAP_LANDMARKS],
        }
    }
}

impl Default for ViBaScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Tightly-coupled zero-allocation Visual-Inertial Schur-Complement Local Bundle Adjustment
/// with optional First-Estimates-Jacobian (FEJ) Schur marginalization prior (`marg`).
/// Jointly optimizes all window SE(3) poses, velocities, shared IMU biases, and Schur-eliminated
/// 3D stereo landmarks in a single L2-resident <=96x96 Cholesky solve.
#[allow(clippy::too_many_arguments)]
pub fn run_visual_inertial_local_ba(
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    vi_states: &mut [KeyframeViState; LOCAL_BA_MAX_KFS],
    active_kf_slots: &[usize],
    landmarks: &mut [MapLandmark],
    intr: PinholeRadTan,
    baseline_m: f64,
    t_body_from_rect0: &Pose3,
    gravity_w: Vector3<f64>,
    bg: &mut Vector3<f64>,
    ba: &mut Vector3<f64>,
    cfg: ViBaConfig,
    scratch: &mut ViBaScratch,
) -> usize {
    run_visual_inertial_local_ba_with_prior(
        keyframes,
        vi_states,
        active_kf_slots,
        landmarks,
        intr,
        baseline_m,
        t_body_from_rect0,
        gravity_w,
        bg,
        ba,
        None,
        cfg,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_visual_inertial_local_ba_with_prior(
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    vi_states: &mut [KeyframeViState; LOCAL_BA_MAX_KFS],
    active_kf_slots: &[usize],
    landmarks: &mut [MapLandmark],
    intr: PinholeRadTan,
    baseline_m: f64,
    t_body_from_rect0: &Pose3,
    gravity_w: Vector3<f64>,
    bg: &mut Vector3<f64>,
    ba: &mut Vector3<f64>,
    marg: Option<&ViMargPrior>,
    cfg: ViBaConfig,
    scratch: &mut ViBaScratch,
) -> usize {
    run_visual_inertial_local_ba_with_prior_and_pool(
        keyframes,
        vi_states,
        active_kf_slots,
        landmarks,
        intr,
        baseline_m,
        t_body_from_rect0,
        gravity_w,
        bg,
        ba,
        marg,
        cfg,
        scratch,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_visual_inertial_local_ba_with_prior_and_pool(
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    vi_states: &mut [KeyframeViState; LOCAL_BA_MAX_KFS],
    active_kf_slots: &[usize],
    landmarks: &mut [MapLandmark],
    intr: PinholeRadTan,
    baseline_m: f64,
    t_body_from_rect0: &Pose3,
    gravity_w: Vector3<f64>,
    bg: &mut Vector3<f64>,
    ba: &mut Vector3<f64>,
    marg: Option<&ViMargPrior>,
    cfg: ViBaConfig,
    scratch: &mut ViBaScratch,
    pool: Option<&crate::parallel::DeterministicPool>,
) -> usize {
    let kf_n = active_kf_slots.len();
    if !(2..=LOCAL_BA_MAX_KFS).contains(&kf_n) {
        return 0;
    }
    let has_marg = marg.is_some_and(|m| m.active && m.keep_dim > 0);
    let vel_off = kf_n * 6;
    let bg_off = vel_off + kf_n * 3;
    let ba_off = bg_off + 3;
    let dim = ba_off + 3;

    let bg_prior = *bg;
    let ba_prior = *ba;
    let anchor_pose0 = keyframes[active_kf_slots[0]].t_cw;
    let mut lambda = 1e-2_f64;
    let mut accepted_iters = 0_usize;

    let mut kf_ids = [0_u64; LOCAL_BA_MAX_KFS];
    for (ord, &slot) in active_kf_slots.iter().enumerate() {
        kf_ids[ord] = keyframes[slot].kf_id;
    }
    // Precompute constant 9x9 preintegrated IMU information matrices ONCE per BA solve
    // (18x fewer 9x9 Cholesky inversions across 6 GN iterations, bit-exact identical).
    let mut imu_infos = [SMatrix::<f64, 9, 9>::zeros(); LOCAL_BA_MAX_KFS];
    for ord in 0..(kf_n - 1) {
        let st_j = &vi_states[active_kf_slots[ord + 1]];
        if st_j.has_preint && (1e-3..=1.8).contains(&st_j.preint_from_prev.dt_sec) {
            imu_infos[ord] = st_j.preint_from_prev.information_matrix() * cfg.imu_info_scale;
        }
    }

    let mut cached_cost_before: Option<f64> = None;
    for _ in 0..cfg.visual.max_iterations {
        scratch.s_mat[..dim * dim].fill(0.0);
        scratch.g_vec[..dim].fill(0.0);
        scratch.lm_records.clear();

        let mut schur_params = crate::parallel_vi::ViSchurParams {
            keyframes: *keyframes,
            active_kf_slots: [0; LOCAL_BA_MAX_KFS],
            kf_ids,
            kf_n,
            intr,
            baseline_m,
            cfg: cfg.visual,
            lambda,
            dim,
        };
        schur_params.active_kf_slots[..kf_n].copy_from_slice(active_kf_slots);
        if let Some(p) = pool {
            p.assemble_vi_schur_fixed4(
                &schur_params,
                landmarks,
                &mut scratch.s_mat,
                &mut scratch.g_vec,
                &mut scratch.lm_records,
                &mut scratch.chunk_s_mat,
                &mut scratch.chunk_g_vec,
                &mut scratch.chunk_records,
            );
        } else {
            crate::parallel_vi::assemble_vi_schur_fixed4_single(
                &schur_params,
                landmarks,
                &mut scratch.s_mat,
                &mut scratch.g_vec,
                &mut scratch.lm_records,
                &mut scratch.chunk_s_mat,
                &mut scratch.chunk_g_vec,
                &mut scratch.chunk_records,
            );
        }

        if scratch.lm_records.len() < 8 {
            break;
        }

        // Add tightly-coupled SE2(3) Forster inertial factors between consecutive keyframes
        assemble_imu_factors(
            keyframes,
            vi_states,
            active_kf_slots,
            &imu_infos,
            t_body_from_rect0,
            gravity_w,
            *bg,
            *ba,
            bg_prior,
            ba_prior,
            has_marg,
            vel_off,
            bg_off,
            ba_off,
            dim,
            cfg,
            scratch,
        );

        let lm_len = landmarks.len().min(MAX_MAP_LANDMARKS);
        scratch.lm_touched[..lm_len].fill(0);
        for (lm_idx, lm) in landmarks.iter().enumerate().take(lm_len) {
            if lm.is_anchored && (lm.active || lm.window_obs_count(keyframes) >= 1) {
                scratch.lm_touched[lm_idx] = 1;
                scratch.cand_pts[lm_idx] = lm.world_pt;
            }
        }
        for rec in &scratch.lm_records {
            scratch.lm_touched[rec.lm_idx] = 1;
            scratch.cand_pts[rec.lm_idx] = landmarks[rec.lm_idx].world_pt;
        }
        for (ord, &slot) in active_kf_slots.iter().enumerate() {
            scratch.cand_poses[ord] = keyframes[slot].t_cw;
            scratch.cand_vels[ord] = vi_states[slot].vel_w;
        }

        // Add either FEJ Schur marginalization prior or gauge anchor on oldest pose 0
        if let Some(m) = marg
            && has_marg
        {
            m.add_to_vi_ba(
                &scratch.cand_poses[..kf_n],
                &scratch.cand_vels[..kf_n],
                &kf_ids[..kf_n],
                *bg,
                *ba,
                vel_off,
                bg_off,
                ba_off,
                dim,
                &mut scratch.s_mat[..dim * dim],
                &mut scratch.g_vec[..dim],
            );
        } else {
            let err0 = rp_domain::se3_log(&scratch.cand_poses[0].compose(&anchor_pose0.inverse()));
            let gauge_w = 1e6_f64;
            for (d, &e_val) in err0.iter().enumerate() {
                scratch.s_mat[d * dim + d] += gauge_w;
                scratch.g_vec[d] += gauge_w * e_val;
            }
        }

        let cost_before = cached_cost_before.unwrap_or_else(|| {
            eval_joint_vi_cost(
                &scratch.cand_poses[..kf_n],
                &scratch.cand_vels[..kf_n],
                active_kf_slots,
                &kf_ids[..kf_n],
                vi_states,
                &imu_infos,
                landmarks,
                &scratch.cand_pts[..lm_len],
                &scratch.lm_touched[..lm_len],
                intr,
                baseline_m,
                t_body_from_rect0,
                gravity_w,
                *bg,
                *ba,
                bg_prior,
                ba_prior,
                anchor_pose0,
                marg,
                vel_off,
                bg_off,
                ba_off,
                cfg,
            )
        });
        cached_cost_before = Some(cost_before);

        for d in 0..dim {
            let idx = d * dim + d;
            scratch.s_mat[idx] += lambda * (1.0 + scratch.s_mat[idx].abs()) + 1e-4;
        }

        let solved = solve_dense_cholesky(
            &scratch.s_mat[..dim * dim],
            &scratch.g_vec[..dim],
            dim,
            &mut scratch.chol_l[..dim * dim],
            &mut scratch.y_tmp[..dim],
            &mut scratch.delta_x[..dim],
        );
        if !solved {
            lambda = (lambda * 10.0).min(1e5);
            continue;
        }

        // Build candidate poses, velocities, biases, and Schur-backsubstituted landmarks
        let mut step_norm_sq = 0.0_f64;
        for ord in 0..kf_n {
            let base = ord * 6;
            let xi = [
                scratch.delta_x[base],
                scratch.delta_x[base + 1],
                scratch.delta_x[base + 2],
                scratch.delta_x[base + 3],
                scratch.delta_x[base + 4],
                scratch.delta_x[base + 5],
            ];
            for v in xi {
                step_norm_sq += v * v;
            }
            let prev_pose = keyframes[active_kf_slots[ord]].t_cw;
            scratch.cand_poses[ord] = if !has_marg && ord == 0 {
                prev_pose
            } else {
                se3_exp(&xi).compose(&prev_pose)
            };
        }
        for ord in 0..kf_n {
            let vb = vel_off + ord * 3;
            let dv = Vector3::new(
                scratch.delta_x[vb],
                scratch.delta_x[vb + 1],
                scratch.delta_x[vb + 2],
            );
            scratch.cand_vels[ord] = vi_states[active_kf_slots[ord]].vel_w + dv;
        }
        let dbg = Vector3::new(
            scratch.delta_x[bg_off],
            scratch.delta_x[bg_off + 1],
            scratch.delta_x[bg_off + 2],
        );
        let dba = Vector3::new(
            scratch.delta_x[ba_off],
            scratch.delta_x[ba_off + 1],
            scratch.delta_x[ba_off + 2],
        );
        let cand_bg = *bg + dbg;
        let cand_ba = *ba + dba;
        if cand_bg.norm() > 0.35 || cand_ba.norm() > 0.80 {
            lambda = (lambda * 10.0).min(1e5);
            continue;
        }

        for rec in &scratch.lm_records {
            let mut rhs = rec.b_l;
            for k in 0..rec.obs_count {
                let ord = rec.pose_ords[k];
                let base = ord * 6;
                let dp = SVector::<f64, 6>::from_column_slice(&scratch.delta_x[base..base + 6]);
                rhs += rec.h_pl[k].transpose() * dp;
            }
            let d_pt = -(rec.inv_hll * rhs);
            let old_pt = landmarks[rec.lm_idx].world_pt;
            scratch.cand_pts[rec.lm_idx] =
                if d_pt.iter().all(|v| v.is_finite()) && d_pt.norm() < 0.8 {
                    Point3::from(old_pt.coords + d_pt)
                } else {
                    old_pt
                };
        }

        let cost_after = eval_joint_vi_cost(
            &scratch.cand_poses[..kf_n],
            &scratch.cand_vels[..kf_n],
            active_kf_slots,
            &kf_ids[..kf_n],
            vi_states,
            &imu_infos,
            landmarks,
            &scratch.cand_pts[..lm_len],
            &scratch.lm_touched[..lm_len],
            intr,
            baseline_m,
            t_body_from_rect0,
            gravity_w,
            cand_bg,
            cand_ba,
            bg_prior,
            ba_prior,
            anchor_pose0,
            marg,
            vel_off,
            bg_off,
            ba_off,
            cfg,
        );

        if cost_after < cost_before {
            let rel_drop = (cost_before - cost_after) / cost_before.max(1.0);
            for ord in 0..kf_n {
                keyframes[active_kf_slots[ord]].t_cw = scratch.cand_poses[ord];
                vi_states[active_kf_slots[ord]].vel_w = scratch.cand_vels[ord];
            }
            *bg = cand_bg;
            *ba = cand_ba;
            let mut any_clamped = false;
            for rec in &scratch.lm_records {
                let pt = scratch.cand_pts[rec.lm_idx];
                let ref_pose = keyframes[active_kf_slots[rec.pose_ords[0]]].t_cw;
                let p_c = ref_pose.transform_point(pt);
                let max_z = if landmarks[rec.lm_idx].has_last_stereo {
                    cfg.visual.max_depth_m
                } else {
                    cfg.visual.max_depth_m * 4.5
                };
                if p_c.z >= cfg.visual.min_depth_m && p_c.z <= max_z {
                    landmarks[rec.lm_idx].world_pt = pt;
                } else {
                    any_clamped = true;
                }
            }
            cached_cost_before = if any_clamped { None } else { Some(cost_after) };
            accepted_iters += 1;
            lambda = (lambda * 0.35).max(1e-5);
            if step_norm_sq < 1e-10 || (accepted_iters >= 2 && rel_drop <= 4e-4) {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e5);
        }
    }

    accepted_iters
}

#[allow(clippy::too_many_arguments)]
fn assemble_imu_factors(
    keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS],
    vi_states: &[KeyframeViState; LOCAL_BA_MAX_KFS],
    active_kf_slots: &[usize],
    imu_infos: &[SMatrix<f64, 9, 9>; LOCAL_BA_MAX_KFS],
    t_body_from_rect0: &Pose3,
    gravity_w: Vector3<f64>,
    bg: Vector3<f64>,
    ba: Vector3<f64>,
    bg_prior: Vector3<f64>,
    ba_prior: Vector3<f64>,
    has_marg: bool,
    vel_off: usize,
    bg_off: usize,
    ba_off: usize,
    dim: usize,
    cfg: ViBaConfig,
    scratch: &mut ViBaScratch,
) {
    let kf_n = active_kf_slots.len();
    for ord in 0..(kf_n - 1) {
        let slot_i = active_kf_slots[ord];
        let slot_j = active_kf_slots[ord + 1];
        let st_j = &vi_states[slot_j];
        if !st_j.has_preint
            || st_j.preint_from_prev.dt_sec < 1e-3
            || st_j.preint_from_prev.dt_sec > 1.8
        {
            continue;
        }
        let pr = &st_j.preint_from_prev;
        let (res, jac) = eval_imu_factor_cam_frame(
            &keyframes[slot_i].t_cw,
            &keyframes[slot_j].t_cw,
            vi_states[slot_i].vel_w,
            vi_states[slot_j].vel_w,
            bg,
            ba,
            gravity_w,
            t_body_from_rect0,
            pr,
        );
        let info = imu_infos[ord];
        let maha2 = res.dot(&(info * res)).max(0.0);
        let maha = maha2.sqrt();
        let huber_w = if maha <= cfg.imu_huber_mahalanobis {
            1.0
        } else {
            cfg.imu_huber_mahalanobis / maha
        };
        let w_info = info * huber_w;
        let h_loc = jac.transpose() * w_info * jac;
        let g_loc = jac.transpose() * (w_info * res);

        // Map local 24 columns -> global state indices (all kf_n poses are indexed at ord * 6)
        let mut map = [0_usize; 24];
        let p_i = ord * 6;
        let p_j = (ord + 1) * 6;
        for k in 0..6 {
            map[k] = p_i + k;
            map[6 + k] = p_j + k;
        }
        let v_i = vel_off + ord * 3;
        let v_j = vel_off + (ord + 1) * 3;
        for k in 0..3 {
            map[12 + k] = v_i + k;
            map[15 + k] = v_j + k;
            map[18 + k] = bg_off + k;
            map[21 + k] = ba_off + k;
        }

        for r in 0..24 {
            let gr = map[r];
            scratch.g_vec[gr] += g_loc[r];
            for c in 0..24 {
                let gc = map[c];
                scratch.s_mat[gr * dim + gc] += h_loc[(r, c)];
            }
        }
    }

    // Smooth bias priors (when FEJ marginalization is active, use lighter regularizers so
    // the exact coupled Schur prior governs bias covariance without over-pinning).
    let e_bg = bg - bg_prior;
    let e_ba = ba - ba_prior;
    let (w_bg, w_ba, w_ba0) = if has_marg {
        (cfg.bg_prior_weight * 0.25, cfg.ba_prior_weight * 0.25, 6.0)
    } else {
        (cfg.bg_prior_weight, cfg.ba_prior_weight, 25.0)
    };
    for d in 0..3 {
        scratch.s_mat[(bg_off + d) * dim + (bg_off + d)] += w_bg;
        scratch.g_vec[bg_off + d] += w_bg * e_bg[d];
        scratch.s_mat[(ba_off + d) * dim + (ba_off + d)] += w_ba + w_ba0;
        scratch.g_vec[ba_off + d] += w_ba * e_ba[d] + w_ba0 * ba[d];
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_joint_vi_cost(
    cand_poses: &[Pose3],
    cand_vels: &[Vector3<f64>],
    active_kf_slots: &[usize],
    kf_ids: &[u64],
    vi_states: &[KeyframeViState; LOCAL_BA_MAX_KFS],
    imu_infos: &[SMatrix<f64, 9, 9>; LOCAL_BA_MAX_KFS],
    landmarks: &[MapLandmark],
    cand_pts: &[Point3<f64>],
    lm_touched: &[u8],
    intr: PinholeRadTan,
    baseline_m: f64,
    t_body_from_rect0: &Pose3,
    gravity_w: Vector3<f64>,
    bg: Vector3<f64>,
    ba: Vector3<f64>,
    bg_prior: Vector3<f64>,
    ba_prior: Vector3<f64>,
    anchor_pose0: Pose3,
    marg: Option<&ViMargPrior>,
    vel_off: usize,
    bg_off: usize,
    ba_off: usize,
    cfg: ViBaConfig,
) -> f64 {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let mut total = 0.0_f64;

    for (lm_idx, lm) in landmarks.iter().enumerate() {
        if lm_touched[lm_idx] == 0 {
            continue;
        }
        let pt = cand_pts[lm_idx];
        for (ord, &slot) in active_kf_slots.iter().enumerate() {
            let obs = lm.kf_obs[slot];
            if obs.kf_id == 0 || obs.kf_id != kf_ids[ord] {
                continue;
            }
            let p_c = cand_poses[ord].transform_point(pt);
            if p_c.z <= cfg.visual.min_depth_m {
                return f64::INFINITY;
            }
            let inv_z = 1.0 / p_c.z;
            let ru = fx * p_c.x * inv_z + cx - obs.u_left;
            let rv = fy * p_c.y * inv_z + cy - obs.v_left;
            let err = if obs.has_stereo {
                let rur = fx * (p_c.x - baseline_m) * inv_z + cx - obs.u_right;
                (ru * ru + rv * rv + rur * rur).sqrt()
            } else {
                (ru * ru + rv * rv).sqrt()
            };
            let gain = if lm.is_anchored { 3.0 } else { 1.0 };
            let capped = err.min(cfg.visual.outlier_px);
            let d = cfg.visual.huber_delta_px;
            total += gain
                * if capped <= d {
                    0.5 * capped * capped
                } else {
                    d * (capped - 0.5 * d)
                };
        }
    }

    let kf_n = active_kf_slots.len();
    for ord in 0..(kf_n - 1) {
        let st_j = &vi_states[active_kf_slots[ord + 1]];
        if !st_j.has_preint || !(1e-3..=1.8).contains(&st_j.preint_from_prev.dt_sec) {
            continue;
        }
        let pr = &st_j.preint_from_prev;
        let res = eval_imu_residual_cam_frame(
            &cand_poses[ord],
            &cand_poses[ord + 1],
            cand_vels[ord],
            cand_vels[ord + 1],
            bg,
            ba,
            gravity_w,
            t_body_from_rect0,
            pr,
        );
        let info = imu_infos[ord];
        let maha = res.dot(&(info * res)).max(0.0).sqrt();
        let d = cfg.imu_huber_mahalanobis;
        total += if maha <= d {
            0.5 * maha * maha
        } else {
            d * (maha - 0.5 * d)
        };
    }

    let has_marg = marg.is_some_and(|m| m.active && m.keep_dim > 0);
    if let Some(m) = marg
        && has_marg
    {
        total += m.eval_cost_for(
            cand_poses, cand_vels, kf_ids, bg, ba, vel_off, bg_off, ba_off,
        );
    } else {
        let e0 = rp_domain::se3_log(&cand_poses[0].compose(&anchor_pose0.inverse()));
        total += 0.5 * 1e6 * e0.iter().map(|v| v * v).sum::<f64>();
    }

    let (w_bg, w_ba, w_ba0) = if has_marg {
        (cfg.bg_prior_weight * 0.25, cfg.ba_prior_weight * 0.25, 6.0)
    } else {
        (cfg.bg_prior_weight, cfg.ba_prior_weight, 25.0)
    };
    total += 0.5 * w_bg * (bg - bg_prior).norm_squared()
        + 0.5 * w_ba * (ba - ba_prior).norm_squared()
        + 0.5 * w_ba0 * ba.norm_squared();
    total
}
