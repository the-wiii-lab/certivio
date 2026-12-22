use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, se3_log};

use crate::imu_se23::eval_imu_factor_cam_frame;
use crate::local_ba::{KeyframeEntry, KfObservation, LOCAL_BA_MAX_KFS, LocalBaConfig, MapLandmark};
use crate::vi_ba::{KeyframeViState, ViBaConfig};

/// Maximum kept prior pose slots (`LOCAL_BA_MAX_KFS - 1 = 9`).
pub const MARG_MAX_KEEP_POSES: usize = LOCAL_BA_MAX_KFS - 1;
/// Marginalized state dimension: oldest pose (6) + oldest velocity (3).
pub const MARG_ELIM_DIM: usize = 9;
/// Maximum kept prior state dimension: 9 poses (54) + next velocity (3) + bg (3) + ba (3) = 63.
pub const MARG_MAX_KEEP_DIM: usize = MARG_MAX_KEEP_POSES * 6 + 3 + 6;
/// Maximum joint marginalization matrix dimension: 9 + 63 = 72.
pub const MARG_MAX_TOTAL_DIM: usize = MARG_ELIM_DIM + MARG_MAX_KEEP_DIM;

/// Zero-allocation First-Estimates-Jacobian (FEJ) Schur-complement marginalization prior
/// (Leutenegger IJRR 2015 / Usenko RA-L 2020) preserving historical visual-inertial
/// pose, velocity, and bias covariance across sliding-window keyframe evictions.
#[derive(Debug, Clone)]
pub struct ViMargPrior {
    pub active: bool,
    pub pose_count: usize,
    pub keep_dim: usize,
    pub pose_kf_ids: [u64; MARG_MAX_KEEP_POSES],
    pub pose_t_cw_lin: [Pose3; MARG_MAX_KEEP_POSES],
    pub has_vel: bool,
    pub vel_kf_id: u64,
    pub vel_lin: Vector3<f64>,
    pub bg_lin: Vector3<f64>,
    pub ba_lin: Vector3<f64>,
    /// Stored symmetric PSD Hessian `H_prior` (`keep_dim x keep_dim`, row-major).
    pub h_prior: Vec<f64>,
    /// Stored gradient `b_prior` at linearization point (`keep_dim`).
    pub b_prior: [f64; MARG_MAX_KEEP_DIM],
    pub total_marginalizations: u64,
    // Pre-allocated scratch buffers for zero-alloc Schur marginalization
    pub(crate) h_full: Vec<f64>,
    b_full: [f64; MARG_MAX_TOTAL_DIM],
    pub(crate) h_mm_inv_h_mk: Vec<f64>,
    dx_old: [f64; MARG_MAX_KEEP_DIM],
    b_old_shifted: [f64; MARG_MAX_KEEP_DIM],
}

impl ViMargPrior {
    #[must_use]
    pub fn new() -> Self {
        Self {
            active: false,
            pose_count: 0,
            keep_dim: 0,
            pose_kf_ids: [0; MARG_MAX_KEEP_POSES],
            pose_t_cw_lin: [Pose3::identity(); MARG_MAX_KEEP_POSES],
            has_vel: false,
            vel_kf_id: 0,
            vel_lin: Vector3::zeros(),
            bg_lin: Vector3::zeros(),
            ba_lin: Vector3::zeros(),
            h_prior: vec![0.0_f64; MARG_MAX_KEEP_DIM * MARG_MAX_KEEP_DIM],
            b_prior: [0.0; MARG_MAX_KEEP_DIM],
            total_marginalizations: 0,
            h_full: vec![0.0_f64; MARG_MAX_TOTAL_DIM * MARG_MAX_TOTAL_DIM],
            b_full: [0.0; MARG_MAX_TOTAL_DIM],
            h_mm_inv_h_mk: vec![0.0_f64; MARG_ELIM_DIM * MARG_MAX_KEEP_DIM],
            dx_old: [0.0; MARG_MAX_KEEP_DIM],
            b_old_shifted: [0.0; MARG_MAX_KEEP_DIM],
        }
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.pose_count = 0;
        self.keep_dim = 0;
        self.pose_kf_ids.fill(0);
        self.has_vel = false;
        self.vel_kf_id = 0;
        self.vel_lin = Vector3::zeros();
        self.bg_lin = Vector3::zeros();
        self.ba_lin = Vector3::zeros();
        self.h_prior.fill(0.0);
        self.b_prior.fill(0.0);
        self.total_marginalizations = 0;
    }

    /// Transforms FEJ linearization poses and velocity coherently under a rigid world shift
    /// `delta_w` (`T_wc' = delta_w * T_wc`, `T_cw' = T_cw * delta_w^-1`) so loop closures
    /// preserve the exact marginalization prior without gauge mismatch.
    pub fn apply_coherent_world_shift(&mut self, delta_w: &Pose3) {
        if !self.active {
            return;
        }
        let delta_w_inv = delta_w.inverse();
        let r_delta = delta_w.rotation_matrix();
        for p in 0..self.pose_count {
            self.pose_t_cw_lin[p] = self.pose_t_cw_lin[p].compose(&delta_w_inv);
        }
        self.vel_lin = r_delta * self.vel_lin;
    }

    /// Returns FEJ linearization pose for `kf_id` if already locked in the marginalization prior.
    #[must_use]
    pub fn fej_pose_for(&self, kf_id: u64) -> Option<Pose3> {
        if !self.active || kf_id == 0 {
            return None;
        }
        for p in 0..self.pose_count {
            if self.pose_kf_ids[p] == kf_id {
                return Some(self.pose_t_cw_lin[p]);
            }
        }
        None
    }

    /// Marginalizes the oldest keyframe `ordered_slots[0]` (`[xi_m(6), v_m(3)]`) via exact
    /// Schur complement BEFORE the ring buffer overwrites it.
    /// Zero double-counting: only ended (`!lm.active`) landmarks observed in `ordered_slots[0]`
    /// are marginalized and their `kf_obs` cleared; the evicted `IMU(0->1)` edge never recurs.
    #[allow(clippy::too_many_arguments)]
    pub fn marginalize_oldest_keyframe(
        &mut self,
        keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS],
        vi_states: &[KeyframeViState; LOCAL_BA_MAX_KFS],
        ordered_slots: &[usize],
        landmarks: &mut [MapLandmark],
        intr: PinholeRadTan,
        baseline_m: f64,
        t_body_from_rect0: &Pose3,
        gravity_w: Vector3<f64>,
        bg: Vector3<f64>,
        ba: Vector3<f64>,
        cfg: ViBaConfig,
    ) -> bool {
        let kf_n = ordered_slots.len();
        if !(2..=LOCAL_BA_MAX_KFS).contains(&kf_n) {
            return false;
        }
        let n_keep = kf_n - 1;
        let slot_m = ordered_slots[0];
        let slot_next = ordered_slots[1];
        let kf_m_id = keyframes[slot_m].kf_id;
        let kf_next_id = keyframes[slot_next].kf_id;
        if kf_m_id == 0 || kf_next_id == 0 {
            return false;
        }

        // State layout in h_full:
        // [0..6]: xi_m, [6..9]: v_m,
        // [9 .. 9+n_keep*6]: kept poses (ord=1..kf_n),
        // [keep_vel_off .. +3]: v_next (ord=1),
        // [keep_bg_off .. +3]: bg, [keep_ba_off .. +3]: ba
        let keep_vel_off = MARG_ELIM_DIM + n_keep * 6;
        let keep_bg_off = keep_vel_off + 3;
        let keep_ba_off = keep_bg_off + 3;
        let keep_dim = n_keep * 6 + 9;
        let total_dim = MARG_ELIM_DIM + keep_dim;

        self.h_full[..total_dim * total_dim].fill(0.0);
        self.b_full[..total_dim].fill(0.0);

        let mut kf_ids = [0_u64; LOCAL_BA_MAX_KFS];
        let mut eval_poses = [Pose3::identity(); LOCAL_BA_MAX_KFS];
        for (ord, &slot) in ordered_slots.iter().enumerate() {
            let id = keyframes[slot].kf_id;
            kf_ids[ord] = id;
            eval_poses[ord] = self.fej_pose_for(id).unwrap_or(keyframes[slot].t_cw);
        }

        // 1. Fold existing FEJ prior into h_full/b_full (or seed global gauge anchor on first marg)
        if self.active {
            self.fold_existing_prior(
                keyframes,
                vi_states,
                ordered_slots,
                bg,
                ba,
                keep_vel_off,
                keep_bg_off,
                keep_ba_off,
                total_dim,
            );
        } else {
            // First marginalization: anchor oldest keyframe 0 tightly as world gauge origin
            let gauge_w = 1e5_f64;
            for d in 0..6 {
                self.h_full[d * total_dim + d] += gauge_w;
            }
        }

        // 2. Add IMU factor (slot_m -> slot_next): residual at CURRENT state, Jacobian at FEJ state
        let st_next = &vi_states[slot_next];
        let dt_step = if st_next.has_preint
            && st_next.preint_from_prev.dt_sec >= 1e-3
            && st_next.preint_from_prev.dt_sec <= 1.8
        {
            let pr = &st_next.preint_from_prev;
            let (res, _) = eval_imu_factor_cam_frame(
                &keyframes[slot_m].t_cw,
                &keyframes[slot_next].t_cw,
                vi_states[slot_m].vel_w,
                vi_states[slot_next].vel_w,
                bg,
                ba,
                gravity_w,
                t_body_from_rect0,
                pr,
            );
            let (_, jac) = eval_imu_factor_cam_frame(
                &eval_poses[0],
                &eval_poses[1],
                vi_states[slot_m].vel_w,
                vi_states[slot_next].vel_w,
                bg,
                ba,
                gravity_w,
                t_body_from_rect0,
                pr,
            );
            let info = pr.information_matrix() * cfg.imu_info_scale;
            let maha = res.dot(&(info * res)).max(0.0).sqrt();
            let huber_w = if maha <= cfg.imu_huber_mahalanobis {
                1.0
            } else {
                cfg.imu_huber_mahalanobis / maha
            };
            let w_info = info * huber_w;
            let h_loc = jac.transpose() * w_info * jac;
            let g_loc = jac.transpose() * (w_info * res);

            // Local 24 cols -> h_full indices:
            // [0..6]=xi_m(0..6), [6..12]=xi_next(9..15), [12..15]=v_m(6..9),
            // [15..18]=v_next(keep_vel_off..+3), [18..21]=bg, [21..24]=ba
            let mut map = [0_usize; 24];
            for k in 0..6 {
                map[k] = k;
                map[6 + k] = MARG_ELIM_DIM + k;
            }
            for k in 0..3 {
                map[12 + k] = 6 + k;
                map[15 + k] = keep_vel_off + k;
                map[18 + k] = keep_bg_off + k;
                map[21 + k] = keep_ba_off + k;
            }
            for r in 0..24 {
                let gr = map[r];
                self.b_full[gr] += g_loc[r];
                for c in 0..24 {
                    let gc = map[c];
                    self.h_full[gr * total_dim + gc] += h_loc[(r, c)];
                }
            }
            pr.dt_sec
        } else {
            0.15
        };

        // 3. Marginalize ended landmarks (`!lm.active`) observed in `slot_m` via 3x3 Schur elim,
        // then clear their `kf_obs` so they are never double-counted in future BA solves.
        self.accumulate_marginalized_landmarks(
            keyframes,
            &eval_poses[..kf_n],
            ordered_slots,
            &kf_ids[..kf_n],
            landmarks,
            intr,
            baseline_m,
            cfg.visual,
            total_dim,
        );

        // 4. Schur complement eliminating `[xi_m(6), v_m(3)]` (0..9)
        let mut h_mm = SMatrix::<f64, 9, 9>::zeros();
        let mut b_m = SVector::<f64, 9>::zeros();
        for r in 0..MARG_ELIM_DIM {
            b_m[r] = self.b_full[r];
            for c in 0..MARG_ELIM_DIM {
                h_mm[(r, c)] =
                    0.5 * (self.h_full[r * total_dim + c] + self.h_full[c * total_dim + r]);
            }
            h_mm[(r, r)] += 1e-6 * (1.0 + h_mm[(r, r)].abs());
        }
        let Some(chol_mm) = h_mm.cholesky() else {
            return false;
        };
        let h_mm_inv = chol_mm.inverse();
        if !h_mm_inv.iter().all(|v| v.is_finite()) {
            return false;
        }

        // Compute M = H_mm^-1 * H_mk (9 x keep_dim) and v = H_mm^-1 * b_m (9)
        let h_mm_inv_bm = h_mm_inv * b_m;
        for c in 0..keep_dim {
            let gc = MARG_ELIM_DIM + c;
            for r in 0..MARG_ELIM_DIM {
                let mut s = 0.0_f64;
                for k in 0..MARG_ELIM_DIM {
                    s += h_mm_inv[(r, k)] * self.h_full[k * total_dim + gc];
                }
                self.h_mm_inv_h_mk[r * keep_dim + c] = s;
            }
        }

        // Write H_prior_new = H_kk - H_km * M, b_prior_new = b_k - H_km * (H_mm^-1 * b_m)
        for r in 0..keep_dim {
            let gr = MARG_ELIM_DIM + r;
            let mut br_corr = self.b_full[gr];
            for k in 0..MARG_ELIM_DIM {
                br_corr -= self.h_full[gr * total_dim + k] * h_mm_inv_bm[k];
            }
            if !br_corr.is_finite() {
                return false;
            }
            self.b_prior[r] = br_corr;

            for c in 0..keep_dim {
                let gc = MARG_ELIM_DIM + c;
                let mut v = self.h_full[gr * total_dim + gc];
                for k in 0..MARG_ELIM_DIM {
                    v -= self.h_full[gr * total_dim + k] * self.h_mm_inv_h_mk[k * keep_dim + c];
                }
                if !v.is_finite() {
                    return false;
                }
                self.h_prior[r * keep_dim + c] = v;
            }
        }

        // Symmetrize + mild physical bias random-walk forgetting (allows slow MEMS thermal drift)
        let rw_decay = (-0.08 * dt_step).exp().clamp(0.88, 0.995);
        let bias_start = keep_dim - 6;
        for r in 0..keep_dim {
            for c in r..keep_dim {
                let mut sym =
                    0.5 * (self.h_prior[r * keep_dim + c] + self.h_prior[c * keep_dim + r]);
                if r >= bias_start || c >= bias_start {
                    sym *= rw_decay;
                }
                self.h_prior[r * keep_dim + c] = sym;
                self.h_prior[c * keep_dim + r] = sym;
            }
            if self.h_prior[r * keep_dim + r] < 0.0 {
                self.h_prior[r * keep_dim + r] = 0.0;
            }
            if r >= bias_start {
                self.b_prior[r] *= rw_decay;
            }
        }

        // Cap prior scale if extreme outliers spike information beyond healthy double precision
        let mut max_diag = 0.0_f64;
        for r in 0..keep_dim {
            max_diag = max_diag.max(self.h_prior[r * keep_dim + r]);
        }
        if max_diag > 1e8 {
            let s = 1e8 / max_diag;
            for v in &mut self.h_prior[..keep_dim * keep_dim] {
                *v *= s;
            }
            for v in &mut self.b_prior[..keep_dim] {
                *v *= s;
            }
        }

        // Store updated FEJ linearization points for kept states
        self.pose_count = n_keep;
        self.keep_dim = keep_dim;
        for k in 0..n_keep {
            let slot = ordered_slots[k + 1];
            self.pose_kf_ids[k] = keyframes[slot].kf_id;
            self.pose_t_cw_lin[k] = keyframes[slot].t_cw;
        }
        self.has_vel = true;
        self.vel_kf_id = kf_next_id;
        self.vel_lin = vi_states[slot_next].vel_w;
        self.bg_lin = bg;
        self.ba_lin = ba;
        self.active = true;
        self.total_marginalizations = self.total_marginalizations.saturating_add(1);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_existing_prior(
        &mut self,
        keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS],
        vi_states: &[KeyframeViState; LOCAL_BA_MAX_KFS],
        ordered_slots: &[usize],
        bg: Vector3<f64>,
        ba: Vector3<f64>,
        keep_vel_off: usize,
        keep_bg_off: usize,
        keep_ba_off: usize,
        total_dim: usize,
    ) {
        let old_dim = self.keep_dim;
        let mut old_to_full = [usize::MAX; MARG_MAX_KEEP_DIM];
        self.dx_old[..old_dim].fill(0.0);

        for p in 0..self.pose_count {
            let pid = self.pose_kf_ids[p];
            if let Some((ord, &slot)) = ordered_slots
                .iter()
                .enumerate()
                .find(|&(_, &s)| keyframes[s].kf_id == pid)
            {
                let dst = if ord == 0 {
                    0
                } else {
                    MARG_ELIM_DIM + (ord - 1) * 6
                };
                let xi = se3_log(
                    &keyframes[slot]
                        .t_cw
                        .compose(&self.pose_t_cw_lin[p].inverse()),
                );
                for k in 0..6 {
                    old_to_full[p * 6 + k] = dst + k;
                    self.dx_old[p * 6 + k] = xi[k];
                }
            }
        }

        let old_vel_off = self.pose_count * 6;
        if self.has_vel {
            if keyframes[ordered_slots[0]].kf_id == self.vel_kf_id {
                let dv = vi_states[ordered_slots[0]].vel_w - self.vel_lin;
                for k in 0..3 {
                    old_to_full[old_vel_off + k] = 6 + k;
                    self.dx_old[old_vel_off + k] = dv[k];
                }
            } else if keyframes[ordered_slots[1]].kf_id == self.vel_kf_id {
                let dv = vi_states[ordered_slots[1]].vel_w - self.vel_lin;
                for k in 0..3 {
                    old_to_full[old_vel_off + k] = keep_vel_off + k;
                    self.dx_old[old_vel_off + k] = dv[k];
                }
            }
        }

        let old_bg_off = old_vel_off + 3;
        let old_ba_off = old_bg_off + 3;
        let dbg = bg - self.bg_lin;
        let dba = ba - self.ba_lin;
        for k in 0..3 {
            old_to_full[old_bg_off + k] = keep_bg_off + k;
            old_to_full[old_ba_off + k] = keep_ba_off + k;
            self.dx_old[old_bg_off + k] = dbg[k];
            self.dx_old[old_ba_off + k] = dba[k];
        }

        for r in 0..old_dim {
            let mut sum = self.b_prior[r];
            for c in 0..old_dim {
                sum += self.h_prior[r * old_dim + c] * self.dx_old[c];
            }
            self.b_old_shifted[r] = sum;
        }

        for r in 0..old_dim {
            let gr = old_to_full[r];
            if gr == usize::MAX {
                continue;
            }
            self.b_full[gr] += self.b_old_shifted[r];
            for (c, &gc) in old_to_full.iter().enumerate().take(old_dim) {
                if gc == usize::MAX {
                    continue;
                }
                self.h_full[gr * total_dim + gc] += self.h_prior[r * old_dim + c];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_marginalized_landmarks(
        &mut self,
        keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS],
        eval_poses: &[Pose3],
        ordered_slots: &[usize],
        kf_ids: &[u64],
        landmarks: &mut [MapLandmark],
        intr: PinholeRadTan,
        baseline_m: f64,
        cfg: LocalBaConfig,
        total_dim: usize,
    ) {
        let fx = intr.fx();
        let fy = intr.fy();
        let cx = intr.cx();
        let cy = intr.cy();
        let slot_m = ordered_slots[0];
        let kf_m_id = kf_ids[0];

        for lm in landmarks.iter_mut() {
            // Only marginalize ended landmarks (`!lm.active`) observed in `slot_m`
            // so still-tracked active landmarks are never double-counted.
            if lm.active || lm.is_anchored {
                continue;
            }
            if lm.kf_obs[slot_m].kf_id != kf_m_id {
                continue;
            }

            let mut h_ll = Matrix3::<f64>::zeros();
            let mut b_l = Vector3::<f64>::zeros();
            let mut obs_n = 0_usize;
            let mut full_offs = [0_usize; LOCAL_BA_MAX_KFS];
            let mut h_pp_list = [SMatrix::<f64, 6, 6>::zeros(); LOCAL_BA_MAX_KFS];
            let mut b_p_list = [SVector::<f64, 6>::zeros(); LOCAL_BA_MAX_KFS];
            let mut h_pl_list = [SMatrix::<f64, 6, 3>::zeros(); LOCAL_BA_MAX_KFS];

            for (ord, &slot) in ordered_slots.iter().enumerate() {
                let obs = lm.kf_obs[slot];
                if obs.kf_id == 0 || obs.kf_id != kf_ids[ord] {
                    continue;
                }
                // Textbook FEJ: residual evaluated at current state, Jacobian at FEJ pose
                let t_cw_cur = keyframes[slot].t_cw;
                let p_cur = t_cw_cur.transform_point(lm.world_pt);
                if p_cur.z <= cfg.min_depth_m || p_cur.z > cfg.max_depth_m * 1.5 {
                    continue;
                }
                let inv_zc = 1.0 / p_cur.z;
                let ru = fx * p_cur.x * inv_zc + cx - obs.u_left;
                let rv = fy * p_cur.y * inv_zc + cy - obs.v_left;
                let (err, rur) = if obs.has_stereo {
                    let r = fx * (p_cur.x - baseline_m) * inv_zc + cx - obs.u_right;
                    ((ru * ru + rv * rv + r * r).sqrt(), r)
                } else {
                    ((ru * ru + rv * rv).sqrt(), 0.0)
                };
                if err > cfg.outlier_px {
                    continue;
                }
                let w = if err <= cfg.huber_delta_px {
                    1.0
                } else {
                    cfg.huber_delta_px / err
                };
                let t_cw = eval_poses[ord];
                let p_c = t_cw.transform_point(lm.world_pt);
                if p_c.z <= cfg.min_depth_m {
                    continue;
                }
                let (x, y, z) = (p_c.x, p_c.y, p_c.z);
                let inv_z = 1.0 / z;
                let inv_z2 = inv_z * inv_z;
                let r_cw = t_cw.rotation_matrix();
                let jl_u = r_cw.transpose() * Vector3::new(fx * inv_z, 0.0, -fx * x * inv_z2);
                let jl_v = r_cw.transpose() * Vector3::new(0.0, fy * inv_z, -fy * y * inv_z2);
                let jp_u = SVector::<f64, 6>::from_column_slice(&[
                    -fx * x * y * inv_z2,
                    fx * (1.0 + x * x * inv_z2),
                    -fx * y * inv_z,
                    fx * inv_z,
                    0.0,
                    -fx * x * inv_z2,
                ]);
                let jp_v = SVector::<f64, 6>::from_column_slice(&[
                    -fy * (1.0 + y * y * inv_z2),
                    fy * x * y * inv_z2,
                    fy * x * inv_z,
                    0.0,
                    fy * inv_z,
                    -fy * y * inv_z2,
                ]);

                h_ll += (jl_u * jl_u.transpose() + jl_v * jl_v.transpose()) * w;
                b_l += (jl_u * ru + jl_v * rv) * w;
                let mut h_pp = (jp_u * jp_u.transpose() + jp_v * jp_v.transpose()) * w;
                let mut b_p = (jp_u * ru + jp_v * rv) * w;
                let mut h_pl = (jp_u * jl_u.transpose() + jp_v * jl_v.transpose()) * w;

                if obs.has_stereo {
                    let x_r = x - baseline_m;
                    let jl_ur =
                        r_cw.transpose() * Vector3::new(fx * inv_z, 0.0, -fx * x_r * inv_z2);
                    let jp_ur = SVector::<f64, 6>::from_column_slice(&[
                        -fx * x_r * y * inv_z2,
                        fx * (1.0 + x * x_r * inv_z2),
                        -fx * y * inv_z,
                        fx * inv_z,
                        0.0,
                        -fx * x_r * inv_z2,
                    ]);
                    h_ll += (jl_ur * jl_ur.transpose()) * w;
                    b_l += (jl_ur * rur) * w;
                    h_pp += (jp_ur * jp_ur.transpose()) * w;
                    b_p += (jp_ur * rur) * w;
                    h_pl += (jp_ur * jl_ur.transpose()) * w;
                }

                full_offs[obs_n] = if ord == 0 {
                    0
                } else {
                    MARG_ELIM_DIM + (ord - 1) * 6
                };
                h_pp_list[obs_n] = h_pp;
                b_p_list[obs_n] = b_p;
                h_pl_list[obs_n] = h_pl;
                obs_n += 1;
            }

            // Clear all window observations on this ended landmark -> guaranteed 0 double-counting
            lm.kf_obs = [KfObservation::default(); LOCAL_BA_MAX_KFS];
            if obs_n < 2 {
                continue;
            }

            for d in 0..3 {
                h_ll[(d, d)] += 1e-4;
            }
            let Some(chol_ll) = h_ll.cholesky() else {
                continue;
            };
            let inv_hll = chol_ll.inverse();
            if !inv_hll.iter().all(|v| v.is_finite()) {
                continue;
            }

            let mut w_list = [SMatrix::<f64, 6, 3>::zeros(); LOCAL_BA_MAX_KFS];
            for k in 0..obs_n {
                let off = full_offs[k];
                w_list[k] = h_pl_list[k] * inv_hll;
                let g_corr = b_p_list[k] - w_list[k] * b_l;
                for r in 0..6 {
                    self.b_full[off + r] += g_corr[r];
                    for c in 0..6 {
                        self.h_full[(off + r) * total_dim + (off + c)] += h_pp_list[k][(r, c)];
                    }
                }
            }
            for a in 0..obs_n {
                let off_a = full_offs[a];
                for b in 0..obs_n {
                    let off_b = full_offs[b];
                    let block = w_list[a] * h_pl_list[b].transpose();
                    for r in 0..6 {
                        for c in 0..6 {
                            self.h_full[(off_a + r) * total_dim + (off_b + c)] -= block[(r, c)];
                        }
                    }
                }
            }
        }
    }

    /// Assembles the FEJ marginalization prior directly into `VI-Schur-BA`'s `(s_mat, g_vec)`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_to_vi_ba(
        &self,
        poses: &[Pose3],
        vels: &[Vector3<f64>],
        kf_ids: &[u64],
        bg: Vector3<f64>,
        ba: Vector3<f64>,
        vel_off: usize,
        bg_off: usize,
        ba_off: usize,
        dim: usize,
        s_mat: &mut [f64],
        g_vec: &mut [f64],
    ) {
        if !self.active || self.keep_dim == 0 {
            return;
        }
        let pd = self.keep_dim;
        let mut map = [usize::MAX; MARG_MAX_KEEP_DIM];
        let mut dx = [0.0_f64; MARG_MAX_KEEP_DIM];
        self.build_ba_mapping(
            poses, vels, kf_ids, bg, ba, vel_off, bg_off, ba_off, &mut map, &mut dx,
        );

        for r in 0..pd {
            let gr = map[r];
            if gr == usize::MAX {
                continue;
            }
            let mut g_r = self.b_prior[r];
            for c in 0..pd {
                let h_rc = self.h_prior[r * pd + c];
                g_r += h_rc * dx[c];
                let gc = map[c];
                if gc != usize::MAX {
                    s_mat[gr * dim + gc] += h_rc;
                }
            }
            g_vec[gr] += g_r;
        }
    }

    /// Evaluates exact quadratic FEJ marginalization energy `0.5 * dx^T H dx + b^T dx`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn eval_cost_for(
        &self,
        poses: &[Pose3],
        vels: &[Vector3<f64>],
        kf_ids: &[u64],
        bg: Vector3<f64>,
        ba: Vector3<f64>,
        vel_off: usize,
        bg_off: usize,
        ba_off: usize,
    ) -> f64 {
        if !self.active || self.keep_dim == 0 {
            return 0.0;
        }
        let pd = self.keep_dim;
        let mut map = [usize::MAX; MARG_MAX_KEEP_DIM];
        let mut dx = [0.0_f64; MARG_MAX_KEEP_DIM];
        self.build_ba_mapping(
            poses, vels, kf_ids, bg, ba, vel_off, bg_off, ba_off, &mut map, &mut dx,
        );

        let mut quad = 0.0_f64;
        let mut lin = 0.0_f64;
        for r in 0..pd {
            if map[r] == usize::MAX {
                continue;
            }
            let mut h_dx = 0.0_f64;
            for c in 0..pd {
                if map[c] != usize::MAX {
                    h_dx += self.h_prior[r * pd + c] * dx[c];
                }
            }
            quad += dx[r] * h_dx;
            lin += self.b_prior[r] * dx[r];
        }
        0.5 * quad + lin
    }

    #[allow(clippy::too_many_arguments)]
    fn build_ba_mapping(
        &self,
        poses: &[Pose3],
        vels: &[Vector3<f64>],
        kf_ids: &[u64],
        bg: Vector3<f64>,
        ba: Vector3<f64>,
        vel_off: usize,
        bg_off: usize,
        ba_off: usize,
        map: &mut [usize; MARG_MAX_KEEP_DIM],
        dx: &mut [f64; MARG_MAX_KEEP_DIM],
    ) {
        for p in 0..self.pose_count {
            let pid = self.pose_kf_ids[p];
            if let Some((ord, _)) = kf_ids.iter().enumerate().find(|&(_, &id)| id == pid) {
                let xi = se3_log(&poses[ord].compose(&self.pose_t_cw_lin[p].inverse()));
                for k in 0..6 {
                    map[p * 6 + k] = ord * 6 + k;
                    dx[p * 6 + k] = xi[k];
                }
            }
        }
        let p_vel_off = self.pose_count * 6;
        if self.has_vel
            && let Some((ord, _)) = kf_ids
                .iter()
                .enumerate()
                .find(|&(_, &id)| id == self.vel_kf_id)
        {
            let dv = vels[ord] - self.vel_lin;
            for k in 0..3 {
                map[p_vel_off + k] = vel_off + ord * 3 + k;
                dx[p_vel_off + k] = dv[k];
            }
        }
        let p_bg_off = p_vel_off + 3;
        let p_ba_off = p_bg_off + 3;
        let dbg = bg - self.bg_lin;
        let dba = ba - self.ba_lin;
        for k in 0..3 {
            map[p_bg_off + k] = bg_off + k;
            map[p_ba_off + k] = ba_off + k;
            dx[p_bg_off + k] = dbg[k];
            dx[p_ba_off + k] = dba[k];
        }
    }
}

impl Default for ViMargPrior {
    fn default() -> Self {
        Self::new()
    }
}
