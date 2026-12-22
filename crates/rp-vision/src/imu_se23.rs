use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use rp_domain::{
    ImuSample, Pose3, TimestampNs, skew3, so3_exp, so3_left_jacobian_inv, so3_log,
    so3_right_jacobian, so3_right_jacobian_inv,
};

pub const GRAVITY_MAGNITUDE_M_S2: f64 = 9.81;

#[derive(Debug, Clone, Copy)]
pub struct ImuNoiseParams {
    pub gyro_noise_rad_s_sqrt_hz: f64,
    pub accel_noise_m_s2_sqrt_hz: f64,
    pub gyro_walk_rad_s2_sqrt_hz: f64,
    pub accel_walk_m_s3_sqrt_hz: f64,
}

impl Default for ImuNoiseParams {
    fn default() -> Self {
        // EuRoC VI-Sensor densities inflated for real MAV rotor vibration & camera-IMU jitter
        Self {
            gyro_noise_rad_s_sqrt_hz: 1.7e-4 * 6.0,
            accel_noise_m_s2_sqrt_hz: 2.0e-3 * 20.0,
            gyro_walk_rad_s2_sqrt_hz: 1.9e-5 * 4.0,
            accel_walk_m_s3_sqrt_hz: 3.0e-3 * 4.0,
        }
    }
}

/// On-manifold Forster TRO 2017 `SE_2(3)` IMU preintegration between two timestamps.
/// Zero heap allocations, exact midpoint analytical bias Jacobians, and 9x9 covariance.
#[derive(Debug, Clone, Copy)]
pub struct PreintegratedImu {
    pub dt_sec: f64,
    pub sample_count: u32,
    pub bg_lin: Vector3<f64>,
    pub ba_lin: Vector3<f64>,
    pub delta_r: Matrix3<f64>,
    pub delta_v: Vector3<f64>,
    pub delta_p: Vector3<f64>,
    pub j_r_bg: Matrix3<f64>,
    pub j_v_bg: Matrix3<f64>,
    pub j_v_ba: Matrix3<f64>,
    pub j_p_bg: Matrix3<f64>,
    pub j_p_ba: Matrix3<f64>,
    pub cov: SMatrix<f64, 9, 9>,
    pub last_gyro: Vector3<f64>,
    pub last_accel: Vector3<f64>,
    pub has_last_sample: bool,
    pub last_ts_ns: u64,
}

impl Default for PreintegratedImu {
    fn default() -> Self {
        Self::new(Vector3::zeros(), Vector3::zeros())
    }
}

impl PreintegratedImu {
    #[must_use]
    pub fn new(bg_lin: Vector3<f64>, ba_lin: Vector3<f64>) -> Self {
        Self {
            dt_sec: 0.0,
            sample_count: 0,
            bg_lin,
            ba_lin,
            delta_r: Matrix3::identity(),
            delta_v: Vector3::zeros(),
            delta_p: Vector3::zeros(),
            j_r_bg: Matrix3::zeros(),
            j_v_bg: Matrix3::zeros(),
            j_v_ba: Matrix3::zeros(),
            j_p_bg: Matrix3::zeros(),
            j_p_ba: Matrix3::zeros(),
            cov: SMatrix::zeros(),
            last_gyro: Vector3::zeros(),
            last_accel: Vector3::zeros(),
            has_last_sample: false,
            last_ts_ns: 0,
        }
    }

    pub fn reset(&mut self, bg_lin: Vector3<f64>, ba_lin: Vector3<f64>) {
        *self = Self::new(bg_lin, ba_lin);
    }

    pub fn integrate_segment(
        &mut self,
        w0_raw: Vector3<f64>,
        a0_raw: Vector3<f64>,
        w1_raw: Vector3<f64>,
        a1_raw: Vector3<f64>,
        dt: f64,
        noise: ImuNoiseParams,
    ) {
        if !(1e-6..=0.25).contains(&dt) {
            return;
        }
        let a0 = a0_raw - self.ba_lin;
        let a1 = a1_raw - self.ba_lin;
        let w_mid = 0.5 * (w0_raw + w1_raw) - self.bg_lin;
        let phi = w_mid * dt;
        let d_r = so3_exp(phi);
        let j_r = so3_right_jacobian(phi);

        let r0 = self.delta_r;
        let r1 = r0 * d_r;
        let a_w = 0.5 * (r0 * a0 + r1 * a1);

        // Exact midpoint bias Jacobian update (differentiated directly from a_w)
        let j_r_bg_0 = self.j_r_bg;
        let j_r_bg_1 = d_r.transpose() * j_r_bg_0 - j_r * dt;

        let da_w_dbg = -0.5 * (r0 * skew3(a0) * j_r_bg_0 + r1 * skew3(a1) * j_r_bg_1);
        let da_w_dba = -0.5 * (r0 + r1);

        let dt2_half = 0.5 * dt * dt;
        self.j_p_bg += self.j_v_bg * dt + da_w_dbg * dt2_half;
        self.j_p_ba += self.j_v_ba * dt + da_w_dba * dt2_half;
        self.j_v_bg += da_w_dbg * dt;
        self.j_v_ba += da_w_dba * dt;
        self.j_r_bg = j_r_bg_1;

        // Error-state 9x9 covariance propagation (order: [phi(0..3), v(3..6), p(6..9)])
        let mut f_mat = SMatrix::<f64, 9, 9>::identity();
        let fv_phi = -0.5 * (r0 * skew3(a0) + r1 * skew3(a1) * d_r.transpose()) * dt;
        let fp_phi = 0.5 * fv_phi * dt;
        let i3_dt = Matrix3::identity() * dt;
        f_mat
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&d_r.transpose());
        f_mat.fixed_view_mut::<3, 3>(3, 0).copy_from(&fv_phi);
        f_mat.fixed_view_mut::<3, 3>(6, 0).copy_from(&fp_phi);
        f_mat.fixed_view_mut::<3, 3>(6, 3).copy_from(&i3_dt);

        let sigma_g2 = (noise.gyro_noise_rad_s_sqrt_hz * noise.gyro_noise_rad_s_sqrt_hz) / dt;
        let sigma_a2 = (noise.accel_noise_m_s2_sqrt_hz * noise.accel_noise_m_s2_sqrt_hz) / dt;
        let g_phi = j_r * dt;
        let g_v = 0.5 * (r0 + r1) * dt;
        let g_p = 0.25 * (r0 + r1) * (dt * dt);

        let mut q_step = SMatrix::<f64, 9, 9>::zeros();
        let q_pp = (g_phi * g_phi.transpose()) * sigma_g2;
        let q_vv = (g_v * g_v.transpose()) * sigma_a2;
        let q_vp = (g_v * g_p.transpose()) * sigma_a2;
        let q_pos = (g_p * g_p.transpose()) * sigma_a2;
        q_step.fixed_view_mut::<3, 3>(0, 0).copy_from(&q_pp);
        q_step.fixed_view_mut::<3, 3>(3, 3).copy_from(&q_vv);
        q_step.fixed_view_mut::<3, 3>(3, 6).copy_from(&q_vp);
        q_step
            .fixed_view_mut::<3, 3>(6, 3)
            .copy_from(&q_vp.transpose());
        q_step.fixed_view_mut::<3, 3>(6, 6).copy_from(&q_pos);

        let next_cov = f_mat * self.cov * f_mat.transpose() + q_step;
        self.cov = 0.5 * (next_cov + next_cov.transpose());

        // Advance preintegrated states
        self.delta_p += self.delta_v * dt + a_w * dt2_half;
        self.delta_v += a_w * dt;
        self.delta_r = r1;
        self.dt_sec += dt;
        self.sample_count = self.sample_count.saturating_add(1);
    }

    pub fn integrate_interval(
        &mut self,
        t_start: TimestampNs,
        t_end: TimestampNs,
        samples: &[ImuSample],
        noise: ImuNoiseParams,
    ) {
        let t0_ns = t_start.raw();
        let t1_ns = t_end.raw();
        if t1_ns <= t0_ns || samples.is_empty() {
            return;
        }
        if samples.len() == 1 {
            let s = samples[0];
            let dt = ((t1_ns - t0_ns) as f64) * 1e-9;
            let w = Vector3::from(s.gyro_rad_s);
            let a = Vector3::from(s.accel_m_s2);
            self.integrate_segment(w, a, w, a, dt, noise);
            self.last_gyro = w;
            self.last_accel = a;
            self.last_ts_ns = t1_ns;
            self.has_last_sample = true;
            return;
        }

        for pair in samples.windows(2) {
            let s0 = pair[0];
            let s1 = pair[1];
            let a_ns = s0.timestamp.raw();
            let b_ns = s1.timestamp.raw();
            if b_ns <= t0_ns || a_ns >= t1_ns || b_ns <= a_ns {
                continue;
            }
            let seg_lo = a_ns.max(t0_ns);
            let seg_hi = b_ns.min(t1_ns);
            if seg_hi <= seg_lo {
                continue;
            }
            let span = (b_ns - a_ns) as f64;
            let f_lo = ((seg_lo - a_ns) as f64) / span;
            let f_hi = ((seg_hi - a_ns) as f64) / span;
            let w_a = Vector3::from(s0.gyro_rad_s);
            let w_b = Vector3::from(s1.gyro_rad_s);
            let a_a = Vector3::from(s0.accel_m_s2);
            let a_b = Vector3::from(s1.accel_m_s2);

            let w0 = w_a + (w_b - w_a) * f_lo;
            let w1 = w_a + (w_b - w_a) * f_hi;
            let a0 = a_a + (a_b - a_a) * f_lo;
            let a1 = a_a + (a_b - a_a) * f_hi;
            let dt = ((seg_hi - seg_lo) as f64) * 1e-9;
            self.integrate_segment(w0, a0, w1, a1, dt, noise);
            self.last_gyro = w1;
            self.last_accel = a1;
            self.last_ts_ns = seg_hi;
            self.has_last_sample = true;
        }
    }

    #[must_use]
    pub fn bias_corrected(
        &self,
        bg: Vector3<f64>,
        ba: Vector3<f64>,
    ) -> (Matrix3<f64>, Vector3<f64>, Vector3<f64>) {
        let dbg = bg - self.bg_lin;
        let dba = ba - self.ba_lin;
        let dr = self.delta_r * so3_exp(self.j_r_bg * dbg);
        let dv = self.delta_v + self.j_v_bg * dbg + self.j_v_ba * dba;
        let dp = self.delta_p + self.j_p_bg * dbg + self.j_p_ba * dba;
        (dr, dv, dp)
    }

    /// Predicts world-from-body pose and world velocity at end of interval from start state.
    #[must_use]
    pub fn predict_body_state(
        &self,
        t_wb_i: &Pose3,
        v_w_i: Vector3<f64>,
        gravity_w: Vector3<f64>,
        bg: Vector3<f64>,
        ba: Vector3<f64>,
    ) -> (Pose3, Vector3<f64>) {
        let dt = self.dt_sec;
        if dt <= 1e-6 {
            return (*t_wb_i, v_w_i);
        }
        let (dr, dv, dp) = self.bias_corrected(bg, ba);
        let r_i = t_wb_i.rotation_matrix();
        let p_i = t_wb_i.translation();
        let r_j = r_i * dr;
        let v_j = v_w_i + gravity_w * dt + r_i * dv;
        let p_j = p_i + v_w_i * dt + gravity_w * (0.5 * dt * dt) + r_i * dp;
        let pose_j = Pose3::from_rotation_matrix_and_translation(r_j, p_j).unwrap_or(*t_wb_i);
        (pose_j, v_j)
    }

    /// Computes regularized 9x9 information matrix W = Sigma^{-1} via Cholesky.
    #[must_use]
    pub fn information_matrix(&self) -> SMatrix<f64, 9, 9> {
        let mut c = self.cov;
        let dt = self.dt_sec.max(1e-3);
        let min_r = (1.5e-5_f64 * dt).max(1e-7);
        let min_v = (1e-3_f64 * dt).max(1e-6);
        let min_p = (1e-4_f64 * dt * dt).max(1e-7);
        for d in 0..3 {
            c[(d, d)] = c[(d, d)].max(min_r);
            c[(d + 3, d + 3)] = c[(d + 3, d + 3)].max(min_v);
            c[(d + 6, d + 6)] = c[(d + 6, d + 6)].max(min_p);
        }
        if let Some(chol) = c.cholesky() {
            let inv = chol.inverse();
            if inv.iter().all(|v| v.is_finite()) {
                return 0.5 * (inv + inv.transpose());
            }
        }
        let mut diag = SMatrix::<f64, 9, 9>::zeros();
        for d in 0..3 {
            diag[(d, d)] = 1.0 / c[(d, d)];
            diag[(d + 3, d + 3)] = 1.0 / c[(d + 3, d + 3)];
            diag[(d + 6, d + 6)] = 1.0 / c[(d + 6, d + 6)];
        }
        diag
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ViInitResult {
    pub valid: bool,
    pub gravity_w: Vector3<f64>,
    pub bg: Vector3<f64>,
    pub ba: Vector3<f64>,
    pub gravity_norm_raw: f64,
}

/// Closed-form stereo-aided Visual-Inertial initialization (metric scale = 1.0 known from stereo).
/// Solves gyro bias, world gravity vector ||g|| = 9.81, damped accel bias, and per-keyframe velocities.
#[must_use]
pub fn initialize_vi_from_stereo_window(
    body_poses_wb: &[Pose3],
    preints: &[PreintegratedImu],
    init_bg: Vector3<f64>,
    out_velocities: &mut [Vector3<f64>],
) -> ViInitResult {
    let k_n = body_poses_wb.len();
    let fail = ViInitResult {
        valid: false,
        gravity_w: Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2),
        bg: init_bg,
        ba: Vector3::zeros(),
        gravity_norm_raw: 0.0,
    };
    if k_n < 5 || preints.len() < k_n - 1 || out_velocities.len() < k_n {
        return fail;
    }

    // 1. Refine gyro bias via 3-iteration 3x3 Gauss-Newton against calibrated stereo rotations
    let mut bg = init_bg;
    for _ in 0..3 {
        let mut h = Matrix3::<f64>::identity() * 1e-2;
        let mut b = Vector3::<f64>::zeros();
        for i in 0..(k_n - 1) {
            let pr = &preints[i];
            if pr.dt_sec < 1e-3 {
                continue;
            }
            let (dr_corr, _, _) = pr.bias_corrected(bg, Vector3::zeros());
            let r_vis = body_poses_wb[i].rotation_matrix().transpose()
                * body_poses_wb[i + 1].rotation_matrix();
            let err = so3_log(&(dr_corr.transpose() * r_vis));
            // d(err)/d(bg) = -J_r_bg (first-order)
            let j = pr.j_r_bg;
            h += j.transpose() * j;
            b += j.transpose() * err;
        }
        if let Some(chol) = h.cholesky() {
            let step = chol.solve(&b);
            if step.iter().all(|v| v.is_finite()) && step.norm() < 0.25 {
                bg += step;
            }
        }
    }
    if (bg - init_bg).norm() > 0.20 {
        bg = init_bg;
    }

    // 2. Velocity-eliminated linear double-difference solve for world gravity vector g^W
    let mut a_sum = 0.0_f64;
    let mut g_rhs = Vector3::<f64>::zeros();
    let mut valid_triples = 0_usize;
    for i in 0..(k_n - 2) {
        let p1 = &preints[i];
        let p2 = &preints[i + 1];
        let dt1 = p1.dt_sec;
        let dt2 = p2.dt_sec;
        if dt1 < 0.02 || dt2 < 0.02 || dt1 > 2.5 || dt2 > 2.5 {
            continue;
        }
        let (_, dv1, dp1) = p1.bias_corrected(bg, Vector3::zeros());
        let (_, _, dp2) = p2.bias_corrected(bg, Vector3::zeros());
        let r0 = body_poses_wb[i].rotation_matrix();
        let r1 = body_poses_wb[i + 1].rotation_matrix();
        let x0 = body_poses_wb[i].translation();
        let x1 = body_poses_wb[i + 1].translation();
        let x2 = body_poses_wb[i + 2].translation();

        let coeff = 0.5 * dt1 * dt2 * (dt1 + dt2);
        let obs = dt1 * (x2 - x1) - dt2 * (x1 - x0) - (dt1 * dt2) * (r0 * dv1) - dt1 * (r1 * dp2)
            + dt2 * (r0 * dp1);
        a_sum += coeff * coeff;
        g_rhs += obs * coeff;
        valid_triples += 1;
    }
    if valid_triples < 3 || a_sum < 1e-8 {
        return fail;
    }
    let g_raw = g_rhs / a_sum;
    let g_norm = g_raw.norm();
    if !(7.5..=12.2).contains(&g_norm) {
        return ViInitResult {
            gravity_norm_raw: g_norm,
            ..fail
        };
    }

    // 3. Refine gravity direction (2-DoF tangent) + excitation-gated accel bias ba (3-DoF) in 5x5 GN
    // Under low rotational excitation (< 0.25 rad), ba is collinear with g_w so pin ba tightly.
    let mut max_rot_excite = 0.0_f64;
    let r_ref = body_poses_wb[0].rotation_matrix();
    for p in &body_poses_wb[1..k_n] {
        let ang = so3_log(&(r_ref.transpose() * p.rotation_matrix())).norm();
        if ang > max_rot_excite {
            max_rot_excite = ang;
        }
    }
    let ba_reg = if max_rot_excite >= 0.45 && k_n >= 8 {
        0.15
    } else {
        4.0
    };

    let mut g_w = g_raw * (GRAVITY_MAGNITUDE_M_S2 / g_norm);
    let mut ba = Vector3::<f64>::zeros();
    let mut last_res_rms = 0.0_f64;
    for _ in 0..6 {
        let (b1, b2) = tangent_basis(g_w);
        let mut h = SMatrix::<f64, 5, 5>::zeros();
        let mut rhs = SVector::<f64, 5>::zeros();
        for d in 0..3 {
            h[(2 + d, 2 + d)] = ba_reg;
            rhs[2 + d] = -ba_reg * ba[d];
        }
        h[(0, 0)] = 1e-4;
        h[(1, 1)] = 1e-4;
        let mut res_sq_sum = 0.0_f64;
        let mut res_cnt = 0_usize;

        for i in 0..(k_n - 2) {
            let p1 = &preints[i];
            let p2 = &preints[i + 1];
            let dt1 = p1.dt_sec;
            let dt2 = p2.dt_sec;
            if dt1 < 0.02 || dt2 < 0.02 || dt1 > 2.5 || dt2 > 2.5 {
                continue;
            }
            let (_, dv1, dp1) = p1.bias_corrected(bg, ba);
            let (_, _, dp2) = p2.bias_corrected(bg, ba);
            let r0 = body_poses_wb[i].rotation_matrix();
            let r1 = body_poses_wb[i + 1].rotation_matrix();
            let x0 = body_poses_wb[i].translation();
            let x1 = body_poses_wb[i + 1].translation();
            let x2 = body_poses_wb[i + 2].translation();

            let coeff = 0.5 * dt1 * dt2 * (dt1 + dt2);
            let inv_c = 1.0 / coeff;
            let res =
                (dt1 * (x2 - x1) - dt2 * (x1 - x0) - (dt1 * dt2) * (r0 * dv1) - dt1 * (r1 * dp2)
                    + dt2 * (r0 * dp1))
                    * inv_c
                    - g_w;
            res_sq_sum += res.norm_squared();
            res_cnt += 1;
            let j_ba = (-(dt1 * dt2) * (r0 * p1.j_v_ba) - dt1 * (r1 * p2.j_p_ba)
                + dt2 * (r0 * p1.j_p_ba))
                * inv_c;
            let mut j = SMatrix::<f64, 3, 5>::zeros();
            j.column_mut(0).copy_from(&(-b1));
            j.column_mut(1).copy_from(&(-b2));
            j.fixed_view_mut::<3, 3>(0, 2).copy_from(&j_ba);

            h += j.transpose() * j;
            rhs += -(j.transpose() * res);
        }
        if res_cnt > 0 {
            last_res_rms = (res_sq_sum / (res_cnt as f64)).sqrt();
        }
        if let Some(chol) = h.cholesky() {
            let dx = chol.solve(&rhs);
            if dx.iter().all(|v| v.is_finite()) {
                let g_next = g_w + b1 * dx[0] + b2 * dx[1];
                let gn = g_next.norm();
                if gn > 1.0 {
                    g_w = g_next * (GRAVITY_MAGNITUDE_M_S2 / gn);
                }
                let ba_next = ba + Vector3::new(dx[2], dx[3], dx[4]);
                if ba_next.norm() <= 0.65 {
                    ba = ba_next;
                }
            }
        }
    }
    if last_res_rms > 1.8 {
        return ViInitResult {
            gravity_norm_raw: g_norm,
            ..fail
        };
    }

    // 4. Recover per-keyframe metric velocities cleanly in closed form
    for i in 0..(k_n - 1) {
        let pr = &preints[i];
        let dt = pr.dt_sec.max(1e-3);
        let (_, _, dp) = pr.bias_corrected(bg, ba);
        let r_i = body_poses_wb[i].rotation_matrix();
        let x_i = body_poses_wb[i].translation();
        let x_next = body_poses_wb[i + 1].translation();
        out_velocities[i] = (x_next - x_i - g_w * (0.5 * dt * dt) - r_i * dp) / dt;
    }
    let last_pr = &preints[k_n - 2];
    let (_, dv_last, _) = last_pr.bias_corrected(bg, ba);
    out_velocities[k_n - 1] = out_velocities[k_n - 2]
        + g_w * last_pr.dt_sec
        + body_poses_wb[k_n - 2].rotation_matrix() * dv_last;

    ViInitResult {
        valid: true,
        gravity_w: g_w,
        bg,
        ba,
        gravity_norm_raw: g_norm,
    }
}

#[must_use]
fn tangent_basis(g_w: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let gn = g_w.normalize();
    let ref_v = if gn.x.abs() < 0.8 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let b1 = gn.cross(&ref_v).normalize();
    let b2 = gn.cross(&b1).normalize();
    (b1, b2)
}

/// Evaluates the 9D Forster TRO 2017 inertial residual `r = [r_R, r_v, r_p]` and its exact
/// analytical 9x24 Jacobian w.r.t. `[xi_cam_i(6), xi_cam_j(6), dv_i(3), dv_j(3), dbg(3), dba(3)]`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_imu_factor_cam_frame(
    t_cw_i: &Pose3,
    t_cw_j: &Pose3,
    v_w_i: Vector3<f64>,
    v_w_j: Vector3<f64>,
    bg: Vector3<f64>,
    ba: Vector3<f64>,
    gravity_w: Vector3<f64>,
    t_body_from_cam: &Pose3,
    preint: &PreintegratedImu,
) -> (SVector<f64, 9>, SMatrix<f64, 9, 24>) {
    let t_cb = t_body_from_cam.inverse();
    let r_bc = t_body_from_cam.rotation_matrix();
    let t_cb_vec = t_cb.translation();

    let t_wc_i = t_cw_i.inverse();
    let t_wc_j = t_cw_j.inverse();
    let r_wc_i = t_wc_i.rotation_matrix();
    let r_wc_j = t_wc_j.rotation_matrix();

    let t_wb_i = t_wc_i.compose(&t_cb);
    let t_wb_j = t_wc_j.compose(&t_cb);
    let r_i = t_wb_i.rotation_matrix();
    let r_j = t_wb_j.rotation_matrix();
    let p_i = t_wb_i.translation();
    let p_j = t_wb_j.translation();
    let r_i_t = r_i.transpose();
    let dt = preint.dt_sec;

    let (dr_hat, dv_hat, dp_hat) = preint.bias_corrected(bg, ba);

    let r_err = so3_log(&(dr_hat.transpose() * r_i_t * r_j));
    let v_rel = r_i_t * (v_w_j - v_w_i - gravity_w * dt);
    let p_rel = r_i_t * (p_j - p_i - v_w_i * dt - gravity_w * (0.5 * dt * dt));
    let v_err = v_rel - dv_hat;
    let p_err = p_rel - dp_hat;

    let mut res = SVector::<f64, 9>::zeros();
    res.fixed_rows_mut::<3>(0).copy_from(&r_err);
    res.fixed_rows_mut::<3>(3).copy_from(&v_err);
    res.fixed_rows_mut::<3>(6).copy_from(&p_err);

    // Chain-rule maps from camera-frame left perturbation xi_c = [dphi_c, drho_c] to body frame:
    // dphi_b = -R_bc * dphi_c,   dp_wb = R_wc * [t_cb]_x * dphi_c - R_wc * drho_c
    let dphib_dphic = -r_bc;
    let dp_i_dphic = r_wc_i * skew3(t_cb_vec);
    let dp_i_drhoc = -r_wc_i;
    let dp_j_dphic = r_wc_j * skew3(t_cb_vec);
    let dp_j_drhoc = -r_wc_j;

    let jr_inv = so3_right_jacobian_inv(r_err);
    let jl_inv = so3_left_jacobian_inv(r_err);

    let mut jac = SMatrix::<f64, 9, 24>::zeros();

    // Row 0..3: r_R
    let dr_dphib_i = -jr_inv * r_j.transpose() * r_i;
    let dr_dphib_j = jr_inv;
    let dr_dbg = -jl_inv * preint.j_r_bg;
    jac.fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(dr_dphib_i * dphib_dphic));
    jac.fixed_view_mut::<3, 3>(0, 6)
        .copy_from(&(dr_dphib_j * dphib_dphic));
    jac.fixed_view_mut::<3, 3>(0, 18).copy_from(&dr_dbg);

    // Row 3..6: r_v
    let dv_dphib_i = skew3(v_rel);
    jac.fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(dv_dphib_i * dphib_dphic));
    jac.fixed_view_mut::<3, 3>(3, 12).copy_from(&(-r_i_t));
    jac.fixed_view_mut::<3, 3>(3, 15).copy_from(&r_i_t);
    jac.fixed_view_mut::<3, 3>(3, 18)
        .copy_from(&(-preint.j_v_bg));
    jac.fixed_view_mut::<3, 3>(3, 21)
        .copy_from(&(-preint.j_v_ba));

    // Row 6..9: r_p
    let dp_dphib_i = skew3(p_rel);
    let j_rp_dphic_i = dp_dphib_i * dphib_dphic - r_i_t * dp_i_dphic;
    let j_rp_drhoc_i = -r_i_t * dp_i_drhoc;
    let j_rp_dphic_j = r_i_t * dp_j_dphic;
    let j_rp_drhoc_j = r_i_t * dp_j_drhoc;
    jac.fixed_view_mut::<3, 3>(6, 0).copy_from(&j_rp_dphic_i);
    jac.fixed_view_mut::<3, 3>(6, 3).copy_from(&j_rp_drhoc_i);
    jac.fixed_view_mut::<3, 3>(6, 6).copy_from(&j_rp_dphic_j);
    jac.fixed_view_mut::<3, 3>(6, 9).copy_from(&j_rp_drhoc_j);
    jac.fixed_view_mut::<3, 3>(6, 12).copy_from(&(-r_i_t * dt));
    jac.fixed_view_mut::<3, 3>(6, 18)
        .copy_from(&(-preint.j_p_bg));
    jac.fixed_view_mut::<3, 3>(6, 21)
        .copy_from(&(-preint.j_p_ba));

    (res, jac)
}

/// Fast residual-only 9D Forster TRO 2017 inertial evaluation for line-search cost checks
/// (bit-for-bit identical residual to `eval_imu_factor_cam_frame`, skips 9x24 Jacobian work).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_imu_residual_cam_frame(
    t_cw_i: &Pose3,
    t_cw_j: &Pose3,
    v_w_i: Vector3<f64>,
    v_w_j: Vector3<f64>,
    bg: Vector3<f64>,
    ba: Vector3<f64>,
    gravity_w: Vector3<f64>,
    t_body_from_cam: &Pose3,
    preint: &PreintegratedImu,
) -> SVector<f64, 9> {
    let t_cb = t_body_from_cam.inverse();
    let t_wb_i = t_cw_i.inverse().compose(&t_cb);
    let t_wb_j = t_cw_j.inverse().compose(&t_cb);
    let r_i = t_wb_i.rotation_matrix();
    let r_j = t_wb_j.rotation_matrix();
    let p_i = t_wb_i.translation();
    let p_j = t_wb_j.translation();
    let r_i_t = r_i.transpose();
    let dt = preint.dt_sec;

    let (dr_hat, dv_hat, dp_hat) = preint.bias_corrected(bg, ba);
    let r_err = so3_log(&(dr_hat.transpose() * r_i_t * r_j));
    let v_err = r_i_t * (v_w_j - v_w_i - gravity_w * dt) - dv_hat;
    let p_err = r_i_t * (p_j - p_i - v_w_i * dt - gravity_w * (0.5 * dt * dt)) - dp_hat;

    let mut res = SVector::<f64, 9>::zeros();
    res.fixed_rows_mut::<3>(0).copy_from(&r_err);
    res.fixed_rows_mut::<3>(3).copy_from(&v_err);
    res.fixed_rows_mut::<3>(6).copy_from(&p_err);
    res
}
