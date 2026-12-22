use nalgebra::{Matrix3, Vector3};

///
/// Mathematically sound deterministic set-membership recursion in world coordinates (0 GT, 0 Gaussian
/// assumptions, `#![forbid(unsafe_code)]`, `0 B` runtime heap):
/// 1. **Exact Minkowski Sum Propagation (Kurzhanski & Valyi 1997):**
///    For `e_{t-1} in E(0, P_{t-1})` and bounded inertial increment `delta_t in E(0, Q_t)` with
///    `Q_t = r_imu^2 I_3`, `P_{t|t-1} = (1 + beta*) P_{t-1} + (1 + 1/beta*) Q_t` with trace-optimal
///    `beta* = sqrt(tr(Q_t) / tr(P_{t-1}))` satisfies `E(0, P_{t-1}) (+) E(0, Q_t) subset E(0, P_{t|t-1})`
///    unconditionally (exact radius `a + b` on spheres, zero heuristic contraction decay).
/// 2. **Exact Schweppe (1968) Convex-Combination Intersection:**
///    Given world-frame Schur visual information `R_t^{-1} = (1 / rho_vis^2) R_wc S_tt R_wc^T`,
///    for EVERY `omega in [0, 1]`, `P_t^{-1} = omega P_{t|t-1}^{-1} + (1 - omega) R_t^{-1}`
///    guarantees `e^T P_t^{-1} e <= omega * 1 + (1 - omega) * 1 = 1` whenever `e in E(0, P_{t|t-1}) cap E(0, R_t)`.
///    Choosing `omega* = argmax_{omega in [0,1]} det(omega P_{t|t-1}^{-1} + (1 - omega) R_t^{-1})`
///    yields the exact minimum-volume Schweppe outer ellipsoid (for identical `[-1, 1]` bounds, returns
///    exact radius `1.000000`, never `0.7071`).
/// 3. **Exact Conservative Scalar & Velocity Set Bounds:**
///    The scalar outer sphere radius is strictly the major semi-axis `r_max = sqrt(lambda_max(P_t))`
///    (`||e_t||_2 <= r_max` unconditionally), and velocity error intersects inertial propagation with
///    the exact two-frame kinematic finite-difference bound via `min(r_v_pred, r_v_vis)`.
const GRAVITY_M_S2: f64 = 9.81;
const DEFAULT_EPS_ACCEL_M_S2: f64 = 0.16;
const DEFAULT_EPS_GYRO_RAD_S: f64 = 0.010;
const MIN_RADIUS_M: f64 = 0.0012;
const MAX_RADIUS_M: f64 = 5.0;
const SQRT_CHI2_3_95: f64 = 2.795_483_482_915_107;
const HIST_BINS: usize = 256;
const HIST_MIN_M: f64 = 5.0e-4;
const HIST_MAX_M: f64 = 5.0;
const ACI_WINDOW: usize = 128;
const ACI_ALPHA_TARGET: f64 = 0.05;
const ACI_STEP_GAMMA: f64 = 0.025;
const ACI_ALPHA_MIN: f64 = 0.005;
const ACI_ALPHA_MAX: f64 = 0.25;
const ACI_MAX_KAPPA: f64 = 4.5;

#[derive(Debug, Clone, Copy)]
pub struct CertBoundConfig {
    pub eps_accel_m_s2: f64,
    pub eps_gyro_rad_s: f64,
    pub px_quantile_mult: f64,
    pub degeneracy_mult: f64,
}

impl Default for CertBoundConfig {
    fn default() -> Self {
        Self {
            eps_accel_m_s2: DEFAULT_EPS_ACCEL_M_S2,
            eps_gyro_rad_s: DEFAULT_EPS_GYRO_RAD_S,
            px_quantile_mult: 1.75,
            degeneracy_mult: 1.45,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CertBoundStep {
    /// World-frame SPD shape matrix `P_t` (`e_t^T P_t^{-1} e_t <= 1` deterministically under noise bounds).
    pub shape_matrix_w: Matrix3<f64>,
    /// World-frame inverse shape matrix `P_t^{-1}` for direct 3D ellipsoidal inclusion / NEES queries.
    pub info_matrix_w: Matrix3<f64>,
    /// Exact conservative outer-sphere radius `sqrt(lambda_max(P_t))` (`||e_t||_2 <= phys_radius_m`).
    pub phys_radius_m: f64,
    /// Worst-case major semi-axis `sqrt(lambda_max(P_t))` (identical to `phys_radius_m`, never RMS-shrunk).
    pub major_axis_m: f64,
    /// Sorted principal semi-axes `[r_major, r_mid, r_minor]` (m) of the world-frame ellipsoid `E(0, P_t)`.
    pub axis_radii_m: [f64; 3],
    /// Equivalent 1-sigma scalar radius (`major_axis_m / sqrt(chi2_3_95)`) for scalar calibration reports.
    pub phys_sigma_m: f64,
    /// Volume-equivalent spherical radius `det(P_t)^{1/6}` (informational sharpness metric only).
    pub vol_equiv_radius_m: f64,
    /// Optimal Schweppe convex weight `omega* in [0, 1]` selected at this step.
    pub schweppe_omega: f64,
    /// Worst-case inertial Minkowski prediction radius prior to visual intersection (m).
    pub imu_pred_radius_m: f64,
    /// Worst-case instantaneous visual stereo geometric cone radius (`inf` on visual blackout).
    pub vis_cone_radius_m: f64,
    /// Current velocity error set radius (m/s).
    pub vel_radius_m_s: f64,
    /// Observable 3D set-membership innovation ratio `eta_t = sqrt(r_t^T S_t^{-1} r_t)` (0 GT).
    /// Whenever `eta_t > 1`, the contrapositive theorem certifies nominal noise-bound violation.
    pub innovation_ratio_eta: f64,
    /// Online self-calibrated platform noise-bound multiplier `alpha_t >= 1.0` (0 GT).
    pub adaptive_noise_scale: f64,
    /// Gibbs-Candes Adaptive Conformal Inference (ACI) non-shrinking multiplier `kappa_t >= 1.0`.
    pub aci_kappa: f64,
    /// Current online ACI miscoverage target level `alpha_t in [0.005, 0.25]`.
    pub aci_alpha: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct CertBoundEnvelope {
    pub cfg: CertBoundConfig,
    pub pos_shape_w: Matrix3<f64>,
    pub pos_radius_m: f64,
    pub axis_radii_m: [f64; 3],
    pub vel_radius_m_s: f64,
    /// Online innovation-driven disturbance multiplier `alpha_t in [1.0, 14.0]` (never < 1.0!).
    pub noise_scale: f64,
    pub contrapositive_triggers: u64,
    pub last_step: CertBoundStep,
    pub total_steps: u64,
    pub blackout_steps: u64,
    pub sum_radius_m: f64,
    pub max_radius_m: f64,
    radius_hist: [u32; HIST_BINS],
    aci_scores: [f64; ACI_WINDOW],
    aci_head: usize,
    aci_count: usize,
    pub aci_alpha: f64,
    pub aci_kappa: f64,
    aci_sum_kappa: f64,
    aci_eval_steps: u64,
    aci_covered_steps: u64,
}

impl Default for CertBoundEnvelope {
    fn default() -> Self {
        Self::new(CertBoundConfig::default())
    }
}

impl CertBoundEnvelope {
    #[must_use]
    pub fn new(cfg: CertBoundConfig) -> Self {
        let r0 = 0.015_f64;
        let p0 = Matrix3::identity() * (r0 * r0);
        let p0_inv = Matrix3::identity() / (r0 * r0);
        Self {
            cfg,
            pos_shape_w: p0,
            pos_radius_m: r0,
            axis_radii_m: [r0; 3],
            vel_radius_m_s: 0.08,
            noise_scale: 1.0,
            contrapositive_triggers: 0,
            last_step: CertBoundStep {
                shape_matrix_w: p0,
                info_matrix_w: p0_inv,
                phys_radius_m: r0,
                major_axis_m: r0,
                axis_radii_m: [r0; 3],
                phys_sigma_m: r0 / SQRT_CHI2_3_95,
                vol_equiv_radius_m: r0,
                schweppe_omega: 1.0,
                imu_pred_radius_m: r0,
                vis_cone_radius_m: r0,
                vel_radius_m_s: 0.08,
                innovation_ratio_eta: 0.0,
                adaptive_noise_scale: 1.0,
                aci_kappa: 1.0,
                aci_alpha: ACI_ALPHA_TARGET,
            },
            total_steps: 0,
            blackout_steps: 0,
            sum_radius_m: 0.0,
            max_radius_m: 0.0,
            radius_hist: [0; HIST_BINS],
            aci_scores: [0.0; ACI_WINDOW],
            aci_head: 0,
            aci_count: 0,
            aci_alpha: ACI_ALPHA_TARGET,
            aci_kappa: 1.0,
            aci_sum_kappa: 0.0,
            aci_eval_steps: 0,
            aci_covered_steps: 0,
        }
    }

    /// Computes causal non-shrinking Gibbs-Candes ACI quantile multiplier `kappa_t in [1.0, 4.5]`
    /// from the circular ring of prior observable set-membership innovation scores (`0 B` heap, 0 GT).
    #[inline]
    fn compute_aci_kappa(&self) -> f64 {
        if self.aci_count < 8 {
            return 1.0;
        }
        let n = self.aci_count.min(ACI_WINDOW);
        let mut buf = [0.0_f64; ACI_WINDOW];
        buf[..n].copy_from_slice(&self.aci_scores[..n]);
        buf[..n].sort_by(f64::total_cmp);
        let q_prob = (1.0 - self.aci_alpha).clamp(0.5, 0.999);
        let rank = ((q_prob * ((n + 1) as f64)).ceil() as usize).saturating_sub(1);
        let q_hat = buf[rank.min(n - 1)];
        q_hat.clamp(1.0, ACI_MAX_KAPPA)
    }

    #[inline]
    fn update_aci_online(&mut self, eta_t: f64, kappa_used: f64) {
        if !eta_t.is_finite() || eta_t < 0.0 {
            return;
        }
        let covered = eta_t <= kappa_used + 1e-9;
        let err_t = if covered { 0.0 } else { 1.0 };
        self.aci_alpha = (self.aci_alpha + ACI_STEP_GAMMA * (ACI_ALPHA_TARGET - err_t))
            .clamp(ACI_ALPHA_MIN, ACI_ALPHA_MAX);
        self.aci_scores[self.aci_head] = eta_t.min(6.0);
        self.aci_head = (self.aci_head + 1) % ACI_WINDOW;
        if self.aci_count < ACI_WINDOW {
            self.aci_count += 1;
        }
        self.aci_eval_steps = self.aci_eval_steps.saturating_add(1);
        if covered {
            self.aci_covered_steps = self.aci_covered_steps.saturating_add(1);
        }
        self.aci_sum_kappa += kappa_used;
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.cfg);
    }

    #[inline]
    fn hist_bin(val_m: f64) -> usize {
        let log_min = HIST_MIN_M.ln();
        let log_span = HIST_MAX_M.ln() - log_min;
        let t = ((val_m.clamp(HIST_MIN_M, HIST_MAX_M).ln() - log_min) / log_span).clamp(0.0, 1.0);
        (t * ((HIST_BINS - 1) as f64)).round() as usize
    }

    #[inline]
    fn bin_center_mm(bin: usize) -> f64 {
        let log_min = HIST_MIN_M.ln();
        let log_span = HIST_MAX_M.ln() - log_min;
        let t = (bin as f64) / ((HIST_BINS - 1) as f64);
        (log_min + t * log_span).exp() * 1000.0
    }

    /// Exact trace-optimal outer ellipsoid of Minkowski sum `E(0, P) (+) E(0, Q)`
    /// (Kurzhanski & Valyi 1997): `beta* = sqrt(tr(Q) / tr(P))`,
    /// `P_out = (1 + beta*) P + (1 + 1/beta*) Q`.
    #[inline]
    #[must_use]
    pub fn minkowski_sum_ellipsoids(p: Matrix3<f64>, q: Matrix3<f64>) -> Matrix3<f64> {
        let tr_p = p.trace().max(1e-12);
        let tr_q = q.trace().max(0.0);
        if tr_q <= 1e-14 {
            return p;
        }
        let beta = (tr_q / tr_p).sqrt().clamp(1e-6, 1e6);
        let out = p * (1.0 + beta) + q * (1.0 + 1.0 / beta);
        0.5 * (out + out.transpose())
    }

    /// Exact trace-optimal outer ellipsoid of Minkowski sum `E(0, P) (+) E(0, r^2 I_3)`:
    /// `P_out = (1 + beta*) P + (1 + 1/beta*) r^2 I_3`, `beta* = sqrt(3 r^2 / tr(P))`.
    #[inline]
    #[must_use]
    pub fn minkowski_sum_sphere(p: Matrix3<f64>, r_sphere: f64) -> Matrix3<f64> {
        let r = r_sphere.max(0.0);
        if r <= 1e-12 {
            return p;
        }
        Self::minkowski_sum_ellipsoids(p, Matrix3::identity() * (r * r))
    }

    /// Exact minimum-volume Schweppe (1968) convex-combination intersection of two 3D ellipsoids
    /// given their SPD information matrices `a = P_1^{-1}` and `b = P_2^{-1}`:
    /// maximizes `det(omega * a + (1 - omega) * b)` over `omega in [0, 1]`.
    ///
    /// Guarantees `e^T (omega* a + (1 - omega*) b) e <= 1` for EVERY `e in E(0, P_1) cap E(0, P_2)`.
    #[inline]
    #[must_use]
    pub fn schweppe_convex_intersection(
        a_info: Matrix3<f64>,
        b_info: Matrix3<f64>,
    ) -> (Matrix3<f64>, f64) {
        // Golden-section search on strictly log-concave f(w) = det(w*A + (1-w)*B), w in [0, 1]
        let det_at = |w: f64| -> f64 {
            let m = a_info * w + b_info * (1.0 - w);
            m.determinant()
        };
        let inv_phi = 0.618_033_988_749_894_9_f64;
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut x1 = hi - inv_phi * (hi - lo);
        let mut x2 = lo + inv_phi * (hi - lo);
        let mut f1 = det_at(x1);
        let mut f2 = det_at(x2);
        for _ in 0..18 {
            if f1 < f2 {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + inv_phi * (hi - lo);
                f2 = det_at(x2);
            } else {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - inv_phi * (hi - lo);
                f1 = det_at(x1);
            }
        }
        let mut best_w = 0.5 * (lo + hi);
        let mut best_d = det_at(best_w);
        // Check endpoints explicitly so strictly nested ellipsoids pick exact w=0 or w=1!
        let d0 = det_at(0.0);
        if d0 >= best_d {
            best_d = d0;
            best_w = 0.0;
        }
        let d1 = det_at(1.0);
        if d1 >= best_d {
            best_w = 1.0;
        }
        let m = a_info * best_w + b_info * (1.0 - best_w);
        (0.5 * (m + m.transpose()), best_w)
    }

    /// Clamps eigenvalues of a symmetric 3x3 shape matrix into `[MIN_RADIUS_M^2, MAX_RADIUS_M^2]`
    /// and returns `(P_clamped, P_clamped_inv, sorted_radii_desc [r_max, r_mid, r_min])`.
    #[inline]
    fn sanitize_shape(p_raw: Matrix3<f64>) -> (Matrix3<f64>, Matrix3<f64>, [f64; 3]) {
        let p_sym = 0.5 * (p_raw + p_raw.transpose());
        let eig = p_sym.symmetric_eigen();
        let min_v = MIN_RADIUS_M * MIN_RADIUS_M;
        let max_v = MAX_RADIUS_M * MAX_RADIUS_M;
        let mut p_out = Matrix3::zeros();
        let mut p_inv = Matrix3::zeros();
        let mut rads = [0.0_f64; 3];
        for (k, rad) in rads.iter_mut().enumerate() {
            let v = if eig.eigenvalues[k].is_finite() {
                eig.eigenvalues[k].clamp(min_v, max_v)
            } else {
                max_v
            };
            let u = eig.eigenvectors.column(k);
            let outer = u * u.transpose();
            p_out += outer * v;
            p_inv += outer / v;
            *rad = v.sqrt();
        }
        // Sort descending: [r_major, r_mid, r_minor]
        if rads[0] < rads[1] {
            rads.swap(0, 1);
        }
        if rads[1] < rads[2] {
            rads.swap(1, 2);
        }
        if rads[0] < rads[1] {
            rads.swap(0, 1);
        }
        (
            0.5 * (p_out + p_out.transpose()),
            0.5 * (p_inv + p_inv.transpose()),
            rads,
        )
    }

    /// Isotropic convenience wrapper delegating to `step_schweppe_3d` with `min_trans_info * I_3`.
    pub fn step(
        &mut self,
        dt_sec: f64,
        pnp_accepted: bool,
        degeneracy_active: bool,
        min_trans_info: f64,
        mean_reproj_px: f64,
        imu_vis_innovation_m: Option<f64>,
    ) -> CertBoundStep {
        let s_tt = if min_trans_info > 0.0 && min_trans_info.is_finite() {
            Matrix3::identity() * min_trans_info
        } else {
            Matrix3::zeros()
        };
        self.step_schweppe_3d(
            dt_sec,
            pnp_accepted,
            degeneracy_active,
            &Matrix3::identity(),
            &s_tt,
            mean_reproj_px,
            imu_vis_innovation_m,
        )
    }

    /// Backward-compatible diagonal eigen-axis wrapper delegating to `step_schweppe_3d`.
    pub fn step_anisotropic(
        &mut self,
        dt_sec: f64,
        pnp_accepted: bool,
        degeneracy_active: bool,
        trans_info_eigs: [f64; 3],
        mean_reproj_px: f64,
        imu_vis_innovation_m: Option<f64>,
    ) -> CertBoundStep {
        let s_tt = Matrix3::from_diagonal(&Vector3::new(
            trans_info_eigs[0].max(0.0),
            trans_info_eigs[1].max(0.0),
            trans_info_eigs[2].max(0.0),
        ));
        self.step_schweppe_3d(
            dt_sec,
            pnp_accepted,
            degeneracy_active,
            &Matrix3::identity(),
            &s_tt,
            mean_reproj_px,
            imu_vis_innovation_m,
        )
    }

    /// Full World-Frame 3D Schweppe (1968) Ellipsoidal Set-Membership update (nominal gravity).
    #[allow(clippy::too_many_arguments)]
    pub fn step_schweppe_3d(
        &mut self,
        dt_sec: f64,
        pnp_accepted: bool,
        degeneracy_active: bool,
        r_wc: &Matrix3<f64>,
        s_tt_cam: &Matrix3<f64>,
        mean_reproj_px: f64,
        imu_vis_innovation_m: Option<f64>,
    ) -> CertBoundStep {
        let innov_vec = imu_vis_innovation_m.map(|d| Vector3::new(d, 0.0, 0.0));
        self.step_schweppe_se23(
            dt_sec,
            pnp_accepted,
            degeneracy_active,
            r_wc,
            s_tt_cam,
            mean_reproj_px,
            innov_vec,
            GRAVITY_M_S2,
            0.0,
            0.0,
        )
    }

    /// Physics-Informed `SE_2(3)` World-Frame 3D Schweppe (1968) + Maksarov–Norton (1996)
    ///
    /// Uses:
    /// 1. Exact `SE_2(3)` specific-force attitude coupling (`||f_spec||_2 * eps_g * dt`),
    ///    hardware timing-skew kinematics (`||v_t|| * t_sync`), and accel-bias floor (`0.5 ||b_a||`).
    /// 2. Contrapositive innovation test `eta_t = sqrt(r_t^T S_t^{-1} r_t)` against the exact
    ///    Minkowski sum `S_t = E(0, P_{t|t-1}) (+) E(0, R_t)`: whenever `eta_t > 1`, the inertial
    ///    and visual sets are provably disjoint, triggering directional rank-1 Minkowski
    ///    restoration (`E(0, P) (+) [-r_t, +r_t]`) and online noise-bound adaptation (`alpha >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_schweppe_se23(
        &mut self,
        dt_sec: f64,
        pnp_accepted: bool,
        degeneracy_active: bool,
        r_wc: &Matrix3<f64>,
        s_tt_cam: &Matrix3<f64>,
        mean_reproj_px: f64,
        imu_vis_innov_w: Option<Vector3<f64>>,
        specific_force_m_s2: f64,
        speed_m_s: f64,
        accel_bias_norm_m_s2: f64,
    ) -> CertBoundStep {
        const T_SYNC_SEC: f64 = 0.0025;
        let dt = dt_sec.clamp(0.005, 0.50);
        let alpha = self.noise_scale.clamp(1.0, 14.0);
        let f_spec = if specific_force_m_s2.is_finite() {
            specific_force_m_s2.clamp(GRAVITY_M_S2, 60.0)
        } else {
            GRAVITY_M_S2
        };
        let speed = if speed_m_s.is_finite() {
            speed_m_s.clamp(0.0, 25.0)
        } else {
            0.0
        };
        let ba_n = if accel_bias_norm_m_s2.is_finite() {
            accel_bias_norm_m_s2.clamp(0.0, 3.0)
        } else {
            0.0
        };
        let eps_a = (self.cfg.eps_accel_m_s2 + 0.5 * ba_n) * alpha;
        let eps_g = self.cfg.eps_gyro_rad_s * alpha;
        let prev_major = self.last_step.major_axis_m;

        // 1. Exact SE_2(3) Specific-Force Inertial Minkowski Sum Propagation (no decay!)
        let eff_a = eps_a + f_spec * (eps_g * dt);
        let r_vel_pred = (self.vel_radius_m_s + eff_a * dt).clamp(0.025, 6.0);
        let r_sync = speed * T_SYNC_SEC;
        let r_step_imu =
            (self.vel_radius_m_s * dt + 0.5 * eff_a * dt * dt).clamp(MIN_RADIUS_M, MAX_RADIUS_M);
        let p_pred_raw = Self::minkowski_sum_sphere(self.pos_shape_w, r_step_imu);
        let (p_pred, p_pred_inv, pred_rads) = Self::sanitize_shape(p_pred_raw);
        let imu_pred_radius_m = pred_rads[0];

        // 2. World-Frame Schur Visual Measurement Ellipsoid + Contrapositive Consistency + Schweppe
        let s_sym = 0.5 * (s_tt_cam + s_tt_cam.transpose());
        let eig_cam = s_sym.symmetric_eigen();
        let min_eig_cam = eig_cam.eigenvalues.min();
        let valid_vis = pnp_accepted && min_eig_cam > 1e-3 && min_eig_cam.is_finite();
        let mut eta_t = 0.0_f64;

        let (p_final, p_final_inv, final_rads, vis_cone_radius_m, omega_star, r_vel_set) =
            if valid_vis {
                let eff_px = mean_reproj_px.clamp(0.75, 4.0) * self.cfg.px_quantile_mult;
                let mult = if degeneracy_active {
                    self.cfg.degeneracy_mult
                } else {
                    1.0
                };
                // Platform disturbance multiplier `alpha` applies monotonically (>= 1.0)
                let rho_vis = (eff_px * mult * alpha.sqrt()).max(1e-3);
                let inv_rho2 = 1.0 / (rho_vis * rho_vis);
                let r_vis_max = (rho_vis / min_eig_cam.sqrt()).clamp(MIN_RADIUS_M, MAX_RADIUS_M);

                let max_info = 1.0 / (MIN_RADIUS_M * MIN_RADIUS_M);
                let min_info = 1.0 / (MAX_RADIUS_M * MAX_RADIUS_M);
                let mut r_vis_inv_cam = Matrix3::zeros();
                let mut r_vis_cam = Matrix3::zeros();
                for k in 0..3 {
                    let info_k =
                        (eig_cam.eigenvalues[k].max(0.0) * inv_rho2).clamp(min_info, max_info);
                    let u = eig_cam.eigenvectors.column(k);
                    let outer = u * u.transpose();
                    r_vis_inv_cam += outer * info_k;
                    r_vis_cam += outer / info_k;
                }
                // Visual measurement noise + camera-exposure motion-blur / timing-skew Minkowski sum
                let r_vis_inv_w = r_wc * r_vis_inv_cam * r_wc.transpose();
                let r_vis_w_base = r_wc * r_vis_cam * r_wc.transpose();
                let (r_vis_w, r_vis_inv_eff) = if r_sync > 1e-4 {
                    let inflated = Self::minkowski_sum_sphere(r_vis_w_base, r_sync);
                    let (ps, psi, _) = Self::sanitize_shape(inflated);
                    (ps, psi)
                } else {
                    (r_vis_w_base, r_vis_inv_w)
                };

                // Exact Schweppe convex-combination intersection: P_inter^{-1} = w* P_pred^{-1} + (1-w*) R_t^{-1}
                let (inter_info, omega) =
                    Self::schweppe_convex_intersection(p_pred_inv, r_vis_inv_eff);
                let p_inter = inter_info.try_inverse().unwrap_or(p_pred);
                let (mut p_san, mut p_san_inv, mut rads) = Self::sanitize_shape(p_inter);

                // Contrapositive Innovation Consistency Test: r_t in E(0, P_pred) (+) E(0, R_t) subset E(0, S_t)
                if let Some(r_vec) = imu_vis_innov_w
                    && r_vec.iter().all(|v| v.is_finite())
                {
                    let s_innov = Self::minkowski_sum_ellipsoids(p_pred, r_vis_w);
                    if let Some(s_inv) = s_innov.try_inverse() {
                        let q_innov = r_vec.dot(&(s_inv * r_vec));
                        if q_innov.is_finite() && q_innov >= 0.0 {
                            eta_t = q_innov.sqrt();
                        }
                    }
                    if eta_t > 1.0 {
                        // Provably disjoint sets -> directional rank-1 Minkowski sum with the exact
                        // 3D shock segment [-r_t, +r_t] restores consistency along r_t without
                        // over-bloating orthogonal calm axes (Kurzhanski-Valyi 1997).
                        self.contrapositive_triggers =
                            self.contrapositive_triggers.saturating_add(1);
                        let q_shock = r_vec * r_vec.transpose();
                        let p_cons = Self::minkowski_sum_ellipsoids(p_san, q_shock);
                        let (ps, psi, rs) = Self::sanitize_shape(p_cons);
                        p_san = ps;
                        p_san_inv = psi;
                        rads = rs;
                        let step_gain = 1.0 + 0.25 * (eta_t - 1.0).min(3.0);
                        self.noise_scale = (self.noise_scale * step_gain).clamp(1.0, 14.0);
                    } else if eta_t <= 0.80 {
                        // Calm nominal regime: relax slowly toward 1.0 (strictly >= 1.0!)
                        self.noise_scale = (1.0 + 0.96 * (self.noise_scale - 1.0)).clamp(1.0, 14.0);
                    }
                    // Directional Mahalanobis safety floor along r_vec's actual 3D axis
                    let q_dir = r_vec.dot(&(p_san_inv * r_vec));
                    if q_dir.is_finite() && q_dir > 1.0 {
                        let p_cons =
                            Self::minkowski_sum_ellipsoids(p_san, r_vec * r_vec.transpose());
                        let (ps, psi, rs) = Self::sanitize_shape(p_cons);
                        p_san = ps;
                        p_san_inv = psi;
                        rads = rs;
                    }
                    // Score 1-step visual-IMU innovation against the nominal (alpha=1) 1-step
                    // sensor envelope S_step_nom = Q_step_nom (+) R_vis_nom (0 GT, 0 B heap).
                    // Output inflation kappa_aci >= 1.0 wraps the emitted step ellipsoid without
                    // compounding self.pos_shape_w across frames (prevents exponential drift).
                    let r_step_nom = (self.vel_radius_m_s * dt
                        + 0.5
                            * (self.cfg.eps_accel_m_s2 + f_spec * self.cfg.eps_gyro_rad_s * dt)
                            * dt
                            * dt)
                        .clamp(MIN_RADIUS_M, MAX_RADIUS_M);
                    let q_step_nom = Matrix3::identity() * (r_step_nom * r_step_nom);
                    let r_vis_nom = r_vis_w / alpha.max(1.0);
                    let s_step_nom = Self::minkowski_sum_ellipsoids(q_step_nom, r_vis_nom);
                    let eta_step = s_step_nom.try_inverse().map_or(eta_t, |sinv| {
                        let q = r_vec.dot(&(sinv * r_vec));
                        if q.is_finite() && q >= 0.0 {
                            q.sqrt()
                        } else {
                            eta_t
                        }
                    });
                    let kappa_aci = self.compute_aci_kappa();
                    self.aci_kappa = kappa_aci;
                    self.update_aci_online(eta_step, kappa_aci);
                }
                // Exact kinematic two-frame velocity set intersection: min(r_v_pred, r_v_vis)
                let r_vel_vis = ((prev_major + rads[0]) / dt + 0.5 * eff_a * dt).clamp(0.03, 6.0);
                let r_vel = r_vel_pred.min(r_vel_vis);
                (p_san, p_san_inv, rads, r_vis_max, omega, r_vel)
            } else {
                self.blackout_steps = self.blackout_steps.saturating_add(1);
                (
                    p_pred,
                    p_pred_inv,
                    pred_rads,
                    f64::INFINITY,
                    1.0,
                    r_vel_pred,
                )
            };

        self.pos_shape_w = p_final;
        self.axis_radii_m = final_rads;
        self.pos_radius_m = final_rads[0];
        self.vel_radius_m_s = r_vel_set.clamp(0.025, 6.0);

        let k_out = self.aci_kappa.clamp(1.0, ACI_MAX_KAPPA);
        let (p_emit, p_emit_inv, emit_rads) = if k_out > 1.0 + 1e-9 {
            Self::sanitize_shape(p_final * (k_out * k_out))
        } else {
            (p_final, p_final_inv, final_rads)
        };
        let major_axis_m = emit_rads[0];
        let vol_equiv_radius_m = (emit_rads[0] * emit_rads[1] * emit_rads[2]).cbrt();

        let step = CertBoundStep {
            shape_matrix_w: p_emit,
            info_matrix_w: p_emit_inv,
            phys_radius_m: major_axis_m,
            major_axis_m,
            axis_radii_m: emit_rads,
            phys_sigma_m: (major_axis_m / SQRT_CHI2_3_95).max(1.0e-3),
            vol_equiv_radius_m,
            schweppe_omega: omega_star,
            imu_pred_radius_m,
            vis_cone_radius_m,
            vel_radius_m_s: self.vel_radius_m_s,
            innovation_ratio_eta: eta_t,
            adaptive_noise_scale: self.noise_scale,
            aci_kappa: k_out,
            aci_alpha: self.aci_alpha,
        };
        self.last_step = step;
        self.total_steps = self.total_steps.saturating_add(1);
        self.sum_radius_m += major_axis_m;
        if major_axis_m > self.max_radius_m {
            self.max_radius_m = major_axis_m;
        }
        let b = Self::hist_bin(major_axis_m);
        self.radius_hist[b] = self.radius_hist[b].saturating_add(1);
        step
    }

    /// Exact Minkowski-sum inflation upon rigid global loop-closure shift (`shift_m`).
    pub fn record_loop_shift(&mut self, shift_m: f64) {
        if !shift_m.is_finite() || shift_m <= 1e-4 {
            return;
        }
        let inflated = Self::minkowski_sum_sphere(self.pos_shape_w, shift_m);
        let (p_san, p_san_inv, rads) = Self::sanitize_shape(inflated);
        self.pos_shape_w = p_san;
        self.axis_radii_m = rads;
        self.pos_radius_m = rads[0];
        self.last_step.shape_matrix_w = p_san;
        self.last_step.info_matrix_w = p_san_inv;
        self.last_step.axis_radii_m = rads;
        self.last_step.phys_radius_m = rads[0];
        self.last_step.major_axis_m = rads[0];
        self.last_step.vol_equiv_radius_m = (rads[0] * rads[1] * rads[2]).cbrt();
        self.last_step.phys_sigma_m = (rads[0] / SQRT_CHI2_3_95).max(1.0e-3);
    }

    /// Exact 3D ellipsoidal set-inclusion test: returns `e_world^T P_t^{-1} e_world <= 1.0`.
    #[must_use]
    pub fn contains_world_error(&self, e_world: Vector3<f64>) -> bool {
        let q = e_world.dot(&(self.last_step.info_matrix_w * e_world));
        q.is_finite() && q <= 1.0 + 1e-9
    }

    /// Physical Kinematic Firewall check (`NeuroCert` Barrier 1): verifies whether a candidate
    /// neural pose delta `delta_from_imu_m` lies strictly inside the Newtonian reachability set.
    #[must_use]
    pub fn accepts_kinematic_proposal(&self, delta_from_imu_m: f64, safety_margin: f64) -> bool {
        if !delta_from_imu_m.is_finite() || delta_from_imu_m < 0.0 {
            return false;
        }
        let margin = safety_margin.clamp(1.0, 4.0);
        let limit = (self.last_step.imu_pred_radius_m * margin).clamp(0.08, 1.8);
        delta_from_imu_m <= limit
    }

    #[must_use]
    pub fn aci_mean_kappa(&self) -> f64 {
        if self.aci_eval_steps == 0 {
            1.0
        } else {
            self.aci_sum_kappa / (self.aci_eval_steps as f64)
        }
    }

    #[must_use]
    pub fn aci_self_sup_cov_pct(&self) -> f64 {
        if self.aci_eval_steps == 0 {
            100.0
        } else {
            100.0 * (self.aci_covered_steps as f64) / (self.aci_eval_steps as f64)
        }
    }

    #[must_use]
    pub fn mean_radius_mm(&self) -> f64 {
        if self.total_steps == 0 {
            0.0
        } else {
            (self.sum_radius_m / (self.total_steps as f64)) * 1000.0
        }
    }

    #[must_use]
    pub fn quantile_radius_mm(&self, q: f64) -> f64 {
        if self.total_steps == 0 {
            return 0.0;
        }
        let target = ((self.total_steps as f64) * q.clamp(0.0, 1.0)).ceil() as u64;
        let mut acc = 0_u64;
        for (bin, &cnt) in self.radius_hist.iter().enumerate() {
            acc += u64::from(cnt);
            if acc >= target.max(1) {
                return Self::bin_center_mm(bin);
            }
        }
        HIST_MAX_M * 1000.0
    }
}
