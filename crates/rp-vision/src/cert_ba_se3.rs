//! Direct 6-DoF Stereo-Inertial Bundle Adjustment Global Optimality Certifier (`CertBA-SE3`).
//!
//! Uses exact zero-linearization landmark Schur elimination (`cert_ba_schur.rs`) + Riemannian CG
//! on `SE(3)^n x S^2` + exact sparse real symmetric `L D L^T` Sylvester inertia verification
//! (`se3_ldlt.rs`, `0 B` runtime heap, `#![forbid(unsafe_code)]`), with verified pose write-back.

use nalgebra::{Matrix3, Vector3};
use rp_domain::PinholeRadTan;

use crate::cert_ba_schur::BaLandmarkSchur;
pub use crate::cert_ba_schur::SyntheticStereoObs;
use crate::fp_verify::{
    ABS_ZERO_GAP_PER_WEIGHT, ABS_ZERO_PRIMAL_PER_WEIGHT, REL_GATE_5PCT_MAX, div_up,
    eval_primal_interval_enclosure, mul_down, mul_up, sub_down, total_graph_weight_lb,
};
use crate::global_sba::GlobalSparseBa;
use crate::neko_ldlt::DualProofKind;
use crate::pose_graph::{MAX_PG_EDGES, MAX_PG_NODES, PoseGraph};
use crate::se3_ldlt::SparseRealSe3Ldlt;
use crate::se3_staircase::{Se3StaircaseScratch, apply_se3_tau_thomas, load_pose_graph_se3};

/// Outcome of verified pose write-back from `CertBA-SE3` into `PoseGraph`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CertBaWritebackStatus {
    #[default]
    Skipped,
    Applied,
}

/// Explicitly distinguishes 5% relative optimality certification from noiseless absolute-residual
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CertGateKind {
    #[default]
    Uncertified,
    Relative5Pct,
    AbsoluteZeroResidual,
}

impl CertGateKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uncertified => "uncertified",
            Self::Relative5Pct => "relative_5pct",
            Self::AbsoluteZeroResidual => "absolute_zero_residual",
        }
    }
}

impl CertBaWritebackStatus {
    #[must_use]
    pub const fn is_applied(self) -> bool {
        matches!(self, Self::Applied)
    }
}

/// Exact 6-DoF Stereo-Inertial Bundle Adjustment Global Optimality Certificate (`CertBA-SE3`).
#[derive(Debug, Clone, Copy, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct CertBaSe3Certificate {
    pub certified_global_optimal: bool,
    pub cert_gate_kind: CertGateKind,
    pub proof: DualProofKind,
    pub has_gravity_anchor: bool,
    pub node_count: usize,
    pub edge_count: usize,
    pub landmarks_eliminated: usize,
    pub stereo_obs_used: usize,
    pub covis_pair_blocks: usize,
    pub dropped_lms_pair_cap: usize,
    pub primal_cost: f64,
    pub primal_cost_lo: f64,
    pub primal_cost_hi: f64,
    pub dual_lower_bound: f64,
    pub duality_gap_bound: f64,
    pub relative_gap: f64,
    pub rel_gap_defined: bool,
    pub kkt_residual: f64,
    pub free_grad_frob: f64,
    pub ldlt_dim: usize,
    pub ldlt_pivots_verified: usize,
    pub ldlt_nnz_l: usize,
    pub ldlt_min_pivot: f64,
    pub ldlt_shift_eps: f64,
    pub rump_alpha: f64,
    pub schur_assembly_err: f64,
    pub mat_assembly_err: f64,
    pub total_assembly_err: f64,
    pub delta_feas: f64,
    pub delta_h: f64,
    pub gap_iso_bound: f64,
    pub b_frob_ub: f64,
    pub r_max: usize,
    pub grounded_mu_lb: f64,
    pub grounded_zero_shift_ok: bool,
    pub rcg_iters: u32,
    pub saddle_escapes: u32,
    pub writeback_status: CertBaWritebackStatus,
    pub writeback_max_delta_mm: f64,
    pub huber_cost_before: f64,
    pub huber_cost_after: f64,
}

/// Pre-allocated zero-runtime-heap 6-DoF Stereo-Inertial Bundle Adjustment Optimizer & Certifier.
#[derive(Debug, Clone)]
pub struct CertBaSe3Certifier {
    pub(crate) e_from: Vec<u16>,
    pub(crate) e_to: Vec<u16>,
    pub(crate) e_rot: Vec<Matrix3<f64>>,
    pub(crate) e_trans: Vec<Vector3<f64>>,
    pub(crate) e_kappa: Vec<f64>,
    pub(crate) e_tau: Vec<f64>,
    pub(crate) g_cam: Vec<Vector3<f64>>,
    pub(crate) g_gamma: Vec<f64>,
    pub(crate) y_grav: Vector3<f64>,
    pub(crate) lambda_g: f64,
    pub(crate) r_hat: Vec<Matrix3<f64>>,
    pub(crate) r_trial: Vec<Matrix3<f64>>,
    pub(crate) t_hat: Vec<Vector3<f64>>,
    pub(crate) grad_y: Vec<Matrix3<f64>>,
    pub(crate) lambda: Vec<Matrix3<f64>>,
    pub(crate) g_omg: Vec<Vector3<f64>>,
    pub(crate) prev_g: Vec<Vector3<f64>>,
    pub(crate) z_omg: Vec<Vector3<f64>>,
    pub(crate) d_omg: Vec<Vector3<f64>>,
    pub(crate) tau_diag: Vec<f64>,
    pub(crate) tau_sub: Vec<f64>,
    pub(crate) tau_s_inv: Vec<f64>,
    pub(crate) tau_w: Vec<Vector3<f64>>,
    pub(crate) lt_rhs: Vec<Vector3<f64>>,
    pub(crate) lt_r: Vec<Vector3<f64>>,
    pub(crate) lt_z: Vec<Vector3<f64>>,
    pub(crate) lt_p: Vec<Vector3<f64>>,
    pub(crate) lt_ap: Vec<Vector3<f64>>,
    pub(crate) k_diag_yaw: Vec<f64>,
    pub(crate) k_diag_tilt: Vec<f64>,
    pub(crate) k_sub: Vec<f64>,
    pub(crate) k_sinv_yaw: Vec<f64>,
    pub(crate) k_sinv_tilt: Vec<f64>,
    pub(crate) k_w_tmp: Vec<Vector3<f64>>,
    pub(crate) schur: BaLandmarkSchur,
    pub(crate) h_col: Vec<f64>,
    pub(crate) x_col: Vec<f64>,
    pub(crate) r_dist_ub: Vec<f64>,
    pub(crate) esc_r: Vec<Vector3<f64>>,
    pub(crate) esc_sv: Vec<Vector3<f64>>,
    pub(crate) r_best: Vec<Matrix3<f64>>,
    pub(crate) staircase: Se3StaircaseScratch,
    pub(crate) last_w_scale: f64,
    pub(crate) last_p0_w: Vector3<f64>,
    pub(crate) last_allow_abs_zero_gate: bool,
    pub last_cert: CertBaSe3Certificate,
}

impl Default for CertBaSe3Certifier {
    fn default() -> Self {
        Self::new()
    }
}

impl CertBaSe3Certifier {
    #[must_use]
    pub fn new() -> Self {
        Self {
            e_from: vec![0; MAX_PG_EDGES],
            e_to: vec![0; MAX_PG_EDGES],
            e_rot: vec![Matrix3::identity(); MAX_PG_EDGES],
            e_trans: vec![Vector3::zeros(); MAX_PG_EDGES],
            e_kappa: vec![0.0; MAX_PG_EDGES],
            e_tau: vec![0.0; MAX_PG_EDGES],
            g_cam: vec![Vector3::new(0.0, 0.0, -1.0); MAX_PG_NODES],
            g_gamma: vec![0.0; MAX_PG_NODES],
            y_grav: Vector3::new(0.0, 0.0, -1.0),
            lambda_g: 0.0,
            r_hat: vec![Matrix3::identity(); MAX_PG_NODES],
            r_trial: vec![Matrix3::identity(); MAX_PG_NODES],
            t_hat: vec![Vector3::zeros(); MAX_PG_NODES],
            grad_y: vec![Matrix3::zeros(); MAX_PG_NODES],
            lambda: vec![Matrix3::zeros(); MAX_PG_NODES],
            g_omg: vec![Vector3::zeros(); MAX_PG_NODES],
            prev_g: vec![Vector3::zeros(); MAX_PG_NODES],
            z_omg: vec![Vector3::zeros(); MAX_PG_NODES],
            d_omg: vec![Vector3::zeros(); MAX_PG_NODES],
            tau_diag: vec![0.0; MAX_PG_NODES],
            tau_sub: vec![0.0; MAX_PG_NODES],
            tau_s_inv: vec![0.0; MAX_PG_NODES],
            tau_w: vec![Vector3::zeros(); MAX_PG_NODES],
            lt_rhs: vec![Vector3::zeros(); MAX_PG_NODES],
            lt_r: vec![Vector3::zeros(); MAX_PG_NODES],
            lt_z: vec![Vector3::zeros(); MAX_PG_NODES],
            lt_p: vec![Vector3::zeros(); MAX_PG_NODES],
            lt_ap: vec![Vector3::zeros(); MAX_PG_NODES],
            k_diag_yaw: vec![0.0; MAX_PG_NODES],
            k_diag_tilt: vec![0.0; MAX_PG_NODES],
            k_sub: vec![0.0; MAX_PG_NODES],
            k_sinv_yaw: vec![0.0; MAX_PG_NODES],
            k_sinv_tilt: vec![0.0; MAX_PG_NODES],
            k_w_tmp: vec![Vector3::zeros(); MAX_PG_NODES],
            schur: BaLandmarkSchur::new(),
            h_col: vec![0.0; crate::se3_ldlt::MAX_SE3_DIM],
            x_col: vec![0.0; crate::se3_ldlt::MAX_SE3_DIM],
            r_dist_ub: vec![0.0; MAX_PG_NODES],
            esc_r: vec![Vector3::zeros(); MAX_PG_NODES],
            esc_sv: vec![Vector3::zeros(); MAX_PG_NODES],
            r_best: vec![Matrix3::identity(); MAX_PG_NODES],
            staircase: Se3StaircaseScratch::new(),
            last_w_scale: 1.0,
            last_p0_w: Vector3::zeros(),
            last_allow_abs_zero_gate: false,
            last_cert: CertBaSe3Certificate::default(),
        }
    }

    pub fn reset(&mut self) {
        self.last_cert = CertBaSe3Certificate::default();
    }

    /// Certifies global optimality of full 6-DoF Stereo-Inertial BA (`SE(3)^n x R^{3m} x S^2`)
    /// and writes globally optimal poses back into `pg` when the objective strictly improves.
    pub fn certify_and_polish_stereo_ba(
        &mut self,
        pg: &mut PoseGraph,
        sba: &GlobalSparseBa,
        intr: PinholeRadTan,
        baseline_m: f64,
        ldlt: &mut SparseRealSe3Ldlt,
    ) -> CertBaSe3Certificate {
        self.certify_and_polish_stereo_ba_opts(pg, sba, intr, baseline_m, ldlt, 3, true, false, true)
    }

    /// Configurable 6-DoF Stereo-Inertial BA certification with Cholesky-witness saddle escape
    /// (`allow_escapes`), optional landmark Schur blocks (`include_landmarks`), optional
    /// pose-independent physical stereo weights, and optional writeback (`0 B` hot-path heap).
    #[allow(clippy::too_many_arguments)]
    pub fn certify_and_polish_stereo_ba_opts(
        &mut self,
        pg: &mut PoseGraph,
        sba: &GlobalSparseBa,
        intr: PinholeRadTan,
        baseline_m: f64,
        ldlt: &mut SparseRealSe3Ldlt,
        allow_escapes: u32,
        include_landmarks: bool,
        pose_independent_weights: bool,
        do_writeback: bool,
    ) -> CertBaSe3Certificate {
        if pg.node_count() < 2 || pg.edge_count() == 0 {
            self.last_cert = CertBaSe3Certificate::default();
            return self.last_cert;
        }
        let Some((n, m, use_grav, orig_max_w)) = load_pose_graph_se3(
            pg, &mut self.r_hat, &mut self.g_cam, &mut self.g_gamma, &mut self.y_grav,
            &mut self.e_from, &mut self.e_to, &mut self.e_rot, &mut self.e_trans,
            &mut self.e_kappa, &mut self.e_tau,
        ) else {
            self.last_cert = CertBaSe3Certificate::default();
            return self.last_cert;
        };
        if n < 2 || m == 0 || !orig_max_w.is_finite() {
            self.last_cert = CertBaSe3Certificate::default();
            return self.last_cert;
        }
        let nodes = pg.nodes_slice();
        let p0_w = nodes[0].t_wc.translation();
        for (t_dst, nd) in self.t_hat.iter_mut().zip(nodes.iter()).take(n) {
            *t_dst = nd.t_wc.translation() - p0_w;
        }
        let (pair_n, lms_elim, obs_used) = if include_landmarks {
            self.schur.load_from_global_sba(
                pg, sba, intr, baseline_m, n, orig_max_w, pose_independent_weights,
            )
        } else {
            self.schur.schur_assembly_err_bound = 0.0;
            self.schur.dropped_lms_pair_cap = 0;
            (0, 0, 0)
        };
        let wb_arg = if do_writeback {
            Some((pg, sba, intr, baseline_m, p0_w))
        } else {
            self.last_p0_w = p0_w;
            None
        };
        let cert = self.solve_and_certify_ba(
            n, m, pair_n, lms_elim, obs_used, use_grav, orig_max_w, allow_escapes, false, false,
            ldlt, wb_arg,
        );
        if !do_writeback {
            self.last_p0_w = p0_w;
        }
        self.last_cert = cert;
        cert
    }

    fn solve_optimal_translations_ba(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        use_trial: bool,
        tight: bool,
    ) {
        let rots = if use_trial {
            &self.r_trial
        } else {
            &self.r_hat
        };
        for i in 0..n {
            self.lt_rhs[i] = Vector3::zeros();
        }
        for e in 0..m {
            let t = self.e_tau[e];
            if t <= 0.0 {
                continue;
            }
            let i = usize::from(self.e_from[e]);
            let j = usize::from(self.e_to[e]);
            let r_t = (rots[i] * self.e_trans[e]) * t;
            self.lt_rhs[i] -= r_t;
            self.lt_rhs[j] += r_t;
        }
        for bp in &self.schur.pairs[..pair_n] {
            let i = usize::from(bp.i);
            let k = usize::from(bp.k);
            let r_diff = rots[i] * bp.p_i - rots[k] * bp.q_k;
            self.lt_rhs[i] -= r_diff;
            self.lt_rhs[k] += r_diff;
        }
        self.t_hat[0] = Vector3::zeros();
        self.schur.apply_t_laplacian(
            (n, m, pair_n),
            (&self.e_from, &self.e_to, &self.e_tau),
            &self.t_hat,
            &mut self.lt_ap,
        );
        self.lt_r[0] = Vector3::zeros();
        for i in 1..n {
            self.lt_r[i] = self.lt_rhs[i] - self.lt_ap[i];
        }
        apply_se3_tau_thomas(
            n,
            &self.lt_r,
            &self.tau_sub,
            &self.tau_s_inv,
            &mut self.tau_w,
            &mut self.lt_z,
        );
        let mut rz_old = 0.0_f64;
        self.lt_p[0] = Vector3::zeros();
        for i in 1..n {
            self.lt_p[i] = self.lt_z[i];
            rz_old += self.lt_r[i].dot(&self.lt_z[i]);
        }
        if rz_old <= 1e-24 || !rz_old.is_finite() {
            return;
        }
        let (tol, max_iters) = if tight {
            ((rz_old * 1e-24).max(1e-30), (n / 4).clamp(64, 240))
        } else {
            ((rz_old * 1e-12).max(1e-22), (n / 12).clamp(24, 48))
        };
        for _ in 0..max_iters {
            self.schur.apply_t_laplacian(
                (n, m, pair_n),
                (&self.e_from, &self.e_to, &self.e_tau),
                &self.lt_p,
                &mut self.lt_ap,
            );
            let mut pap = 0.0_f64;
            for i in 1..n {
                pap += self.lt_p[i].dot(&self.lt_ap[i]);
            }
            if pap <= 1e-30 || !pap.is_finite() {
                break;
            }
            let alpha = rz_old / pap;
            for i in 1..n {
                self.t_hat[i] += self.lt_p[i] * alpha;
                self.lt_r[i] -= self.lt_ap[i] * alpha;
            }
            apply_se3_tau_thomas(
                n,
                &self.lt_r,
                &self.tau_sub,
                &self.tau_s_inv,
                &mut self.tau_w,
                &mut self.lt_z,
            );
            let mut rz_new = 0.0_f64;
            for i in 1..n {
                rz_new += self.lt_r[i].dot(&self.lt_z[i]);
            }
            if rz_new <= tol || !rz_new.is_finite() {
                break;
            }
            let beta = rz_new / rz_old;
            for i in 1..n {
                self.lt_p[i] = self.lt_z[i] + self.lt_p[i] * beta;
            }
            rz_old = rz_new;
        }
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub(crate) fn eval_grad_and_multipliers_ba(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        use_trial: bool,
        solve_t: bool,
        tight_pcg: bool,
    ) -> (f64, f64) {
        if solve_t {
            self.solve_optimal_translations_ba(n, m, pair_n, use_trial, tight_pcg);
        }
        let rots = if use_trial {
            &self.r_trial
        } else {
            &self.r_hat
        };
        for i in 0..n {
            self.grad_y[i] = Matrix3::zeros();
            self.lt_ap[i] = Vector3::zeros();
        }
        let mut primal = 0.0_f64;
        for e in 0..m {
            let i = usize::from(self.e_from[e]);
            let j = usize::from(self.e_to[e]);
            let k = self.e_kappa[e];
            let t = self.e_tau[e];
            let ri = rots[i];
            let rj = rots[j];
            if k > 0.0 {
                let d_rot = rj - ri * self.e_rot[e];
                primal += k * d_rot.norm_squared();
                let yi = ri.transpose();
                let yj = rj.transpose();
                let rrt = self.e_rot[e] * self.e_rot[e].transpose();
                self.grad_y[i] += (rrt * yi - self.e_rot[e] * yj) * k;
                self.grad_y[j] += (yj - self.e_rot[e].transpose() * yi) * k;
            }
            if t > 0.0 {
                let tv = self.e_trans[e];
                let res_t = self.t_hat[j] - self.t_hat[i] - ri * tv;
                primal += t * res_t.norm_squared();
                self.grad_y[i] -= (tv * res_t.transpose()) * t;
                self.lt_ap[i] -= res_t * t;
                self.lt_ap[j] += res_t * t;
            }
        }
        for bp in &self.schur.pairs[..pair_n] {
            let i = usize::from(bp.i);
            let k = usize::from(bp.k);
            let ri = rots[i];
            let rk = rots[k];
            let dt = self.t_hat[k] - self.t_hat[i];
            let term = bp.c_ik * dt.norm_squared()
                + 2.0 * dt.dot(&(rk * bp.q_k - ri * bp.p_i))
                + bp.h_ii.trace()
                + bp.h_kk.trace()
                - 2.0 * (ri * bp.s_ik * rk.transpose()).trace();
            primal += term.max(0.0);
            self.grad_y[i] +=
                -bp.p_i * dt.transpose() + bp.h_ii * ri.transpose() - bp.s_ik * rk.transpose();
            self.grad_y[k] += bp.q_k * dt.transpose() + bp.h_kk * rk.transpose()
                - bp.s_ik.transpose() * ri.transpose();
            let gt = dt * bp.c_ik + (rk * bp.q_k - ri * bp.p_i);
            self.lt_ap[i] -= gt;
            self.lt_ap[k] += gt;
        }
        self.lambda_g = 0.0;
        let mut grad_g_sq = 0.0_f64;
        if has_gravity {
            let mut g_sum = Vector3::<f64>::zeros();
            let mut gam_sum = 0.0_f64;
            for (i, rot_i) in rots.iter().enumerate().take(n) {
                let gam = self.g_gamma[i];
                if gam > 0.0 {
                    g_sum += (rot_i * self.g_cam[i]) * gam;
                    gam_sum += gam;
                }
            }
            let yg = if g_sum.norm() > 1e-12 {
                g_sum.normalize()
            } else {
                self.y_grav
            };
            if !use_trial {
                self.y_grav = yg;
            }
            self.lambda_g = gam_sum - g_sum.dot(&yg);
            let g_tan = g_sum - yg * yg.dot(&g_sum);
            grad_g_sq = 4.0 * g_tan.norm_squared();
            for (i, rot_i) in rots.iter().enumerate().take(n) {
                let gam = self.g_gamma[i];
                if gam <= 0.0 {
                    continue;
                }
                let gc = self.g_cam[i];
                let res_g = rot_i * gc - yg;
                primal += gam * res_g.norm_squared();
                self.grad_y[i] += (gc * res_g.transpose()) * gam;
            }
        }
        let mut kkt_sq = grad_g_sq;
        self.g_omg[0] = Vector3::zeros();
        for (i, rot_i) in rots.iter().enumerate().take(n) {
            let a = self.grad_y[i] * rot_i;
            self.lambda[i] = (a + a.transpose()) * 0.5;
            let w = rot_i * self.grad_y[i];
            let g = Vector3::new(
                2.0 * (w[(1, 2)] - w[(2, 1)]),
                2.0 * (w[(2, 0)] - w[(0, 2)]),
                2.0 * (w[(0, 1)] - w[(1, 0)]),
            );
            kkt_sq += 0.5 * g.norm_squared();
            if i > 0 {
                self.g_omg[i] = g;
                kkt_sq += 4.0 * self.lt_ap[i].norm_squared();
            }
        }
        let dof = (6.0 * (n as f64) - 3.0 + if has_gravity { 2.0 } else { 0.0 }).max(3.0);
        (primal, (kkt_sq / dof).sqrt())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn solve_and_certify_ba(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        lms_elim: usize,
        obs_used: usize,
        has_gravity: bool,
        w_scale: f64,
        allow_escapes: u32,
        allow_abs_zero_gate: bool,
        _skip_cert: bool,
        ldlt: &mut SparseRealSe3Ldlt,
        writeback_pg: Option<(
            &mut PoseGraph,
            &GlobalSparseBa,
            PinholeRadTan,
            f64,
            Vector3<f64>,
        )>,
    ) -> CertBaSe3Certificate {
        self.build_ba_thomas_preconds(n, m, pair_n, has_gravity);
        let (primal_before, _) =
            self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, true, false);
        let (_, _, mut rcg_iters) = self.polish_rcg_ba(n, m, pair_n, has_gravity, 800);
        let (mut primal, _) =
            self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, true, true);
        let schur_asm_err = self.schur.schur_assembly_err_bound;
        let dropped_lms = self.schur.dropped_lms_pair_cap;

        let mut saddle_escapes = 0_u32;
        let mut gnd;
        loop {
            gnd = self.factor_grounded_and_shifted_ba(
                n,
                m,
                pair_n,
                has_gravity,
                schur_asm_err,
                ldlt,
            );
            if gnd.proof.is_exact_certified() || saddle_escapes >= allow_escapes {
                break;
            }
            if matches!(gnd.proof, DualProofKind::IndefiniteWitness { .. })
                && self
                    .attempt_saddle_escape_ba(n, m, pair_n, has_gravity, primal)
                    .is_some()
            {
                saddle_escapes = saddle_escapes.saturating_add(1);
                let (_, _, it_e) = self.polish_rcg_ba(n, m, pair_n, has_gravity, 400);
                rcg_iters = rcg_iters.saturating_add(it_e);
                let (p_new, _) =
                    self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, true, true);
                primal = p_new;
                continue;
            }
            break;
        }
        let free_grad_frob = self.compute_verified_free_grad_frob_up(n, m, pair_n, has_gravity);
        let p0_check = writeback_pg.as_ref().map_or(self.last_p0_w, |w| w.4);
        let h1_ok = self.runtime_h1_inputs_valid(n, m, pair_n, has_gravity, w_scale, p0_check);
        let (_, kkt) = self.compute_verified_kkt_interval(
            n, m, pair_n, has_gravity, gnd.delta_feas, gnd.eta_g_ub, schur_asm_err, gnd.z_feas_sq_ub,
        );
        let proof = gnd.proof;

        let (ldlt_dim, ldlt_pivots, ldlt_nnz, ldlt_min_p, shift_eps) = match proof {
            DualProofKind::ExactSparseLdlt {
                dim,
                pivots_verified,
                nnz_l,
                min_pivot,
                shift_eps,
                ..
            } => (dim, pivots_verified, nnz_l, min_pivot, shift_eps),
            DualProofKind::IndefiniteWitness {
                dim,
                neg_pivot_val,
                ..
            } => (dim, 0, 0, neg_pivot_val, 0.0),
            _ => (0, 0, 0, 0.0, 0.0),
        };
        let primal_orig = primal * w_scale;
        let primal_iv = if gnd.delta_feas.is_finite() && schur_asm_err.is_finite() {
            eval_primal_interval_enclosure(
                n,
                m,
                has_gravity,
                w_scale,
                &self.e_from,
                &self.e_to,
                &self.e_rot,
                &self.e_trans,
                &self.e_kappa,
                &self.e_tau,
                &self.schur.pairs[..pair_n],
                &self.g_cam,
                &self.g_gamma,
                &self.r_hat,
                &self.t_hat,
                self.y_grav,
                &self.r_dist_ub,
                gnd.eta_g_ub,
                schur_asm_err,
                gnd.z_feas_sq_ub,
            )
        } else {
            None
        };
        let (primal_lo, primal_hi) = primal_iv.map_or((0.0, f64::INFINITY), |iv| (iv.lo, iv.hi));
        let gap_iso = if gnd.grounded_ok && gnd.gap_iso_norm.is_finite() {
            mul_up(gnd.gap_iso_norm, w_scale)
        } else {
            f64::INFINITY
        };
        let gap_aniso = if gnd.grounded_ok && gnd.gap_aniso_norm.is_finite() {
            mul_up(gnd.gap_aniso_norm, w_scale)
        } else {
            f64::INFINITY
        };
        let gap_gnd = gap_aniso.min(gap_iso);
        let gap_shift = if proof.is_exact_certified()
            && shift_eps > 0.0
            && gnd.gap_shift_norm.is_finite()
        {
            mul_up(gnd.gap_shift_norm, w_scale)
        } else {
            f64::INFINITY
        };
        let gap_bound = gap_gnd.min(gap_shift);
        let w_total_lb = total_graph_weight_lb(
            n,
            m,
            has_gravity,
            w_scale,
            &self.e_kappa,
            &self.e_tau,
            &self.schur.pairs[..pair_n],
            &self.g_gamma,
        );
        let (rel_gap, rel_gap_defined) = if !gap_bound.is_finite() || primal_iv.is_none() {
            (f64::INFINITY, false)
        } else if primal_lo > 0.0 {
            (div_up(gap_bound, primal_lo), true)
        } else if primal_hi == 0.0 && gap_bound == 0.0 {
            (0.0, true)
        } else {
            (0.0, false)
        };
        let cert_rel = primal_lo > 0.0 && rel_gap_defined && rel_gap <= REL_GATE_5PCT_MAX;
        let cert_abs_zero = w_total_lb > 0.0
            && primal_lo >= 0.0
            && primal_hi <= mul_down(ABS_ZERO_PRIMAL_PER_WEIGHT, w_total_lb)
            && gap_bound <= mul_down(ABS_ZERO_GAP_PER_WEIGHT, w_total_lb);
        let base_ok = h1_ok
            && proof.is_exact_certified()
            && kkt <= 1.0e-3
            && gnd.delta_feas.is_finite()
            && primal_iv.is_some()
            && gap_bound.is_finite();
        let cert_gate_kind = if !base_ok {
            CertGateKind::Uncertified
        } else if cert_rel {
            CertGateKind::Relative5Pct
        } else if allow_abs_zero_gate && cert_abs_zero {
            CertGateKind::AbsoluteZeroResidual
        } else {
            CertGateKind::Uncertified
        };
        // Strict non-vacuous certification gate: separates Relative5Pct from synthetic AbsoluteZeroResidual.
        let certified = cert_gate_kind != CertGateKind::Uncertified;
        let dual_lb = if primal_iv.is_some() && gap_bound.is_finite() {
            let raw = sub_down(primal_lo, gap_bound);
            if pair_n == 0 && schur_asm_err == 0.0 {
                raw.max(0.0)
            } else {
                raw
            }
        } else {
            0.0
        };
        self.last_w_scale = w_scale;
        self.last_allow_abs_zero_gate = allow_abs_zero_gate;
        let wb = if let Some((pg, sba, intr, baseline_m, p0_w)) = writeback_pg {
            self.last_p0_w = p0_w;
            if certified && primal <= primal_before + 1e-9 {
                crate::cert_ba_schur::try_perspective_verified_writeback(
                    pg,
                    sba,
                    &self.schur,
                    intr,
                    baseline_m,
                    n,
                    p0_w,
                    &self.r_hat,
                    &self.t_hat,
                )
            } else {
                crate::cert_ba_schur::WritebackEval::default()
            }
        } else {
            crate::cert_ba_schur::WritebackEval::default()
        };
        CertBaSe3Certificate {
            certified_global_optimal: certified,
            cert_gate_kind,
            proof,
            has_gravity_anchor: has_gravity,
            node_count: n,
            edge_count: m,
            landmarks_eliminated: lms_elim,
            stereo_obs_used: obs_used,
            covis_pair_blocks: pair_n,
            dropped_lms_pair_cap: dropped_lms,
            primal_cost: primal_orig,
            primal_cost_lo: primal_lo,
            primal_cost_hi: primal_hi,
            dual_lower_bound: dual_lb,
            duality_gap_bound: gap_bound,
            relative_gap: rel_gap,
            rel_gap_defined,
            kkt_residual: kkt,
            free_grad_frob,
            ldlt_dim,
            ldlt_pivots_verified: ldlt_pivots,
            ldlt_nnz_l: ldlt_nnz,
            ldlt_min_pivot: ldlt_min_p,
            ldlt_shift_eps: shift_eps,
            rump_alpha: gnd.rump_alpha,
            schur_assembly_err: schur_asm_err,
            mat_assembly_err: gnd.mat_asm_err,
            total_assembly_err: gnd.total_asm_err,
            delta_feas: gnd.delta_feas,
            delta_h: gnd.delta_h,
            gap_iso_bound: gap_iso,
            b_frob_ub: gnd.b_frob_ub,
            r_max: gnd.r_max,
            grounded_mu_lb: gnd.grounded_mu_lb,
            grounded_zero_shift_ok: gnd.grounded_ok,
            rcg_iters,
            saddle_escapes,
            writeback_status: if wb.applied {
                CertBaWritebackStatus::Applied
            } else {
                CertBaWritebackStatus::Skipped
            },
            writeback_max_delta_mm: wb.max_delta_mm,
            huber_cost_before: wb.huber_cost_before,
            huber_cost_after: wb.huber_cost_after,
        }
    }
}
