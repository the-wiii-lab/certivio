use nalgebra::{Matrix3, Vector3};
use rp_domain::so3_exp;

use crate::neko_ldlt::DualProofKind;
use crate::pose_graph::{MAX_PG_EDGES, MAX_PG_NODES, PoseGraph};
use crate::se3_ldlt::SparseRealSe3Ldlt;
use crate::se3_staircase::{
    Se3StaircaseScratch, apply_se3_rot_thomas, apply_se3_tau_thomas, build_se3_thomas_preconds,
    load_pose_graph_se3, load_synthetic_se3_graph, smooth_witness_and_twist_axis,
};

const SE3_CERT_SHIFTS: [f64; 6] = [1.0e-10, 1.0e-9, 1.0e-8, 1.0e-6, 1.0e-5, 1.0e-4];

#[derive(Debug, Clone, Copy, Default)]
pub struct CertSe3Certificate {
    pub certified_global_optimal: bool,
    pub proof: DualProofKind,
    pub has_gravity_anchor: bool,
    pub node_count: usize,
    pub edge_count: usize,
    pub primal_cost: f64,
    pub feasible_cost_lo: f64,
    pub feasible_cost_hi: f64,
    pub dual_lower_bound: f64,
    pub duality_gap_bound: f64,
    pub relative_gap: f64,
    pub kkt_residual: f64,
    pub ldlt_dim: usize,
    pub ldlt_pivots_verified: usize,
    pub ldlt_nnz_l: usize,
    pub ldlt_min_pivot: f64,
    pub ldlt_shift_eps: f64,
    pub grounded_zero_shift_ok: bool,
    pub rcg_iters: u32,
    pub saddle_escapes: u32,
}

/// Zero-allocation Full 6-DoF `SE(3)` Riemannian Conjugate Gradient Optimizer, Constructive
/// Saddle Escaper, and Exact Sparse Real Symmetric `L D L^T` Certifier (`#![forbid(unsafe_code)]`).
#[derive(Debug, Clone)]
pub struct CertSe3Certifier {
    e_from: Vec<u16>,
    e_to: Vec<u16>,
    e_rot: Vec<Matrix3<f64>>,
    e_trans: Vec<Vector3<f64>>,
    e_kappa: Vec<f64>,
    e_tau: Vec<f64>,
    g_cam: Vec<Vector3<f64>>,
    g_gamma: Vec<f64>,
    y_grav: Vector3<f64>,
    lambda_g: f64,
    r_hat: Vec<Matrix3<f64>>,
    r_trial: Vec<Matrix3<f64>>,
    r_best: Vec<Matrix3<f64>>,
    t_hat: Vec<Vector3<f64>>,
    grad_y: Vec<Matrix3<f64>>,
    lambda: Vec<Matrix3<f64>>,
    g_omg: Vec<Vector3<f64>>,
    prev_g: Vec<Vector3<f64>>,
    z_omg: Vec<Vector3<f64>>,
    d_omg: Vec<Vector3<f64>>,
    tau_diag: Vec<f64>,
    tau_sub: Vec<f64>,
    tau_s_inv: Vec<f64>,
    tau_w: Vec<Vector3<f64>>,
    lt_rhs: Vec<Vector3<f64>>,
    lt_r: Vec<Vector3<f64>>,
    lt_z: Vec<Vector3<f64>>,
    lt_p: Vec<Vector3<f64>>,
    lt_ap: Vec<Vector3<f64>>,
    k_diag_yaw: Vec<f64>,
    k_diag_tilt: Vec<f64>,
    k_sub: Vec<f64>,
    k_sinv_yaw: Vec<f64>,
    k_sinv_tilt: Vec<f64>,
    k_w_tmp: Vec<Vector3<f64>>,
    esc_r: Vec<Vector3<f64>>,
    esc_sv: Vec<Vector3<f64>>,
    staircase: Se3StaircaseScratch,
    ldlt: SparseRealSe3Ldlt,
    x_col: Vec<f64>,
    h_col: Vec<f64>,
    radii: Vec<f64>,
    pub last_cert: CertSe3Certificate,
}

impl Default for CertSe3Certifier {
    fn default() -> Self {
        Self::new()
    }
}

impl CertSe3Certifier {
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
            r_best: vec![Matrix3::identity(); MAX_PG_NODES],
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
            esc_r: vec![Vector3::zeros(); MAX_PG_NODES],
            esc_sv: vec![Vector3::zeros(); MAX_PG_NODES],
            staircase: Se3StaircaseScratch::new(),
            ldlt: SparseRealSe3Ldlt::new(),
            x_col: vec![0.0; 4 * MAX_PG_NODES],
            h_col: vec![0.0; 4 * MAX_PG_NODES],
            radii: vec![0.0; MAX_PG_NODES],
            last_cert: CertSe3Certificate::default(),
        }
    }

    pub fn reset(&mut self) {
        self.last_cert = CertSe3Certificate::default();
    }

    /// Exact pre-allocated static arena footprint of `CertSe3Certifier` in bytes, including
    /// all edge/pose/gradient/solver vectors, staircase workspace, and sparse Cholesky arena
    #[must_use]
    pub fn ldlt_static_bytes(&self) -> usize {
        let u16_n = self.e_from.capacity() + self.e_to.capacity();
        let m3_n = self.e_rot.capacity() + self.r_hat.capacity() + self.r_trial.capacity()
            + self.r_best.capacity() + self.grad_y.capacity() + self.lambda.capacity();
        let v3_n = self.e_trans.capacity() + self.g_cam.capacity() + self.t_hat.capacity()
            + self.g_omg.capacity() + self.prev_g.capacity() + self.z_omg.capacity()
            + self.d_omg.capacity() + self.tau_w.capacity() + self.lt_rhs.capacity()
            + self.lt_r.capacity() + self.lt_z.capacity() + self.lt_p.capacity()
            + self.lt_ap.capacity() + self.k_w_tmp.capacity() + self.esc_r.capacity()
            + self.esc_sv.capacity();
        let f64_n = self.x_col.capacity() + self.h_col.capacity() + self.radii.capacity()
            + self.e_kappa.capacity() + self.e_tau.capacity() + self.g_gamma.capacity()
            + self.tau_diag.capacity() + self.tau_sub.capacity() + self.tau_s_inv.capacity()
            + self.k_diag_yaw.capacity() + self.k_diag_tilt.capacity() + self.k_sub.capacity()
            + self.k_sinv_yaw.capacity() + self.k_sinv_tilt.capacity();
        u16_n * size_of::<u16>()
            + m3_n * size_of::<Matrix3<f64>>()
            + v3_n * size_of::<Vector3<f64>>()
            + f64_n * size_of::<f64>()
            + self.staircase.static_arena_bytes()
            + self.ldlt.static_arena_bytes()
    }

    /// Certifies full 6-DoF `SE(3)` global optimality of a `PoseGraph` (with optimal unit-sphere
    /// gravity direction `y_g in S^2` when gravity factors exist; `0 B` runtime heap).
    pub fn certify_pose_graph(&mut self, pg: &PoseGraph) -> CertSe3Certificate {
        self.last_cert = CertSe3Certificate::default();
        let (n, m_raw) = (pg.node_count(), pg.edge_count());
        if n < 3 || m_raw < 2 {
            self.last_cert = CertSe3Certificate {
                certified_global_optimal: false,
                proof: DualProofKind::Uncertified { dim: 0, required_nnz: 0 },
                node_count: n,
                edge_count: m_raw,
                ..CertSe3Certificate::default()
            };
            return self.last_cert;
        }
        let Some((n, m, use_grav, max_w)) = load_pose_graph_se3(
            pg, &mut self.r_hat, &mut self.g_cam, &mut self.g_gamma, &mut self.y_grav,
            &mut self.e_from, &mut self.e_to, &mut self.e_rot, &mut self.e_trans,
            &mut self.e_kappa, &mut self.e_tau,
        ) else {
            return self.last_cert;
        };
        if n < 3 || m < 2 || !max_w.is_finite() {
            return self.last_cert;
        }
        self.build_preconditioners(n, m, use_grav);
        self.certify_loaded_se3(n, m, use_grav, max_w, 4)
    }

    /// Loads a synthetic 6-DoF `SE(3)` synchronization graph for differential & saddle-escape proofs.
    #[allow(clippy::type_complexity)]
    pub fn certify_synthetic_se3(
        &mut self,
        init_rots: &[Matrix3<f64>],
        edges: &[(usize, usize, Matrix3<f64>, Vector3<f64>, f64, f64)],
        gravity: Option<(Vector3<f64>, &[(Vector3<f64>, f64)])>,
        allow_escapes: u32,
    ) -> CertSe3Certificate {
        self.last_cert = CertSe3Certificate::default();
        if init_rots.len() < 3 || edges.len() < 2 {
            return self.last_cert;
        }
        let Some((n, m, has_gravity, max_w)) = load_synthetic_se3_graph(
            init_rots, edges, gravity, &mut self.r_hat, &mut self.g_cam, &mut self.g_gamma,
            &mut self.y_grav, &mut self.e_from, &mut self.e_to, &mut self.e_rot,
            &mut self.e_trans, &mut self.e_kappa, &mut self.e_tau,
        ) else {
            return self.last_cert;
        };
        self.build_preconditioners(n, m, has_gravity);
        self.certify_loaded_se3(n, m, has_gravity, max_w, allow_escapes)
    }

    #[must_use]
    pub fn certified_rotations(&self, n: usize) -> &[Matrix3<f64>] {
        &self.r_hat[..n.min(MAX_PG_NODES)]
    }

    #[must_use]
    pub const fn certified_gravity_unit(&self) -> Vector3<f64> {
        self.y_grav
    }

    pub(crate) const fn ldlt_mut(&mut self) -> &mut SparseRealSe3Ldlt {
        &mut self.ldlt
    }

    fn build_preconditioners(&mut self, n: usize, m: usize, has_gravity: bool) {
        build_se3_thomas_preconds(
            n,
            m,
            has_gravity,
            &self.e_from,
            &self.e_to,
            &self.e_kappa,
            &self.e_tau,
            &self.g_gamma,
            &mut self.tau_diag,
            &mut self.tau_sub,
            &mut self.tau_s_inv,
            &mut self.k_diag_yaw,
            &mut self.k_diag_tilt,
            &mut self.k_sub,
            &mut self.k_sinv_yaw,
            &mut self.k_sinv_tilt,
        );
    }

    fn apply_tau_thomas(&mut self, n: usize) {
        apply_se3_tau_thomas(
            n,
            &self.lt_r,
            &self.tau_sub,
            &self.tau_s_inv,
            &mut self.tau_w,
            &mut self.lt_z,
        );
    }

    fn solve_optimal_translations(&mut self, n: usize, m: usize, use_trial: bool) {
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
        self.t_hat[0] = Vector3::zeros();
        self.lt_r[0] = Vector3::zeros();
        for i in 1..n {
            self.t_hat[i] = Vector3::zeros();
            self.lt_r[i] = self.lt_rhs[i];
        }
        self.apply_tau_thomas(n);
        let mut rz_old = 0.0_f64;
        self.lt_p[0] = Vector3::zeros();
        for i in 1..n {
            self.lt_p[i] = self.lt_z[i];
            rz_old += self.lt_r[i].dot(&self.lt_z[i]);
        }
        if rz_old <= 1e-28 || !rz_old.is_finite() {
            return;
        }
        let tol = (rz_old * 1e-24).max(1e-30);
        let max_iters = (n / 3).clamp(48, 220);
        for _ in 0..max_iters {
            for i in 0..n {
                self.lt_ap[i] = Vector3::zeros();
            }
            for e in 0..m {
                let t = self.e_tau[e];
                if t <= 0.0 {
                    continue;
                }
                let i = usize::from(self.e_from[e]);
                let j = usize::from(self.e_to[e]);
                let diff = (self.lt_p[i] - self.lt_p[j]) * t;
                if i > 0 {
                    self.lt_ap[i] += diff;
                }
                if j > 0 {
                    self.lt_ap[j] -= diff;
                }
            }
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
            self.apply_tau_thomas(n);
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

    /// Evaluates optimal `t*(R)`, exact closed-form `y_g*(R) = normalize(sum gamma_i R_i g_i)`,
    /// exact symmetric multipliers `Lambda_i = sym(G_i R_i)`, `lambda_g`, primal cost, and KKT.
    fn eval_grad_and_multipliers(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        use_trial: bool,
    ) -> (f64, f64) {
        self.solve_optimal_translations(n, m, use_trial);
        let rots = if use_trial {
            &self.r_trial
        } else {
            &self.r_hat
        };
        for i in 0..n {
            self.grad_y[i] = Matrix3::zeros();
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
                self.grad_y[i] += (yi - self.e_rot[e] * yj) * k;
                self.grad_y[j] += (yj - self.e_rot[e].transpose() * yi) * k;
            }
            if t > 0.0 {
                let tv = self.e_trans[e];
                let res_t = self.t_hat[j] - self.t_hat[i] - ri * tv;
                primal += t * res_t.norm_squared();
                self.grad_y[i] -= (tv * res_t.transpose()) * t;
            }
        }

        self.lambda_g = 0.0;
        if has_gravity {
            // Exact closed-form KKT update on S^2: y_g* = normalize(sum gamma_i R_i g_i)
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

        let mut kkt_sq = 0.0_f64;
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
            kkt_sq += g.norm_squared();
            if i > 0 {
                self.g_omg[i] = g;
            }
        }
        let kkt = (kkt_sq / (3.0 * (n as f64))).sqrt();
        (primal, kkt)
    }

    fn apply_rot_thomas(&mut self, n: usize) {
        apply_se3_rot_thomas(
            n,
            self.y_grav,
            &self.g_omg,
            &self.k_sub,
            &self.k_sinv_yaw,
            &self.k_sinv_tilt,
            &mut self.k_w_tmp,
            &mut self.z_omg,
        );
    }

    fn retract_trial(&mut self, n: usize, alpha: f64) {
        self.r_trial[0] = self.r_hat[0];
        for i in 1..n {
            self.r_trial[i] = so3_exp(self.d_omg[i] * alpha) * self.r_hat[i];
        }
    }

    /// Preconditioned Riemannian Conjugate Gradient on `SO(3)^n` (`R_0` gauge fixed, `0 B` heap).
    fn polish_rcg(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        max_iters: usize,
    ) -> (f64, f64, u32) {
        let (mut cost, mut kkt) = self.eval_grad_and_multipliers(n, m, has_gravity, false);
        if kkt <= 1e-10 {
            return (cost, kkt, 0);
        }
        self.apply_rot_thomas(n);
        let mut gz_old = 0.0_f64;
        for i in 1..n {
            self.d_omg[i] = -self.z_omg[i];
            self.prev_g[i] = self.g_omg[i];
            gz_old += self.g_omg[i].dot(&self.z_omg[i]);
        }
        let mut iters = 0_u32;
        for iter in 0..max_iters {
            if kkt <= 1e-9 || gz_old <= 1e-26 {
                break;
            }
            let mut slope = 0.0_f64;
            let mut d_max = 0.0_f64;
            for i in 1..n {
                slope += self.g_omg[i].dot(&self.d_omg[i]);
                d_max = d_max.max(self.d_omg[i].norm());
            }
            if slope >= 0.0 || d_max <= 1e-15 {
                for i in 1..n {
                    self.d_omg[i] = -self.z_omg[i];
                }
                slope = -gz_old;
                d_max = self.d_omg[1..n]
                    .iter()
                    .map(nalgebra::Matrix::norm)
                    .fold(0.0_f64, f64::max);
            }
            let mut alpha = (0.45 / d_max.max(1e-6)).min(1.0);
            let mut accepted = false;
            for _ in 0..12 {
                self.retract_trial(n, alpha);
                let (c_try, k_try) = self.eval_grad_and_multipliers(n, m, has_gravity, true);
                if c_try <= cost + 1e-4 * alpha * slope {
                    self.r_hat[..n].copy_from_slice(&self.r_trial[..n]);
                    if has_gravity {
                        let (c_sync, k_sync) =
                            self.eval_grad_and_multipliers(n, m, has_gravity, false);
                        cost = c_sync;
                        kkt = k_sync;
                    } else {
                        cost = c_try;
                        kkt = k_try;
                    }
                    accepted = true;
                    break;
                }
                alpha *= 0.4;
            }
            if !accepted {
                let (c0, k0) = self.eval_grad_and_multipliers(n, m, has_gravity, false);
                cost = c0;
                kkt = k0;
                break;
            }
            iters = iters.saturating_add(1);
            self.apply_rot_thomas(n);
            let mut gz_new = 0.0_f64;
            let mut pr_num = 0.0_f64;
            for i in 1..n {
                gz_new += self.g_omg[i].dot(&self.z_omg[i]);
                pr_num += (self.g_omg[i] - self.prev_g[i]).dot(&self.z_omg[i]);
            }
            let beta = if (iter + 1) % 24 == 0 || gz_old <= 1e-26 {
                0.0
            } else {
                (pr_num / gz_old).clamp(0.0, 2.0)
            };
            for i in 1..n {
                self.d_omg[i] = -self.z_omg[i] + self.d_omg[i] * beta;
                self.prev_g[i] = self.g_omg[i];
            }
            gz_old = gz_new;
        }
        (cost, kkt, iters)
    }

    /// Refines the raw `L^T v = e_k` negative-curvature witness into a smooth grounded eigenmode
    /// (`v[0] = 0`) and performs rank-3 + Rank-4 `Stiefel(3, 4)^n` saddle escape (`0 B` heap).
    fn attempt_saddle_escape(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        cur_cost: f64,
    ) -> Option<f64> {
        let twist_axis = smooth_witness_and_twist_axis(
            n,
            m,
            &self.r_hat,
            &self.lambda,
            &self.e_from,
            &self.e_to,
            &self.e_rot,
            &self.e_kappa,
            &mut self.esc_r,
            &mut self.esc_sv,
        )?;
        let axes = [twist_axis, Vector3::x(), Vector3::y(), Vector3::z()];

        let mut best_cost = cur_cost;
        let mut found = false;
        for axis in axes {
            for body_mode in [false, true] {
                let mut max_n = 0.0_f64;
                for i in 1..n {
                    let w = if body_mode {
                        self.r_hat[i] * self.esc_r[i].cross(&axis)
                    } else {
                        (self.r_hat[i] * self.esc_r[i]).cross(&axis)
                    };
                    self.d_omg[i] = w;
                    max_n = max_n.max(w.norm());
                }
                if max_n <= 1e-12 {
                    continue;
                }
                for &sign in &[1.0_f64, -1.0_f64] {
                    for &rad in &[1.2_f64, 0.6, 0.25, 0.08, 0.02] {
                        self.retract_trial(n, sign * rad / max_n);
                        let (c_try, _) = self.eval_grad_and_multipliers(n, m, has_gravity, true);
                        if c_try + 1e-8 < best_cost {
                            best_cost = c_try;
                            self.r_best[..n].copy_from_slice(&self.r_trial[..n]);
                            found = true;
                        }
                    }
                }
            }
        }
        if found {
            self.r_hat[..n].copy_from_slice(&self.r_best[..n]);
            let _ = self.eval_grad_and_multipliers(n, m, has_gravity, false);
            return Some(best_cost);
        }
        self.r_best[..n].copy_from_slice(&self.r_hat[..n]);
        if self.staircase.lift_descend_and_round(
            n,
            m,
            has_gravity,
            cur_cost,
            &mut self.r_hat[..n],
            &self.esc_r[..n],
            &self.e_from,
            &self.e_to,
            &self.e_rot,
            &self.e_trans,
            &self.e_kappa,
            &self.e_tau,
            &self.g_cam,
            &self.g_gamma,
            &self.tau_sub,
            &self.tau_s_inv,
        ) {
            let (c_rounded, _) = self.eval_grad_and_multipliers(n, m, has_gravity, false);
            if c_rounded + 1e-6 < cur_cost {
                return Some(c_rounded);
            }
        }
        self.r_hat[..n].copy_from_slice(&self.r_best[..n]);
        let _ = self.eval_grad_and_multipliers(n, m, has_gravity, false);
        None
    }
}

#[path = "cert_se3_bounds.rs"]
mod bounds;
