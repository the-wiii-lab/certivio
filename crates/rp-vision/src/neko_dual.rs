use nalgebra::Matrix3;

use crate::cert_viba::{CovisSchurEdge, MAX_COVIS_EDGES};
use crate::neko_dual_ops::{
    MAX_LANCZOS_K, apply_kappa_thomas_real, build_kappa_thomas_real, build_l_tau_thomas,
    c_imag_conj_mul, c_mul, c_sub, eval_q_operator, extract_pose_graph_with_covis_4dof, inner_c,
    inner_re, jacobi_tridiag_extreme, project_orth_u, scale_vec, vec_norm,
};
use crate::neko_ldlt::{DualProofKind, SparseHermitianLdlt};
use crate::pose_graph::{MAX_PG_EDGES, MAX_PG_NODES, PoseGraph};

const NEKO_DUAL_MAX_EDGES: usize = MAX_PG_EDGES + MAX_COVIS_EDGES;
const LANCZOS_DIRECT_K: usize = 24;
const LDLT_CERT_SHIFTS: [f64; 6] = [1.0e-10, 1.0e-9, 1.0e-8, 1.0e-6, 1.0e-5, 1.0e-4];

/// Global-optimality certificate for a 4-DoF gravity-locked pose graph (`SE(2) x R`, `S(u) >= 0`).
///
/// Certification is granted **if and only if** exact sparse Hermitian `L D L^H` factorization of
/// the ungrounded augmented block matrix `M_eps(u*)` succeeds with all `2n - 1` pivots strictly
/// above the Higham IEEE-754 backward-error floor (`proof.is_exact_certified()`) and `kkt <= 1e-4`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NekoDualCertificate {
    pub certified_global_optimal: bool,
    pub proof: DualProofKind,
    pub node_count: usize,
    pub edge_count: usize,
    pub primal_cost: f64,
    pub dual_lower_bound: f64,
    pub duality_gap_bound: f64,
    pub relative_gap: f64,
    pub kkt_residual: f64,
    pub lambda_min_perp: f64,
    pub ritz_residual: f64,
    pub ldlt_pivots_verified: usize,
    pub ldlt_nnz_l: usize,
    pub ldlt_min_pivot: f64,
    pub ldlt_shift_eps: f64,
    pub grounded_zero_shift_ok: bool,
    pub saddle_escapes: u32,
    pub rcg_iters: u32,
}

/// Zero-allocation Exact Complex-Hermitian 4-DoF Global Optimality Dual Certifier & Spectral
/// Saddle Escaper (`#![forbid(unsafe_code)]`, `0` heap allocs during certification).
#[derive(Debug, Clone)]
pub struct NekoDualCertifier {
    pub(crate) e_from: Vec<u16>,
    pub(crate) e_to: Vec<u16>,
    pub(crate) e_u: Vec<[f64; 2]>,
    pub(crate) e_dp: Vec<[f64; 2]>,
    pub(crate) e_kappa: Vec<f64>,
    pub(crate) e_tau: Vec<f64>,
    pub(crate) u_hat: Vec<[f64; 2]>,
    pub(crate) u_trial: Vec<[f64; 2]>,
    pub(crate) p_hat: Vec<[f64; 2]>,
    pub(crate) lambda: Vec<f64>,
    pub(crate) grad_u: Vec<[f64; 2]>,
    pub(crate) d_theta: Vec<f64>,
    pub(crate) g_theta: Vec<f64>,
    pub(crate) prev_g_theta: Vec<f64>,
    pub(crate) z_theta: Vec<f64>,
    pub(crate) k_sub: Vec<f64>,
    pub(crate) k_w: Vec<f64>,
    // Exact scalar tridiagonal Thomas preconditioner for translation Laplacian L_tau
    pub(crate) tau_diag: Vec<f64>,
    pub(crate) tau_sub: Vec<f64>,
    pub(crate) tau_s_inv: Vec<f64>,
    pub(crate) tau_w: Vec<[f64; 2]>,
    // Complex CG scratch for L_tau * x = rhs (Re & Im channels solved jointly)
    pub(crate) lt_rhs: Vec<[f64; 2]>,
    pub(crate) lt_x: Vec<[f64; 2]>,
    pub(crate) lt_r: Vec<[f64; 2]>,
    pub(crate) lt_z: Vec<[f64; 2]>,
    pub(crate) lt_p: Vec<[f64; 2]>,
    pub(crate) lt_ap: Vec<[f64; 2]>,
    // Real tridiagonal Thomas scratch for Riemannian Newton-CG
    pub(crate) s_diag: Vec<f64>,
    pub(crate) s_s_inv: Vec<f64>,
    pub(crate) si_p: Vec<[f64; 2]>,
    pub(crate) si_ap: Vec<[f64; 2]>,
    // Full-reorthogonalized Hermitian Lanczos basis (diagnostic eigenvalue readout only)
    pub(crate) lanczos_v: Vec<[f64; 2]>,
    pub(crate) lanczos_w: Vec<[f64; 2]>,
    pub(crate) ritz_vec: Vec<[f64; 2]>,
    // Pre-allocated scratch (avoids stack bloat while preserving 0 B runtime heap alloc)
    pub(crate) r_tilts: Vec<Matrix3<f64>>,
    pub(crate) tmp_src: Vec<[f64; 2]>,
    pub(crate) tmp_out: Vec<[f64; 2]>,
    pub(crate) u_best_esc: Vec<[f64; 2]>,
    pub(crate) ldlt: SparseHermitianLdlt,
    pub last_cert: NekoDualCertificate,
}

impl NekoDualCertifier {
    #[must_use]
    pub fn new() -> Self {
        Self {
            e_from: vec![0; NEKO_DUAL_MAX_EDGES],
            e_to: vec![0; NEKO_DUAL_MAX_EDGES],
            e_u: vec![[1.0, 0.0]; NEKO_DUAL_MAX_EDGES],
            e_dp: vec![[0.0, 0.0]; NEKO_DUAL_MAX_EDGES],
            e_kappa: vec![0.0; NEKO_DUAL_MAX_EDGES],
            e_tau: vec![0.0; NEKO_DUAL_MAX_EDGES],
            u_hat: vec![[1.0, 0.0]; MAX_PG_NODES],
            u_trial: vec![[1.0, 0.0]; MAX_PG_NODES],
            p_hat: vec![[0.0, 0.0]; MAX_PG_NODES],
            lambda: vec![0.0; MAX_PG_NODES],
            grad_u: vec![[0.0, 0.0]; MAX_PG_NODES],
            d_theta: vec![0.0; MAX_PG_NODES],
            g_theta: vec![0.0; MAX_PG_NODES],
            prev_g_theta: vec![0.0; MAX_PG_NODES],
            z_theta: vec![0.0; MAX_PG_NODES],
            k_sub: vec![0.0; MAX_PG_NODES],
            k_w: vec![0.0; MAX_PG_NODES],
            tau_diag: vec![0.0; MAX_PG_NODES],
            tau_sub: vec![0.0; MAX_PG_NODES],
            tau_s_inv: vec![0.0; MAX_PG_NODES],
            tau_w: vec![[0.0, 0.0]; MAX_PG_NODES],
            lt_rhs: vec![[0.0, 0.0]; MAX_PG_NODES],
            lt_x: vec![[0.0, 0.0]; MAX_PG_NODES],
            lt_r: vec![[0.0, 0.0]; MAX_PG_NODES],
            lt_z: vec![[0.0, 0.0]; MAX_PG_NODES],
            lt_p: vec![[0.0, 0.0]; MAX_PG_NODES],
            lt_ap: vec![[0.0, 0.0]; MAX_PG_NODES],
            s_diag: vec![0.0; MAX_PG_NODES],
            s_s_inv: vec![0.0; MAX_PG_NODES],
            si_p: vec![[0.0, 0.0]; MAX_PG_NODES],
            si_ap: vec![[0.0, 0.0]; MAX_PG_NODES],
            lanczos_v: vec![[0.0, 0.0]; MAX_LANCZOS_K * MAX_PG_NODES],
            lanczos_w: vec![[0.0, 0.0]; MAX_PG_NODES],
            ritz_vec: vec![[0.0, 0.0]; MAX_PG_NODES],
            r_tilts: vec![Matrix3::identity(); MAX_PG_NODES],
            tmp_src: vec![[0.0, 0.0]; MAX_PG_NODES],
            tmp_out: vec![[0.0, 0.0]; MAX_PG_NODES],
            u_best_esc: vec![[0.0, 0.0]; MAX_PG_NODES],
            ldlt: SparseHermitianLdlt::new(),
            last_cert: NekoDualCertificate::default(),
        }
    }

    pub fn reset(&mut self) {
        self.last_cert = NekoDualCertificate::default();
    }

    pub fn certify_pose_graph(&mut self, pg: &PoseGraph) -> NekoDualCertificate {
        self.certify_pose_graph_with_covis(pg, &[])
    }

    /// Certifies global optimality of a 4-DoF gravity-locked `PoseGraph` fused with exact
    /// landmark-eliminated `GlobalSparseBa` co-visibility Schur edges (`0 B` runtime heap).
    pub fn certify_pose_graph_with_covis(
        &mut self,
        pg: &PoseGraph,
        covis: &[CovisSchurEdge],
    ) -> NekoDualCertificate {
        let n = pg.node_count();
        let m_pg = pg.edge_count();
        if n < 3 || m_pg < 2 {
            self.last_cert = NekoDualCertificate {
                certified_global_optimal: false,
                proof: DualProofKind::Uncertified { dim: 0, required_nnz: 0 },
                node_count: n,
                edge_count: m_pg,
                ..NekoDualCertificate::default()
            };
            return self.last_cert;
        }
        let (m, w_scale) = extract_pose_graph_with_covis_4dof(
            pg,
            covis,
            &mut self.r_tilts,
            &mut self.u_hat,
            &mut self.e_from,
            &mut self.e_to,
            &mut self.e_u,
            &mut self.e_dp,
            &mut self.e_kappa,
            &mut self.e_tau,
        );
        self.build_l_tau_precond(n, m);
        self.certify_loaded_problem(n, m, w_scale, 4)
    }

    /// Loads a synthetic 4-DoF planar graph `(edges, init_yaws)` for formal verification (`0` allocs).
    #[allow(clippy::type_complexity)]
    pub fn certify_synthetic_4dof(
        &mut self,
        init_yaws: &[f64],
        edges: &[(usize, usize, f64, [f64; 2], f64, f64)],
        allow_escapes: u32,
    ) -> NekoDualCertificate {
        let n = init_yaws.len().min(MAX_PG_NODES);
        let m = edges.len().min(MAX_PG_EDGES);
        if n < 3 || m < 2 {
            return NekoDualCertificate::default();
        }
        let mut max_w = 1.0_f64;
        for &(i, j, dyaw, dp, k, t) in &edges[..m] {
            let _ = (i, j, dyaw, dp);
            max_w = max_w.max(k).max(t);
        }
        let inv_w = 1.0 / max_w;
        for (i, &ang) in init_yaws[..n].iter().enumerate() {
            let (s, c) = ang.sin_cos();
            self.u_hat[i] = [c, s];
        }
        for (idx, &(i, j, dyaw, dp, k, t)) in edges[..m].iter().enumerate() {
            let (s, c) = dyaw.sin_cos();
            self.e_from[idx] = i as u16;
            self.e_to[idx] = j as u16;
            self.e_u[idx] = [c, s];
            self.e_dp[idx] = dp;
            self.e_kappa[idx] = k * inv_w;
            self.e_tau[idx] = t * inv_w;
        }
        self.build_l_tau_precond(n, m);
        self.certify_loaded_problem(n, m, max_w, allow_escapes)
    }

    #[must_use]
    pub fn recovered_yaw_rad(&self, idx: usize) -> f64 {
        let u = self.u_hat[idx];
        u[1].atan2(u[0])
    }

    fn build_l_tau_precond(&mut self, n: usize, m: usize) {
        build_l_tau_thomas(
            n,
            &self.e_from[..m],
            &self.e_to[..m],
            &self.e_tau[..m],
            &mut self.tau_diag,
            &mut self.tau_sub,
            &mut self.tau_s_inv,
        );
    }

    /// Evaluates `grad_u = Q * v = (L_kappa + D_tau) * v - B^H * (L_tau^+ * B * v)` and returns `v^H Q v`.
    fn eval_q_vec(&mut self, n: usize, m: usize, use_trial: bool) -> f64 {
        let v = if use_trial {
            &self.u_trial[..n]
        } else {
            &self.u_hat[..n]
        };
        eval_q_operator(
            n,
            v,
            &self.e_from[..m],
            &self.e_to[..m],
            &self.e_u[..m],
            &self.e_dp[..m],
            &self.e_kappa[..m],
            &self.e_tau[..m],
            &self.tau_sub,
            &self.tau_s_inv,
            &mut self.lt_rhs,
            &mut self.tau_w,
            &mut self.lt_x,
            &mut self.lt_r,
            &mut self.lt_z,
            &mut self.lt_p,
            &mut self.lt_ap,
            &mut self.grad_u,
        )
    }

    /// Evaluates `self.tmp_out = S(u_hat) * self.tmp_src` projected onto `u_hat^perp`.
    fn apply_s_perp_scratch(&mut self, n: usize, m: usize) {
        self.u_trial[..n].copy_from_slice(&self.tmp_src[..n]);
        project_orth_u(&self.u_hat[..n], &mut self.u_trial[..n]);
        let _ = self.eval_q_vec(n, m, true);
        for i in 0..n {
            let li = self.lambda[i];
            self.tmp_out[i] = [
                self.grad_u[i][0] - li * self.u_trial[i][0],
                self.grad_u[i][1] - li * self.u_trial[i][1],
            ];
        }
        project_orth_u(&self.u_hat[..n], &mut self.tmp_out[..n]);
    }

    /// Runs Exact Steihaug-Toint Riemannian Newton-CG on `(S^1)^n` minimizing `J(u) = u^H Q u`
    /// using the exact Schur-complement Hessian action `(H_theta p)_k = Im(conj(u_k)(Q(i p u))_k) - lambda_k p_k`
    /// preconditioned by the 1D tridiagonal Laplacian Thomas solver (quadratic convergence to `kkt < 1e-8`).
    fn polish_rcg(&mut self, n: usize, m: usize, max_outer: usize) -> (f64, f64, u32) {
        let mut cost = self.eval_q_vec(n, m, false);
        let mut grad_valid = true;
        let mut mu = 1e-4_f64;
        let mut built_mu = -1.0_f64;
        let mut iters = 0_u32;
        let outer_cap = max_outer.min(64);
        let cg_cap = if n > 600 { 96 } else { 36 };

        for _ in 0..outer_cap {
            if !grad_valid {
                cost = self.eval_q_vec(n, m, false);
            }
            if (mu - built_mu).abs() > 1e-12 * built_mu.abs().max(1.0) {
                build_kappa_thomas_real(
                    n,
                    mu,
                    &self.e_from[..m],
                    &self.e_to[..m],
                    &self.e_kappa[..m],
                    &mut self.s_diag,
                    &mut self.k_sub,
                    &mut self.s_s_inv,
                );
                built_mu = mu;
            }
            let mut kkt_max = 0.0_f64;
            for i in 0..n {
                let gq = self.grad_u[i];
                let u = self.u_hat[i];
                self.lambda[i] = u[0] * gq[0] + u[1] * gq[1];
                let gt = c_imag_conj_mul(u, gq);
                self.g_theta[i] = gt;
                kkt_max = kkt_max.max(gt.abs());
            }
            if kkt_max < 1e-8 {
                break;
            }
            // Solve damped Riemannian Newton system `(H_theta + mu I) x = -g_theta` (`x[0] = 0`)
            for i in 0..n {
                self.d_theta[i] = 0.0;
                self.prev_g_theta[i] = if i == 0 { 0.0 } else { -self.g_theta[i] };
            }
            apply_kappa_thomas_real(
                n,
                &self.k_sub,
                &self.s_s_inv,
                &self.prev_g_theta,
                &mut self.k_w,
                &mut self.z_theta,
            );
            let mut rz_old = 0.0_f64;
            for i in 0..n {
                self.si_p[i][0] = if i == 0 { 0.0 } else { self.z_theta[i] };
                if i > 0 {
                    rz_old += self.prev_g_theta[i] * self.z_theta[i];
                }
            }
            if rz_old < 1e-22 {
                break;
            }
            let cg_tol = (rz_old * 1e-8).max(1e-22);
            grad_valid = false;
            for cg_it in 0..cg_cap {
                self.u_trial[0] = [0.0, 0.0];
                for i in 1..n {
                    let pi = self.si_p[i][0];
                    let u = self.u_hat[i];
                    self.u_trial[i] = [-pi * u[1], pi * u[0]];
                }
                let _ = self.eval_q_vec(n, m, true);
                let mut pap = 0.0_f64;
                for i in 1..n {
                    let pi = self.si_p[i][0];
                    let api =
                        c_imag_conj_mul(self.u_hat[i], self.grad_u[i]) + (mu - self.lambda[i]) * pi;
                    self.si_ap[i][0] = api;
                    pap += pi * api;
                }
                if pap <= 1e-20 || !pap.is_finite() {
                    if cg_it == 0 {
                        for i in 1..n {
                            self.d_theta[i] = self.z_theta[i];
                        }
                    }
                    break;
                }
                let alpha = rz_old / pap;
                for i in 1..n {
                    self.d_theta[i] += alpha * self.si_p[i][0];
                    self.prev_g_theta[i] -= alpha * self.si_ap[i][0];
                }
                apply_kappa_thomas_real(
                    n,
                    &self.k_sub,
                    &self.s_s_inv,
                    &self.prev_g_theta,
                    &mut self.k_w,
                    &mut self.z_theta,
                );
                let mut rz_new = 0.0_f64;
                for i in 1..n {
                    rz_new += self.prev_g_theta[i] * self.z_theta[i];
                }
                if rz_new <= cg_tol || !rz_new.is_finite() {
                    break;
                }
                let beta = rz_new / rz_old;
                for i in 1..n {
                    self.si_p[i][0] = self.z_theta[i] + beta * self.si_p[i][0];
                }
                rz_old = rz_new;
            }

            let mut dir_deriv = 0.0_f64;
            let mut d_max = 0.0_f64;
            for i in 1..n {
                dir_deriv += self.g_theta[i] * self.d_theta[i];
                d_max = d_max.max(self.d_theta[i].abs());
            }
            if dir_deriv >= 0.0 || d_max < 1e-14 {
                mu = (mu * 10.0).min(1e4);
                continue;
            }
            let mut step = (1.0_f64).min(0.65 / d_max.max(1e-6));
            let mut accepted = false;
            for _ in 0..10 {
                self.u_trial[0] = self.u_hat[0];
                for i in 1..n {
                    let (sa, ca) = (step * self.d_theta[i]).sin_cos();
                    let u = self.u_hat[i];
                    let nx = u[0] * ca - u[1] * sa;
                    let ny = u[0] * sa + u[1] * ca;
                    let inv = 1.0 / nx.hypot(ny).max(1e-15);
                    self.u_trial[i] = [nx * inv, ny * inv];
                }
                let trial_cost = self.eval_q_vec(n, m, true);
                if trial_cost <= cost + 1e-4 * step * dir_deriv {
                    self.u_hat[..n].copy_from_slice(&self.u_trial[..n]);
                    cost = trial_cost;
                    accepted = true;
                    grad_valid = true;
                    break;
                }
                step *= 0.4;
            }
            if accepted {
                iters += 1;
                mu = (mu * 0.25).max(1e-7);
            } else {
                mu = (mu * 10.0).min(1e4);
                if mu >= 1e4 {
                    break;
                }
            }
        }
        // Final exact KKT multipliers & optimal translations
        cost = self.eval_q_vec(n, m, false);
        let mut kkt_max = 0.0_f64;
        for i in 0..n {
            self.p_hat[i] = [-self.lt_x[i][0], -self.lt_x[i][1]];
            self.lambda[i] =
                self.u_hat[i][0] * self.grad_u[i][0] + self.u_hat[i][1] * self.grad_u[i][1];
            kkt_max = kkt_max.max(c_imag_conj_mul(self.u_hat[i], self.grad_u[i]).abs());
        }
        (cost, kkt_max, iters)
    }

    /// Runs full-reorthogonalized direct Hermitian Lanczos on `S(u)` (diagnostic readout & fallback
    /// negative direction only; global optimality certification is decided strictly by exact LDL^H).
    fn run_lanczos_min_eig(&mut self, n: usize, m: usize, steps: usize) -> (f64, f64) {
        let k_max = steps.min(MAX_LANCZOS_K).min(n.saturating_sub(1));
        if k_max == 0 {
            return (0.0, 0.0);
        }
        // Deterministic initial unit vector orthogonal to u_hat
        for i in 0..n {
            let h = ((i as u64)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407)
                >> 32) as f64;
            let ang = h * 1.462_918_079_267_159_6e-9;
            let (s, c) = ang.sin_cos();
            self.lanczos_v[i] = [c, s];
        }
        project_orth_u(&self.u_hat[..n], &mut self.lanczos_v[..n]);
        let n0 = vec_norm(&self.lanczos_v[..n]);
        if n0 < 1e-14 {
            return (0.0, 0.0);
        }
        scale_vec(&mut self.lanczos_v[..n], 1.0 / n0);

        let mut alpha = [0.0_f64; MAX_LANCZOS_K];
        let mut beta = [0.0_f64; MAX_LANCZOS_K];
        let mut actual_k = 0_usize;

        for j in 0..k_max {
            let v_off = j * MAX_PG_NODES;
            self.tmp_src[..n].copy_from_slice(&self.lanczos_v[v_off..v_off + n]);
            self.apply_s_perp_scratch(n, m);
            self.lanczos_w[..n].copy_from_slice(&self.tmp_out[..n]);

            let aj = inner_re(&self.lanczos_v[v_off..v_off + n], &self.lanczos_w[..n]);
            alpha[j] = aj;
            actual_k = j + 1;

            for _ in 0..2 {
                for l in 0..=j {
                    let l_off = l * MAX_PG_NODES;
                    let dot = inner_c(&self.lanczos_v[l_off..l_off + n], &self.lanczos_w[..n]);
                    for i in 0..n {
                        let p = c_mul(dot, self.lanczos_v[l_off + i]);
                        self.lanczos_w[i] = c_sub(self.lanczos_w[i], p);
                    }
                }
                project_orth_u(&self.u_hat[..n], &mut self.lanczos_w[..n]);
            }

            let bj = vec_norm(&self.lanczos_w[..n]);
            beta[j] = bj;
            if bj < 1e-12 || j + 1 >= k_max {
                break;
            }
            let next_off = (j + 1) * MAX_PG_NODES;
            let inv_b = 1.0 / bj;
            for i in 0..n {
                self.lanczos_v[next_off + i] =
                    [self.lanczos_w[i][0] * inv_b, self.lanczos_w[i][1] * inv_b];
            }
        }

        let (eig_val, eig_vec) =
            jacobi_tridiag_extreme(&alpha[..actual_k], &beta[..actual_k], false);
        for i in 0..n {
            let mut acc = [0.0_f64; 2];
            for (l, &coeff) in eig_vec.iter().take(actual_k).enumerate() {
                let v = self.lanczos_v[l * MAX_PG_NODES + i];
                acc[0] += coeff * v[0];
                acc[1] += coeff * v[1];
            }
            self.ritz_vec[i] = acc;
        }
        project_orth_u(&self.u_hat[..n], &mut self.ritz_vec[..n]);
        let rn = vec_norm(&self.ritz_vec[..n]);
        if rn > 1e-14 {
            scale_vec(&mut self.ritz_vec[..n], 1.0 / rn);
        }

        self.tmp_src[..n].copy_from_slice(&self.ritz_vec[..n]);
        self.apply_s_perp_scratch(n, m);
        let rayleigh = inner_re(&self.tmp_src[..n], &self.tmp_out[..n]);
        let mut res_sq = 0.0_f64;
        for i in 0..n {
            let dr = self.tmp_out[i][0] - rayleigh * self.tmp_src[i][0];
            let di = self.tmp_out[i][1] - rayleigh * self.tmp_src[i][1];
            res_sq += dr * dr + di * di;
        }
        let _ = eig_val;
        (rayleigh, res_sq.sqrt())
    }

    /// Certifies global optimality via Exact Sparse Hermitian `L D L^H` Sylvester Inertia on the
    /// augmented matrix `M_eps(u*)` (zero Krylov blind spots). Negative pivots trigger constructive
    /// escape (`L^H v = e_k`) + geodesic re-polishing.
    fn certify_loaded_problem(
        &mut self,
        n: usize,
        m: usize,
        w_scale: f64,
        max_escapes: u32,
    ) -> NekoDualCertificate {
        let mut total_rcg = 0_u32;
        let mut escapes = 0_u32;
        let (mut cost, mut kkt, iters) = self.polish_rcg(n, m, 150);
        total_rcg += iters;

        let mut proof = DualProofKind::Uncertified {
            dim: 2 * n - 1,
            required_nnz: 0,
        };
        let mut grounded_ok = false;

        for attempt in 0..=max_escapes {
            // 1. Exact Gauge-Grounded Zero-Shift Sparse LDL^H on M_0(u*) (size 2n - 2, eps = 0.0)
            let grounded = self.ldlt.factor_augmented_m(
                n,
                m,
                &self.e_from[..m],
                &self.e_to[..m],
                &self.e_u[..m],
                &self.e_dp[..m],
                &self.e_kappa[..m],
                &self.e_tau[..m],
                &self.lambda[..n],
                0.0,
                false,
                Some(&mut self.ritz_vec[..n]),
            );
            grounded_ok = matches!(grounded, DualProofKind::ExactSparseLdlt { .. });

            // 2. Exact Full Ungrounded Sparse LDL^H on M_eps(u*) (size 2n - 1, keeps u_0)
            // Proves S(u*) + eps * I > 0 unconditionally across ALL of C^n (no KKT approximation!).
            let mut full_res = grounded;
            for &eps in &LDLT_CERT_SHIFTS {
                full_res = self.ldlt.factor_augmented_m(
                    n,
                    m,
                    &self.e_from[..m],
                    &self.e_to[..m],
                    &self.e_u[..m],
                    &self.e_dp[..m],
                    &self.e_kappa[..m],
                    &self.e_tau[..m],
                    &self.lambda[..n],
                    eps,
                    true,
                    Some(&mut self.ritz_vec[..n]),
                );
                if matches!(full_res, DualProofKind::ExactSparseLdlt { .. }) {
                    break;
                }
            }
            proof = match full_res {
                DualProofKind::ExactSparseLdlt {
                    dim,
                    pivots_verified,
                    nnz_l,
                    min_pivot,
                    shift_eps,
                    ..
                } => DualProofKind::ExactSparseLdlt {
                    dim,
                    pivots_verified,
                    nnz_l,
                    min_pivot,
                    shift_eps,
                    grounded_zero_shift_ok: grounded_ok,
                },
                other => other,
            };

            if matches!(proof, DualProofKind::ExactSparseLdlt { .. }) || attempt >= max_escapes {
                break;
            }
            // Constructive saddle/local-minimum escape from exact LDL^H witness (L^H v = e_k)
            project_orth_u(&self.u_hat[..n], &mut self.ritz_vec[..n]);
            let rn = vec_norm(&self.ritz_vec[..n]);
            if rn > 1e-12 {
                scale_vec(&mut self.ritz_vec[..n], 1.0 / rn);
            } else {
                let _ = self.run_lanczos_min_eig(n, m, LANCZOS_DIRECT_K);
            }
            if !self.try_escape_along_ritz(n, m, &mut cost) {
                let (eig_d, _) = self.run_lanczos_min_eig(n, m, LANCZOS_DIRECT_K);
                if eig_d >= -1e-6 || !self.try_escape_along_ritz(n, m, &mut cost) {
                    break;
                }
            }
            escapes += 1;
            let (c2, k2, it2) = self.polish_rcg(n, m, 150);
            cost = c2;
            kkt = k2;
            total_rcg += it2;
        }

        // Diagnostic spectral margin estimate via direct Lanczos (informational only; NEVER decides certification!)
        let (diag_eig, diag_res) = self.run_lanczos_min_eig(n, m, LANCZOS_DIRECT_K);

        let primal_scaled = cost * w_scale;
        let (pivots_ver, nnz_l, min_piv, shift_eps, gap_bound, certified) = match proof {
            DualProofKind::ExactSparseLdlt {
                pivots_verified,
                nnz_l,
                min_pivot,
                shift_eps,
                ..
            } => {
                // Rigorous unconditional bound: S(u*) + shift_eps*I > 0 => 0 <= J(u*) - J* <= n * shift_eps
                let gb = (n as f64) * shift_eps * w_scale;
                (
                    pivots_verified,
                    nnz_l,
                    min_pivot * w_scale,
                    shift_eps,
                    gb,
                    kkt <= 1e-4,
                )
            }
            DualProofKind::TrivialSmallGraph | DualProofKind::UncertifiedOverflow => {
                (0, 0, 0.0, 0.0, f64::INFINITY, false)
            }
            DualProofKind::IndefiniteWitness { neg_pivot_val, .. } => {
                let gb = (n as f64) * (-neg_pivot_val).max(1e-3) * w_scale;
                (0, 0, neg_pivot_val * w_scale, 0.0, gb, false)
            }
            DualProofKind::Uncertified { required_nnz, .. } => {
                (0, required_nnz, 0.0, 0.0, f64::INFINITY, false)
            }
        };
        let dual_lb = if gap_bound.is_finite() {
            primal_scaled - gap_bound
        } else {
            f64::NEG_INFINITY
        };
        let rel_gap = if gap_bound.is_finite() {
            gap_bound / (1.0 + primal_scaled.abs())
        } else {
            f64::INFINITY
        };
        let eig_lb_scaled = if certified && grounded_ok {
            (diag_eig - diag_res).max(0.0) * w_scale
        } else if certified {
            (-shift_eps) * w_scale
        } else {
            (diag_eig - diag_res).min(min_piv / w_scale.max(1e-12)) * w_scale
        };

        self.last_cert = NekoDualCertificate {
            certified_global_optimal: certified,
            proof,
            node_count: n,
            edge_count: m,
            primal_cost: primal_scaled,
            dual_lower_bound: dual_lb,
            duality_gap_bound: gap_bound,
            relative_gap: rel_gap,
            kkt_residual: kkt * w_scale,
            lambda_min_perp: eig_lb_scaled,
            ritz_residual: diag_res * w_scale,
            ldlt_pivots_verified: pivots_ver,
            ldlt_nnz_l: nnz_l,
            ldlt_min_pivot: min_piv,
            ldlt_shift_eps: shift_eps,
            grounded_zero_shift_ok: grounded_ok,
            saddle_escapes: escapes,
            rcg_iters: total_rcg,
        };
        self.last_cert
    }

    fn try_escape_along_ritz(&mut self, n: usize, m: usize, cost: &mut f64) -> bool {
        let mut best_step_cost = *cost;
        let mut escaped = false;
        let sn = (n as f64).sqrt();
        for &alpha in &[
            -4.0, -1.5, -0.5, -0.15, -0.04, -0.01, 0.01, 0.04, 0.15, 0.5, 1.5, 4.0,
        ] {
            let s = alpha * sn;
            for i in 0..n {
                let nx = self.u_hat[i][0] + s * self.ritz_vec[i][0];
                let ny = self.u_hat[i][1] + s * self.ritz_vec[i][1];
                let norm = nx.hypot(ny);
                self.u_trial[i] = if norm > 1e-12 {
                    [nx / norm, ny / norm]
                } else {
                    self.u_hat[i]
                };
            }
            let c_try = self.eval_q_vec(n, m, true);
            if c_try < best_step_cost - 1e-9 {
                best_step_cost = c_try;
                self.u_best_esc[..n].copy_from_slice(&self.u_trial[..n]);
                escaped = true;
            }
        }
        for i in 0..n {
            let v = self.ritz_vec[i];
            let norm = v[0].hypot(v[1]);
            self.u_trial[i] = if norm > 1e-12 {
                [v[0] / norm, v[1] / norm]
            } else {
                self.u_hat[i]
            };
        }
        let c_spec = self.eval_q_vec(n, m, true);
        if c_spec < best_step_cost - 1e-9 {
            best_step_cost = c_spec;
            self.u_best_esc[..n].copy_from_slice(&self.u_trial[..n]);
            escaped = true;
        }
        if escaped {
            self.u_hat[..n].copy_from_slice(&self.u_best_esc[..n]);
            *cost = best_step_cost;
        }
        escaped
    }
}

impl Default for NekoDualCertifier {
    fn default() -> Self {
        Self::new()
    }
}
