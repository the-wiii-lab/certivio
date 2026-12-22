//! Offline certificate snapshot exporter & synthetic unit-test entrypoint for `CertBA-SE3`
//! (`#![forbid(unsafe_code)]`). Only invoked offline after flight completion (`0 B` hot-path heap).

use nalgebra::{Matrix3, Vector3};
use rp_domain::Pose3;

use crate::cert_ba_schur::SyntheticStereoObs;
use crate::cert_ba_se3::{CertBaSe3Certificate, CertBaSe3Certifier, CertGateKind};
use crate::fp_verify::{
    AnisoGapInputs, ShiftedQuadGapInputs, add_up, compute_anisotropic_gap_bounds_up,
    compute_polar_feasibility_with_radii, compute_shifted_quad_gap_bound_up, mul_up, sqrt_up,
};
use crate::neko_ldlt::DualProofKind;
use crate::pose_graph::{MAX_PG_EDGES, MAX_PG_NODES};
use crate::se3_ldlt::SparseRealSe3Ldlt;

/// Structured outcome of grounded/shifted Cholesky verification in `CertBA-SE3`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GroundedCertOutcome {
    pub(crate) proof: DualProofKind,
    pub(crate) rump_alpha: f64,
    pub(crate) mat_asm_err: f64,
    pub(crate) total_asm_err: f64,
    pub(crate) delta_feas: f64,
    pub(crate) eta_g_ub: f64,
    pub(crate) delta_h: f64,
    pub(crate) b_frob_ub: f64,
    pub(crate) z_feas_sq_ub: f64,
    pub(crate) r_max: usize,
    pub(crate) grounded_ok: bool,
    pub(crate) grounded_mu_lb: f64,
    pub(crate) gap_aniso_norm: f64,
    pub(crate) gap_iso_norm: f64,
    pub(crate) gap_shift_norm: f64,
}

const CERTBA_SHIFTS: [f64; 6] = [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4];

/// Plain-data normalized relative-pose edge exported for independent certificate verification.
#[derive(Debug, Clone, Copy)]
pub struct CertBaEdgeSnapshot {
    pub i: u16,
    pub j: u16,
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
    pub kappa: f64,
    pub tau: f64,
}

/// Plain-data normalized landmark-Schur camera pair exported for independent verification.
#[derive(Debug, Clone, Copy)]
pub struct CertBaPairSnapshot {
    pub i: u16,
    pub k: u16,
    pub c_ik: f64,
    pub p_i: [f64; 3],
    pub q_k: [f64; 3],
    pub s_ik: [[f64; 3]; 3],
    pub h_ii: [[f64; 3]; 3],
    pub h_kk: [[f64; 3]; 3],
}

/// Complete self-contained snapshot of a `CertBA-SE3` optimization problem, solution, and dual
/// multipliers so an independent external verifier can recompute KKT residual, primal-dual gap,
/// and Rump (2006) floating-point positive-definiteness from scratch without calling the solver.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct CertBaProblemSnapshot {
    pub n: usize,
    pub has_gravity: bool,
    pub w_scale: f64,
    pub p0_w: [f64; 3],
    pub edges: Vec<CertBaEdgeSnapshot>,
    pub ba_pairs: Vec<CertBaPairSnapshot>,
    pub g_cam: Vec<[f64; 3]>,
    pub g_gamma: Vec<f64>,
    pub r_hat: Vec<[[f64; 3]; 3]>,
    pub t_hat: Vec<[f64; 3]>,
    pub y_grav: [f64; 3],
    pub lambda_r: Vec<[[f64; 3]; 3]>,
    pub lambda_g: f64,
    pub shift_eps: f64,
    pub rump_alpha: f64,
    pub schur_assembly_err: f64,
    pub mat_assembly_err: f64,
    pub delta_feas: f64,
    pub delta_h: f64,
    pub b_frob_ub: f64,
    pub r_max: usize,
    pub grounded_mu_lb: f64,
    pub solver_free_grad_frob: f64,
    pub solver_primal_cost: f64,
    pub solver_primal_cost_lo: f64,
    pub solver_primal_cost_hi: f64,
    pub solver_dual_lower_bound: f64,
    pub solver_gap_bound: f64,
    pub solver_gap_iso_bound: f64,
    pub solver_relative_gap: f64,
    pub solver_rel_gap_defined: bool,
    pub solver_kkt_residual: f64,
    pub solver_certified: bool,
    pub solver_cert_gate_kind: String,
    pub allow_abs_zero_gate: bool,
    pub solver_grounded_zero_ok: bool,
    pub dropped_lms_pair_cap: usize,
}

#[inline]
fn mat3_to_arr(m: &Matrix3<f64>) -> [[f64; 3]; 3] {
    [
        [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
        [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
        [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
    ]
}

impl CertBaSe3Certifier {
    /// End-to-end Rump (2006) Thm. 2.3 + Higham (§3.1/§10.3) floating-point certification:
    /// 1) Computes exact polar-factor feasibility defect `delta_feas >= ||Z^feas - X_hat||_F`.
    /// 2) Runs grounded zero-shift sparse Cholesky `L L^T` proving `M_0_exact > mu_0 * I` in `R`
    ///    (`mu_0 = 1e-8`, fallback `1e-9`), computes `H_hat = fl(B_f X_f + B_0 Y_0)` directly
    ///    from stored binary64 `B = [B_f, B_0]`, solves `L L^T U = H_hat`, and computes the
    ///    directed-rounding Theorem 1A anisotropic + scalar-`mu` gap bounds (`0 B` heap).
    /// 3) Falls back to shifted `M_eps` (Theorem 1B) only when grounded `M_0` fails.
    pub(crate) fn factor_grounded_and_shifted_ba(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        schur_asm_err: f64,
        ldlt: &mut SparseRealSe3Ldlt,
    ) -> GroundedCertOutcome {
        let Some((delta_feas, eta_g_ub)) = compute_polar_feasibility_with_radii(
            &self.r_hat,
            n,
            has_gravity,
            self.y_grav,
            Some(&mut self.r_dist_ub),
        ) else {
            return GroundedCertOutcome {
                proof: DualProofKind::Uncertified {
                    dim: 4 * n,
                    required_nnz: 0,
                },
                rump_alpha: 0.0,
                mat_asm_err: 0.0,
                total_asm_err: schur_asm_err,
                delta_feas: f64::INFINITY,
                eta_g_ub: f64::INFINITY,
                delta_h: f64::INFINITY,
                b_frob_ub: f64::INFINITY,
                z_feas_sq_ub: f64::INFINITY,
                r_max: 0,
                grounded_ok: false,
                grounded_mu_lb: 0.0,
                gap_aniso_norm: f64::INFINITY,
                gap_iso_norm: f64::INFINITY,
                gap_shift_norm: f64::INFINITY,
            };
        };
        let mut z_sq_ub = (3 * n + usize::from(has_gravity)) as f64;
        for i in 1..n {
            let ti = self.t_hat[i];
            let n2 = add_up(
                add_up(mul_up(ti.x, ti.x), mul_up(ti.y, ti.y)),
                mul_up(ti.z, ti.z),
            );
            z_sq_ub = add_up(z_sq_ub, n2);
        }
        let z_feas_frob_ub = sqrt_up(z_sq_ub);

        for &mu_try in &[1.0e-8_f64, 1.0e-9_f64] {
            let g0 = ldlt.factor_se3_with_ba_rigorous(
                n,
                m,
                has_gravity,
                &self.e_from,
                &self.e_to,
                &self.e_rot,
                &self.e_trans,
                &self.e_kappa,
                &self.e_tau,
                &self.schur.pairs[..pair_n],
                &self.g_cam,
                &self.g_gamma,
                &self.lambda,
                self.lambda_g,
                0.0,
                schur_asm_err,
                mu_try,
                false,
                Some(&mut self.esc_r[..n]),
            );
            if matches!(g0, DualProofKind::ExactSparseLdlt { .. }) {
                let rump_alpha = ldlt.last_rump_alpha();
                let mat_asm_err = ldlt.last_mat_asm_err();
                let total_asm_err = ldlt.last_assembly_err();
                let b_frob_ub = ldlt.last_b_frob_ub();
                let r_max = ldlt.last_r_max();
                let dim = if has_gravity { 4 * n - 3 } else { 4 * n - 4 };
                let (
                    mut ht_plus_rt_up,
                    mut r_sq_ub,
                    mut u_sq_ub,
                    mut h_sq_ub,
                    mut h_abs_mv_sq_ub,
                    mut bf_abs_u_sq_ub,
                    mut r_sub_err_sq_ub,
                ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for c in 0..3 {
                    for i in 1..n {
                        let base = 4 * (i - 1);
                        self.x_col[base] = self.t_hat[i][c];
                        self.x_col[base + 1] = self.r_hat[i][(c, 0)];
                        self.x_col[base + 2] = self.r_hat[i][(c, 1)];
                        self.x_col[base + 3] = self.r_hat[i][(c, 2)];
                    }
                    if has_gravity {
                        self.x_col[4 * n - 4] = self.y_grav[c];
                    }
                    let y0_col = [
                        self.r_hat[0][(c, 0)],
                        self.r_hat[0][(c, 1)],
                        self.r_hat[0][(c, 2)],
                    ];
                    let cm = ldlt.eval_direct_h_and_solve_chol(
                        &self.x_col[..dim],
                        y0_col,
                        &mut self.h_col[..dim],
                    );
                    ht_plus_rt_up = add_up(ht_plus_rt_up, cm.ht_plus_rt_up);
                    r_sq_ub = add_up(r_sq_ub, cm.r_sq_ub);
                    u_sq_ub = add_up(u_sq_ub, cm.u_sq_ub);
                    h_sq_ub = add_up(h_sq_ub, cm.h_sq_ub);
                    h_abs_mv_sq_ub = add_up(h_abs_mv_sq_ub, cm.h_abs_mv_sq_ub);
                    bf_abs_u_sq_ub = add_up(bf_abs_u_sq_ub, cm.bf_abs_u_sq_ub);
                    r_sub_err_sq_ub = add_up(r_sub_err_sq_ub, cm.r_sub_err_sq_ub);
                }
                let bounds = compute_anisotropic_gap_bounds_up(&AnisoGapInputs {
                    r_max,
                    mu_lb: mu_try,
                    delta_asm: total_asm_err,
                    delta_feas,
                    b_frob_ub,
                    z_feas_frob_ub,
                    h_frob_ub: sqrt_up(h_sq_ub),
                    h_abs_mv_frob_ub: sqrt_up(h_abs_mv_sq_ub),
                    u_frob_ub: sqrt_up(u_sq_ub),
                    r_frob_ub: sqrt_up(r_sq_ub),
                    r_sub_err_ub: sqrt_up(r_sub_err_sq_ub),
                    bf_abs_u_frob_ub: sqrt_up(bf_abs_u_sq_ub),
                    ht_plus_rt_up,
                });
                return GroundedCertOutcome {
                    proof: g0,
                    rump_alpha,
                    mat_asm_err,
                    total_asm_err,
                    delta_feas,
                    eta_g_ub,
                    delta_h: bounds.delta_h,
                    b_frob_ub,
                    z_feas_sq_ub: z_sq_ub,
                    r_max,
                    grounded_ok: true,
                    grounded_mu_lb: mu_try,
                    gap_aniso_norm: bounds.gap_aniso_norm,
                    gap_iso_norm: bounds.gap_iso_norm,
                    gap_shift_norm: f64::INFINITY,
                };
            }
            if matches!(g0, DualProofKind::Uncertified { .. }) {
                return GroundedCertOutcome {
                    proof: g0,
                    rump_alpha: ldlt.last_rump_alpha(),
                    mat_asm_err: ldlt.last_mat_asm_err(),
                    total_asm_err: ldlt.last_assembly_err(),
                    delta_feas,
                    eta_g_ub,
                    delta_h: f64::INFINITY,
                    b_frob_ub: ldlt.last_b_frob_ub(),
                    z_feas_sq_ub: z_sq_ub,
                    r_max: ldlt.last_r_max(),
                    grounded_ok: false,
                    grounded_mu_lb: 0.0,
                    gap_aniso_norm: f64::INFINITY,
                    gap_iso_norm: f64::INFINITY,
                    gap_shift_norm: f64::INFINITY,
                };
            }
        }
        // Preserve grounded M_0 auxiliary bounds so unavailable-gap sentinels emit consistent shift_eps=0 bounds.
        let g0_rump_alpha = ldlt.last_rump_alpha();
        let g0_mat_asm_err = ldlt.last_mat_asm_err();
        let g0_total_asm_err = ldlt.last_assembly_err();
        let g0_b_frob_ub = ldlt.last_b_frob_ub();
        let g0_r_max = ldlt.last_r_max();
        // Fallback: shifted M_eps certification when grounded M_0 is indefinite/near-singular.
        let mut proof = DualProofKind::Uncertified {
            dim: 4 * n,
            required_nnz: 0,
        };
        let mut rump_alpha = g0_rump_alpha;
        let mut mat_asm_err = g0_mat_asm_err;
        let mut total_asm_err = g0_total_asm_err;
        let mut b_frob_ub = g0_b_frob_ub;
        let mut r_max = g0_r_max;
        let mut gap_shift_norm = f64::INFINITY;
        for &eps in &CERTBA_SHIFTS {
            let res = ldlt.factor_se3_with_ba_rigorous(
                n,
                m,
                has_gravity,
                &self.e_from,
                &self.e_to,
                &self.e_rot,
                &self.e_trans,
                &self.e_kappa,
                &self.e_tau,
                &self.schur.pairs[..pair_n],
                &self.g_cam,
                &self.g_gamma,
                &self.lambda,
                self.lambda_g,
                eps,
                schur_asm_err,
                0.0,
                true,
                Some(&mut self.esc_r[..n]),
            );
            proof = res;
            if matches!(res, DualProofKind::ExactSparseLdlt { .. }) {
                rump_alpha = ldlt.last_rump_alpha();
                mat_asm_err = ldlt.last_mat_asm_err();
                total_asm_err = ldlt.last_assembly_err();
                b_frob_ub = ldlt.last_b_frob_ub();
                r_max = ldlt.last_r_max();
                gap_shift_norm = shifted_gap(
                    ldlt, n, has_gravity, &self.r_hat, &self.t_hat, self.y_grav,
                    delta_feas, z_sq_ub, &mut self.x_col, &mut self.h_col,
                );
                break;
            }
            if matches!(res, DualProofKind::Uncertified { .. }) {
                break;
            }
        }
        GroundedCertOutcome {
            proof,
            rump_alpha,
            mat_asm_err,
            total_asm_err,
            delta_feas,
            eta_g_ub,
            delta_h: f64::INFINITY,
            b_frob_ub,
            z_feas_sq_ub: z_sq_ub,
            r_max,
            grounded_ok: false,
            grounded_mu_lb: 0.0,
            gap_aniso_norm: f64::INFINITY,
            gap_iso_norm: f64::INFINITY,
            gap_shift_norm,
        }
    }

    /// Exact pre-allocated Schur + pose + staircase workspace footprint in bytes (`SparseRealSe3Ldlt`
    /// is shared with `CertSe3Certifier` to avoid duplicating the sparse Cholesky arena).
    #[must_use]
    pub fn ldlt_static_bytes(&self) -> usize {
        (self.e_from.capacity() + self.e_to.capacity()) * size_of::<u16>()
            + (self.e_rot.capacity()
                + self.r_hat.capacity()
                + self.r_trial.capacity()
                + self.r_best.capacity()
                + self.grad_y.capacity()
                + self.lambda.capacity())
                * size_of::<Matrix3<f64>>()
            + (self.e_trans.capacity()
                + self.g_cam.capacity()
                + self.t_hat.capacity()
                + self.g_omg.capacity()
                + self.prev_g.capacity()
                + self.z_omg.capacity()
                + self.d_omg.capacity()
                + self.tau_w.capacity()
                + self.lt_rhs.capacity()
                + self.lt_r.capacity()
                + self.lt_z.capacity()
                + self.lt_p.capacity()
                + self.lt_ap.capacity()
                + self.k_w_tmp.capacity()
                + self.esc_r.capacity()
                + self.esc_sv.capacity())
                * size_of::<Vector3<f64>>()
            + (self.e_kappa.capacity()
                + self.e_tau.capacity()
                + self.g_gamma.capacity()
                + self.tau_diag.capacity()
                + self.tau_sub.capacity()
                + self.tau_s_inv.capacity()
                + self.k_diag_yaw.capacity()
                + self.k_diag_tilt.capacity()
                + self.k_sub.capacity()
                + self.k_sinv_yaw.capacity()
                + self.k_sinv_tilt.capacity()
                + self.h_col.capacity()
                + self.x_col.capacity()
                + self.r_dist_ub.capacity())
                * size_of::<f64>()
            + self.schur.static_arena_bytes()
            + self.staircase.static_arena_bytes()
    }

    /// Returns the certified 6-DoF BA trajectory poses `(R_i*, p0_w + t_i*)` for `i in 0..n`
    /// (offline evaluation helper, called after flight completion).
    #[must_use]
    pub fn certified_poses(&self) -> Vec<Pose3> {
        let n = self.last_cert.node_count.min(self.r_hat.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let p = Pose3::from_rotation_matrix_and_translation(
                self.r_hat[i],
                self.last_p0_w + self.t_hat[i],
            )
            .unwrap_or_else(|_| Pose3::identity());
            out.push(p);
        }
        out
    }

    /// Exports the full normalized `CertBA-SE3` problem, solution, and dual multipliers for
    /// independent external verification (offline only, never invoked in the hot loop).
    #[must_use]
    pub fn export_problem_snapshot(&self) -> Option<CertBaProblemSnapshot> {
        let cert = self.last_cert;
        let n = cert.node_count;
        if n < 2 || n > self.r_hat.len() {
            return None;
        }
        let m = cert.edge_count.min(self.e_from.len());
        let pair_n = cert.covis_pair_blocks.min(self.schur.pairs.len());
        let edges = (0..m)
            .map(|e| CertBaEdgeSnapshot {
                i: self.e_from[e],
                j: self.e_to[e],
                rot: mat3_to_arr(&self.e_rot[e]),
                trans: [self.e_trans[e].x, self.e_trans[e].y, self.e_trans[e].z],
                kappa: self.e_kappa[e],
                tau: self.e_tau[e],
            })
            .collect();
        let ba_pairs = self.schur.pairs[..pair_n]
            .iter()
            .map(|bp| CertBaPairSnapshot {
                i: bp.i,
                k: bp.k,
                c_ik: bp.c_ik,
                p_i: [bp.p_i.x, bp.p_i.y, bp.p_i.z],
                q_k: [bp.q_k.x, bp.q_k.y, bp.q_k.z],
                s_ik: mat3_to_arr(&bp.s_ik),
                h_ii: mat3_to_arr(&bp.h_ii),
                h_kk: mat3_to_arr(&bp.h_kk),
            })
            .collect();
        let g_cam = self.g_cam[..n].iter().map(|g| [g.x, g.y, g.z]).collect();
        let g_gamma = self.g_gamma[..n].to_vec();
        let r_hat = self.r_hat[..n].iter().map(mat3_to_arr).collect();
        let t_hat = self.t_hat[..n].iter().map(|t| [t.x, t.y, t.z]).collect();
        let lambda_r = self.lambda[..n].iter().map(mat3_to_arr).collect();
        Some(CertBaProblemSnapshot {
            n,
            has_gravity: cert.has_gravity_anchor,
            w_scale: self.last_w_scale,
            p0_w: [self.last_p0_w.x, self.last_p0_w.y, self.last_p0_w.z],
            edges,
            ba_pairs,
            g_cam,
            g_gamma,
            r_hat,
            t_hat,
            y_grav: [self.y_grav.x, self.y_grav.y, self.y_grav.z],
            lambda_r,
            lambda_g: self.lambda_g,
            shift_eps: cert.ldlt_shift_eps,
            rump_alpha: cert.rump_alpha,
            schur_assembly_err: self.schur.schur_assembly_err_bound,
            mat_assembly_err: cert.mat_assembly_err,
            delta_feas: cert.delta_feas,
            delta_h: cert.delta_h,
            b_frob_ub: cert.b_frob_ub,
            r_max: cert.r_max,
            grounded_mu_lb: cert.grounded_mu_lb,
            solver_free_grad_frob: cert.free_grad_frob,
            solver_primal_cost: cert.primal_cost,
            solver_primal_cost_lo: cert.primal_cost_lo,
            solver_primal_cost_hi: cert.primal_cost_hi,
            solver_dual_lower_bound: cert.dual_lower_bound,
            solver_gap_bound: cert.duality_gap_bound,
            solver_gap_iso_bound: cert.gap_iso_bound,
            solver_relative_gap: cert.relative_gap,
            solver_rel_gap_defined: cert.rel_gap_defined,
            solver_kkt_residual: cert.kkt_residual,
            solver_certified: cert.certified_global_optimal,
            solver_cert_gate_kind: cert.cert_gate_kind.as_str().to_string(),
            allow_abs_zero_gate: self.last_allow_abs_zero_gate,
            solver_grounded_zero_ok: cert.grounded_zero_shift_ok,
            dropped_lms_pair_cap: cert.dropped_lms_pair_cap,
        })
    }

    /// Deterministic synthetic 6-DoF Stereo-Inertial BA certification API for unit proofs.
    pub fn certify_synthetic_stereo_ba(
        &mut self,
        init_poses: &[Pose3],
        edges: &[(usize, usize, Pose3, f64, f64)],
        stereo_obs: &[SyntheticStereoObs],
        gravity_cam: Option<&[(Vector3<f64>, f64)]>,
        ldlt: &mut SparseRealSe3Ldlt,
    ) -> CertBaSe3Certificate {
        use crate::fp_verify::{is_valid_mat3, is_valid_nonneg_weight, is_valid_vec3};
        // Invalidate cached certificate BEFORE any validation or buffer mutation (closes A27-M04).
        self.last_cert = CertBaSe3Certificate::default();
        let n = init_poses.len();
        let m = edges.len();
        if !(2..=MAX_PG_NODES).contains(&n) || m > MAX_PG_EDGES {
            return CertBaSe3Certificate::default();
        }
        if let Some(gs) = gravity_cam
            && gs.len() != n
        {
            return CertBaSe3Certificate::default();
        }
        let p0 = init_poses[0].translation();
        if !p0.iter().all(|v| v.is_finite()) {
            return CertBaSe3Certificate::default();
        }
        for pose in init_poses {
            let rm = pose.rotation_matrix();
            let ti = pose.translation() - p0;
            if !is_valid_mat3(&rm) || !is_valid_vec3(&ti) {
                return CertBaSe3Certificate::default();
            }
        }
        let mut max_w = 1.0_f64;
        for &(i, j, rel, k, t) in edges {
            if i >= n
                || j >= n
                || i == j
                || !is_valid_nonneg_weight(k)
                || !is_valid_nonneg_weight(t)
                || !is_valid_mat3(&rel.rotation_matrix())
                || !is_valid_vec3(&rel.translation())
            {
                return CertBaSe3Certificate::default();
            }
            max_w = max_w.max(k).max(t);
        }
        if let Some(gs) = gravity_cam {
            for &(gc, gam) in gs {
                if !is_valid_nonneg_weight(gam) || !gc.iter().all(|v| v.is_finite()) {
                    return CertBaSe3Certificate::default();
                }
                if gc.norm() > 1e-6 && gam > 0.0 {
                    max_w = max_w.max(gam);
                }
            }
        }
        self.last_p0_w = p0;
        for (i, pose) in init_poses.iter().enumerate() {
            self.r_hat[i] = pose.rotation_matrix();
            self.t_hat[i] = pose.translation() - p0;
            self.g_cam[i] = Vector3::new(0.0, 0.0, -1.0);
            self.g_gamma[i] = 0.0;
        }
        for (e, &(i, j, rel, k, t)) in edges.iter().enumerate() {
            self.e_from[e] = i as u16;
            self.e_to[e] = j as u16;
            self.e_rot[e] = rel.rotation_matrix();
            self.e_trans[e] = rel.translation();
            self.e_kappa[e] = k;
            self.e_tau[e] = t;
        }
        let has_grav = gravity_cam.is_some();
        if let Some(gs) = gravity_cam {
            let mut g_sum = Vector3::<f64>::zeros();
            for (i, &(gc, gam)) in gs.iter().enumerate() {
                let gn = gc.norm();
                if gn > 1e-6 && gam > 0.0 {
                    let gu = gc / gn;
                    self.g_cam[i] = gu;
                    self.g_gamma[i] = gam;
                    g_sum += (self.r_hat[i] * gu) * gam;
                }
            }
            self.y_grav = if g_sum.norm() > 1e-9 {
                g_sum.normalize()
            } else {
                Vector3::new(0.0, 0.0, -1.0)
            };
        }
        // Exact power-of-two scale guarantees bit-exact normalization (`w_scale * w_hat == w_raw` in R)
        // when all raw weights satisfy H1 and scaled weights remain in normal H1 range (checked below).
        let w_scale = crate::fp_verify::exact_pow2_weight_scale(max_w);
        let inv_w = 1.0 / w_scale;
        for e in 0..m {
            let (raw_k, raw_t) = (self.e_kappa[e], self.e_tau[e]);
            self.e_kappa[e] = raw_k * inv_w;
            self.e_tau[e] = raw_t * inv_w;
            if (raw_k > 0.0 && self.e_kappa[e] <= 0.0)
                || (raw_t > 0.0 && self.e_tau[e] <= 0.0)
                || !is_valid_nonneg_weight(self.e_kappa[e])
                || !is_valid_nonneg_weight(self.e_tau[e])
            {
                return CertBaSe3Certificate::default();
            }
        }
        for i in 0..n {
            let raw_g = self.g_gamma[i];
            self.g_gamma[i] = raw_g * inv_w;
            if (raw_g > 0.0 && self.g_gamma[i] <= 0.0) || !is_valid_nonneg_weight(self.g_gamma[i]) {
                return CertBaSe3Certificate::default();
            }
        }
        let (pair_n, lms_elim, obs_used) = self.schur.load_synthetic(stereo_obs, n, w_scale);
        let cert = self.solve_and_certify_ba(
            n, m, pair_n, lms_elim, obs_used, has_grav, w_scale, 3, true, false, ldlt, None,
        );
        self.last_cert = cert;
        cert
    }

    /// Strict 5%-relative synthetic/benchmark entry point (disallows `AbsoluteZeroResidual`,
    /// ensuring comparable real-graph pose-only benchmark counts without absolute-gate contamination).
    pub fn certify_synthetic_stereo_ba_rel5(
        &mut self,
        init_poses: &[Pose3],
        edges: &[(usize, usize, Pose3, f64, f64)],
        stereo_obs: &[SyntheticStereoObs],
        gravity_cam: Option<&[(Vector3<f64>, f64)]>,
        ldlt: &mut SparseRealSe3Ldlt,
    ) -> CertBaSe3Certificate {
        let mut cert =
            self.certify_synthetic_stereo_ba(init_poses, edges, stereo_obs, gravity_cam, ldlt);
        if cert.cert_gate_kind != CertGateKind::Relative5Pct {
            cert.cert_gate_kind = CertGateKind::Uncertified;
            cert.certified_global_optimal = false;
        }
        self.last_allow_abs_zero_gate = false;
        self.last_cert = cert;
        cert
    }

    /// same Riemannian CG optimization and Schur landmark ingestion while completely bypassing
    /// certificate matrix assembly, sparse Cholesky factorization, interval bounds, and escapes.
    pub fn optimize_only_stereo_ba_opts(
        &mut self,
        pg: &mut crate::pose_graph::PoseGraph,
        sba: &crate::global_sba::GlobalSparseBa,
        intr: rp_domain::PinholeRadTan,
        baseline_m: f64,
        include_landmarks: bool,
        pose_independent_weights: bool,
    ) -> CertBaSe3Certificate {
        if pg.node_count() < 2 || pg.edge_count() == 0 {
            self.last_cert = CertBaSe3Certificate::default();
            return self.last_cert;
        }
        let Some((n, m, use_grav, orig_max_w)) = crate::se3_staircase::load_pose_graph_se3(
            pg,
            &mut self.r_hat,
            &mut self.g_cam,
            &mut self.g_gamma,
            &mut self.y_grav,
            &mut self.e_from,
            &mut self.e_to,
            &mut self.e_rot,
            &mut self.e_trans,
            &mut self.e_kappa,
            &mut self.e_tau,
        ) else {
            self.last_cert = CertBaSe3Certificate::default();
            return self.last_cert;
        };
        let nodes = pg.nodes_slice();
        let p0_w = nodes[0].t_wc.translation();
        for (t_dst, nd) in self.t_hat.iter_mut().zip(nodes.iter()).take(n) {
            *t_dst = nd.t_wc.translation() - p0_w;
        }
        let (pair_n, lms_elim, obs_used) = if include_landmarks {
            self.schur.load_from_global_sba(
                pg,
                sba,
                intr,
                baseline_m,
                n,
                orig_max_w,
                pose_independent_weights,
            )
        } else {
            self.schur.schur_assembly_err_bound = 0.0;
            self.schur.dropped_lms_pair_cap = 0;
            (0, 0, 0)
        };
        self.last_p0_w = p0_w;
        self.last_w_scale = orig_max_w;
        // Match solve_and_certify_ba's exact Thomas preconditioner & initial gradient evaluation
        // so OptOnly and zero-escape CertBA produce bit-identical trajectories (0.000 mm diff).
        self.build_ba_thomas_preconds(n, m, pair_n, use_grav);
        let _ = self.eval_grad_and_multipliers_ba(n, m, pair_n, use_grav, false, true, false);
        let (_, _, rcg_iters) = self.polish_rcg_ba(n, m, pair_n, use_grav, 800);
        let (primal, kkt) =
            self.eval_grad_and_multipliers_ba(n, m, pair_n, use_grav, false, true, true);
        let cert = CertBaSe3Certificate {
            certified_global_optimal: false,
            cert_gate_kind: CertGateKind::Uncertified,
            proof: DualProofKind::Uncertified {
                dim: 0,
                required_nnz: 0,
            },
            has_gravity_anchor: use_grav,
            node_count: n,
            edge_count: m,
            landmarks_eliminated: lms_elim,
            stereo_obs_used: obs_used,
            covis_pair_blocks: pair_n,
            dropped_lms_pair_cap: self.schur.dropped_lms_pair_cap,
            primal_cost: primal * orig_max_w,
            kkt_residual: kkt,
            rcg_iters,
            ..CertBaSe3Certificate::default()
        };
        self.last_cert = cert;
        cert
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shifted_gap(
    ldlt: &mut SparseRealSe3Ldlt,
    n: usize,
    has_gravity: bool,
    r_hat: &[Matrix3<f64>],
    t_hat: &[Vector3<f64>],
    y_grav: Vector3<f64>,
    delta_feas: f64,
    z_sq_ub: f64,
    x_col: &mut [f64],
    h_col: &mut [f64],
) -> f64 {
    let r_max = ldlt.last_r_max();
    let total_asm_err = ldlt.last_assembly_err();
    let b_frob_ub = ldlt.last_b_frob_ub();
    let dim_full = if has_gravity { 4 * n } else { 4 * n - 1 };
    let (mut tr_up, mut w_sq, mut abs_mx_sq, mut abs_dot_up) = (0.0, 0.0, 0.0, 0.0);
    for c in 0..3 {
        for i in 1..n {
            let base = 4 * (i - 1);
            x_col[base] = t_hat[i][c];
            x_col[base + 1] = r_hat[i][(c, 0)];
            x_col[base + 2] = r_hat[i][(c, 1)];
            x_col[base + 3] = r_hat[i][(c, 2)];
        }
        let r0_base = 4 * (n - 1);
        x_col[r0_base] = r_hat[0][(c, 0)];
        x_col[r0_base + 1] = r_hat[0][(c, 1)];
        x_col[r0_base + 2] = r_hat[0][(c, 2)];
        if has_gravity {
            x_col[4 * n - 1] = y_grav[c];
        }
        let qm = ldlt.eval_shifted_quad_col(
            &x_col[..dim_full],
            &mut h_col[..dim_full],
        );
        tr_up = add_up(tr_up, qm.tr_xh_mx_up);
        w_sq = add_up(w_sq, qm.w_sq_ub);
        abs_mx_sq = add_up(abs_mx_sq, qm.abs_mx_sq_ub);
        abs_dot_up = add_up(abs_dot_up, qm.abs_x_abs_mx_dot_up);
    }
    compute_shifted_quad_gap_bound_up(&ShiftedQuadGapInputs {
        r_max,
        delta_asm: total_asm_err,
        delta_feas,
        m_frob_ub: b_frob_ub,
        z_feas_sq_ub: z_sq_ub,
        tr_xh_mx_up: tr_up,
        w_frob_ub: sqrt_up(w_sq),
        abs_mx_frob_ub: sqrt_up(abs_mx_sq),
        abs_x_abs_mx_dot_up: abs_dot_up,
    })
}
