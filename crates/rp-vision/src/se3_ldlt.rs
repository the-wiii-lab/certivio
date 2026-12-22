use std::sync::atomic::{AtomicU64, Ordering};

use nalgebra::{Matrix3, Vector3};

use crate::fp_verify::{
    MAX_NORMAL_CHOL_FACTOR, MIN_NORMAL_CHOL_FACTOR, add_up, is_valid_coord, is_valid_mat3,
    is_valid_nonneg_weight, is_valid_vec3, rump_cholesky_alpha_up, sub_down,
};
use crate::neko_ldlt::DualProofKind;
use crate::pose_graph::MAX_PG_NODES;

static NEXT_SE3_ARENA_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_se3_arena_id() -> u64 {
    NEXT_SE3_ARENA_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .unwrap_or(0)
}

/// Maximum augmented dimension `4 * MAX_PG_NODES` (`t_1..t_{n-1}`, `R_1..R_{n-1}`, `R_0`, `y_g`).
pub const MAX_SE3_DIM: usize = 4 * MAX_PG_NODES;
/// Pre-allocated upper-triangular entry capacity for 6-DoF `M^(6)_eps(R*, y_g*)` + `CertBA-SE3`.
const MAX_SE3_A_NNZ: usize = 524_288;
/// Pre-allocated sparse lower-triangular factor capacity (`L` in `M = L L^T`, 0 B runtime heap).
/// `5.6M` real doubles (~56 MiB allocated once at startup) covers dense 1,700-node corridor BA graphs.
const MAX_SE3_L_NNZ: usize = 5_600_000;

/// Exact zero-linearization stereo-landmark Schur-eliminated camera-pair sufficient statistics
/// (`sum_j (w_ij w_kj / W_j) ||(t_k + R_k z_kj) - (t_i + R_i z_ij)||^2`, preserves `dim <= 4n`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BaPairFactor {
    pub i: u16,
    pub k: u16,
    pub c_ik: f64,
    pub p_i: Vector3<f64>,
    pub q_k: Vector3<f64>,
    pub s_ik: Matrix3<f64>,
    pub h_ii: Matrix3<f64>,
    pub h_kk: Matrix3<f64>,
}

/// Linear single-use prepared CSC + symbolic elimination tree + Rump error metadata bound to a
/// specific `SparseRealSe3Ldlt` arena instance and monotonic preparation generation (closes A28-M01).
#[derive(Debug)]
pub struct PreparedSe3Symbolic {
    arena_id: u64,
    prep_gen: u64,
    dim: usize,
    n: usize,
    include_r0: bool,
    shift_eps: f64,
    total_l_nnz: usize,
    max_diag: f64,
    total_diag_sub: f64,
}

impl PreparedSe3Symbolic {
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Upward-rounded per-axis metrics returned by `eval_direct_h_and_solve_chol` (`0 B` heap).
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectCholColMetrics {
    pub ht_plus_rt_up: f64,
    pub r_sq_ub: f64,
    pub u_sq_ub: f64,
    pub h_sq_ub: f64,
    pub h_abs_mv_sq_ub: f64,
    pub bf_abs_u_sq_ub: f64,
    pub r_sub_err_sq_ub: f64,
}

/// Upward-rounded per-axis metrics returned by `eval_shifted_quad_col` for Theorem 1B (`0 B` heap).
#[derive(Debug, Clone, Copy, Default)]
pub struct ShiftedQuadColMetrics {
    pub tr_xh_mx_up: f64,
    pub w_sq_ub: f64,
    pub abs_mx_sq_ub: f64,
    pub abs_x_abs_mx_dot_up: f64,
}

/// Zero-allocation Exact Sparse Real Symmetric Cholesky `L L^T` Certifier for 6-DoF
/// `SE(3)^n` (+ gravity `y_g in S^2`) synchronization & Stereo-Inertial BA (`0 B` heap).
///
/// Implements Rump (2006) Theorem 2.3 & Higham (2002) Theorem 10.3 verbatim with true
/// `L L^T` (`sqrt`) factorization, exact binary64 storage of unshifted `B = [B_f, B_0]`,
/// per-entry assembly perturbation bounds, and directed upward rounding.
#[derive(Debug)]
pub struct SparseRealSe3Ldlt {
    pub(crate) arena_id: u64,
    pub(crate) next_prep_gen: u64,
    pub(crate) prep_gen: u64,
    pub(crate) a_diag: Vec<f64>,
    pub(crate) a_diag_orig: Vec<f64>,
    pub(crate) a_diag_abs: Vec<f64>,
    pub(crate) a_diag_cnt: Vec<u16>,
    pub(crate) b0_val: Vec<[f64; 3]>,
    pub(crate) b0_abs: Vec<[f64; 3]>,
    pub(crate) b0_cnt: Vec<[u16; 3]>,
    pub(crate) row_nnz: Vec<u16>,
    pub(crate) a_col_cnt: Vec<u32>,
    pub(crate) a_col_ptr: Vec<u32>,
    pub(crate) a_cursor: Vec<u32>,
    pub(crate) a_row_idx: Vec<u16>,
    pub(crate) a_val: Vec<f64>,
    pub(crate) raw_i: Vec<u16>,
    pub(crate) raw_j: Vec<u16>,
    pub(crate) raw_v: Vec<f64>,
    pub(crate) parent: Vec<i32>,
    pub(crate) l_nz: Vec<u32>,
    pub(crate) l_col_ptr: Vec<u32>,
    pub(crate) flag: Vec<i32>,
    pub(crate) pattern: Vec<u16>,
    pub(crate) y: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) l_row_idx: Vec<u16>,
    pub(crate) l_val: Vec<f64>,
    pub(crate) v_esc: Vec<f64>,
    pub(crate) last_rump_alpha: f64,
    pub(crate) last_mat_asm_err: f64,
    pub(crate) last_assembly_err: f64,
    pub(crate) last_b_frob_ub: f64,
    pub(crate) last_r_max: usize,
    pub(crate) last_dim: usize,
}

impl Default for SparseRealSe3Ldlt {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseRealSe3Ldlt {
    #[must_use]
    pub fn new() -> Self {
        Self {
            arena_id: next_se3_arena_id(),
            next_prep_gen: 0,
            prep_gen: 0,
            a_diag: vec![0.0; MAX_SE3_DIM],
            a_diag_orig: vec![0.0; MAX_SE3_DIM],
            a_diag_abs: vec![0.0; MAX_SE3_DIM],
            a_diag_cnt: vec![0; MAX_SE3_DIM],
            b0_val: vec![[0.0; 3]; MAX_SE3_DIM],
            b0_abs: vec![[0.0; 3]; MAX_SE3_DIM],
            b0_cnt: vec![[0; 3]; MAX_SE3_DIM],
            row_nnz: vec![0; MAX_SE3_DIM],
            a_col_cnt: vec![0; MAX_SE3_DIM],
            a_col_ptr: vec![0; MAX_SE3_DIM + 1],
            a_cursor: vec![0; MAX_SE3_DIM],
            a_row_idx: vec![0; MAX_SE3_A_NNZ],
            a_val: vec![0.0; MAX_SE3_A_NNZ],
            raw_i: vec![0; MAX_SE3_A_NNZ],
            raw_j: vec![0; MAX_SE3_A_NNZ],
            raw_v: vec![0.0; MAX_SE3_A_NNZ],
            parent: vec![-1; MAX_SE3_DIM],
            l_nz: vec![0; MAX_SE3_DIM],
            l_col_ptr: vec![0; MAX_SE3_DIM + 1],
            flag: vec![-1; MAX_SE3_DIM],
            pattern: vec![0; MAX_SE3_DIM],
            y: vec![0.0; MAX_SE3_DIM],
            d: vec![0.0; MAX_SE3_DIM],
            l_row_idx: vec![0; MAX_SE3_L_NNZ],
            l_val: vec![0.0; MAX_SE3_L_NNZ],
            v_esc: vec![0.0; MAX_SE3_DIM],
            last_rump_alpha: 0.0,
            last_mat_asm_err: 0.0,
            last_assembly_err: 0.0,
            last_b_frob_ub: 0.0,
            last_r_max: 0,
            last_dim: 0,
        }
    }

    #[must_use]
    pub const fn last_rump_alpha(&self) -> f64 {
        self.last_rump_alpha
    }

    #[must_use]
    pub const fn last_mat_asm_err(&self) -> f64 {
        self.last_mat_asm_err
    }

    #[must_use]
    pub const fn last_assembly_err(&self) -> f64 {
        self.last_assembly_err
    }

    #[must_use]
    pub const fn last_b_frob_ub(&self) -> f64 {
        self.last_b_frob_ub
    }

    #[must_use]
    pub const fn last_r_max(&self) -> usize {
        self.last_r_max
    }

    /// Exact pre-allocated static heap footprint of this certifier arena in bytes (in `se3_ldlt_ops`).
    #[inline]
    fn t_idx(node: usize, n: usize) -> Option<usize> {
        (node >= 1 && node < n).then(|| 4 * (node - 1))
    }

    #[inline]
    pub(crate) fn r_base(node: usize, n: usize, include_r0: bool) -> Option<usize> {
        if node >= 1 && node < n {
            Some(4 * (node - 1) + 1)
        } else if node == 0 && include_r0 {
            Some(4 * (n - 1))
        } else {
            None
        }
    }

    #[inline]
    fn g_idx(n: usize, has_gravity: bool, include_r0: bool) -> Option<usize> {
        if !has_gravity {
            None
        } else if include_r0 {
            Some(4 * n - 1)
        } else {
            Some(4 * n - 4)
        }
    }

    #[inline]
    pub(crate) fn add_diag(&mut self, r: usize, val: f64) {
        self.a_diag_cnt[r] = self.a_diag_cnt[r].saturating_add(1);
        if val != 0.0 {
            self.a_diag_orig[r] += val;
            self.a_diag_abs[r] = add_up(self.a_diag_abs[r], val.abs());
        }
    }

    #[inline]
    fn add_b0(&mut self, row: usize, col0: usize, val: f64) {
        self.b0_cnt[row][col0] = self.b0_cnt[row][col0].saturating_add(1);
        if val != 0.0 {
            self.b0_val[row][col0] += val;
            self.b0_abs[row][col0] = add_up(self.b0_abs[row][col0], val.abs());
        }
    }

    #[inline]
    pub(crate) fn push_sym(&mut self, raw_len: &mut usize, r: usize, c: usize, val: f64) -> bool {
        if val == 0.0 {
            return true;
        }
        if r == c {
            self.add_diag(r, val);
            return true;
        }
        let (row, col) = if r < c { (r, c) } else { (c, r) };
        if *raw_len >= self.raw_i.len() {
            return false;
        }
        self.raw_i[*raw_len] = row as u16;
        self.raw_j[*raw_len] = col as u16;
        self.raw_v[*raw_len] = val;
        *raw_len += 1;
        true
    }

    /// End-to-end Rump (2006) Thm. 2.3 + Higham (§3.1/§10.3) verified Cholesky `L L^T` factorization.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_se3_with_ba_rigorous(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        e_from: &[u16],
        e_to: &[u16],
        e_rot: &[Matrix3<f64>],
        e_trans: &[Vector3<f64>],
        e_kappa: &[f64],
        e_tau: &[f64],
        ba_pairs: &[BaPairFactor],
        g_cam: &[Vector3<f64>],
        g_gamma: &[f64],
        lambda_r: &[Matrix3<f64>],
        lambda_g: f64,
        shift_eps: f64,
        schur_asm_err: f64,
        mu_lb: f64,
        include_r0: bool,
        escape_r_out: Option<&mut [Vector3<f64>]>,
    ) -> DualProofKind {
        match self.prepare_se3_with_ba_symbolic(
            n, m, has_gravity, e_from, e_to, e_rot, e_trans, e_kappa, e_tau, ba_pairs, g_cam,
            g_gamma, lambda_r, lambda_g, shift_eps, schur_asm_err, mu_lb, include_r0,
        ) {
            Ok(prep) => self.factorize_prepared_numeric(prep, escape_r_out),
            Err(proof) => proof,
        }
    }

    /// Stage 1 (pure deterministic, 0 B heap): H1 validation, CSC assembly, per-entry rounding
    /// budget, symbolic elimination tree, and Rump diagonal shift preparation.
    #[allow(clippy::too_many_arguments, clippy::result_large_err)]
    pub fn prepare_se3_with_ba_symbolic(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        e_from: &[u16],
        e_to: &[u16],
        e_rot: &[Matrix3<f64>],
        e_trans: &[Vector3<f64>],
        e_kappa: &[f64],
        e_tau: &[f64],
        ba_pairs: &[BaPairFactor],
        g_cam: &[Vector3<f64>],
        g_gamma: &[f64],
        lambda_r: &[Matrix3<f64>],
        lambda_g: f64,
        shift_eps: f64,
        schur_asm_err: f64,
        mu_lb: f64,
        include_r0: bool,
    ) -> Result<PreparedSe3Symbolic, DualProofKind> {
        self.prep_gen = 0;
        self.last_dim = 0;
        if self.arena_id == 0 || !(2..=MAX_SE3_DIM / 4 + 1).contains(&n) || (m == 0 && ba_pairs.is_empty()) {
            return Err(DualProofKind::Uncertified { dim: 0, required_nnz: 0 });
        }
        let dim = match (has_gravity, include_r0) {
            (true, true) => 4 * n,
            (true, false) => 4 * n - 3,
            (false, true) => 4 * n - 1,
            (false, false) => 4 * n - 4,
        };
        if dim == 0
            || dim > MAX_SE3_DIM
            || lambda_r.len() < n
            || e_from.len() < m
            || e_to.len() < m
            || e_rot.len() < m
            || e_trans.len() < m
            || e_kappa.len() < m
            || e_tau.len() < m
            || (has_gravity && (g_cam.len() < n || g_gamma.len() < n))
        {
            return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
        }
        if !is_valid_nonneg_weight(shift_eps)
            || !is_valid_nonneg_weight(schur_asm_err)
            || !is_valid_nonneg_weight(mu_lb)
            || !is_valid_coord(lambda_g)
        {
            return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
        }
        for lam in lambda_r.iter().take(n) {
            if !is_valid_mat3(lam) || !Self::is_exact_sym_mat3(lam) {
                return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
            }
        }
        for e in 0..m {
            if !is_valid_nonneg_weight(e_kappa[e])
                || !is_valid_nonneg_weight(e_tau[e])
                || !is_valid_mat3(&e_rot[e])
                || !is_valid_vec3(&e_trans[e])
            {
                return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
            }
        }
        for bp in ba_pairs {
            if !is_valid_nonneg_weight(bp.c_ik)
                || !is_valid_vec3(&bp.p_i)
                || !is_valid_vec3(&bp.q_k)
                || !is_valid_mat3(&bp.s_ik)
                || !is_valid_mat3(&bp.h_ii)
                || !is_valid_mat3(&bp.h_kk)
                || !Self::is_exact_sym_mat3(&bp.h_ii)
                || !Self::is_exact_sym_mat3(&bp.h_kk)
            {
                return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
            }
        }
        if has_gravity {
            for i in 0..n {
                if !is_valid_nonneg_weight(g_gamma[i]) || !is_valid_vec3(&g_cam[i]) {
                    return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
                }
            }
        }

        self.a_diag_orig[..dim].fill(0.0);
        self.a_diag_abs[..dim].fill(0.0);
        self.a_diag_cnt[..dim].fill(0);
        self.b0_val[..dim].fill([0.0; 3]);
        self.b0_abs[..dim].fill([0.0; 3]);
        self.b0_cnt[..dim].fill([0; 3]);
        self.row_nnz[..dim].fill(0);
        let mut raw_len = 0_usize;
        let mut ok = true;

        // 1. Diagonal shift + exact symmetric Lagrange multipliers `-Lambda_k` and `-lambda_g`
        for (k, lam) in lambda_r.iter().enumerate().take(n) {
            if let Some(rb) = Self::r_base(k, n, include_r0) {
                if shift_eps != 0.0 {
                    for c in 0..3 {
                        self.add_diag(rb + c, shift_eps);
                    }
                }
                ok &= self.push_sym_3x3(&mut raw_len, rb, lam, -1.0);
            }
        }
        if let Some(gi) = Self::g_idx(n, has_gravity, include_r0) {
            if shift_eps != 0.0 {
                self.add_diag(gi, shift_eps);
            }
            self.add_diag(gi, -lambda_g);
        }

        // 2. SE(3) odometry + loop edges (plus exact anchor columns B_0 = M_{f, R_0} when !include_r0)
        for e in 0..m {
            let (i, j) = (usize::from(e_from[e]), usize::from(e_to[e]));
            if i >= n || j >= n || i == j {
                continue;
            }
            let (k, t) = (e_kappa[e], e_tau[e]);
            let (ti, tj) = (Self::t_idx(i, n), Self::t_idx(j, n));
            let (ri, rj) = (
                Self::r_base(i, n, include_r0),
                Self::r_base(j, n, include_r0),
            );
            if t > 0.0 {
                if let Some(p) = ti {
                    self.add_diag(p, t);
                }
                if let Some(p) = tj {
                    self.add_diag(p, t);
                }
                if let (Some(pi), Some(pj)) = (ti, tj) {
                    ok &= self.push_sym(&mut raw_len, pi, pj, -t);
                }
                let tv = e_trans[e];
                if let Some(rbi) = ri {
                    ok &= self.push_outer_3x3(&mut raw_len, rbi, &tv, t);
                    ok &= self.push_vec_t_r(&mut raw_len, ti, ri, &tv, t);
                    ok &= self.push_vec_t_r(&mut raw_len, tj, ri, &tv, -t);
                } else if !include_r0
                    && i == 0
                    && let Some(pj) = tj
                {
                    for c0 in 0..3 {
                        self.add_b0(pj, c0, -t * tv[c0]);
                    }
                }
            }
            if k > 0.0 {
                // Exact quadratic block on Y_i = R_i^T is k * (R_ij * R_ij^T) = sum_{c=0..2} k * col_c col_c^T.
                // Decomposing into three rank-1 outer products ensures per-entry |v| and term counts capture
                if let Some(rbi) = ri {
                    for col_idx in 0..3 {
                        let col_v = e_rot[e].column(col_idx).into_owned();
                        ok &= self.push_outer_3x3(&mut raw_len, rbi, &col_v, k);
                    }
                }
                if let Some(rbj) = rj {
                    for c in 0..3 {
                        self.add_diag(rbj + c, k);
                    }
                }
                if let (Some(rbi), Some(rbj)) = (ri, rj) {
                    ok &= self.push_block_3x3(&mut raw_len, rbi, rbj, &e_rot[e], -k);
                } else if !include_r0 && i == 0 {
                    if let Some(rbj) = rj {
                        for rr in 0..3 {
                            for c0 in 0..3 {
                                self.add_b0(rbj + rr, c0, -k * e_rot[e][(c0, rr)]);
                            }
                        }
                    }
                } else if !include_r0
                    && j == 0
                    && let Some(rbi) = ri
                {
                    for rr in 0..3 {
                        for c0 in 0..3 {
                            self.add_b0(rbi + rr, c0, -k * e_rot[e][(rr, c0)]);
                        }
                    }
                }
            }
            if !ok {
                return Err(DualProofKind::Uncertified {
                    dim,
                    required_nnz: raw_len,
                });
            }
        }

        // 2b. Exact zero-linearization Schur-eliminated 3D stereo landmark co-visibility blocks
        for bp in ba_pairs {
            let (i, k) = (usize::from(bp.i), usize::from(bp.k));
            if i >= n || k >= n || i == k || bp.c_ik <= 0.0 {
                continue;
            }
            let (ti, tk) = (Self::t_idx(i, n), Self::t_idx(k, n));
            let (ri, rk) = (
                Self::r_base(i, n, include_r0),
                Self::r_base(k, n, include_r0),
            );
            if let Some(pi) = ti {
                self.add_diag(pi, bp.c_ik);
            }
            if let Some(pk) = tk {
                self.add_diag(pk, bp.c_ik);
            }
            if let (Some(pi), Some(pk)) = (ti, tk) {
                ok &= self.push_sym(&mut raw_len, pi, pk, -bp.c_ik);
            }
            if let Some(rbi) = ri {
                ok &= self.push_sym_3x3(&mut raw_len, rbi, &bp.h_ii, 1.0);
                ok &= self.push_vec_t_r(&mut raw_len, ti, ri, &bp.p_i, 1.0);
                ok &= self.push_vec_t_r(&mut raw_len, tk, ri, &bp.p_i, -1.0);
            } else if !include_r0
                && i == 0
                && let Some(pk) = tk
            {
                for c0 in 0..3 {
                    self.add_b0(pk, c0, -bp.p_i[c0]);
                }
            }
            if let Some(rbk) = rk {
                ok &= self.push_sym_3x3(&mut raw_len, rbk, &bp.h_kk, 1.0);
                ok &= self.push_vec_t_r(&mut raw_len, tk, rk, &bp.q_k, 1.0);
                ok &= self.push_vec_t_r(&mut raw_len, ti, rk, &bp.q_k, -1.0);
            } else if !include_r0
                && k == 0
                && let Some(pi) = ti
            {
                for c0 in 0..3 {
                    self.add_b0(pi, c0, -bp.q_k[c0]);
                }
            }
            if let (Some(rbi), Some(rbk)) = (ri, rk) {
                ok &= self.push_block_3x3(&mut raw_len, rbi, rbk, &bp.s_ik, -1.0);
            } else if !include_r0 && i == 0 {
                if let Some(rbk) = rk {
                    for rr in 0..3 {
                        for c0 in 0..3 {
                            self.add_b0(rbk + rr, c0, -bp.s_ik[(c0, rr)]);
                        }
                    }
                }
            } else if !include_r0
                && k == 0
                && let Some(rbi) = ri
            {
                for rr in 0..3 {
                    for c0 in 0..3 {
                        self.add_b0(rbi + rr, c0, -bp.s_ik[(rr, c0)]);
                    }
                }
            }
            if !ok {
                return Err(DualProofKind::Uncertified {
                    dim,
                    required_nnz: raw_len,
                });
            }
        }

        // 3. Unit-sphere gravity factors: gamma_i ||R_i g_i - y_g||^2 (scalar y_g LAST -> zero fill!)
        if let Some(g_col) = Self::g_idx(n, has_gravity, include_r0) {
            for i in 0..n {
                let gam = g_gamma[i];
                if gam <= 0.0 {
                    continue;
                }
                self.add_diag(g_col, gam);
                let gi = g_cam[i];
                if let Some(rbi) = Self::r_base(i, n, include_r0) {
                    ok &= self.push_outer_3x3(&mut raw_len, rbi, &gi, gam);
                    ok &= self.push_vec_t_r(&mut raw_len, Some(g_col), Some(rbi), &gi, -gam);
                } else if !include_r0 && i == 0 {
                    for c0 in 0..3 {
                        self.add_b0(g_col, c0, -gam * gi[c0]);
                    }
                }
                if !ok {
                    return Err(DualProofKind::Uncertified {
                        dim,
                        required_nnz: raw_len,
                    });
                }
            }
        }

        // 4-5. Deduplicated upper-triangular CSC + per-entry assembly error + symbolic etree
        let sym = self.build_csc_and_symbolic(dim, raw_len);
        if sym.total_l_nnz > MAX_SE3_L_NNZ {
            return Err(DualProofKind::Uncertified {
                dim,
                required_nnz: sym.total_l_nnz,
            });
        }

        // 6. Rump (2006) Thm. 2.3 + Higham (§3.1/§10.3) error budget preparation
        let rump_alpha = rump_cholesky_alpha_up(dim, sym.trace_abs_ub, sym.max_diag);
        let total_asm_err = add_up(schur_asm_err.max(0.0), sym.mat_asm_err);
        let total_diag_sub = add_up(add_up(rump_alpha, total_asm_err), mu_lb.max(0.0));
        self.last_rump_alpha = rump_alpha;
        self.last_mat_asm_err = sym.mat_asm_err;
        self.last_assembly_err = total_asm_err;
        self.last_b_frob_ub = sym.b_frob_ub;
        self.last_r_max = sym.r_max;
        self.last_dim = dim;

        if include_r0 && shift_eps > 0.0 && shift_eps <= 1.25 * total_diag_sub {
            return Err(DualProofKind::IndefiniteWitness {
                dim,
                neg_pivot_idx: dim.saturating_sub(1),
                neg_pivot_val: shift_eps - total_diag_sub,
                shift_eps,
            });
        }
        let Some(next_gen) = self.next_prep_gen.checked_add(1) else {
            return Err(DualProofKind::Uncertified { dim, required_nnz: 0 });
        };
        self.next_prep_gen = next_gen;
        self.prep_gen = next_gen;
        Ok(PreparedSe3Symbolic {
            arena_id: self.arena_id,
            prep_gen: next_gen,
            dim,
            n,
            include_r0,
            shift_eps,
            total_l_nnz: sym.total_l_nnz,
            max_diag: sym.max_diag,
            total_diag_sub,
        })
    }

    /// Stage 2 (pure deterministic, 0 B heap): Rump-shifted numeric sparse Cholesky `L L^T`.
    /// Consumes `prep` by value and enforces exact `(arena_id, prep_gen)` match (closes A28-M01).
    #[allow(clippy::needless_pass_by_value)]
    pub fn factorize_prepared_numeric(
        &mut self,
        prep: PreparedSe3Symbolic,
        mut escape_r_out: Option<&mut [Vector3<f64>]>,
    ) -> DualProofKind {
        let PreparedSe3Symbolic {
            arena_id,
            prep_gen,
            dim,
            n,
            include_r0,
            shift_eps,
            total_l_nnz,
            max_diag,
            total_diag_sub,
        } = prep;
        if arena_id == 0
            || arena_id != self.arena_id
            || prep_gen == 0
            || prep_gen != self.prep_gen
            || dim == 0
            || dim != self.last_dim
        {
            return DualProofKind::Uncertified {
                dim,
                required_nnz: 0,
            };
        }
        self.prep_gen = 0;
        for k in 0..dim {
            self.a_diag[k] = sub_down(self.a_diag_orig[k], total_diag_sub);
        }
        let pivot_floor = (64.0 * (dim as f64) * f64::EPSILON * max_diag).max(1.0e-12);
        let mut min_pivot = f64::INFINITY;
        self.flag[..dim].fill(-1);
        self.y[..dim].fill(0.0);

        for k in 0..dim {
            self.y[k] = 0.0;
            let mut top = dim;
            self.flag[k] = k as i32;
            self.l_nz[k] = 0;
            let p_start = self.a_col_ptr[k] as usize;
            let p_end = self.a_col_ptr[k + 1] as usize;
            for p in p_start..p_end {
                let i = usize::from(self.a_row_idx[p]);
                self.y[i] += self.a_val[p];
                let mut len = 0_usize;
                let mut cur = i;
                while self.flag[cur] != k as i32 {
                    self.pattern[len] = cur as u16;
                    len += 1;
                    self.flag[cur] = k as i32;
                    cur = self.parent[cur] as usize;
                }
                while len > 0 {
                    len -= 1;
                    top -= 1;
                    self.pattern[top] = self.pattern[len];
                }
            }

            let mut dk = self.a_diag[k];
            for p_idx in top..dim {
                let i = usize::from(self.pattern[p_idx]);
                let yi = self.y[i];
                self.y[i] = 0.0;
                let l_ki = yi / self.d[i];
                if yi != 0.0
                    && (!l_ki.is_finite()
                        || !(MIN_NORMAL_CHOL_FACTOR..=MAX_NORMAL_CHOL_FACTOR).contains(&l_ki.abs()))
                {
                    return DualProofKind::IndefiniteWitness {
                        dim,
                        neg_pivot_idx: k,
                        neg_pivot_val: dk,
                        shift_eps,
                    };
                }
                let l_start = self.l_col_ptr[i] as usize;
                let l_end = l_start + self.l_nz[i] as usize;
                if l_ki != 0.0 {
                    let l_rows = &self.l_row_idx[l_start..l_end];
                    let l_vals = &self.l_val[l_start..l_end];
                    for (&row, &lv) in l_rows.iter().zip(l_vals.iter()) {
                        self.y[usize::from(row)] -= lv * l_ki;
                    }
                }
                dk -= l_ki * l_ki;
                self.l_row_idx[l_end] = k as u16;
                self.l_val[l_end] = l_ki;
                self.l_nz[i] += 1;
            }

            if !dk.is_finite() || dk <= pivot_floor {
                if let Some(esc_r) = escape_r_out.as_deref_mut() {
                    self.extract_negative_witness(k, n, include_r0, esc_r);
                }
                return DualProofKind::IndefiniteWitness {
                    dim,
                    neg_pivot_idx: k,
                    neg_pivot_val: dk,
                    shift_eps,
                };
            }
            let l_kk = dk.sqrt();
            if !l_kk.is_finite()
                || !(MIN_NORMAL_CHOL_FACTOR..=MAX_NORMAL_CHOL_FACTOR).contains(&l_kk)
            {
                return DualProofKind::IndefiniteWitness {
                    dim,
                    neg_pivot_idx: k,
                    neg_pivot_val: dk,
                    shift_eps,
                };
            }
            self.d[k] = l_kk;
            if dk < min_pivot {
                min_pivot = dk;
            }
        }

        DualProofKind::ExactSparseLdlt {
            dim,
            pivots_verified: dim,
            nnz_l: total_l_nnz,
            min_pivot,
            shift_eps,
            grounded_zero_shift_ok: !include_r0 && shift_eps == 0.0,
        }
    }
}

#[cfg(test)]
#[path = "se3_ldlt_v32_tests.rs"]
mod v32_tests;
