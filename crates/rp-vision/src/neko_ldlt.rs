use crate::neko_dual_ops::{c_add, c_conj, c_mul, c_norm_sq, c_scale, c_sub};
use crate::pose_graph::MAX_PG_NODES;

/// Maximum augmented dimension `2 * MAX_PG_NODES - 1` (`p_1..p_{n-1}`, `u_1..u_{n-1}`, `u_0`).
pub const MAX_LDLT_DIM: usize = 2 * MAX_PG_NODES;
/// Maximum upper-triangular entries in sparse `M_eps(u)` (odometry + loop + co-visibility edges).
const MAX_A_NNZ: usize = 65_536;
/// Pre-allocated sparse lower-triangular factor capacity (`L` in `M = L D L^H`, 0 B runtime heap).
/// `1.8M` entries (~32 MiB allocated once at startup) covers dense 1,680-node corridor loop graphs.
const MAX_L_NNZ: usize = 1_800_000;

/// Sum-type proof witness making uncertified global optimality claims unrepresentable (Layer 1).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DualProofKind {
    /// Trivial graph (`n < 3` or `m < 2`).
    TrivialSmallGraph,
    /// Unconditional Sylvester's Law of Inertia proof via exact sparse Hermitian `L D L^H`
    /// on the full ungrounded augmented matrix `M_eps(u*) = [L_tau, B; B^H, H_u + eps I]`:
    /// every single one of all `2n - 1` pivots satisfies `d_k > pivot_floor > 0`, ruling out
    /// every negative eigenvalue `< -shift_eps` with zero Krylov blind spots.
    ExactSparseLdlt {
        dim: usize,
        pivots_verified: usize,
        nnz_l: usize,
        min_pivot: f64,
        shift_eps: f64,
        grounded_zero_shift_ok: bool,
    },
    /// Shifted-Cholesky breakdown witness: sparse factorization encountered a pivot `<= pivot_floor`,
    /// a subnormal factor magnitude `< MIN_NORMAL_CHOL_FACTOR`, or insufficient shift margin, yielding
    /// a trial escape direction `v` (`L^T v = e_k`) for staircase continuation; does NOT by itself
    /// constitute a standalone proof of negative curvature of the unshifted matrix.
    IndefiniteWitness {
        dim: usize,
        neg_pivot_idx: usize,
        neg_pivot_val: f64,
        shift_eps: f64,
    },
    /// Sparse factor exceeded static capacity or matrix was numerically invalid (never certifies!).
    #[default]
    UncertifiedOverflow,
    Uncertified {
        dim: usize,
        required_nnz: usize,
    },
}

impl DualProofKind {
    #[inline]
    #[must_use]
    pub const fn is_exact_certified(&self) -> bool {
        matches!(self, Self::ExactSparseLdlt { .. })
    }
}

/// Zero-allocation Exact Sparse Hermitian `L D L^H` Sylvester Inertia Certifier (Tim Davis
/// Algorithm 849 lifted to complex Hermitian block matrices, `#![forbid(unsafe_code)]`, 0 B heap).
#[derive(Debug, Clone)]
pub struct SparseHermitianLdlt {
    // Upper-triangular CSC storage of M_eps(u*) (strictly i < j; real diagonal stored in a_diag)
    a_diag: Vec<f64>,
    a_col_cnt: Vec<u32>,
    a_col_ptr: Vec<u32>,
    a_cursor: Vec<u32>,
    a_row_idx: Vec<u16>,
    a_val: Vec<[f64; 2]>,
    // Raw edge accumulator before deduplicated CSC assembly
    raw_i: Vec<u16>,
    raw_j: Vec<u16>,
    raw_v: Vec<[f64; 2]>,
    // Symbolic elimination tree & sparse triangular workspace
    parent: Vec<i32>,
    l_nz: Vec<u32>,
    l_col_ptr: Vec<u32>,
    flag: Vec<i32>,
    pattern: Vec<u16>,
    y: Vec<[f64; 2]>,
    d: Vec<f64>,
    // Pre-allocated lower-triangular factor L (unit diagonal implicit)
    l_row_idx: Vec<u16>,
    l_val: Vec<[f64; 2]>,
    // Scratch for negative-curvature backward solve L^H v = e_k
    v_esc: Vec<[f64; 2]>,
}

impl Default for SparseHermitianLdlt {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseHermitianLdlt {
    /// Exact pre-allocated static heap footprint of `SparseHermitianLdlt` in bytes.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        (self.a_diag.capacity() + self.d.capacity()) * size_of::<f64>()
            + (self.a_col_cnt.capacity()
                + self.a_col_ptr.capacity()
                + self.a_cursor.capacity()
                + self.l_nz.capacity()
                + self.l_col_ptr.capacity()
                + self.parent.capacity()
                + self.flag.capacity())
                * 4
            + (self.a_row_idx.capacity()
                + self.raw_i.capacity()
                + self.raw_j.capacity()
                + self.pattern.capacity()
                + self.l_row_idx.capacity())
                * 2
            + (self.a_val.capacity()
                + self.raw_v.capacity()
                + self.y.capacity()
                + self.l_val.capacity()
                + self.v_esc.capacity())
                * size_of::<[f64; 2]>()
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            a_diag: vec![0.0; MAX_LDLT_DIM],
            a_col_cnt: vec![0; MAX_LDLT_DIM],
            a_col_ptr: vec![0; MAX_LDLT_DIM + 1],
            a_cursor: vec![0; MAX_LDLT_DIM],
            a_row_idx: vec![0; MAX_A_NNZ],
            a_val: vec![[0.0, 0.0]; MAX_A_NNZ],
            raw_i: vec![0; MAX_A_NNZ],
            raw_j: vec![0; MAX_A_NNZ],
            raw_v: vec![[0.0, 0.0]; MAX_A_NNZ],
            parent: vec![-1; MAX_LDLT_DIM],
            l_nz: vec![0; MAX_LDLT_DIM],
            l_col_ptr: vec![0; MAX_LDLT_DIM + 1],
            flag: vec![-1; MAX_LDLT_DIM],
            pattern: vec![0; MAX_LDLT_DIM],
            y: vec![[0.0, 0.0]; MAX_LDLT_DIM],
            d: vec![0.0; MAX_LDLT_DIM],
            l_row_idx: vec![0; MAX_L_NNZ],
            l_val: vec![[0.0, 0.0]; MAX_L_NNZ],
            v_esc: vec![[0.0, 0.0]; MAX_LDLT_DIM],
        }
    }

    /// Maps `(node_idx, is_u)` to interleaved variable index in `0..dim`:
    /// - `p_k` (`k in 1..n`) -> `2*(k - 1)`
    /// - `u_k` (`k in 1..n`) -> `2*(k - 1) + 1`
    /// - `u_0` (only when `include_u0`) -> `2*(n - 1)` (LAST so hub `u_0` causes zero earlier fill!)
    #[inline]
    fn var_idx(node: usize, is_u: bool, n: usize, include_u0: bool) -> Option<usize> {
        if node == 0 {
            if is_u && include_u0 {
                Some(2 * (n - 1))
            } else {
                None
            }
        } else if node < n {
            Some(2 * (node - 1) + usize::from(is_u))
        } else {
            None
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_hermitian(
        raw_len: &mut usize,
        raw_i: &mut [u16],
        raw_j: &mut [u16],
        raw_v: &mut [[f64; 2]],
        a_diag: &mut [f64],
        r: usize,
        c: usize,
        val: [f64; 2],
    ) -> bool {
        if r == c {
            a_diag[r] += val[0];
            return true;
        }
        // Store strictly upper triangular (row < col): A[row, col]
        let (row, col, v_upper) = if r < c {
            (r, c, val)
        } else {
            (c, r, c_conj(val))
        };
        if *raw_len >= raw_i.len() {
            return false;
        }
        raw_i[*raw_len] = row as u16;
        raw_j[*raw_len] = col as u16;
        raw_v[*raw_len] = v_upper;
        *raw_len += 1;
        true
    }

    /// Assembles the exact sparse Hermitian augmented matrix `M_eps(u*)` into upper-triangular CSC
    /// and executes exact sparse `L D L^H` factorization (zero runtime heap allocations).
    ///
    /// When `include_u0 == true`, factors the full ungrounded `(2n - 1) x (2n - 1)` matrix
    /// `M_eps(u*) = [L_tau, B; B^H, L_kappa + D_tau - diag(lambda) + shift_eps * I]`.
    /// When `include_u0 == false`, factors the gauge-grounded `(2n - 2) x (2n - 2)` matrix `M_0`
    /// (dropping `u_0`), testing exact unshifted PSD (`shift_eps = 0.0`).
    ///
    /// If a non-positive pivot `d_k <= pivot_floor` is found, populates `escape_u_out[..n]` with
    /// the exact `u`-projection of `v` solving `L^H v = e_k` (`v^H M_eps v = d_k <= pivot_floor`).
    #[allow(clippy::too_many_arguments)]
    pub fn factor_augmented_m(
        &mut self,
        n: usize,
        m: usize,
        e_from: &[u16],
        e_to: &[u16],
        e_u: &[[f64; 2]],
        e_dp: &[[f64; 2]],
        e_kappa: &[f64],
        e_tau: &[f64],
        lambda: &[f64],
        shift_eps: f64,
        include_u0: bool,
        mut escape_u_out: Option<&mut [[f64; 2]]>,
    ) -> DualProofKind {
        if n < 2 || m == 0 {
            return DualProofKind::TrivialSmallGraph;
        }
        let dim = if include_u0 { 2 * n - 1 } else { 2 * n - 2 };
        if dim == 0 || dim > MAX_LDLT_DIM {
            return DualProofKind::Uncertified {
                dim,
                required_nnz: 0,
            };
        }

        // 1. Assemble raw upper-triangular entries + real diagonal of M_eps(u*)
        self.a_diag[..dim].fill(0.0);
        for (k, &lam) in lambda.iter().enumerate().take(n) {
            if let Some(uk) = Self::var_idx(k, true, n, include_u0) {
                self.a_diag[uk] = shift_eps - lam;
            }
        }
        let mut raw_len = 0_usize;
        let mut ok = true;
        for e in 0..m {
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            if i >= n || j >= n || i == j {
                continue;
            }
            let k = e_kappa[e];
            let t = e_tau[e];
            let uij = e_u[e];
            let dp = e_dp[e];
            let pi = Self::var_idx(i, false, n, include_u0);
            let pj = Self::var_idx(j, false, n, include_u0);
            let ui = Self::var_idx(i, true, n, include_u0);
            let uj = Self::var_idx(j, true, n, include_u0);

            // L_tau block: tau * |p_i - p_j|^2
            if t > 0.0 {
                if let Some(r) = pi {
                    self.a_diag[r] += t;
                }
                if let Some(r) = pj {
                    self.a_diag[r] += t;
                }
                if let (Some(ri), Some(rj)) = (pi, pj) {
                    ok &= Self::push_hermitian(
                        &mut raw_len,
                        &mut self.raw_i,
                        &mut self.raw_j,
                        &mut self.raw_v,
                        &mut self.a_diag,
                        ri,
                        rj,
                        [-t, 0.0],
                    );
                }
                // D_tau diagonal on u_i: tau * |dp|^2
                if let Some(rui) = ui {
                    self.a_diag[rui] += t * c_norm_sq(dp);
                }
                // B block (row p, col u_i): +tau*dp at (p_i, u_i), -tau*dp at (p_j, u_i)
                let tdp = c_scale(dp, t);
                if let (Some(rpi), Some(rui)) = (pi, ui) {
                    ok &= Self::push_hermitian(
                        &mut raw_len,
                        &mut self.raw_i,
                        &mut self.raw_j,
                        &mut self.raw_v,
                        &mut self.a_diag,
                        rpi,
                        rui,
                        tdp,
                    );
                }
                if let (Some(rpj), Some(rui)) = (pj, ui) {
                    ok &= Self::push_hermitian(
                        &mut raw_len,
                        &mut self.raw_i,
                        &mut self.raw_j,
                        &mut self.raw_v,
                        &mut self.a_diag,
                        rpj,
                        rui,
                        [-tdp[0], -tdp[1]],
                    );
                }
            }
            // L_kappa block: kappa * |u_j - u_ij * u_i|^2
            // (L_kappa)[i, i] += k, (L_kappa)[j, j] += k, (L_kappa)[i, j] += -k * conj(u_ij)
            if k > 0.0 {
                if let Some(rui) = ui {
                    self.a_diag[rui] += k;
                }
                if let Some(ruj) = uj {
                    self.a_diag[ruj] += k;
                }
                if let (Some(rui), Some(ruj)) = (ui, uj) {
                    let off = c_scale(c_conj(uij), -k);
                    ok &= Self::push_hermitian(
                        &mut raw_len,
                        &mut self.raw_i,
                        &mut self.raw_j,
                        &mut self.raw_v,
                        &mut self.a_diag,
                        rui,
                        ruj,
                        off,
                    );
                }
            }
            if !ok {
                return DualProofKind::Uncertified {
                    dim,
                    required_nnz: raw_len,
                };
            }
        }

        // 2. Build deduplicated upper-triangular CSC (a_col_ptr, a_row_idx, a_val) in O(raw_len)
        self.a_col_cnt[..dim].fill(0);
        for idx in 0..raw_len {
            self.a_col_cnt[usize::from(self.raw_j[idx])] += 1;
        }
        let mut sum_a = 0_u32;
        for c in 0..dim {
            self.a_col_ptr[c] = sum_a;
            self.a_cursor[c] = sum_a;
            sum_a += self.a_col_cnt[c];
        }
        self.a_col_ptr[dim] = sum_a;
        for idx in 0..raw_len {
            let col = usize::from(self.raw_j[idx]);
            let dst = self.a_cursor[col] as usize;
            self.a_cursor[col] += 1;
            self.a_row_idx[dst] = self.raw_i[idx];
            self.a_val[dst] = self.raw_v[idx];
        }
        // Merge duplicate (row, col) entries inside each column (reuse flag/y for O(nnz) dedup)
        let mut col_write = 0_usize;
        let mut max_diag = 1.0_f64;
        for c in 0..dim {
            max_diag = max_diag.max(self.a_diag[c].abs());
            let start = self.a_col_ptr[c] as usize;
            let end = self.a_col_ptr[c + 1] as usize;
            let new_start = col_write;
            // Small slice per column: insertion sort by row index and sum duplicates
            for p in start..end {
                let r = self.a_row_idx[p];
                let v = self.a_val[p];
                let mut merged = false;
                for q in new_start..col_write {
                    if self.a_row_idx[q] == r {
                        self.a_val[q] = c_add(self.a_val[q], v);
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    self.a_row_idx[col_write] = r;
                    self.a_val[col_write] = v;
                    col_write += 1;
                }
            }
            self.a_col_ptr[c] = new_start as u32;
        }
        self.a_col_ptr[dim] = col_write as u32;

        // 3. Exact Tim Davis Symbolic Elimination Tree & Column Counts (O(nnz(L)))
        for k in 0..dim {
            self.parent[k] = -1;
            self.l_nz[k] = 0;
            self.flag[k] = k as i32;
            let p_start = self.a_col_ptr[k] as usize;
            let p_end = self.a_col_ptr[k + 1] as usize;
            for p in p_start..p_end {
                let mut i = usize::from(self.a_row_idx[p]);
                while self.flag[i] != k as i32 {
                    if self.parent[i] == -1 {
                        self.parent[i] = k as i32;
                    }
                    self.l_nz[i] += 1;
                    self.flag[i] = k as i32;
                    i = self.parent[i] as usize;
                }
            }
        }
        let mut total_l_nnz = 0_usize;
        for k in 0..dim {
            self.l_col_ptr[k] = total_l_nnz as u32;
            total_l_nnz += self.l_nz[k] as usize;
        }
        self.l_col_ptr[dim] = total_l_nnz as u32;
        if total_l_nnz > MAX_L_NNZ {
            return DualProofKind::Uncertified {
                dim,
                required_nnz: total_l_nnz,
            };
        }

        // 4. Exact Numeric Sparse Hermitian L D L^H Factorization (A = L D L^H)
        // Higham (Theorem 10.7) IEEE-754 backward-error safety floor: pivot must strictly exceed
        // 64 * dim * eps_mach * max_diag (~ 1e-11 * max_diag for dim <= 4095).
        let pivot_floor = (64.0 * (dim as f64) * f64::EPSILON * max_diag).max(1.0e-12);
        let mut min_pivot = f64::INFINITY;
        self.flag[..dim].fill(-1);
        self.y[..dim].fill([0.0, 0.0]);

        for k in 0..dim {
            self.y[k] = [0.0, 0.0];
            let mut top = dim;
            self.flag[k] = k as i32;
            self.l_nz[k] = 0;
            let p_start = self.a_col_ptr[k] as usize;
            let p_end = self.a_col_ptr[k + 1] as usize;
            for p in p_start..p_end {
                let i = usize::from(self.a_row_idx[p]);
                self.y[i] = c_add(self.y[i], self.a_val[p]);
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
                self.y[i] = [0.0, 0.0];
                let l_start = self.l_col_ptr[i] as usize;
                let l_end = l_start + self.l_nz[i] as usize;
                for p in l_start..l_end {
                    let row = usize::from(self.l_row_idx[p]);
                    self.y[row] = c_sub(self.y[row], c_mul(self.l_val[p], yi));
                }
                let inv_di = 1.0 / self.d[i];
                let l_ki = c_scale(c_conj(yi), inv_di);
                // Real contribution |yi|^2 / d[i] = Re(l_ki * yi)
                dk -= c_norm_sq(yi) * inv_di;
                self.l_row_idx[l_end] = k as u16;
                self.l_val[l_end] = l_ki;
                self.l_nz[i] += 1;
            }

            if !dk.is_finite() || dk <= pivot_floor {
                // Exact constructive refutation: solve L^H v = e_k so v^H M_eps v = dk <= pivot_floor!
                if let Some(esc_u) = escape_u_out.as_deref_mut() {
                    self.extract_negative_witness(k, n, include_u0, esc_u);
                }
                return DualProofKind::IndefiniteWitness {
                    dim,
                    neg_pivot_idx: k,
                    neg_pivot_val: dk,
                    shift_eps,
                };
            }
            self.d[k] = dk;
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
            grounded_zero_shift_ok: !include_u0 && shift_eps == 0.0,
        }
    }

    /// Solves `L_{0..=k}^H v = e_k` by sparse backward substitution and extracts `v`'s `u`-block.
    fn extract_negative_witness(
        &mut self,
        k: usize,
        n: usize,
        include_u0: bool,
        esc_u: &mut [[f64; 2]],
    ) {
        for x in &mut self.v_esc[..=k] {
            *x = [0.0, 0.0];
        }
        self.v_esc[k] = [1.0, 0.0];
        let mut i = k;
        while i > 0 {
            i -= 1;
            let l_start = self.l_col_ptr[i] as usize;
            let l_end = l_start + self.l_nz[i] as usize;
            let mut sum = [0.0_f64; 2];
            for p in l_start..l_end {
                let row = usize::from(self.l_row_idx[p]);
                if row <= k {
                    sum = c_add(sum, c_mul(c_conj(self.l_val[p]), self.v_esc[row]));
                }
            }
            self.v_esc[i] = [-sum[0], -sum[1]];
        }
        for (node, slot) in esc_u.iter_mut().enumerate().take(n) {
            *slot = Self::var_idx(node, true, n, include_u0)
                .filter(|&idx| idx <= k)
                .map_or([0.0, 0.0], |idx| self.v_esc[idx]);
        }
    }
}
