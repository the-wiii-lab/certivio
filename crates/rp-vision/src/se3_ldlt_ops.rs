//! CSC deduplication, Tim Davis Alg. 849 symbolic elimination tree, direct `B_f X_f + B_0 Y_0`
//! matvec + Cholesky `L L^T` solve, and negative-curvature witness extraction (`0 B` runtime heap).

use nalgebra::Vector3;

use crate::fp_verify::{ETA_SUBNORMAL, UNIT_ROUNDOFF, add_up, gamma_up, mul_up, sqrt_up};
use crate::se3_ldlt::{
    DirectCholColMetrics, ShiftedQuadColMetrics, SparseRealSe3Ldlt, next_se3_arena_id,
};

impl Clone for SparseRealSe3Ldlt {
    fn clone(&self) -> Self {
        Self {
            arena_id: next_se3_arena_id(),
            next_prep_gen: 0,
            prep_gen: 0,
            a_diag: self.a_diag.clone(),
            a_diag_orig: self.a_diag_orig.clone(),
            a_diag_abs: self.a_diag_abs.clone(),
            a_diag_cnt: self.a_diag_cnt.clone(),
            b0_val: self.b0_val.clone(),
            b0_abs: self.b0_abs.clone(),
            b0_cnt: self.b0_cnt.clone(),
            row_nnz: self.row_nnz.clone(),
            a_col_cnt: self.a_col_cnt.clone(),
            a_col_ptr: self.a_col_ptr.clone(),
            a_cursor: self.a_cursor.clone(),
            a_row_idx: self.a_row_idx.clone(),
            a_val: self.a_val.clone(),
            raw_i: self.raw_i.clone(),
            raw_j: self.raw_j.clone(),
            raw_v: self.raw_v.clone(),
            parent: self.parent.clone(),
            l_nz: self.l_nz.clone(),
            l_col_ptr: self.l_col_ptr.clone(),
            flag: self.flag.clone(),
            pattern: self.pattern.clone(),
            y: self.y.clone(),
            d: self.d.clone(),
            l_row_idx: self.l_row_idx.clone(),
            l_val: self.l_val.clone(),
            v_esc: self.v_esc.clone(),
            last_rump_alpha: self.last_rump_alpha,
            last_mat_asm_err: self.last_mat_asm_err,
            last_assembly_err: self.last_assembly_err,
            last_b_frob_ub: self.last_b_frob_ub,
            last_r_max: self.last_r_max,
            last_dim: self.last_dim,
        }
    }
}

pub(crate) struct CscSymbolicSummary {
    pub max_diag: f64,
    pub trace_abs_ub: f64,
    pub mat_asm_err: f64,
    pub b_frob_ub: f64,
    pub r_max: usize,
    pub total_l_nnz: usize,
}

impl SparseRealSe3Ldlt {
    /// Builds deduplicated upper-triangular CSC, per-entry Higham assembly error, `||B||_F`,
    /// row nonzero maximum `r_max`, and Davis Alg. 849 symbolic elimination tree (`0 B` heap).
    pub(crate) fn build_csc_and_symbolic(
        &mut self,
        dim: usize,
        raw_len: usize,
    ) -> CscSymbolicSummary {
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

        self.flag[..dim].fill(-1);
        self.y[..dim].fill(0.0);
        self.v_esc[..dim].fill(0.0);
        self.l_nz[..dim].fill(0);
        let mut col_write = 0_usize;
        let mut max_diag = 1.0_f64;
        let mut trace_abs_ub = 0.0_f64;
        let mut mat_asm_err_sq = 0.0_f64;
        let mut b_frob_sq = 0.0_f64;

        for c in 0..dim {
            let dc = self.a_diag_orig[c].abs();
            max_diag = max_diag.max(dc);
            trace_abs_ub = add_up(trace_abs_ub, dc);
            b_frob_sq = add_up(b_frob_sq, mul_up(dc, dc));
            let d_err = add_up(
                mul_up(
                    gamma_up(usize::from(self.a_diag_cnt[c]) + 4),
                    self.a_diag_abs[c],
                ),
                mul_up(usize::from(self.a_diag_cnt[c]) as f64, ETA_SUBNORMAL),
            );
            mat_asm_err_sq = add_up(mat_asm_err_sq, mul_up(d_err, d_err));
            for c0 in 0..3 {
                let bv = self.b0_val[c][c0].abs();
                if bv > 0.0 || self.b0_cnt[c][c0] > 0 {
                    b_frob_sq = add_up(b_frob_sq, mul_up(bv, bv));
                    let b_err = add_up(
                        mul_up(
                            gamma_up(usize::from(self.b0_cnt[c][c0]) + 4),
                            self.b0_abs[c][c0],
                        ),
                        mul_up(usize::from(self.b0_cnt[c][c0]) as f64, ETA_SUBNORMAL),
                    );
                    mat_asm_err_sq = add_up(mat_asm_err_sq, mul_up(b_err, b_err));
                }
            }
            let start = self.a_col_ptr[c] as usize;
            let end = self.a_col_ptr[c + 1] as usize;
            let new_start = col_write;
            let mark = c as i32;
            for p in start..end {
                let r = usize::from(self.a_row_idx[p]);
                let v = self.a_val[p];
                if self.flag[r] == mark {
                    self.y[r] += v;
                    self.v_esc[r] = add_up(self.v_esc[r], v.abs());
                    self.l_nz[r] = self.l_nz[r].saturating_add(1);
                } else {
                    self.flag[r] = mark;
                    self.y[r] = v;
                    self.v_esc[r] = v.abs();
                    self.l_nz[r] = 1;
                    self.a_row_idx[col_write] = r as u16;
                    col_write += 1;
                }
            }
            for q in new_start..col_write {
                let r = usize::from(self.a_row_idx[q]);
                let val = self.y[r];
                let abs_s = self.v_esc[r];
                let cnt = self.l_nz[r] as usize;
                self.a_val[q] = val;
                self.y[r] = 0.0;
                self.v_esc[r] = 0.0;
                self.l_nz[r] = 0;
                self.row_nnz[r] = self.row_nnz[r].saturating_add(1);
                self.row_nnz[c] = self.row_nnz[c].saturating_add(1);
                let av = val.abs();
                b_frob_sq = add_up(b_frob_sq, mul_up(2.0, mul_up(av, av)));
                let e_off = add_up(
                    mul_up(gamma_up(cnt + 4), abs_s),
                    mul_up(cnt as f64, ETA_SUBNORMAL),
                );
                mat_asm_err_sq = add_up(mat_asm_err_sq, mul_up(2.0, mul_up(e_off, e_off)));
            }
            self.a_col_ptr[c] = new_start as u32;
        }
        self.a_col_ptr[dim] = col_write as u32;

        let mut r_max = 1_usize;
        for r in 0..dim {
            let b0_nz = usize::from(self.b0_val[r][0] != 0.0)
                + usize::from(self.b0_val[r][1] != 0.0)
                + usize::from(self.b0_val[r][2] != 0.0);
            r_max = r_max.max(1 + usize::from(self.row_nnz[r]) + b0_nz);
        }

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

        CscSymbolicSummary {
            max_diag,
            trace_abs_ub,
            mat_asm_err: sqrt_up(mat_asm_err_sq),
            b_frob_ub: sqrt_up(b_frob_sq),
            r_max,
            total_l_nnz,
        }
    }

    /// Computes `h_hat = fl(B_f x_f + B_0 y0)` directly from stored binary64 `B = [B_f, B_0]`,
    /// solves `L L^T u = h_hat` in-place (`0 B` heap), and returns upward-rounded norms needed
    /// for the airtight Theorem 1A anisotropic optimality gap bound.
    pub fn eval_direct_h_and_solve_chol(
        &mut self,
        x_f: &[f64],
        y0: [f64; 3],
        h_out: &mut [f64],
    ) -> DirectCholColMetrics {
        let dim = self.last_dim;
        if dim == 0 || x_f.len() < dim || h_out.len() < dim {
            return DirectCholColMetrics::default();
        }
        for r in 0..dim {
            let mut hr = self.a_diag_orig[r] * x_f[r];
            let mut ahr = mul_up(self.a_diag_orig[r].abs(), x_f[r].abs());
            for (c0, &y0v) in y0.iter().enumerate() {
                let bv = self.b0_val[r][c0];
                if bv != 0.0 {
                    hr += bv * y0v;
                    ahr = add_up(ahr, mul_up(bv.abs(), y0v.abs()));
                }
            }
            h_out[r] = hr;
            self.v_esc[r] = ahr;
        }
        for c in 0..dim {
            let xc = x_f[c];
            let axc = xc.abs();
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let v = self.a_val[p];
                let av = v.abs();
                h_out[r] += v * xc;
                h_out[c] += v * x_f[r];
                self.v_esc[r] = add_up(self.v_esc[r], mul_up(av, axc));
                self.v_esc[c] = add_up(self.v_esc[c], mul_up(av, x_f[r].abs()));
            }
        }
        let (mut h_sq_ub, mut h_abs_mv_sq_ub) = (0.0_f64, 0.0_f64);
        for (&hv, &av) in h_out.iter().zip(self.v_esc.iter()).take(dim) {
            h_sq_ub = add_up(h_sq_ub, mul_up(hv.abs(), hv.abs()));
            h_abs_mv_sq_ub = add_up(h_abs_mv_sq_ub, mul_up(av, av));
        }

        self.solve_cholesky_in_place(&h_out[..dim]);

        for c in 0..dim {
            self.v_esc[c] = self.a_diag_orig[c] * self.y[c];
        }
        for c in 0..dim {
            let uc = self.y[c];
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let v = self.a_val[p];
                self.v_esc[r] += v * uc;
                self.v_esc[c] += v * self.y[r];
            }
        }
        let (mut ht_plus_rt_up, mut r_sq_ub, mut u_sq_ub, mut r_sub_err_sq_ub) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (c, &hc) in h_out.iter().enumerate().take(dim) {
            let uc = self.y[c];
            let wc = self.v_esc[c];
            let rc = hc - wc;
            let e_sub = mul_up(UNIT_ROUNDOFF, add_up(hc.abs(), wc.abs()));
            ht_plus_rt_up = add_up(ht_plus_rt_up, add_up(mul_up(hc, uc), mul_up(rc, uc)));
            r_sq_ub = add_up(r_sq_ub, mul_up(rc.abs(), rc.abs()));
            u_sq_ub = add_up(u_sq_ub, mul_up(uc.abs(), uc.abs()));
            r_sub_err_sq_ub = add_up(r_sub_err_sq_ub, mul_up(e_sub, e_sub));
            self.v_esc[c] = mul_up(self.a_diag_orig[c].abs(), uc.abs());
        }
        for c in 0..dim {
            let auc = self.y[c].abs();
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let av = self.a_val[p].abs();
                self.v_esc[r] = add_up(self.v_esc[r], mul_up(av, auc));
                self.v_esc[c] = add_up(self.v_esc[c], mul_up(av, self.y[r].abs()));
            }
        }
        let mut bf_abs_u_sq_ub = 0.0_f64;
        for &av in self.v_esc.iter().take(dim) {
            bf_abs_u_sq_ub = add_up(bf_abs_u_sq_ub, mul_up(av, av));
        }
        DirectCholColMetrics {
            ht_plus_rt_up,
            r_sq_ub,
            u_sq_ub,
            h_sq_ub,
            h_abs_mv_sq_ub,
            bf_abs_u_sq_ub,
            r_sub_err_sq_ub,
        }
    }

    /// Computes ONLY the direct binary64 matvec `h_hat = fl(B_f x_f + B_0 y0)` and its upward-rounded
    /// norm squares `(||h_hat||_2^2, |||B||x|||_2^2)` (`0 B` heap) — used by independent scalar-`mu`
    pub fn eval_direct_h_only(&mut self, x_f: &[f64], y0: [f64; 3], h_out: &mut [f64]) -> (f64, f64) {
        let dim = self.last_dim;
        if dim == 0 || x_f.len() < dim || h_out.len() < dim {
            return (0.0, 0.0);
        }
        for r in 0..dim {
            let mut hr = self.a_diag_orig[r] * x_f[r];
            let mut ahr = mul_up(self.a_diag_orig[r].abs(), x_f[r].abs());
            for (c0, &y0v) in y0.iter().enumerate() {
                let bv = self.b0_val[r][c0];
                if bv != 0.0 {
                    hr += bv * y0v;
                    ahr = add_up(ahr, mul_up(bv.abs(), y0v.abs()));
                }
            }
            h_out[r] = hr;
            self.v_esc[r] = ahr;
        }
        for c in 0..dim {
            let xc = x_f[c];
            let axc = xc.abs();
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let v = self.a_val[p];
                let av = v.abs();
                h_out[r] += v * xc;
                h_out[c] += v * x_f[r];
                self.v_esc[r] = add_up(self.v_esc[r], mul_up(av, axc));
                self.v_esc[c] = add_up(self.v_esc[c], mul_up(av, x_f[r].abs()));
            }
        }
        let (mut h_sq_ub, mut h_abs_mv_sq_ub) = (0.0_f64, 0.0_f64);
        for (&hv, &av) in h_out.iter().zip(self.v_esc.iter()).take(dim) {
            h_sq_ub = add_up(h_sq_ub, mul_up(hv.abs(), hv.abs()));
            h_abs_mv_sq_ub = add_up(h_abs_mv_sq_ub, mul_up(av, av));
        }
        (h_sq_ub, h_abs_mv_sq_ub)
    }

    /// Computes outward-rounded quadratic form metrics for `M_eps_hat x` on a single axis column
    pub fn eval_shifted_quad_col(&mut self, x_full: &[f64], w_out: &mut [f64]) -> ShiftedQuadColMetrics {
        let dim = self.last_dim;
        if dim == 0 || x_full.len() < dim || w_out.len() < dim {
            return ShiftedQuadColMetrics::default();
        }
        for r in 0..dim {
            w_out[r] = self.a_diag_orig[r] * x_full[r];
            self.v_esc[r] = mul_up(self.a_diag_orig[r].abs(), x_full[r].abs());
        }
        for c in 0..dim {
            let xc = x_full[c];
            let axc = xc.abs();
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let v = self.a_val[p];
                let av = v.abs();
                w_out[r] += v * xc;
                w_out[c] += v * x_full[r];
                self.v_esc[r] = add_up(self.v_esc[r], mul_up(av, axc));
                self.v_esc[c] = add_up(self.v_esc[c], mul_up(av, x_full[r].abs()));
            }
        }
        let (mut tr_xh_mx_up, mut w_sq_ub, mut abs_mx_sq_ub, mut abs_x_abs_mx_dot_up) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for r in 0..dim {
            let xr = x_full[r];
            let wr = w_out[r];
            let aw = self.v_esc[r];
            tr_xh_mx_up = add_up(tr_xh_mx_up, mul_up(xr, wr));
            w_sq_ub = add_up(w_sq_ub, mul_up(wr.abs(), wr.abs()));
            abs_mx_sq_ub = add_up(abs_mx_sq_ub, mul_up(aw, aw));
            abs_x_abs_mx_dot_up = add_up(abs_x_abs_mx_dot_up, mul_up(xr.abs(), aw));
        }
        ShiftedQuadColMetrics {
            tr_xh_mx_up,
            w_sq_ub,
            abs_mx_sq_ub,
            abs_x_abs_mx_dot_up,
        }
    }

    pub(crate) fn solve_cholesky_in_place(&mut self, rhs: &[f64]) {
        let dim = self.last_dim;
        self.y[..dim].copy_from_slice(&rhs[..dim]);
        for i in 0..dim {
            let zi = self.y[i] / self.d[i];
            self.y[i] = zi;
            if zi != 0.0 {
                let ls = self.l_col_ptr[i] as usize;
                let le = ls + self.l_nz[i] as usize;
                for p in ls..le {
                    self.y[usize::from(self.l_row_idx[p])] -= self.l_val[p] * zi;
                }
            }
        }
        for i in (0..dim).rev() {
            let ls = self.l_col_ptr[i] as usize;
            let le = ls + self.l_nz[i] as usize;
            let mut sum = self.y[i];
            for p in ls..le {
                sum -= self.l_val[p] * self.y[usize::from(self.l_row_idx[p])];
            }
            self.y[i] = sum / self.d[i];
        }
    }

    /// Solves `L L^T u = h` in-place using the latest verified factorization (`0 B` heap) and
    /// returns `(h^T u, (h - B_f u)^T u, ||h - B_f u||_2^2, ||u||_2^2, || |B_f| |u| ||_2^2)`.
    pub fn solve_ldlt_and_residual(&mut self, h: &[f64]) -> (f64, f64, f64, f64, f64) {
        let dim = self.last_dim;
        if dim == 0 || h.len() < dim {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        self.solve_cholesky_in_place(h);
        for c in 0..dim {
            self.v_esc[c] = self.a_diag_orig[c] * self.y[c];
        }
        for c in 0..dim {
            let uc = self.y[c];
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let v = self.a_val[p];
                self.v_esc[r] += v * uc;
                self.v_esc[c] += v * self.y[r];
            }
        }
        let (mut ht_u, mut rt_u, mut r_sq, mut u_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (c, &hc) in h.iter().enumerate().take(dim) {
            let uc = self.y[c];
            let rc = hc - self.v_esc[c];
            ht_u += hc * uc;
            rt_u += rc * uc;
            r_sq += rc * rc;
            u_sq += uc * uc;
            self.v_esc[c] = self.a_diag_orig[c].abs() * uc.abs();
        }
        for c in 0..dim {
            let auc = self.y[c].abs();
            for p in (self.a_col_ptr[c] as usize)..(self.a_col_ptr[c + 1] as usize) {
                let r = usize::from(self.a_row_idx[p]);
                let av = self.a_val[p].abs();
                self.v_esc[r] += av * auc;
                self.v_esc[c] += av * self.y[r].abs();
            }
        }
        let mv_abs_sq: f64 = self.v_esc[..dim].iter().map(|v| v * v).sum();
        (ht_u, rt_u, r_sq, u_sq, mv_abs_sq)
    }

    /// Solves `L_{0..=k}^T v = e_k` (`L_{kk}` normalized to 1) and extracts `v`'s rotation blocks.
    pub(crate) fn extract_negative_witness(
        &mut self,
        k: usize,
        n: usize,
        include_r0: bool,
        esc_r: &mut [Vector3<f64>],
    ) {
        self.v_esc[..=k].fill(0.0);
        self.v_esc[k] = 1.0;
        let mut i = k;
        while i > 0 {
            i -= 1;
            let l_start = self.l_col_ptr[i] as usize;
            let l_end = l_start + self.l_nz[i] as usize;
            let mut sum = 0.0_f64;
            for p in l_start..l_end {
                let row = usize::from(self.l_row_idx[p]);
                if row <= k {
                    sum += self.l_val[p] * self.v_esc[row];
                }
            }
            self.v_esc[i] = -sum / self.d[i];
        }
        for (node, slot) in esc_r.iter_mut().enumerate().take(n) {
            if let Some(rb) = Self::r_base(node, n, include_r0) {
                let x = if rb <= k { self.v_esc[rb] } else { 0.0 };
                let y = if rb < k { self.v_esc[rb + 1] } else { 0.0 };
                let z = if rb + 2 <= k { self.v_esc[rb + 2] } else { 0.0 };
                *slot = Vector3::new(x, y, z);
            } else {
                *slot = Vector3::zeros();
            }
        }
    }

    /// Exact pre-allocated static heap footprint of this certifier arena in bytes.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        let u32_n = self.a_col_cnt.capacity()
            + self.a_col_ptr.capacity()
            + self.a_cursor.capacity()
            + self.l_nz.capacity()
            + self.l_col_ptr.capacity()
            + self.parent.capacity()
            + self.flag.capacity();
        let u16_n = self.a_row_idx.capacity()
            + self.raw_i.capacity()
            + self.raw_j.capacity()
            + self.pattern.capacity()
            + self.l_row_idx.capacity()
            + self.a_diag_cnt.capacity()
            + self.row_nnz.capacity()
            + self.b0_cnt.capacity() * 3;
        let f64_n = self.a_diag.capacity()
            + self.a_diag_orig.capacity()
            + self.a_diag_abs.capacity()
            + self.b0_val.capacity() * 3
            + self.b0_abs.capacity() * 3
            + self.a_val.capacity()
            + self.raw_v.capacity()
            + self.y.capacity()
            + self.d.capacity()
            + self.l_val.capacity()
            + self.v_esc.capacity();
        u32_n * 4 + u16_n * 2 + f64_n * 8
    }

    #[inline]
    #[allow(clippy::float_cmp)]
    pub(crate) fn is_exact_sym_mat3(m: &nalgebra::Matrix3<f64>) -> bool {
        m[(0, 1)] == m[(1, 0)] && m[(0, 2)] == m[(2, 0)] && m[(1, 2)] == m[(2, 1)]
    }

    #[inline]
    pub(crate) fn push_vec_t_r(
        &mut self,
        raw_len: &mut usize,
        t_col: Option<usize>,
        r_base: Option<usize>,
        v: &Vector3<f64>,
        scale: f64,
    ) -> bool {
        let (Some(tc), Some(rb)) = (t_col, r_base) else {
            return true;
        };
        let mut ok = true;
        for c in 0..3 {
            ok &= self.push_sym(raw_len, tc, rb + c, scale * v[c]);
        }
        ok
    }

    #[inline]
    pub(crate) fn push_block_3x3(
        &mut self,
        raw_len: &mut usize,
        base_r: usize,
        base_c: usize,
        m: &nalgebra::Matrix3<f64>,
        scale: f64,
    ) -> bool {
        let mut ok = true;
        for r in 0..3 {
            for c in 0..3 {
                ok &= self.push_sym(raw_len, base_r + r, base_c + c, scale * m[(r, c)]);
            }
        }
        ok
    }

    #[inline]
    pub(crate) fn push_sym_3x3(
        &mut self,
        raw_len: &mut usize,
        base: usize,
        m: &nalgebra::Matrix3<f64>,
        scale: f64,
    ) -> bool {
        let mut ok = true;
        for r in 0..3 {
            self.add_diag(base + r, scale * m[(r, r)]);
            for c in (r + 1)..3 {
                // Push 0.5*scale*m[r,c] and 0.5*scale*m[c,r] separately so cancellation between
                // off-diagonal entries is tracked in v_esc/cnt during CSC deduplication (0.5 is exact).
                ok &= self.push_sym(raw_len, base + r, base + c, (0.5 * scale) * m[(r, c)]);
                ok &= self.push_sym(raw_len, base + r, base + c, (0.5 * scale) * m[(c, r)]);
            }
        }
        ok
    }

    #[inline]
    pub(crate) fn push_outer_3x3(
        &mut self,
        raw_len: &mut usize,
        base: usize,
        v: &Vector3<f64>,
        scale: f64,
    ) -> bool {
        let mut ok = true;
        for r in 0..3 {
            self.add_diag(base + r, scale * (v[r] * v[r]));
            for c in (r + 1)..3 {
                ok &= self.push_sym(raw_len, base + r, base + c, scale * (v[r] * v[c]));
            }
        }
        ok
    }

    #[allow(clippy::too_many_arguments)]
    pub fn factor_se3_augmented(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        e_from: &[u16],
        e_to: &[u16],
        e_rot: &[nalgebra::Matrix3<f64>],
        e_trans: &[Vector3<f64>],
        e_kappa: &[f64],
        e_tau: &[f64],
        g_cam: &[Vector3<f64>],
        g_gamma: &[f64],
        lambda_r: &[nalgebra::Matrix3<f64>],
        lambda_g: f64,
        shift_eps: f64,
        include_r0: bool,
        escape_r_out: Option<&mut [Vector3<f64>]>,
    ) -> crate::neko_ldlt::DualProofKind {
        self.factor_se3_with_ba(
            n, m, has_gravity, e_from, e_to, e_rot, e_trans, e_kappa, e_tau, &[], g_cam, g_gamma,
            lambda_r, lambda_g, shift_eps, include_r0, escape_r_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn factor_se3_with_ba(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        e_from: &[u16],
        e_to: &[u16],
        e_rot: &[nalgebra::Matrix3<f64>],
        e_trans: &[Vector3<f64>],
        e_kappa: &[f64],
        e_tau: &[f64],
        ba_pairs: &[crate::se3_ldlt::BaPairFactor],
        g_cam: &[Vector3<f64>],
        g_gamma: &[f64],
        lambda_r: &[nalgebra::Matrix3<f64>],
        lambda_g: f64,
        shift_eps: f64,
        include_r0: bool,
        escape_r_out: Option<&mut [Vector3<f64>]>,
    ) -> crate::neko_ldlt::DualProofKind {
        self.factor_se3_with_ba_rigorous(
            n, m, has_gravity, e_from, e_to, e_rot, e_trans, e_kappa, e_tau, ba_pairs, g_cam,
            g_gamma, lambda_r, lambda_g, shift_eps, 0.0, 0.0, include_r0, escape_r_out,
        )
    }
}
