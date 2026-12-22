//! Standalone solver-free sparse CSC assembly, exact Rump (2006) Thm. 2.3 + Higham (§3.1/§10.3)
//! up-looking sparse Cholesky `L L^T` factorization, polar-factor feasibility verification, and
//! direct-matvec Theorem 1A anisotropic + scalar-`mu` gap bounds (`#![forbid(unsafe_code)]`).
//!
//! Shares ZERO arithmetic or factorization code with `rp_vision::se3_ldlt` or `rp_vision::fp_verify`.

use crate::cert_audit::WireCertBaBundle;
pub(crate) use crate::cert_audit_asm::{
    IndepPolarEncl, assemble_independent_matrix, independent_polar_enclosure,
};

const U_BIN64: f64 = 0.5 * f64::EPSILON;
const ETA_SUBNORMAL_IND: f64 = f64::from_bits(1);
pub(crate) const IND_MIN_NORMAL_W: f64 = 1.0e-40;
pub(crate) const IND_MAX_NORMAL_W: f64 = 1.0e40;
pub(crate) const IND_MIN_NORMAL_COORD: f64 = 1.0e-40;
pub(crate) const IND_MAX_NORMAL_COORD: f64 = 1.0e40;
pub(crate) const IND_MIN_CHOL_FACTOR: f64 = 1.0e-150;
pub(crate) const IND_MAX_CHOL_FACTOR: f64 = 1.0e150;
pub(crate) const IND_ABS_ZERO_GAP_PER_W: f64 = 1.0e-12;
pub(crate) const IND_ABS_ZERO_PRIMAL_PER_W: f64 = 1.0e-11;
/// Largest binary64 <= exact decimal 5/100 (`0.05_f64.next_down()`), matching `Decimal("0.05")` in R.
pub(crate) const IND_REL_GATE_5PCT_MAX: f64 = 0.049_999_999_999_999_996;

#[inline]
pub(crate) fn ind_valid_nonneg_weight(w: f64) -> bool {
    w.is_finite() && (w == 0.0 || (IND_MIN_NORMAL_W..=IND_MAX_NORMAL_W).contains(&w))
}

#[inline]
pub(crate) fn ind_valid_coord(x: f64) -> bool {
    x.is_finite() && (x == 0.0 || (IND_MIN_NORMAL_COORD..=IND_MAX_NORMAL_COORD).contains(&x.abs()))
}

#[inline]
pub(crate) fn up_add(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_up()
    }
}

#[inline]
pub(crate) fn dn_add(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_down()
    }
}

#[inline]
pub(crate) fn up_sub(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a
    } else if a == 0.0 {
        -b
    } else {
        (a - b).next_up()
    }
}

#[inline]
pub(crate) fn dn_sub(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a
    } else if a == 0.0 {
        -b
    } else {
        (a - b).next_down()
    }
}

#[inline]
pub(crate) fn up_mul(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

#[inline]
pub(crate) fn dn_mul(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_down()
    }
}

#[inline]
pub(crate) fn up_div(a: f64, b: f64) -> f64 {
    if a == 0.0 && b != 0.0 && b.is_finite() {
        0.0
    } else {
        (a / b).next_up()
    }
}

#[inline]
pub(crate) fn dn_div(a: f64, b: f64) -> f64 {
    if a == 0.0 && b != 0.0 && b.is_finite() {
        0.0
    } else {
        (a / b).next_down()
    }
}

#[inline]
pub(crate) fn up_sqrt(a: f64) -> f64 {
    if a == 0.0 {
        0.0
    } else if a < 0.0 {
        f64::NAN
    } else {
        a.sqrt().next_up()
    }
}

#[inline]
pub(crate) fn dn_sqrt(a: f64) -> f64 {
    if a <= 0.0 {
        0.0
    } else {
        a.sqrt().next_down().max(0.0)
    }
}

#[inline]
pub(crate) fn up_gamma(k: usize) -> f64 {
    let ku = up_mul(k as f64, U_BIN64);
    if !ku.is_finite() || ku >= 1.0 {
        return f64::INFINITY;
    }
    up_div(ku, dn_sub(1.0, ku))
}

#[derive(Clone, Copy)]
pub(crate) struct IndIv(pub(crate) f64, pub(crate) f64);

impl IndIv {
    #[inline]
    pub(crate) fn ball(c: f64, r: f64) -> Self {
        let rr = r.abs();
        Self(dn_sub(c, rr), up_add(c, rr))
    }

    #[inline]
    pub(crate) fn add(self, o: Self) -> Self {
        Self(dn_add(self.0, o.0), up_add(self.1, o.1))
    }

    #[inline]
    pub(crate) fn sub(self, o: Self) -> Self {
        Self(dn_sub(self.0, o.1), up_sub(self.1, o.0))
    }

    #[inline]
    pub(crate) fn mul(self, o: Self) -> Self {
        let lo = dn_mul(self.0, o.0)
            .min(dn_mul(self.0, o.1))
            .min(dn_mul(self.1, o.0))
            .min(dn_mul(self.1, o.1));
        let hi = up_mul(self.0, o.0)
            .max(up_mul(self.0, o.1))
            .max(up_mul(self.1, o.0))
            .max(up_mul(self.1, o.1));
        Self(lo, hi)
    }

    #[inline]
    pub(crate) fn sq(self) -> Self {
        if self.0 <= 0.0 && self.1 >= 0.0 {
            Self(0.0, up_mul(self.0, self.0).max(up_mul(self.1, self.1)))
        } else {
            Self(
                dn_mul(self.0, self.0).min(dn_mul(self.1, self.1)),
                up_mul(self.0, self.0).max(up_mul(self.1, self.1)),
            )
        }
    }
}

/// Independent outward-rounded interval enclosure `[P_lo, P_hi]` of exact feasible primal cost
#[allow(clippy::needless_range_loop)]
pub(crate) fn independent_primal_interval_enclosure(
    b: &WireCertBaBundle,
    polar: &IndepPolarEncl,
    schur_asm_err: f64,
    z_feas_sq_ub: f64,
) -> Option<IndIv> {
    let n = b.n;
    if polar.r_dist_ub.len() < n {
        return None;
    }
    let r_iv = |idx: usize, a: usize, c: usize| IndIv::ball(b.r_hat[idx][a][c], polar.r_dist_ub[idx]);
    let mut norm_cost = IndIv(0.0, 0.0);
    for e in &b.edges {
        let (i, j) = (usize::from(e.i), usize::from(e.j));
        if e.kappa > 0.0 {
            let mut d2 = IndIv(0.0, 0.0);
            for a in 0..3 {
                for c in 0..3 {
                    let mut prod = IndIv(0.0, 0.0);
                    for k in 0..3 {
                        prod = prod.add(r_iv(i, a, k).mul(IndIv(e.rot[k][c], e.rot[k][c])));
                    }
                    d2 = d2.add(r_iv(j, a, c).sub(prod).sq());
                }
            }
            norm_cost = norm_cost.add(IndIv(e.kappa, e.kappa).mul(d2));
        }
        if e.tau > 0.0 {
            let mut r2 = IndIv(0.0, 0.0);
            for a in 0..3 {
                let mut rt = IndIv(0.0, 0.0);
                for k in 0..3 {
                    rt = rt.add(r_iv(i, a, k).mul(IndIv(e.trans[k], e.trans[k])));
                }
                let res = IndIv(b.t_hat[j][a], b.t_hat[j][a])
                    .sub(IndIv(b.t_hat[i][a], b.t_hat[i][a]))
                    .sub(rt);
                r2 = r2.add(res.sq());
            }
            norm_cost = norm_cost.add(IndIv(e.tau, e.tau).mul(r2));
        }
    }
    for bp in &b.ba_pairs {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        let dt = [
            IndIv(b.t_hat[k][0], b.t_hat[k][0]).sub(IndIv(b.t_hat[i][0], b.t_hat[i][0])),
            IndIv(b.t_hat[k][1], b.t_hat[k][1]).sub(IndIv(b.t_hat[i][1], b.t_hat[i][1])),
            IndIv(b.t_hat[k][2], b.t_hat[k][2]).sub(IndIv(b.t_hat[i][2], b.t_hat[i][2])),
        ];
        let mut pt = IndIv(bp.c_ik, bp.c_ik).mul(dt[0].sq().add(dt[1].sq()).add(dt[2].sq()));
        let mut ct = IndIv(0.0, 0.0);
        for a in 0..3 {
            let mut rk_q = IndIv(0.0, 0.0);
            let mut ri_p = IndIv(0.0, 0.0);
            for c in 0..3 {
                rk_q = rk_q.add(r_iv(k, a, c).mul(IndIv(bp.q_k[c], bp.q_k[c])));
                ri_p = ri_p.add(r_iv(i, a, c).mul(IndIv(bp.p_i[c], bp.p_i[c])));
            }
            ct = ct.add(dt[a].mul(rk_q.sub(ri_p)));
        }
        pt = pt.add(IndIv(2.0, 2.0).mul(ct));
        let tr_h = IndIv(bp.h_ii[0][0], bp.h_ii[0][0])
            .add(IndIv(bp.h_ii[1][1], bp.h_ii[1][1]))
            .add(IndIv(bp.h_ii[2][2], bp.h_ii[2][2]))
            .add(IndIv(bp.h_kk[0][0], bp.h_kk[0][0]))
            .add(IndIv(bp.h_kk[1][1], bp.h_kk[1][1]))
            .add(IndIv(bp.h_kk[2][2], bp.h_kk[2][2]));
        pt = pt.add(tr_h);
        let mut cr = IndIv(0.0, 0.0);
        for bb in 0..3 {
            for cc in 0..3 {
                let mut dot = IndIv(0.0, 0.0);
                for a in 0..3 {
                    dot = dot.add(r_iv(i, a, bb).mul(r_iv(k, a, cc)));
                }
                cr = cr.add(dot.mul(IndIv(bp.s_ik[bb][cc], bp.s_ik[bb][cc])));
            }
        }
        pt = pt.sub(IndIv(2.0, 2.0).mul(cr));
        norm_cost = norm_cost.add(pt);
    }
    if b.has_gravity {
        let yg = [
            IndIv::ball(b.y_grav[0], polar.eta_g_ub),
            IndIv::ball(b.y_grav[1], polar.eta_g_ub),
            IndIv::ball(b.y_grav[2], polar.eta_g_ub),
        ];
        for i in 0..n {
            let gam = b.g_gamma[i];
            if gam > 0.0 {
                let mut g2 = IndIv(0.0, 0.0);
                for a in 0..3 {
                    let mut rg = IndIv(0.0, 0.0);
                    for c in 0..3 {
                        rg = rg.add(r_iv(i, a, c).mul(IndIv(b.g_cam[i][c], b.g_cam[i][c])));
                    }
                    g2 = g2.add(rg.sub(yg[a]).sq());
                }
                norm_cost = norm_cost.add(IndIv(gam, gam).mul(g2));
            }
        }
    }
    if schur_asm_err > 0.0 && z_feas_sq_ub.is_finite() {
        let pad = up_mul(schur_asm_err, z_feas_sq_ub);
        norm_cost = IndIv(dn_sub(norm_cost.0, pad), up_add(norm_cost.1, pad));
    }
    let scaled = IndIv(b.w_scale, b.w_scale).mul(norm_cost);
    if !scaled.0.is_finite() || !scaled.1.is_finite() {
        return None;
    }
    if b.ba_pairs.is_empty() && schur_asm_err == 0.0 {
        if scaled.1 < 0.0 {
            return None;
        }
        Some(IndIv(scaled.0.max(0.0), scaled.1.max(0.0)))
    } else {
        Some(scaled)
    }
}

pub(crate) struct AssembledIndepMatrix {
    pub dim: usize,
    pub diag: Vec<f64>,
    pub diag_abs: Vec<f64>,
    pub diag_cnt: Vec<usize>,
    pub trips: Vec<(usize, usize, f64)>,
    pub b0: Vec<[f64; 3]>,
    pub b0_abs: Vec<[f64; 3]>,
    pub b0_cnt: Vec<[usize; 3]>,
}

pub(crate) struct IndepCholOutcome {
    pub spd: bool,
    pub min_pivot: f64,
    #[allow(dead_code)]
    pub nnz_l: usize,
    pub rump_alpha: f64,
    pub mat_asm_err: f64,
    #[allow(dead_code)]
    pub total_asm_err: f64,
    pub b_frob_ub: f64,
    pub r_max: usize,
    pub delta_h: f64,
    pub gap_aniso_norm: f64,
    pub gap_iso_norm: f64,
    pub gap_shift_norm: f64,
}

/// Independent sparse CSC + Rump (2006) Thm. 2.3 Cholesky `L L^T` + optional direct-matvec gap.
pub(crate) fn independent_rump_cholesky(
    mat: &AssembledIndepMatrix,
    schur_asm_err: f64,
    mu_lb: f64,
    direct_x: Option<(&WireCertBaBundle, f64)>,
) -> IndepCholOutcome {
    let dim = mat.dim;
    let mut col_cnt = vec![0_usize; dim];
    for &(_, c, _) in &mat.trips {
        col_cnt[c] += 1;
    }
    let mut col_ptr = vec![0_usize; dim + 1];
    for c in 0..dim {
        col_ptr[c + 1] = col_ptr[c] + col_cnt[c];
    }
    let mut cursor = col_ptr[..dim].to_vec();
    let mut row_idx = vec![0_usize; mat.trips.len()];
    let mut val = vec![0.0_f64; mat.trips.len()];
    for &(r, c, v) in &mat.trips {
        let p = cursor[c];
        cursor[c] += 1;
        row_idx[p] = r;
        val[p] = v;
    }
    let mut flag = vec![-1_i32; dim];
    let mut y = vec![0.0_f64; dim];
    let mut abs_acc = vec![0.0_f64; dim];
    let mut cnt_acc = vec![0_usize; dim];
    let mut row_nnz = vec![0_usize; dim];
    let mut cw = 0_usize;
    let mut max_diag = 1.0_f64;
    let mut trace_abs_ub = 0.0_f64;
    let mut mat_asm_sq = 0.0_f64;
    let mut b_frob_sq = 0.0_f64;

    for c in 0..dim {
        let dc = mat.diag[c].abs();
        max_diag = max_diag.max(dc);
        trace_abs_ub = up_add(trace_abs_ub, dc);
        b_frob_sq = up_add(b_frob_sq, up_mul(dc, dc));
        let de = up_add(
            up_mul(up_gamma(mat.diag_cnt[c] + 4), mat.diag_abs[c]),
            up_mul(mat.diag_cnt[c] as f64, ETA_SUBNORMAL_IND),
        );
        mat_asm_sq = up_add(mat_asm_sq, up_mul(de, de));
        for c0 in 0..3 {
            let bv = mat.b0[c][c0].abs();
            if bv > 0.0 || mat.b0_cnt[c][c0] > 0 {
                b_frob_sq = up_add(b_frob_sq, up_mul(bv, bv));
                let be = up_add(
                    up_mul(up_gamma(mat.b0_cnt[c][c0] + 4), mat.b0_abs[c][c0]),
                    up_mul(mat.b0_cnt[c][c0] as f64, ETA_SUBNORMAL_IND),
                );
                mat_asm_sq = up_add(mat_asm_sq, up_mul(be, be));
            }
        }
        let (s, e) = (col_ptr[c], col_ptr[c + 1]);
        let ns = cw;
        let mk = c as i32;
        for p in s..e {
            let r = row_idx[p];
            let v = val[p];
            if flag[r] == mk {
                y[r] += v;
                abs_acc[r] = up_add(abs_acc[r], v.abs());
                cnt_acc[r] += 1;
            } else {
                flag[r] = mk;
                y[r] = v;
                abs_acc[r] = v.abs();
                cnt_acc[r] = 1;
                row_idx[cw] = r;
                cw += 1;
            }
        }
        for q in ns..cw {
            let r = row_idx[q];
            let v = y[r];
            val[q] = v;
            row_nnz[r] += 1;
            row_nnz[c] += 1;
            let av = v.abs();
            b_frob_sq = up_add(b_frob_sq, up_mul(2.0, up_mul(av, av)));
            let eo = up_add(
                up_mul(up_gamma(cnt_acc[r] + 4), abs_acc[r]),
                up_mul(cnt_acc[r] as f64, ETA_SUBNORMAL_IND),
            );
            mat_asm_sq = up_add(mat_asm_sq, up_mul(2.0, up_mul(eo, eo)));
            y[r] = 0.0;
            abs_acc[r] = 0.0;
            cnt_acc[r] = 0;
        }
        col_ptr[c] = ns;
    }
    col_ptr[dim] = cw;

    let mut r_max = 1_usize;
    for (r, &nnz_r) in row_nnz.iter().enumerate().take(dim) {
        let b0_nz = usize::from(mat.b0[r][0] != 0.0)
            + usize::from(mat.b0[r][1] != 0.0)
            + usize::from(mat.b0[r][2] != 0.0);
        r_max = r_max.max(1 + nnz_r + b0_nz);
    }

    let g = up_gamma(2 * dim + 2);
    let rump_alpha = up_add(
        up_add(
            up_mul(up_div(g, dn_sub(1.0, g)), trace_abs_ub),
            up_mul(up_mul(4.0, U_BIN64), max_diag),
        ),
        up_mul(up_mul(2.0, dim as f64), ETA_SUBNORMAL_IND),
    );
    let mat_asm_err = up_sqrt(mat_asm_sq);
    let total_asm_err = up_add(schur_asm_err.max(0.0), mat_asm_err);
    let b_frob_ub = up_sqrt(b_frob_sq);
    let sigma = up_add(up_add(rump_alpha, total_asm_err), mu_lb.max(0.0));
    let mut diag = vec![0.0_f64; dim];
    for (d_out, &d_in) in diag.iter_mut().zip(mat.diag.iter()).take(dim) {
        *d_out = dn_sub(d_in, sigma);
    }

    let mut parent = vec![-1_i32; dim];
    let mut l_nz = vec![0_usize; dim];
    for k in 0..dim {
        flag[k] = k as i32;
        for &row_i in &row_idx[col_ptr[k]..col_ptr[k + 1]] {
            let mut i = row_i;
            while flag[i] != k as i32 {
                if parent[i] == -1 {
                    parent[i] = k as i32;
                }
                l_nz[i] += 1;
                flag[i] = k as i32;
                i = parent[i] as usize;
            }
        }
    }
    let mut l_ptr = vec![0_usize; dim + 1];
    for k in 0..dim {
        l_ptr[k + 1] = l_ptr[k] + l_nz[k];
    }
    let nnz_l = l_ptr[dim];
    let mut l_row = vec![0_usize; nnz_l];
    let mut l_val = vec![0.0_f64; nnz_l];
    let mut l_diag = vec![0.0_f64; dim];
    let mut pattern = vec![0_usize; dim];
    flag.fill(-1);
    y.fill(0.0);
    let fail_chol = |min_pivot: f64| IndepCholOutcome {
        spd: false,
        min_pivot,
        nnz_l,
        rump_alpha,
        mat_asm_err,
        total_asm_err,
        b_frob_ub,
        r_max,
        delta_h: f64::INFINITY,
        gap_aniso_norm: f64::INFINITY,
        gap_iso_norm: f64::INFINITY,
        gap_shift_norm: f64::INFINITY,
    };
    let pivot_floor = (64.0 * (dim as f64) * f64::EPSILON * max_diag).max(1.0e-12);
    let mut min_piv = f64::INFINITY;
    for k in 0..dim {
        y[k] = 0.0;
        let mut top = dim;
        flag[k] = k as i32;
        l_nz[k] = 0;
        for p in col_ptr[k]..col_ptr[k + 1] {
            let i = row_idx[p];
            y[i] += val[p];
            let mut len = 0_usize;
            let mut cur = i;
            while flag[cur] != k as i32 {
                pattern[len] = cur;
                len += 1;
                flag[cur] = k as i32;
                cur = parent[cur] as usize;
            }
            while len > 0 {
                len -= 1;
                top -= 1;
                pattern[top] = pattern[len];
            }
        }
        let mut dk = diag[k];
        for &i in &pattern[top..dim] {
            let yi = y[i];
            y[i] = 0.0;
            let l_ki = yi / l_diag[i];
            if yi != 0.0
                && (!l_ki.is_finite()
                    || !(IND_MIN_CHOL_FACTOR..=IND_MAX_CHOL_FACTOR).contains(&l_ki.abs()))
            {
                return fail_chol(dk);
            }
            let ls = l_ptr[i];
            let le = ls + l_nz[i];
            for p in ls..le {
                y[l_row[p]] -= l_val[p] * l_ki;
            }
            dk -= l_ki * l_ki;
            l_row[le] = k;
            l_val[le] = l_ki;
            l_nz[i] += 1;
        }
        if !dk.is_finite() || dk <= pivot_floor {
            return fail_chol(dk);
        }
        let l_kk = dk.sqrt();
        if !l_kk.is_finite() || !(IND_MIN_CHOL_FACTOR..=IND_MAX_CHOL_FACTOR).contains(&l_kk) {
            return fail_chol(dk);
        }
        l_diag[k] = l_kk;
        min_piv = min_piv.min(dk);
    }

    let (mut delta_h, mut gap_aniso_norm, mut gap_iso_norm, mut gap_shift_norm) =
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY);
    if let Some((b, delta_feas)) = direct_x
        && delta_feas.is_finite()
    {
        let mut z_sq_ub = (3 * b.n + usize::from(b.has_gravity)) as f64;
        for t in b.t_hat.iter().skip(1).take(b.n - 1) {
            let n2 = up_add(
                up_add(up_mul(t[0], t[0]), up_mul(t[1], t[1])),
                up_mul(t[2], t[2]),
            );
            z_sq_ub = up_add(z_sq_ub, n2);
        }
        let dim_full = if b.has_gravity {
            4 * b.n
        } else {
            4 * b.n - 1
        };
        if mu_lb == 0.0 && dim == dim_full {
            let mut x_col = vec![0.0_f64; dim];
            let mut w_col = vec![0.0_f64; dim];
            let mut aw_col = vec![0.0_f64; dim];
            let (mut tr_up, mut w_sq, mut abs_mx_sq, mut abs_dot_up) = (0.0, 0.0, 0.0, 0.0);
            for c in 0..3 {
                for i in 1..b.n {
                    let base = 4 * (i - 1);
                    x_col[base] = b.t_hat[i][c];
                    x_col[base + 1] = b.r_hat[i][c][0];
                    x_col[base + 2] = b.r_hat[i][c][1];
                    x_col[base + 3] = b.r_hat[i][c][2];
                }
                let r0_base = 4 * (b.n - 1);
                x_col[r0_base] = b.r_hat[0][c][0];
                x_col[r0_base + 1] = b.r_hat[0][c][1];
                x_col[r0_base + 2] = b.r_hat[0][c][2];
                if b.has_gravity {
                    x_col[4 * b.n - 1] = b.y_grav[c];
                }
                for r in 0..dim {
                    w_col[r] = mat.diag[r] * x_col[r];
                    aw_col[r] = up_mul(mat.diag[r].abs(), x_col[r].abs());
                }
                for col in 0..dim {
                    let xc = x_col[col];
                    let axc = xc.abs();
                    for p in col_ptr[col]..col_ptr[col + 1] {
                        let r = row_idx[p];
                        let v = val[p];
                        let av = v.abs();
                        w_col[r] += v * xc;
                        w_col[col] += v * x_col[r];
                        aw_col[r] = up_add(aw_col[r], up_mul(av, axc));
                        aw_col[col] = up_add(aw_col[col], up_mul(av, x_col[r].abs()));
                    }
                }
                let (mut c_tr, mut c_w, mut c_amx, mut c_adot) = (0.0, 0.0, 0.0, 0.0);
                for r in 0..dim {
                    let xr = x_col[r];
                    let wr = w_col[r];
                    let aw = aw_col[r];
                    c_tr = up_add(c_tr, up_mul(xr, wr));
                    c_w = up_add(c_w, up_mul(wr.abs(), wr.abs()));
                    c_amx = up_add(c_amx, up_mul(aw, aw));
                    c_adot = up_add(c_adot, up_mul(xr.abs(), aw));
                }
                tr_up = up_add(tr_up, c_tr);
                w_sq = up_add(w_sq, c_w);
                abs_mx_sq = up_add(abs_mx_sq, c_amx);
                abs_dot_up = up_add(abs_dot_up, c_adot);
            }
            let gr = up_gamma(r_max + 4);
            let tr_ub = up_add(tr_up, up_mul(gr, abs_dot_up)).max(0.0);
            let mx_ub = up_add(up_sqrt(w_sq), up_mul(gr, up_sqrt(abs_mx_sq)));
            let lin_f = up_mul(up_mul(2.0, mx_ub), delta_feas);
            let quad_f = up_mul(b_frob_ub, up_mul(delta_feas, delta_feas));
            let asm_t = up_mul(total_asm_err, z_sq_ub);
            gap_shift_norm = up_add(up_add(tr_ub, lin_f), up_add(quad_f, asm_t));
        } else if mu_lb > 0.0 {
        let z_feas_ub = up_sqrt(z_sq_ub);
        let mut x_col = vec![0.0_f64; dim];
        let mut h_col = vec![0.0_f64; dim];
        let mut ah = vec![0.0_f64; dim];
        let mut w_hat = vec![0.0_f64; dim];
        let mut aw = vec![0.0_f64; dim];
        let (mut ht_rt, mut r_sq, mut u_sq, mut h_sq, mut h_abs_sq, mut bu_sq, mut rsub_sq) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

        for c in 0..3 {
            for i in 1..b.n {
                let base = 4 * (i - 1);
                x_col[base] = b.t_hat[i][c];
                x_col[base + 1] = b.r_hat[i][c][0];
                x_col[base + 2] = b.r_hat[i][c][1];
                x_col[base + 3] = b.r_hat[i][c][2];
            }
            if b.has_gravity {
                x_col[4 * b.n - 4] = b.y_grav[c];
            }
            let y0 = [b.r_hat[0][c][0], b.r_hat[0][c][1], b.r_hat[0][c][2]];
            for r in 0..dim {
                let mut hr = mat.diag[r] * x_col[r];
                let mut ahr = up_mul(mat.diag[r].abs(), x_col[r].abs());
                for (c0, &y0v) in y0.iter().enumerate() {
                    let bv = mat.b0[r][c0];
                    if bv != 0.0 {
                        hr += bv * y0v;
                        ahr = up_add(ahr, up_mul(bv.abs(), y0v.abs()));
                    }
                }
                h_col[r] = hr;
                ah[r] = ahr;
            }
            for col in 0..dim {
                let xc = x_col[col];
                for p in col_ptr[col]..col_ptr[col + 1] {
                    let r = row_idx[p];
                    let v = val[p];
                    h_col[r] += v * xc;
                    h_col[col] += v * x_col[r];
                    ah[r] = up_add(ah[r], up_mul(v.abs(), xc.abs()));
                    ah[col] = up_add(ah[col], up_mul(v.abs(), x_col[r].abs()));
                }
            }
            let (mut c_h_sq, mut c_h_abs_sq) = (0.0, 0.0);
            for (&hv, &av) in h_col.iter().zip(ah.iter()).take(dim) {
                c_h_sq = up_add(c_h_sq, up_mul(hv.abs(), hv.abs()));
                c_h_abs_sq = up_add(c_h_abs_sq, up_mul(av, av));
            }
            h_sq = up_add(h_sq, c_h_sq);
            h_abs_sq = up_add(h_abs_sq, c_h_abs_sq);
            // Solve L L^T u = h_col
            y[..dim].copy_from_slice(&h_col[..dim]);
            for i in 0..dim {
                let zi = y[i] / l_diag[i];
                y[i] = zi;
                for p in l_ptr[i]..(l_ptr[i] + l_nz[i]) {
                    y[l_row[p]] -= l_val[p] * zi;
                }
            }
            for i in (0..dim).rev() {
                let mut s = y[i];
                for p in l_ptr[i]..(l_ptr[i] + l_nz[i]) {
                    s -= l_val[p] * y[l_row[p]];
                }
                y[i] = s / l_diag[i];
            }
            for col in 0..dim {
                w_hat[col] = mat.diag[col] * y[col];
                aw[col] = up_mul(mat.diag[col].abs(), y[col].abs());
            }
            for col in 0..dim {
                for p in col_ptr[col]..col_ptr[col + 1] {
                    let r = row_idx[p];
                    let v = val[p];
                    w_hat[r] += v * y[col];
                    w_hat[col] += v * y[r];
                    aw[r] = up_add(aw[r], up_mul(v.abs(), y[col].abs()));
                    aw[col] = up_add(aw[col], up_mul(v.abs(), y[r].abs()));
                }
            }
            let (mut c_ht, mut c_r, mut c_u, mut c_rsub, mut c_bu) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for r in 0..dim {
                let rc = h_col[r] - w_hat[r];
                let es = up_mul(U_BIN64, up_add(h_col[r].abs(), w_hat[r].abs()));
                c_ht = up_add(c_ht, up_add(up_mul(h_col[r], y[r]), up_mul(rc, y[r])));
                c_r = up_add(c_r, up_mul(rc.abs(), rc.abs()));
                c_u = up_add(c_u, up_mul(y[r].abs(), y[r].abs()));
                c_rsub = up_add(c_rsub, up_mul(es, es));
                c_bu = up_add(c_bu, up_mul(aw[r], aw[r]));
            }
            ht_rt = up_add(ht_rt, c_ht);
            r_sq = up_add(r_sq, c_r);
            u_sq = up_add(u_sq, c_u);
            rsub_sq = up_add(rsub_sq, c_rsub);
            bu_sq = up_add(bu_sq, c_bu);
        }
        let gr = up_gamma(r_max + 4);
        delta_h = up_add(
            up_add(
                up_mul(gr, up_sqrt(h_abs_sq)),
                up_mul(total_asm_err, z_feas_ub),
            ),
            up_mul(b_frob_ub, delta_feas),
        );
        let u_frob = up_sqrt(u_sq);
        let r_frob = up_sqrt(r_sq);
        let h_frob_ub = up_sqrt(h_sq);
        let delta_r = up_add(
            up_add(delta_h, up_mul(total_asm_err, u_frob)),
            up_add(up_mul(gr, up_sqrt(bu_sq)), up_sqrt(rsub_sq)),
        );
        let r_tot = up_add(r_frob, delta_r);
        let pert_u = up_mul(up_add(delta_h, delta_r), u_frob);
        gap_aniso_norm = up_add(
            up_add(ht_rt.max(0.0), up_div(up_mul(r_tot, r_tot), mu_lb)),
            pert_u,
        );
        let h_tot = up_add(h_frob_ub, delta_h);
        gap_iso_norm = up_div(up_mul(h_tot, h_tot), mu_lb);
        }
    }

    IndepCholOutcome {
        spd: true,
        min_pivot: min_piv,
        nnz_l,
        rump_alpha,
        mat_asm_err,
        total_asm_err,
        b_frob_ub,
        r_max,
        delta_h,
        gap_aniso_norm,
        gap_iso_norm,
        gap_shift_norm,
    }
}
