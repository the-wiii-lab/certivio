//! Standalone solver-free symmetric dual-matrix assembly (`B_f` + anchor columns `B_0`)
//! with per-entry term counts and upward-rounded absolute sums (`#![forbid(unsafe_code)]`).

use nalgebra::{Matrix3, Vector3};

use crate::cert_audit::{WireCertBaBundle, arr_to_mat3, arr_to_vec3};
use crate::cert_audit_ldlt::{
    AssembledIndepMatrix, IND_MAX_NORMAL_W, ind_valid_coord, ind_valid_nonneg_weight, up_add,
};

pub(crate) fn assemble_independent_matrix(
    b: &WireCertBaBundle,
    shift_eps: f64,
    include_r0: bool,
) -> AssembledIndepMatrix {
    let n = b.n;
    let dim = match (b.has_gravity, include_r0) {
        (true, true) => 4 * n,
        (true, false) => 4 * n - 3,
        (false, true) => 4 * n - 1,
        (false, false) => 4 * n - 4,
    };
    let t_idx = |node: usize| (node >= 1 && node < n).then(|| 4 * (node - 1));
    let r_base = |node: usize| {
        if node >= 1 && node < n {
            Some(4 * (node - 1) + 1)
        } else if node == 0 && include_r0 {
            Some(4 * (n - 1))
        } else {
            None
        }
    };
    let g_idx = if !b.has_gravity {
        None
    } else if include_r0 {
        Some(4 * n - 1)
    } else {
        Some(4 * n - 4)
    };
    let mut diag = vec![0.0_f64; dim];
    let mut diag_abs = vec![0.0_f64; dim];
    let mut diag_cnt = vec![0_usize; dim];
    let mut b0 = vec![[0.0_f64; 3]; dim];
    let mut b0_abs = vec![[0.0_f64; 3]; dim];
    let mut b0_cnt = vec![[0_usize; 3]; dim];
    let mut trips = Vec::with_capacity(b.edges.len() * 18 + b.ba_pairs.len() * 24 + n * 12);

    let add_d = |d: &mut [f64], da: &mut [f64], dc: &mut [usize], idx: usize, v: f64| {
        dc[idx] += 1;
        if v != 0.0 {
            d[idx] += v;
            da[idx] = up_add(da[idx], v.abs());
        }
    };
    let add_b = |b0v: &mut [[f64; 3]],
                 b0a: &mut [[f64; 3]],
                 b0c: &mut [[usize; 3]],
                 row: usize,
                 col0: usize,
                 v: f64| {
        b0c[row][col0] += 1;
        if v != 0.0 {
            b0v[row][col0] += v;
            b0a[row][col0] = up_add(b0a[row][col0], v.abs());
        }
    };
    let push_sym = |d: &mut [f64],
                    da: &mut [f64],
                    dc: &mut [usize],
                    trips: &mut Vec<(usize, usize, f64)>,
                    r: usize,
                    c: usize,
                    v: f64| {
        if v == 0.0 {
            return;
        }
        match r.cmp(&c) {
            std::cmp::Ordering::Equal => add_d(d, da, dc, r, v),
            std::cmp::Ordering::Less => trips.push((r, c, v)),
            std::cmp::Ordering::Greater => trips.push((c, r, v)),
        }
    };
    let push_sym3 = |d: &mut [f64],
                     da: &mut [f64],
                     dc: &mut [usize],
                     trips: &mut Vec<(usize, usize, f64)>,
                     base: usize,
                     m: &Matrix3<f64>,
                     sc: f64| {
        for r in 0..3 {
            add_d(d, da, dc, base + r, sc * m[(r, r)]);
            for c in (r + 1)..3 {
                push_sym(d, da, dc, trips, base + r, base + c, (0.5 * sc) * m[(r, c)]);
                push_sym(d, da, dc, trips, base + r, base + c, (0.5 * sc) * m[(c, r)]);
            }
        }
    };
    let push_outer3 = |d: &mut [f64],
                       da: &mut [f64],
                       dc: &mut [usize],
                       trips: &mut Vec<(usize, usize, f64)>,
                       base: usize,
                       v: &Vector3<f64>,
                       sc: f64| {
        for r in 0..3 {
            add_d(d, da, dc, base + r, sc * (v[r] * v[r]));
            for c in (r + 1)..3 {
                push_sym(d, da, dc, trips, base + r, base + c, sc * (v[r] * v[c]));
            }
        }
    };
    let push_tr = |d: &mut [f64],
                   da: &mut [f64],
                   dc: &mut [usize],
                   trips: &mut Vec<(usize, usize, f64)>,
                   tc: Option<usize>,
                   rb: Option<usize>,
                   v: &Vector3<f64>,
                   sc: f64| {
        if let (Some(t), Some(r)) = (tc, rb) {
            for c in 0..3 {
                push_sym(d, da, dc, trips, t, r + c, sc * v[c]);
            }
        }
    };

    for k in 0..n {
        if let Some(rb) = r_base(k) {
            if shift_eps != 0.0 {
                for c in 0..3 {
                    add_d(&mut diag, &mut diag_abs, &mut diag_cnt, rb + c, shift_eps);
                }
            }
            push_sym3(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                rb,
                &arr_to_mat3(b.lambda_r[k]),
                -1.0,
            );
        }
    }
    if let Some(gi) = g_idx {
        if shift_eps != 0.0 {
            add_d(&mut diag, &mut diag_abs, &mut diag_cnt, gi, shift_eps);
        }
        add_d(&mut diag, &mut diag_abs, &mut diag_cnt, gi, -b.lambda_g);
    }
    for e in &b.edges {
        let (i, j) = (usize::from(e.i), usize::from(e.j));
        let (ti, tj, ri, rj) = (t_idx(i), t_idx(j), r_base(i), r_base(j));
        if e.tau > 0.0 {
            if let Some(p) = ti {
                add_d(&mut diag, &mut diag_abs, &mut diag_cnt, p, e.tau);
            }
            if let Some(p) = tj {
                add_d(&mut diag, &mut diag_abs, &mut diag_cnt, p, e.tau);
            }
            if let (Some(pi), Some(pj)) = (ti, tj) {
                push_sym(
                    &mut diag,
                    &mut diag_abs,
                    &mut diag_cnt,
                    &mut trips,
                    pi,
                    pj,
                    -e.tau,
                );
            }
            let tv = arr_to_vec3(e.trans);
            if let Some(rbi) = ri {
                push_outer3(
                    &mut diag,
                    &mut diag_abs,
                    &mut diag_cnt,
                    &mut trips,
                    rbi,
                    &tv,
                    e.tau,
                );
                push_tr(
                    &mut diag,
                    &mut diag_abs,
                    &mut diag_cnt,
                    &mut trips,
                    ti,
                    ri,
                    &tv,
                    e.tau,
                );
                push_tr(
                    &mut diag,
                    &mut diag_abs,
                    &mut diag_cnt,
                    &mut trips,
                    tj,
                    ri,
                    &tv,
                    -e.tau,
                );
            } else if !include_r0
                && i == 0
                && let Some(pj) = tj
            {
                for c0 in 0..3 {
                    add_b(&mut b0, &mut b0_abs, &mut b0_cnt, pj, c0, -e.tau * tv[c0]);
                }
            }
        }
        if e.kappa > 0.0 {
            let rm = arr_to_mat3(e.rot);
            if let Some(rbi) = ri {
                for col_idx in 0..3 {
                    let col_v = rm.column(col_idx).into_owned();
                    push_outer3(
                        &mut diag,
                        &mut diag_abs,
                        &mut diag_cnt,
                        &mut trips,
                        rbi,
                        &col_v,
                        e.kappa,
                    );
                }
            }
            if let Some(rbj) = rj {
                for c in 0..3 {
                    add_d(&mut diag, &mut diag_abs, &mut diag_cnt, rbj + c, e.kappa);
                }
            }
            if let (Some(rbi), Some(rbj)) = (ri, rj) {
                for r in 0..3 {
                    for c in 0..3 {
                        push_sym(
                            &mut diag,
                            &mut diag_abs,
                            &mut diag_cnt,
                            &mut trips,
                            rbi + r,
                            rbj + c,
                            -e.kappa * rm[(r, c)],
                        );
                    }
                }
            } else if !include_r0 && i == 0 {
                if let Some(rbj) = rj {
                    for rr in 0..3 {
                        for c0 in 0..3 {
                            add_b(
                                &mut b0,
                                &mut b0_abs,
                                &mut b0_cnt,
                                rbj + rr,
                                c0,
                                -e.kappa * rm[(c0, rr)],
                            );
                        }
                    }
                }
            } else if !include_r0
                && j == 0
                && let Some(rbi) = ri
            {
                for rr in 0..3 {
                    for c0 in 0..3 {
                        add_b(
                            &mut b0,
                            &mut b0_abs,
                            &mut b0_cnt,
                            rbi + rr,
                            c0,
                            -e.kappa * rm[(rr, c0)],
                        );
                    }
                }
            }
        }
    }
    for bp in &b.ba_pairs {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        let (ti, tk, ri, rk) = (t_idx(i), t_idx(k), r_base(i), r_base(k));
        if let Some(p) = ti {
            add_d(&mut diag, &mut diag_abs, &mut diag_cnt, p, bp.c_ik);
        }
        if let Some(p) = tk {
            add_d(&mut diag, &mut diag_abs, &mut diag_cnt, p, bp.c_ik);
        }
        if let (Some(pi), Some(pk)) = (ti, tk) {
            push_sym(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                pi,
                pk,
                -bp.c_ik,
            );
        }
        let (pi_v, qk_v) = (arr_to_vec3(bp.p_i), arr_to_vec3(bp.q_k));
        if let Some(rbi) = ri {
            push_sym3(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                rbi,
                &arr_to_mat3(bp.h_ii),
                1.0,
            );
            push_tr(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                ti,
                ri,
                &pi_v,
                1.0,
            );
            push_tr(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                tk,
                ri,
                &pi_v,
                -1.0,
            );
        } else if !include_r0
            && i == 0
            && let Some(pk) = tk
        {
            for c0 in 0..3 {
                add_b(&mut b0, &mut b0_abs, &mut b0_cnt, pk, c0, -pi_v[c0]);
            }
        }
        if let Some(rbk) = rk {
            push_sym3(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                rbk,
                &arr_to_mat3(bp.h_kk),
                1.0,
            );
            push_tr(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                tk,
                rk,
                &qk_v,
                1.0,
            );
            push_tr(
                &mut diag,
                &mut diag_abs,
                &mut diag_cnt,
                &mut trips,
                ti,
                rk,
                &qk_v,
                -1.0,
            );
        } else if !include_r0
            && k == 0
            && let Some(pi) = ti
        {
            for c0 in 0..3 {
                add_b(&mut b0, &mut b0_abs, &mut b0_cnt, pi, c0, -qk_v[c0]);
            }
        }
        let sm = arr_to_mat3(bp.s_ik);
        if let (Some(rbi), Some(rbk)) = (ri, rk) {
            for r in 0..3 {
                for c in 0..3 {
                    push_sym(
                        &mut diag,
                        &mut diag_abs,
                        &mut diag_cnt,
                        &mut trips,
                        rbi + r,
                        rbk + c,
                        -sm[(r, c)],
                    );
                }
            }
        } else if !include_r0 && i == 0 {
            if let Some(rbk) = rk {
                for rr in 0..3 {
                    for c0 in 0..3 {
                        add_b(
                            &mut b0,
                            &mut b0_abs,
                            &mut b0_cnt,
                            rbk + rr,
                            c0,
                            -sm[(c0, rr)],
                        );
                    }
                }
            }
        } else if !include_r0
            && k == 0
            && let Some(rbi) = ri
        {
            for rr in 0..3 {
                for c0 in 0..3 {
                    add_b(
                        &mut b0,
                        &mut b0_abs,
                        &mut b0_cnt,
                        rbi + rr,
                        c0,
                        -sm[(rr, c0)],
                    );
                }
            }
        }
    }
    if let Some(gc) = g_idx {
        for i in 0..n {
            let gam = b.g_gamma[i];
            if gam > 0.0 {
                add_d(&mut diag, &mut diag_abs, &mut diag_cnt, gc, gam);
                let gi = arr_to_vec3(b.g_cam[i]);
                if let Some(rbi) = r_base(i) {
                    push_outer3(
                        &mut diag,
                        &mut diag_abs,
                        &mut diag_cnt,
                        &mut trips,
                        rbi,
                        &gi,
                        gam,
                    );
                    push_tr(
                        &mut diag,
                        &mut diag_abs,
                        &mut diag_cnt,
                        &mut trips,
                        Some(gc),
                        Some(rbi),
                        &gi,
                        -gam,
                    );
                } else if !include_r0 && i == 0 {
                    for c0 in 0..3 {
                        add_b(&mut b0, &mut b0_abs, &mut b0_cnt, gc, c0, -gam * gi[c0]);
                    }
                }
            }
        }
    }
    AssembledIndepMatrix {
        dim,
        diag,
        diag_abs,
        diag_cnt,
        trips,
        b0,
        b0_abs,
        b0_cnt,
    }
}

pub(crate) struct IndepPolarEncl {
    pub delta_feas: f64,
    pub r_dist_ub: Vec<f64>,
    pub eta_g_ub: f64,
}

/// Independent directed-rounding polar-factor feasibility defect & per-node radii.
pub(crate) fn independent_polar_enclosure(b: &WireCertBaBundle) -> Option<IndepPolarEncl> {
    use crate::cert_audit_ldlt::{
        IndIv, dn_add, dn_sqrt, dn_sub, ind_valid_coord, up_add, up_div, up_mul, up_sqrt, up_sub,
    };
    if b.r_hat.len() < b.n {
        return None;
    }
    let mut sq_ub = 0.0_f64;
    let mut r_dist_ub = Vec::with_capacity(b.n);
    for r_arr in b.r_hat.iter().take(b.n) {
        let r = arr_to_mat3(*r_arr);
        if !r.iter().all(|&v| ind_valid_coord(v)) {
            return None;
        }
        let iv = |i: usize, j: usize| IndIv(r[(i, j)], r[(i, j)]);
        let det_lo = iv(0, 0)
            .mul(iv(1, 1).mul(iv(2, 2)).sub(iv(1, 2).mul(iv(2, 1))))
            .sub(iv(0, 1).mul(iv(1, 0).mul(iv(2, 2)).sub(iv(1, 2).mul(iv(2, 0)))))
            .add(iv(0, 2).mul(iv(1, 0).mul(iv(2, 1)).sub(iv(1, 1).mul(iv(2, 0)))))
            .0;
        if det_lo <= 0.5 {
            return None;
        }
        let mut e2 = 0.0_f64;
        for a in 0..3 {
            for c in 0..3 {
                let mut d = IndIv(0.0, 0.0);
                for k in 0..3 {
                    d = d.add(iv(k, a).mul(iv(k, c)));
                }
                if a == c {
                    d = d.sub(IndIv(1.0, 1.0));
                }
                let ab = d.0.abs().max(d.1.abs());
                e2 = up_add(e2, up_mul(ab, ab));
            }
        }
        let eta = up_sqrt(e2);
        if !eta.is_finite() || eta >= 0.5 {
            return None;
        }
        let denom = dn_add(1.0, dn_sqrt(dn_sub(1.0, eta)));
        let dist = up_div(eta, denom);
        r_dist_ub.push(dist);
        sq_ub = up_add(sq_ub, up_mul(dist, dist));
    }
    let mut eta_g_ub = 0.0_f64;
    if b.has_gravity {
        let y = arr_to_vec3(b.y_grav);
        if !y.iter().all(|&v| ind_valid_coord(v)) {
            return None;
        }
        let n2 = IndIv(y.x, y.x)
            .mul(IndIv(y.x, y.x))
            .add(IndIv(y.y, y.y).mul(IndIv(y.y, y.y)))
            .add(IndIv(y.z, y.z).mul(IndIv(y.z, y.z)));
        if n2.0 <= 0.5 || !n2.1.is_finite() {
            return None;
        }
        let (nl, nh) = (dn_sqrt(n2.0), up_sqrt(n2.1));
        let dh = if nh >= 1.0 { up_sub(nh, 1.0) } else { up_sub(1.0, nh) };
        let dl = if nl >= 1.0 { up_sub(nl, 1.0) } else { up_sub(1.0, nl) };
        eta_g_ub = dh.max(dl);
        sq_ub = up_add(sq_ub, up_mul(eta_g_ub, eta_g_ub));
    }
    let df = up_sqrt(sq_ub);
    df.is_finite().then_some(IndepPolarEncl {
        delta_feas: df,
        r_dist_ub,
        eta_g_ub,
    })
}

/// Validates that a Schur-eliminated camera-pair 7x7 block
/// `P_ik = [[c_ik, -p_i^T, q_k^T], [-p_i, H_ii, -S_ik], [q_k, -S_ik^T, H_kk]]`
/// has symmetric `H_ii`/`H_kk`, strictly non-negative diagonals, valid 2x2 Cauchy-Schwarz minors,
/// and satisfies Rump (2006) Thm. 2.3 verified Cholesky on `P_ik + tau_k I_7`
/// non-empty, preserving unconditional soundness `dual_indep <= g*` even under `P_ik >= -tau_k I`).
#[allow(clippy::float_cmp)]
pub(crate) fn validate_ba_pair_psd_7x7(bp: &crate::cert_audit::WireBaPair) -> Result<f64, String> {
    use crate::cert_audit_ldlt::{
        IND_MAX_CHOL_FACTOR, IND_MIN_CHOL_FACTOR, dn_mul, dn_sub, up_div, up_gamma, up_mul,
        up_sqrt,
    };
    let mut scale = bp.c_ik.abs();
    for r in 0..3 {
        scale = scale.max(bp.p_i[r].abs()).max(bp.q_k[r].abs());
        for c in 0..3 {
            scale = scale
                .max(bp.h_ii[r][c].abs())
                .max(bp.h_kk[r][c].abs())
                .max(bp.s_ik[r][c].abs());
        }
    }
    for r in 0..3 {
        for c in (r + 1)..3 {
            if bp.h_ii[r][c] != bp.h_ii[c][r] {
                return Err("ba_pair h_ii is asymmetric".to_string());
            }
            if bp.h_kk[r][c] != bp.h_kk[c][r] {
                return Err("ba_pair h_kk is asymmetric".to_string());
            }
        }
    }
    let mut a = [[0.0_f64; 7]; 7];
    a[0][0] = bp.c_ik;
    for r in 0..3 {
        a[0][1 + r] = -bp.p_i[r];
        a[1 + r][0] = -bp.p_i[r];
        a[0][4 + r] = bp.q_k[r];
        a[4 + r][0] = bp.q_k[r];
        for c in 0..3 {
            a[1 + r][1 + c] = 0.5 * (bp.h_ii[r][c] + bp.h_ii[c][r]);
            a[4 + r][4 + c] = 0.5 * (bp.h_kk[r][c] + bp.h_kk[c][r]);
            a[1 + r][4 + c] = -bp.s_ik[r][c];
            a[4 + c][1 + r] = -bp.s_ik[r][c];
        }
    }
    // Necessary PSD conditions on unshifted P_ik: strictly non-negative diagonals and 2x2 minors
    // (immediately rejects H_ii = diag(-1e-12, 0, 0) and any zero-diagonal nonzero off-diagonal).
    for (r, row) in a.iter().enumerate() {
        if !row[r].is_finite() || row[r] < 0.0 {
            return Err(format!(
                "ba_pair 7x7 negative diagonal a[{r}][{r}]={:.3e}",
                row[r]
            ));
        }
    }
    let cs_tol = up_mul(1.0e-12, up_mul(scale, scale));
    for r in 0..7 {
        for c in (r + 1)..7 {
            let off = a[r][c].abs();
            if (a[r][r] == 0.0 || a[c][c] == 0.0) && off > 0.0 {
                return Err(format!(
                    "ba_pair 7x7 zero diagonal with nonzero off-diagonal a[{r}][{c}]={:.3e}",
                    a[r][c]
                ));
            }
            if dn_mul(off, off) > up_add(up_mul(a[r][r], a[c][c]), cs_tol) {
                return Err(format!(
                    "ba_pair 7x7 violates 2x2 Cauchy-Schwarz at ({r},{c})"
                ));
            }
        }
    }
    let mut frob_sq_ub = 0.0_f64;
    let mut tr_ub = 0.0_f64;
    let mut max_d = 1.0_f64;
    for (r, row) in a.iter().enumerate() {
        tr_ub = up_add(tr_ub, row[r].abs());
        max_d = max_d.max(row[r].abs());
        for &v in row {
            frob_sq_ub = up_add(frob_sq_ub, up_mul(v.abs(), v.abs()));
        }
    }
    let frob_ub = up_sqrt(frob_sq_ub);
    let tau_k = up_mul(1.0e-11, up_add(frob_ub, bp.c_ik)).max(1.0e-15);
    let g7 = up_gamma(16);
    let tr_shifted = up_add(tr_ub, up_mul(7.0, tau_k));
    let alpha7 = up_add(
        up_mul(up_div(g7, dn_sub(1.0, g7)), tr_shifted),
        up_mul(4.0 * 0.5 * f64::EPSILON, up_add(max_d, tau_k)),
    );
    let eff_shift = dn_sub(tau_k, alpha7);
    if !eff_shift.is_finite() || eff_shift <= 0.0 {
        return Err("ba_pair 7x7 Rump margin exceeds tau_k".to_string());
    }
    for (idx, row) in a.iter_mut().enumerate() {
        row[idx] = dn_sub(up_add(row[idx], tau_k), alpha7);
    }
    // Rump-verified dense 7x7 Cholesky proving P_ik + tau_k * I_7 > 0 in exact R:
    let mut l = [[0.0_f64; 7]; 7];
    for i in 0..7 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for (&lik, &ljk) in l[i].iter().zip(l[j].iter()).take(j) {
                sum -= lik * ljk;
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(format!(
                        "ba_pair 7x7 block violates Rump-verified PSD at pivot {i} (val={sum:.3e})"
                    ));
                }
                let l_ii = sum.sqrt();
                if !l_ii.is_finite()
                    || !(IND_MIN_CHOL_FACTOR..=IND_MAX_CHOL_FACTOR).contains(&l_ii)
                {
                    return Err("ba_pair 7x7 Cholesky diagonal factor out of normal range".to_string());
                }
                l[i][j] = l_ii;
            } else {
                let l_ij = sum / l[j][j];
                if sum != 0.0
                    && (!l_ij.is_finite()
                        || !(IND_MIN_CHOL_FACTOR..=IND_MAX_CHOL_FACTOR).contains(&l_ij.abs()))
                {
                    return Err("ba_pair 7x7 Cholesky off-diagonal factor out of normal range".to_string());
                }
                l[i][j] = l_ij;
            }
        }
    }
    Ok(tau_k)
}

/// Strict standalone schema, complete H1 normal-range, exact power-of-two `w_scale`, and 7x7 PSD validation.
#[allow(clippy::float_cmp)]
pub(crate) fn validate_bundle_schema(b: &WireCertBaBundle) -> Result<(), String> {
    let n = b.n;
    if !(2..=2048).contains(&n) || b.edges.len() > 4096 || b.ba_pairs.len() > 16_384 {
        return Err(format!(
            "capacity exceeded: n={n} (2..=2048), edges={} (<=4096), ba_pairs={} (<=16384)",
            b.edges.len(),
            b.ba_pairs.len()
        ));
    }
    if !matches!(
        b.solver_cert_gate_kind.as_str(),
        "uncertified" | "relative_5pct" | "absolute_zero_residual"
    ) {
        return Err(format!("invalid solver_cert_gate_kind '{}'", b.solver_cert_gate_kind));
    }
    if !b.w_scale.is_finite()
        || !(1.0..=IND_MAX_NORMAL_W).contains(&b.w_scale)
        || (b.w_scale.to_bits() & ((1_u64 << 52) - 1)) != 0
    {
        return Err(format!("w_scale={} not exact 2^p in [1, 1e40]", b.w_scale));
    }
    if !b.p0_w.iter().all(|&v| ind_valid_coord(v)) || !b.y_grav.iter().all(|&v| ind_valid_coord(v)) {
        return Err("p0_w or y_grav outside checked normal range".to_string());
    }
    if b.r_hat.len() != n || b.t_hat.len() != n || b.lambda_r.len() != n {
        return Err("array length mismatch".to_string());
    }
    if b.t_hat[0] != [0.0, 0.0, 0.0] {
        return Err(format!("anchor translation t_hat[0]={:?} != [0,0,0]", b.t_hat[0]));
    }
    let valid_nn_or_sent = |v: f64| ind_valid_nonneg_weight(v) || v == 1.0e300;
    if !ind_valid_nonneg_weight(b.shift_eps)
        || !ind_valid_nonneg_weight(b.schur_assembly_err)
        || !ind_valid_nonneg_weight(b.grounded_mu_lb)
        || !ind_valid_coord(b.lambda_g)
        || !ind_valid_nonneg_weight(b.rump_alpha)
        || !ind_valid_nonneg_weight(b.mat_assembly_err)
        || !ind_valid_nonneg_weight(b.b_frob_ub)
        || !ind_valid_nonneg_weight(b.solver_free_grad_frob)
        || !valid_nn_or_sent(b.delta_feas)
        || !valid_nn_or_sent(b.delta_h)
        || !valid_nn_or_sent(b.solver_gap_bound)
        || !valid_nn_or_sent(b.solver_gap_iso_bound)
        || !valid_nn_or_sent(b.solver_relative_gap)
        || !valid_nn_or_sent(b.solver_kkt_residual)
        || !ind_valid_coord(b.solver_primal_cost)
        || !ind_valid_coord(b.solver_primal_cost_lo)
        || !(ind_valid_coord(b.solver_primal_cost_hi) || b.solver_primal_cost_hi == 1.0e300)
        || !ind_valid_coord(b.solver_dual_lower_bound)
    {
        return Err("scalar or auxiliary parameters outside checked H1 normal range".to_string());
    }
    if b.g_cam.iter().any(|g| !g.iter().all(|v| v.is_finite()))
        || b.g_gamma.iter().any(|v| !v.is_finite())
    {
        return Err("non-finite gravity entry".to_string());
    }
    let lam_sym = |l: &[[f64; 3]; 3]| l[0][1] == l[1][0] && l[0][2] == l[2][0] && l[1][2] == l[2][1];
    if b.r_hat.iter().any(|r| !r.iter().flatten().all(|&v| ind_valid_coord(v)))
        || b.t_hat.iter().any(|t| !t.iter().all(|&v| ind_valid_coord(v)))
        || b.lambda_r.iter().any(|l| !l.iter().flatten().all(|&v| ind_valid_coord(v)) || !lam_sym(l))
    {
        return Err("solution or multiplier entry outside normal range or asymmetric lambda_r".to_string());
    }
    let valid_raw_w = |w: f64| w == 0.0 || ind_valid_nonneg_weight(w * b.w_scale);
    if b.has_gravity {
        if b.g_cam.len() != n || b.g_gamma.len() != n || !b.y_grav.iter().all(|&v| ind_valid_coord(v)) {
            return Err("gravity schema or y_grav invalid".to_string());
        }
        for i in 0..n {
            if !ind_valid_nonneg_weight(b.g_gamma[i]) || !valid_raw_w(b.g_gamma[i])
                || !b.g_cam[i].iter().all(|&v| ind_valid_coord(v))
            {
                return Err(format!("gravity factor[{i}] outside normal range"));
            }
        }
    }
    for (idx, e) in b.edges.iter().enumerate() {
        let (i, j) = (usize::from(e.i), usize::from(e.j));
        if i >= n || j >= n || i == j
            || !ind_valid_nonneg_weight(e.kappa) || !valid_raw_w(e.kappa)
            || !ind_valid_nonneg_weight(e.tau) || !valid_raw_w(e.tau)
            || !e.trans.iter().all(|&v| ind_valid_coord(v))
            || !e.rot.iter().flatten().all(|&v| ind_valid_coord(v))
        {
            return Err(format!("edge[{idx}] invalid or outside normal range"));
        }
    }
    for (idx, bp) in b.ba_pairs.iter().enumerate() {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        if i >= n || k >= n || i == k || bp.c_ik <= 0.0
            || !ind_valid_nonneg_weight(bp.c_ik) || !valid_raw_w(bp.c_ik)
            || !bp.p_i.iter().all(|&v| ind_valid_coord(v))
            || !bp.q_k.iter().all(|&v| ind_valid_coord(v))
            || !bp.s_ik.iter().flatten().all(|&v| ind_valid_coord(v))
            || !bp.h_ii.iter().flatten().all(|&v| ind_valid_coord(v))
            || !bp.h_kk.iter().flatten().all(|&v| ind_valid_coord(v))
        {
            return Err(format!("ba_pair[{idx}] invalid or outside normal range"));
        }
        validate_ba_pair_psd_7x7(bp).map(|_| ()).map_err(|m| format!("ba_pair[{idx}]: {m}"))?;
    }
    Ok(())
}
