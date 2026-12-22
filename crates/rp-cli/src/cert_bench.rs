//! Quantitative static-arena 5-way certifier comparison on real & synthetic CertBA-SE3 bundles.

use std::path::{Path, PathBuf};
use std::time::Instant;

use nalgebra::{Matrix3, Vector3};
use rp_domain::Pose3;
use rp_vision::fp_verify::{
    ABS_ZERO_GAP_PER_WEIGHT, ABS_ZERO_PRIMAL_PER_WEIGHT, AnisoGapInputs, REL_GATE_5PCT_MAX,
    ShiftedQuadGapInputs, add_up, compute_anisotropic_gap_bounds_up,
    compute_polar_feasibility_with_radii, compute_shifted_quad_gap_bound_up, div_up,
    eval_primal_interval_enclosure, gamma_up, mul_down, mul_up, sqrt_up, total_graph_weight_lb,
};
use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
use rp_vision::{CertBaSe3Certifier, CertGateKind, DualProofKind};
use serde::Serialize;

use crate::cert_audit::{WireCertBaBundle, arr_to_mat3};

#[derive(Debug, Serialize)]
#[allow(clippy::struct_excessive_bools)]
struct CertifierComparisonRow {
    sequence: String,
    n: usize,
    dim_grounded: usize,
    ba_pairs: usize,
    primal_cost: f64,
    primal_cost_lo: f64,
    kkt_rms: f64,
    // Variant A: CertBA-SE3 Anisotropic Zero-Shift (Static Arena SparseRealSe3Ldlt, 0 B hot-path)
    aniso_certified: bool,
    aniso_asm_sym_ms: f64,
    aniso_numeric_factor_ms: f64,
    aniso_factor_ms: f64,
    aniso_solve_bounds_ms: f64,
    aniso_total_ms: f64,
    aniso_nnz_l: usize,
    aniso_nnz_l_incl_diag: usize,
    aniso_mu_lb: f64,
    aniso_rel_gap: f64,
    // Variant B1: Fixed-mu Scalar Isotropic (Static Arena, OWN direct matvec, zero solves)
    iso_fixed_certified: bool,
    iso_fixed_ms: f64,
    iso_fixed_rel_gap: f64,
    // Variant B2: Adaptive-mu Scalar Isotropic (Static Arena Rump-verified spectral bisection)
    iso_adapt_certified: bool,
    iso_adapt_ms: f64,
    iso_adapt_factors: usize,
    iso_adapt_mu_lb: f64,
    iso_adapt_rel_gap: f64,
    // Variant C: Rotation/Gravity-Shifted eps*P_{R,g} (Static Arena, fixed B4 outward quad bound)
    shifted_certified: bool,
    shifted_ms: f64,
    shifted_nnz_l: usize,
    shifted_eps: f64,
    shifted_rel_gap: f64,
    // Variant D: Pose-Only CertSE3 (ba_pairs stripped; IDENTICAL <= 5% gate enforced!)
    pose_only_certified: bool,
    pose_only_opt_and_cert_ms: f64,
    pose_only_nnz_l: usize,
    pose_only_rel_gap: f64,
    aniso_vs_iso_fixed_tightening_x: f64,
    aniso_vs_iso_adapt_tightening_x: f64,
}

#[derive(Debug, Serialize)]
struct CertifierComparisonReport {
    version: String,
    static_arena_bytes: usize,
    graphs_benchmarked: usize,
    aniso_certified_count: usize,
    iso_fixed_certified_count: usize,
    iso_adapt_certified_count: usize,
    shifted_certified_count: usize,
    pose_only_certified_count: usize,
    rows: Vec<CertifierComparisonRow>,
}

fn median3(mut a: [f64; 3]) -> f64 {
    a.sort_by(f64::total_cmp);
    a[1]
}

/// Benchmarks 5 certifier formulations head-to-head on ALL exported flight bundles using the
/// ACTUAL static-arena `SparseRealSe3Ldlt` (`0 B` per-bundle factorization alloc), independent
/// timers, fixed B4 shifted quadratic bound, adaptive-`mu` spectral bisection, and identical 5% gate.
pub(crate) fn run_bench_certifiers(
    bundle_paths: &[PathBuf],
    out_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut ldlt = SparseRealSe3Ldlt::new();
    let arena_bytes = ldlt.static_arena_bytes();
    let mut x_col = vec![0.0_f64; rp_vision::se3_ldlt::MAX_SE3_DIM];
    let mut h_col = vec![0.0_f64; rp_vision::se3_ldlt::MAX_SE3_DIM];
    let mut r_dist_ub = vec![0.0_f64; rp_vision::MAX_PG_NODES];
    let mut pose_only_cert = CertBaSe3Certifier::new();
    let mut rows = Vec::with_capacity(bundle_paths.len());

    for path in bundle_paths {
        let raw = std::fs::read_to_string(path)?;
        let b: WireCertBaBundle = serde_json::from_str(&raw)?;
        let n = b.n;
        let m = b.edges.len();
        let dim_g = if b.has_gravity { 4 * n - 3 } else { 4 * n - 4 };
        let dim_full = if b.has_gravity { 4 * n } else { 4 * n - 1 };

        let e_from: Vec<u16> = b.edges.iter().map(|e| e.i).collect();
        let e_to: Vec<u16> = b.edges.iter().map(|e| e.j).collect();
        let e_rot: Vec<Matrix3<f64>> = b.edges.iter().map(|e| arr_to_mat3(e.rot)).collect();
        let e_trans: Vec<Vector3<f64>> = b
            .edges
            .iter()
            .map(|e| Vector3::new(e.trans[0], e.trans[1], e.trans[2]))
            .collect();
        let e_kappa: Vec<f64> = b.edges.iter().map(|e| e.kappa).collect();
        let e_tau: Vec<f64> = b.edges.iter().map(|e| e.tau).collect();
        let ba_pairs: Vec<rp_vision::se3_ldlt::BaPairFactor> = b
            .ba_pairs
            .iter()
            .map(|p| rp_vision::se3_ldlt::BaPairFactor {
                i: p.i,
                k: p.k,
                c_ik: p.c_ik,
                p_i: Vector3::new(p.p_i[0], p.p_i[1], p.p_i[2]),
                q_k: Vector3::new(p.q_k[0], p.q_k[1], p.q_k[2]),
                s_ik: arr_to_mat3(p.s_ik),
                h_ii: arr_to_mat3(p.h_ii),
                h_kk: arr_to_mat3(p.h_kk),
            })
            .collect();
        let g_cam: Vec<Vector3<f64>> = b
            .g_cam
            .iter()
            .map(|g| Vector3::new(g[0], g[1], g[2]))
            .collect();
        let r_hat: Vec<Matrix3<f64>> = b.r_hat.iter().map(|r| arr_to_mat3(*r)).collect();
        let t_hat: Vec<Vector3<f64>> = b
            .t_hat
            .iter()
            .map(|t| Vector3::new(t[0], t[1], t[2]))
            .collect();
        let y_grav = Vector3::new(b.y_grav[0], b.y_grav[1], b.y_grav[2]);
        let lam_r: Vec<Matrix3<f64>> = b.lambda_r.iter().map(|l| arr_to_mat3(*l)).collect();

        let polar_opt = compute_polar_feasibility_with_radii(
            &r_hat,
            n,
            b.has_gravity,
            y_grav,
            Some(&mut r_dist_ub),
        );
        let (delta_feas, eta_g_ub) = polar_opt.unwrap_or((f64::INFINITY, f64::INFINITY));
        let mut z_sq_ub = (3 * n + usize::from(b.has_gravity)) as f64;
        for ti in t_hat.iter().skip(1).take(n - 1) {
            let n2 = add_up(
                add_up(mul_up(ti.x, ti.x), mul_up(ti.y, ti.y)),
                mul_up(ti.z, ti.z),
            );
            z_sq_ub = add_up(z_sq_ub, n2);
        }
        let z_feas_ub = sqrt_up(z_sq_ub);
        let primal_iv = if delta_feas.is_finite() {
            eval_primal_interval_enclosure(
                n,
                m,
                b.has_gravity,
                b.w_scale,
                &e_from,
                &e_to,
                &e_rot,
                &e_trans,
                &e_kappa,
                &e_tau,
                &ba_pairs,
                &g_cam,
                &b.g_gamma,
                &r_hat,
                &t_hat,
                y_grav,
                &r_dist_ub,
                eta_g_ub,
                b.schur_assembly_err,
                z_sq_ub,
            )
        } else {
            None
        };
        let (p_lo, p_hi) = primal_iv.map_or((0.0, f64::INFINITY), |iv| (iv.lo, iv.hi));
        let w_tot_lb = total_graph_weight_lb(
            n,
            m,
            b.has_gravity,
            b.w_scale,
            &e_kappa,
            &e_tau,
            &ba_pairs,
            &b.g_gamma,
        );
        let kkt_ok = b.solver_kkt_residual <= 1.0e-3;
        let eval_rel_and_cert = |spd: bool, gap_orig: f64| -> (f64, bool) {
            let rel = if !gap_orig.is_finite() || gap_orig >= 1.0e299 || primal_iv.is_none() {
                1.0e300
            } else if p_lo > 0.0 {
                div_up(gap_orig, p_lo)
            } else if p_hi == 0.0 && gap_orig == 0.0 {
                0.0
            } else {
                1.0e300
            };
            let cert_rel = p_lo > 0.0 && rel <= REL_GATE_5PCT_MAX;
            let cert_zero = b.allow_abs_zero_gate
                && w_tot_lb > 0.0
                && p_lo >= 0.0
                && p_hi <= mul_down(ABS_ZERO_PRIMAL_PER_WEIGHT, w_tot_lb)
                && gap_orig <= mul_down(ABS_ZERO_GAP_PER_WEIGHT, w_tot_lb);
            let ok = spd && kkt_ok && delta_feas.is_finite() && (cert_rel || cert_zero);
            (rel, ok)
        };

        // Variant A: Anisotropic Zero-Shift (Static Arena SparseRealSe3Ldlt, median of 3 runs)
        let mut a_asm_t = [0.0_f64; 3];
        let mut a_num_t = [0.0_f64; 3];
        let mut a_fac_t = [0.0_f64; 3];
        let mut a_slv_t = [0.0_f64; 3];
        let mut a_spd = false;
        let mut a_nnz = 0_usize;
        let mut a_mu = 0.0_f64;
        let mut a_gap = 1.0e300_f64;
        #[allow(clippy::needless_range_loop)]
        for rep in 0..3 {
            let tf0 = Instant::now();
            let mut found_mu = 0.0_f64;
            let mut rep_asm_ms = 0.0_f64;
            let mut rep_num_ms = 0.0_f64;
            let mut proof = DualProofKind::Uncertified {
                dim: dim_g,
                required_nnz: 0,
            };
            for &mu_try in &[1.0e-8_f64, 1.0e-9_f64] {
                let ta0 = Instant::now();
                let prep = ldlt.prepare_se3_with_ba_symbolic(
                    n,
                    m,
                    b.has_gravity,
                    &e_from,
                    &e_to,
                    &e_rot,
                    &e_trans,
                    &e_kappa,
                    &e_tau,
                    &ba_pairs,
                    &g_cam,
                    &b.g_gamma,
                    &lam_r,
                    b.lambda_g,
                    0.0,
                    b.schur_assembly_err,
                    mu_try,
                    false,
                );
                rep_asm_ms += ta0.elapsed().as_secs_f64() * 1000.0;
                let res = match prep {
                    Ok(p) => {
                        let tn0 = Instant::now();
                        let r = ldlt.factorize_prepared_numeric(p, None);
                        rep_num_ms += tn0.elapsed().as_secs_f64() * 1000.0;
                        r
                    }
                    Err(r) => r,
                };
                proof = res;
                if matches!(res, DualProofKind::ExactSparseLdlt { .. }) {
                    found_mu = mu_try;
                    break;
                }
            }
            a_asm_t[rep] = rep_asm_ms;
            a_num_t[rep] = rep_num_ms;
            a_fac_t[rep] = tf0.elapsed().as_secs_f64() * 1000.0;

            let ts0 = Instant::now();
            if let DualProofKind::ExactSparseLdlt { nnz_l, .. } = proof {
                a_spd = true;
                a_nnz = nnz_l;
                a_mu = found_mu;
                let (mut ht_rt, mut r_sq, mut u_sq, mut h_sq, mut h_abs_sq, mut bu_sq, mut rsub_sq) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for c in 0..3 {
                    for i in 1..n {
                        let base = 4 * (i - 1);
                        x_col[base] = t_hat[i][c];
                        x_col[base + 1] = r_hat[i][(c, 0)];
                        x_col[base + 2] = r_hat[i][(c, 1)];
                        x_col[base + 3] = r_hat[i][(c, 2)];
                    }
                    if b.has_gravity {
                        x_col[4 * n - 4] = y_grav[c];
                    }
                    let y0 = [r_hat[0][(c, 0)], r_hat[0][(c, 1)], r_hat[0][(c, 2)]];
                    let cm = ldlt.eval_direct_h_and_solve_chol(
                        &x_col[..dim_g],
                        y0,
                        &mut h_col[..dim_g],
                    );
                    ht_rt = add_up(ht_rt, cm.ht_plus_rt_up);
                    r_sq = add_up(r_sq, cm.r_sq_ub);
                    u_sq = add_up(u_sq, cm.u_sq_ub);
                    h_sq = add_up(h_sq, cm.h_sq_ub);
                    h_abs_sq = add_up(h_abs_sq, cm.h_abs_mv_sq_ub);
                    bu_sq = add_up(bu_sq, cm.bf_abs_u_sq_ub);
                    rsub_sq = add_up(rsub_sq, cm.r_sub_err_sq_ub);
                }
                let bnd = compute_anisotropic_gap_bounds_up(&AnisoGapInputs {
                    r_max: ldlt.last_r_max(),
                    mu_lb: found_mu,
                    delta_asm: ldlt.last_assembly_err(),
                    delta_feas,
                    b_frob_ub: ldlt.last_b_frob_ub(),
                    z_feas_frob_ub: z_feas_ub,
                    h_frob_ub: sqrt_up(h_sq),
                    h_abs_mv_frob_ub: sqrt_up(h_abs_sq),
                    u_frob_ub: sqrt_up(u_sq),
                    r_frob_ub: sqrt_up(r_sq),
                    r_sub_err_ub: sqrt_up(rsub_sq),
                    bf_abs_u_frob_ub: sqrt_up(bu_sq),
                    ht_plus_rt_up: ht_rt,
                });
                let g_norm = bnd.gap_aniso_norm.min(bnd.gap_iso_norm);
                a_gap = if g_norm.is_finite() {
                    mul_up(g_norm, b.w_scale)
                } else {
                    1.0e300
                };
            }
            a_slv_t[rep] = ts0.elapsed().as_secs_f64() * 1000.0;
        }
        let aniso_asm_sym_ms = median3(a_asm_t);
        let aniso_numeric_factor_ms = median3(a_num_t);
        let aniso_factor_ms = median3(a_fac_t);
        let aniso_solve_bounds_ms = median3(a_slv_t);
        let aniso_total_ms = aniso_factor_ms + aniso_solve_bounds_ms;
        let (aniso_rel, aniso_cert) = eval_rel_and_cert(a_spd, a_gap);

        // Variant B1: Fixed-mu Scalar Isotropic (Static Arena, OWN direct matvec, ZERO borrowed solves!)
        let mut b1_t = [0.0_f64; 3];
        let mut b1_spd = false;
        let mut b1_gap = 1.0e300_f64;
        let mut h_tot_cached = f64::INFINITY;
        #[allow(clippy::needless_range_loop)]
        for rep in 0..3 {
            let tb0 = Instant::now();
            let mut found_mu = 0.0_f64;
            for &mu_try in &[1.0e-8_f64, 1.0e-9_f64] {
                let res = ldlt.factor_se3_with_ba_rigorous(
                    n,
                    m,
                    b.has_gravity,
                    &e_from,
                    &e_to,
                    &e_rot,
                    &e_trans,
                    &e_kappa,
                    &e_tau,
                    &ba_pairs,
                    &g_cam,
                    &b.g_gamma,
                    &lam_r,
                    b.lambda_g,
                    0.0,
                    b.schur_assembly_err,
                    mu_try,
                    false,
                    None,
                );
                if matches!(res, DualProofKind::ExactSparseLdlt { .. }) {
                    found_mu = mu_try;
                    break;
                }
            }
            if found_mu > 0.0 && delta_feas.is_finite() {
                b1_spd = true;
                let (mut h_sq, mut h_abs_sq) = (0.0_f64, 0.0_f64);
                for c in 0..3 {
                    for i in 1..n {
                        let base = 4 * (i - 1);
                        x_col[base] = t_hat[i][c];
                        x_col[base + 1] = r_hat[i][(c, 0)];
                        x_col[base + 2] = r_hat[i][(c, 1)];
                        x_col[base + 3] = r_hat[i][(c, 2)];
                    }
                    if b.has_gravity {
                        x_col[4 * n - 4] = y_grav[c];
                    }
                    let y0 = [r_hat[0][(c, 0)], r_hat[0][(c, 1)], r_hat[0][(c, 2)]];
                    let (hs, has) =
                        ldlt.eval_direct_h_only(&x_col[..dim_g], y0, &mut h_col[..dim_g]);
                    h_sq = add_up(h_sq, hs);
                    h_abs_sq = add_up(h_abs_sq, has);
                }
                let gr = gamma_up(ldlt.last_r_max() + 4);
                let delta_h = add_up(
                    add_up(
                        mul_up(gr, sqrt_up(h_abs_sq)),
                        mul_up(ldlt.last_assembly_err(), z_feas_ub),
                    ),
                    mul_up(ldlt.last_b_frob_ub(), delta_feas),
                );
                let h_tot = add_up(sqrt_up(h_sq), delta_h);
                h_tot_cached = h_tot;
                let g_iso_norm = div_up(mul_up(h_tot, h_tot), found_mu);
                b1_gap = if g_iso_norm.is_finite() {
                    mul_up(g_iso_norm, b.w_scale)
                } else {
                    1.0e300
                };
            }
            b1_t[rep] = tb0.elapsed().as_secs_f64() * 1000.0;
        }
        let iso_fixed_ms = median3(b1_t);
        let (iso_fixed_rel, iso_fixed_cert) = eval_rel_and_cert(b1_spd, b1_gap);

        // Variant B2: Adaptive-mu Scalar Isotropic (Rump-verified spectral floor bisection!)
        let tb2 = Instant::now();
        let mut iso_adapt_factors = 0_usize;
        let mut iso_adapt_mu = 0.0_f64;
        let mut iso_adapt_gap = 1.0e300_f64;
        if b1_spd && h_tot_cached.is_finite() {
            let mut lo = a_mu.max(1.0e-9);
            let mut hi = lo * 10.0;
            // Exponentially bracket lambda_min(M_0) upward
            for _ in 0..14 {
                iso_adapt_factors += 1;
                let res = ldlt.factor_se3_with_ba_rigorous(
                    n,
                    m,
                    b.has_gravity,
                    &e_from,
                    &e_to,
                    &e_rot,
                    &e_trans,
                    &e_kappa,
                    &e_tau,
                    &ba_pairs,
                    &g_cam,
                    &b.g_gamma,
                    &lam_r,
                    b.lambda_g,
                    0.0,
                    b.schur_assembly_err,
                    hi,
                    false,
                    None,
                );
                if matches!(res, DualProofKind::ExactSparseLdlt { .. }) {
                    lo = hi;
                    hi *= 10.0;
                    if hi > 1.0e6 {
                        break;
                    }
                } else {
                    break;
                }
            }
            // Log-space bisection (12 steps -> within ~0.2% of exact Rump-verified spectral floor!)
            for _ in 0..12 {
                let mid = (lo * hi).sqrt();
                if !(mid > lo && mid < hi) {
                    break;
                }
                iso_adapt_factors += 1;
                let res = ldlt.factor_se3_with_ba_rigorous(
                    n,
                    m,
                    b.has_gravity,
                    &e_from,
                    &e_to,
                    &e_rot,
                    &e_trans,
                    &e_kappa,
                    &e_tau,
                    &ba_pairs,
                    &g_cam,
                    &b.g_gamma,
                    &lam_r,
                    b.lambda_g,
                    0.0,
                    b.schur_assembly_err,
                    mid,
                    false,
                    None,
                );
                if matches!(res, DualProofKind::ExactSparseLdlt { .. }) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            iso_adapt_mu = lo;
            let g_adapt_norm = div_up(mul_up(h_tot_cached, h_tot_cached), iso_adapt_mu);
            iso_adapt_gap = if g_adapt_norm.is_finite() {
                mul_up(g_adapt_norm, b.w_scale)
            } else {
                1.0e300
            };
        }
        let iso_adapt_ms = iso_fixed_ms + tb2.elapsed().as_secs_f64() * 1000.0;
        let (iso_adapt_rel, iso_adapt_cert) =
            eval_rel_and_cert(b1_spd && iso_adapt_mu > 0.0, iso_adapt_gap);

        // Variant C: Rotation/Gravity-Shifted eps*P_{R,g} (Static Arena, FIXED B4 outward quad bound!)
        let tc0 = Instant::now();
        let mut sh_ok = false;
        let mut sh_eps = 0.0_f64;
        let mut sh_nnz = 0_usize;
        let mut sh_gap = 1.0e300_f64;
        for &eps in &[1.0e-9_f64, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4] {
            let res = ldlt.factor_se3_with_ba_rigorous(
                n,
                m,
                b.has_gravity,
                &e_from,
                &e_to,
                &e_rot,
                &e_trans,
                &e_kappa,
                &e_tau,
                &ba_pairs,
                &g_cam,
                &b.g_gamma,
                &lam_r,
                b.lambda_g,
                eps,
                b.schur_assembly_err,
                0.0,
                true,
                None,
            );
            if let DualProofKind::ExactSparseLdlt { nnz_l, .. } = res {
                sh_ok = true;
                sh_eps = eps;
                sh_nnz = nnz_l;
                if delta_feas.is_finite() {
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
                        if b.has_gravity {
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
                    let g_sh_norm = compute_shifted_quad_gap_bound_up(&ShiftedQuadGapInputs {
                        r_max: ldlt.last_r_max(),
                        delta_asm: ldlt.last_assembly_err(),
                        delta_feas,
                        m_frob_ub: ldlt.last_b_frob_ub(),
                        z_feas_sq_ub: z_sq_ub,
                        tr_xh_mx_up: tr_up,
                        w_frob_ub: sqrt_up(w_sq),
                        abs_mx_frob_ub: sqrt_up(abs_mx_sq),
                        abs_x_abs_mx_dot_up: abs_dot_up,
                    });
                    sh_gap = if g_sh_norm.is_finite() {
                        mul_up(g_sh_norm, b.w_scale)
                    } else {
                        1.0e300
                    };
                }
                break;
            }
        }
        let shifted_ms = tc0.elapsed().as_secs_f64() * 1000.0;
        let (sh_rel, sh_cert) = eval_rel_and_cert(sh_ok, sh_gap);

        // Variant D: Pose-Only CertBA-SE3 (ba_pairs stripped; EXACT same Theorem 1+2 evaluator & 5% gate!)
        let init_poses: Vec<Pose3> = (0..n)
            .map(|i| {
                Pose3::from_rotation_matrix_and_translation(r_hat[i], t_hat[i])
                    .unwrap_or_else(|_| Pose3::identity())
            })
            .collect();
        let se3_edges: Vec<(usize, usize, Pose3, f64, f64)> = b
            .edges
            .iter()
            .map(|e| {
                let rel = Pose3::from_rotation_matrix_and_translation(
                    arr_to_mat3(e.rot),
                    Vector3::new(e.trans[0], e.trans[1], e.trans[2]),
                )
                .unwrap_or_else(|_| Pose3::identity());
                (
                    usize::from(e.i),
                    usize::from(e.j),
                    rel,
                    e.kappa * b.w_scale,
                    e.tau * b.w_scale,
                )
            })
            .collect();
        let g_vec: Vec<(Vector3<f64>, f64)> = b
            .g_cam
            .iter()
            .zip(b.g_gamma.iter())
            .map(|(g, &gam)| (Vector3::new(g[0], g[1], g[2]), gam * b.w_scale))
            .collect();
        let g_opt = b.has_gravity.then_some(g_vec.as_slice());
        let td0 = Instant::now();
        let out_p = pose_only_cert.certify_synthetic_stereo_ba_rel5(
            &init_poses,
            &se3_edges,
            &[],
            g_opt,
            &mut ldlt,
        );
        let pose_only_ms = td0.elapsed().as_secs_f64() * 1000.0;
        let pose_rel = if out_p.relative_gap.is_finite() {
            out_p.relative_gap
        } else {
            1.0e300
        };
        let pose_cert_5pct = out_p.cert_gate_kind == CertGateKind::Relative5Pct;

        let ratio_fixed = if aniso_rel > 0.0 && iso_fixed_rel < 1.0e299 && aniso_rel < 1.0e299 {
            iso_fixed_rel / aniso_rel
        } else {
            0.0
        };
        let ratio_adapt = if aniso_rel > 0.0 && iso_adapt_rel < 1.0e299 && aniso_rel < 1.0e299 {
            iso_adapt_rel / aniso_rel
        } else {
            0.0
        };
        rows.push(CertifierComparisonRow {
            sequence: b.sequence,
            n,
            dim_grounded: dim_g,
            ba_pairs: b.ba_pairs.len(),
            primal_cost: b.solver_primal_cost,
            primal_cost_lo: p_lo,
            kkt_rms: b.solver_kkt_residual,
            aniso_certified: aniso_cert,
            aniso_asm_sym_ms,
            aniso_numeric_factor_ms,
            aniso_factor_ms,
            aniso_solve_bounds_ms,
            aniso_total_ms,
            aniso_nnz_l: a_nnz,
            aniso_nnz_l_incl_diag: if a_spd { a_nnz + dim_g } else { 0 },
            aniso_mu_lb: a_mu,
            aniso_rel_gap: aniso_rel,
            iso_fixed_certified: iso_fixed_cert,
            iso_fixed_ms,
            iso_fixed_rel_gap: iso_fixed_rel,
            iso_adapt_certified: iso_adapt_cert,
            iso_adapt_ms,
            iso_adapt_factors,
            iso_adapt_mu_lb: iso_adapt_mu,
            iso_adapt_rel_gap: iso_adapt_rel,
            shifted_certified: sh_cert,
            shifted_ms,
            shifted_nnz_l: sh_nnz,
            shifted_eps: sh_eps,
            shifted_rel_gap: sh_rel,
            pose_only_certified: pose_cert_5pct,
            pose_only_opt_and_cert_ms: pose_only_ms,
            pose_only_nnz_l: out_p.ldlt_nnz_l,
            pose_only_rel_gap: pose_rel,
            aniso_vs_iso_fixed_tightening_x: ratio_fixed,
            aniso_vs_iso_adapt_tightening_x: ratio_adapt,
        });
    }
    let report = CertifierComparisonReport {
        version: "CertiVIO v28.0 Static-Arena 5-Way Quantitative Certifier Benchmark (Separated Assembly/Symbolic vs Pure Numeric Factor Timings, Normalized NNZ incl. Diag, Strict 5%-Relative Pose-Only Control)".to_string(),
        static_arena_bytes: arena_bytes,
        graphs_benchmarked: rows.len(),
        aniso_certified_count: rows.iter().filter(|r| r.aniso_certified).count(),
        iso_fixed_certified_count: rows.iter().filter(|r| r.iso_fixed_certified).count(),
        iso_adapt_certified_count: rows.iter().filter(|r| r.iso_adapt_certified).count(),
        shifted_certified_count: rows.iter().filter(|r| r.shifted_certified).count(),
        pose_only_certified_count: rows.iter().filter(|r| r.pose_only_certified).count(),
        rows,
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}
