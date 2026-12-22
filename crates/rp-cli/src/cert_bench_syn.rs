//! Adversarial synthetic certificate suite exporter (for independent 265-bit + interval
//! arithmetic verification) and quantitative 4-way certifier benchmark on real flight bundles.

use std::path::Path;

use nalgebra::{Matrix3, Vector3};
use rp_domain::{Pose3, so3_exp};
use rp_vision::fp_verify::{
    ABS_ZERO_GAP_PER_WEIGHT, ABS_ZERO_PRIMAL_PER_WEIGHT, AnisoGapInputs, REL_GATE_5PCT_MAX,
    ShiftedQuadGapInputs, add_up, compute_anisotropic_gap_bounds_up,
    compute_polar_feasibility_with_radii, compute_shifted_quad_gap_bound_up, div_up,
    eval_primal_interval_enclosure, mul_down, mul_up, sqrt_up, sub_down, total_graph_weight_lb,
};
use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
use rp_vision::{CertBaSe3Certifier, DualProofKind, SyntheticStereoObs};
use serde::Serialize;

use crate::cert_audit::{WireBaEdge, WireCertBaBundle, arr_to_mat3, write_snapshot_bundle};

#[derive(Debug, Serialize)]
struct RawStereoObsWire {
    kf_idx: u16,
    lm_idx: u16,
    z_cam: [f64; 3],
    weight: f64,
}

#[derive(Debug, Serialize)]
struct RawStereoSchurFixture {
    sequence: String,
    n: usize,
    w_scale: f64,
    schur_assembly_err_bound: f64,
    raw_obs: Vec<RawStereoObsWire>,
    bundle_path: String,
}

fn mat3_arr(m: &Matrix3<f64>) -> [[f64; 3]; 3] {
    [
        [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
        [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
        [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
    ]
}

fn eval_fixed_bundle_with_solver(b: &mut WireCertBaBundle) {
    let n = b.n;
    let m = b.edges.len();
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

    // Compute exact primal cost & complete 6-DoF KKT RMS (rotations + free translations, dof=6n-3)
    let mut primal = 0.0_f64;
    let mut grad_y = vec![Matrix3::<f64>::zeros(); n];
    let mut grad_t = vec![Vector3::<f64>::zeros(); n];
    for e in 0..m {
        let (i, j) = (usize::from(e_from[e]), usize::from(e_to[e]));
        if e_kappa[e] > 0.0 {
            let d = r_hat[j] - r_hat[i] * e_rot[e];
            primal += e_kappa[e] * d.norm_squared();
            let rrt = e_rot[e] * e_rot[e].transpose();
            grad_y[i] += (rrt * r_hat[i].transpose() - e_rot[e] * r_hat[j].transpose()) * e_kappa[e];
            grad_y[j] +=
                (r_hat[j].transpose() - e_rot[e].transpose() * r_hat[i].transpose()) * e_kappa[e];
        }
        if e_tau[e] > 0.0 {
            let res = t_hat[j] - t_hat[i] - r_hat[i] * e_trans[e];
            primal += e_tau[e] * res.norm_squared();
            grad_y[i] -= (e_trans[e] * res.transpose()) * e_tau[e];
            grad_t[i] -= res * e_tau[e];
            grad_t[j] += res * e_tau[e];
        }
    }
    for bp in &ba_pairs {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        let dt = t_hat[k] - t_hat[i];
        primal += bp.c_ik * dt.norm_squared()
            + 2.0 * dt.dot(&(r_hat[k] * bp.q_k - r_hat[i] * bp.p_i))
            + (r_hat[i].transpose() * r_hat[i] * bp.h_ii).trace()
            + (r_hat[k].transpose() * r_hat[k] * bp.h_kk).trace()
            - 2.0 * (r_hat[i].transpose() * r_hat[k] * bp.s_ik.transpose()).trace();
        grad_y[i] += bp.h_ii * r_hat[i].transpose()
            - bp.s_ik * r_hat[k].transpose()
            - bp.p_i * dt.transpose();
        grad_y[k] += bp.h_kk * r_hat[k].transpose() - bp.s_ik.transpose() * r_hat[i].transpose()
            + bp.q_k * dt.transpose();
        let gt = dt * bp.c_ik + (r_hat[k] * bp.q_k - r_hat[i] * bp.p_i);
        grad_t[i] -= gt;
        grad_t[k] += gt;
    }
    let mut g_sum = Vector3::<f64>::zeros();
    let mut sum_gamma = 0.0_f64;
    if b.has_gravity {
        for i in 0..n {
            if b.g_gamma[i] > 0.0 {
                let rg = r_hat[i] * g_cam[i];
                let res = rg - y_grav;
                primal += b.g_gamma[i] * res.norm_squared();
                grad_y[i] += (g_cam[i] * res.transpose()) * b.g_gamma[i];
                g_sum += rg * b.g_gamma[i];
                sum_gamma += b.g_gamma[i];
            }
        }
    }
    let mut free_grad_sq = 0.0_f64;
    if b.has_gravity && sum_gamma > 0.0 {
        let g_resid = (sum_gamma - b.lambda_g) * y_grav - g_sum;
        free_grad_sq += g_resid.norm_squared();
    }
    for i in 1..n {
        let dy = grad_y[i] - lam_r[i] * r_hat[i].transpose();
        let gt_sq = grad_t[i].norm_squared();
        free_grad_sq += dy.norm_squared() + gt_sq;
    }
    let mut r_dist_ub = vec![0.0_f64; n];
    let polar_opt =
        compute_polar_feasibility_with_radii(&r_hat, n, b.has_gravity, y_grav, Some(&mut r_dist_ub));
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
    let polar_indep = crate::cert_audit_asm::independent_polar_enclosure(b);
    let (_, kkt_rms) = crate::cert_audit_kkt::compute_independent_kkt_interval(
        b,
        polar_indep.as_ref(),
        b.schur_assembly_err.max(0.0),
        z_sq_ub,
        None,
    );
    let (_, free_grad_frob) = crate::cert_audit_kkt::compute_independent_free_grad_frob_interval(b);
    let _ = (free_grad_sq, grad_y, grad_t, g_sum, sum_gamma);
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
    let (primal_lo, primal_hi) = primal_iv.map_or((0.0, f64::INFINITY), |iv| (iv.lo, iv.hi));

    let mut ldlt = SparseRealSe3Ldlt::new();
    let mut passed_mu = 0.0_f64;
    let mut passed_shift_eps = 0.0_f64;
    let mut gap_aniso_norm = f64::INFINITY;
    let mut gap_iso_norm = f64::INFINITY;
    let mut gap_shift_norm = f64::INFINITY;
    let mut delta_h = f64::INFINITY;
    let mut grounded_ok = false;
    let mut shifted_ok = false;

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
            let dim = if b.has_gravity { 4 * n - 3 } else { 4 * n - 4 };
            let mut x_col = vec![0.0; dim];
            let mut h_col = vec![0.0; dim];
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
                let cm = ldlt.eval_direct_h_and_solve_chol(&x_col, y0, &mut h_col);
                ht_rt = add_up(ht_rt, cm.ht_plus_rt_up);
                r_sq = add_up(r_sq, cm.r_sq_ub);
                u_sq = add_up(u_sq, cm.u_sq_ub);
                h_sq = add_up(h_sq, cm.h_sq_ub);
                h_abs_sq = add_up(h_abs_sq, cm.h_abs_mv_sq_ub);
                bu_sq = add_up(bu_sq, cm.bf_abs_u_sq_ub);
                rsub_sq = add_up(rsub_sq, cm.r_sub_err_sq_ub);
            }
            let bounds = compute_anisotropic_gap_bounds_up(&AnisoGapInputs {
                r_max: ldlt.last_r_max(),
                mu_lb: mu_try,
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
            passed_mu = mu_try;
            grounded_ok = true;
            delta_h = bounds.delta_h;
            gap_aniso_norm = bounds.gap_aniso_norm;
            gap_iso_norm = bounds.gap_iso_norm;
            break;
        }
    }
    let mut final_rump_alpha = ldlt.last_rump_alpha();
    let mut final_mat_asm = ldlt.last_mat_asm_err();
    let mut final_b_frob = ldlt.last_b_frob_ub();
    let mut final_r_max = ldlt.last_r_max();
    if !grounded_ok {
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
            if matches!(res, DualProofKind::ExactSparseLdlt { .. }) {
                let dim_full = if b.has_gravity { 4 * n } else { 4 * n - 1 };
                let mut x_col = vec![0.0; dim_full];
                let mut h_col = vec![0.0; dim_full];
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
                    let qm = ldlt.eval_shifted_quad_col(&x_col, &mut h_col);
                    tr_up = add_up(tr_up, qm.tr_xh_mx_up);
                    w_sq = add_up(w_sq, qm.w_sq_ub);
                    abs_mx_sq = add_up(abs_mx_sq, qm.abs_mx_sq_ub);
                    abs_dot_up = add_up(abs_dot_up, qm.abs_x_abs_mx_dot_up);
                }
                gap_shift_norm = compute_shifted_quad_gap_bound_up(&ShiftedQuadGapInputs {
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
                passed_shift_eps = eps;
                shifted_ok = true;
                final_rump_alpha = ldlt.last_rump_alpha();
                final_mat_asm = ldlt.last_mat_asm_err();
                final_b_frob = ldlt.last_b_frob_ub();
                final_r_max = ldlt.last_r_max();
                break;
            }
        }
    }
    let primal_orig = primal * b.w_scale;
    let gap_aniso = if grounded_ok && gap_aniso_norm.is_finite() {
        mul_up(gap_aniso_norm, b.w_scale)
    } else {
        1.0e300
    };
    let gap_iso = if grounded_ok && gap_iso_norm.is_finite() {
        mul_up(gap_iso_norm, b.w_scale)
    } else {
        1.0e300
    };
    let gap_shift = if shifted_ok && gap_shift_norm.is_finite() {
        mul_up(gap_shift_norm, b.w_scale)
    } else {
        1.0e300
    };
    let gap_bound = gap_aniso.min(gap_iso).min(gap_shift);
    let (rel_gap, rel_gap_defined) = if gap_bound >= 1.0e299 || primal_iv.is_none() {
        (1.0e300, false)
    } else if primal_lo > 0.0 {
        (div_up(gap_bound, primal_lo), true)
    } else if primal_hi == 0.0 && gap_bound == 0.0 {
        (0.0, true)
    } else {
        (0.0, false)
    };
    let w_total_lb = total_graph_weight_lb(
        n,
        m,
        b.has_gravity,
        b.w_scale,
        &e_kappa,
        &e_tau,
        &ba_pairs,
        &b.g_gamma,
    );
    let cert_rel = primal_lo > 0.0 && rel_gap_defined && rel_gap <= REL_GATE_5PCT_MAX;
    let cert_abs_zero = b.allow_abs_zero_gate
        && w_total_lb > 0.0
        && primal_lo >= 0.0
        && primal_hi <= mul_down(ABS_ZERO_PRIMAL_PER_WEIGHT, w_total_lb)
        && gap_bound <= mul_down(ABS_ZERO_GAP_PER_WEIGHT, w_total_lb);
    let base_ok = (grounded_ok || shifted_ok)
        && kkt_rms <= 1.0e-3
        && delta_feas.is_finite()
        && primal_iv.is_some();
    let gate_kind = if !base_ok {
        "uncertified"
    } else if cert_rel {
        "relative_5pct"
    } else if cert_abs_zero {
        "absolute_zero_residual"
    } else {
        "uncertified"
    };
    b.shift_eps = passed_shift_eps;
    b.rump_alpha = final_rump_alpha;
    b.mat_assembly_err = final_mat_asm;
    b.delta_feas = if delta_feas.is_finite() {
        delta_feas
    } else {
        1.0e300
    };
    b.delta_h = if delta_h.is_finite() {
        delta_h
    } else {
        1.0e300
    };
    b.b_frob_ub = final_b_frob;
    b.r_max = final_r_max;
    b.grounded_mu_lb = passed_mu;
    b.solver_primal_cost = primal_orig;
    b.solver_primal_cost_lo = primal_lo;
    b.solver_primal_cost_hi = if primal_hi.is_finite() {
        primal_hi
    } else {
        1.0e300
    };
    b.solver_gap_bound = gap_bound;
    b.solver_gap_iso_bound = gap_iso;
    b.solver_relative_gap = rel_gap;
    b.solver_rel_gap_defined = rel_gap_defined;
    b.solver_kkt_residual = if kkt_rms.is_finite() { kkt_rms } else { 1.0e300 };
    b.solver_free_grad_frob = free_grad_frob;
    b.solver_grounded_zero_ok = grounded_ok;
    b.solver_cert_gate_kind = gate_kind.to_string();
    b.solver_certified = gate_kind != "uncertified";
    b.solver_dual_lower_bound = if primal_iv.is_some() && gap_bound < 1.0e299 {
        let raw = sub_down(primal_lo, gap_bound);
        if b.ba_pairs.is_empty() && b.schur_assembly_err == 0.0 {
            raw.max(0.0)
        } else {
            raw
        }
    } else {
        0.0
    };
}

/// Exports 12 adversarial synthetic JSON bundles (7 near-degenerate/indefinite covering grounded,
/// shifted, and unavailable-gap sentinel regimes, 4 straddling the 5% certification gate, and
/// 1 raw-stereo-observation Schur assembly fixture) to `out_dir`.
pub(crate) fn export_synthetic_cert_suite(
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out_dir)?;

    // 1. Seven near-degenerate / indefinite graphs with controlled exact lambda_min(M_0):
    //    6-node pure chain (n=6, dim=20), clean identity optimum (Lambda_k = 0),
    //    spanning grounded SPD (1e-6, 1e-8), shifted fallback (1e-9, 1e-11, -1e-13, -1e-7),
    //    and unshiftable indefinite sentinel (-1e-2 > max shift 1e-4).
    let deg_cases: [(&str, f64, f64); 7] = [
        ("near_deg_pos_1e-6", 1.0e-6, 0.0),
        ("near_deg_pos_1e-8", 1.0e-8, 0.0),
        ("near_deg_pos_1e-9", 1.0e-9, 0.0),
        ("near_deg_pos_1e-11", 1.0e-11, 0.0),
        ("near_deg_neg_1e-13", 1.0, 1.0e-13),
        ("near_deg_neg_1e-7", 1.0, 1.0e-7),
        ("near_deg_neg_1e-2", 1.0, 1.0e-2),
    ];
    for (name, tau_last, neg_lam_bump) in deg_cases {
        let n = 6_usize;
        let mut edges = Vec::new();
        for i in 0..(n - 1) {
            edges.push(WireBaEdge {
                i: i as u16,
                j: (i + 1) as u16,
                rot: mat3_arr(&Matrix3::identity()),
                trans: [0.0, 0.0, 0.0],
                kappa: if i + 2 == n && neg_lam_bump > 0.0 {
                    neg_lam_bump
                } else {
                    1.0
                },
                tau: if i + 2 == n { tau_last } else { 1.0 },
            });
        }
        let mut lam_r = vec![mat3_arr(&Matrix3::zeros()); n];
        if neg_lam_bump > 0.0 {
            // Node (n-1) rotation block has edge kappa = neg_lam_bump and multiplier 2*neg_lam_bump,
            // giving exact Schur-complement minimum eigenvalue = -neg_lam_bump (-1.000e-7).
            let v = 2.0 * neg_lam_bump;
            lam_r[n - 1] = [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]];
        }
        let mut bundle = WireCertBaBundle {
            sequence: name.to_string(),
            n,
            has_gravity: false,
            w_scale: 128.0,
            p0_w: [0.0, 0.0, 0.0],
            edges,
            ba_pairs: Vec::new(),
            g_cam: vec![[0.0, 0.0, -1.0]; n],
            g_gamma: vec![0.0; n],
            r_hat: vec![mat3_arr(&Matrix3::identity()); n],
            t_hat: vec![[0.0, 0.0, 0.0]; n],
            y_grav: [0.0, 0.0, -1.0],
            lambda_r: lam_r,
            lambda_g: 0.0,
            shift_eps: 0.0,
            rump_alpha: 0.0,
            schur_assembly_err: 0.0,
            mat_assembly_err: 0.0,
            delta_feas: 0.0,
            delta_h: 0.0,
            b_frob_ub: 0.0,
            r_max: 0,
            grounded_mu_lb: 0.0,
            solver_free_grad_frob: 0.0,
            solver_primal_cost: 0.0,
            solver_primal_cost_lo: 0.0,
            solver_primal_cost_hi: 0.0,
            solver_dual_lower_bound: 0.0,
            solver_gap_bound: 0.0,
            solver_gap_iso_bound: 0.0,
            solver_relative_gap: 0.0,
            solver_rel_gap_defined: true,
            solver_kkt_residual: 0.0,
            solver_certified: false,
            solver_cert_gate_kind: "uncertified".to_string(),
            allow_abs_zero_gate: true,
            solver_grounded_zero_ok: false,
            dropped_lms_pair_cap: 0,
        };
        eval_fixed_bundle_with_solver(&mut bundle);
        std::fs::write(
            out_dir.join(format!("{name}.json")),
            serde_json::to_string_pretty(&bundle)?,
        )?;
    }

    // 2. Base noisy 10-node 6-DoF BA graph + raw stereo observations for Stage A audit + 5%-gate tests
    let n = 10_usize;
    let g_world = Vector3::new(0.0, 0.0, -1.0);
    let mut gt_poses = Vec::with_capacity(n);
    for i in 0..n {
        let ang = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
        let r = so3_exp(Vector3::new(0.08 * ang.sin(), -0.06 * ang.cos(), ang));
        let t = Vector3::new(2.2 * ang.cos(), 2.2 * ang.sin(), 0.35 * (2.0 * ang).sin());
        gt_poses.push(
            Pose3::from_rotation_matrix_and_translation(r, t)
                .ok()
                .unwrap_or_else(Pose3::identity),
        );
    }
    let mut edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let rel = gt_poses[i].inverse().compose(&gt_poses[j]);
        let noise = Pose3::from_rotation_matrix_and_translation(
            so3_exp(Vector3::new(0.012 * ((i % 3) as f64 - 1.0), -0.009, 0.014)),
            Vector3::new(0.04, -0.03, 0.02),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        edges.push((i, j, rel.compose(&noise), 40.0, 25.0));
    }
    let mut syn_obs = Vec::new();
    for lm in 0..30_usize {
        let a = (lm as f64) * 0.35;
        let p_w = Vector3::new(3.2 * a.cos(), 3.2 * a.sin(), 0.6 * (a * 1.3).sin());
        for step in 0..4_usize {
            let cam = (lm + step * 2) % n;
            let pose = gt_poses[cam];
            let z = pose.rotation_matrix().transpose() * (p_w - pose.translation())
                + Vector3::new(0.012 * ((cam % 2) as f64 - 0.5), -0.008, 0.010);
            syn_obs.push(SyntheticStereoObs {
                kf_idx: cam as u16,
                lm_idx: lm as u16,
                z_cam: z,
                weight: 4.0,
            });
        }
    }
    let grav: Vec<(Vector3<f64>, f64)> = gt_poses
        .iter()
        .map(|p| (p.rotation_matrix().transpose() * g_world, 150.0))
        .collect();
    let mut certifier = CertBaSe3Certifier::new();
    let mut ldlt = SparseRealSe3Ldlt::new();
    let _cert =
        certifier.certify_synthetic_stereo_ba(&gt_poses, &edges, &syn_obs, Some(&grav), &mut ldlt);
    let snap = certifier
        .export_problem_snapshot()
        .ok_or("failed to export synthetic BA snapshot")?;
    let raw_bundle_path = out_dir.join("raw_stereo_schur_bundle.json");
    write_snapshot_bundle("raw_stereo_schur", &snap, &raw_bundle_path)?;
    let fixture = RawStereoSchurFixture {
        sequence: "raw_stereo_schur".to_string(),
        n: snap.n,
        w_scale: snap.w_scale,
        schur_assembly_err_bound: snap.schur_assembly_err,
        raw_obs: syn_obs
            .iter()
            .map(|o| RawStereoObsWire {
                kf_idx: o.kf_idx,
                lm_idx: o.lm_idx,
                z_cam: [o.z_cam.x, o.z_cam.y, o.z_cam.z],
                weight: o.weight,
            })
            .collect(),
        bundle_path: "raw_stereo_schur_bundle.json".to_string(),
    };
    std::fs::write(
        out_dir.join("raw_stereo_schur_obs.json"),
        serde_json::to_string_pretty(&fixture)?,
    )?;

    // 3. Four 5%-gate boundary bundles on a clean low-noise BA graph so KKT remains < 2e-4 << 1e-3
    //    while relative gap cleanly straddles 5.0% (3.5% & 4.8% PASS; 5.2% & 8.5% REJECT).
    let mut bnd_edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let rel = gt_poses[i].inverse().compose(&gt_poses[j]);
        let noise = Pose3::from_rotation_matrix_and_translation(
            so3_exp(Vector3::new(
                0.0002 * ((i % 3) as f64 - 1.0),
                -0.00015,
                0.00025,
            )),
            Vector3::new(0.0008, -0.0006, 0.0004),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        bnd_edges.push((i, j, rel.compose(&noise), 40.0, 25.0));
    }
    let mut bnd_obs = Vec::new();
    for lm in 0..18_usize {
        let a = (lm as f64) * 0.45;
        let p_w = Vector3::new(3.2 * a.cos(), 3.2 * a.sin(), 0.6 * (a * 1.3).sin());
        for (cam, &pose) in gt_poses.iter().enumerate() {
            if (cam + lm) % 3 == 0 || (cam + lm) % 3 == 1 {
                let z = pose.rotation_matrix().transpose() * (p_w - pose.translation())
                    + Vector3::new(0.0003 * ((cam % 2) as f64 - 0.5), -0.0002, 0.00025);
                bnd_obs.push(SyntheticStereoObs {
                    kf_idx: cam as u16,
                    lm_idx: lm as u16,
                    z_cam: z,
                    weight: 4.0,
                });
            }
        }
    }
    let _ = certifier.certify_synthetic_stereo_ba(
        &gt_poses,
        &bnd_edges,
        &bnd_obs,
        Some(&grav),
        &mut ldlt,
    );
    let bnd_snap = certifier
        .export_problem_snapshot()
        .ok_or("failed to export boundary BA snapshot")?;
    let bnd_tmp = out_dir.join("_bnd_base_tmp.json");
    write_snapshot_bundle("bnd_base", &bnd_snap, &bnd_tmp)?;
    let base_raw = std::fs::read_to_string(&bnd_tmp)?;
    let _ = std::fs::remove_file(&bnd_tmp);
    let base_bundle: WireCertBaBundle = serde_json::from_str(&base_raw)?;
    let target_rels = [
        ("gate_boundary_3p5pct", 0.035_f64),
        ("gate_boundary_4p8pct", 0.048_f64),
        ("gate_boundary_5p2pct", 0.052_f64),
        ("gate_boundary_8p5pct", 0.085_f64),
    ];
    for (name, target) in target_rels {
        let (mut lo, mut hi) = (0.0_f64, 0.05_f64);
        let mut best = base_bundle.clone();
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            let mut cand = base_bundle.clone();
            cand.sequence = name.to_string();
            cand.allow_abs_zero_gate = false;
            cand.t_hat[1][0] += mid;
            eval_fixed_bundle_with_solver(&mut cand);
            if cand.solver_relative_gap < target {
                lo = mid;
            } else {
                hi = mid;
            }
            best = cand;
        }
        std::fs::write(
            out_dir.join(format!("{name}.json")),
            serde_json::to_string_pretty(&best)?,
        )?;
    }
    Ok(())
}
