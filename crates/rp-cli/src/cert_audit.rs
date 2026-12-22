//! Completely standalone independent verifier for exported `CertBA-SE3` certificate bundles
//! (`#![forbid(unsafe_code)]`).
//!
//! Deliberately avoids calling `CertBaSe3Certifier`, `SparseRealSe3Ldlt`, or `fp_verify`:
//! independently reconstructs the Eq. (2) Schur-reduced primal cost `g(Z)`, Riemannian KKT
//! residual, polar-factor feasibility defect `delta_feas`, exact per-entry assembly error,
//! Rump (2006) Thm. 2.3 sparse Cholesky `L L^T` positive-definiteness, and direct-matvec
//! Theorem 1A optimality gap from raw JSON, plus adversarial corruption & near-degeneracy checks.

use std::path::Path;

use nalgebra::{Matrix3, Vector3};
use rp_vision::{CertBaEdgeSnapshot, CertBaPairSnapshot, CertBaProblemSnapshot};
use serde::{Deserialize, Serialize};

use crate::cert_audit_asm::validate_bundle_schema;
use crate::cert_audit_kkt::{compute_independent_primal_and_kkt, parse_strict_wire_bundle_json};
use crate::cert_audit_ldlt::{
    AssembledIndepMatrix, IND_ABS_ZERO_GAP_PER_W, IND_ABS_ZERO_PRIMAL_PER_W, IND_REL_GATE_5PCT_MAX,
    assemble_independent_matrix, dn_add, dn_mul, dn_sub, independent_polar_enclosure,
    independent_primal_interval_enclosure, independent_rump_cholesky, up_add, up_div, up_mul,
};

const AUDIT_SHIFT_LADDER: [f64; 6] = [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireBaEdge {
    pub i: u16,
    pub j: u16,
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
    pub kappa: f64,
    pub tau: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireBaPair {
    pub i: u16,
    pub k: u16,
    pub c_ik: f64,
    pub p_i: [f64; 3],
    pub q_k: [f64; 3],
    pub s_ik: [[f64; 3]; 3],
    pub h_ii: [[f64; 3]; 3],
    pub h_kk: [[f64; 3]; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct WireCertBaBundle {
    pub sequence: String,
    pub n: usize,
    pub has_gravity: bool,
    pub w_scale: f64,
    pub p0_w: [f64; 3],
    pub edges: Vec<WireBaEdge>,
    pub ba_pairs: Vec<WireBaPair>,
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

#[derive(Debug, Clone, Default, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct IndependentCertAuditResult {
    pub sequence: String,
    pub n: usize,
    pub dim_full: usize,
    pub dim_grounded: usize,
    pub ba_pairs_count: usize,
    pub dropped_lms_pair_cap: usize,
    pub primal_cost_indep: f64,
    pub primal_cost_lo_indep: f64,
    pub primal_cost_hi_indep: f64,
    pub primal_cost_solver: f64,
    pub primal_abs_diff: f64,
    pub dual_bound_indep: f64,
    pub primal_dual_gap_indep: f64,
    pub gap_iso_indep: f64,
    pub relative_gap_indep: f64,
    pub rel_gap_defined_indep: bool,
    pub schema_valid: bool,
    pub polar_feasible_ok: bool,
    pub shift_eps: f64,
    pub grounded_mu_lb: f64,
    pub schur_assembly_err: f64,
    pub mat_assembly_err_indep: f64,
    pub total_assembly_err_indep: f64,
    pub delta_feas_indep: f64,
    pub delta_h_indep: f64,
    pub b_frob_ub_indep: f64,
    pub r_max_indep: usize,
    pub kkt_residual_indep: f64,
    pub unprojected_half_grad_frob_indep: f64,
    pub free_grad_frob_indep: f64,
    pub kkt_residual_solver: f64,
    pub rump_alpha_full: Option<f64>,
    pub rump_full_spd: Option<bool>,
    pub rump_full_min_pivot: Option<f64>,
    pub rump_alpha_grounded: f64,
    pub rump_grounded_zero_spd: Option<bool>,
    pub rump_grounded_mu_spd: Option<bool>,
    pub rump_grounded_min_pivot: f64,
    pub corrupted_solution_kkt: f64,
    pub corrupted_solution_rejected: bool,
    pub near_degenerate_min_eig: f64,
    pub near_degenerate_rump_alpha: f64,
    pub near_degenerate_rejected: bool,
    pub cert_gate_kind_indep: String,
    pub certified_relative_5pct: bool,
    pub independent_certified: bool,
    pub decision_agrees: bool,
    pub exported_bounds_consistent: bool,
    pub finite_gap_verified: bool,
    pub unavailable_gap_sentinel: bool,
    pub independent_pass: bool,
}

pub(crate) fn snapshot_to_wire_bundle(
    sequence: &str,
    snap: &CertBaProblemSnapshot,
) -> WireCertBaBundle {
    let clamp_inf = |v: f64| if v.is_finite() { v } else { 1.0e300 };
    WireCertBaBundle {
        sequence: sequence.to_string(),
        n: snap.n,
        has_gravity: snap.has_gravity,
        w_scale: snap.w_scale,
        p0_w: snap.p0_w,
        edges: snap.edges.iter().map(|e: &CertBaEdgeSnapshot| WireBaEdge {
            i: e.i, j: e.j, rot: e.rot, trans: e.trans, kappa: e.kappa, tau: e.tau,
        }).collect(),
        ba_pairs: snap.ba_pairs.iter().map(|p: &CertBaPairSnapshot| WireBaPair {
            i: p.i, k: p.k, c_ik: p.c_ik, p_i: p.p_i, q_k: p.q_k,
            s_ik: p.s_ik, h_ii: p.h_ii, h_kk: p.h_kk,
        }).collect(),
        g_cam: snap.g_cam.clone(),
        g_gamma: snap.g_gamma.clone(),
        r_hat: snap.r_hat.clone(),
        t_hat: snap.t_hat.clone(),
        y_grav: snap.y_grav,
        lambda_r: snap.lambda_r.clone(),
        lambda_g: snap.lambda_g,
        shift_eps: snap.shift_eps,
        rump_alpha: snap.rump_alpha,
        schur_assembly_err: snap.schur_assembly_err,
        mat_assembly_err: snap.mat_assembly_err,
        delta_feas: clamp_inf(snap.delta_feas),
        delta_h: clamp_inf(snap.delta_h),
        b_frob_ub: clamp_inf(snap.b_frob_ub),
        r_max: snap.r_max,
        grounded_mu_lb: snap.grounded_mu_lb,
        solver_free_grad_frob: snap.solver_free_grad_frob,
        solver_primal_cost: snap.solver_primal_cost,
        solver_primal_cost_lo: snap.solver_primal_cost_lo,
        solver_primal_cost_hi: snap.solver_primal_cost_hi,
        solver_dual_lower_bound: snap.solver_dual_lower_bound,
        solver_gap_bound: clamp_inf(snap.solver_gap_bound),
        solver_gap_iso_bound: clamp_inf(snap.solver_gap_iso_bound),
        solver_relative_gap: clamp_inf(snap.solver_relative_gap),
        solver_rel_gap_defined: snap.solver_rel_gap_defined,
        solver_kkt_residual: clamp_inf(snap.solver_kkt_residual),
        solver_certified: snap.solver_certified,
        solver_cert_gate_kind: snap.solver_cert_gate_kind.clone(),
        allow_abs_zero_gate: snap.allow_abs_zero_gate,
        solver_grounded_zero_ok: snap.solver_grounded_zero_ok,
        dropped_lms_pair_cap: snap.dropped_lms_pair_cap,
    }
}

pub(crate) fn write_snapshot_bundle(
    sequence: &str,
    snap: &CertBaProblemSnapshot,
    out_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let wire = snapshot_to_wire_bundle(sequence, snap);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, serde_json::to_string(&wire)?)?;
    Ok(())
}

#[inline]
pub(crate) fn arr_to_mat3(a: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::new(
        a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2],
    )
}

#[inline]
pub(crate) fn arr_to_vec3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::new(a[0], a[1], a[2])
}

pub(crate) fn verify_cert_bundle_json_str(
    raw: &str,
    fallback_name: &str,
) -> Result<IndependentCertAuditResult, Box<dyn std::error::Error>> {
    match parse_strict_wire_bundle_json(raw) {
        Ok(b) => verify_cert_bundle_struct(&b),
        Err(_) => Ok(IndependentCertAuditResult {
            sequence: fallback_name.to_string(),
            primal_cost_indep: f64::NAN,
            primal_cost_hi_indep: f64::INFINITY,
            primal_abs_diff: f64::INFINITY,
            primal_dual_gap_indep: f64::INFINITY,
            gap_iso_indep: 1.0e300,
            relative_gap_indep: f64::INFINITY,
            mat_assembly_err_indep: f64::INFINITY,
            total_assembly_err_indep: f64::INFINITY,
            delta_feas_indep: f64::INFINITY,
            delta_h_indep: f64::INFINITY,
            b_frob_ub_indep: f64::INFINITY,
            kkt_residual_indep: f64::INFINITY,
            unprojected_half_grad_frob_indep: f64::INFINITY,
            free_grad_frob_indep: f64::INFINITY,
            rump_alpha_full: None,
            rump_full_spd: None,
            rump_full_min_pivot: None,
            rump_alpha_grounded: f64::INFINITY,
            rump_grounded_zero_spd: None,
            rump_grounded_mu_spd: None,
            rump_grounded_min_pivot: f64::NAN,
            cert_gate_kind_indep: "uncertified".to_string(),
            ..IndependentCertAuditResult::default()
        }),
    }
}

pub(crate) fn verify_cert_bundle_file(
    bundle_path: &Path,
) -> Result<IndependentCertAuditResult, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(bundle_path)?;
    let fallback = bundle_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("invalid_schema");
    verify_cert_bundle_json_str(&raw, fallback)
}

#[allow(clippy::unnecessary_wraps, clippy::float_cmp)]
pub(crate) fn verify_cert_bundle_struct(
    b: &WireCertBaBundle,
) -> Result<IndependentCertAuditResult, Box<dyn std::error::Error>> {
    let schema_valid = validate_bundle_schema(b).is_ok();
    if !schema_valid {
        return Ok(IndependentCertAuditResult {
            sequence: b.sequence.clone(),
            n: b.n,
            ba_pairs_count: b.ba_pairs.len(),
            dropped_lms_pair_cap: b.dropped_lms_pair_cap,
            primal_cost_indep: f64::NAN,
            primal_cost_hi_indep: f64::INFINITY,
            primal_cost_solver: b.solver_primal_cost,
            primal_abs_diff: f64::INFINITY,
            primal_dual_gap_indep: f64::INFINITY,
            gap_iso_indep: 1.0e300,
            relative_gap_indep: f64::INFINITY,
            shift_eps: b.shift_eps,
            grounded_mu_lb: b.grounded_mu_lb,
            schur_assembly_err: b.schur_assembly_err,
            mat_assembly_err_indep: f64::INFINITY,
            total_assembly_err_indep: f64::INFINITY,
            delta_feas_indep: f64::INFINITY,
            delta_h_indep: f64::INFINITY,
            b_frob_ub_indep: f64::INFINITY,
            kkt_residual_indep: f64::INFINITY,
            unprojected_half_grad_frob_indep: f64::INFINITY,
            free_grad_frob_indep: f64::INFINITY,
            kkt_residual_solver: b.solver_kkt_residual,
            rump_alpha_full: None,
            rump_full_spd: None,
            rump_full_min_pivot: None,
            rump_alpha_grounded: f64::INFINITY,
            rump_grounded_zero_spd: None,
            rump_grounded_mu_spd: None,
            rump_grounded_min_pivot: f64::NAN,
            cert_gate_kind_indep: "uncertified".to_string(),
            decision_agrees: !b.solver_certified && b.solver_cert_gate_kind == "uncertified",
            ..IndependentCertAuditResult::default()
        });
    }
    let polar = independent_polar_enclosure(b);
    let delta_feas = polar.as_ref().map_or(f64::INFINITY, |p| p.delta_feas);
    let polar_feasible_ok = polar.is_some() && delta_feas.is_finite();
    let schur_err = b.schur_assembly_err.max(0.0);

    let mut z_sq_ub = (3 * b.n + usize::from(b.has_gravity)) as f64;
    for t in b.t_hat.iter().skip(1).take(b.n - 1) {
        let n2 = up_add(
            up_add(up_mul(t[0], t[0]), up_mul(t[1], t[1])),
            up_mul(t[2], t[2]),
        );
        z_sq_ub = up_add(z_sq_ub, n2);
    }
    let pk = compute_independent_primal_and_kkt(b, polar.as_ref(), schur_err, z_sq_ub, None);
    let primal_iv = polar
        .as_ref()
        .and_then(|p| independent_primal_interval_enclosure(b, p, schur_err, z_sq_ub));
    let (primal_lo, primal_hi) = primal_iv.map_or((0.0, f64::INFINITY), |iv| (iv.0, iv.1));

    let is_state_grounded = b.solver_grounded_zero_ok && b.grounded_mu_lb > 0.0 && b.shift_eps == 0.0;
    let is_state_shifted = !b.solver_grounded_zero_ok && b.grounded_mu_lb == 0.0 && b.shift_eps > 0.0;
    let is_state_sentinel = !b.solver_grounded_zero_ok && b.grounded_mu_lb == 0.0 && b.shift_eps == 0.0;
    let state_ok = is_state_grounded || is_state_shifted || is_state_sentinel;

    let mat_g = assemble_independent_matrix(b, 0.0, false);
    let dim_g = mat_g.dim;
    let gnd = independent_rump_cholesky(
        &mat_g,
        schur_err,
        b.grounded_mu_lb.max(0.0),
        (is_state_grounded && delta_feas.is_finite()).then_some((b, delta_feas)),
    );
    let gnd_mu_spd = is_state_grounded && gnd.spd;
    let sentinel_unavail = if is_state_sentinel && polar_feasible_ok {
        if independent_rump_cholesky(&mat_g, schur_err, 1.0e-9, None).spd {
            false
        } else {
            !AUDIT_SHIFT_LADDER.iter().any(|&eps| {
                let mat_f = assemble_independent_matrix(b, eps, true);
                independent_rump_cholesky(&mat_f, schur_err, 0.0, None).spd
            })
        }
    } else {
        false
    };
    let (dim_full, full_spd, full_min_p, rump_full, gap_shift_norm, full_mat_asm, full_b_frob, full_r_max) =
        if is_state_shifted {
            let mat_f = assemble_independent_matrix(b, b.shift_eps, true);
            let df = mat_f.dim;
            let out_f = independent_rump_cholesky(
                &mat_f,
                schur_err,
                0.0,
                delta_feas.is_finite().then_some((b, delta_feas)),
            );
            (
                df,
                out_f.spd,
                out_f.min_pivot,
                out_f.rump_alpha,
                out_f.gap_shift_norm,
                out_f.mat_asm_err,
                out_f.b_frob_ub,
                out_f.r_max,
            )
        } else {
            (
                dim_g + 3,
                false,
                f64::NAN,
                f64::INFINITY,
                f64::INFINITY,
                gnd.mat_asm_err,
                gnd.b_frob_ub,
                gnd.r_max,
            )
        };

    let gap_aniso = if gnd_mu_spd && gnd.gap_aniso_norm.is_finite() {
        up_mul(gnd.gap_aniso_norm, b.w_scale)
    } else {
        f64::INFINITY
    };
    let gap_iso = if gnd_mu_spd && gnd.gap_iso_norm.is_finite() {
        up_mul(gnd.gap_iso_norm, b.w_scale)
    } else {
        f64::INFINITY
    };
    let gap_gnd = gap_aniso.min(gap_iso);
    let gap_shift = if is_state_shifted && full_spd && gap_shift_norm.is_finite() {
        up_mul(gap_shift_norm, b.w_scale)
    } else {
        f64::INFINITY
    };
    let gap_indep = gap_gnd.min(gap_shift);
    let allow_zero_clamp = b.ba_pairs.is_empty() && schur_err == 0.0;
    let dual_indep = if gap_indep.is_finite() && primal_iv.is_some() {
        let raw = dn_sub(primal_lo, gap_indep);
        if allow_zero_clamp { raw.max(0.0) } else { raw }
    } else {
        0.0
    };
    let (rel_gap_indep, rel_gap_defined_indep) = if !gap_indep.is_finite() || primal_iv.is_none() {
        (f64::INFINITY, false)
    } else if primal_lo > 0.0 {
        (up_div(gap_indep, primal_lo), true)
    } else if primal_hi == 0.0 && gap_indep == 0.0 {
        (0.0, true)
    } else {
        (0.0, false)
    };
    let mut sum_w_lb = 0.0_f64;
    for e in &b.edges {
        if e.kappa > 0.0 {
            sum_w_lb = dn_add(sum_w_lb, e.kappa);
        }
        if e.tau > 0.0 {
            sum_w_lb = dn_add(sum_w_lb, e.tau);
        }
    }
    for bp in &b.ba_pairs {
        if bp.c_ik > 0.0 {
            sum_w_lb = dn_add(sum_w_lb, bp.c_ik);
        }
    }
    if b.has_gravity {
        for &gam in b.g_gamma.iter().take(b.n) {
            if gam > 0.0 {
                sum_w_lb = dn_add(sum_w_lb, gam);
            }
        }
    }
    let w_total_lb = dn_mul(sum_w_lb, b.w_scale).max(0.0);
    let cert_rel = primal_lo > 0.0 && rel_gap_defined_indep && rel_gap_indep <= IND_REL_GATE_5PCT_MAX;
    let cert_abs_zero = b.allow_abs_zero_gate
        && w_total_lb > 0.0
        && primal_lo >= 0.0
        && primal_hi <= dn_mul(IND_ABS_ZERO_PRIMAL_PER_W, w_total_lb)
        && gap_indep <= dn_mul(IND_ABS_ZERO_GAP_PER_W, w_total_lb);

    // Adversarial test 1: deliberately corrupt node 1 rotation by 25 degrees
    let ang = 25.0_f64.to_radians();
    let r_pert = Matrix3::new(
        ang.cos(),
        -ang.sin(),
        0.0,
        ang.sin(),
        ang.cos(),
        0.0,
        0.0,
        0.0,
        1.0,
    );
    let (kkt_corrupt, corrupted_rejected) = if b.r_hat.len() >= 2 {
        let r1_corrupt = arr_to_mat3(b.r_hat[1]) * r_pert;
        let pk_c = compute_independent_primal_and_kkt(
            b,
            polar.as_ref(),
            schur_err,
            z_sq_ub,
            Some((1, r1_corrupt)),
        );
        (pk_c.kkt_ub, pk_c.kkt_lb > 1.0e-3)
    } else {
        (0.0, false)
    };

    // Adversarial test 2: near-degenerate binary64 system (s=2^16, d=2^-36 -> exact lambda_min < 2^-37 in R, rounds to bin64 2^-37 < alpha_rump)
    let deg_eps = 2.0_f64.powi(-36);
    let s_big = 65_536.0_f64;
    let nd_mat = AssembledIndepMatrix {
        dim: 4,
        diag: vec![s_big, s_big + deg_eps, 1.0, 1.0],
        diag_abs: vec![s_big, s_big + deg_eps, 1.0, 1.0],
        diag_cnt: vec![1, 1, 1, 1],
        trips: vec![(0, 1, s_big)],
        b0: vec![[0.0; 3]; 4],
        b0_abs: vec![[0.0; 3]; 4],
        b0_cnt: vec![[0; 3]; 4],
    };
    let nd_out = independent_rump_cholesky(&nd_mat, 0.0, 0.0, None);
    let d_act = nd_mat.diag[1] - nd_mat.diag[0];
    let nd_min_eig = (s_big * d_act) / (s_big + 0.5 * d_act + (s_big * s_big + 0.25 * d_act * d_act).sqrt());

    let primal_diff = (pk.primal_orig - b.solver_primal_cost).abs();
    let spd_verified = if is_state_grounded {
        gnd.spd && gnd_mu_spd
    } else if is_state_shifted {
        full_spd
    } else {
        false
    };
    let core_sound = schema_valid
        && pk.primal_orig.is_finite()
        && pk.primal_orig >= -1.0e-9
        && primal_iv.is_some()
        && pk.kkt_ub <= 1.0e-3
        && delta_feas.is_finite()
        && spd_verified
        && gap_indep.is_finite()
        && corrupted_rejected
        && !nd_out.spd;
    let cert_gate_kind_indep = if !core_sound {
        "uncertified"
    } else if cert_rel {
        "relative_5pct"
    } else if cert_abs_zero {
        "absolute_zero_residual"
    } else {
        "uncertified"
    };
    let certified_relative_5pct = core_sound && cert_rel;
    let independent_certified = core_sound && cert_gate_kind_indep != "uncertified";
    let gate_kind_ok = b.solver_cert_gate_kind == cert_gate_kind_indep;
    let decision_agrees = (independent_certified == b.solver_certified) && gate_kind_ok;

    let primal_slack = up_add(up_mul(1.0e-2, primal_hi.abs()), 1.0e-12);
    let primal_scale = primal_hi.abs().max(1.0);
    let primal_bounds_ok = if primal_iv.is_some() && polar_feasible_ok {
        b.solver_primal_cost.is_finite()
            && primal_diff <= 1.0e-4 * pk.primal_orig.abs().max(1.0)
            && b.solver_primal_cost_lo.is_finite()
            && b.solver_primal_cost_hi.is_finite()
            && b.solver_primal_cost_hi >= b.solver_primal_cost_lo
            && b.solver_primal_cost >= b.solver_primal_cost_lo
            && b.solver_primal_cost <= b.solver_primal_cost_hi
            && b.solver_primal_cost_hi < 1.0e299
            && b.solver_primal_cost_lo <= primal_lo
            && b.solver_primal_cost_hi >= primal_hi
            && (primal_lo <= 0.0 || b.solver_primal_cost_lo > 0.0)
            && b.solver_primal_cost_lo >= dn_sub(primal_lo, primal_slack)
            && b.solver_primal_cost_hi <= up_add(primal_hi, primal_slack)
    } else {
        false
    };
    let (exp_rump_alpha, exp_mat_asm, exp_b_frob, exp_r_max) = if is_state_shifted {
        (rump_full, full_mat_asm, full_b_frob, full_r_max)
    } else {
        (gnd.rump_alpha, gnd.mat_asm_err, gnd.b_frob_ub, gnd.r_max)
    };
    let aux_bounds_ok = state_ok
        && b.delta_feas.is_finite()
        && b.mat_assembly_err.is_finite()
        && b.mat_assembly_err < 1.0e299
        && b.delta_h.is_finite()
        && b.rump_alpha.is_finite()
        && b.rump_alpha >= exp_rump_alpha
        && b.b_frob_ub.is_finite()
        && b.b_frob_ub >= exp_b_frob
        && b.b_frob_ub < 1.0e299
        && b.r_max >= exp_r_max
        && b.solver_free_grad_frob.is_finite()
        && b.solver_free_grad_frob >= 0.0
        && b.solver_free_grad_frob < 1.0e299
        && b.solver_free_grad_frob >= pk.free_grad_frob_ub
        && b.solver_free_grad_frob
            <= up_add(pk.free_grad_frob_ub, up_mul(1.0e-2, pk.free_grad_frob_ub.max(1.0)))
        && if delta_feas.is_finite() {
            b.delta_feas >= delta_feas && b.delta_feas < 1.0e299
        } else {
            b.delta_feas == 1.0e300
        }
        && b.mat_assembly_err >= exp_mat_asm
        && if is_state_grounded {
            gnd_mu_spd
                && b.delta_h >= gnd.delta_h
                && b.delta_h < 1.0e299
                && b.solver_gap_iso_bound.is_finite()
                && b.solver_gap_iso_bound >= gap_iso
                && b.solver_gap_iso_bound < 1.0e299
        } else {
            b.delta_h == 1.0e300
                && b.solver_gap_iso_bound == 1.0e300
                && (!is_state_shifted || full_spd)
        };
    let kkt_ok = if polar.is_some() {
        b.solver_kkt_residual.is_finite()
            && b.solver_kkt_residual >= 0.0
            && b.solver_kkt_residual < 1.0e299
            && b.solver_kkt_residual >= pk.kkt_ub
            && b.solver_kkt_residual <= up_add(pk.kkt_ub, up_mul(1.0e-4, pk.kkt_ub.max(1.0)))
            && (!(independent_certified || b.solver_certified) || b.solver_kkt_residual <= 1.0e-3)
    } else {
        b.solver_kkt_residual == 1.0e300 && !independent_certified && !b.solver_certified
    };
    let finite_gap_avail = gap_indep.is_finite() && primal_iv.is_some();
    let finite_rel_ok = b.solver_relative_gap.is_finite()
        && b.solver_relative_gap >= 0.0
        && b.solver_relative_gap < 1.0e299
        && if b.solver_primal_cost_lo > 0.0 {
            b.solver_rel_gap_defined
                && rel_gap_defined_indep
                && b.solver_relative_gap >= rel_gap_indep
                && b.solver_relative_gap >= up_div(b.solver_gap_bound, b.solver_primal_cost_lo)
        } else if b.solver_primal_cost_hi == 0.0 && b.solver_gap_bound == 0.0 {
            b.solver_rel_gap_defined && b.solver_relative_gap == 0.0
        } else {
            primal_lo <= 0.0 && !b.solver_rel_gap_defined && b.solver_relative_gap == 0.0
        };
    let gap_bounds_ok = if independent_certified || b.solver_certified {
        let max_internal_dual = {
            let raw = dn_sub(b.solver_primal_cost_lo, b.solver_gap_bound);
            if allow_zero_clamp { raw.max(0.0) } else { raw }
        };
        let gate_ok = if cert_gate_kind_indep == "relative_5pct" {
            b.solver_primal_cost_lo > 0.0
                && b.solver_relative_gap.is_finite()
                && b.solver_relative_gap <= IND_REL_GATE_5PCT_MAX
                && finite_rel_ok
        } else if cert_gate_kind_indep == "absolute_zero_residual" {
            b.allow_abs_zero_gate
                && w_total_lb > 0.0
                && b.solver_primal_cost_lo >= 0.0
                && b.solver_primal_cost_hi <= dn_mul(IND_ABS_ZERO_PRIMAL_PER_W, w_total_lb)
                && b.solver_gap_bound <= dn_mul(IND_ABS_ZERO_GAP_PER_W, w_total_lb)
                && finite_rel_ok
        } else {
            false
        };
        finite_gap_avail
            && b.solver_gap_bound.is_finite()
            && b.solver_gap_bound >= gap_indep
            && b.solver_gap_bound < 1.0e299
            && b.solver_gap_bound <= up_mul(gap_indep.max(1.0e-12), 1.05)
            && b.solver_dual_lower_bound.is_finite()
            && b.solver_dual_lower_bound <= dual_indep
            && b.solver_dual_lower_bound <= max_internal_dual
            && b.solver_dual_lower_bound >= dn_sub(dual_indep, up_mul(1.0e-2, primal_scale))
            && gate_ok
            && kkt_ok
    } else if finite_gap_avail {
        let max_internal_dual = {
            let raw = dn_sub(b.solver_primal_cost_lo, b.solver_gap_bound);
            if allow_zero_clamp { raw.max(0.0) } else { raw }
        };
        b.solver_gap_bound.is_finite()
            && b.solver_gap_bound >= gap_indep
            && b.solver_gap_bound < 1.0e299
            && b.solver_dual_lower_bound.is_finite()
            && b.solver_dual_lower_bound <= dual_indep
            && b.solver_dual_lower_bound <= max_internal_dual
            && finite_rel_ok
            && kkt_ok
    } else {
        is_state_sentinel
            && sentinel_unavail
            && !b.solver_rel_gap_defined
            && b.solver_gap_bound == 1.0e300
            && b.solver_relative_gap == 1.0e300
            && b.solver_dual_lower_bound == 0.0
            && kkt_ok
    };
    let exported_bounds_consistent = primal_bounds_ok && aux_bounds_ok && gap_bounds_ok && gate_kind_ok;
    let finite_gap_verified = finite_gap_avail && exported_bounds_consistent;
    let unavailable_gap_sentinel = !finite_gap_avail && exported_bounds_consistent;
    let indep_pass = independent_certified && decision_agrees && exported_bounds_consistent;

    Ok(IndependentCertAuditResult {
        sequence: b.sequence.clone(),
        n: b.n,
        dim_full,
        dim_grounded: dim_g,
        ba_pairs_count: b.ba_pairs.len(),
        dropped_lms_pair_cap: b.dropped_lms_pair_cap,
        primal_cost_indep: pk.primal_orig,
        primal_cost_lo_indep: primal_lo,
        primal_cost_hi_indep: primal_hi,
        primal_cost_solver: b.solver_primal_cost,
        primal_abs_diff: primal_diff,
        dual_bound_indep: dual_indep,
        primal_dual_gap_indep: gap_indep,
        gap_iso_indep: if gap_iso.is_finite() {
            gap_iso
        } else {
            1.0e300
        },
        relative_gap_indep: rel_gap_indep,
        rel_gap_defined_indep,
        schema_valid,
        polar_feasible_ok,
        shift_eps: b.shift_eps,
        grounded_mu_lb: b.grounded_mu_lb,
        schur_assembly_err: schur_err,
        mat_assembly_err_indep: exp_mat_asm,
        total_assembly_err_indep: up_add(schur_err, exp_mat_asm),
        delta_feas_indep: delta_feas,
        delta_h_indep: if is_state_grounded { gnd.delta_h } else { 1.0e300 },
        b_frob_ub_indep: exp_b_frob,
        r_max_indep: exp_r_max,
        kkt_residual_indep: pk.kkt_ub,
        unprojected_half_grad_frob_indep: pk.kkt_frob,
        free_grad_frob_indep: pk.free_grad_frob_ub,
        kkt_residual_solver: b.solver_kkt_residual,
        rump_alpha_full: is_state_shifted.then_some(rump_full),
        rump_full_spd: is_state_shifted.then_some(full_spd),
        rump_full_min_pivot: is_state_shifted.then_some(full_min_p),
        rump_alpha_grounded: gnd.rump_alpha,
        rump_grounded_zero_spd: (b.grounded_mu_lb == 0.0).then_some(gnd.spd),
        rump_grounded_mu_spd: (is_state_grounded && b.grounded_mu_lb > 0.0).then_some(gnd_mu_spd),
        rump_grounded_min_pivot: gnd.min_pivot,
        corrupted_solution_kkt: kkt_corrupt,
        corrupted_solution_rejected: corrupted_rejected,
        near_degenerate_min_eig: nd_min_eig,
        near_degenerate_rump_alpha: nd_out.rump_alpha,
        near_degenerate_rejected: !nd_out.spd,
        cert_gate_kind_indep: cert_gate_kind_indep.to_string(),
        certified_relative_5pct,
        independent_certified,
        decision_agrees,
        exported_bounds_consistent,
        finite_gap_verified,
        unavailable_gap_sentinel,
        independent_pass: indep_pass,
    })
}
