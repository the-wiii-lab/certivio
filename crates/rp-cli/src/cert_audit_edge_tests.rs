#![allow(clippy::expect_used)]

use crate::cert_audit::{
    WireBaEdge, WireBaPair, WireCertBaBundle, verify_cert_bundle_json_str,
    verify_cert_bundle_struct,
};
use crate::cert_audit_tests::{clean_two_node_bundle, id3};

#[test]
fn v23_rejects_kkt_cancellation_relative_bypasses_and_post_cap_dup() {
    // exact KKT = 1/384 = 0.002604 > 1e-3 -> interval KKT upper bound MUST refuse BOTH solver & verifier!
    let mut b_kkt = clean_two_node_bundle("v23_kkt_cancel_2p46");
    b_kkt.allow_abs_zero_gate = false;
    b_kkt.solver_cert_gate_kind = "relative_5pct".to_string();
    b_kkt.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [2.0_f64.powi(46), 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [2.0_f64.powi(-8), 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-2.0_f64.powi(46), 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    let r_kkt = verify_cert_bundle_struct(&b_kkt).expect("kkt cancel");
    assert!(
        r_kkt.kkt_residual_indep > 1.0e-3 && !r_kkt.independent_certified && !r_kkt.independent_pass,
        "M22-1 binary64 KKT cancellation MUST refuse (kkt_ub={})",
        r_kkt.kkt_residual_indep
    );

    // Also test runtime CertBaSe3Certifier directly on invalid H1 p0_w = 2^-540 & synthetic 0,1,2,3,4,4 dup (M22-5):
    let mut ba = rp_vision::CertBaSe3Certifier::new();
    let mut ldlt = rp_vision::se3_ldlt::SparseRealSe3Ldlt::new();
    let poses_p0 = vec![
        rp_domain::Pose3::from_rotation_matrix_and_translation(
            nalgebra::Matrix3::identity(),
            nalgebra::Vector3::new(2.0_f64.powi(-540), 0.0, 0.0),
        )
        .expect("p0"),
        rp_domain::Pose3::from_rotation_matrix_and_translation(
            nalgebra::Matrix3::identity(),
            nalgebra::Vector3::new(1.0, 0.0, 0.0),
        )
        .expect("p1"),
    ];
    let e_p0 = vec![(0, 1, rp_domain::Pose3::from_rotation_matrix_and_translation(nalgebra::Matrix3::identity(), nalgebra::Vector3::new(1.0, 0.0, 0.0)).expect("e"), 1.0, 1.0)];
    let c_p0 = ba.certify_synthetic_stereo_ba(&poses_p0, &e_p0, &[], None, &mut ldlt);
    assert!(!c_p0.certified_global_optimal, "Runtime H1 check MUST reject p0_w=2^-540!");

    let poses5: Vec<rp_domain::Pose3> = (0..5)
        .map(|k| {
            rp_domain::Pose3::from_rotation_matrix_and_translation(
                nalgebra::Matrix3::identity(),
                nalgebra::Vector3::new(0.1 * f64::from(k), 0.0, 0.0),
            )
            .expect("p")
        })
        .collect();
    let edges5: Vec<(usize, usize, rp_domain::Pose3, f64, f64)> = (0..4)
        .map(|k| {
            (
                k,
                k + 1,
                rp_domain::Pose3::from_rotation_matrix_and_translation(
                    nalgebra::Matrix3::identity(),
                    nalgebra::Vector3::new(0.1, 0.0, 0.0),
                )
                .expect("e"),
                1.0,
                1.0,
            )
        })
        .collect();
    let obs_dup: Vec<rp_vision::SyntheticStereoObs> = [0_u16, 1, 2, 3, 4, 4]
        .into_iter()
        .map(|kf_idx| rp_vision::SyntheticStereoObs {
            kf_idx,
            lm_idx: 0,
            z_cam: nalgebra::Vector3::new(0.0, 0.0, 1.0),
            weight: 1.0,
        })
        .collect();
    let c_dup = ba.certify_synthetic_stereo_ba(&poses5, &edges5, &obs_dup, None, &mut ldlt);
    assert!(!c_dup.certified_global_optimal, "Synthetic post-cap duplicate (0,1,2,3,4,4) MUST refuse!");

    // (b) absolute-gate bundle with p_lo > 0 and rel = 0 MUST fail,
    // (c) uncertified finite-gap bundle with rel = 0 MUST fail exported_bounds_consistent!
    // Each case verifies a POSITIVE control first so the negative assertion isolates the exact guard.
    let copy_bounds = |b: &mut WireCertBaBundle, r: &crate::cert_audit::IndependentCertAuditResult| {
        b.delta_feas = r.delta_feas_indep;
        b.mat_assembly_err = r.mat_assembly_err_indep;
        b.delta_h = r.delta_h_indep;
        b.rump_alpha = r.rump_alpha_grounded;
        b.b_frob_ub = r.b_frob_ub_indep;
        b.r_max = r.r_max_indep;
        b.solver_gap_iso_bound = r.gap_iso_indep;
        b.solver_free_grad_frob = r.free_grad_frob_indep;
        b.solver_primal_cost = r.primal_cost_indep;
        b.solver_primal_cost_lo = r.primal_cost_lo_indep;
        b.solver_primal_cost_hi = r.primal_cost_hi_indep;
        b.solver_gap_bound = r.primal_dual_gap_indep;
        b.solver_dual_lower_bound = r.dual_bound_indep;
        b.solver_kkt_residual = r.kkt_residual_indep;
        b.solver_relative_gap = r.relative_gap_indep;
        b.solver_rel_gap_defined = r.rel_gap_defined_indep;
    };
    let mut b_rel = clean_two_node_bundle("v23_rel_up_div");
    b_rel.allow_abs_zero_gate = false;
    b_rel.solver_cert_gate_kind = "relative_5pct".to_string();
    b_rel.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    let r_ref = verify_cert_bundle_struct(&b_rel).expect("rel ref");
    let g_bump = (r_ref.primal_dual_gap_indep * 1.01).max(1.0e-13);
    let p_lo = r_ref.primal_cost_lo_indep;
    copy_bounds(&mut b_rel, &r_ref);
    b_rel.solver_gap_bound = g_bump;
    b_rel.solver_dual_lower_bound = crate::cert_audit_ldlt::dn_sub(p_lo, g_bump).min(r_ref.dual_bound_indep);
    b_rel.solver_relative_gap = crate::cert_audit_ldlt::up_div(g_bump, p_lo);
    let r_ok = verify_cert_bundle_struct(&b_rel).expect("rel ok");
    assert!(r_ok.exported_bounds_consistent && r_ok.independent_pass, "Positive up_div control MUST pass!");
    b_rel.solver_relative_gap = (g_bump / p_lo).next_down();
    assert!(b_rel.solver_relative_gap >= r_ref.relative_gap_indep, "dn_div must exceed rel_gap_indep");
    let r_1ulp = verify_cert_bundle_struct(&b_rel).expect("1ulp");
    assert!(!r_1ulp.exported_bounds_consistent && !r_1ulp.independent_pass, "1-ULP rel violation MUST fail!");

    // Absolute-gate bundle with p_lo > 0 and fabricated rel = 0.0:
    let mut b_abs0 = clean_two_node_bundle("v23_abs_rel_zero");
    b_abs0.allow_abs_zero_gate = true;
    b_abs0.solver_cert_gate_kind = "absolute_zero_residual".to_string();
    b_abs0.t_hat[1] = [1.0e-7, 0.0, 0.0];
    let r_abs0 = verify_cert_bundle_struct(&b_abs0).expect("abs0 ref");
    assert!(r_abs0.cert_gate_kind_indep == "absolute_zero_residual" && r_abs0.primal_cost_lo_indep > 0.0);
    copy_bounds(&mut b_abs0, &r_abs0);
    let r_abs_ok = verify_cert_bundle_struct(&b_abs0).expect("abs rel ok");
    assert!(r_abs_ok.exported_bounds_consistent && r_abs_ok.independent_pass, "Positive abs control MUST pass!");
    b_abs0.solver_relative_gap = 0.0;
    let r_abs_fail = verify_cert_bundle_struct(&b_abs0).expect("abs rel 0");
    assert!(!r_abs_fail.exported_bounds_consistent && !r_abs_fail.independent_pass, "Abs p_lo>0 rel=0 MUST fail!");

    // Uncertified finite-gap bundle with rel = 0.0:
    let mut b_unc = clean_two_node_bundle("v23_uncert_rel_zero");
    b_unc.allow_abs_zero_gate = false;
    b_unc.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b_unc.t_hat[1] = [0.2, 0.0, 0.0];
    b_unc.solver_certified = false;
    b_unc.solver_cert_gate_kind = "uncertified".to_string();
    let r_u0 = verify_cert_bundle_struct(&b_unc).expect("u0 ref");
    assert!(!r_u0.independent_certified && r_u0.primal_dual_gap_indep.is_finite() && r_u0.primal_cost_lo_indep > 0.0);
    copy_bounds(&mut b_unc, &r_u0);
    let r_u_ok = verify_cert_bundle_struct(&b_unc).expect("uncert rel ok");
    assert!(!r_u_ok.independent_certified && r_u_ok.exported_bounds_consistent && r_u_ok.finite_gap_verified);
    b_unc.solver_relative_gap = 0.0;
    let r_ufail = verify_cert_bundle_struct(&b_unc).expect("uncert rel 0");
    assert!(!r_ufail.exported_bounds_consistent && !r_ufail.finite_gap_verified, "Uncert finite rel=0 MUST fail!");
}

#[test]
fn v24_rejects_negative_rump_alpha_grounded_zero_false_and_positive_mu_sentinel() {
    let mut b = clean_two_node_bundle("v24_a2_guards");
    b.allow_abs_zero_gate = false;
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    b.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    let r0 = verify_cert_bundle_struct(&b).expect("v24 base ref");
    b.solver_primal_cost = r0.primal_cost_indep;
    b.solver_primal_cost_lo = r0.primal_cost_lo_indep;
    b.solver_primal_cost_hi = r0.primal_cost_hi_indep;
    b.solver_dual_lower_bound = r0.dual_bound_indep;
    b.solver_gap_bound = r0.primal_dual_gap_indep;
    b.solver_relative_gap = r0.relative_gap_indep;
    b.solver_rel_gap_defined = r0.rel_gap_defined_indep;
    b.solver_kkt_residual = r0.kkt_residual_indep;
    b.mat_assembly_err = r0.mat_assembly_err_indep;
    b.delta_feas = r0.delta_feas_indep;
    b.delta_h = r0.delta_h_indep;
    b.rump_alpha = r0.rump_alpha_grounded;
    b.b_frob_ub = r0.b_frob_ub_indep;
    b.r_max = r0.r_max_indep;
    b.solver_gap_iso_bound = r0.gap_iso_indep;
    b.solver_free_grad_frob = r0.free_grad_frob_indep;
    let r_ok = verify_cert_bundle_struct(&b).expect("v24 positive");
    assert!(r_ok.exported_bounds_consistent && r_ok.independent_pass, "Positive v24 control MUST pass!");

    // M54: negative rump_alpha MUST be rejected by schema/aux checks!
    let mut b_neg_ra = b.clone();
    b_neg_ra.rump_alpha = -1.0;
    let r_neg_ra = verify_cert_bundle_struct(&b_neg_ra).expect("neg rump_alpha eval");
    assert!(
        !r_neg_ra.schema_valid && !r_neg_ra.independent_pass,
        "Negative rump_alpha=-1 MUST fail schema!"
    );

    // M55: certified zero-shift bundle with solver_grounded_zero_ok=false MUST fail!
    let mut b_g0 = b.clone();
    b_g0.solver_grounded_zero_ok = false;
    let r_g0 = verify_cert_bundle_struct(&b_g0).expect("g0 eval");
    assert!(!r_g0.exported_bounds_consistent && !r_g0.independent_pass, "solver_grounded_zero_ok=false MUST fail!");

    // M56: unavailable-gap sentinel with positive grounded_mu_lb MUST fail exported_bounds_consistent!
    let mut b_sent = clean_two_node_bundle("v24_pos_mu_sentinel");
    b_sent.allow_abs_zero_gate = false;
    b_sent.solver_certified = false;
    b_sent.solver_cert_gate_kind = "uncertified".to_string();
    b_sent.solver_grounded_zero_ok = false;
    b_sent.lambda_r[1] = [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]];
    let rs0 = verify_cert_bundle_struct(&b_sent).expect("sentinel base ref");
    b_sent.solver_primal_cost = rs0.primal_cost_indep;
    b_sent.solver_primal_cost_lo = rs0.primal_cost_lo_indep;
    b_sent.solver_primal_cost_hi = rs0.primal_cost_hi_indep;
    b_sent.solver_kkt_residual = rs0.kkt_residual_indep;
    b_sent.mat_assembly_err = rs0.mat_assembly_err_indep;
    b_sent.delta_feas = rs0.delta_feas_indep;
    b_sent.delta_h = 1.0e300;
    b_sent.rump_alpha = rs0.rump_alpha_grounded;
    b_sent.b_frob_ub = rs0.b_frob_ub_indep;
    b_sent.r_max = rs0.r_max_indep;
    b_sent.solver_gap_iso_bound = 1.0e300;
    b_sent.solver_free_grad_frob = rs0.free_grad_frob_indep;
    b_sent.grounded_mu_lb = 0.0;
    b_sent.solver_dual_lower_bound = 0.0;
    b_sent.solver_gap_bound = 1.0e300;
    b_sent.solver_relative_gap = 1.0e300;
    b_sent.solver_rel_gap_defined = false;
    let r_legit = verify_cert_bundle_struct(&b_sent).expect("legit sentinel");
    assert!(r_legit.unavailable_gap_sentinel && r_legit.exported_bounds_consistent, "Legit mu=0 sentinel MUST pass!");
    b_sent.grounded_mu_lb = 1.0e-8;
    let r_bad_sent = verify_cert_bundle_struct(&b_sent).expect("pos mu sentinel");
    assert!(!r_bad_sent.exported_bounds_consistent && !r_bad_sent.unavailable_gap_sentinel, "Positive mu sentinel MUST fail!");
}

fn fill_grounded_ref(b: &mut WireCertBaBundle) -> crate::cert_audit::IndependentCertAuditResult {
    let r = verify_cert_bundle_struct(b).expect("ref eval");
    b.delta_feas = r.delta_feas_indep;
    b.mat_assembly_err = r.mat_assembly_err_indep;
    b.delta_h = r.delta_h_indep;
    b.rump_alpha = r.rump_alpha_grounded;
    b.b_frob_ub = r.b_frob_ub_indep;
    b.r_max = r.r_max_indep;
    b.solver_gap_iso_bound = r.gap_iso_indep;
    b.solver_free_grad_frob = r.free_grad_frob_indep;
    b.solver_primal_cost = r.primal_cost_indep;
    b.solver_primal_cost_lo = r.primal_cost_lo_indep;
    b.solver_primal_cost_hi = r.primal_cost_hi_indep;
    b.solver_dual_lower_bound = r.dual_bound_indep;
    b.solver_gap_bound = r.primal_dual_gap_indep;
    b.solver_relative_gap = r.relative_gap_indep;
    b.solver_rel_gap_defined = r.rel_gap_defined_indep;
    b.solver_kkt_residual = r.kkt_residual_indep;
    r
}

#[test]
fn v25_a01_a02_canonical_kkt_and_antisymmetric_ba_rejection() {
    // A-01 translation: bar_g(t)=2+2||t||^2 => ||grad_t bar_g||/3 = 4*t/3.
    let mut b_tr = clean_two_node_bundle("v25_a01_trans");
    b_tr.allow_abs_zero_gate = false;
    b_tr.solver_cert_gate_kind = "relative_5pct".to_string();
    b_tr.grounded_mu_lb = 0.25;
    b_tr.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b_tr.t_hat[1] = [2.0_f64.powi(-11), 0.0, 0.0];
    let r_pass = fill_grounded_ref(&mut b_tr);
    assert!(
        (r_pass.kkt_residual_indep - (2.0_f64.powi(-9) / 3.0)).abs() < 1.0e-12
            && r_pass.independent_certified,
        "A-01 t1=2^-11 must yield canonical KKT 2^-9/3=6.51e-4 < 1e-3 and certify, got {}",
        r_pass.kkt_residual_indep
    );
    b_tr.t_hat[1] = [2.0_f64.powi(-10), 0.0, 0.0];
    let r_refuse = verify_cert_bundle_struct(&b_tr).expect("a01 refuse");
    assert!(
        (r_refuse.kkt_residual_indep - (2.0_f64.powi(-8) / 3.0)).abs() < 1.0e-12
            && !r_refuse.independent_certified,
        "A-01 t1=2^-10 must yield canonical KKT 2^-8/3=1.302e-3 > 1e-3 and refuse, got {}",
        r_refuse.kkt_residual_indep
    );

    // A-01 rotation Frobenius factor 8*s^2 (not 16*s^2): on symmetric A-02 control at d=0.6*2^-10,
    // exact Frobenius KKT = 4d/3 = 7.8125e-4 < 1e-3 (passes), whereas buggy 16*s^2 gives 1.105e-3 (fails).
    let d_rot = 0.6 * 2.0_f64.powi(-10);
    let mut b_rot = clean_two_node_bundle("v25_a01_rot_frob");
    b_rot.allow_abs_zero_gate = false;
    b_rot.solver_cert_gate_kind = "relative_5pct".to_string();
    b_rot.grounded_mu_lb = 0.25;
    b_rot.edges = vec![WireBaEdge {
        i: 0, j: 1, rot: id3(), trans: [0.0, 0.0, 0.0], kappa: 1.0, tau: 1.0,
    }];
    b_rot.ba_pairs = vec![WireBaPair {
        i: 0,
        k: 1,
        c_ik: 2.0_f64.powi(33),
        p_i: [0.0, 0.0, 4096.0],
        q_k: [0.0, 0.0, 4096.0],
        s_ik: [[0.0, d_rot, 0.0], [-d_rot, 0.0, 0.0], [0.0, 0.0, 2.0 * d_rot]],
        h_ii: [[d_rot, 0.0, 0.0], [0.0, d_rot, 0.0], [0.0, 0.0, 2.0 * d_rot]],
        h_kk: [[d_rot, 0.0, 0.0], [0.0, d_rot, 0.0], [0.0, 0.0, 2.0 * d_rot]],
    }];
    b_rot.lambda_r = vec![
        [[d_rot, 0.0, 0.0], [0.0, d_rot, 0.0], [0.0, 0.0, 0.0]],
        [[d_rot, 0.0, 0.0], [0.0, d_rot, 0.0], [0.0, 0.0, 0.0]],
    ];
    let r_rot = verify_cert_bundle_struct(&b_rot).expect("a01 rot");
    assert!(
        (r_rot.kkt_residual_indep - (4.0 * d_rot / 3.0)).abs() < 1.0e-10
            && r_rot.kkt_residual_indep < 1.0e-3,
        "A-01 canonical SO(3) Frobenius KKT at d=0.6*2^-10 must be 4d/3=7.8125e-4 < 1e-3, got {}",
        r_rot.kkt_residual_indep
    );

    // A-02 exact counterexample: antisymmetric H_00 = D+A (and separately H_11 = D-A) at d=2^-10 MUST fail schema!
    let d = 2.0_f64.powi(-10);
    let mut b_asym_ii = b_rot.clone();
    b_asym_ii.sequence = "v25_a02_asym_ba_ii".to_string();
    b_asym_ii.ba_pairs[0].s_ik = [[0.0, d, 0.0], [-d, 0.0, 0.0], [0.0, 0.0, 2.0 * d]];
    b_asym_ii.ba_pairs[0].h_ii = [[d, d, 0.0], [-d, d, 0.0], [0.0, 0.0, 2.0 * d]];
    b_asym_ii.ba_pairs[0].h_kk = [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, 2.0 * d]];
    b_asym_ii.lambda_r = vec![
        [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, 0.0]],
        [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, 0.0]],
    ];
    let r_asym_ii = verify_cert_bundle_struct(&b_asym_ii).expect("a02 asym ii");
    assert!(
        !r_asym_ii.schema_valid && !r_asym_ii.independent_pass,
        "A-02 antisymmetric H_ii alone MUST be rejected by exact symmetry check!"
    );
    let mut b_asym = b_asym_ii.clone();
    b_asym.sequence = "v25_a02_asym_ba".to_string();
    b_asym.ba_pairs[0].h_kk = [[d, -d, 0.0], [d, d, 0.0], [0.0, 0.0, 2.0 * d]];
    let r_asym = verify_cert_bundle_struct(&b_asym).expect("a02 asym");
    assert!(
        !r_asym.schema_valid && !r_asym.independent_pass,
        "A-02 antisymmetric H_ii/H_kk MUST be rejected by exact symmetry check!"
    );
    // Symmetric control at d=2^-10 passes schema and refuses on canonical KKT 4d/3 = 1.302e-3 > 1e-3!
    b_asym.ba_pairs[0].h_ii = [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, 2.0 * d]];
    b_asym.ba_pairs[0].h_kk = [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, 2.0 * d]];
    let r_sym = verify_cert_bundle_struct(&b_asym).expect("a02 sym");
    assert!(
        r_sym.schema_valid
            && (r_sym.kkt_residual_indep - (4.0 * d / 3.0)).abs() < 1.0e-10
            && !r_sym.independent_certified,
        "A-02 symmetric control must pass schema and refuse on KKT 4d/3=1.302e-3, got {}",
        r_sym.kkt_residual_indep
    );
}

#[test]
fn v25_a03_a04_a06_a07_aux_bounds_states_schema_and_5pct_parity() {
    let mut b = clean_two_node_bundle("v25_base_pos");
    b.allow_abs_zero_gate = false;
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    b.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b.t_hat[1] = [1.0e-4, 0.0, 0.0];
    let r0 = fill_grounded_ref(&mut b);
    let r_ok = verify_cert_bundle_struct(&b).expect("v25 pos");
    assert!(r_ok.exported_bounds_consistent && r_ok.independent_pass, "v25 positive control MUST pass!");
    // A-07 exact near_degenerate_min_eig diagnostic matches exact 2^-37 eigenvalue:
    assert!(
        (r_ok.near_degenerate_min_eig - 2.0_f64.powi(-37)).abs() < 1.0e-16 && r_ok.near_degenerate_rejected,
        "near_degenerate_min_eig must equal exact 2^-37, got {}",
        r_ok.near_degenerate_min_eig
    );

    // A-03: understated or negative auxiliary bounds MUST fail!
    let mut b_ra0 = b.clone();
    b_ra0.rump_alpha = 0.0;
    assert!(!verify_cert_bundle_struct(&b_ra0).expect("ra0").exported_bounds_consistent, "rump_alpha=0 MUST fail!");
    let mut b_bf0 = b.clone();
    b_bf0.b_frob_ub = 0.0;
    assert!(!verify_cert_bundle_struct(&b_bf0).expect("bf0").exported_bounds_consistent, "b_frob_ub=0 MUST fail!");
    let mut b_rm0 = b.clone();
    b_rm0.r_max = 0;
    assert!(!verify_cert_bundle_struct(&b_rm0).expect("rm0").exported_bounds_consistent, "r_max=0 MUST fail!");
    let mut b_iso0 = b.clone();
    b_iso0.solver_gap_iso_bound = 0.0;
    assert!(!verify_cert_bundle_struct(&b_iso0).expect("iso0").exported_bounds_consistent, "gap_iso=0 MUST fail!");
    let mut b_fg0 = b.clone();
    b_fg0.solver_free_grad_frob = 0.0;
    assert!(!verify_cert_bundle_struct(&b_fg0).expect("fg0").exported_bounds_consistent, "free_grad_frob=0 MUST fail!");
    let mut b_bfneg = b.clone();
    b_bfneg.b_frob_ub = -1.0;
    assert!(!verify_cert_bundle_struct(&b_bfneg).expect("bfneg").exported_bounds_consistent, "b_frob_ub=-1 MUST fail!");

    // A-04: contradictory grounded+shifted states and fabricated sentinel on SPD bundle MUST fail!
    let mut b_mix1 = b.clone();
    b_mix1.shift_eps = 1.0e-8;
    assert!(!verify_cert_bundle_struct(&b_mix1).expect("mix1").exported_bounds_consistent, "Grounded+shift_eps>0 MUST fail!");
    let mut b_mix2 = b_mix1.clone();
    b_mix2.solver_grounded_zero_ok = false;
    assert!(!verify_cert_bundle_struct(&b_mix2).expect("mix2").exported_bounds_consistent, "shift_eps>0 with mu>0 MUST fail!");
    let mut b_fab_sent = b.clone();
    b_fab_sent.solver_certified = false;
    b_fab_sent.solver_cert_gate_kind = "uncertified".to_string();
    b_fab_sent.grounded_mu_lb = 0.0;
    b_fab_sent.solver_grounded_zero_ok = false;
    b_fab_sent.shift_eps = 0.0;
    b_fab_sent.delta_h = 1.0e300;
    b_fab_sent.solver_gap_iso_bound = 1.0e300;
    b_fab_sent.solver_gap_bound = 1.0e300;
    b_fab_sent.solver_relative_gap = 1.0e300;
    b_fab_sent.solver_rel_gap_defined = false;
    b_fab_sent.solver_dual_lower_bound = 0.0;
    let r_fab = verify_cert_bundle_struct(&b_fab_sent).expect("fab sent");
    assert!(!r_fab.exported_bounds_consistent && !r_fab.unavailable_gap_sentinel, "Fabricated sentinel on SPD bundle MUST fail!");

    // A-04 exact sentinel 1e300 (reject 1e299):
    let mut b_s = b_fab_sent.clone();
    b_s.lambda_r[1] = [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]];
    let rs = verify_cert_bundle_struct(&b_s).expect("s ref");
    b_s.rump_alpha = rs.rump_alpha_grounded;
    b_s.mat_assembly_err = rs.mat_assembly_err_indep;
    b_s.b_frob_ub = rs.b_frob_ub_indep;
    b_s.r_max = rs.r_max_indep;
    b_s.solver_free_grad_frob = rs.free_grad_frob_indep;
    b_s.solver_kkt_residual = rs.kkt_residual_indep;
    assert!(verify_cert_bundle_struct(&b_s).expect("s ok").unavailable_gap_sentinel, "Legit exact 1e300 sentinel MUST pass!");
    let mut b_s_gap = b_s.clone();
    b_s_gap.solver_gap_bound = 1.0e299;
    assert!(!verify_cert_bundle_struct(&b_s_gap).expect("s gap 1e299").schema_valid, "Sentinel solver_gap_bound=1e299 MUST fail schema!");
    let mut b_s_gap_norm = b_s.clone();
    b_s_gap_norm.solver_gap_bound = 1.0;
    let r_sn = verify_cert_bundle_struct(&b_s_gap_norm).expect("s gap 1.0");
    assert!(r_sn.schema_valid && !r_sn.exported_bounds_consistent, "Sentinel solver_gap_bound=1.0 MUST fail exact == 1e300 check!");
    let mut b_s_rel = b_s.clone();
    b_s_rel.solver_relative_gap = 1.0e299;
    assert!(!verify_cert_bundle_struct(&b_s_rel).expect("s rel 1e299").schema_valid, "Sentinel solver_relative_gap=1e299 MUST fail schema!");

    // A-06: missing dropped_lms_pair_cap JSON key & sub-H1 rump_alpha=1e-50 MUST fail!
    let mut b_ra50 = b.clone();
    b_ra50.rump_alpha = 1.0e-50;
    assert!(!verify_cert_bundle_struct(&b_ra50).expect("ra50").schema_valid, "rump_alpha=1e-50 MUST fail schema!");
    let mut jv = serde_json::to_value(&b).expect("jv");
    jv.as_object_mut().expect("obj").remove("dropped_lms_pair_cap");
    let tmp = std::env::temp_dir().join("certivio_v25_missing_dropped_lms.json");
    std::fs::write(&tmp, serde_json::to_string(&jv).expect("ser")).expect("w");
    let r_miss = crate::cert_audit::verify_cert_bundle_file(&tmp).expect("miss");
    let _ = std::fs::remove_file(&tmp);
    assert!(!r_miss.schema_valid, "Omitted dropped_lms_pair_cap MUST fail deserialization!");

    // A-07: exact 5% gate rejects binary64 0.05 (> 5/100 in R) and accepts 0.05_f64.next_down()!
    let mut b_05 = b.clone();
    b_05.solver_relative_gap = 0.05_f64;
    assert!(!verify_cert_bundle_struct(&b_05).expect("0.05").exported_bounds_consistent, "Binary64 0.05 (> 5/100) MUST fail!");
    b_05.solver_relative_gap = 0.05_f64.next_down();
    assert!(verify_cert_bundle_struct(&b_05).expect("0.05dn").exported_bounds_consistent, "0.05.next_down() (< 5/100) MUST pass!");

    // A-07: uncertified finite-gap bundle with solver_relative_gap=1e300 MUST fail!
    let mut b_u = b.clone();
    b_u.t_hat[1] = [0.2, 0.0, 0.0];
    b_u.solver_certified = false;
    b_u.solver_cert_gate_kind = "uncertified".to_string();
    let _ = fill_grounded_ref(&mut b_u);
    assert!(verify_cert_bundle_struct(&b_u).expect("u ok").finite_gap_verified);
    b_u.solver_relative_gap = 1.0e300;
    assert!(!verify_cert_bundle_struct(&b_u).expect("u 1e300").exported_bounds_consistent, "Uncert finite rel=1e300 MUST fail!");
    let _ = r0;
}

#[test]
fn v26_b01_m01_m02_m03_m04_feasible_kkt_onesided_sentinel_wire_and_rel_guards() {
    // R_hat_0 = R_hat_1 = diag(1 + 2^-11, 1, 1), t_0 = 0, t_1 = (4 + 2^-9, 0, 0),
    // two edges t_+- = (4, +-4, 0), kappa=tau=1 -> unprojected KKT=0, feasible KKT = 1/384 = 0.002604 > 1e-3!
    let mut b_b01 = clean_two_node_bundle("v26_b01_feasible_kkt");
    b_b01.allow_abs_zero_gate = false;
    b_b01.solver_cert_gate_kind = "relative_5pct".to_string();
    let r_non_orth = [[1.0 + 2.0_f64.powi(-11), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    b_b01.r_hat = vec![r_non_orth, r_non_orth];
    b_b01.t_hat = vec![[0.0, 0.0, 0.0], [4.0 + 2.0_f64.powi(-9), 0.0, 0.0]];
    b_b01.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [4.0, 4.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [4.0, -4.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    let r_b01 = verify_cert_bundle_struct(&b_b01).expect("b01 eval");
    assert!(
        r_b01.kkt_residual_indep >= (1.0 / 384.0) && !r_b01.independent_certified && !r_b01.independent_pass,
        "B-01 feasible-point KKT MUST >= 1/384 (0.002604) and refuse, got {}",
        r_b01.kkt_residual_indep
    );
    // Purely translational zero-grad-at-R_hat counterexample (grad_y=0, grad_t=0 at R_hat_0,
    // nonzero feasible grad_t over Polar(R_hat_0) ball) isolates accum_indep_grad_iv r_iv ball (M65):
    let mut b_b01_t = clean_two_node_bundle("v26_b01_trans_ball");
    b_b01_t.allow_abs_zero_gate = false;
    b_b01_t.solver_cert_gate_kind = "relative_5pct".to_string();
    b_b01_t.r_hat = vec![r_non_orth, id3()];
    b_b01_t.t_hat = vec![[0.0, 0.0, 0.0], [4.0 + 2.0_f64.powi(-9), 0.0, 0.0]];
    b_b01_t.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [4.0, 0.0, 0.0], kappa: 0.0, tau: 1.0 },
    ];
    let r_b01_t = verify_cert_bundle_struct(&b_b01_t).expect("b01 trans eval");
    assert!(
        r_b01_t.kkt_residual_indep > 1.0e-3 && !r_b01_t.independent_certified,
        "B-01 translational feasible-ball KKT MUST > 1e-3 (not 0), got {}",
        r_b01_t.kkt_residual_indep
    );

    // 2. M-01 exact 0.005% understated solver_free_grad_frob MUST fail one-sided dominance!
    let mut b_pos = clean_two_node_bundle("v26_m01_onesided_fg");
    b_pos.allow_abs_zero_gate = false;
    b_pos.solver_cert_gate_kind = "relative_5pct".to_string();
    b_pos.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b_pos.t_hat[1] = [1.0e-4, 0.0, 0.0];
    let r_p = fill_grounded_ref(&mut b_pos);
    let r_ok = verify_cert_bundle_struct(&b_pos).expect("m01 pos");
    assert!(r_ok.exported_bounds_consistent && r_ok.independent_pass, "M-01 positive control MUST pass!");
    let mut b_fg_lo = b_pos.clone();
    b_fg_lo.solver_free_grad_frob = r_p.free_grad_frob_indep * 0.999_95;
    assert!(
        !verify_cert_bundle_struct(&b_fg_lo).expect("m01 fg low").exported_bounds_consistent,
        "M-01 0.005% understated solver_free_grad_frob MUST fail one-sided dominance!"
    );

    // 3. M-02 shifted-capable bundle (lambda_r[1]=1e-6*I with kappa=0 -> grounded 1e-9 FAILS,
    //    shifted 1e-5 in AUDIT_SHIFT_LADDER SUCCEEDS) MUST NOT accept an unavailable-gap sentinel (M67)!
    let mut b_m02 = clean_two_node_bundle("v26_m02_shifted_sentinel");
    b_m02.allow_abs_zero_gate = false;
    b_m02.solver_certified = false;
    b_m02.solver_cert_gate_kind = "uncertified".to_string();
    b_m02.solver_grounded_zero_ok = false;
    b_m02.grounded_mu_lb = 0.0;
    b_m02.shift_eps = 0.0;
    b_m02.edges[0].kappa = 0.0;
    b_m02.edges[0].tau = 1.0;
    b_m02.lambda_r[1] = [[1.0e-6, 0.0, 0.0], [0.0, 1.0e-6, 0.0], [0.0, 0.0, 1.0e-6]];
    let r_m02_ref = verify_cert_bundle_struct(&b_m02).expect("m02 ref");
    assert_eq!(
        r_m02_ref.rump_grounded_zero_spd,
        Some(false),
        "M-02 fixture MUST fail grounded SPD so only shifted ladder rejects sentinel!"
    );
    b_m02.rump_alpha = r_m02_ref.rump_alpha_grounded;
    b_m02.mat_assembly_err = r_m02_ref.mat_assembly_err_indep;
    b_m02.b_frob_ub = r_m02_ref.b_frob_ub_indep;
    b_m02.r_max = r_m02_ref.r_max_indep;
    b_m02.delta_feas = r_m02_ref.delta_feas_indep;
    b_m02.delta_h = 1.0e300;
    b_m02.solver_gap_iso_bound = 1.0e300;
    b_m02.solver_gap_bound = 1.0e300;
    b_m02.solver_relative_gap = 1.0e300;
    b_m02.solver_rel_gap_defined = false;
    b_m02.solver_dual_lower_bound = 0.0;
    b_m02.solver_free_grad_frob = r_m02_ref.free_grad_frob_indep;
    b_m02.solver_kkt_residual = r_m02_ref.kkt_residual_indep;
    let r_m02 = verify_cert_bundle_struct(&b_m02).expect("m02 sentinel");
    assert!(
        !r_m02.unavailable_gap_sentinel && !r_m02.exported_bounds_consistent,
        "M-02 shifted-capable bundle MUST reject unavailable-gap sentinel!"
    );

    // 4. M-03 wire-schema parity (duplicate unknown keys, positional root/edge arrays) + sub-H1 free_grad
    let raw_ok = serde_json::to_string(&b_pos).expect("ser ok");
    assert!(
        verify_cert_bundle_json_str(&raw_ok, "ok").expect("ok json").independent_pass,
        "M-03 canonical object JSON MUST pass!"
    );
    let raw_dup_unk = format!("{}, \"extra\": 1, \"extra\": 2}}", &raw_ok[..raw_ok.len() - 1]);
    assert!(
        !verify_cert_bundle_json_str(&raw_dup_unk, "dup_unk").expect("dup unk").schema_valid,
        "M-03 duplicate unknown keys MUST be rejected!"
    );
    let raw_pos_root = "[\"pos_root\",2,false,1.0,[0,0,0],[],[],[],[],[],[],[0,0,-1],[],0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,false,0.0,false,\"uncertified\",false,false,0]";
    assert!(
        !verify_cert_bundle_json_str(raw_pos_root, "pos_root").expect("pos root").schema_valid,
        "M-03 positional JSON array for root bundle MUST be rejected!"
    );
    let mut jv_edge = serde_json::to_value(&b_pos).expect("jv edge");
    jv_edge["edges"] = serde_json::json!([[0, 1, id3(), [1.0, 0.0, 0.0], 1.0, 1.0]]);
    let raw_pos_edge = serde_json::to_string(&jv_edge).expect("ser edge");
    assert!(
        !verify_cert_bundle_json_str(&raw_pos_edge, "pos_edge").expect("pos edge").schema_valid,
        "M-03 positional JSON array for edge MUST be rejected!"
    );
    let mut b_subh1 = clean_two_node_bundle("v26_m03_subh1_fg");
    let _ = fill_grounded_ref(&mut b_subh1);
    assert!(verify_cert_bundle_struct(&b_subh1).expect("subh1 pos").schema_valid);
    b_subh1.solver_free_grad_frob = 1.0e-50;
    assert!(
        !verify_cert_bundle_struct(&b_subh1).expect("subh1 fg").schema_valid,
        "M-03 sub-H1 solver_free_grad_frob=1e-50 MUST fail schema!"
    );

    // 5. M-04 exact finite-gap 1e300 bypass via solver_primal_cost_lo=0 on positive-primal bundle MUST fail!
    let mut b_m04 = b_pos.clone();
    b_m04.t_hat[1] = [0.2, 0.0, 0.0];
    b_m04.solver_certified = false;
    b_m04.solver_cert_gate_kind = "uncertified".to_string();
    let _ = fill_grounded_ref(&mut b_m04);
    assert!(verify_cert_bundle_struct(&b_m04).expect("m04 pos").finite_gap_verified);
    b_m04.solver_primal_cost_lo = 0.0;
    b_m04.solver_dual_lower_bound = -1.0;
    b_m04.solver_relative_gap = 1.0e300;
    b_m04.solver_rel_gap_defined = false;
    let r_m04 = verify_cert_bundle_struct(&b_m04).expect("m04 bypass");
    assert!(
        !r_m04.exported_bounds_consistent && !r_m04.finite_gap_verified,
        "M-04 finite-gap 1e300 via solver_primal_cost_lo=0 MUST fail!"
    );
    // Genuine shifted finite-gap with P_lo=P_hi=0 and nonzero gap: rel_gap_defined=false, rel=0 passes;
    // setting rel_gap_defined=true MUST fail (isolates M70)!
    let mut b_sh0 = b_m02.clone();
    b_sh0.shift_eps = 1.0e-5;
    let r_sh0_ref = verify_cert_bundle_struct(&b_sh0).expect("sh0 ref");
    b_sh0.rump_alpha = r_sh0_ref.rump_alpha_full.expect("shifted alpha");
    b_sh0.mat_assembly_err = r_sh0_ref.mat_assembly_err_indep;
    b_sh0.b_frob_ub = r_sh0_ref.b_frob_ub_indep;
    b_sh0.r_max = r_sh0_ref.r_max_indep;
    b_sh0.delta_feas = r_sh0_ref.delta_feas_indep;
    b_sh0.solver_primal_cost = r_sh0_ref.primal_cost_indep;
    b_sh0.solver_primal_cost_lo = r_sh0_ref.primal_cost_lo_indep;
    b_sh0.solver_primal_cost_hi = r_sh0_ref.primal_cost_hi_indep;
    b_sh0.solver_free_grad_frob = r_sh0_ref.free_grad_frob_indep;
    b_sh0.solver_kkt_residual = r_sh0_ref.kkt_residual_indep;
    b_sh0.solver_gap_bound = r_sh0_ref.primal_dual_gap_indep;
    b_sh0.solver_dual_lower_bound = r_sh0_ref.dual_bound_indep;
    b_sh0.solver_relative_gap = 0.0;
    b_sh0.solver_rel_gap_defined = false;
    assert!(
        verify_cert_bundle_struct(&b_sh0).expect("sh0 pos").finite_gap_verified,
        "Shifted P_lo=0 finite-gap with solver_rel_gap_defined=false, rel=0 MUST pass!"
    );
    b_sh0.solver_rel_gap_defined = true;
    assert!(
        !verify_cert_bundle_struct(&b_sh0).expect("sh0 def true").exported_bounds_consistent,
        "M-04 shifted P_lo=0 nonzero gap with solver_rel_gap_defined=true MUST fail!"
    );
}

#[test]
fn v27_closes_zero_grav_free_grad_invalid_polar_sentinel_and_syn_u16_wrap() {
    // 1. A26-M02: Gravity free-gradient component `-lambda_g * y_g` MUST NOT vanish when all gamma_i == 0!
    let mut b_zg = clean_two_node_bundle("v27_zero_grav_fg");
    b_zg.has_gravity = true;
    b_zg.g_gamma = vec![0.0, 0.0];
    b_zg.y_grav = [0.0, 0.0, -1.0];
    b_zg.lambda_g = -5.0e-12;
    let r_zg = verify_cert_bundle_struct(&b_zg).expect("zero grav fg");
    assert!(
        r_zg.free_grad_frob_indep >= 5.0e-12,
        "A26-M02 free_grad_frob_indep must include |-lambda_g * y_g| >= 5e-12 even when gamma_i == 0, got {}",
        r_zg.free_grad_frob_indep
    );
    b_zg.solver_free_grad_frob = 1.0e-14;
    let r_zg_under = verify_cert_bundle_struct(&b_zg).expect("zero grav under");
    assert!(
        !r_zg_under.exported_bounds_consistent,
        "A26-M02 understated solver_free_grad_frob=1e-14 on zero-gamma active gravity MUST fail!"
    );

    // 2. A26-M04: Reflected anchor R_hat_0 = diag(-1, 1, 1) on grounded-SPD graph MUST NOT pass as sentinel!
    let mut b_ref = clean_two_node_bundle("v27_reflected_polar_sentinel");
    b_ref.r_hat[0] = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    b_ref.allow_abs_zero_gate = false;
    b_ref.solver_certified = false;
    b_ref.solver_cert_gate_kind = "uncertified".to_string();
    b_ref.solver_grounded_zero_ok = false;
    b_ref.grounded_mu_lb = 0.0;
    b_ref.shift_eps = 0.0;
    let r_ref0 = verify_cert_bundle_struct(&b_ref).expect("ref0");
    b_ref.rump_alpha = r_ref0.rump_alpha_grounded;
    b_ref.mat_assembly_err = r_ref0.mat_assembly_err_indep;
    b_ref.b_frob_ub = r_ref0.b_frob_ub_indep;
    b_ref.r_max = r_ref0.r_max_indep;
    b_ref.delta_feas = 1.0e300;
    b_ref.delta_h = 1.0e300;
    b_ref.solver_gap_iso_bound = 1.0e300;
    b_ref.solver_gap_bound = 1.0e300;
    b_ref.solver_relative_gap = 1.0e300;
    b_ref.solver_rel_gap_defined = false;
    b_ref.solver_dual_lower_bound = 0.0;
    b_ref.solver_free_grad_frob = r_ref0.free_grad_frob_indep;
    b_ref.solver_kkt_residual = 1.0e300;
    let r_ref = verify_cert_bundle_struct(&b_ref).expect("ref sentinel");
    assert!(
        !r_ref.polar_feasible_ok && !r_ref.unavailable_gap_sentinel && !r_ref.exported_bounds_consistent,
        "A26-M04 invalid reflected polar candidate MUST NOT pass as unavailable_gap_sentinel!"
    );

    // 3. A26-M05: Synthetic Rust API MUST reject (65536_usize, 1_usize) BEFORE narrowing `as u16` -> (0, 1)!
    let mut ba = rp_vision::CertBaSe3Certifier::new();
    let mut ldlt = rp_vision::se3_ldlt::SparseRealSe3Ldlt::new();
    let p1 = rp_domain::Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        .expect("p1");
    let poses = [rp_domain::Pose3::identity(), p1];
    let bad_edges = [(65_536_usize, 1_usize, p1, 1.0, 1.0)];
    let c_wrap = ba.certify_synthetic_stereo_ba(&poses, &bad_edges, &[], None, &mut ldlt);
    assert!(
        !c_wrap.certified_global_optimal && c_wrap.node_count == 0,
        "A26-M05 synthetic API MUST reject wrapped edge index 65536_usize before narrowing or running kernels!"
    );

    // 4. A26-m02: Synthetic Rust API MUST reject post-scale H1 underflow (k=1e-30, tau=1e30 -> k/w_scale ~ 7.89e-61 < 1e-40) BEFORE solver kernels!
    let uf_edges = [(0_usize, 1_usize, p1, 1.0e-30, 1.0e30)];
    let c_uf = ba.certify_synthetic_stereo_ba(&poses, &uf_edges, &[], None, &mut ldlt);
    assert!(
        !c_uf.certified_global_optimal && c_uf.node_count == 0,
        "A26-m02 synthetic API MUST reject post-scale H1 weight underflow below 1e-40 before running kernels!"
    );
}

#[test]
fn v28_closes_asym_lambda_r_raw_h1_cap_stale_cert_and_se3_wrap() {
    // 1. A27-M01: Asymmetric lambda_r MUST fail schema validation!
    let mut b_asym = clean_two_node_bundle("v28_a27m01_asym_lambda_r");
    b_asym.lambda_r[1] = [[0.0, 1.0e6, 0.0], [-1.0e6, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let r_asym = verify_cert_bundle_struct(&b_asym).expect("asym lambda_r");
    assert!(!r_asym.schema_valid && !r_asym.independent_pass, "A27-M01 asymmetric lambda_r MUST fail schema!");
    // 2. A27-M02: (a) 4,097 edges MUST fail capacity cap; (b) w_scale=2^132, tau=2.0 (raw 2^133 > 1e40) MUST fail!
    let mut b_cap = clean_two_node_bundle("v28_a27m02_4097_edges");
    b_cap.edges = vec![WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 }; 4097];
    let r_cap = verify_cert_bundle_struct(&b_cap).expect("4097 edges");
    assert!(!r_cap.schema_valid && !r_cap.independent_pass, "A27-M02 >4096 edges MUST fail schema capacity cap!");
    let mut b_rawh1 = clean_two_node_bundle("v28_a27m02_raw_h1_weight");
    b_rawh1.w_scale = 2.0_f64.powi(132);
    b_rawh1.edges = vec![WireBaEdge { i: 0, j: 1, rot: id3(), trans: [0.0, 0.0, 0.0], kappa: 1.0, tau: 2.0 }];
    let r_rawh1 = verify_cert_bundle_struct(&b_rawh1).expect("raw h1 weight");
    assert!(!r_rawh1.schema_valid && !r_rawh1.independent_pass, "A27-M02 raw weight w*w_scale=2^133 > 1e40 MUST fail!");
    // 3. A27-M04 & A27-m03 #3: Failed certify_synthetic_stereo_ba MUST invalidate last_cert; Stage-A schur_err == 0 on edge-only!
    let mut ba = rp_vision::CertBaSe3Certifier::new();
    let mut ldlt = rp_vision::se3_ldlt::SparseRealSe3Ldlt::new();
    let p1 = rp_domain::Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]).expect("p1");
    let poses = [rp_domain::Pose3::identity(), p1];
    let c_ok = ba.certify_synthetic_stereo_ba(&poses, &[(0_usize, 1_usize, p1, 10.0, 10.0)], &[], None, &mut ldlt);
    let snap_ok = ba.export_problem_snapshot().expect("Positive A27-M04 control must export");
    assert!(c_ok.certified_global_optimal, "Positive A27-M04 control must certify");
    let wire_ok = crate::cert_audit::snapshot_to_wire_bundle("v28_a27m01_sym_fg_parity", &snap_ok);
    let r_ok = verify_cert_bundle_struct(&wire_ok).expect("sym fg parity");
    assert!(r_ok.exported_bounds_consistent && r_ok.independent_pass, "Symmetric lambda_r must not suffer spurious 2-ULP free_grad widening!");
    assert!(c_ok.schur_assembly_err == 0.0 && c_ok.total_assembly_err > 0.0, "A27-m03 Stage-A vs total assembly error");
    let c_fail = ba.certify_synthetic_stereo_ba(&poses, &[(0_usize, 1_usize, p1, 1.0e-30, 1.0e30)], &[], None, &mut ldlt);
    assert!(!c_fail.certified_global_optimal && c_fail.node_count == 0);
    assert!(ba.export_problem_snapshot().is_none(), "A27-M04 export_problem_snapshot() MUST return None after failure!");
    // 4. A27-m03 #1/#2: Unshifted dim_full == dim_grounded + 3; zero-gamma active gravity unprojected_half_grad >= 5e-12
    let mut b_zg = clean_two_node_bundle("v28_a27m03_dim_and_halfgrad");
    b_zg.has_gravity = true;
    b_zg.g_gamma = vec![0.0, 0.0];
    b_zg.y_grav = [0.0, 0.0, -1.0];
    b_zg.lambda_g = -5.0e-12;
    let r_zg = verify_cert_bundle_struct(&b_zg).expect("a27m03 zg");
    assert_eq!(r_zg.dim_full, r_zg.dim_grounded + 3, "A27-m03 dim_full must equal dim_grounded + 3");
    assert!(r_zg.unprojected_half_grad_frob_indep >= 5.0e-12, "A27-m03 zero-gamma half-grad >= 5e-12, got {}", r_zg.unprojected_half_grad_frob_indep);
    // 5. A27-m05: Sibling CertSe3Certifier::certify_synthetic_se3 MUST reject wrapped index 65536_usize!
    let mut se3 = rp_vision::CertSe3Certifier::new();
    let rots3 = [nalgebra::Matrix3::identity(); 3];
    let bad_se3_edges = [
        (65_536_usize, 1_usize, nalgebra::Matrix3::identity(), nalgebra::Vector3::new(1.0, 0.0, 0.0), 10.0, 10.0),
        (1_usize, 2_usize, nalgebra::Matrix3::identity(), nalgebra::Vector3::new(1.0, 0.0, 0.0), 10.0, 10.0),
    ];
    let c_se3 = se3.certify_synthetic_se3(&rots3, &bad_se3_edges, None, 0);
    assert!(!c_se3.certified_global_optimal && c_se3.node_count == 0, "A27-m05 certify_synthetic_se3 MUST reject 65536_usize!");
}
