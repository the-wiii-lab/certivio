#![allow(clippy::expect_used)]

use crate::cert_audit::{WireBaEdge, WireBaPair, WireCertBaBundle, verify_cert_bundle_struct};

pub(crate) fn id3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn m10_rejects_nonzero_anchor_translation_t0() {
    let b = WireCertBaBundle {
        sequence: "m10_nonzero_t0".to_string(),
        n: 2,
        has_gravity: false,
        w_scale: 1.0,
        p0_w: [0.0, 0.0, 0.0],
        edges: vec![WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [1.0, 0.0, 0.0],
            kappa: 1.0,
            tau: 1.0,
        }],
        ba_pairs: Vec::new(),
        g_cam: vec![[0.0, 0.0, -1.0]; 2],
        g_gamma: vec![0.0; 2],
        r_hat: vec![id3(), id3()],
        t_hat: vec![[5.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        y_grav: [0.0, 0.0, -1.0],
        lambda_r: vec![[[0.0; 3]; 3]; 2],
        lambda_g: 0.0,
        shift_eps: 0.0,
        rump_alpha: 0.0,
        schur_assembly_err: 0.0,
        mat_assembly_err: 0.0,
        delta_feas: 0.0,
        delta_h: 0.0,
        b_frob_ub: 0.0,
        r_max: 0,
        grounded_mu_lb: 1.0e-8,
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
        solver_certified: true,
        solver_cert_gate_kind: "relative_5pct".to_string(),
        allow_abs_zero_gate: false,
        solver_grounded_zero_ok: true,
        dropped_lms_pair_cap: 0,
    };
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(!res.schema_valid && !res.independent_pass);
}

#[test]
fn b4_shifted_verifier_accounts_for_polar_feasibility_defect() {
    let mut r1 = id3();
    r1[0][0] = 1.005;
    r1[1][1] = 1.005;
    r1[2][2] = 1.005;
    let b = WireCertBaBundle {
        sequence: "b4_shifted_polar".to_string(),
        n: 2,
        has_gravity: false,
        w_scale: 1.0,
        p0_w: [0.0, 0.0, 0.0],
        edges: vec![WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [0.0, 0.0, 0.0],
            kappa: 100.0,
            tau: 1.0,
        }],
        ba_pairs: Vec::new(),
        g_cam: vec![[0.0, 0.0, -1.0]; 2],
        g_gamma: vec![0.0; 2],
        r_hat: vec![r1, r1],
        t_hat: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        y_grav: [0.0, 0.0, -1.0],
        lambda_r: vec![[[0.0; 3]; 3]; 2],
        lambda_g: 0.0,
        shift_eps: 1.0e-4,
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
        solver_certified: true,
        solver_cert_gate_kind: "relative_5pct".to_string(),
        allow_abs_zero_gate: false,
        solver_grounded_zero_ok: false,
        dropped_lms_pair_cap: 0,
    };
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(res.schema_valid && res.rump_full_spd == Some(true));
    assert!(
        res.primal_dual_gap_indep > 2.0e-2,
        "B4 shifted gap must include full polar feasibility quadratic slack (>2e-2 vs ~6e-4 trace only), got {}",
        res.primal_dual_gap_indep
    );
}

#[test]
fn m5_rejects_tiny_1e_10_problem_with_100pct_true_relative_gap() {
    let b = WireCertBaBundle {
        sequence: "m5_tiny_100pct".to_string(),
        n: 2,
        has_gravity: false,
        w_scale: 1.0,
        p0_w: [0.0, 0.0, 0.0],
        edges: vec![WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [0.0, 0.0, 0.0],
            kappa: 1.0,
            tau: 1.0,
        }],
        ba_pairs: Vec::new(),
        g_cam: vec![[0.0, 0.0, -1.0]; 2],
        g_gamma: vec![0.0; 2],
        r_hat: vec![id3(), id3()],
        t_hat: vec![[0.0, 0.0, 0.0], [1.0e-5, 0.0, 0.0]],
        y_grav: [0.0, 0.0, -1.0],
        lambda_r: vec![[[0.0; 3]; 3]; 2],
        lambda_g: 0.0,
        shift_eps: 0.0,
        rump_alpha: 0.0,
        schur_assembly_err: 0.0,
        mat_assembly_err: 0.0,
        delta_feas: 0.0,
        delta_h: 0.0,
        b_frob_ub: 0.0,
        r_max: 0,
        grounded_mu_lb: 1.0e-8,
        solver_free_grad_frob: 1.0e-5,
        solver_primal_cost: 1.0e-10,
        solver_primal_cost_lo: 1.0e-10,
        solver_primal_cost_hi: 1.0e-10,
        solver_dual_lower_bound: 0.0,
        solver_gap_bound: 1.0e-10,
        solver_gap_iso_bound: 1.0e-2,
        solver_relative_gap: 1.0,
        solver_rel_gap_defined: true,
        solver_kkt_residual: 0.0,
        solver_certified: false,
        solver_cert_gate_kind: "uncertified".to_string(),
        allow_abs_zero_gate: false,
        solver_grounded_zero_ok: true,
        dropped_lms_pair_cap: 0,
    };
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(res.schema_valid);
    assert!(
        res.relative_gap_indep >= 1.0,
        "M5 true relative gap must be >= 100%, got {}",
        res.relative_gap_indep
    );
    assert!(
        !res.independent_pass,
        "M5 100% relative gap MUST be rejected (not hidden behind max(P,1e-6))!"
    );
}

#[test]
fn m9_serde_json_float_roundtrip_bit_exact() {
    let orig = f64::from_bits(0x3d77_5c24_f1be_752c);
    let s = serde_json::to_string(&orig).expect("serialize f64");
    let back: f64 = serde_json::from_str(&s).expect("deserialize f64");
    assert_eq!(
        orig.to_bits(),
        back.to_bits(),
        "serde_json float_roundtrip MUST preserve all 64 IEEE-754 bits!"
    );
}

pub(crate) fn clean_two_node_bundle(name: &str) -> WireCertBaBundle {
    WireCertBaBundle {
        sequence: name.to_string(),
        n: 2,
        has_gravity: false,
        w_scale: 1.0,
        p0_w: [0.0, 0.0, 0.0],
        edges: vec![WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [0.0, 0.0, 0.0],
            kappa: 1.0,
            tau: 1.0,
        }],
        ba_pairs: Vec::new(),
        g_cam: vec![[0.0, 0.0, -1.0]; 2],
        g_gamma: vec![0.0; 2],
        r_hat: vec![id3(), id3()],
        t_hat: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        y_grav: [0.0, 0.0, -1.0],
        lambda_r: vec![[[0.0; 3]; 3]; 2],
        lambda_g: 0.0,
        shift_eps: 0.0,
        rump_alpha: 0.0,
        schur_assembly_err: 0.0,
        mat_assembly_err: 0.0,
        delta_feas: 0.0,
        delta_h: 0.0,
        b_frob_ub: 0.0,
        r_max: 0,
        grounded_mu_lb: 1.0e-8,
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
        solver_certified: true,
        solver_cert_gate_kind: "absolute_zero_residual".to_string(),
        allow_abs_zero_gate: true,
        solver_grounded_zero_ok: true,
        dropped_lms_pair_cap: 0,
    }
}

#[test]
fn v20_c1_rejects_impossible_negative_schur_block_h_ii() {
    let mut b = clean_two_node_bundle("c1_neg_schur");
    b.ba_pairs.push(WireBaPair {
        i: 0,
        k: 1,
        c_ik: 1.0,
        p_i: [0.0, 0.0, 0.0],
        q_k: [0.0, 0.0, 0.0],
        s_ik: [[0.0; 3]; 3],
        h_ii: [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        h_kk: [[0.0; 3]; 3],
    });
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        !res.schema_valid && !res.independent_pass,
        "C1 impossible H_ii=diag(-1,0,0) MUST be rejected by 7x7 PSD schema check!"
    );
}

#[test]
fn v20_c1_rejects_fabricated_exported_bounds() {
    let mut b = clean_two_node_bundle("c1_fake_bounds_neg");
    b.solver_primal_cost = 1.0e8;
    b.solver_gap_bound = -5.0;
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        !res.schema_valid && !res.exported_bounds_consistent && !res.independent_pass,
        "C1 fabricated negative gap=-5 MUST fail schema and bounds checks!"
    );
    // Valid-schema positive fabricated primal=1e8 isolates exported_bounds_consistent (M35):
    let mut b2 = clean_two_node_bundle("c1_fake_bounds_pos");
    b2.solver_primal_cost = 1.0e8;
    b2.solver_gap_bound = 0.0;
    let res2 = verify_cert_bundle_struct(&b2).expect("verifier struct pos");
    assert!(
        res2.schema_valid && !res2.exported_bounds_consistent && !res2.independent_pass,
        "C1 valid-schema fabricated primal=1e8 MUST fail exported_bounds_consistent!"
    );
}

#[test]
fn v20_c3_separates_absolute_zero_residual_from_relative_5pct() {
    let mut b = clean_two_node_bundle("c3_16edge_1e-10");
    b.edges.clear();
    for _ in 0..8 {
        b.edges.push(WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [0.0, 0.0, 0.0],
            kappa: 1.0,
            tau: 1.0,
        });
    }
    b.edges.push(WireBaEdge {
        i: 0,
        j: 1,
        rot: id3(),
        trans: [0.0, 0.0, 0.0],
        kappa: 1.0,
        tau: 0.0,
    });
    // t_1 = (sqrt(1e-10 / 8), 0, 0) gives g(Z) = 1e-10, g* = 0, rel_gap = 100%
    b.t_hat[1][0] = (1.0e-10_f64 / 8.0).sqrt();
    b.solver_primal_cost = 1.0e-10;
    b.solver_primal_cost_lo = 9.9e-11;
    b.solver_primal_cost_hi = 1.01e-10;
    b.solver_gap_bound = 1.0e-10;
    b.solver_relative_gap = 1.0;
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        !res.certified_relative_5pct && !res.independent_pass,
        "C3 16-edge 100% relative gap MUST NOT pass relative_5pct or independent_pass!"
    );
}

#[test]
fn v20_h1_rejects_underflowing_coordinate_2_pow_neg_540() {
    let mut b = clean_two_node_bundle("h1_coord_underflow");
    b.edges[0].trans = [2.0_f64.powi(-540), 0.0, 0.0];
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        !res.schema_valid && !res.independent_pass,
        "H1 coordinate v=2^-540 (v^2 underflows to 0) MUST be rejected!"
    );
}

#[test]
fn v21_c1a_rejects_tiny_negative_schur_diag_1e_12() {
    let mut b = clean_two_node_bundle("c1a_neg_1e_12");
    b.t_hat[1] = [8.0e-7, 0.0, 0.0];
    b.ba_pairs.push(WireBaPair {
        i: 0,
        k: 1,
        c_ik: 1.0,
        p_i: [0.0, 0.0, 0.0],
        q_k: [0.0, 0.0, 0.0],
        s_ik: [[0.0; 3]; 3],
        h_ii: [[-1.0e-12, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        h_kk: [[0.0; 3]; 3],
    });
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        !res.schema_valid && !res.independent_pass,
        "C1-A H_ii=diag(-1e-12, 0, 0) MUST be rejected by strict non-negative diagonal check!"
    );
}

#[test]
fn v21_c1b_rejects_fabricated_dual_gap_rel_and_translation_kkt() {
    let mut b = clean_two_node_bundle("c1b_fabricated_bounds");
    b.allow_abs_zero_gate = false;
    b.edges = vec![
        WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [1.0, 0.0, 0.0],
            kappa: 1.0,
            tau: 1.0,
        },
        WireBaEdge {
            i: 0,
            j: 1,
            rot: id3(),
            trans: [-1.0, 0.0, 0.0],
            kappa: 1.0,
            tau: 1.0,
        },
    ];
    b.t_hat[1] = [0.1, 0.0, 0.0];
    b.solver_primal_cost = 2.02;
    b.solver_primal_cost_lo = 2.02;
    b.solver_primal_cost_hi = 2.02;
    b.solver_dual_lower_bound = 2.001;
    b.solver_gap_bound = 0.0199;
    b.solver_relative_gap = 0.0;
    b.solver_kkt_residual = 0.0;
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        res.kkt_residual_indep > 0.1,
        "Complete KKT MUST include free translation gradient residual (>0.1), got {}",
        res.kkt_residual_indep
    );
    assert!(
        !res.exported_bounds_consistent && !res.independent_pass,
        "C1-B fabricated dual=2.001, gap=0.0199, rel=0 MUST be rejected!"
    );

    // Also test subtle stationary point (t_1 = 1e-4 e_1, KKT < 1e-3) with fabricated dual > d*!
    let mut b2 = b.clone();
    b2.t_hat[1] = [1.0e-4, 0.0, 0.0];
    let p_true = 2.0 + 2.0e-8;
    b2.solver_primal_cost = p_true;
    b2.solver_primal_cost_lo = p_true - 1.0e-12;
    b2.solver_primal_cost_hi = p_true + 1.0e-12;
    b2.solver_gap_bound = 1.9e-8; // strictly below true gap 2.0e-8!
    b2.solver_dual_lower_bound = 2.0 + 1.0e-9; // strictly above true optimum 2.0!
    b2.solver_relative_gap = 0.0;
    b2.solver_kkt_residual = (4.0 * (2.0e-4_f64).powi(2) / 9.0).sqrt();
    let res2 = verify_cert_bundle_struct(&b2).expect("verifier struct");
    assert!(
        res2.independent_certified,
        "Stationary graph itself is certifiable"
    );
    assert!(
        !res2.exported_bounds_consistent && !res2.independent_pass,
        "Stationary graph with understated gap=1.9e-8 / overstated dual=2+1e-9 / rel=0 MUST fail!"
    );

    // Pure understated-gap-only test (baseline passes 100%, ONLY gap lowered below gap_indep) for M38:
    let mut b3 = b2.clone();
    b3.delta_feas = res2.delta_feas_indep;
    b3.mat_assembly_err = res2.mat_assembly_err_indep;
    b3.delta_h = res2.delta_h_indep;
    b3.rump_alpha = res2.rump_alpha_grounded;
    b3.b_frob_ub = res2.b_frob_ub_indep;
    b3.r_max = res2.r_max_indep;
    b3.solver_gap_iso_bound = res2.gap_iso_indep;
    b3.solver_free_grad_frob = res2.free_grad_frob_indep;
    b3.solver_primal_cost = res2.primal_cost_indep;
    b3.solver_primal_cost_lo = res2.primal_cost_lo_indep;
    b3.solver_primal_cost_hi = res2.primal_cost_hi_indep;
    b3.solver_dual_lower_bound = res2.dual_bound_indep;
    b3.solver_gap_bound = res2.primal_dual_gap_indep;
    b3.solver_relative_gap = res2.relative_gap_indep;
    b3.solver_rel_gap_defined = res2.rel_gap_defined_indep;
    b3.solver_kkt_residual = res2.kkt_residual_indep;
    let res3_ok = verify_cert_bundle_struct(&b3).expect("verifier baseline ok");
    assert!(
        res3_ok.exported_bounds_consistent && res3_ok.independent_pass,
        "Baseline conservative bundle for M38 MUST pass independently!"
    );
    b3.solver_gap_bound = res2.primal_dual_gap_indep * 0.5;
    let res3 = verify_cert_bundle_struct(&b3).expect("verifier struct");
    assert!(
        !res3.exported_bounds_consistent && !res3.independent_pass,
        "Pure understated gap (< gap_indep) MUST be rejected even with conservative dual/rel!"
    );
}

#[test]
fn v21_h1_rejects_underflowing_r_hat_2_pow_neg_540() {
    let mut b = clean_two_node_bundle("h1_rhat_underflow");
    b.r_hat[1][0][1] = 2.0_f64.powi(-540);
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        !res.schema_valid && !res.independent_pass,
        "H1 2^-540 inside r_hat MUST be rejected!"
    );
}

#[test]
fn v21_rejects_1e_50_point_primal_enclosure_2_2() {
    let mut b = clean_two_node_bundle("v21_1e50_primal");
    b.allow_abs_zero_gate = false;
    b.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0e-40, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0e-40, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b.solver_primal_cost = 2.0;
    b.solver_primal_cost_lo = 2.0;
    b.solver_primal_cost_hi = 2.0;
    b.solver_dual_lower_bound = 2.0;
    b.solver_gap_bound = 0.0;
    b.solver_relative_gap = 0.0;
    b.solver_kkt_residual = 0.0;
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    let res = verify_cert_bundle_struct(&b).expect("verifier struct");
    assert!(
        res.primal_cost_hi_indep > 2.0,
        "Outward binary64 upper bound must exceed 2.0 for 2 + 2e-80, got {}",
        res.primal_cost_hi_indep
    );
    assert!(
        !res.exported_bounds_consistent && !res.independent_pass,
        "Point enclosure [2, 2] missing +2e-80 MUST be rejected!"
    );
}

#[test]
fn v21_stage_b_rrt_rank1_counts_offdiag_cancellation() {
    // while |r00*r10| + |r01*r11| ~ 0.02 must strictly increase mat_assembly_err_indep vs identity.
    let mut b_id = clean_two_node_bundle("m20_1_rrt_id");
    b_id.edges[0].i = 1;
    b_id.edges[0].j = 0;
    b_id.edges[0].tau = 1.0;
    b_id.edges[0].rot = id3();
    let res_id = verify_cert_bundle_struct(&b_id).expect("verifier struct id");

    let mut b_rot = b_id;
    b_rot.sequence = "m20_1_rrt_cancel".to_string();
    b_rot.edges[0].rot = [
        [0.999_950_000_416_665_3, 0.009_999_833_334_166_664, 0.0],
        [-0.009_999_833_334_166_664, 0.999_950_000_416_665_4, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let res_rot = verify_cert_bundle_struct(&b_rot).expect("verifier struct rot");
    assert!(
        res_rot.mat_assembly_err_indep > res_id.mat_assembly_err_indep + 1.0e-20,
        "Rank-1 R*R^T decomposition MUST record off-diagonal dot-product cancellation error above identity ({} vs {})",
        res_rot.mat_assembly_err_indep,
        res_id.mat_assembly_err_indep
    );
    assert!(
        res_rot.rump_grounded_min_pivot > 0.5,
        "H_ii = kappa * R*R^T must assemble positive diagonal pivots, got {}",
        res_rot.rump_grounded_min_pivot
    );
}

#[test]
fn v22_rejects_shifted_fabricated_dual_and_grounded_zero_gap() {
    let mut b = clean_two_node_bundle("v22_shifted_fake_dual");
    b.allow_abs_zero_gate = false;
    b.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b.t_hat[1] = [5.0e-4, 0.0, 0.0];
    b.lambda_r[0] = [[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    b.grounded_mu_lb = 0.0;
    b.shift_eps = 1.0e-7;
    b.mat_assembly_err = 1.0e-12;
    b.delta_h = 1.0e300;
    b.solver_primal_cost = 2.000_000_5;
    b.solver_primal_cost_lo = 2.000_000_5 - 1.0e-12;
    b.solver_primal_cost_hi = 2.000_000_5 + 1.0e-12;
    b.solver_dual_lower_bound = 2.000_000_5 - 2.0e-12;
    b.solver_gap_bound = 0.0;
    b.solver_relative_gap = 0.0;
    b.solver_kkt_residual = 0.000_666_666_666_666_666_6;
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    b.solver_grounded_zero_ok = false;
    let res = verify_cert_bundle_struct(&b).expect("shifted fake dual");
    assert!(
        !res.exported_bounds_consistent && !res.independent_pass,
        "shifted fabricated dual > g* & zero gap MUST be rejected!"
    );

    let mut b_g = b.clone();
    b_g.sequence = "v22_grounded_zero_gap".to_string();
    b_g.t_hat[1] = [1.0e-15, 0.0, 0.0];
    b_g.lambda_r[0] = [[0.0; 3]; 3];
    b_g.grounded_mu_lb = 1.0e-8;
    b_g.shift_eps = 0.0;
    b_g.delta_h = 1.0e-12;
    b_g.solver_primal_cost = 2.0;
    b_g.solver_primal_cost_lo = 2.0 - 1.0e-12;
    b_g.solver_primal_cost_hi = 2.0 + 1.0e-12;
    b_g.solver_dual_lower_bound = 2.0 - 2.0e-12;
    b_g.solver_gap_bound = 0.0;
    b_g.solver_relative_gap = 0.0;
    b_g.solver_kkt_residual = (4.0 * (2.0e-15_f64).powi(2) / 9.0).sqrt();
    b_g.solver_grounded_zero_ok = true;
    let res_g = verify_cert_bundle_struct(&b_g).expect("grounded zero gap");
    assert!(
        !res_g.exported_bounds_consistent && !res_g.independent_pass,
        "grounded zero gap MUST be rejected!"
    );
}

#[test]
fn v22_rejects_gravity_kkt_violation_nonpow2_scale_and_abs_oversize() {
    let mut b = clean_two_node_bundle("v22_grav_kkt");
    b.has_gravity = true;
    b.allow_abs_zero_gate = false;
    b.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-1.0, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b.g_cam = vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    b.g_gamma = vec![1.0e-3, 1.0e-3];
    b.y_grav = [0.0, 1.0, 0.0];
    b.solver_cert_gate_kind = "relative_5pct".to_string();
    let res = verify_cert_bundle_struct(&b).expect("grav kkt");
    assert!(
        res.kkt_residual_indep > 1.3e-3 && !res.independent_certified && !res.independent_pass,
        "Complete gravity KKT MUST exceed 1.3e-3 and reject, got {}",
        res.kkt_residual_indep
    );

    let mut b_sc = clean_two_node_bundle("v22_nonpow2_scale");
    b_sc.w_scale = 150.0;
    let res_sc = verify_cert_bundle_struct(&b_sc).expect("nonpow2");
    assert!(!res_sc.schema_valid && !res_sc.independent_pass, "w_scale=150 MUST be rejected!");

    let mut b_abs = clean_two_node_bundle("v22_abs_oversize");
    b_abs.t_hat[1] = [3.0e-7, 0.0, 0.0];
    b_abs.solver_kkt_residual = (4.0 * (3.0e-7_f64).powi(2) / 9.0).sqrt();
    let ref_abs = verify_cert_bundle_struct(&b_abs).expect("abs baseline ref");
    b_abs.delta_feas = ref_abs.delta_feas_indep;
    b_abs.mat_assembly_err = ref_abs.mat_assembly_err_indep;
    b_abs.delta_h = ref_abs.delta_h_indep;
    b_abs.rump_alpha = ref_abs.rump_alpha_grounded;
    b_abs.b_frob_ub = ref_abs.b_frob_ub_indep;
    b_abs.r_max = ref_abs.r_max_indep;
    b_abs.solver_gap_iso_bound = ref_abs.gap_iso_indep;
    b_abs.solver_free_grad_frob = ref_abs.free_grad_frob_indep;
    b_abs.solver_primal_cost = ref_abs.primal_cost_indep;
    b_abs.solver_primal_cost_lo = ref_abs.primal_cost_lo_indep;
    b_abs.solver_primal_cost_hi = ref_abs.primal_cost_hi_indep;
    b_abs.solver_dual_lower_bound = ref_abs.dual_bound_indep;
    b_abs.solver_gap_bound = ref_abs.primal_dual_gap_indep;
    b_abs.solver_relative_gap = ref_abs.relative_gap_indep;
    b_abs.solver_rel_gap_defined = ref_abs.rel_gap_defined_indep;
    b_abs.solver_kkt_residual = ref_abs.kkt_residual_indep;
    let res_abs_ok = verify_cert_bundle_struct(&b_abs).expect("abs baseline ok");
    assert!(
        res_abs_ok.exported_bounds_consistent && res_abs_ok.independent_pass,
        "Baseline abs-zero bundle for M44 MUST pass independently!"
    );
    b_abs.solver_primal_cost_hi = 1.0e-3;
    let res_abs = verify_cert_bundle_struct(&b_abs).expect("abs oversize");
    assert!(
        !res_abs.exported_bounds_consistent && !res_abs.independent_pass,
        "Oversized exported absolute P_hi=1e-3 MUST be rejected!"
    );
    // Boundary absolute_zero_residual bundle: W_tot=4 (abs_primal_cap=4.0e-11, abs_gap_cap=4.0e-12);
    // true primal=3.9185e-11 < 4.0e-11, gap=2.205e-12 < 4.0e-12, rel_gap=5.63% > 5% -> absolute_zero_residual;
    // inflating ONLY solver_primal_cost_hi to 4.02e-11 stays inside primal_slack (~1.39e-12) so
    // primal_bounds_ok=true and ONLY abs_zero_ok's P_hi <= 1e-11*W_tot ceiling rejects (M44):
    let mut b_abs_edge = clean_two_node_bundle("v22_abs_boundary_phi");
    b_abs_edge.edges = vec![
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [4.30e-6, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
        WireBaEdge { i: 0, j: 1, rot: id3(), trans: [-4.30e-6, 0.0, 0.0], kappa: 1.0, tau: 1.0 },
    ];
    b_abs_edge.t_hat[1] = [1.05e-6, 0.0, 0.0];
    b_abs_edge.solver_cert_gate_kind = "absolute_zero_residual".to_string();
    let ref_t = verify_cert_bundle_struct(&b_abs_edge).expect("abs edge ref");
    b_abs_edge.delta_feas = ref_t.delta_feas_indep;
    b_abs_edge.mat_assembly_err = ref_t.mat_assembly_err_indep;
    b_abs_edge.delta_h = ref_t.delta_h_indep;
    b_abs_edge.rump_alpha = ref_t.rump_alpha_grounded;
    b_abs_edge.b_frob_ub = ref_t.b_frob_ub_indep;
    b_abs_edge.r_max = ref_t.r_max_indep;
    b_abs_edge.solver_gap_iso_bound = ref_t.gap_iso_indep;
    b_abs_edge.solver_free_grad_frob = ref_t.free_grad_frob_indep;
    b_abs_edge.solver_primal_cost = ref_t.primal_cost_indep;
    b_abs_edge.solver_primal_cost_lo = ref_t.primal_cost_lo_indep;
    b_abs_edge.solver_primal_cost_hi = ref_t.primal_cost_hi_indep;
    b_abs_edge.solver_dual_lower_bound = ref_t.dual_bound_indep;
    b_abs_edge.solver_gap_bound = ref_t.primal_dual_gap_indep;
    b_abs_edge.solver_relative_gap = ref_t.relative_gap_indep;
    b_abs_edge.solver_rel_gap_defined = ref_t.rel_gap_defined_indep;
    b_abs_edge.solver_kkt_residual = ref_t.kkt_residual_indep;
    let res_edge_ok = verify_cert_bundle_struct(&b_abs_edge).expect("abs edge ok");
    assert!(
        res_edge_ok.cert_gate_kind_indep == "absolute_zero_residual"
            && res_edge_ok.exported_bounds_consistent
            && res_edge_ok.independent_pass,
        "Boundary absolute_zero_residual baseline MUST pass!"
    );
    b_abs_edge.solver_primal_cost_hi = 4.02e-11;
    let res_abs_edge = verify_cert_bundle_struct(&b_abs_edge).expect("abs edge oversize");
    assert!(
        res_abs_edge.schema_valid && !res_abs_edge.exported_bounds_consistent && !res_abs_edge.independent_pass,
        "Exported P_hi=4.02e-11 exceeding 1e-11*W_tot=4.0e-11 MUST be rejected by abs_zero_ok!"
    );
}

#[test]
fn v22_rejects_missing_mandatory_json_fields() {
    // Missing delta_h / mat_assembly_err / solver_dual_lower_bound in JSON MUST return schema_valid=false
    let b = clean_two_node_bundle("v22_missing_fields");
    let mut val = serde_json::to_value(&b).expect("to_value");
    let obj = val.as_object_mut().expect("object");
    obj.remove("delta_h");
    let tmp = std::env::temp_dir().join("certivio_v22_missing_delta_h.json");
    std::fs::write(&tmp, serde_json::to_string(&val).expect("json")).expect("write");
    let res = crate::cert_audit::verify_cert_bundle_file(&tmp).expect("verify missing");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        !res.schema_valid && !res.independent_pass,
        "Missing mandatory field delta_h in JSON MUST return schema_valid=false!"
    );
}
