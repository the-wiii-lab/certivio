use nalgebra::{Matrix3, Vector3};
use rp_domain::{Pose3, TimestampNs};
use rp_vision::{CertSe3Certifier, PoseGraph};

#[allow(clippy::print_stdout, clippy::unwrap_used)]
fn cert(k: i32) {
    let a = 2f64.powi(-k);
    let s = 1. - a;
    let eye = Matrix3::<f64>::identity();
    let turn = Matrix3::new(0., -1., 0., 1., 0., 0., 0., 0., 1.);
    let half = Matrix3::from_diagonal(&Vector3::new(-1., -1., 1.));
    let mut es = Vec::new();
    for j in [1, 2] {
        for (m, w) in [(turn, 1.), (turn.transpose(), 1.), (eye, a)] {
            es.push((0, j, m, Vector3::zeros(), w, 1.));
        }
    }
    let cost = |x: [Matrix3<f64>; 3]| {
        es.iter()
            .map(|(i, j, m, _, k, _)| k * (x[*j] - x[*i] * m).norm_squared())
            .sum::<f64>()
    };
    let mut solver = CertSe3Certifier::new();
    for (label, init) in [
        ("scaled", [eye * s, half * s, half * s]),
        ("feasible_start", [eye, half, half]),
        ("identity", [eye; 3]),
    ] {
        let c = solver.certify_synthetic_se3(&init, &es, None, 0);
        let rs = solver.certified_rotations(3);
        let polar = std::array::from_fn(|i| {
            let svd = rs[i].svd(true, true);
            let q = svd.u.unwrap() * svd.v_t.unwrap();
            assert!((q.determinant() - 1.).abs() < 1e-12);
            q
        });
        let candidate = cost(polar);
        let other = cost([eye; 3]);
        let lower = (candidate - other).max(0.);
        let defect = (rs[0].transpose() * rs[0] - eye).norm();
        print!("k={k} defect={defect:e} ");
        if label == "identity" {
            assert!(c.certified_global_optimal, "{c:?}");
        }
        if c.duality_gap_bound.is_finite() {
            assert!(c.feasible_cost_lo <= candidate && c.feasible_cost_hi >= candidate);
            assert!(c.dual_lower_bound <= other);
            assert!(c.duality_gap_bound >= lower);
        }
        let conflict = c.certified_global_optimal && lower > c.duality_gap_bound + 1e-12;
        println!(
            "{} cert={} raw={} feasible={} identity={} improvement_at_least={} KKT={} eps={} bound={} contradiction={} iters={}",
            label,
            c.certified_global_optimal,
            c.primal_cost,
            candidate,
            other,
            lower,
            c.kkt_residual,
            c.ldlt_shift_eps,
            c.duality_gap_bound,
            conflict,
            c.rcg_iters
        );
    }
}

#[allow(clippy::print_stdout, clippy::unwrap_used)]
fn snapshot(mode: &str, during: bool) {
    let mut pg = PoseGraph::new();
    let z = Vector3::new(0., 0., -9.81);
    let x = Vector3::new(9.81, 0., 0.);
    pg.set_gravity_world(z);
    let id = Pose3::identity();
    for i in 0..3 {
        let atlas = u16::from(i == 2);
        pg.add_node_with_atlas_map(i, TimestampNs::new(i), id, None, Some(z), 1., atlas, i == 2)
            .unwrap();
    }
    let shift = Pose3::from_translation_quaternion([1.0, 0., 0.], [1., 0., 0., 0.]).unwrap();
    assert!(pg.add_edge(0, 1, shift, 200., 100., false));
    let mut state = pg.begin_sliced_optimize(3).unwrap();
    let mut done = false;
    for i in 0..1000 {
        done = pg.step_sliced_optimize(&mut state);
        if done || during {
            break;
        }
        assert!(i < 999);
    }
    let before = pg.edges_slice()[1].rot_weight;
    let g = pg.gravity_world_unit();
    match mode {
        "gravity_noop" => pg.set_gravity_world(z),
        "gravity_weight" => pg.set_gravity_weight(50.0),
        "gravity_set" => pg.set_gravity_world(x),
        "gravity_refresh" => pg.refresh_gravity_world(x),
        "atlas_loop" => assert!(pg.add_edge(0, 2, id, 1., 1., true)),
        "append" => {
            pg.add_node(3, id).unwrap();
        }
        "pose_edit" => pg.set_node_pose(0, id),
        "edge_edit" => assert!(pg.update_edge_measurement(0, shift, 10., 30.)),
        _ => {}
    }
    let after = pg.edges_slice()[1].rot_weight;
    let g_changed = g != pg.gravity_world_unit();
    assert_eq!(g_changed, matches!(mode, "gravity_refresh" | "gravity_set"));
    if mode == "atlas_loop" {
        assert!(before > 0.0 && after == 0.0);
    }
    let finished_at_change = done;
    for i in 0..1000 {
        if done || pg.step_sliced_optimize(&mut state) {
            break;
        }
        assert!(i < 999);
    }
    let n = state.accepted();
    let pre = pg.node_pose(1).unwrap().translation();
    let commit = pg.commit_sliced_tail(state).is_some();
    let ok = matches!(mode, "unchanged" | "append" | "gravity_noop");
    assert_eq!(commit, ok, "{mode} during={during}");
    let displacement = (pg.node_pose(1).unwrap().translation() - pre).norm();
    if !ok {
        assert_eq!(displacement.to_bits(), 0.0_f64.to_bits());
    }
    println!(
        "{} done_at_change={finished_at_change} accepted={n} gravity_changed={} gravity_weight={} tether_w_before={} after={} commit={} displacement={displacement}",
        mode,
        g_changed,
        pg.gravity_weight(),
        before,
        after,
        commit
    );
}

#[test]
fn feasible_candidate_covers_known_improvement() {
    for k in [3, 8, 12, 16, 20, 24, 28, 30, 32, 34, 36, 40, 48, 52] {
        cert(k);
    }
}

#[test]
fn snapshots_obey_objective_changes() {
    for mode in [
        "unchanged",
        "append",
        "pose_edit",
        "edge_edit",
        "gravity_refresh",
        "gravity_set",
        "gravity_noop",
        "gravity_weight",
        "atlas_loop",
    ] {
        snapshot(mode, false);
        snapshot(mode, true);
    }
}

#[test]
fn rejects_unrepresentable_normalization_in_both_loaders() {
    let mut solver = CertSe3Certifier::new();
    let r = Matrix3::identity();
    let p = Pose3::identity();
    let mut pg = PoseGraph::new();
    for i in 0..3 {
        assert!(pg.add_node(i, p).is_some());
    }
    assert!(pg.add_edge(0, 2, p, 1e40, 1.0, true));
    let rotation_only = solver.certify_pose_graph(&pg);
    assert_eq!(rotation_only.node_count, 3);
    assert!(pg.update_edge_measurement(2, p, 1.0, 1e40));
    let c = solver.certify_pose_graph(&pg);
    assert!(!c.certified_global_optimal && c.node_count == 0, "{c:?}");
    let es = [
        (0, 1, r, Vector3::zeros(), 1e40, 1.),
        (1, 2, r, Vector3::zeros(), 1., 1.),
    ];
    let c = solver.certify_synthetic_se3(&[r; 3], &es, None, 0);
    assert!(!c.certified_global_optimal && c.node_count == 0, "{c:?}");
}
