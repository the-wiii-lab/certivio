use super::PoseGraph;
use nalgebra::Vector3;
use rp_domain::{Pose3, TimestampNs};

#[test]
#[allow(clippy::unwrap_used)]
fn stale_worker_cannot_stage_or_commit() {
    let p = Pose3::identity();
    for mode in ["gravity", "atlas", "unchanged"] {
        for after_stage in [true, false] {
            let mut pg = PoseGraph::new();
            for i in 0..3 {
                pg.add_node_with_atlas_map(
                    i,
                    TimestampNs::new(i),
                    p,
                    None,
                    None,
                    1.,
                    u16::from(i == 2),
                    i == 2,
                )
                .unwrap();
            }
            let (id, rev, generation) = pg.mint_external_slice_gen().unwrap();
            let change = |pg: &mut PoseGraph| match mode {
                "atlas" => assert!(pg.merge_atlas_maps_for_edge(0, 2)),
                "gravity" => pg.set_gravity_world(Vector3::new(9.81, 0., 0.)),
                _ => {}
            };
            if !after_stage {
                change(&mut pg);
            }
            assert_eq!(pg.graph_rev == rev, after_stage || mode == "unchanged");
            let job = pg.stage_external_slice_poses(id, rev, generation, 3, 2, p, 1, &[p; 3]);
            if after_stage {
                change(&mut pg);
            }
            assert_eq!(pg.graph_rev == rev, mode == "unchanged");
            assert_eq!(job.is_some(), after_stage || mode == "unchanged");
            assert_eq!(
                job.and_then(|state| pg.commit_sliced_tail(state)).is_some(),
                mode == "unchanged"
            );
        }
    }
}

#[test]
fn exhausted_graph_rejects_new_slices() {
    let mut pg = PoseGraph::new();
    for i in 0..3 {
        assert!(pg.add_node(i, Pose3::identity()).is_some());
    }
    pg.graph_id = 0;
    assert!(pg.mint_external_slice_gen().is_none());
    assert!(pg.begin_sliced_optimize(2).is_none());
}
