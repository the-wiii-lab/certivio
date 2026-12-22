use std::sync::atomic::{AtomicU64, Ordering};

use nalgebra::{SMatrix, SVector, Vector3};
use rp_domain::{Pose3, TimestampNs};

use crate::pose_graph::{
    MAX_PG_EDGES, MAX_PG_NODES, PgSliceState, PgStepPhase, PoseGraph, PoseGraphEdge, PoseGraphNode,
};

impl Default for PoseGraphNode {
    fn default() -> Self {
        Self {
            kf_id: 0,
            timestamp: TimestampNs::new(0),
            t_wc: Pose3::identity(),
            gravity_cam_unit: Vector3::new(0.0, 0.0, -1.0),
            has_gravity: false,
            atlas_map_id: 0,
            valid: false,
        }
    }
}

impl Default for PoseGraphEdge {
    fn default() -> Self {
        Self {
            from_idx: 0,
            to_idx: 0,
            t_from_to: Pose3::identity(),
            rot_weight: 100.0,
            trans_weight: 100.0,
            is_loop: false,
            is_atlas_tether: false,
        }
    }
}

static NEXT_POSE_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_pose_graph_id() -> u64 {
    NEXT_POSE_GRAPH_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .unwrap_or(0)
}

impl PgSliceState {
    #[must_use]
    pub const fn snapshot_gen(&self) -> u64 { self.snapshot_gen }
    #[must_use]
    pub const fn accepted(&self) -> usize { self.accepted }
    #[must_use]
    pub const fn n_snap(&self) -> usize { self.n_snap }
    #[must_use]
    pub const fn m_snap(&self) -> usize { self.m_snap }
}

impl Clone for PoseGraph {
    fn clone(&self) -> Self {
        Self {
            graph_id: next_pose_graph_id(),
            graph_rev: 0,
            nodes: self.nodes.clone(),
            node_count: self.node_count,
            edges: self.edges.clone(),
            edge_count: self.edge_count,
            edge_j_from: self.edge_j_from.clone(),
            edge_w_diag: self.edge_w_diag.clone(),
            diag_blocks: self.diag_blocks.clone(),
            tri_sub: self.tri_sub.clone(),
            tri_s_inv: self.tri_s_inv.clone(),
            tri_w: self.tri_w.clone(),
            damp_diag: self.damp_diag.clone(),
            grad: self.grad.clone(),
            x_vec: self.x_vec.clone(),
            r_vec: self.r_vec.clone(),
            z_vec: self.z_vec.clone(),
            p_vec: self.p_vec.clone(),
            ap_vec: self.ap_vec.clone(),
            slice_poses: self.slice_poses.clone(),
            cand_poses: self.cand_poses.clone(),
            gravity_world_unit: self.gravity_world_unit,
            gravity_weight: self.gravity_weight,
            total_optimizations: self.total_optimizations,
            active_atlas_map: self.active_atlas_map,
            atlas_splits: self.atlas_splits,
            atlas_merges: self.atlas_merges,
            current_frame_idx: self.current_frame_idx,
            job_recorder: self.job_recorder.clone(),
            next_slice_gen: 0,
            active_slice_gen: 0,
        }
    }
}

/// Compact serialized snapshot of a single pose-graph optimization job (for identical-work replay).
#[derive(Debug, Clone)]
pub struct CompactPgJob {
    pub frame_idx: usize,
    pub iters: usize,
    pub gravity_world_unit: Vector3<f64>,
    pub gravity_weight: f64,
    pub nodes: Vec<PoseGraphNode>,
    pub edges: Vec<PoseGraphEdge>,
}

impl PoseGraph {
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<PoseGraphNode>()
            + self.edges.capacity() * size_of::<PoseGraphEdge>()
            + (self.edge_j_from.capacity()
                + self.diag_blocks.capacity()
                + self.tri_sub.capacity()
                + self.tri_s_inv.capacity())
                * size_of::<SMatrix<f64, 6, 6>>()
            + (self.edge_w_diag.capacity() + self.damp_diag.capacity()) * size_of::<[f64; 6]>()
            + (self.tri_w.capacity()
                + self.grad.capacity()
                + self.x_vec.capacity()
                + self.r_vec.capacity()
                + self.z_vec.capacity()
                + self.p_vec.capacity()
                + self.ap_vec.capacity())
                * size_of::<SVector<f64, 6>>()
            + (self.slice_poses.capacity() + self.cand_poses.capacity()) * size_of::<Pose3>()
    }

    #[must_use]
    pub fn capture_compact_job(&self, frame_idx: usize, iters: usize) -> CompactPgJob {
        CompactPgJob {
            frame_idx,
            iters,
            gravity_world_unit: self.gravity_world_unit,
            gravity_weight: self.gravity_weight,
            nodes: self.nodes[..self.node_count].to_vec(),
            edges: self.edges[..self.edge_count].to_vec(),
        }
    }

    #[must_use]
    pub fn gravity_world_unit(&self) -> Vector3<f64> {
        self.gravity_world_unit
    }

    #[must_use]
    pub fn gravity_weight(&self) -> f64 {
        self.gravity_weight
    }

    pub fn set_gravity_weight(&mut self, weight: f64) {
        if crate::fp_verify::is_valid_nonneg_weight(weight) && self.gravity_weight.to_bits() != weight.to_bits() {
            self.gravity_weight = weight;
            self.bump_graph_rev();
        }
    }

    pub fn set_gravity_unit(&mut self, unit: Vector3<f64>) {
        if (unit.norm_squared() - 1.0).abs() <= 1.0e-12 && self.gravity_world_unit != unit {
            self.gravity_world_unit = unit;
            self.bump_graph_rev();
        }
    }

    pub(crate) fn bump_graph_rev(&mut self) {
        self.graph_rev = self.graph_rev.saturating_add(1);
        self.active_slice_gen = 0;
    }

    pub fn load_compact_job(&mut self, job: &CompactPgJob) {
        let n = job.nodes.len().min(MAX_PG_NODES);
        let m = job.edges.len().min(MAX_PG_EDGES);
        self.nodes[..n].copy_from_slice(&job.nodes[..n]);
        self.edges[..m].copy_from_slice(&job.edges[..m]);
        self.node_count = n;
        self.edge_count = m;
        self.gravity_world_unit = job.gravity_world_unit;
        self.gravity_weight = job.gravity_weight;
        self.total_optimizations = 0;
        self.bump_graph_rev();
    }

    /// Reserves and activates a fresh MVCC snapshot `(graph_id, base_rev, snapshot_gen)` at async dispatch time (closes A28-M02).
    pub(crate) fn mint_external_slice_gen(&mut self) -> Option<(u64, u64, u64)> {
        if self.graph_id == 0 {
            return None;
        }
        let next_gen = self.next_slice_gen.checked_add(1)?;
        self.next_slice_gen = next_gen;
        self.active_slice_gen = next_gen;
        Some((self.graph_id, self.graph_rev, next_gen))
    }

    /// Validates original `(graph_id, base_rev, snapshot_gen)` BEFORE copying external poses into
    /// `slice_poses` and returns a move-only `PgSliceState` bound to that triple (closes A28-M02).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_external_slice_poses(
        &mut self,
        graph_id: u64,
        base_rev: u64,
        snapshot_gen: u64,
        n_snap: usize,
        m_snap: usize,
        snap_end_pose: Pose3,
        accepted: usize,
        poses: &[Pose3],
    ) -> Option<PgSliceState> {
        if graph_id == 0 || graph_id != self.graph_id
            || base_rev != self.graph_rev
            || snapshot_gen == 0
            || snapshot_gen != self.active_slice_gen
            || n_snap < 3
            || n_snap > self.node_count
            || poses.len() < n_snap
        {
            return None;
        }
        self.slice_poses[..n_snap].copy_from_slice(&poses[..n_snap]);
        Some(PgSliceState {
            graph_id,
            base_rev,
            snapshot_gen,
            n_snap,
            m_snap,
            snap_end_pose,
            gn_done: accepted,
            gn_max: accepted,
            accepted,
            lambda: 1e-3,
            converged: true,
            phase: PgStepPhase::Assemble,
            pcg_done: 0,
            pcg_max: 0,
            rz_old: 0.0,
            rz_tol: 0.0,
            cost_before: 0.0,
        })
    }

    /// Clears `active_slice_gen` when a zero-accepted slice finishes for the active `(graph_id, base_rev, snapshot_gen)`.
    pub(crate) fn clear_external_slice_gen_if_active(
        &mut self,
        graph_id: u64,
        base_rev: u64,
        snapshot_gen: u64,
    ) -> bool {
        if graph_id == self.graph_id
            && base_rev == self.graph_rev
            && snapshot_gen != 0
            && snapshot_gen == self.active_slice_gen
        {
            self.active_slice_gen = 0;
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn copy_slice_poses_to_vec(&self, n: usize) -> Vec<Pose3> {
        self.slice_poses[..n.min(self.slice_poses.len())].to_vec()
    }

    pub(crate) fn eval_cost_for(&self, poses: &[Pose3], m: usize) -> f64 {
        let mut total = 0.0_f64;
        for e_idx in 0..m {
            let e = self.edges[e_idx];
            let i = usize::from(e.from_idx);
            let j = usize::from(e.to_idx);
            let t_ij = poses[i].relative_to(&poses[j]);
            let err_arr = rp_domain::se3_log(&e.t_from_to.inverse().compose(&t_ij));
            let w_diag = self.edge_w_diag[e_idx];
            for k in 0..6 {
                total += 0.5 * w_diag[k] * err_arr[k] * err_arr[k];
            }
        }
        if self.gravity_weight > 0.0 {
            let gw = self.gravity_world_unit;
            let wg = self.gravity_weight;
            for (i, p) in poses.iter().enumerate().skip(1) {
                if self.nodes[i].has_gravity {
                    let err_g = p.rotation_matrix() * self.nodes[i].gravity_cam_unit - gw;
                    total += 0.5 * wg * err_g.norm_squared();
                }
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certivio::CertiVioState;
    use crate::local_ba::{KeyframeEntry, LOCAL_BA_MAX_KFS, MapLandmark};
    use crate::neko_slice::NekoSliceScheduler;
    use crate::neko_slice_sync::{PgFollowup, ShiftGateCfg};
    use crate::world_map::WorldMap;

    #[test]
    fn v28_a27m03_async_pg_rejects_stale_dispatch_generation() {
        let mut certivio = CertiVioState::new(Pose3::identity());
        let Ok(step) = Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        else {
            panic!("step");
        };
        let mut cur = Pose3::identity();
        certivio.pose_graph.add_node(0, cur);
        for k in 1..4_usize {
            cur = cur.compose(&step);
            certivio.pose_graph.add_node(k as u64, cur);
            assert!(certivio.pose_graph.add_edge(k - 1, k, step, 100.0, 100.0, false));
        }
        let Ok(loop_rel) =
            Pose3::from_translation_quaternion([2.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        else {
            panic!("loop");
        };
        assert!(certivio.pose_graph.add_edge(0, 3, loop_rel, 100.0, 100.0, true));

        let mut sched = NekoSliceScheduler::new(128, 128);
        sched.pg_lane.request(6, ShiftGateCfg::ba_polish(), PgFollowup::None);
        let Some(disp1) = sched.take_pending_pg_async(&mut certivio) else {
            panic!("dispatch 1");
        };
        assert_eq!(disp1.snapshot_gen(), 1);
        let done1 = disp1.execute_on_worker();
        assert!(done1.accepted() > 0);

        cur = cur.compose(&step);
        certivio.pose_graph.add_node(4, cur);
        assert!(certivio.pose_graph.add_edge(3, 4, step, 100.0, 100.0, false));
        sched.pg_lane.request(6, ShiftGateCfg::ba_polish(), PgFollowup::None);
        let Some(disp2) = sched.take_pending_pg_async(&mut certivio) else {
            panic!("dispatch 2");
        };
        assert_eq!(disp2.snapshot_gen(), 2);
        let done2 = disp2.execute_on_worker();
        assert!(done2.accepted() > 0);

        let mut world_pose = cur;
        let mut last_kf_pose = cur;
        let mut kfs: [KeyframeEntry; LOCAL_BA_MAX_KFS] = std::array::from_fn(|_| KeyframeEntry::default());
        let mut lms: Vec<MapLandmark> = Vec::new();
        let mut world_map = WorldMap::new();
        let node3_before = certivio.pose_graph.node_pose(3);
        let node4_before = certivio.pose_graph.node_pose(4);

        // Stale gen=1 completion MUST be rejected by commit_async_pg with zero pose/count mutation!
        let committed_stale = sched.commit_async_pg(
            done1,
            &mut certivio,
            &mut world_pose,
            &mut last_kf_pose,
            &mut kfs,
            &mut lms,
            &mut world_map,
        );
        assert!(!committed_stale, "stale async PG completion (gen=1 vs active gen=2) MUST be rejected");
        assert_eq!(certivio.pose_graph.total_optimizations, 0);
        assert_eq!(certivio.pose_graph.node_pose(3), node3_before);
        assert_eq!(certivio.pose_graph.node_pose(4), node4_before);

        // Fresh gen=2 completion MUST succeed once and advance total_optimizations!
        let committed_fresh = sched.commit_async_pg(
            done2,
            &mut certivio,
            &mut world_pose,
            &mut last_kf_pose,
            &mut kfs,
            &mut lms,
            &mut world_map,
        );
        assert!(committed_fresh, "fresh async PG completion (gen=2) MUST commit");
        assert_eq!(certivio.pose_graph.total_optimizations, 1);
    }

    #[test]
    fn v29_a28m02_async_foreign_clone_and_counter_saturation_fail_closed() {
        let mut cert_a = CertiVioState::new(Pose3::identity());
        let Ok(step) = Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        else {
            panic!("step");
        };
        let mut cur = Pose3::identity();
        cert_a.pose_graph.add_node(0, cur);
        for k in 1..4_usize {
            cur = cur.compose(&step);
            cert_a.pose_graph.add_node(k as u64, cur);
            assert!(cert_a.pose_graph.add_edge(k - 1, k, step, 100.0, 100.0, false));
        }
        let Ok(loop_rel) =
            Pose3::from_translation_quaternion([2.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        else {
            panic!("loop");
        };
        assert!(cert_a.pose_graph.add_edge(0, 3, loop_rel, 100.0, 100.0, true));

        let mut cert_b = cert_a.clone();
        let mut sched_a = NekoSliceScheduler::new(128, 128);
        let mut sched_b = NekoSliceScheduler::new(128, 128);
        sched_a.pg_lane.request(6, ShiftGateCfg::ba_polish(), PgFollowup::None);
        sched_b.pg_lane.request(6, ShiftGateCfg::ba_polish(), PgFollowup::None);
        let Some(disp_a) = sched_a.take_pending_pg_async(&mut cert_a) else {
            panic!("disp_a");
        };
        let Some(_disp_b) = sched_b.take_pending_pg_async(&mut cert_b) else {
            panic!("disp_b");
        };
        let done_a = disp_a.execute_on_worker();
        assert_eq!(done_a.snapshot_gen(), 1);
        assert!(done_a.accepted() > 0);

        let mut world_pose = cur;
        let mut last_kf_pose = cur;
        let mut kfs: [KeyframeEntry; LOCAL_BA_MAX_KFS] =
            std::array::from_fn(|_| KeyframeEntry::default());
        let mut lms: Vec<MapLandmark> = Vec::new();
        let mut world_map = WorldMap::new();
        let b_before = cert_b.pose_graph.node_pose(3);

        // Foreign completion (graph A, gen=1) handed to cloned graph B (also active gen=1) MUST be rejected!
        let foreign_ok = sched_b.commit_async_pg(
            done_a,
            &mut cert_b,
            &mut world_pose,
            &mut last_kf_pose,
            &mut kfs,
            &mut lms,
            &mut world_map,
        );
        assert!(
            !foreign_ok,
            "A28-M02: foreign AsyncPgCompleted with matching gen=1 MUST be rejected"
        );
        assert_eq!(cert_b.pose_graph.node_pose(3), b_before);

        // Generation counter at u64::MAX MUST fail closed (never wrap to 1)!
        cert_a.pose_graph.next_slice_gen = u64::MAX;
        assert!(
            cert_a.pose_graph.begin_sliced_optimize(4).is_none(),
            "A28-M02: begin_sliced_optimize MUST fail closed at u64::MAX"
        );
        assert!(
            cert_a.pose_graph.mint_external_slice_gen().is_none(),
            "A28-M02: mint_external_slice_gen MUST fail closed at u64::MAX"
        );
    }
}
