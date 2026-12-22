//! Exhaustive BFS Formal Model Checker + Production Commit-Path Verification for the
//! REAL Production `NekoSlice` MVCC 4-Lane Kernel (`rp_vision::neko_slice_fsm` &
//!
//! Directly invokes `plan_kf_enqueue` (both `should_query=true` and `should_query=false`),
//! `select_quantum` (covering Place, `LocalViBa`, `PgMvcc`, Submap, and `GlobalBa` lanes),
//! `apply_mvcc_commit_1d`, AND real `PoseGraph::commit_sliced_tail` generation/single-use guards.

use std::collections::{BTreeSet, VecDeque};

use rp_domain::Pose3;
use rp_vision::neko_slice_fsm::{
    ActiveLanes, EnqueueAction, QuantumInputs, QuantumLane, QueueSlots, apply_mvcc_commit_1d,
    plan_kf_enqueue, select_quantum,
};
use rp_vision::pose_graph::PoseGraph;

const MAX_NODES: u8 = 8;
const MAX_LOOPS: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PgPhase {
    Idle,
    Assemble,
    Pcg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[allow(clippy::struct_excessive_bools)]
struct MvccModelState {
    n_nodes: u8,
    loops_injected: u8,
    odom_pos: i16,
    committed_shift: i16,
    frontend_pos: i16,
    last_pg_pose: i16,
    pg_tail_pose: i16,
    pg_phase: PgPhase,
    n_snap: u8,
    snap_end_orig: i16,
    snap_end_opt: i16,
    /// Monotonic snapshot generation ID (0 when idle), ensuring zero double-commits!
    active_snap_gen: u8,
    last_committed_gen: u8,
    pg_pending: bool,
    pending_shift: i16,
    /// Concrete keyframe IDs occupying the 3 bounded slots (0 = empty), plus exact accounting!
    active_kf_id: u8,
    queued_kf_id: u8,
    evicted_kf_id: u8,
    kfs_submitted: u8,
    kfs_drained: u8,
    kfs_coalesced_overwritten: u8,
    /// All four background lanes represented in arbitration:
    local_viba_steps_left: u8,
    global_ba_steps_left: u8,
    submap_steps_left: u8,
    submap_turn: bool,
}

impl MvccModelState {
    const fn initial() -> Self {
        Self {
            n_nodes: 1,
            loops_injected: 0,
            odom_pos: 0,
            committed_shift: 0,
            frontend_pos: 0,
            last_pg_pose: 0,
            pg_tail_pose: 0,
            pg_phase: PgPhase::Idle,
            n_snap: 0,
            snap_end_orig: 0,
            snap_end_opt: 0,
            active_snap_gen: 0,
            last_committed_gen: 0,
            pg_pending: false,
            pending_shift: 0,
            active_kf_id: 0,
            queued_kf_id: 0,
            evicted_kf_id: 0,
            kfs_submitted: 0,
            kfs_drained: 0,
            kfs_coalesced_overwritten: 0,
            local_viba_steps_left: 0,
            global_ba_steps_left: 0,
            submap_steps_left: 0,
            submap_turn: false,
        }
    }

    const fn is_idle(&self) -> bool {
        matches!(self.pg_phase, PgPhase::Idle)
            && !self.pg_pending
            && self.active_kf_id == 0
            && self.queued_kf_id == 0
            && self.evicted_kf_id == 0
            && self.local_viba_steps_left == 0
            && self.global_ba_steps_left == 0
            && self.submap_steps_left == 0
    }

    const fn slot_bits(&self) -> u8 {
        (if self.active_kf_id != 0 {
            QueueSlots::ACTIVE
        } else {
            QueueSlots::PLACE_IDLE
        }) | (if self.queued_kf_id != 0 {
            QueueSlots::QUEUED
        } else {
            0
        }) | (if self.evicted_kf_id != 0 {
            QueueSlots::EVICTED
        } else {
            0
        })
    }

    /// Safety invariants verified on EVERY reachable state.
    fn assert_invariants(&self) {
        // Invariant 1 (Zero Torn Reads / Monotonic Snapshot Generation & Bounds):
        if matches!(self.pg_phase, PgPhase::Idle) {
            assert_eq!(self.active_snap_gen, 0, "Idle PG lane must have active_snap_gen==0");
        } else {
            assert!(
                self.n_snap >= 1 && self.n_snap <= self.n_nodes,
                "MVCC snapshot bound violated: n_snap={} > n_nodes={}",
                self.n_snap,
                self.n_nodes
            );
            assert!(
                self.active_snap_gen > self.last_committed_gen,
                "Stale or replayed MVCC generation: active={} <= last_committed={}",
                self.active_snap_gen,
                self.last_committed_gen
            );
        }
        // Invariant 2 (Zero Double-Applied Shift / Exact World-Frame Conservation):
        let expected_pose = self.odom_pos + self.committed_shift;
        assert_eq!(self.frontend_pos, expected_pose, "frontend_pos shift mismatch");
        assert_eq!(self.last_pg_pose, expected_pose, "stale last_pg_pose");
        assert_eq!(self.pg_tail_pose, expected_pose, "torn tail node in PoseGraph");

        // Invariant 3 (Exact Keyframe Identity Distinctness & Conservation Under Bounded Coalescing):
        let live_ids = [self.active_kf_id, self.queued_kf_id, self.evicted_kf_id];
        let in_queue = live_ids.iter().filter(|&&id| id != 0).count() as u8;
        // Distinct non-zero IDs across all 3 slots (zero duplicate snapshot aliasing!)
        for a in 0..3 {
            for b in (a + 1)..3 {
                if live_ids[a] != 0 && live_ids[b] != 0 {
                    assert_ne!(
                        live_ids[a], live_ids[b],
                        "duplicate KF ID {} across bounded slots in {self:?}",
                        live_ids[a]
                    );
                }
            }
        }
        // Exact conservation: every submitted KF is either live in 1 of the 3 bounded slots,
        // drained, or explicitly accounted as intentionally coalesced/superseded in the evicted slot.
        assert_eq!(
            in_queue + self.kfs_drained + self.kfs_coalesced_overwritten,
            self.kfs_submitted,
            "unaccounted KF loss/duplication in {self:?}"
        );
    }

    /// Transition A: Front-end appends a new keyframe exercising BOTH `should_query=true` & `false`.
    fn step_append_kf(mut self, step_dx: i16, should_query: bool) -> Option<Self> {
        if self.n_nodes >= MAX_NODES {
            return None;
        }
        self.n_nodes += 1;
        self.kfs_submitted += 1;
        let new_id = self.kfs_submitted;
        self.odom_pos += step_dx;
        self.frontend_pos += step_dx;
        self.last_pg_pose = self.frontend_pos;
        self.pg_tail_pose += step_dx;

        // Every second keyframe can also activate LocalViBa if idle (exercising all 4 lanes!)
        if self.n_nodes.is_multiple_of(3) && self.local_viba_steps_left == 0 {
            self.local_viba_steps_left = 1;
        }

        match plan_kf_enqueue(QueueSlots::new(self.slot_bits()), should_query) {
            EnqueueAction::CaptureActive { .. } => {
                assert_eq!(self.active_kf_id, 0);
                self.active_kf_id = new_id;
            }
            EnqueueAction::CaptureQueued => {
                assert_eq!(self.queued_kf_id, 0);
                self.queued_kf_id = new_id;
            }
            EnqueueAction::CoalesceQueuedToEvictedThenCaptureQueued => {
                if self.evicted_kf_id != 0 {
                    self.kfs_coalesced_overwritten += 1;
                }
                self.evicted_kf_id = self.queued_kf_id;
                self.queued_kf_id = new_id;
            }
            EnqueueAction::CaptureEvicted => {
                if self.evicted_kf_id != 0 {
                    self.kfs_coalesced_overwritten += 1;
                }
                self.evicted_kf_id = new_id;
            }
        }
        Some(self)
    }

    /// Transition B: Execute one deterministic `select_quantum` tick across ALL 4 lanes.
    fn step_quantum(mut self) -> Vec<Self> {
        let mut out = Vec::new();
        let pg_busy = !matches!(self.pg_phase, PgPhase::Idle) || self.pg_pending;
        let lane_bits = (if self.active_kf_id != 0 {
            ActiveLanes::PLACE
        } else {
            0
        }) | (if self.local_viba_steps_left > 0 {
            ActiveLanes::LOCAL_VIBA
        } else {
            0
        }) | (if pg_busy { ActiveLanes::PG } else { 0 })
            | (if self.submap_steps_left > 0 {
                ActiveLanes::SUBMAP
            } else {
                0
            })
            | (if self.global_ba_steps_left > 0 {
                ActiveLanes::GLOBAL_BA
            } else {
                0
            });
        let decision = select_quantum(QuantumInputs {
            slots: QueueSlots::new(self.slot_bits()),
            lanes: ActiveLanes::new(lane_bits),
            submap_turn: self.submap_turn,
        });
        if decision.drain_evicted_first && self.evicted_kf_id != 0 {
            self.evicted_kf_id = 0;
            self.kfs_drained += 1;
        }
        self.submap_turn = decision.next_submap_turn;
        match decision.lane {
            QuantumLane::PlacePreemptive | QuantumLane::Place => self.finish_place_branches(),
            QuantumLane::LocalViBa => {
                self.local_viba_steps_left = self.local_viba_steps_left.saturating_sub(1);
                out.push(self);
                out
            }
            QuantumLane::PgMvcc => {
                out.push(self.step_pg_mvcc());
                out
            }
            QuantumLane::Submap => {
                self.submap_steps_left = self.submap_steps_left.saturating_sub(1);
                if self.submap_steps_left == 0 && self.loops_injected < MAX_LOOPS {
                    self.loops_injected += 1;
                    self.pg_pending = true;
                    self.pending_shift += 7;
                }
                out.push(self);
                out
            }
            QuantumLane::GlobalBa => {
                self.global_ba_steps_left = self.global_ba_steps_left.saturating_sub(1);
                out.push(self);
                out
            }
            QuantumLane::EvictedOnly => {
                out.push(self);
                out
            }
            QuantumLane::Idle => out,
        }
    }

    fn finish_place_branches(self) -> Vec<Self> {
        let mut out = Vec::new();
        let advance_queue = |s: &mut Self| {
            assert_ne!(s.active_kf_id, 0);
            s.kfs_drained += 1;
            if s.queued_kf_id != 0 {
                s.active_kf_id = s.queued_kf_id;
                s.queued_kf_id = 0;
            } else {
                s.active_kf_id = 0;
            }
        };
        let mut b_none = self;
        advance_queue(&mut b_none);
        out.push(b_none);
        if self.submap_steps_left == 0 && self.n_nodes >= 3 && self.loops_injected < MAX_LOOPS {
            let mut b_sub = self;
            advance_queue(&mut b_sub);
            b_sub.submap_steps_left = 1;
            out.push(b_sub);
        }
        if self.n_nodes >= 3 && self.loops_injected < MAX_LOOPS {
            let mut b_loop = self;
            b_loop.loops_injected += 1;
            b_loop.pg_pending = true;
            b_loop.pending_shift += 5;
            advance_queue(&mut b_loop);
            out.push(b_loop);
        }
        out
    }

    fn step_pg_mvcc(mut self) -> Self {
        match self.pg_phase {
            PgPhase::Idle => {
                self.pg_pending = false;
                self.pg_phase = PgPhase::Assemble;
                self.n_snap = self.n_nodes;
                self.active_snap_gen = self.last_committed_gen + 1;
                self.snap_end_orig = self.pg_tail_pose;
                self.snap_end_opt = self.pg_tail_pose + self.pending_shift;
                self.pending_shift = 0;
                self
            }
            PgPhase::Assemble => {
                self.pg_phase = PgPhase::Pcg;
                self
            }
            PgPhase::Pcg => {
                assert_eq!(self.active_snap_gen, self.last_committed_gen + 1);
                let (new_pg_tail, target_delta, delta_tail) = apply_mvcc_commit_1d(
                    self.pg_tail_pose,
                    self.snap_end_orig,
                    self.snap_end_opt,
                    self.last_pg_pose,
                );
                self.pg_tail_pose = new_pg_tail;
                self.frontend_pos += target_delta;
                self.last_pg_pose += target_delta;
                self.committed_shift += delta_tail;
                self.last_committed_gen = self.active_snap_gen;
                self.active_snap_gen = 0;
                self.pg_phase = PgPhase::Idle;
                self.n_snap = 0;
                if self.global_ba_steps_left == 0 {
                    self.global_ba_steps_left = 1;
                }
                self
            }
        }
    }

    fn assert_flush_liveness(mut self) {
        let mut steps = 0_u32;
        while !self.is_idle() {
            assert!(
                steps < 64,
                "Liveness violation: flush_all failed to terminate within 64 steps from {self:?}"
            );
            let branches = self.step_quantum();
            assert!(!branches.is_empty(), "Deadlock in non-idle state {self:?}");
            self = branches[0];
            self.assert_invariants();
            steps += 1;
        }
    }
}

#[test]
fn formal_bfs_model_check_neko_slice_mvcc_safety_and_liveness() {
    let init = MvccModelState::initial();
    init.assert_invariants();

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    let mut transitions: u64 = 0;
    let mut max_concurrent_tail_growth: u8 = 0;
    let mut mvcc_commits_checked: u64 = 0;
    let mut coalesced_states_seen: u64 = 0;
    let mut no_query_enqueues_seen: u64 = 0;
    let mut local_viba_ticks: u64 = 0;
    let mut global_ba_ticks: u64 = 0;

    while let Some(state) = queue.pop_front() {
        state.assert_invariants();
        state.assert_flush_liveness();

        if state.kfs_coalesced_overwritten > 0 {
            coalesced_states_seen += 1;
        }
        if !matches!(state.pg_phase, PgPhase::Idle) {
            max_concurrent_tail_growth =
                max_concurrent_tail_growth.max(state.n_nodes.saturating_sub(state.n_snap));
        }

        // Action 1a & 1b: Front-end appends a KF exercising BOTH should_query=true AND false!
        for should_query in [true, false] {
            if let Some(next_kf) = state.step_append_kf(10, should_query) {
                transitions += 1;
                if !should_query {
                    no_query_enqueues_seen += 1;
                }
                next_kf.assert_invariants();
                if visited.insert(next_kf) {
                    queue.push_back(next_kf);
                }
            }
        }

        // Action 2: NekoSlice executes 1 bounded quantum across all 4 lanes
        for next_q in state.step_quantum() {
            transitions += 1;
            if state.local_viba_steps_left > next_q.local_viba_steps_left {
                local_viba_ticks += 1;
            }
            if state.global_ba_steps_left > next_q.global_ba_steps_left {
                global_ba_ticks += 1;
            }
            if matches!(state.pg_phase, PgPhase::Pcg) && matches!(next_q.pg_phase, PgPhase::Idle) {
                mvcc_commits_checked += 1;
            }
            next_q.assert_invariants();
            if visited.insert(next_q) {
                queue.push_back(next_q);
            }
        }
    }

    assert!(visited.len() >= 25_000, "state space too small: {}", visited.len());
    assert!(transitions >= 50_000, "transition count too small: {transitions}");
    assert!(max_concurrent_tail_growth >= 4, "multi-KF concurrent tail growth not covered");
    assert!(mvcc_commits_checked >= 5_000, "insufficient MVCC commits verified: {mvcc_commits_checked}");
    assert!(coalesced_states_seen > 0, "must exercise explicit bounded-slot coalescing");
    assert!(no_query_enqueues_seen > 0, "must exercise should_query=false enqueue branch");
    assert!(local_viba_ticks > 0 && global_ba_ticks > 0, "must exercise LocalViBa and GlobalBa lanes");
    #[allow(clippy::print_stdout)]
    {
        println!(
            "[FSM-BFS] max_nodes={MAX_NODES} max_loops={MAX_LOOPS} visited={} transitions={transitions} mvcc_commits={mvcc_commits_checked} max_tail_growth={max_concurrent_tail_growth} coalesced_states={coalesced_states_seen} no_query_enqueues={no_query_enqueues_seen} local_viba_ticks={local_viba_ticks} global_ba_ticks={global_ba_ticks}",
            visited.len()
        );
    }
}

#[test]
fn production_pose_graph_commit_rejects_stale_generation_and_preserves_tail_delta() {
    let mut pg = PoseGraph::new();
    let Ok(step) = Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]) else {
        panic!("step pose");
    };
    let mut cur = Pose3::identity();
    pg.add_node(0, cur);
    for k in 1..4_usize {
        cur = cur.compose(&step);
        pg.add_node(k as u64, cur);
        assert!(pg.add_edge(k - 1, k, step, 100.0, 100.0, false));
    }
    let Ok(loop_rel) = Pose3::from_translation_quaternion([2.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    else {
        panic!("loop pose");
    };
    assert!(pg.add_edge(0, 3, loop_rel, 100.0, 100.0, true));

    let Some(mut stale_st) = pg.begin_sliced_optimize(6) else {
        panic!("snap 1");
    };
    assert_eq!(stale_st.snapshot_gen(), 1);

    cur = cur.compose(&step);
    pg.add_node(4, cur);
    assert!(pg.add_edge(3, 4, step, 100.0, 100.0, false));
    let Some(tail_before) = pg.node_pose(4) else {
        panic!("tail node");
    };

    let Some(mut fresh_st) = pg.begin_sliced_optimize(6) else {
        panic!("snap 2");
    };
    assert_eq!(fresh_st.snapshot_gen(), 2);

    // A27-M03: stepping a stale PgSliceState MUST return done immediately with ZERO slice_poses corruption!
    let slice_before_stale_step = pg.copy_slice_poses_to_vec(5);
    assert!(pg.step_sliced_optimize(&mut stale_st));
    assert_eq!(pg.copy_slice_poses_to_vec(5), slice_before_stale_step);

    assert!(pg.commit_sliced_tail(stale_st).is_none());
    assert_eq!(pg.node_pose(4), Some(tail_before));

    cur = cur.compose(&step);
    pg.add_node(5, cur);
    assert!(pg.add_edge(4, 5, step, 100.0, 100.0, false));
    let Some(tail5_before) = pg.node_pose(5) else {
        panic!("tail 5 before");
    };
    while !pg.step_sliced_optimize(&mut fresh_st) {}
    assert!(fresh_st.accepted() > 0);
    let Some(delta) = pg.commit_sliced_tail(fresh_st) else {
        panic!("fresh commit must succeed once");
    };
    let expected_tail5 = delta.compose(&tail5_before);
    let Some(actual_tail5) = pg.node_pose(5) else {
        panic!("tail 5 after");
    };
    assert!(
        actual_tail5.translation_error_m(&expected_tail5) < 1e-12,
        "production commit_sliced_tail failed exact tail rigid propagation"
    );
}

#[test]
fn v29_a28_m02_pose_graph_identity_replacement_and_pose_edit_isolation() {
    let build_pg = || -> PoseGraph {
        let mut pg = PoseGraph::new();
        let Ok(step) = Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        else {
            panic!("step pose");
        };
        let mut cur = Pose3::identity();
        pg.add_node(0, cur);
        for k in 1..4_usize {
            cur = cur.compose(&step);
            pg.add_node(k as u64, cur);
            assert!(pg.add_edge(k - 1, k, step, 100.0, 100.0, false));
        }
        let Ok(loop_rel) =
            Pose3::from_translation_quaternion([2.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        else {
            panic!("loop pose");
        };
        assert!(pg.add_edge(0, 3, loop_rel, 100.0, 100.0, true));
        pg
    };

    // 1. Foreign graph / cloned graph with identical generation=1 MUST be rejected!
    let mut pg_a = build_pg();
    let mut pg_b = pg_a.clone();
    let Some(mut st_a) = pg_a.begin_sliced_optimize(6) else {
        panic!("st_a");
    };
    let Some(_st_b) = pg_b.begin_sliced_optimize(6) else {
        panic!("st_b");
    };
    assert_eq!(st_a.snapshot_gen(), 1);
    let b_node3_before = pg_b.node_pose(3);
    assert!(pg_b.step_sliced_optimize(&mut st_a));
    assert!(
        pg_b.commit_sliced_tail(st_a).is_none(),
        "A28-M02: foreign cloned graph token with identical gen=1 MUST be rejected"
    );
    assert_eq!(pg_b.node_pose(3), b_node3_before);

    // 2. Same-size `load_compact_job` replacement MUST invalidate in-flight slice!
    let mut pg_rep = build_pg();
    let job = pg_rep.capture_compact_job(0, 6);
    let Some(mut st_rep) = pg_rep.begin_sliced_optimize(6) else {
        panic!("st_rep");
    };
    while !pg_rep.step_sliced_optimize(&mut st_rep) {}
    assert!(st_rep.accepted() > 0);
    pg_rep.load_compact_job(&job);
    assert!(
        pg_rep.commit_sliced_tail(st_rep).is_none(),
        "A28-M02: same-size load_compact_job replacement MUST invalidate active slice"
    );

    // 3. Direct in-place `set_node_pose` during active slice MUST invalidate active slice!
    let mut pg_edit = build_pg();
    let Some(mut st_edit) = pg_edit.begin_sliced_optimize(6) else {
        panic!("st_edit");
    };
    while !pg_edit.step_sliced_optimize(&mut st_edit) {}
    let Ok(alt_pose) = Pose3::from_translation_quaternion([9.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    else {
        panic!("alt_pose");
    };
    pg_edit.set_node_pose(2, alt_pose);
    assert!(
        pg_edit.commit_sliced_tail(st_edit).is_none(),
        "A28-M02: direct set_node_pose during active slice MUST invalidate commit"
    );
    assert_eq!(pg_edit.node_pose(2), Some(alt_pose));

    // 4. Direct `update_edge_measurement` during active slice MUST invalidate active slice!
    let mut pg_edge = build_pg();
    let Some(mut st_edge) = pg_edge.begin_sliced_optimize(6) else {
        panic!("st_edge");
    };
    while !pg_edge.step_sliced_optimize(&mut st_edge) {}
    assert!(pg_edge.update_edge_measurement(0, Pose3::identity(), 50.0, 50.0));
    assert!(
        pg_edge.commit_sliced_tail(st_edge).is_none(),
        "A28-M02: direct update_edge_measurement during active slice MUST invalidate commit"
    );
}
