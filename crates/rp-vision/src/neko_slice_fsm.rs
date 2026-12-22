//! Single-source-of-truth deterministic state-machine kernel for the `NekoSlice` MVCC 4-Lane
//! scheduler (`#![forbid(unsafe_code)]`, `0 B` heap, zero `#[allow]` suppressions).
//!
//! Used directly in production by `NekoSliceScheduler` (`neko_slice.rs`) AND exhaustively
//! verified by the Layer-4 BFS formal model checker (`mvcc_model_check.rs`) so any change to
//! queue eviction, lane arbitration, starvation fairness, or MVCC commit shift composition is
//! automatically model-checked with zero model-implementation drift.

use rp_domain::Pose3;

/// Compact bitmask of bounded 3-slot (`active`, `queued`, `evicted`) + `place_idle` occupancy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueueSlots(u8);

impl QueueSlots {
    pub const PLACE_IDLE: u8 = 1 << 0;
    pub const ACTIVE: u8 = 1 << 1;
    pub const QUEUED: u8 = 1 << 2;
    pub const EVICTED: u8 = 1 << 3;

    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }
}

/// Compact bitmask of busy scheduler lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ActiveLanes(u8);

impl ActiveLanes {
    pub const PLACE: u8 = 1 << 0;
    pub const LOCAL_VIBA: u8 = 1 << 1;
    pub const PG: u8 = 1 << 2;
    pub const SUBMAP: u8 = 1 << 3;
    pub const GLOBAL_BA: u8 = 1 << 4;

    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }
}

/// Exact deterministic enqueue action selected by `plan_kf_enqueue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueAction {
    CaptureActive { query_place: bool },
    CoalesceQueuedToEvictedThenCaptureQueued,
    CaptureQueued,
    CaptureEvicted,
}

/// Pure production decision rule for `NekoSliceScheduler::enqueue_kf`.
#[must_use]
pub const fn plan_kf_enqueue(slots: QueueSlots, should_query_place: bool) -> EnqueueAction {
    if slots.has(QueueSlots::PLACE_IDLE) && !slots.has(QueueSlots::ACTIVE) {
        return EnqueueAction::CaptureActive {
            query_place: should_query_place,
        };
    }
    if should_query_place {
        if slots.has(QueueSlots::QUEUED) {
            EnqueueAction::CoalesceQueuedToEvictedThenCaptureQueued
        } else {
            EnqueueAction::CaptureQueued
        }
    } else {
        EnqueueAction::CaptureEvicted
    }
}

/// Observable lane-occupancy inputs to `select_quantum`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantumInputs {
    pub slots: QueueSlots,
    pub lanes: ActiveLanes,
    pub submap_turn: bool,
}

/// Deterministic lane dispatched for one bounded `NekoSlice` quantum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantumLane {
    PlacePreemptive,
    LocalViBa,
    PgMvcc,
    Submap,
    Place,
    GlobalBa,
    EvictedOnly,
    Idle,
}

/// Exact decision emitted by `select_quantum` (single source of truth for runtime + BFS proof).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantumDecision {
    pub drain_evicted_first: bool,
    pub lane: QuantumLane,
    pub next_submap_turn: bool,
}

/// Pure production arbitration rule for `NekoSliceScheduler::step_quantum`.
#[must_use]
pub const fn select_quantum(inp: QuantumInputs) -> QuantumDecision {
    let place_busy = inp.lanes.has(ActiveLanes::PLACE);
    let has_local_viba = inp.lanes.has(ActiveLanes::LOCAL_VIBA);
    let pg_busy = inp.lanes.has(ActiveLanes::PG);
    let submap_busy = inp.lanes.has(ActiveLanes::SUBMAP);
    let global_ba_busy = inp.lanes.has(ActiveLanes::GLOBAL_BA);
    let queued_valid = inp.slots.has(QueueSlots::QUEUED);
    let evicted_valid = inp.slots.has(QueueSlots::EVICTED);

    let submap_will_run = !queued_valid
        && !has_local_viba
        && !pg_busy
        && submap_busy
        && (!place_busy || inp.submap_turn);
    let drain_evicted_first = evicted_valid && !submap_will_run;

    if pg_busy {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::PgMvcc,
            next_submap_turn: inp.submap_turn,
        };
    }
    if queued_valid && place_busy {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::PlacePreemptive,
            next_submap_turn: inp.submap_turn,
        };
    }
    if has_local_viba {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::LocalViBa,
            next_submap_turn: inp.submap_turn,
        };
    }
    if submap_busy && (!place_busy || inp.submap_turn) {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::Submap,
            next_submap_turn: false,
        };
    }
    if place_busy {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::Place,
            next_submap_turn: if submap_busy { true } else { inp.submap_turn },
        };
    }
    if submap_busy {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::Submap,
            next_submap_turn: inp.submap_turn,
        };
    }
    if global_ba_busy {
        return QuantumDecision {
            drain_evicted_first,
            lane: QuantumLane::GlobalBa,
            next_submap_turn: inp.submap_turn,
        };
    }
    if drain_evicted_first {
        return QuantumDecision {
            drain_evicted_first: true,
            lane: QuantumLane::EvictedOnly,
            next_submap_turn: inp.submap_turn,
        };
    }
    QuantumDecision {
        drain_evicted_first: false,
        lane: QuantumLane::Idle,
        next_submap_turn: inp.submap_turn,
    }
}

/// Exact production SE(3) MVCC world-frame target-delta composition (`pg_tail * last_pg^-1`).
#[must_use]
pub fn compose_mvcc_target_delta(pg_tail_pose: &Pose3, last_pg_pose: &Pose3) -> Pose3 {
    pg_tail_pose.compose(&last_pg_pose.inverse())
}

/// Exact integer-translation projection of `compose_mvcc_target_delta` for BFS conservation proof.
#[must_use]
pub const fn apply_mvcc_commit_1d(
    pg_tail_pose: i16,
    snap_end_orig: i16,
    snap_end_opt: i16,
    last_pg_pose: i16,
) -> (i16, i16, i16) {
    let delta_tail = snap_end_opt - snap_end_orig;
    let new_pg_tail = pg_tail_pose + delta_tail;
    let target_delta = new_pg_tail - last_pg_pose;
    (new_pg_tail, target_delta, delta_tail)
}
