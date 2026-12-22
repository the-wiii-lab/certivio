use nalgebra::Vector3;
use rp_domain::{GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::certivio::CertiVioState;
use crate::klt::StereoConfig;
use crate::local_ba::{KeyframeEntry, LOCAL_BA_MAX_KFS, MapLandmark};
use crate::neko_slice_fsm::{
    ActiveLanes, EnqueueAction, QuantumInputs, QuantumLane, QueueSlots, compose_mvcc_target_delta,
    plan_kf_enqueue, select_quantum,
};
pub use crate::neko_slice_ops::FrozenKfSnapshot;
use crate::neko_slice_ops::{
    DispatchOutcome, GlobalBaLane, PlaceLane, SubmapLane, drain_evicted_snapshot,
    insert_place_and_dispatch_loop, step_global_ba_lane_quantum, step_submap_lane_quantum,
};
use crate::neko_slice_sync::{PgFollowup, PgLane, ShiftGateCfg};
use crate::parallel::DeterministicPool;
use crate::parallel_place::PlaceQueryPrep;
use crate::place_db::LoopDetection;
use crate::pnp::{StereoObservation, StereoPnpConfig};
use crate::pyramid::PyramidHalfLevels;
use crate::submap_icp::shift_window_by_delta;
use crate::world_map::{WorldMap, WorldMapAnchorResult};

const PLACE_VERIFY_BATCH: usize = 14;
const SUBMAP_YAWS_PER_SLICE: i32 = 3;
const SUBMAP_ICP_CANDS_PER_SLICE: usize = 1;
const GLOBAL_BA_BUNDLES_PER_SLICE: usize = 6;

/// Preemptive 4-Lane Deterministic Bounded-Tail-Latency Global SLAM Backend (`NekoSlice`).
///
/// Decouples foreground `PlaceDb` keyframe indexing/querying (`Lane 0`) from background
/// `PoseGraph` Block-Thomas LM (`Lane 1`), `SubmapIcpCloser` (`Lane 2`), and `GlobalLoopBa`
/// bundle refinement (`Lane 3`). Driven purely by integer slice counters (`0` wall-clock timers,
/// `0` heap allocs, literal `1T == 2T == 4T` SHA-256 bit-exactness, zero KF starvation).
#[derive(Debug)]
pub struct NekoSliceScheduler {
    pub(crate) active: FrozenKfSnapshot,
    pub(crate) queued: FrozenKfSnapshot,
    pub(crate) evicted: FrozenKfSnapshot,
    pub(crate) place_lane: PlaceLane,
    pub(crate) pg_lane: PgLane,
    pub(crate) submap_lane: SubmapLane,
    global_ba_lane: GlobalBaLane,
    local_vi_ba_polish_slot: Option<usize>,
    submap_turn: bool,
    pub(crate) pool_imgs_loaded: bool,
    pub last_quantum_tag: &'static str,
    pub total_quanta_executed: u64,
    pub total_kfs_sliced: u64,
    pub total_kfs_coalesced: u64,
    pub max_queue_depth: u8,
}

impl NekoSliceScheduler {
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            active: FrozenKfSnapshot::new(width, height),
            queued: FrozenKfSnapshot::new(width, height),
            evicted: FrozenKfSnapshot::new(width, height),
            place_lane: PlaceLane::Idle,
            pg_lane: PgLane::idle(),
            submap_lane: SubmapLane::Idle,
            global_ba_lane: GlobalBaLane::Idle,
            local_vi_ba_polish_slot: None,
            submap_turn: false,
            pool_imgs_loaded: false,
            last_quantum_tag: "idle",
            total_quanta_executed: 0,
            total_kfs_sliced: 0,
            total_kfs_coalesced: 0,
            max_queue_depth: 0,
        }
    }

    pub fn reset(&mut self) {
        self.active.reset();
        self.queued.reset();
        self.evicted.reset();
        self.place_lane = PlaceLane::Idle;
        self.pg_lane = PgLane::idle();
        self.submap_lane = SubmapLane::Idle;
        self.global_ba_lane = GlobalBaLane::Idle;
        self.local_vi_ba_polish_slot = None;
        self.submap_turn = false;
        self.pool_imgs_loaded = false;
        self.last_quantum_tag = "idle";
        self.total_quanta_executed = 0;
        self.total_kfs_sliced = 0;
        self.total_kfs_coalesced = 0;
        self.max_queue_depth = 0;
    }

    pub fn schedule_local_vi_ba_polish(&mut self, kf_slot: Option<usize>) {
        self.local_vi_ba_polish_slot = kf_slot;
    }

    #[must_use]
    pub const fn is_idle(&self) -> bool {
        self.local_vi_ba_polish_slot.is_none()
            && matches!(self.place_lane, PlaceLane::Idle)
            && !self.active.valid
            && !self.queued.valid
            && !self.evicted.valid
            && !self.pg_lane.is_busy()
            && matches!(self.submap_lane, SubmapLane::Idle)
            && matches!(self.global_ba_lane, GlobalBaLane::Idle)
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_evicted(
        &mut self,
        certivio: &mut CertiVioState,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pool: Option<&DeterministicPool>,
    ) -> bool {
        if !self.evicted.valid {
            return false;
        }
        if let Some((iters, gate, ekf)) = drain_evicted_snapshot(
            &mut self.evicted,
            certivio,
            &mut self.submap_lane,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pool,
        ) {
            self.pg_lane
                .request(iters, gate, PgFollowup::CheckGlobalBa { kf_id: ekf });
        }
        true
    }

    /// Snapshots a newly committed keyframe into the 2-slot deterministic queue (`0 B` heap).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_kf(
        &mut self,
        certivio: &mut CertiVioState,
        kf_id: u64,
        pg_node_idx: usize,
        t_wc: Pose3,
        g_opt: Option<Vector3<f64>>,
        reloc_mode: bool,
        should_query_place: bool,
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        curr_half: Option<&PyramidHalfLevels>,
        candidates: &[Keypoint],
        landmarks: &[MapLandmark],
        covis_anchor: Option<WorldMapAnchorResult>,
        covis_obs: &[StereoObservation],
    ) -> bool {
        if self.active.left_l0.as_slice().len() != left_l0.as_slice().len() {
            return false;
        }
        let covis_host_wc = covis_anchor
            .and_then(|a| a.host_pg_idx)
            .and_then(|h| certivio.pose_graph.node_pose(h));
        let action = plan_kf_enqueue(self.queue_slots(), should_query_place);
        if let EnqueueAction::CaptureActive { query_place } = action {
            let ok = self.active.capture(
                kf_id,
                pg_node_idx,
                t_wc,
                g_opt,
                reloc_mode,
                should_query_place,
                left_l0,
                right_l0,
                curr_half,
                candidates,
                landmarks,
                covis_anchor,
                covis_host_wc,
                covis_obs,
            );
            if ok {
                self.pool_imgs_loaded = false;
                self.place_lane = if query_place {
                    PlaceLane::Prep
                } else {
                    PlaceLane::Insert { det: None }
                };
                self.total_kfs_sliced = self.total_kfs_sliced.saturating_add(1);
                self.max_queue_depth = self.max_queue_depth.max(1);
            }
            return ok;
        }
        if matches!(
            action,
            EnqueueAction::CoalesceQueuedToEvictedThenCaptureQueued
        ) {
            std::mem::swap(&mut self.evicted, &mut self.queued);
            self.queued.valid = false;
            self.total_kfs_coalesced = self.total_kfs_coalesced.saturating_add(1);
        }
        let dst = if matches!(
            action,
            EnqueueAction::CaptureQueued | EnqueueAction::CoalesceQueuedToEvictedThenCaptureQueued
        ) {
            &mut self.queued
        } else {
            &mut self.evicted
        };
        let ok = dst.capture(
            kf_id,
            pg_node_idx,
            t_wc,
            g_opt,
            reloc_mode,
            should_query_place,
            left_l0,
            right_l0,
            curr_half,
            candidates,
            landmarks,
            covis_anchor,
            covis_host_wc,
            covis_obs,
        );
        if ok {
            self.total_kfs_sliced = self.total_kfs_sliced.saturating_add(1);
            self.max_queue_depth = self.max_queue_depth.max(2);
        }
        ok
    }

    const fn queue_slots(&self) -> QueueSlots {
        let mut bits = 0_u8;
        if matches!(self.place_lane, PlaceLane::Idle) {
            bits |= QueueSlots::PLACE_IDLE;
        }
        if self.active.valid {
            bits |= QueueSlots::ACTIVE;
        }
        if self.queued.valid {
            bits |= QueueSlots::QUEUED;
        }
        if self.evicted.valid {
            bits |= QueueSlots::EVICTED;
        }
        QueueSlots::new(bits)
    }

    const fn active_lanes(&self) -> ActiveLanes {
        let mut bits = 0_u8;
        if !matches!(self.place_lane, PlaceLane::Idle) {
            bits |= ActiveLanes::PLACE;
        }
        if self.local_vi_ba_polish_slot.is_some() {
            bits |= ActiveLanes::LOCAL_VIBA;
        }
        if self.pg_lane.is_busy() {
            bits |= ActiveLanes::PG;
        }
        if !matches!(self.submap_lane, SubmapLane::Idle) {
            bits |= ActiveLanes::SUBMAP;
        }
        if !matches!(self.global_ba_lane, GlobalBaLane::Idle) {
            bits |= ActiveLanes::GLOBAL_BA;
        }
        ActiveLanes::new(bits)
    }

    fn apply_dispatch(&mut self, outcome: DispatchOutcome) {
        match outcome {
            DispatchOutcome::Done => {}
            DispatchOutcome::StartPg {
                iters,
                shift_gate,
                kf_id,
            } => {
                self.pg_lane
                    .request(iters, shift_gate, PgFollowup::CheckGlobalBa { kf_id });
            }
            DispatchOutcome::StartSubmap {
                old_idx,
                cur_idx,
                kf_id,
            } => {
                if matches!(self.submap_lane, SubmapLane::Idle) {
                    self.submap_lane = SubmapLane::Extract {
                        old_idx,
                        cur_idx,
                        kf_id,
                    };
                }
            }
        }
        self.finish_place_active();
    }

    /// Executes EXACTLY ONE bounded deterministic quantum across the 4 priority lanes (`0 B` heap).
    #[allow(clippy::too_many_arguments)]
    pub fn step_quantum(
        &mut self,
        certivio: &mut CertiVioState,
        world_from_rect0: &mut Pose3,
        last_kf_world_from_rect0: &mut Pose3,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        landmarks: &mut [MapLandmark],
        world_map: &mut WorldMap,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        pool: Option<&DeterministicPool>,
    ) -> bool {
        if matches!(self.place_lane, PlaceLane::Idle) && self.queued.valid {
            self.finish_place_active();
        }
        let decision = select_quantum(QuantumInputs {
            slots: self.queue_slots(),
            lanes: self.active_lanes(),
            submap_turn: self.submap_turn,
        });
        self.last_quantum_tag = "idle";
        let drained_evicted = if decision.drain_evicted_first {
            self.drain_evicted(certivio, rect_intr, baseline_m, stereo_cfg, min_zncc, pool)
        } else {
            false
        };
        self.submap_turn = decision.next_submap_turn;
        match decision.lane {
            QuantumLane::PlacePreemptive | QuantumLane::Place => {
                self.last_quantum_tag = self.place_lane.tag();
                self.total_quanta_executed = self.total_quanta_executed.saturating_add(1);
                self.step_place_lane(
                    certivio, rect_intr, baseline_m, stereo_cfg, min_zncc, pnp_cfg, pool,
                );
                true
            }
            QuantumLane::LocalViBa => {
                if let Some(kf_slot) = self.local_vi_ba_polish_slot.take() {
                    self.last_quantum_tag = "local_vi_ba";
                    self.total_quanta_executed = self.total_quanta_executed.saturating_add(1);
                    crate::neko_slice_sync::run_local_vi_ba_polish_quantum(
                        kf_slot,
                        certivio,
                        world_from_rect0,
                        last_kf_world_from_rect0,
                        keyframes,
                        landmarks,
                        rect_intr,
                        baseline_m,
                        pool,
                    );
                }
                true
            }
            QuantumLane::PgMvcc => {
                self.last_quantum_tag = if self
                    .pg_lane
                    .active
                    .as_ref()
                    .is_some_and(|(s, _, _)| s.phase == crate::pose_graph::PgStepPhase::Pcg)
                {
                    "pg_pcg"
                } else {
                    "pg_assemble"
                };
                self.total_quanta_executed = self.total_quanta_executed.saturating_add(1);
                self.step_pg_lane(
                    certivio,
                    world_from_rect0,
                    last_kf_world_from_rect0,
                    keyframes,
                    landmarks,
                    world_map,
                );
                true
            }
            QuantumLane::Submap => {
                self.last_quantum_tag = self.submap_tag();
                self.total_quanta_executed = self.total_quanta_executed.saturating_add(1);
                self.step_submap_lane(certivio);
                true
            }
            QuantumLane::GlobalBa => {
                self.last_quantum_tag = "global_ba";
                self.total_quanta_executed = self.total_quanta_executed.saturating_add(1);
                self.step_global_ba_lane(certivio, rect_intr, baseline_m, pnp_cfg);
                true
            }
            QuantumLane::EvictedOnly => {
                if drained_evicted {
                    self.last_quantum_tag = "evicted_insert";
                    self.total_quanta_executed = self.total_quanta_executed.saturating_add(1);
                }
                drained_evicted
            }
            QuantumLane::Idle => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_place_insert(
        &mut self,
        certivio: &mut CertiVioState,
        det: Option<LoopDetection>,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pool: Option<&DeterministicPool>,
    ) {
        let out = insert_place_and_dispatch_loop(
            &mut self.active,
            &mut self.pool_imgs_loaded,
            certivio,
            det,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pool,
        );
        self.apply_dispatch(out);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_verify_batch_or_finish(
        &mut self,
        mut prep: PlaceQueryPrep,
        certivio: &mut CertiVioState,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pool: Option<&DeterministicPool>,
    ) {
        let right_opt = self.active.has_right.then_some(&self.active.right_l0);
        let done = certivio.place_db.step_sliced_verify(
            &mut prep,
            PLACE_VERIFY_BATCH,
            &self.active.left_l0,
            right_opt,
            pool,
            self.pool_imgs_loaded,
        );
        if !done {
            self.place_lane = PlaceLane::VerifyTail { prep };
            return;
        }
        let (det, want_photo) = certivio.place_db.finalize_sliced_brief(&prep);
        if det.is_some() {
            self.place_lane = PlaceLane::Insert { det };
        } else if !want_photo {
            // Zero-loop fast finish: inline ~2.5 ms insert keeps Verify+Insert <= 14 ms & stabilizes rho < 1!
            self.dispatch_place_insert(
                certivio, None, rect_intr, baseline_m, stereo_cfg, min_zncc, pool,
            );
        } else {
            self.place_lane = PlaceLane::PhotoFallback {
                cur_pg_idx: prep.cur_pg_idx,
                min_gap: prep.min_gap,
                cur_t_wc: prep.cur_t_wc,
                g_unit: prep.g_unit,
                reloc_mode: prep.relocalize_mode,
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_place_lane(
        &mut self,
        certivio: &mut CertiVioState,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        pool: Option<&DeterministicPool>,
    ) {
        match self.place_lane {
            PlaceLane::Idle => {}
            PlaceLane::Prep => {
                if !self.active.reloc_mode
                    && self.active.kf_id <= certivio.last_loop_kf_id.saturating_add(6)
                {
                    self.dispatch_place_insert(
                        certivio, None, rect_intr, baseline_m, stereo_cfg, min_zncc, pool,
                    );
                    return;
                }
                let cur_wc = certivio
                    .pose_graph
                    .node_pose(self.active.pg_node_idx)
                    .unwrap_or(self.active.t_wc);
                let live_g = certivio.vi_initialized.then_some(certivio.gravity_w);
                let right_opt = self.active.has_right.then_some(&self.active.right_l0);
                self.pool_imgs_loaded = pool
                    .is_some_and(|p| p.load_frozen_place_images(&self.active.left_l0, right_opt));
                let g_unit = live_g.and_then(|g| {
                    let n = g.norm();
                    if n > 1.0 { Some(g / n) } else { None }
                });
                let min_gap = if self.active.reloc_mode { 6 } else { 12 };
                match certivio.place_db.begin_sliced_query(
                    self.active.kf_id,
                    self.active.pg_node_idx,
                    cur_wc,
                    live_g,
                    self.active.reloc_mode,
                    &self.active.left_l0,
                    self.active.has_right,
                    &self.active.candidates,
                    rect_intr,
                    baseline_m,
                    stereo_cfg,
                    min_zncc,
                    pnp_cfg,
                    pool,
                    self.pool_imgs_loaded,
                ) {
                    Ok(prep) => {
                        self.place_lane = if prep.voting_done {
                            PlaceLane::VerifyTail { prep }
                        } else {
                            PlaceLane::Vote { prep }
                        };
                    }
                    Err(true) => {
                        self.place_lane = PlaceLane::PhotoFallback {
                            cur_pg_idx: self.active.pg_node_idx,
                            min_gap,
                            cur_t_wc: cur_wc,
                            g_unit,
                            reloc_mode: self.active.reloc_mode,
                        };
                    }
                    Err(false) => {
                        self.dispatch_place_insert(
                            certivio, None, rect_intr, baseline_m, stereo_cfg, min_zncc, pool,
                        );
                    }
                }
            }
            PlaceLane::Vote { mut prep } => {
                let done = certivio.place_db.step_sliced_vote(
                    &mut prep,
                    &self.active.left_l0,
                    crate::place_db::LSH_HOPS_PER_QUANTUM,
                );
                self.place_lane = if !done {
                    PlaceLane::Vote { prep }
                } else if prep.active_n == 0 {
                    PlaceLane::Insert { det: None }
                } else {
                    PlaceLane::VerifyTail { prep }
                };
            }
            PlaceLane::VerifyTail { prep } => {
                self.step_verify_batch_or_finish(
                    prep, certivio, rect_intr, baseline_m, stereo_cfg, min_zncc, pool,
                );
            }
            PlaceLane::PhotoFallback {
                cur_pg_idx,
                min_gap,
                cur_t_wc,
                g_unit,
                reloc_mode,
            } => {
                let half_opt = self.active.has_half.then_some(&self.active.half);
                let det = certivio.place_db.try_direct_photo_fallback(
                    cur_pg_idx,
                    min_gap,
                    cur_t_wc,
                    g_unit,
                    reloc_mode,
                    &self.active.left_l0,
                    half_opt,
                    rect_intr,
                );
                self.dispatch_place_insert(
                    certivio, det, rect_intr, baseline_m, stereo_cfg, min_zncc, pool,
                );
            }
            PlaceLane::Insert { det } => self.dispatch_place_insert(
                certivio, det, rect_intr, baseline_m, stereo_cfg, min_zncc, pool,
            ),
        }
    }

    fn step_pg_lane(
        &mut self,
        certivio: &mut CertiVioState,
        world_from_rect0: &mut Pose3,
        last_kf_world_from_rect0: &mut Pose3,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        landmarks: &mut [MapLandmark],
        world_map: &mut WorldMap,
    ) {
        if self.pg_lane.active.is_none() {
            let iters = self.pg_lane.pending_iters;
            self.pg_lane.pending_iters = 0;
            let gate = self.pg_lane.pending_gate;
            let followup = self.pg_lane.pending_followup;
            self.pg_lane.pending_followup = PgFollowup::None;
            if let Some(pg_st) = certivio.pose_graph.begin_sliced_optimize(iters) {
                self.pg_lane.active = Some((pg_st, gate, followup));
            } else {
                return;
            }
        }
        let Some((mut pg_st, shift_gate, followup)) = self.pg_lane.active.take() else {
            return;
        };
        let done = certivio.pose_graph.step_sliced_optimize(&mut pg_st);
        if !done {
            self.pg_lane.active = Some((pg_st, shift_gate, followup));
            return;
        }
        self.finish_pg_commit(
            pg_st,
            shift_gate,
            followup,
            certivio,
            world_from_rect0,
            last_kf_world_from_rect0,
            keyframes,
            landmarks,
            world_map,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_pg_commit(
        &mut self,
        pg_st: crate::pose_graph::PgSliceState,
        shift_gate: ShiftGateCfg,
        followup: PgFollowup,
        certivio: &mut CertiVioState,
        world_from_rect0: &mut Pose3,
        last_kf_world_from_rect0: &mut Pose3,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        landmarks: &mut [MapLandmark],
        world_map: &mut WorldMap,
    ) {
        let accepted = pg_st.accepted;
        let (st_gid, st_rev, st_gen) = (pg_st.graph_id, pg_st.base_rev, pg_st.snapshot_gen);
        if accepted > 0
            && let Some(delta_w) = certivio.pose_graph.commit_sliced_tail(pg_st)
        {
            let target_delta = certivio
                .last_pg_node_idx
                .and_then(|idx| certivio.pose_graph.node_pose(idx))
                .map_or(delta_w, |pg_wc| {
                    compose_mvcc_target_delta(&pg_wc, &certivio.last_pg_pose)
                });
            let shifted_wc = target_delta.compose(world_from_rect0);
            let shift_t = world_from_rect0.translation_error_m(&shifted_wc);
            let shift_r = world_from_rect0.rotation_error_rad(&shifted_wc);
            if shift_gate.allow_shift
                && shift_t > shift_gate.min_t
                && shift_t <= shift_gate.max_t
                && shift_r <= shift_gate.max_r
            {
                shift_window_by_delta(&target_delta, world_from_rect0, keyframes, landmarks);
                *last_kf_world_from_rect0 = target_delta.compose(last_kf_world_from_rect0);
                certivio.apply_coherent_world_shift(&target_delta);
                certivio.last_pg_pose = target_delta.compose(&certivio.last_pg_pose);
                certivio.conformal.record_pose_correction(shift_t);
                certivio.cert_bound.record_loop_shift(shift_t);
                if shift_gate.clear_reloc {
                    certivio.reloc_kfs_remaining = 0;
                }
            }
            certivio
                .place_db
                .sync_poses_from_pose_graph(&certivio.pose_graph);
            world_map.sync_from_pose_graph(&certivio.pose_graph);
            let r_d = delta_w.rotation_matrix();
            match &mut self.place_lane {
                PlaceLane::Vote { prep } | PlaceLane::VerifyTail { prep } => {
                    prep.cur_t_wc = delta_w.compose(&prep.cur_t_wc);
                    prep.g_unit = prep.g_unit.map(|g| r_d * g);
                    prep.verify_params.cur_t_wc = prep.cur_t_wc;
                    prep.verify_params.g_unit = prep.g_unit;
                }
                PlaceLane::PhotoFallback {
                    cur_t_wc, g_unit, ..
                } => {
                    *cur_t_wc = delta_w.compose(cur_t_wc);
                    *g_unit = g_unit.map(|g| r_d * g);
                }
                _ => {}
            }
        } else {
            let _ = certivio
                .pose_graph
                .clear_external_slice_gen_if_active(st_gid, st_rev, st_gen);
        }
        match followup {
            PgFollowup::None => {}
            PgFollowup::SubmapWeld {
                old_idx,
                cur_idx,
                kf_id,
            } => {
                certivio.last_loop_kf_id = kf_id;
                self.submap_lane = SubmapLane::Weld { old_idx, cur_idx };
            }
            PgFollowup::CheckGlobalBa { kf_id } => {
                if accepted > 0 {
                    certivio.last_loop_kf_id = kf_id;
                    let bundles = certivio.global_ba.bundle_count();
                    if bundles > 0
                        && (bundles <= 6 || bundles.is_multiple_of(4))
                        && matches!(self.global_ba_lane, GlobalBaLane::Idle)
                    {
                        self.global_ba_lane = GlobalBaLane::Bundles {
                            round: 0,
                            max_rounds: 2,
                            next_bundle: 0,
                            any_updated: false,
                        };
                    }
                }
            }
            PgFollowup::GlobalBaNextRound { round, max_rounds } => {
                if round + 1 < max_rounds {
                    self.global_ba_lane = GlobalBaLane::Bundles {
                        round: round + 1,
                        max_rounds,
                        next_bundle: 0,
                        any_updated: false,
                    };
                } else {
                    certivio.global_ba.mark_refinement_done();
                }
            }
        }
    }

    fn step_submap_lane(&mut self, certivio: &mut CertiVioState) {
        if let Some((old_idx, cur_idx, kf_id)) = step_submap_lane_quantum(
            &mut self.submap_lane,
            certivio,
            SUBMAP_YAWS_PER_SLICE,
            SUBMAP_ICP_CANDS_PER_SLICE,
        ) {
            self.pg_lane.request(
                16,
                ShiftGateCfg::submap(),
                PgFollowup::SubmapWeld {
                    old_idx,
                    cur_idx,
                    kf_id,
                },
            );
        }
    }

    fn step_global_ba_lane(
        &mut self,
        certivio: &mut CertiVioState,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pnp_cfg: StereoPnpConfig,
    ) {
        if let Some((round, max_rounds)) = step_global_ba_lane_quantum(
            &mut self.global_ba_lane,
            certivio,
            rect_intr,
            baseline_m,
            pnp_cfg,
            GLOBAL_BA_BUNDLES_PER_SLICE,
        ) {
            self.pg_lane.request(
                6,
                ShiftGateCfg::ba_polish(),
                PgFollowup::GlobalBaNextRound { round, max_rounds },
            );
        }
    }
}
