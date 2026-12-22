use nalgebra::Vector3;
use rp_domain::{GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::certivio::{CertiVioState, StereoTrackerConfig};
use crate::klt::StereoConfig;
use crate::local_ba::{KeyframeEntry, LOCAL_BA_MAX_KFS, MapLandmark};
use crate::local_map::LocalMapState;
use crate::neko_slice::NekoSliceScheduler;
use crate::neko_slice_ops::{PlaceLane, SubmapLane};
use crate::parallel::DeterministicPool;
use crate::place_db::LoopDetection;
use crate::pnp::{StereoObservation, StereoPnpConfig};
use crate::pose_graph::{PgSliceState, PoseGraph};
use crate::pyramid::PyramidHalfLevels;
use crate::world_map::{WorldMap, WorldMapAnchorResult};

#[derive(Debug, Clone, Copy)]
pub(crate) struct ShiftGateCfg {
    pub(crate) allow_shift: bool,
    pub(crate) min_t: f64,
    pub(crate) max_t: f64,
    pub(crate) max_r: f64,
    pub(crate) clear_reloc: bool,
}

impl ShiftGateCfg {
    pub(crate) const fn submap() -> Self {
        Self {
            allow_shift: true,
            min_t: 0.0,
            max_t: 10.0,
            max_r: 1.40,
            clear_reloc: true,
        }
    }

    pub(crate) const fn covis(inliers: usize, reproj: f64) -> Self {
        Self {
            allow_shift: inliers >= 12 && reproj <= 1.50,
            min_t: 0.03,
            max_t: 1.20,
            max_r: 0.25,
            clear_reloc: false,
        }
    }

    pub(crate) const fn ba_polish() -> Self {
        Self {
            allow_shift: true,
            min_t: 0.03,
            max_t: 1.50,
            max_r: 0.30,
            clear_reloc: false,
        }
    }

    pub(crate) fn place_loop(det: LoopDetection, reloc_mode: bool) -> Self {
        let (max_t, max_r) = if det.is_photometric {
            (1.6, 0.35)
        } else if reloc_mode {
            (10.0, 1.40)
        } else if det.inliers >= 18 && det.mean_reproj_px <= 1.35 {
            (8.0, 0.85)
        } else {
            (3.5, 0.70)
        };
        let allow_shift = reloc_mode || (det.inliers >= 14 && det.mean_reproj_px <= 1.50);
        Self {
            allow_shift,
            min_t: if reloc_mode { 0.0 } else { 0.03 },
            max_t,
            max_r,
            clear_reloc: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PgFollowup {
    None,
    CheckGlobalBa {
        kf_id: u64,
    },
    GlobalBaNextRound {
        round: usize,
        max_rounds: usize,
    },
    SubmapWeld {
        old_idx: usize,
        cur_idx: usize,
        kf_id: u64,
    },
}

#[derive(Debug)]
pub(crate) struct PgLane {
    pub(crate) active: Option<(PgSliceState, ShiftGateCfg, PgFollowup)>,
    pub(crate) pending_iters: usize,
    pub(crate) pending_gate: ShiftGateCfg,
    pub(crate) pending_followup: PgFollowup,
}

impl PgLane {
    pub(crate) const fn idle() -> Self {
        Self {
            active: None,
            pending_iters: 0,
            pending_gate: ShiftGateCfg::ba_polish(),
            pending_followup: PgFollowup::None,
        }
    }

    pub(crate) const fn is_busy(&self) -> bool {
        self.active.is_some() || self.pending_iters > 0
    }

    pub(crate) fn request(&mut self, iters: usize, gate: ShiftGateCfg, followup: PgFollowup) {
        if self.pending_iters == 0 {
            self.pending_iters = iters;
            self.pending_gate = gate;
            self.pending_followup = followup;
        } else {
            self.pending_iters = self.pending_iters.max(iters);
            self.pending_gate.allow_shift |= gate.allow_shift;
            self.pending_gate.min_t = self.pending_gate.min_t.min(gate.min_t);
            self.pending_gate.max_t = self.pending_gate.max_t.max(gate.max_t);
            self.pending_gate.max_r = self.pending_gate.max_r.max(gate.max_r);
            self.pending_gate.clear_reloc |= gate.clear_reloc;
            if matches!(self.pending_followup, PgFollowup::None) {
                self.pending_followup = followup;
            }
        }
    }
}

/// Offloaded pose-graph snapshot for controlled `Async-OS` scheduling benchmark only.
/// Non-`Copy`, non-`Clone`: binds `(graph_id, base_rev, snapshot_gen)` to prevent foreign/stale replay.
#[derive(Debug)]
pub struct AsyncPgDispatch {
    pub(crate) graph_id: u64,
    pub(crate) base_rev: u64,
    pub(crate) snapshot_gen: u64,
    pub(crate) pg_clone: PoseGraph,
    pub(crate) iters: usize,
    pub(crate) n_snap: usize,
    pub(crate) m_snap: usize,
    pub(crate) snap_end_pose: Pose3,
    pub(crate) gate: ShiftGateCfg,
    pub(crate) followup: PgFollowup,
}

/// Completed result from an OS background `PoseGraph::optimize` worker thread.
/// Non-`Copy`, non-`Clone`: moved by value into `commit_async_pg` and `(graph_id, base_rev, snapshot_gen)` checked (closes A28-M02).
#[derive(Debug)]
pub struct AsyncPgCompleted {
    pub(crate) graph_id: u64,
    pub(crate) base_rev: u64,
    pub(crate) snapshot_gen: u64,
    pub(crate) n_snap: usize,
    pub(crate) m_snap: usize,
    pub(crate) snap_end_pose: Pose3,
    pub(crate) accepted: usize,
    pub(crate) opt_poses: Vec<Pose3>,
    pub(crate) gate: ShiftGateCfg,
    pub(crate) followup: PgFollowup,
}

impl AsyncPgCompleted {
    #[must_use]
    pub const fn snapshot_gen(&self) -> u64 {
        self.snapshot_gen
    }

    #[must_use]
    pub const fn accepted(&self) -> usize {
        self.accepted
    }
}

impl AsyncPgDispatch {
    #[must_use]
    pub const fn snapshot_gen(&self) -> u64 {
        self.snapshot_gen
    }

    #[must_use]
    pub fn execute_on_worker(mut self) -> AsyncPgCompleted {
        let accepted = if let Some(mut st) = self.pg_clone.begin_sliced_optimize(self.iters) {
            while !self.pg_clone.step_sliced_optimize(&mut st) {}
            st.accepted
        } else {
            0
        };
        let opt_poses = self.pg_clone.copy_slice_poses_to_vec(self.n_snap);
        AsyncPgCompleted {
            graph_id: self.graph_id,
            base_rev: self.base_rev,
            snapshot_gen: self.snapshot_gen,
            n_snap: self.n_snap,
            m_snap: self.m_snap,
            snap_end_pose: self.snap_end_pose,
            accepted,
            opt_poses,
            gate: self.gate,
            followup: self.followup,
        }
    }
}

impl NekoSliceScheduler {
    pub fn take_pending_pg_async(&mut self, certivio: &mut CertiVioState) -> Option<AsyncPgDispatch> {
        if self.pg_lane.active.is_some() || self.pg_lane.pending_iters == 0 {
            return None;
        }
        let n_snap = certivio.pose_graph.node_count();
        let m_snap = certivio.pose_graph.edge_count();
        if n_snap < 3 || m_snap < 2 {
            self.pg_lane.pending_iters = 0;
            self.pg_lane.pending_followup = PgFollowup::None;
            return None;
        }
        let iters = self.pg_lane.pending_iters;
        self.pg_lane.pending_iters = 0;
        let gate = self.pg_lane.pending_gate;
        let followup = self.pg_lane.pending_followup;
        self.pg_lane.pending_followup = PgFollowup::None;
        let snap_end_pose = certivio.pose_graph.node_pose(n_snap - 1)?;
        let (graph_id, base_rev, snapshot_gen) = certivio.pose_graph.mint_external_slice_gen()?;
        let mut pg_clone = certivio.pose_graph.clone();
        pg_clone.job_recorder = None;
        Some(AsyncPgDispatch {
            graph_id,
            base_rev,
            snapshot_gen,
            pg_clone,
            iters,
            n_snap,
            m_snap,
            snap_end_pose,
            gate,
            followup,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
    pub fn commit_async_pg(
        &mut self,
        done: AsyncPgCompleted,
        certivio: &mut CertiVioState,
        world_from_rect0: &mut Pose3,
        last_kf_world_from_rect0: &mut Pose3,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        landmarks: &mut [MapLandmark],
        world_map: &mut WorldMap,
    ) -> bool {
        if done.accepted == 0 {
            return certivio.pose_graph.clear_external_slice_gen_if_active(
                done.graph_id,
                done.base_rev,
                done.snapshot_gen,
            );
        }
        let Some(pg_st) = certivio.pose_graph.stage_external_slice_poses(
            done.graph_id,
            done.base_rev,
            done.snapshot_gen,
            done.n_snap,
            done.m_snap,
            done.snap_end_pose,
            done.accepted,
            &done.opt_poses,
        ) else {
            return false;
        };
        certivio.pose_graph.total_optimizations =
            certivio.pose_graph.total_optimizations.saturating_add(1);
        self.finish_pg_commit(
            pg_st,
            done.gate,
            done.followup,
            certivio,
            world_from_rect0,
            last_kf_world_from_rect0,
            keyframes,
            landmarks,
            world_map,
        );
        true
    }

    pub(crate) const fn submap_tag(&self) -> &'static str {
        match self.submap_lane {
            SubmapLane::Extract { .. } => "submap_extract",
            SubmapLane::Coarse { .. } => "submap_coarse",
            SubmapLane::Refine { .. } => "submap_refine",
            SubmapLane::Weld { .. } => "submap_weld",
            SubmapLane::Idle => "idle",
        }
    }

    /// Deterministically flushes all remaining in-flight slices at trajectory drain (`0 B` heap).
    #[allow(clippy::too_many_arguments)]
    pub fn flush_all(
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
    ) {
        let mut guard = 0_usize;
        while !self.is_idle() && guard < 2048 {
            let _ = self.step_quantum(
                certivio,
                world_from_rect0,
                last_kf_world_from_rect0,
                keyframes,
                landmarks,
                world_map,
                rect_intr,
                baseline_m,
                stereo_cfg,
                min_zncc,
                pnp_cfg,
                pool,
            );
            guard += 1;
        }
    }

    pub(crate) fn finish_place_active(&mut self) {
        self.active.valid = false;
        self.pool_imgs_loaded = false;
        if self.queued.valid {
            std::mem::swap(&mut self.active, &mut self.queued);
            self.queued.valid = false;
            self.place_lane = if self.active.should_query_place {
                PlaceLane::Prep
            } else {
                PlaceLane::Insert { det: None }
            };
        } else {
            self.place_lane = PlaceLane::Idle;
        }
    }
}

impl LocalMapState {
    pub fn step_neko_slice_quantum(
        &mut self,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        tracker_cfg: StereoTrackerConfig,
        pool: Option<&DeterministicPool>,
    ) -> bool {
        self.neko_slice.step_quantum(
            &mut self.certivio,
            &mut self.world_from_rect0,
            &mut self.last_kf_world_from_rect0,
            &mut self.keyframes,
            &mut self.landmarks,
            &mut self.world_map,
            rect_intr,
            baseline_m,
            stereo_cfg,
            tracker_cfg.min_zncc,
            tracker_cfg.pnp,
            pool,
        )
    }

    pub fn take_pending_pg_async(&mut self) -> Option<AsyncPgDispatch> {
        self.neko_slice.take_pending_pg_async(&mut self.certivio)
    }

    pub fn commit_async_pg(&mut self, done: AsyncPgCompleted) -> bool {
        self.neko_slice.commit_async_pg(
            done,
            &mut self.certivio,
            &mut self.world_from_rect0,
            &mut self.last_kf_world_from_rect0,
            &mut self.keyframes,
            &mut self.landmarks,
            &mut self.world_map,
        )
    }

    pub fn flush_neko_slice(
        &mut self,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        tracker_cfg: StereoTrackerConfig,
        pool: Option<&DeterministicPool>,
    ) {
        self.neko_slice.flush_all(
            &mut self.certivio,
            &mut self.world_from_rect0,
            &mut self.last_kf_world_from_rect0,
            &mut self.keyframes,
            &mut self.landmarks,
            &mut self.world_map,
            rect_intr,
            baseline_m,
            stereo_cfg,
            tracker_cfg.min_zncc,
            tracker_cfg.pnp,
            pool,
        );
    }
}

/// Synchronous fallback for global loop closure (used only when snapshot dims mismatch in unit tests).
#[allow(clippy::too_many_arguments)]
pub(crate) fn process_global_loop_sync_fallback(
    certivio: &mut CertiVioState,
    kf_id: u64,
    new_node_idx: usize,
    g_opt: Option<Vector3<f64>>,
    reloc_mode: bool,
    should_query: bool,
    world_from_rect0: &mut Pose3,
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    landmarks: &mut [MapLandmark],
    world_map: &mut WorldMap,
    covis_anchor: Option<WorldMapAnchorResult>,
    covis_obs: &[StereoObservation],
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    curr_half: Option<&PyramidHalfLevels>,
    candidates: &[Keypoint],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: StereoConfig,
    min_zncc: f32,
    pnp_cfg: StereoPnpConfig,
    pool: Option<&DeterministicPool>,
) -> Option<LoopDetection> {
    let det = if should_query {
        certivio.place_db.query_and_verify_loop(
            kf_id,
            new_node_idx,
            *world_from_rect0,
            g_opt,
            reloc_mode,
            left_l0,
            right_l0,
            curr_half,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pnp_cfg,
            pool,
        )
    } else {
        None
    };
    let _ = certivio.place_db.insert_keyframe_enriched(
        kf_id,
        new_node_idx,
        *world_from_rect0,
        left_l0,
        right_l0,
        curr_half,
        candidates,
        rect_intr,
        baseline_m,
        stereo_cfg,
        min_zncc,
        landmarks,
        pool,
    );
    let Some(loop_det) = det else {
        if certivio.vi_initialized
            && let Some(sub_res) = certivio.submap_icp.try_close_online(
                new_node_idx,
                certivio.gravity_w,
                reloc_mode,
                &mut certivio.pose_graph,
                &mut certivio.global_sba,
                certivio.place_db.photo_loop_db.keyframes_slice(),
                &mut certivio.pcm,
            )
            && let Some(opt_wc) = certivio.pose_graph.node_pose(new_node_idx)
        {
            let delta_w = crate::submap_icp::shift_window_rigidly_to(
                world_from_rect0,
                opt_wc,
                keyframes,
                landmarks,
            );
            certivio.apply_coherent_world_shift(&delta_w);
            certivio.reloc_kfs_remaining = 0;
            certivio
                .place_db
                .sync_poses_from_pose_graph(&certivio.pose_graph);
            world_map.sync_from_pose_graph(&certivio.pose_graph);
            certivio.last_pg_pose = *world_from_rect0;
            certivio.last_loop_kf_id = kf_id;
            return Some(LoopDetection {
                old_kf_id: 0,
                old_kf_idx: 0,
                old_pg_node_idx: sub_res.old_pg_idx,
                t_old_from_curr: sub_res.t_old_from_curr,
                inliers: sub_res.inliers,
                mean_reproj_px: sub_res.rmse_m * 10.0,
                is_photometric: false,
            });
        }
        let anc = covis_anchor?;
        let (det_out, shift_delta, last_pg) = crate::cert_pcm::apply_covis_anchor_loop(
            kf_id,
            certivio.last_loop_kf_id,
            new_node_idx,
            g_opt,
            anc,
            covis_obs,
            world_from_rect0,
            keyframes,
            landmarks,
            &mut certivio.pose_graph,
            &mut certivio.global_ba,
            &mut certivio.pcm,
            &mut certivio.place_db,
            world_map,
            rect_intr,
            baseline_m,
            pnp_cfg,
        )?;
        if let Some(delta_w) = shift_delta {
            certivio.apply_coherent_world_shift(&delta_w);
        }
        certivio.last_pg_pose = last_pg;
        certivio.last_loop_kf_id = kf_id;
        return Some(det_out);
    };
    if loop_det.old_pg_node_idx >= new_node_idx
        || !certivio.pcm.verify_and_insert(
            loop_det.old_pg_node_idx,
            new_node_idx,
            loop_det.t_old_from_curr,
            loop_det.is_photometric,
            !loop_det.is_photometric && loop_det.inliers >= 16,
        )
    {
        return None;
    }
    let (w_r, w_t) = if loop_det.is_photometric {
        if loop_det.inliers >= 52 {
            (240.0, 120.0)
        } else {
            (180.0, 90.0)
        }
    } else if loop_det.inliers >= 16 {
        (600.0, 300.0)
    } else {
        (320.0, 160.0)
    };
    let edge_idx = certivio.pose_graph.edge_count();
    if !certivio.pose_graph.add_edge(
        loop_det.old_pg_node_idx,
        new_node_idx,
        loop_det.t_old_from_curr,
        w_r,
        w_t,
        true,
    ) {
        return None;
    }
    if !loop_det.is_photometric {
        let (obs_slice, mask_slice) = certivio.place_db.last_verified_obs();
        certivio.global_ba.record_verified_loop(
            loop_det.old_pg_node_idx,
            new_node_idx,
            edge_idx,
            obs_slice,
            mask_slice,
        );
        if let Some(old_wc) = certivio.pose_graph.node_pose(loop_det.old_pg_node_idx) {
            certivio.global_sba.record_place_loop_obs(
                &certivio.place_db,
                loop_det.old_kf_idx,
                loop_det.old_pg_node_idx,
                new_node_idx,
                &old_wc,
                rect_intr,
                baseline_m,
                obs_slice,
                mask_slice,
                landmarks,
            );
        }
    }
    if certivio.pose_graph.optimize(10) == 0 {
        return None;
    }
    let bundles = certivio.global_ba.bundle_count();
    if bundles <= 6 || bundles.is_multiple_of(4) {
        let _ = certivio.global_ba.refine_pose_graph(
            &mut certivio.pose_graph,
            rect_intr,
            baseline_m,
            pnp_cfg,
            2,
        );
    }
    let opt_wc = certivio.pose_graph.node_pose(new_node_idx)?;
    let old_wc = *world_from_rect0;
    let shift_t = old_wc.translation_error_m(&opt_wc);
    let shift_r = old_wc.rotation_error_rad(&opt_wc);
    let (max_t, max_r) = if loop_det.is_photometric {
        (1.6, 0.35)
    } else if reloc_mode {
        (10.0, 1.40)
    } else if loop_det.inliers >= 18 && loop_det.mean_reproj_px <= 1.35 {
        (8.0, 0.85)
    } else {
        (3.5, 0.70)
    };
    if shift_t > max_t || shift_r > max_r {
        return None;
    }
    if reloc_mode || (shift_t > 0.03 && loop_det.inliers >= 14 && loop_det.mean_reproj_px <= 1.50) {
        let delta_w = crate::submap_icp::shift_window_rigidly_to(
            world_from_rect0,
            opt_wc,
            keyframes,
            landmarks,
        );
        certivio.apply_coherent_world_shift(&delta_w);
        certivio.reloc_kfs_remaining = 0;
    }
    certivio
        .place_db
        .sync_poses_from_pose_graph(&certivio.pose_graph);
    world_map.sync_from_pose_graph(&certivio.pose_graph);
    certivio.last_pg_pose = *world_from_rect0;
    certivio.last_loop_kf_id = kf_id;
    Some(loop_det)
}

/// Zero-allocation live `NeuroPlaceNet` + 4-Barrier `NeuroCert` secondary loop-proposal hook.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_live_neuro_loop_hook(
    certivio: &mut CertiVioState,
    left_l0: &GrayImageBuf,
    inserted_idx: usize,
    new_node_idx: usize,
    reloc_mode: bool,
    allow_query: bool,
    g_opt: Option<Vector3<f64>>,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
) -> Option<LoopDetection> {
    if (certivio.epipolar_so3.feature_flags & crate::cert_pcm::FEAT_LIVE_NEURO) == 0 {
        return None;
    }
    let g_unit = g_opt.and_then(|g| (g.norm() > 1.0).then(|| g / g.norm()));
    let kfs = &certivio.place_db.keyframes[..certivio.place_db.kf_count];
    certivio.place_db.neuro_vpr.observe_and_maybe_propose_loop(
        left_l0,
        inserted_idx,
        new_node_idx,
        if reloc_mode { 6 } else { 12 },
        allow_query,
        kfs,
        rect_intr,
        baseline_m,
        g_unit,
        &mut certivio.pcm,
        &mut certivio.neuro_firewall,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_local_vi_ba_polish_quantum(
    kf_slot: usize,
    certivio: &mut CertiVioState,
    world_from_rect0: &mut Pose3,
    last_kf_world_from_rect0: &mut Pose3,
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    landmarks: &mut [MapLandmark],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    pool: Option<&DeterministicPool>,
) {
    let mut ord = [0_usize; LOCAL_BA_MAX_KFS];
    let mut cnt = 0_usize;
    for (slot, kf) in keyframes.iter().enumerate() {
        if kf.valid {
            ord[cnt] = slot;
            cnt += 1;
        }
    }
    ord[..cnt].sort_unstable_by_key(|&s| keyframes[s].kf_id);
    if let Some(delta_w) = certivio.polish_vi_ba_quantum(
        kf_slot,
        keyframes,
        &ord[..cnt],
        landmarks,
        rect_intr,
        baseline_m,
        pool,
        4,
    ) {
        *world_from_rect0 = delta_w.compose(world_from_rect0);
        *last_kf_world_from_rect0 = delta_w.compose(last_kf_world_from_rect0);
    }
}
