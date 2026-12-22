use nalgebra::Vector3;
use rp_domain::{GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::certivio::CertiVioState;
use crate::klt::StereoConfig;
use crate::local_ba::{MAX_MAP_LANDMARKS, MapLandmark};
use crate::neko_slice_sync::ShiftGateCfg;
use crate::parallel::DeterministicPool;
use crate::parallel_place::PlaceQueryPrep;
use crate::place_db::{LoopDetection, MAX_QUERY_FEATS};
use crate::pnp::StereoObservation;
use crate::pyramid::PyramidHalfLevels;
use crate::submap_icp::SubmapSliceJob;
use crate::world_map::WorldMapAnchorResult;

pub(crate) const MAX_COVIS_OBS_SNAP: usize = 64;

/// Pre-allocated immutable snapshot of a committed keyframe (`0` heap allocs during ticks).
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct FrozenKfSnapshot {
    pub valid: bool,
    pub kf_id: u64,
    pub pg_node_idx: usize,
    pub t_wc: Pose3,
    pub g_opt: Option<Vector3<f64>>,
    pub reloc_mode: bool,
    pub should_query_place: bool,
    pub has_right: bool,
    pub has_half: bool,
    pub left_l0: GrayImageBuf,
    pub right_l0: GrayImageBuf,
    pub half: PyramidHalfLevels,
    pub candidates: Vec<Keypoint>,
    pub landmarks: Vec<MapLandmark>,
    pub covis_anchor: Option<WorldMapAnchorResult>,
    pub covis_host_wc: Option<Pose3>,
    pub covis_obs: Vec<StereoObservation>,
}

impl FrozenKfSnapshot {
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let w = width.max(16);
        let h = height.max(16);
        let mk_img = || GrayImageBuf::new(w, h).unwrap_or_else(|_| unreachable!());
        let mk_pyr = || PyramidHalfLevels::new(w, h).unwrap_or_else(|_| unreachable!());
        Self {
            valid: false,
            kf_id: 0,
            pg_node_idx: 0,
            t_wc: Pose3::identity(),
            g_opt: None,
            reloc_mode: false,
            should_query_place: false,
            has_right: false,
            has_half: false,
            left_l0: mk_img(),
            right_l0: mk_img(),
            half: mk_pyr(),
            candidates: Vec::with_capacity(MAX_QUERY_FEATS),
            landmarks: Vec::with_capacity(MAX_MAP_LANDMARKS),
            covis_anchor: None,
            covis_host_wc: None,
            covis_obs: Vec::with_capacity(MAX_COVIS_OBS_SNAP),
        }
    }

    pub fn reset(&mut self) {
        self.valid = false;
        self.candidates.clear();
        self.landmarks.clear();
        self.covis_anchor = None;
        self.covis_host_wc = None;
        self.covis_obs.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture(
        &mut self,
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
        covis_host_wc: Option<Pose3>,
        covis_obs: &[StereoObservation],
    ) -> bool {
        if self.left_l0.as_slice().len() != left_l0.as_slice().len() {
            return false;
        }
        self.left_l0
            .as_mut_slice()
            .copy_from_slice(left_l0.as_slice());
        if let Some(r_img) = right_l0
            && self.right_l0.as_slice().len() == r_img.as_slice().len()
        {
            self.right_l0
                .as_mut_slice()
                .copy_from_slice(r_img.as_slice());
            self.has_right = true;
        } else {
            self.has_right = false;
        }
        if let Some(h) = curr_half
            && self.half.l1.as_slice().len() == h.l1.as_slice().len()
            && self.half.l2.as_slice().len() == h.l2.as_slice().len()
            && self.half.l3.as_slice().len() == h.l3.as_slice().len()
        {
            self.half.l1.as_mut_slice().copy_from_slice(h.l1.as_slice());
            if should_query_place {
                self.half.l2.as_mut_slice().copy_from_slice(h.l2.as_slice());
                self.half.l3.as_mut_slice().copy_from_slice(h.l3.as_slice());
            }
            self.has_half = true;
        } else {
            self.has_half = false;
        }
        self.candidates.clear();
        let cn = candidates.len().min(MAX_QUERY_FEATS);
        self.candidates.extend_from_slice(&candidates[..cn]);
        self.landmarks.clear();
        for lm in landmarks.iter().take(MAX_MAP_LANDMARKS) {
            if lm.active {
                self.landmarks.push(*lm);
            }
        }
        self.covis_anchor = covis_anchor;
        self.covis_host_wc = covis_host_wc;
        self.covis_obs.clear();
        let on = covis_obs.len().min(MAX_COVIS_OBS_SNAP);
        self.covis_obs.extend_from_slice(&covis_obs[..on]);
        self.kf_id = kf_id;
        self.pg_node_idx = pg_node_idx;
        self.t_wc = t_wc;
        self.g_opt = g_opt;
        self.reloc_mode = reloc_mode;
        self.should_query_place = should_query_place;
        self.valid = true;
        true
    }
}

/// Drains an evicted keyframe snapshot cleanly on a non-KF tick (never stalls the KF tick).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_evicted_snapshot(
    q: &mut FrozenKfSnapshot,
    certivio: &mut CertiVioState,
    submap_lane: &mut SubmapLane,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: StereoConfig,
    min_zncc: f32,
    pool: Option<&DeterministicPool>,
) -> Option<(usize, ShiftGateCfg, u64)> {
    if !q.valid {
        return None;
    }
    q.valid = false;
    let q_wc = certivio
        .pose_graph
        .node_pose(q.pg_node_idx)
        .unwrap_or(q.t_wc);
    let q_right = q.has_right.then_some(&q.right_l0);
    if let Some(ins_idx) = certivio.place_db.insert_keyframe_enriched(
        q.kf_id,
        q.pg_node_idx,
        q.t_wc,
        &q.left_l0,
        q_right,
        q.has_half.then_some(&q.half),
        &[],
        rect_intr,
        baseline_m,
        stereo_cfg,
        min_zncc,
        &q.landmarks,
        pool,
    ) {
        certivio.place_db.update_keyframe_pose(ins_idx, q_wc);
        let _ = crate::neko_slice_sync::run_live_neuro_loop_hook(
            certivio,
            &q.left_l0,
            ins_idx,
            q.pg_node_idx,
            q.reloc_mode,
            false,
            q.g_opt,
            rect_intr,
            baseline_m,
        );
    }
    if matches!(*submap_lane, SubmapLane::Idle)
        && certivio.vi_initialized
        && let Some(old_idx) = certivio.submap_icp.find_online_candidate(
            q.pg_node_idx,
            certivio.gravity_w,
            q.reloc_mode,
            &certivio.pose_graph,
        )
    {
        *submap_lane = SubmapLane::Extract {
            old_idx,
            cur_idx: q.pg_node_idx,
            kf_id: q.kf_id,
        };
    }
    if let Some(anc) = q.covis_anchor
        && let Some(gate) = try_record_covis_anchor_edge(
            certivio,
            q.kf_id,
            q.pg_node_idx,
            q.t_wc,
            q.covis_host_wc,
            q.g_opt,
            anc,
            &q.covis_obs,
        )
    {
        return Some((8, gate, q.kf_id));
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum DispatchOutcome {
    Done,
    StartPg {
        iters: usize,
        shift_gate: ShiftGateCfg,
        kf_id: u64,
    },
    StartSubmap {
        old_idx: usize,
        cur_idx: usize,
        kf_id: u64,
    },
}

/// Immediately verifies & records a `WorldMap` covisibility anchor loop edge using the exact
/// capture-time `(cur_wc_cap, host_wc_cap, g_opt_cap)` world frame (`0` frame drift, `0 B` heap).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_record_covis_anchor_edge(
    certivio: &mut CertiVioState,
    kf_id: u64,
    new_node_idx: usize,
    cur_wc_cap: Pose3,
    host_wc_cap: Option<Pose3>,
    g_opt_cap: Option<Vector3<f64>>,
    anc: WorldMapAnchorResult,
    covis_obs: &[StereoObservation],
) -> Option<ShiftGateCfg> {
    if kf_id <= certivio.last_loop_kf_id.saturating_add(10)
        || anc.inliers < 10
        || anc.mean_reproj_px > 1.65
    {
        return None;
    }
    let host_pg_idx = anc.host_pg_idx?;
    if new_node_idx < host_pg_idx + 12 {
        return None;
    }
    let host_wc = host_wc_cap.or_else(|| certivio.pose_graph.node_pose(host_pg_idx))?;
    let g_ok = g_opt_cap.is_none_or(|g| {
        let gn = g.norm();
        if gn <= 1.0 {
            return true;
        }
        let gu = g / gn;
        let g_cur = cur_wc_cap.rotation_matrix().transpose() * gu;
        let g_anc = anc.solo_wc.rotation_matrix().transpose() * gu;
        g_cur.dot(&g_anc) >= 0.978
    });
    if !g_ok {
        return None;
    }
    let t_old_from_curr = host_wc.inverse().compose(&anc.solo_wc);
    if !certivio.pcm.verify_and_insert(
        host_pg_idx,
        new_node_idx,
        t_old_from_curr,
        false,
        anc.inliers >= 14,
    ) {
        return None;
    }
    let edge_idx = certivio.pose_graph.edge_count();
    if !certivio.pose_graph.add_edge(
        host_pg_idx,
        new_node_idx,
        t_old_from_curr,
        280.0,
        140.0,
        true,
    ) {
        return None;
    }
    let n_covis = anc.inliers.min(covis_obs.len());
    certivio.global_ba.record_verified_world_loop(
        host_pg_idx,
        new_node_idx,
        edge_idx,
        &host_wc,
        &covis_obs[..n_covis],
    );
    certivio.last_loop_kf_id = kf_id;
    Some(ShiftGateCfg::covis(anc.inliers, anc.mean_reproj_px))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_place_and_dispatch_loop(
    active: &mut FrozenKfSnapshot,
    pool_imgs_loaded: &mut bool,
    certivio: &mut CertiVioState,
    det: Option<LoopDetection>,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: StereoConfig,
    min_zncc: f32,
    pool: Option<&DeterministicPool>,
) -> DispatchOutcome {
    let new_node_idx = active.pg_node_idx;
    let kf_id = active.kf_id;
    let reloc_mode = active.reloc_mode;
    let cur_wc = certivio
        .pose_graph
        .node_pose(new_node_idx)
        .unwrap_or(active.t_wc);
    let right_opt = active.has_right.then_some(&active.right_l0);
    let half_opt = active.has_half.then_some(&active.half);
    if !*pool_imgs_loaded {
        *pool_imgs_loaded =
            pool.is_some_and(|p| p.load_frozen_place_images(&active.left_l0, right_opt));
    }
    let mut det = det;
    let mut from_neuro = false;
    if let Some(inserted_idx) = certivio.place_db.insert_keyframe_enriched_opt_frozen(
        kf_id,
        new_node_idx,
        active.t_wc,
        &active.left_l0,
        right_opt,
        half_opt,
        &active.candidates,
        rect_intr,
        baseline_m,
        stereo_cfg,
        min_zncc,
        &active.landmarks,
        pool,
        *pool_imgs_loaded,
    ) {
        certivio.place_db.update_keyframe_pose(inserted_idx, cur_wc);
        if let Some(nd) = crate::neko_slice_sync::run_live_neuro_loop_hook(
            certivio,
            &active.left_l0,
            inserted_idx,
            new_node_idx,
            reloc_mode,
            det.is_none() && active.should_query_place,
            active.g_opt,
            rect_intr,
            baseline_m,
        ) {
            det = Some(nd);
            from_neuro = true;
        }
    }

    if let Some(loop_det) = det {
        let pcm_ok = from_neuro
            || certivio.pcm.verify_and_insert(
                loop_det.old_pg_node_idx,
                new_node_idx,
                loop_det.t_old_from_curr,
                loop_det.is_photometric,
                !loop_det.is_photometric && loop_det.inliers >= 16,
            );
        if loop_det.old_pg_node_idx < new_node_idx && pcm_ok {
            let (w_r, w_t) = if loop_det.is_photometric {
                if loop_det.inliers >= 52 {
                    (240.0, 120.0)
                } else {
                    (180.0, 90.0)
                }
            } else if !from_neuro && loop_det.inliers >= 16 {
                (600.0, 300.0)
            } else {
                (320.0, 160.0)
            };
            let edge_idx = certivio.pose_graph.edge_count();
            if certivio.pose_graph.add_edge(
                loop_det.old_pg_node_idx,
                new_node_idx,
                loop_det.t_old_from_curr,
                w_r,
                w_t,
                true,
            ) {
                if !loop_det.is_photometric && !from_neuro {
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
                            &mut active.landmarks,
                        );
                    }
                }
                certivio.last_loop_kf_id = kf_id;
                return DispatchOutcome::StartPg {
                    iters: 6,
                    shift_gate: ShiftGateCfg::place_loop(loop_det, reloc_mode),
                    kf_id,
                };
            }
        }
        return DispatchOutcome::Done;
    }

    if certivio.vi_initialized
        && let Some(old_idx) = certivio.submap_icp.find_online_candidate(
            new_node_idx,
            certivio.gravity_w,
            reloc_mode,
            &certivio.pose_graph,
        )
    {
        return DispatchOutcome::StartSubmap {
            old_idx,
            cur_idx: new_node_idx,
            kf_id,
        };
    }

    if let Some(anc) = active.covis_anchor
        && let Some(gate) = try_record_covis_anchor_edge(
            certivio,
            kf_id,
            new_node_idx,
            active.t_wc,
            active.covis_host_wc,
            active.g_opt,
            anc,
            &active.covis_obs,
        )
    {
        return DispatchOutcome::StartPg {
            iters: 8,
            shift_gate: gate,
            kf_id,
        };
    }
    DispatchOutcome::Done
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_place_brief_gate(
    prep: &PlaceQueryPrep,
    cand_results: &[Result<crate::parallel_place::PlaceCandVerified, u8>],
    pending: &mut [crate::photometric::PendingLoopCandidate; 4],
    pending_head: &mut usize,
    match_obs: &mut Vec<StereoObservation>,
    pnp_mask: &mut [u8],
    total_verified_loops: &mut u64,
    brief_diag_funnel: &mut [u64; 8],
    last_brief_loop_kf_id: &mut u64,
) -> (Option<LoopDetection>, bool) {
    for res_cell in cand_results.iter().take(prep.active_n) {
        let res_opt = match *res_cell {
            Ok(v) => {
                brief_diag_funnel[6] += 1;
                v
            }
            Err(1) => {
                brief_diag_funnel[2] += 1;
                continue;
            }
            Err(2) => {
                brief_diag_funnel[3] += 1;
                continue;
            }
            Err(3) => {
                brief_diag_funnel[4] += 1;
                continue;
            }
            Err(_) => {
                brief_diag_funnel[5] += 1;
                continue;
            }
        };
        let old_pg_idx = res_opt.old_pg_idx;
        let correction_delta_w = res_opt.implied_t_wc.compose(&prep.cur_t_wc.inverse());
        let consistent = pending.iter().any(|p| {
            p.valid
                && prep.cur_pg_idx > p.cur_pg_idx
                && prep.cur_pg_idx <= p.cur_pg_idx.saturating_add(6)
                && old_pg_idx.abs_diff(p.old_pg_idx) <= 12
                && p.correction_delta_w
                    .translation_error_m(&correction_delta_w)
                    < 0.45
                && p.correction_delta_w.rotation_error_rad(&correction_delta_w) < 0.20
        });
        let ultra_confident = res_opt.inliers >= 16
            && res_opt.mean_reproj_px <= 1.35
            && res_opt.span_u >= 85.0
            && res_opt.span_v >= 65.0;

        pending[*pending_head] = crate::photometric::PendingLoopCandidate {
            cur_pg_idx: prep.cur_pg_idx,
            old_pg_idx,
            correction_delta_w,
            valid: true,
        };
        *pending_head = (*pending_head + 1) & 3;

        if consistent || ultra_confident || (prep.relocalize_mode && res_opt.inliers >= 15) {
            let obs_n = usize::from(res_opt.obs_len);
            match_obs.clear();
            match_obs.extend_from_slice(&res_opt.obs[..obs_n]);
            pnp_mask[..obs_n].copy_from_slice(&res_opt.mask[..obs_n]);
            *total_verified_loops = total_verified_loops.saturating_add(1);
            brief_diag_funnel[7] += 1;
            *last_brief_loop_kf_id = prep.cur_kf_id;
            return (
                Some(LoopDetection {
                    old_kf_idx: res_opt.cand_kf_idx,
                    old_pg_node_idx: old_pg_idx,
                    old_kf_id: res_opt.old_kf_id,
                    t_old_from_curr: res_opt.t_old_from_curr,
                    inliers: res_opt.inliers,
                    mean_reproj_px: res_opt.mean_reproj_px,
                    is_photometric: false,
                }),
                false,
            );
        }
    }
    let want_photo = prep.relocalize_mode
        || prep.qn < 140
        || prep.cur_kf_id > last_brief_loop_kf_id.saturating_add(24);
    (None, want_photo)
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum SubmapLane {
    Idle,
    Extract {
        old_idx: usize,
        cur_idx: usize,
        kf_id: u64,
    },
    Coarse {
        job: SubmapSliceJob,
        kf_id: u64,
    },
    Refine {
        job: SubmapSliceJob,
        kf_id: u64,
    },
    Weld {
        old_idx: usize,
        cur_idx: usize,
    },
}

pub(crate) fn step_submap_lane_quantum(
    lane: &mut SubmapLane,
    certivio: &mut CertiVioState,
    yaws_per_slice: i32,
    cands_per_slice: usize,
) -> Option<(usize, usize, u64)> {
    match *lane {
        SubmapLane::Idle => None,
        SubmapLane::Extract {
            old_idx,
            cur_idx,
            kf_id,
        } => {
            certivio.submap_icp.diag_candidates =
                certivio.submap_icp.diag_candidates.saturating_add(1);
            *lane = if let Some(job) = certivio.submap_icp.begin_sliced_align(
                old_idx,
                cur_idx,
                certivio.gravity_w,
                &certivio.pose_graph,
                certivio.global_sba.landmarks_slice(),
                certivio.place_db.photo_loop_db.keyframes_slice(),
            ) {
                SubmapLane::Coarse { job, kf_id }
            } else {
                SubmapLane::Idle
            };
            None
        }
        SubmapLane::Coarse { mut job, kf_id } => {
            let done = certivio
                .submap_icp
                .step_sliced_coarse(&mut job, yaws_per_slice);
            *lane = if done {
                SubmapLane::Refine { job, kf_id }
            } else {
                SubmapLane::Coarse { job, kf_id }
            };
            None
        }
        SubmapLane::Refine { mut job, kf_id } => {
            let done = certivio
                .submap_icp
                .step_sliced_refine(&mut job, cands_per_slice);
            if !done {
                *lane = SubmapLane::Refine { job, kf_id };
                return None;
            }
            *lane = SubmapLane::Idle;
            let res = certivio.submap_icp.finish_sliced_align(&job)?;
            if !certivio.pcm.verify_and_insert(
                res.old_pg_idx,
                res.cur_pg_idx,
                res.t_old_from_curr,
                false,
                true,
            ) {
                certivio.submap_icp.diag_rejected_pcm =
                    certivio.submap_icp.diag_rejected_pcm.saturating_add(1);
                return None;
            }
            if !certivio.pose_graph.add_edge(
                res.old_pg_idx,
                res.cur_pg_idx,
                res.t_old_from_curr,
                320.0,
                160.0,
                true,
            ) {
                return None;
            }
            certivio.submap_icp.total_loops_closed =
                certivio.submap_icp.total_loops_closed.saturating_add(1);
            Some((res.old_pg_idx, res.cur_pg_idx, kf_id))
        }
        SubmapLane::Weld { old_idx, cur_idx } => {
            let welded = certivio.global_sba.weld_submap_landmarks_3d(
                &certivio.pose_graph,
                old_idx.saturating_sub(45),
                (old_idx + 45).min(cur_idx.saturating_sub(80)),
                cur_idx.saturating_sub(45),
                (cur_idx + 45).min(certivio.pose_graph.node_count().saturating_sub(1)),
                0.18,
            );
            certivio.submap_icp.total_landmarks_welded = certivio
                .submap_icp
                .total_landmarks_welded
                .saturating_add(welded as u64);
            *lane = SubmapLane::Idle;
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum PlaceLane {
    Idle,
    Prep,
    Vote {
        prep: PlaceQueryPrep,
    },
    VerifyTail {
        prep: PlaceQueryPrep,
    },
    PhotoFallback {
        cur_pg_idx: usize,
        min_gap: usize,
        cur_t_wc: Pose3,
        g_unit: Option<Vector3<f64>>,
        reloc_mode: bool,
    },
    Insert {
        det: Option<LoopDetection>,
    },
}

impl PlaceLane {
    pub(crate) const fn tag(&self) -> &'static str {
        match self {
            Self::Prep => "place_prep",
            Self::Vote { .. } => "place_vote",
            Self::VerifyTail { .. } => "place_verify",
            Self::PhotoFallback { .. } => "place_photo",
            Self::Insert { .. } => "place_insert",
            Self::Idle => "idle",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum GlobalBaLane {
    Idle,
    Bundles {
        round: usize,
        max_rounds: usize,
        next_bundle: usize,
        any_updated: bool,
    },
}

pub(crate) fn step_global_ba_lane_quantum(
    lane: &mut GlobalBaLane,
    certivio: &mut CertiVioState,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    pnp_cfg: crate::pnp::StereoPnpConfig,
    bundles_per_slice: usize,
) -> Option<(usize, usize)> {
    let GlobalBaLane::Bundles {
        round,
        max_rounds,
        next_bundle,
        any_updated,
    } = *lane
    else {
        return None;
    };
    let (end_idx, upd) = certivio.global_ba.step_refine_bundles_quantum(
        &mut certivio.pose_graph,
        rect_intr,
        baseline_m,
        pnp_cfg,
        next_bundle,
        bundles_per_slice,
    );
    let any_upd = any_updated || upd > 0;
    if end_idx < certivio.global_ba.bundle_count() {
        *lane = GlobalBaLane::Bundles {
            round,
            max_rounds,
            next_bundle: end_idx,
            any_updated: any_upd,
        };
        None
    } else {
        *lane = GlobalBaLane::Idle;
        if any_upd {
            Some((round, max_rounds))
        } else {
            if round > 0 {
                certivio.global_ba.mark_refinement_done();
            }
            None
        }
    }
}
