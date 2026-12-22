use nalgebra::Vector3;
use rp_domain::PinholeRadTan;

use crate::cert_pcm::PcmLoopFilter;
use crate::global_ba::GlobalLoopBa;
use crate::global_sba::GlobalSparseBa;
use crate::multiview_loop::MultiViewLoopMatcher;
use crate::photometric::PhotoKeyframe;
use crate::place_db::PlaceDb;
use crate::pose_graph::PoseGraph;
use crate::submap_icp::SubmapIcpCloser;
use crate::submap_icp_ops::find_uncovered_revisit_with_gap;

/// Zero-allocation deterministic Cross-Atlas Submap Merger & Post-Doorway Return-Room Polish
/// (`#![forbid(unsafe_code)]`, `0 B` hot-path heap allocations).
///
/// 1. **Stage 1 (`merge_disconnected_atlas_submaps`):** Iteratively unifies all disconnected
///    `NekoAtlas` blackout submaps (`atlas_map_id != root_map`) via bidirectional Multi-View
///    Super-Window LSH + Stereo `PnP` AND blur-invariant gravity-locked 4-DoF 3D `SubmapIcp`,
///    severing poisoned blackout tether springs upon every verified merge (`PCM` + gravity gated).
/// 2. **Stage 2 (`polish_return_room_after_doorway`):** After doorway `SubmapIcp` snaps a long
///    return trajectory (`n >= 500`) into the start room, runs a second-pass interior room
///    `SubmapIcp` + Multi-View `GlobalSparseBa` welding pass under the exact same strict overlap,
///    eigen-spread, gravity, and `PCM` invariants.
#[allow(clippy::too_many_arguments)]
pub fn finalize_atlas_icp_and_revisits(
    gravity_w: Vector3<f64>,
    degeneracy_frames: u64,
    place_db: &PlaceDb,
    mv: &mut MultiViewLoopMatcher,
    submap_icp: &mut SubmapIcpCloser,
    pg: &mut PoseGraph,
    global_ba: &mut GlobalLoopBa,
    sba: &mut GlobalSparseBa,
    pcm: &mut PcmLoopFilter,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
) {
    let photo_kfs = place_db.photo_loop_db.keyframes_slice();
    let atlas_merged = merge_disconnected_atlas_submaps(
        gravity_w, place_db, mv, submap_icp, pg, global_ba, sba, photo_kfs, pcm, rect_intr,
        baseline_m,
    );
    let _ = mv.close_atlas_and_revisits_finalize(
        place_db, pg, global_ba, sba, pcm, rect_intr, baseline_m,
    );
    let icp_closed =
        submap_icp.try_close_finalize(gravity_w, degeneracy_frames, pg, sba, photo_kfs, pcm);
    let _ = polish_return_room_after_doorway(
        gravity_w,
        atlas_merged + icp_closed,
        place_db,
        mv,
        submap_icp,
        pg,
        global_ba,
        sba,
        photo_kfs,
        pcm,
        rect_intr,
        baseline_m,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn merge_disconnected_atlas_submaps(
    gravity_w: Vector3<f64>,
    place_db: &PlaceDb,
    mv: &mut MultiViewLoopMatcher,
    submap_icp: &mut SubmapIcpCloser,
    pg: &mut PoseGraph,
    global_ba: &mut GlobalLoopBa,
    sba: &mut GlobalSparseBa,
    photo_kfs: &[PhotoKeyframe],
    pcm: &mut PcmLoopFilter,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
) -> usize {
    let n = pg.node_count();
    let kf_n = place_db.len();
    if n < 30 || kf_n < 20 || gravity_w.norm() < 1.0 {
        return 0;
    }
    let root_map = pg.nodes_slice()[0].atlas_map_id;
    let mut total_added = 0_usize;

    for _round in 0..3_usize {
        let has_unmerged = pg
            .nodes_slice()
            .iter()
            .take(n)
            .any(|nd| nd.valid && nd.atlas_map_id != root_map);
        if !has_unmerged {
            break;
        }
        let mut round_added = 0_usize;

        // 1a. Bidirectional Multi-View LSH + Super-Window Stereo PnP across distinct Atlas maps
        let mut mv_added = 0_usize;
        for kf_i in 0..kf_n {
            if mv_added >= 16 {
                break;
            }
            let cur_pg = usize::from(place_db.keyframes_slice()[kf_i].pg_node_idx);
            if cur_pg >= n {
                continue;
            }
            let cur_map = pg.nodes_slice()[cur_pg].atlas_map_id;
            if cur_map == root_map {
                continue;
            }
            let c_n = mv.top_lsh_matches_other_atlas(place_db, pg, kf_i, cur_pg, cur_map, 15);
            let g_cur = pg.nodes_slice()[cur_pg]
                .has_gravity
                .then_some(pg.nodes_slice()[cur_pg].gravity_cam_unit);
            for slot in 0..c_n.min(10) {
                let other_kf_i = mv.lsh_cand_at(slot);
                let other_pg = usize::from(place_db.keyframes_slice()[other_kf_i].pg_node_idx);
                if other_pg >= n || other_pg.abs_diff(cur_pg) < 15 {
                    continue;
                }
                if pg.nodes_slice()[other_pg].atlas_map_id == cur_map {
                    continue;
                }
                let g_other = pg.nodes_slice()[other_pg]
                    .has_gravity
                    .then_some(pg.nodes_slice()[other_pg].gravity_cam_unit);
                let Some(m) = mv.verify_superwindow_pair(
                    place_db, pg, other_pg, cur_pg, rect_intr, baseline_m, g_other, g_cur, 14, 1.45,
                ) else {
                    continue;
                };
                let (lo_pg, hi_pg, t_lo_from_hi) = if other_pg < cur_pg {
                    (other_pg, cur_pg, m.t_old_from_curr)
                } else {
                    (cur_pg, other_pg, m.t_old_from_curr.inverse())
                };
                if !pcm.verify_and_insert(lo_pg, hi_pg, t_lo_from_hi, false, true) {
                    continue;
                }
                let edge_idx = pg.edge_count();
                let w_r = 480.0 + (m.inliers as f64) * 10.0;
                let w_t = 240.0 + (m.inliers as f64) * 5.0;
                if pg.add_edge(lo_pg, hi_pg, t_lo_from_hi, w_r, w_t, true) {
                    if other_pg < cur_pg {
                        let (obs_sl, mask_sl, _) = mv.verified_obs_and_sba();
                        global_ba.record_verified_loop(other_pg, cur_pg, edge_idx, obs_sl, mask_sl);
                        if let Some(old_wc) = pg.node_pose(other_pg) {
                            let _ = mv.record_last_match_into_sba(
                                other_pg, cur_pg, &old_wc, rect_intr, baseline_m, sba,
                            );
                        }
                    }
                    mv_added += 1;
                    round_added += 1;
                    total_added += 1;
                    break;
                }
            }
        }
        if mv_added > 0 {
            let _ = pg.optimize(20);
        }

        // 1b. Blur-invariant Gravity-Locked 3D Submap-ICP Bridge for remaining unmerged Atlas maps
        let mut icp_added = 0_usize;
        let mut cursor = 0_usize;
        while cursor < n && icp_added < 8 {
            let cur_map = pg.nodes_slice()[cursor].atlas_map_id;
            if cur_map == root_map {
                cursor += 1;
                continue;
            }
            let span_lo = cursor;
            while cursor < n && pg.nodes_slice()[cursor].atlas_map_id == cur_map {
                cursor += 1;
            }
            let span_hi = cursor.saturating_sub(1);
            let span_len = span_hi.saturating_sub(span_lo) + 1;
            if span_len < 6 {
                continue;
            }
            let probes = [
                span_lo + span_len / 2,
                span_lo + span_len / 4,
                span_lo + (span_len * 3) / 4,
            ];
            let mut merged_span = false;
            for &probe in &probes {
                if merged_span {
                    break;
                }
                let Some(probe_wc) = pg.node_pose(probe) else {
                    continue;
                };
                let Some(other_pg) =
                    find_nearest_other_atlas_node(pg, probe, cur_map, root_map, &probe_wc, 4.5, 25)
                else {
                    continue;
                };
                let (lo_pg, hi_pg) = if other_pg < probe {
                    (other_pg, probe)
                } else {
                    (probe, other_pg)
                };
                if submap_icp
                    .verify_and_commit(lo_pg, hi_pg, gravity_w, pg, sba, photo_kfs, pcm)
                    .is_some()
                {
                    icp_added += 1;
                    round_added += 1;
                    total_added += 1;
                    merged_span = true;
                }
            }
        }

        if round_added == 0 {
            break;
        }
    }

    total_added
}

/// Second-pass return-room interior closure after doorway `SubmapIcp` or cross-Atlas merges
/// align the returning trajectory into the start room (`0 B` heap, strict PCM + gravity + spread).
#[allow(clippy::too_many_arguments)]
pub fn polish_return_room_after_doorway(
    gravity_w: Vector3<f64>,
    prior_closures: usize,
    place_db: &PlaceDb,
    mv: &mut MultiViewLoopMatcher,
    submap_icp: &mut SubmapIcpCloser,
    pg: &mut PoseGraph,
    global_ba: &mut GlobalLoopBa,
    sba: &mut GlobalSparseBa,
    photo_kfs: &[PhotoKeyframe],
    pcm: &mut PcmLoopFilter,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
) -> usize {
    let n = pg.node_count();
    if prior_closures == 0 || n < 160 || gravity_w.norm() < 1.0 {
        return 0;
    }
    let mut added = 0_usize;

    // 2a. Post-doorway interior room Submap-ICP polish on long corridors/buildings (n >= 500)
    if n >= 500 {
        let tail_start = (n * 65) / 100;
        let head_cap = (n * 45) / 100;
        let mut last_cur = 0_usize;
        let mut icp_polish = 0_usize;
        let mut idx = n.saturating_sub(1);
        while idx >= tail_start && icp_polish < 4 {
            if last_cur > 0 && last_cur.saturating_sub(idx) < 28 {
                if idx < 4 {
                    break;
                }
                idx -= 4;
                continue;
            }
            if let Some(cur_wc) = pg.node_pose(idx)
                && let Some(old_idx) = find_uncovered_revisit_with_gap(
                    pg,
                    idx,
                    head_cap.min(idx.saturating_sub(120)),
                    &cur_wc,
                    gravity_w,
                    2.2,
                    2.8,
                    false,
                    24,
                )
                && submap_icp
                    .verify_and_commit(old_idx, idx, gravity_w, pg, sba, photo_kfs, pcm)
                    .is_some()
            {
                icp_polish += 1;
                added += 1;
                last_cur = idx;
            }
            if idx < 4 {
                break;
            }
            idx -= 4;
        }
    }

    // 2b. Post-ICP Multi-View Super-Window Stereo PnP + SBA welding in newly aligned tail
    let kf_n = place_db.len();
    if kf_n >= 60 {
        let tail_lo = (kf_n * 60) / 100;
        let mut mv_polish = 0_usize;
        let mut last_cur_pg = 0_usize;
        for kf_i in (tail_lo..kf_n).step_by(3) {
            if mv_polish >= 16 {
                break;
            }
            let cur_pg = usize::from(place_db.keyframes_slice()[kf_i].pg_node_idx);
            if cur_pg < 80 || cur_pg >= n || cur_pg.saturating_sub(last_cur_pg) < 12 {
                continue;
            }
            let already_covered = pg
                .edges_slice()
                .iter()
                .any(|e| e.is_loop && usize::from(e.to_idx).abs_diff(cur_pg) <= 14);
            if already_covered {
                continue;
            }
            let Some(cur_wc) = pg.node_pose(cur_pg) else {
                continue;
            };
            let g_cur = pg.nodes_slice()[cur_pg]
                .has_gravity
                .then_some(pg.nodes_slice()[cur_pg].gravity_cam_unit);
            let c_n = mv.top_lsh_matches_for_kf_pub(place_db, kf_i, cur_pg.saturating_sub(65));
            for slot in 0..c_n.min(6) {
                let old_kf_i = mv.lsh_cand_at(slot);
                let old_pg = usize::from(place_db.keyframes_slice()[old_kf_i].pg_node_idx);
                if old_pg >= cur_pg.saturating_sub(65) {
                    continue;
                }
                let Some(old_wc) = pg.node_pose(old_pg) else {
                    continue;
                };
                if cur_wc.translation_error_m(&old_wc) > 2.5 {
                    continue;
                }
                let g_old = pg.nodes_slice()[old_pg]
                    .has_gravity
                    .then_some(pg.nodes_slice()[old_pg].gravity_cam_unit);
                let Some(m) = mv.verify_superwindow_pair(
                    place_db, pg, old_pg, cur_pg, rect_intr, baseline_m, g_old, g_cur, 14, 1.40,
                ) else {
                    continue;
                };
                if !pcm.verify_and_insert(old_pg, cur_pg, m.t_old_from_curr, false, m.inliers >= 16)
                {
                    continue;
                }
                let edge_idx = pg.edge_count();
                let w_r = 450.0 + (m.inliers as f64) * 10.0;
                let w_t = 225.0 + (m.inliers as f64) * 5.0;
                if pg.add_edge(old_pg, cur_pg, m.t_old_from_curr, w_r, w_t, true) {
                    let (obs_sl, mask_sl, _) = mv.verified_obs_and_sba();
                    global_ba.record_verified_loop(old_pg, cur_pg, edge_idx, obs_sl, mask_sl);
                    let _ = mv.record_last_match_into_sba(
                        old_pg, cur_pg, &old_wc, rect_intr, baseline_m, sba,
                    );
                    mv_polish += 1;
                    added += 1;
                    last_cur_pg = cur_pg;
                    break;
                }
            }
        }
        if mv_polish > 0 {
            let _ = pg.optimize(16);
        }
    }

    added
}

fn find_nearest_other_atlas_node(
    pg: &PoseGraph,
    probe_idx: usize,
    cur_map: u16,
    root_map: u16,
    probe_wc: &rp_domain::Pose3,
    max_3d_m: f64,
    min_gap: usize,
) -> Option<usize> {
    let nodes = pg.nodes_slice();
    let mut best_root: Option<(usize, f64)> = None;
    let mut best_other: Option<(usize, f64)> = None;
    let mut idx = 0_usize;
    while idx < nodes.len() {
        let nd = &nodes[idx];
        if nd.valid && nd.atlas_map_id != cur_map && idx.abs_diff(probe_idx) >= min_gap {
            let d3 = probe_wc.translation_error_m(&nd.t_wc);
            if d3 <= max_3d_m {
                if nd.atlas_map_id == root_map {
                    if best_root.is_none_or(|(_, bd)| d3 < bd) {
                        best_root = Some((idx, d3));
                    }
                } else if best_other.is_none_or(|(_, bd)| d3 < bd) {
                    best_other = Some((idx, d3));
                }
            }
        }
        idx += 2;
    }
    best_root.or(best_other).map(|(i, _)| i)
}

pub(crate) fn prepare_certivio_pre_sba(
    cv: &mut crate::certivio::CertiVioState,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    pnp_cfg: crate::pnp::StereoPnpConfig,
) {
    if cv.pose_graph.node_count() >= 4 {
        if cv.vi_initialized {
            finalize_atlas_icp_and_revisits(
                cv.gravity_w,
                cv.degeneracy_frames,
                &cv.place_db,
                &mut cv.multiview_loop,
                &mut cv.submap_icp,
                &mut cv.pose_graph,
                &mut cv.global_ba,
                &mut cv.global_sba,
                &mut cv.pcm,
                rect_intr,
                baseline_m,
            );
        }
        if cv.global_ba.bundle_count() > 0 {
            let _ = cv.global_ba.refine_pose_graph(
                &mut cv.pose_graph,
                rect_intr,
                baseline_m,
                pnp_cfg,
                5,
            );
            let _ = cv.pose_graph.optimize(16);
        }
    }
}

pub(crate) fn finalize_certivio_global_ba(
    cv: &mut crate::certivio::CertiVioState,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    pnp_cfg: crate::pnp::StereoPnpConfig,
) {
    if cv.pose_graph.node_count() >= 4 {
        prepare_certivio_pre_sba(cv, rect_intr, baseline_m, pnp_cfg);
        let _ = cv
            .global_sba
            .optimize_pose_graph(&mut cv.pose_graph, rect_intr, baseline_m, 12);
        let pg_cert = cv.neko_dual.certify_pose_graph(&cv.pose_graph);
        cv.last_pg_dual_cert = pg_cert;
        let (lms, obs, obs_e, lm_act, lm_vinv) = cv.global_sba.schur_cert_slices();
        let viba_cert = cv.cert_viba.certify_global_viba(
            &cv.pose_graph,
            lms,
            obs,
            obs_e,
            lm_act,
            lm_vinv,
            cv.global_sba.last_gnc_inliers,
            cv.global_sba.last_gnc_outliers,
            &mut cv.neko_dual,
        );
        let se3_cert = cv.cert_se3.certify_pose_graph(&cv.pose_graph);
        let ba_cert = cv.cert_ba_se3.certify_and_polish_stereo_ba(
            &mut cv.pose_graph,
            &cv.global_sba,
            rect_intr,
            baseline_m,
            cv.cert_se3.ldlt_mut(),
        );
        let dual_ok = pg_cert.certified_global_optimal
            && viba_cert.certified_global_optimal
            && se3_cert.certified_global_optimal
            && ba_cert.certified_global_optimal;
        cv.neuro_firewall.verify_dual_postcondition(dual_ok);
        cv.place_db.sync_poses_from_pose_graph(&cv.pose_graph);
    }
}
