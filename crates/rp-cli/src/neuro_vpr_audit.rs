use std::path::{Path, PathBuf};
use std::time::Instant;

use rp_domain::{FrameId, FrameInput, Pose3, StampedPose};
use rp_eval::{associate_by_timestamp, evaluate_trajectory};
use rp_runtime::{ClockMode, GraphConfig, IcpMode, PerceptionGraph, StereoPipelineMode};
use rp_vision::{
    CertSe3Certifier, GlobalLoopBa, MultiViewLoopMatcher, NEURO_PLACE_PARAMS, NekoDualCertifier,
    NeuroPlaceEncoder, NeuroVprRing, PHOTO_LEN, PcmLoopFilter, PhotometricPlaceDb, PoseGraph,
    PyramidHalfLevels, StereoPnpConfig, align_direct_photometric_loop, shifted_zncc_with_shift,
};

use crate::euroc::EurocStreamReader;
use crate::neuro_stress::{
    B3B4StressSummary, ClassicalLshComparison, evaluate_classical_lsh_baseline,
    run_b3_b4_penetration_stress,
};
use crate::neuro_vpr::{FlightNeuroAudit, RealNeuroVprAuditReport};

struct VerifiedLoopCandidate {
    old_pg: usize,
    cur_pg: usize,
    t_old_from_curr: Pose3,
    inliers: usize,
    obs: Vec<rp_vision::StereoObservation>,
    mask: Vec<u8>,
    sba_ids: Vec<u16>,
    is_photo: bool,
    was_tp: bool,
    was_fp: bool,
}

pub fn run_audit_neuro_vpr(
    datasets: &[PathBuf],
    names: &[String],
    report_out: &Path,
    threads: usize,
) -> Result<RealNeuroVprAuditReport, Box<dyn std::error::Error>> {
    let enc = NeuroPlaceEncoder::from_embedded();
    let mut flights_out = Vec::new();
    let mut tot_prop = 0_usize;
    let mut tot_tp_all = 0_usize;
    let mut tot_tp_acc = 0_usize;
    let mut tot_hal = 0_usize;
    let mut tot_grey = 0_usize;
    let mut tot_blk = 0_usize;
    let mut tot_fp_acc = 0_usize;
    let mut s_b3_inj = 0_usize;
    let mut s_b3_blk = 0_usize;
    let mut s_b4_inj = 0_usize;
    let mut s_b4_spec = 0_usize;
    let mut s_b4_res = 0_usize;
    let mut s_b4_blk = 0_usize;
    let mut s_b4_acc = 0_usize;
    let mut s_sub_inj = 0_usize;
    let mut s_sub_spec = 0_usize;
    let mut s_sub_res = 0_usize;
    let mut s_sub_comb = 0_usize;
    let mut s_pre_ate = 0.0_f64;
    let mut s_ung_ate = 0.0_f64;
    let mut s_spec_ate = 0.0_f64;
    let mut s_res_ate = 0.0_f64;
    let mut s_grd_ate = 0.0_f64;
    let mut s_sub_ung = 0.0_f64;
    let mut s_sub_grd = 0.0_f64;
    let mut lsh_emit = 0_usize;
    let mut lsh_tp = 0_usize;
    let mut lsh_hal = 0_usize;
    let mut lsh_grey = 0_usize;
    let mut lsh_us_sum = 0.0_f64;
    let mut sum_infer = 0.0_f64;
    let mut sum_noloop_ate = 0.0_f64;
    let mut sum_uncert_ate = 0.0_f64;
    let mut sum_fw_pg_ate = 0.0_f64;
    let mut sum_fw_ate = 0.0_f64;
    let mut all_ldlt = true;
    let mut all_se3_ldlt = true;

    for (ds, name) in datasets.iter().zip(names.iter()) {
        let flight = audit_single_flight(&enc, ds, name, threads)?;
        tot_prop += flight.neural_proposals_emitted;
        tot_tp_all += flight.true_revisits;
        tot_tp_acc += flight.tp_accepted;
        tot_hal += flight.natural_hallucinations;
        tot_grey += flight.unlabeled_grey_zone;
        tot_blk += flight.hallucinations_blocked_total;
        tot_fp_acc += flight.hallucinations_accepted;
        s_b3_inj += flight.b3_b4_stress.b3_forged_injected;
        s_b3_blk += flight.b3_b4_stress.b3_blocked_pcm_arc;
        s_b4_inj += flight.b3_b4_stress.b4_forged_injected;
        s_b4_spec += flight.b3_b4_stress.b4_blocked_spectral_only;
        s_b4_res += flight.b3_b4_stress.b4_blocked_residual_only;
        s_b4_blk += flight.b3_b4_stress.b4_blocked_ldlt;
        s_b4_acc += flight.b3_b4_stress.b4_accepted_forged;
        s_sub_inj += flight.b3_b4_stress.subtle_forged_injected;
        s_sub_spec += flight.b3_b4_stress.subtle_blocked_spectral_only;
        s_sub_res += flight.b3_b4_stress.subtle_blocked_residual_only;
        s_sub_comb += flight.b3_b4_stress.subtle_blocked_combined;
        s_pre_ate += flight.b3_b4_stress.pre_attack_ate_m;
        s_ung_ate += flight.b3_b4_stress.b4_unguarded_attack_ate_m;
        s_spec_ate += flight.b3_b4_stress.b4_spectral_only_post_ate_m;
        s_res_ate += flight.b3_b4_stress.b4_residual_only_post_ate_m;
        s_grd_ate += flight.b3_b4_stress.b4_guarded_post_ate_m;
        s_sub_ung += flight.b3_b4_stress.subtle_unguarded_ate_m;
        s_sub_grd += flight.b3_b4_stress.subtle_combined_post_ate_m;
        lsh_emit += flight.classical_lsh.lsh_proposals_emitted;
        lsh_tp += flight.classical_lsh.lsh_true_revisits;
        lsh_hal += flight.classical_lsh.lsh_hallucinations;
        lsh_grey += flight.classical_lsh.lsh_grey_zone;
        lsh_us_sum += flight.classical_lsh.lsh_mean_query_us;
        sum_infer += flight.mean_infer_us;
        sum_noloop_ate += flight.no_loop_odom_ate_m;
        sum_uncert_ate += flight.uncertified_neural_ate_m;
        sum_fw_pg_ate += flight.firewalled_neural_pg_ate_m;
        sum_fw_ate += flight.firewalled_neural_ate_m;
        all_ldlt = all_ldlt && flight.ldlt_certified;
        all_se3_ldlt = all_se3_ldlt && flight.se3_ldlt_certified;
        flights_out.push(flight);
    }

    let nf = flights_out.len().max(1) as f64;
    let overall_recall = if tot_tp_all > 0 {
        100.0 * (tot_tp_acc as f64) / (tot_tp_all as f64)
    } else {
        0.0
    };
    let overall_prec = if tot_tp_acc + tot_fp_acc > 0 {
        100.0 * (tot_tp_acc as f64) / ((tot_tp_acc + tot_fp_acc) as f64)
    } else {
        100.0
    };
    let overall_f1 = if overall_prec + overall_recall > 1e-9 {
        2.0 * overall_prec * overall_recall / (overall_prec + overall_recall)
    } else {
        0.0
    };

    let rep = RealNeuroVprAuditReport {
        version:
            "CertiVIO v17.0 (End-to-End Rump+Schur CertBA-SE3 + Ablated B4 Spectral-vs-Residual + Classical LSH Comparison)"
                .to_string(),
        model: "NeuroPlaceNet (192->64->32, 14,432 frozen self-supervised InfoNCE params)"
            .to_string(),
        param_count: NEURO_PLACE_PARAMS,
        training_flights: vec![
            "MH_01_easy".to_string(),
            "V1_01_easy".to_string(),
            "tumvi-room1".to_string(),
        ],
        held_out_flights_audited: flights_out.len(),
        total_neural_proposals: tot_prop,
        total_true_revisits: tot_tp_all,
        total_tp_accepted: tot_tp_acc,
        overall_tp_recall_pct: overall_recall,
        total_natural_hallucinations: tot_hal,
        total_unlabeled_grey_zone: tot_grey,
        total_hallucinations_blocked: tot_blk,
        total_hallucinations_accepted: tot_fp_acc,
        hallucination_block_rate_pct: if tot_hal == 0 {
            100.0
        } else {
            100.0 * (tot_blk as f64) / (tot_hal as f64)
        },
        overall_precision_pct: overall_prec,
        overall_f1_pct: overall_f1,
        mean_infer_us: sum_infer / nf,
        mean_no_loop_odom_ate_m: sum_noloop_ate / nf,
        mean_uncertified_neural_ate_m: sum_uncert_ate / nf,
        mean_firewalled_neural_pg_ate_m: sum_fw_pg_ate / nf,
        mean_firewalled_neural_ate_m: sum_fw_ate / nf,
        all_ldlt_certified: all_ldlt,
        all_se3_ldlt_certified: all_se3_ldlt,
        classical_lsh_totals: ClassicalLshComparison {
            lsh_proposals_emitted: lsh_emit,
            lsh_true_revisits: lsh_tp,
            lsh_hallucinations: lsh_hal,
            lsh_grey_zone: lsh_grey,
            lsh_raw_precision_pct: if lsh_tp + lsh_hal > 0 {
                100.0 * (lsh_tp as f64) / ((lsh_tp + lsh_hal) as f64)
            } else {
                0.0
            },
            lsh_mean_query_us: lsh_us_sum / nf,
        },
        b3_b4_stress_totals: B3B4StressSummary {
            b3_forged_injected: s_b3_inj,
            b3_blocked_pcm_arc: s_b3_blk,
            b3_block_rate_pct: if s_b3_inj > 0 {
                100.0 * (s_b3_blk as f64) / (s_b3_inj as f64)
            } else {
                100.0
            },
            b4_forged_injected: s_b4_inj,
            b4_blocked_spectral_only: s_b4_spec,
            b4_spectral_only_rate_pct: if s_b4_inj > 0 {
                100.0 * (s_b4_spec as f64) / (s_b4_inj as f64)
            } else {
                100.0
            },
            b4_blocked_residual_only: s_b4_res,
            b4_residual_only_rate_pct: if s_b4_inj > 0 {
                100.0 * (s_b4_res as f64) / (s_b4_inj as f64)
            } else {
                100.0
            },
            b4_blocked_ldlt: s_b4_blk,
            b4_accepted_forged: s_b4_acc,
            b4_block_rate_pct: if s_b4_inj > 0 {
                100.0 * (s_b4_blk as f64) / (s_b4_inj as f64)
            } else {
                100.0
            },
            pre_attack_ate_m: s_pre_ate / nf,
            b4_unguarded_attack_ate_m: s_ung_ate / nf,
            b4_spectral_only_post_ate_m: s_spec_ate / nf,
            b4_residual_only_post_ate_m: s_res_ate / nf,
            b4_guarded_post_ate_m: s_grd_ate / nf,
            subtle_forged_injected: s_sub_inj,
            subtle_blocked_spectral_only: s_sub_spec,
            subtle_blocked_residual_only: s_sub_res,
            subtle_blocked_combined: s_sub_comb,
            subtle_unguarded_ate_m: s_sub_ung / nf,
            subtle_combined_post_ate_m: s_sub_grd / nf,
        },
        flights: flights_out,
    };
    std::fs::write(report_out, serde_json::to_string_pretty(&rep)?)?;
    Ok(rep)
}

fn eval_pose_graph_ate(pg: &PoseGraph, t_b_r0: Pose3, gt_all: &[StampedPose]) -> f64 {
    let nodes = pg.nodes_slice();
    let t_r0_b = t_b_r0.inverse();
    let mut est = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        est.push(StampedPose {
            timestamp: node.timestamp,
            frame_id: FrameId::new(i as u64),
            pose: t_b_r0.compose(&node.t_wc).compose(&t_r0_b),
        });
    }
    let assoc = associate_by_timestamp(&est, gt_all, 35_000_000);
    evaluate_trajectory(&assoc, 1).map_or(0.0, |r| r.ate_se3.rmse_m)
}

fn audit_single_flight(
    enc: &NeuroPlaceEncoder,
    ds: &Path,
    name: &str,
    threads: usize,
) -> Result<FlightNeuroAudit, Box<dyn std::error::Error>> {
    let mut reader = EurocStreamReader::open(ds, 0, None, true, true)?;
    let intrinsics = reader.intrinsics();
    let stereo_calib = reader.stereo_calib();
    let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
    cfg.intrinsics = intrinsics;
    cfg.stereo_calib = stereo_calib;
    cfg.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;
    cfg.icp_mode = IcpMode::PointToPoint;
    if threads > 0 {
        cfg.worker_threads = threads;
    }
    let mut graph = PerceptionGraph::build(cfg)?;
    let (rect_intr, baseline_m) = graph.rectified_stereo_params();
    graph.start()?;
    reader.enable_prefetch(threads);

    let mut vpr_ring = NeuroVprRing::new();
    let mut kf_gt: Vec<Option<Pose3>> = Vec::with_capacity(2048);
    let mut kf_halfs: Vec<Option<PyramidHalfLevels>> = Vec::with_capacity(2048);
    let mut kf_thumbs: Vec<([i8; PHOTO_LEN], u32, bool)> = Vec::with_capacity(2048);
    let mut proposals: Vec<(usize, usize, f32)> = Vec::new();
    let mut last_pg_count = 0_usize;
    let mut frames = 0_usize;
    let mut infer_ns = 0_u128;
    let mut infer_calls = 0_usize;

    while let Some(frame) = reader.next_frame()? {
        let input = FrameInput {
            timestamp: frame.timestamp,
            frame_id: frame.frame_id,
            width: frame.width,
            height: frame.height,
            gray_pixels: frame.gray_pixels,
            point_cloud: frame.point_cloud,
            imu_samples: frame.imu_samples,
            metric_scale_hint: None,
        };
        let _ = graph.tick_stereo(&input, frame.right_gray_pixels)?;
        frames += 1;

        let cur_kfs = graph.global_kf_count();
        if cur_kfs > last_pg_count {
            let rect_img = graph.rectified_left_image();
            let t_inf = Instant::now();
            let emb = enc.encode_image(rect_img);
            infer_ns += t_inf.elapsed().as_nanos();
            infer_calls += 1;

            let pg_idx = cur_kfs - 1;
            if let Some((old_pg, sim)) = vpr_ring.query_top_match(pg_idx, &emb, 25)
                && sim >= 0.85
            {
                proposals.push((old_pg, pg_idx, sim));
            }
            vpr_ring.push(pg_idx, emb);
            let thumb = PhotometricPlaceDb::extract_thumbnail(rect_img);
            let half_opt = PyramidHalfLevels::new(rect_img.width(), rect_img.height())
                .ok()
                .map(|mut h| {
                    h.build_from_l0(rect_img);
                    h
                });
            while kf_gt.len() < cur_kfs {
                kf_gt.push(frame.gt_pose);
            }
            while kf_thumbs.len() < cur_kfs {
                kf_thumbs.push(thumb);
            }
            while kf_halfs.len() < cur_kfs {
                kf_halfs.push(if kf_halfs.len() + 1 == cur_kfs {
                    half_opt.clone()
                } else {
                    None
                });
            }
            last_pg_count = cur_kfs;
        }
    }
    graph.drain()?;

    let (pg_clean, _pcm_clean, _cb, t_b_r0) = graph.clone_audit_backend();
    let sba_local_only = graph.clone_audit_sba_local(12);
    let place_db = graph.place_db_ref();
    let gt_all = reader.ground_truth().to_vec();

    // Reconstruct pure open-loop VIO odometry pose graph (ZERO handcrafted loops).
    let clean_nodes = pg_clean.nodes_slice();
    let clean_edges = pg_clean.edges_slice();
    let mut pg_odom = PoseGraph::new();
    pg_odom.set_gravity_unit(pg_clean.gravity_world_unit());
    let mut odom_poses: Vec<Pose3> = Vec::with_capacity(clean_nodes.len());
    let mut pcm_odom = PcmLoopFilter::new();
    for (i, node) in clean_nodes.iter().enumerate() {
        let (p_i, rel_opt) = if i == 0 {
            (node.t_wc, None)
        } else {
            let prev = odom_poses[i - 1];
            if let Some(oe) = clean_edges.iter().find(|e| {
                !e.is_loop && usize::from(e.from_idx) + 1 == i && usize::from(e.to_idx) == i
            }) {
                (prev.compose(&oe.t_from_to), Some(oe.t_from_to))
            } else {
                (node.t_wc, Some(prev.relative_to(&node.t_wc)))
            }
        };
        odom_poses.push(p_i);
        let _ = pg_odom.add_node_with_gravity(
            node.kf_id,
            node.timestamp,
            p_i,
            node.has_gravity
                .then(|| p_i.rotation_matrix() * (node.gravity_cam_unit * 9.81)),
        );
        pcm_odom.record_odometry_node(i, rel_opt);
    }

    let no_loop_ate = eval_pose_graph_ate(&pg_odom, t_b_r0, &gt_all);
    let mut pg_uncert = pg_odom.clone();
    let mut pg_fw;

    let mut true_revisits = 0_usize;
    let mut tp_accepted = 0_usize;
    let mut tp_accepted_mv = 0_usize;
    let mut tp_accepted_photo = 0_usize;
    let mut tp_rej_b1 = 0_usize;
    let mut tp_rej_b2 = 0_usize;
    let mut tp_rej_b3 = 0_usize;
    let mut tp_rej_b4 = 0_usize;
    let mut hallucinations = 0_usize;
    let mut grey_zone = 0_usize;
    let mut fp_blk_b1 = 0_usize;
    let mut fp_blk_b2 = 0_usize;
    let mut fp_blk_b3 = 0_usize;
    let mut fp_blk_b4 = 0_usize;
    let mut fp_accepted = 0_usize;
    let mut uncert_injected = 0_usize;
    let mut mv_matcher = MultiViewLoopMatcher::new();
    let photo_kfs = place_db.photo_loop_db.keyframes_slice();
    let mut fw_loops: Vec<VerifiedLoopCandidate> = Vec::new();

    for &(old_pg, cur_pg, _sim) in &proposals {
        let p_old_ref = pg_clean.node_pose(old_pg).unwrap_or_else(Pose3::identity);
        let p_cur_ref = pg_clean.node_pose(cur_pg).unwrap_or_else(Pose3::identity);
        let metric_dist_m = match (
            kf_gt.get(old_pg).copied().flatten(),
            kf_gt.get(cur_pg).copied().flatten(),
        ) {
            (Some(g1), Some(g2)) => g1.translation_error_m(&g2),
            _ => p_old_ref.translation_error_m(&p_cur_ref),
        };
        let is_true_revisit = metric_dist_m <= 2.5;
        let is_hallucination = metric_dist_m > 3.0;
        if is_true_revisit {
            true_revisits += 1;
        } else if is_hallucination {
            hallucinations += 1;
        } else {
            grey_zone += 1;
        }

        let g_old = clean_nodes
            .get(old_pg)
            .filter(|n| n.has_gravity)
            .map(|n| n.gravity_cam_unit);
        let g_cur = clean_nodes
            .get(cur_pg)
            .filter(|n| n.has_gravity)
            .map(|n| n.gravity_cam_unit);
        let mv_match = mv_matcher.verify_superwindow_pair(
            place_db, &pg_odom, old_pg, cur_pg, rect_intr, baseline_m, g_old, g_cur, 12, 1.60,
        );

        if uncert_injected < 128 {
            let raw_t = mv_match.map_or_else(Pose3::identity, |m| m.t_old_from_curr);
            let _ = pg_uncert.add_edge(old_pg, cur_pg, raw_t, 120.0, 120.0, true);
            uncert_injected += 1;
        }

        let p_old_o = odom_poses
            .get(old_pg)
            .copied()
            .unwrap_or_else(Pose3::identity);
        let p_cur_o = odom_poses
            .get(cur_pg)
            .copied()
            .unwrap_or_else(Pose3::identity);
        let arc_est = (cur_pg.saturating_sub(old_pg) as f64) * 0.25;
        let reach_lim = (1.5 + 0.065 * arc_est).min(10.0);
        if p_old_o.translation_error_m(&p_cur_o) > reach_lim {
            if is_true_revisit {
                tp_rej_b1 += 1;
            } else if is_hallucination {
                fp_blk_b1 += 1;
            }
            continue;
        }

        let (t_old_from_curr, inliers_b2, is_photo_b2, strong_b2, obs_v, mask_v, sba_v) =
            if let Some(m_ok) = mv_match {
                let (obs_sl, mask_sl, sba_sl) = mv_matcher.verified_obs_and_sba();
                (
                    m_ok.t_old_from_curr,
                    m_ok.inliers,
                    false,
                    m_ok.inliers >= 16,
                    obs_sl.to_vec(),
                    mask_sl.to_vec(),
                    sba_sl.to_vec(),
                )
            } else {
                let try_photo_dir =
                    |src_pg: usize, dst_pg: usize| -> Option<(Pose3, usize, bool)> {
                        let src_photo = photo_kfs
                            .iter()
                            .find(|p| p.pt_count >= 36 && usize::from(p.pg_node_idx) == src_pg)?;
                        let dst_half = kf_halfs.get(dst_pg).and_then(|o| o.as_ref())?;
                        let (a_cells, a_en, a_ok) = kf_thumbs.get(src_pg)?;
                        let (b_cells, b_en, b_ok) = kf_thumbs.get(dst_pg)?;
                        if !*a_ok || !*b_ok {
                            return None;
                        }
                        let (t_zncc, shift_cols) =
                            shifted_zncc_with_shift(a_cells, *a_en as f32, b_cells, *b_en as f32);
                        if t_zncc < 0.56 {
                            return None;
                        }
                        let p_src = odom_poses.get(src_pg).copied()?;
                        let p_dst = odom_poses.get(dst_pg).copied()?;
                        let res = align_direct_photometric_loop(
                            src_photo,
                            &p_src,
                            &p_dst,
                            pg_odom.gravity_world_unit(),
                            dst_half,
                            rect_intr,
                            shift_cols,
                            true,
                        );
                        if !res.valid
                            || res.zncc_l2 < 0.85
                            || res.zncc_l1 < 0.81
                            || res.valid_pts < 40
                            || res.basin_drops < 6
                            || res.min_trans_eig < 8.0
                        {
                            return None;
                        }
                        let strong = res.zncc_l1 >= 0.86 && res.basin_drops >= 7;
                        Some((res.t_curr_from_old.inverse(), res.valid_pts, strong))
                    };
                let check_photo_geom = |(t_oc, pts_n, strong): (Pose3, usize, bool)| {
                    let implied_wc = p_old_o.compose(&t_oc);
                    (p_cur_o.translation_error_m(&implied_wc) <= reach_lim
                        && p_cur_o.rotation_error_rad(&implied_wc) <= 0.55)
                        .then_some((t_oc, pts_n, strong))
                };
                let photo_verified = try_photo_dir(old_pg, cur_pg)
                    .and_then(check_photo_geom)
                    .or_else(|| {
                        try_photo_dir(cur_pg, old_pg)
                            .map(|(t_co, pts, st)| (t_co.inverse(), pts, st))
                            .and_then(check_photo_geom)
                    })
                    .or_else(|| {
                        let nb_cands = [old_pg.saturating_sub(1), old_pg + 1];
                        for nb in nb_cands {
                            if nb == old_pg || nb + 25 > cur_pg || nb >= odom_poses.len() {
                                continue;
                            }
                            let p_nb = odom_poses[nb];
                            if p_old_o.translation_error_m(&p_nb) > 0.45 {
                                continue;
                            }
                            if let Some((t_nb_c, pts, st)) = try_photo_dir(nb, cur_pg) {
                                let t_oc = p_old_o.relative_to(&p_nb).compose(&t_nb_c);
                                if let Some(ok) = check_photo_geom((t_oc, pts, st)) {
                                    return Some(ok);
                                }
                            }
                        }
                        None
                    });
                let Some((t_oc, pts_n, strong)) = photo_verified else {
                    if is_true_revisit {
                        tp_rej_b2 += 1;
                    } else if is_hallucination {
                        fp_blk_b2 += 1;
                    }
                    continue;
                };
                (
                    t_oc,
                    pts_n,
                    true,
                    strong,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            };

        if !pcm_odom.is_odometry_cycle_consistent(old_pg, cur_pg, t_old_from_curr)
            || !pcm_odom.verify_and_insert(old_pg, cur_pg, t_old_from_curr, is_photo_b2, strong_b2)
        {
            if is_true_revisit {
                tp_rej_b3 += 1;
            } else if is_hallucination {
                fp_blk_b3 += 1;
            }
            continue;
        }

        fw_loops.push(VerifiedLoopCandidate {
            old_pg,
            cur_pg,
            t_old_from_curr,
            inliers: inliers_b2,
            obs: obs_v,
            mask: mask_v,
            sba_ids: sba_v,
            is_photo: is_photo_b2,
            was_tp: is_true_revisit,
            was_fp: is_hallucination,
        });
    }

    if uncert_injected > 0 {
        let _ = pg_uncert.optimize(64);
    }

    let mut dual = NekoDualCertifier::new();
    let mut se3_certifier = CertSe3Certifier::new();
    let mut dcert;
    let mut se3_cert;
    let mut gba_fw = GlobalLoopBa::new();
    loop {
        pg_fw = pg_odom.clone();
        gba_fw.reset();
        for c in &fw_loops {
            let e_idx = pg_fw.edge_count();
            let (w_r, w_t) = if c.is_photo {
                (240.0, 120.0)
            } else {
                (
                    180.0 + (c.inliers as f64) * 10.0,
                    90.0 + (c.inliers as f64) * 5.0,
                )
            };
            if pg_fw.add_edge(c.old_pg, c.cur_pg, c.t_old_from_curr, w_r, w_t, true)
                && !c.obs.is_empty()
            {
                gba_fw.record_verified_loop(c.old_pg, c.cur_pg, e_idx, &c.obs, &c.mask);
            }
        }
        if !fw_loops.is_empty() {
            let _ = pg_fw.optimize(64);
            let _ = gba_fw.refine_pose_graph(
                &mut pg_fw,
                rect_intr,
                baseline_m,
                StereoPnpConfig::default(),
                3,
            );
            let _ = pg_fw.optimize(24);
        }
        dcert = dual.certify_pose_graph(&pg_fw);
        if fw_loops.is_empty() {
            se3_cert = se3_certifier.certify_pose_graph(&pg_fw);
            break;
        }
        let mut worst_idx = None;
        let mut worst_err = 0.0_f64;
        for (idx, c) in fw_loops.iter().enumerate() {
            if let (Some(po), Some(pc)) = (pg_fw.node_pose(c.old_pg), pg_fw.node_pose(c.cur_pg)) {
                let est_rel = po.inverse().compose(&pc);
                let res = est_rel.inverse().compose(&c.t_old_from_curr);
                let err_t = res.translation().norm();
                let err_r = res.rotation_error_rad(&Pose3::identity());
                let score = err_t + 2.0 * err_r;
                if score > worst_err {
                    worst_err = score;
                    worst_idx = Some((idx, err_t, err_r));
                }
            }
        }
        let cheap_prune = !dcert.certified_global_optimal
            || worst_idx.is_some_and(|(_, et, er)| et > 0.35 || er > 0.085);
        let need_prune = if cheap_prune {
            se3_cert = rp_vision::CertSe3Certificate::default();
            true
        } else {
            se3_cert = se3_certifier.certify_pose_graph(&pg_fw);
            !se3_cert.certified_global_optimal
        };
        if !need_prune {
            break;
        }
        if let Some((wi, _, _)) = worst_idx {
            let removed = fw_loops.remove(wi);
            if removed.was_tp {
                tp_rej_b4 += 1;
            } else if removed.was_fp {
                fp_blk_b4 += 1;
            }
        } else {
            break;
        }
    }
    let fw_pg_ate = eval_pose_graph_ate(&pg_fw, t_b_r0, &gt_all);

    let mut pg_sba = pg_fw.clone();
    if !fw_loops.is_empty() {
        let mut sba_fw = sba_local_only.clone();
        let f_b = rect_intr.fx() * baseline_m;
        for c in &fw_loops {
            let old_wc = pg_sba.node_pose(c.old_pg).unwrap_or_else(Pose3::identity);
            for (k, ob) in c.obs.iter().enumerate() {
                if k >= c.mask.len() || c.mask[k] == 0 {
                    continue;
                }
                let sid = c.sba_ids.get(k).copied().unwrap_or(u16::MAX);
                if sid != u16::MAX {
                    let _ = sba_fw.record_observation(
                        c.cur_pg,
                        sid,
                        ob.u_left,
                        ob.v_left,
                        ob.u_right,
                        ob.has_stereo,
                    );
                } else if (0.35..=20.0).contains(&ob.world_pt.z)
                    && let Some((uo, vo)) = rect_intr.project_pinhole(ob.world_pt)
                {
                    let pos_w = old_wc.transform_point(ob.world_pt);
                    let nid = sba_fw.register_landmark(c.old_pg, ob.world_pt, pos_w);
                    if nid != u16::MAX {
                        let _ = sba_fw.record_observation(
                            c.old_pg,
                            nid,
                            uo,
                            vo,
                            uo - f_b / ob.world_pt.z,
                            true,
                        );
                        let _ = sba_fw.record_observation(
                            c.cur_pg,
                            nid,
                            ob.u_left,
                            ob.v_left,
                            ob.u_right,
                            ob.has_stereo,
                        );
                    }
                }
            }
            let _ = sba_fw.weld_submap_landmarks_3d(
                &pg_sba,
                c.old_pg.saturating_sub(25),
                (c.old_pg + 25).min(c.cur_pg.saturating_sub(30)),
                c.cur_pg.saturating_sub(25),
                (c.cur_pg + 25).min(pg_sba.node_count().saturating_sub(1)),
                0.15,
            );
        }
        let _ = sba_fw.optimize_pose_graph(&mut pg_sba, rect_intr, baseline_m, 10);
        dcert = dual.certify_pose_graph(&pg_sba);
        se3_cert = se3_certifier.certify_pose_graph(&pg_sba);
    }

    for c in &fw_loops {
        if c.was_tp {
            tp_accepted += 1;
            if c.is_photo {
                tp_accepted_photo += 1;
            } else {
                tp_accepted_mv += 1;
            }
        } else if c.was_fp {
            fp_accepted += 1;
        }
    }
    let uncert_ate = eval_pose_graph_ate(&pg_uncert, t_b_r0, &gt_all);
    let fw_ate = eval_pose_graph_ate(&pg_sba, t_b_r0, &gt_all);
    let classical_lsh =
        evaluate_classical_lsh_baseline(place_db.keyframes_slice(), &kf_gt, &pg_clean);
    let b3_b4_stress =
        run_b3_b4_penetration_stress(&pg_clean, &pcm_odom, &odom_poses, t_b_r0, &gt_all);
    let mean_us = (infer_ns as f64) / 1000.0 / (infer_calls.max(1) as f64);
    let fp_blk_tot = fp_blk_b1 + fp_blk_b2 + fp_blk_b3 + fp_blk_b4;
    let tp_recall = if true_revisits > 0 {
        100.0 * (tp_accepted as f64) / (true_revisits as f64)
    } else {
        100.0
    };
    let prec = if tp_accepted + fp_accepted > 0 {
        100.0 * (tp_accepted as f64) / ((tp_accepted + fp_accepted) as f64)
    } else {
        100.0
    };
    let f1 = if prec + tp_recall > 1e-9 {
        2.0 * prec * tp_recall / (prec + tp_recall)
    } else {
        0.0
    };

    Ok(FlightNeuroAudit {
        sequence: name.to_string(),
        frames,
        keyframes: last_pg_count,
        mean_infer_us: mean_us,
        neural_proposals_emitted: proposals.len(),
        true_revisits,
        tp_accepted,
        tp_accepted_mv,
        tp_accepted_photo,
        tp_recall_pct: tp_recall,
        tp_rej_b1_kinematic: tp_rej_b1,
        tp_rej_b2_geom_pnp: tp_rej_b2,
        tp_rej_b3_pcm_arc: tp_rej_b3,
        tp_rej_b4_ldlt: tp_rej_b4,
        natural_hallucinations: hallucinations,
        unlabeled_grey_zone: grey_zone,
        hallucinations_blocked_total: fp_blk_tot,
        hallucinations_accepted: fp_accepted,
        blocked_by_b1_kinematic: fp_blk_b1,
        blocked_by_b2_geom_pnp: fp_blk_b2,
        blocked_by_b3_pcm_arc: fp_blk_b3,
        blocked_by_b4_ldlt: fp_blk_b4,
        precision_pct: prec,
        f1_pct: f1,
        no_loop_odom_ate_m: no_loop_ate,
        uncertified_neural_ate_m: uncert_ate,
        firewalled_neural_pg_ate_m: fw_pg_ate,
        firewalled_neural_ate_m: fw_ate,
        ate_gain_vs_noloop: no_loop_ate / fw_ate.max(1e-4),
        ate_protection_vs_uncert: uncert_ate / fw_ate.max(1e-4),
        ldlt_certified: dcert.certified_global_optimal,
        ldlt_pivots_verified: dcert.ldlt_pivots_verified,
        ldlt_shift_eps: dcert.ldlt_shift_eps,
        se3_ldlt_certified: se3_cert.certified_global_optimal,
        se3_ldlt_pivots_verified: se3_cert.ldlt_pivots_verified,
        se3_grounded_zero_shift_ok: se3_cert.grounded_zero_shift_ok,
        classical_lsh,
        b3_b4_stress,
    })
}
