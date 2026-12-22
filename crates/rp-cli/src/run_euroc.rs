use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use rp_domain::{FrameId, FrameInput, Pose3, StampedPose};
use rp_eval::{
    associate_by_timestamp, compute_aligned_trajectories, evaluate_crlb_calibration,
    evaluate_ellipsoid_inclusion, evaluate_trajectory,
};
use rp_replay::{LOG_VERSION, LogHeader, ReplayWriter, TrajectoryHasher};
use rp_runtime::{ClockMode, GraphConfig, IcpMode, PerceptionGraph};
use rp_vision::{FEAT_ALL, FEAT_LIE_BLUR, FEAT_LIVE_NEURO, FEAT_SO3_EPIPOLAR};
use rp_viz::{JsonlSink, RerunSink, TelemetrySink};

use crate::{AblationReport, AlignedTraceExport, CliStereoMode, RunSummary, cert_audit, euroc};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RunEurocFlags(u8);

impl RunEurocFlags {
    pub(crate) const APRILTAG: u8 = 1 << 0;
    pub(crate) const STEREO: u8 = 1 << 1;
    pub(crate) const ORACLE_MONO_SCALE: u8 = 1 << 2;
    pub(crate) const ASSERT_ZERO_ALLOC: u8 = 1 << 3;
    pub(crate) const SYNC_BACKEND: u8 = 1 << 4;
    pub(crate) const DISABLE_SO3_EPIPOLAR: u8 = 1 << 5;
    pub(crate) const DISABLE_LIE_BLUR: u8 = 1 << 6;
    pub(crate) const DISABLE_LIVE_NEURO: u8 = 1 << 7;

    pub(crate) const fn new(bits: u8) -> Self {
        Self(bits)
    }

    pub(crate) const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }
}

pub(crate) struct RunEurocOpts<'a> {
    pub(crate) dataset_dir: &'a Path,
    pub(crate) log_path: Option<&'a Path>,
    pub(crate) jsonl_path: Option<&'a Path>,
    pub(crate) rrd_path: Option<&'a Path>,
    pub(crate) aligned_trace_path: Option<&'a Path>,
    pub(crate) export_cert_bundle_path: Option<&'a Path>,
    pub(crate) stereo_mode: CliStereoMode,
    pub(crate) icp_mode: IcpMode,
    pub(crate) start_frame: usize,
    pub(crate) start_time_offset_s: f64,
    pub(crate) max_frames: Option<usize>,
    pub(crate) worker_threads: usize,
    pub(crate) async_os_pg: bool,
    pub(crate) no_cam1_bridge: bool,
    pub(crate) flags: RunEurocFlags,
}

pub(crate) fn run_euroc(opts: &RunEurocOpts<'_>) -> Result<RunSummary, Box<dyn std::error::Error>> {
    let assert_zero_alloc = opts.flags.has(RunEurocFlags::ASSERT_ZERO_ALLOC);
    let use_stereo = opts.flags.has(RunEurocFlags::STEREO);
    let enable_apriltag = opts.flags.has(RunEurocFlags::APRILTAG);
    let oracle_mono_scale = opts.flags.has(RunEurocFlags::ORACLE_MONO_SCALE);
    let sync_backend = opts.flags.has(RunEurocFlags::SYNC_BACKEND);

    #[cfg(not(feature = "zero-alloc-audit"))]
    if assert_zero_alloc {
        return Err(
            "--assert-zero-alloc requires building rp-cli with `--features zero-alloc-audit`"
                .into(),
        );
    }
    let mut stream = euroc::EurocStreamReader::open_with_bridge(
        opts.dataset_dir,
        opts.start_frame,
        opts.max_frames,
        use_stereo,
        use_stereo
            && matches!(
                opts.stereo_mode,
                CliStereoMode::LocalMapBaGyro
                    | CliStereoMode::TightViBa
                    | CliStereoMode::CertiVioLoop
            ),
        !opts.no_cam1_bridge,
    )?;
    stream.advance_time_offset_s(opts.start_time_offset_s);
    if stream.remaining_frames() == 0 {
        return Err("dataset contains zero frames in requested range".into());
    }
    if !assert_zero_alloc {
        stream.enable_prefetch(opts.worker_threads);
    }

    let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
    cfg.intrinsics = stream.intrinsics();
    cfg.enable_apriltag = enable_apriltag;
    cfg.icp_mode = opts.icp_mode;
    cfg.worker_threads = opts.worker_threads;
    cfg.stereo_tracker.mode = opts.stereo_mode.to_pipeline_mode();
    cfg.stereo_tracker.sync_global_backend = sync_backend;
    cfg.stereo_tracker.async_os_pg_bench = opts.async_os_pg;
    let mut feat_flags = FEAT_ALL;
    if opts.flags.has(RunEurocFlags::DISABLE_SO3_EPIPOLAR) {
        feat_flags &= !FEAT_SO3_EPIPOLAR;
    }
    if opts.flags.has(RunEurocFlags::DISABLE_LIE_BLUR) {
        feat_flags &= !FEAT_LIE_BLUR;
    }
    if opts.flags.has(RunEurocFlags::DISABLE_LIVE_NEURO) {
        feat_flags &= !FEAT_LIVE_NEURO;
    }
    cfg.stereo_tracker.feature_flags = feat_flags;
    cfg.stereo_calib = if use_stereo {
        stream.stereo_calib()
    } else {
        None
    };

    #[cfg(feature = "zero-alloc-audit")]
    let _dhat_profiler = assert_zero_alloc.then(|| dhat::Profiler::builder().testing().build());
    let mut graph = PerceptionGraph::build(cfg)?;
    graph.start()?;
    #[cfg(feature = "zero-alloc-audit")]
    let (dhat_graph_live_bytes, dhat_graph_peak_bytes) = if assert_zero_alloc {
        let st = dhat::HeapStats::get();
        (Some(st.curr_bytes as u64), Some(st.max_bytes as u64))
    } else {
        (None, None)
    };
    #[cfg(not(feature = "zero-alloc-audit"))]
    let (dhat_graph_live_bytes, dhat_graph_peak_bytes): (Option<u64>, Option<u64>) = (None, None);
    let active_stereo = cfg.stereo_calib.is_some();
    let eff_intr = graph.effective_intrinsics();

    let mut writer = if let Some(lp) = opts.log_path {
        if let Some(parent) = lp.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let log_file = BufWriter::new(File::create(lp)?);
        Some(ReplayWriter::create(
            log_file,
            LogHeader {
                version: LOG_VERSION,
                run_seed: cfg.vo.run_seed,
                intrinsics: cfg.intrinsics,
                stereo_calib: cfg.stereo_calib,
                stereo_mode: if active_stereo {
                    opts.stereo_mode.to_wire_id()
                } else {
                    0
                },
                enable_apriltag: cfg.enable_apriltag,
                icp_point_to_plane: matches!(cfg.icp_mode, IcpMode::PointToPlane),
            },
        )?)
    } else {
        None
    };

    let mut jsonl_sink = match opts.jsonl_path {
        Some(p) => Some(JsonlSink::create(p)?),
        None => None,
    };
    let mut rerun_sink = match opts.rrd_path {
        Some(p) => Some(RerunSink::save_rrd(p)?),
        None => None,
    };

    let mut hasher = TrajectoryHasher::new();
    let total_expected = stream.remaining_frames();
    let mut estimated_poses = Vec::with_capacity(total_expected);
    let mut frame_crlb_by_ts = Vec::with_capacity(total_expected);
    let mut frame_conformal_by_ts = Vec::with_capacity(total_expected);
    let mut frame_cert_bound_by_ts = Vec::with_capacity(total_expected);
    let mut frame_cert_info_w_by_ts = Vec::with_capacity(total_expected);
    let mut tick_ms_by_tag: std::collections::BTreeMap<&'static str, Vec<f64>> =
        std::collections::BTreeMap::new();
    let mut frame_compute_ms = Vec::with_capacity(total_expected);
    let mut prev_gt_pos: Option<nalgebra::Vector3<f64>> = None;
    let mut total_apriltags = 0_u64;
    let mut compute_secs = 0.0_f64;
    let mut io_decode_secs = 0.0_f64;

    #[cfg(feature = "zero-alloc-audit")]
    let mut hot_alloc_blocks = 0_u64;
    #[cfg(feature = "zero-alloc-audit")]
    let mut hot_alloc_bytes = 0_u64;
    #[cfg(not(feature = "zero-alloc-audit"))]
    let (hot_alloc_blocks, hot_alloc_bytes) = (0_u64, 0_u64);

    let wall_start = Instant::now();
    loop {
        let io_t0 = Instant::now();
        let Some(frame) = stream.next_frame()? else {
            break;
        };
        io_decode_secs += io_t0.elapsed().as_secs_f64();
        let scale_hint = if oracle_mono_scale && !active_stereo {
            match (prev_gt_pos, frame.gt_pose) {
                (Some(prev), Some(curr)) => Some((curr.translation() - prev).norm()),
                _ => None,
            }
        } else {
            None
        };
        if let Some(curr) = frame.gt_pose {
            prev_gt_pos = Some(curr.translation());
        }

        let input = FrameInput {
            timestamp: frame.timestamp,
            frame_id: frame.frame_id,
            width: frame.width,
            height: frame.height,
            gray_pixels: frame.gray_pixels,
            point_cloud: frame.point_cloud,
            imu_samples: frame.imu_samples,
            metric_scale_hint: scale_hint,
        };

        let tick_t0 = Instant::now();
        #[cfg(feature = "zero-alloc-audit")]
        let alloc_before = assert_zero_alloc.then(dhat::HeapStats::get);
        let telemetry = if active_stereo {
            graph.tick_stereo(&input, frame.right_gray_pixels)?
        } else {
            graph.tick(&input)?
        };
        #[cfg(feature = "zero-alloc-audit")]
        if let Some(before) = alloc_before {
            let after = dhat::HeapStats::get();
            hot_alloc_blocks = hot_alloc_blocks
                .saturating_add(after.total_blocks.saturating_sub(before.total_blocks));
            hot_alloc_bytes = hot_alloc_bytes
                .saturating_add(after.total_bytes.saturating_sub(before.total_bytes));
        }
        let dt_s = tick_t0.elapsed().as_secs_f64();
        compute_secs += dt_s;
        let dt_ms = dt_s * 1000.0;
        frame_compute_ms.push(dt_ms);
        tick_ms_by_tag
            .entry(graph.last_tick_tag())
            .or_default()
            .push(dt_ms);

        total_apriltags += u64::from(telemetry.apriltag_count);
        hasher.update(&telemetry);
        if let Some(ref mut w) = writer {
            w.write_frame(&input, frame.right_gray_pixels, &telemetry)?;
        }

        estimated_poses.push(StampedPose {
            timestamp: telemetry.timestamp,
            frame_id: telemetry.frame_id,
            pose: telemetry.fused_pose,
        });
        frame_crlb_by_ts.push((telemetry.timestamp.raw(), graph.last_crlb_pos_m()));
        frame_conformal_by_ts.push((telemetry.timestamp.raw(), graph.last_conformal_sigma_m()));
        frame_cert_bound_by_ts.push((telemetry.timestamp.raw(), graph.last_cert_bound_sigma_m()));
        frame_cert_info_w_by_ts.push((
            telemetry.timestamp.raw(),
            graph.last_cert_bound_info_mat_w(),
        ));

        if let Some(ref mut sink) = jsonl_sink {
            sink.log_frame(
                eff_intr,
                graph.last_undistorted_pixels(),
                graph.last_keypoints(),
                graph.last_point_cloud(),
                graph.last_apriltags(),
                &telemetry,
                frame.gt_pose,
            )?;
        }
        if let Some(ref mut sink) = rerun_sink {
            sink.log_frame(
                eff_intr,
                graph.last_undistorted_pixels(),
                graph.last_keypoints(),
                graph.last_point_cloud(),
                graph.last_apriltags(),
                &telemetry,
                frame.gt_pose,
            )?;
        }
    }
    let wall_secs = wall_start.elapsed().as_secs_f64();

    let finalize_t0 = Instant::now();
    #[cfg(feature = "zero-alloc-audit")]
    let drain_before = assert_zero_alloc.then(dhat::HeapStats::get);
    graph.drain()?;
    let finalize_elapsed_ms = finalize_t0.elapsed().as_secs_f64() * 1000.0;
    #[cfg(feature = "zero-alloc-audit")]
    if let Some(before) = drain_before {
        let after = dhat::HeapStats::get();
        hot_alloc_blocks =
            hot_alloc_blocks.saturating_add(after.total_blocks.saturating_sub(before.total_blocks));
        hot_alloc_bytes =
            hot_alloc_bytes.saturating_add(after.total_bytes.saturating_sub(before.total_bytes));
    }
    if assert_zero_alloc && (hot_alloc_blocks > 0 || hot_alloc_bytes > 0) {
        return Err(format!(
            "real-flight hot-path zero-alloc violation: {hot_alloc_blocks} blocks / {hot_alloc_bytes} bytes"
        )
        .into());
    }
    if let Some(ref mut w) = writer {
        w.flush()?;
    }

    let mode_label = if active_stereo {
        opts.stereo_mode.label().to_string()
    } else {
        format!("mono-vo+{:?}", opts.icp_mode)
    };

    let pairs = associate_by_timestamp(&estimated_poses, stream.ground_truth(), 25_000_000);
    let evaluation = if pairs.len() >= 3 {
        Some(evaluate_trajectory(&pairs, 1)?)
    } else {
        None
    };

    let aligned_opt = if pairs.len() >= 3 {
        compute_aligned_trajectories(&pairs, false).ok()
    } else {
        None
    };

    if let (Some(trace_path), Some(aligned)) = (opts.aligned_trace_path, &aligned_opt) {
        let export = AlignedTraceExport::from_aligned_and_raw(
            mode_label.clone(),
            aligned,
            &estimated_poses,
        );
        std::fs::write(trace_path, serde_json::to_string(&export)?)?;
    }

    let compute_hz_val = (frame_compute_ms.len() as f64) / compute_secs.max(1e-9);
    if let Some(ref eval) = evaluation {
        if let Some(ref mut sink) = jsonl_sink {
            sink.log_summary(eval)?;
        }
        if let Some(ref mut sink) = rerun_sink {
            if let Some(ref aligned) = aligned_opt {
                sink.log_aligned_overview(aligned, &mode_label, compute_hz_val, eval)?;
            } else {
                sink.log_summary(eval)?;
            }
        }
    }
    if let Some(ref mut sink) = jsonl_sink {
        sink.flush()?;
    }
    if let Some(ref mut sink) = rerun_sink {
        sink.flush()?;
    }

    frame_compute_ms.sort_unstable_by(f64::total_cmp);
    let n = frame_compute_ms.len();
    let p50 = frame_compute_ms[n / 2];
    let p95 = frame_compute_ms[((n * 95) / 100).min(n.saturating_sub(1))];
    let p99 = frame_compute_ms[((n * 99) / 100).min(n.saturating_sub(1))];
    let p99_9 = frame_compute_ms[((n * 999) / 1000).min(n.saturating_sub(1))];
    let max_compute_ms = frame_compute_ms[n.saturating_sub(1)];
    let miss_20hz = frame_compute_ms.iter().filter(|&&ms| ms > 50.0).count();
    let miss_50hz = frame_compute_ms.iter().filter(|&&ms| ms > 20.0).count();
    let deadline_miss_20hz_pct = 100.0 * (miss_20hz as f64) / (n.max(1) as f64);
    let deadline_miss_50hz_pct = 100.0 * (miss_50hz as f64) / (n.max(1) as f64);
    let static_arena_mb = (graph.static_arena_bytes() as f64) / (1024.0 * 1024.0);

    let (wm_landmarks, wm_locks, wm_inliers) = graph.world_map_stats();
    let (vi_init, deg_frames, global_loops, pg_opts) = graph.certivio_stats();
    let (direct_photo_loops, pcm_acc, pcm_rej, cert_ratio, mean_crlb_mm, pcm_clique) =
        graph.certivio_cert_stats();
    let (p50_crlb_mm, p90_crlb_mm) = graph.certivio_crlb_quantiles_mm();
    let crlb_calibration = evaluate_crlb_calibration(&pairs, &frame_crlb_by_ts);
    let conformal_calibration = evaluate_crlb_calibration(&pairs, &frame_conformal_by_ts);
    let cert_bound_calibration = evaluate_crlb_calibration(&pairs, &frame_cert_bound_by_ts);
    let cert_bound_ellipsoid = evaluate_ellipsoid_inclusion(&pairs, &frame_cert_info_w_by_ts);
    let (conf_gamma, conf_self_cov, conf_p50, conf_p90) = graph.conformal_stats();
    let (cb_mean_mm, cb_p50_mm, cb_p90_mm, cb_blackouts) = graph.cert_bound_stats();
    let dual_cert = graph.neko_dual_cert();
    let viba_cert = graph.cert_viba_cert();
    let se3_cert = graph.cert_se3_cert();
    let ba_se3_cert = graph.cert_ba_se3_cert();
    let (n_inf, n_prop, n_acc, n_rk, n_re, n_rp) = graph.neuro_firewall_stats();
    let mut tail_breakdown: Vec<(String, usize, f64, f64)> = tick_ms_by_tag
        .into_iter()
        .map(|(tag, mut vals)| {
            vals.sort_unstable_by(f64::total_cmp);
            let cnt = vals.len();
            let p99_v = vals[((cnt * 99) / 100).min(cnt.saturating_sub(1))];
            let max_v = vals[cnt.saturating_sub(1)];
            (tag.to_string(), cnt, p99_v, max_v)
        })
        .collect();
    tail_breakdown.sort_by(|a, b| b.3.total_cmp(&a.3));
    let (ns_quanta, ns_kfs, ns_coalesced, ns_max_q) = graph.neko_slice_stats();
    let (na_splits, na_merges) = graph.neko_atlas_stats();
    let (sba_lms, sba_obs, _) = graph.global_sba_stats();
    let (vi_gravity_w, vi_gyro_bias, vi_accel_bias) = graph.certivio_vi_params();
    let pg_kf_poses = graph.pose_graph_keyframe_poses();
    let global_kf_count = pg_kf_poses.len();
    let (pg_revisit_angles, pg_start_end_revisits) = compute_revisit_angle_bins(&pg_kf_poses);
    let pg_long_loop_spans: Vec<[usize; 2]> = graph
        .pose_graph_loop_edges()
        .into_iter()
        .filter(|&(a, b)| b.saturating_sub(a) >= 100)
        .map(|(a, b)| [a, b])
        .collect();
    let global_kf_ate_se3_rmse_m = if global_kf_count >= 5 {
        let kf_pairs = associate_by_timestamp(&pg_kf_poses, stream.ground_truth(), 25_000_000);
        if kf_pairs.len() >= 5 {
            evaluate_trajectory(&kf_pairs, 1)
                .ok()
                .map(|r| r.ate_se3.rmse_m)
        } else {
            None
        }
    } else {
        None
    };
    let cert_ba_poses = graph.cert_ba_se3_certified_poses_body();
    let cert_ba_se3_ate_se3_rmse_m = if cert_ba_poses.len() >= 5 && pg_kf_poses.len() >= 5 {
        let m_len = cert_ba_poses.len().min(pg_kf_poses.len());
        let stamped: Vec<StampedPose> = (0..m_len)
            .map(|i| StampedPose {
                timestamp: pg_kf_poses[i].timestamp,
                frame_id: FrameId::new(i as u64),
                pose: cert_ba_poses[i],
            })
            .collect();
        let ba_pairs = associate_by_timestamp(&stamped, stream.ground_truth(), 25_000_000);
        if ba_pairs.len() >= 5 {
            evaluate_trajectory(&ba_pairs, 1)
                .ok()
                .map(|r| r.ate_se3.rmse_m)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(bundle_path) = opts.export_cert_bundle_path
        && let Some(snap) = graph.cert_ba_se3_export_snapshot()
    {
        if let Some(parent) = bundle_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let seq_name = opts
            .dataset_dir
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        cert_audit::write_snapshot_bundle(seq_name, &snap, bundle_path)?;
    }
    let (
        neuro_live_gt_tp_acc,
        neuro_live_gt_fp_acc,
        neuro_live_gt_tp_rej,
        neuro_live_gt_fp_rej,
        neuro_live_gt_grey,
        neuro_live_gt_unmatched,
    ) = label_live_neuro_proposals(
        graph.live_neuro_proposal_log(),
        &pg_kf_poses,
        stream.ground_truth(),
    );
    let (blur_klt_active_frames, blur_klt_rescued_tracks) = graph.blur_klt_stats();
    let phys = graph.v14_physics_stats();
    Ok(RunSummary {
        mode: mode_label,
        frames_processed: n,
        cam1_bridge_frames: graph.cam1_bridge_frames(),
        compute_elapsed_ms: compute_secs * 1000.0,
        compute_hz: (n as f64) / compute_secs.max(1e-9),
        io_decode_elapsed_ms: io_decode_secs * 1000.0,
        wall_elapsed_ms: wall_secs * 1000.0,
        wall_hz: (n as f64) / wall_secs.max(1e-9),
        p50_compute_ms: p50,
        p95_compute_ms: p95,
        p99_compute_ms: p99,
        p99_9_compute_ms: p99_9,
        max_compute_ms,
        finalize_elapsed_ms,
        deadline_miss_20hz_pct,
        deadline_miss_50hz_pct,
        static_arena_mb,
        dhat_graph_live_bytes,
        dhat_graph_peak_bytes,
        world_map_landmarks: wm_landmarks,
        world_map_anchor_locks: wm_locks,
        world_map_reobs_inliers: wm_inliers,
        vi_initialized: vi_init,
        vi_gravity_w,
        vi_gyro_bias,
        vi_accel_bias,
        degeneracy_frames: deg_frames,
        global_loop_closures: global_loops,
        brief_loop_funnel: graph.brief_diag_funnel(),
        direct_photo_loops,
        direct_photo_funnel: graph.photo_diag_funnel(),
        submap_icp_funnel: graph.submap_icp_funnel(),
        submap_icp_best: graph.submap_icp_best(),
        pg_revisit_angles,
        pg_start_end_revisits,
        pg_long_loop_spans,
        pcm_loops_accepted: pcm_acc,
        pcm_loops_rejected: pcm_rej,
        pcm_clique_size: pcm_clique,
        certified_frame_pct: cert_ratio * 100.0,
        mean_crlb_pos_mm: mean_crlb_mm,
        p50_crlb_pos_mm: p50_crlb_mm,
        p90_crlb_pos_mm: p90_crlb_mm,
        crlb_calibration,
        conformal_mean_gamma: conf_gamma,
        conformal_self_sup_cov_pct: conf_self_cov,
        conformal_p50_mm: conf_p50,
        conformal_p90_mm: conf_p90,
        conformal_calibration,
        cert_bound_mean_mm: cb_mean_mm,
        cert_bound_p50_mm: cb_p50_mm,
        cert_bound_p90_mm: cb_p90_mm,
        cert_bound_blackout_steps: cb_blackouts,
        cert_bound_aci_mean_kappa: graph.cert_bound_aci_stats().0,
        cert_bound_aci_self_sup_cov_pct: graph.cert_bound_aci_stats().1,
        cert_bound_calibration,
        cert_bound_ellipsoid,
        neko_dual_certified: dual_cert.certified_global_optimal,
        neko_dual_lambda_min_perp: dual_cert.lambda_min_perp,
        neko_dual_gap_bound: dual_cert.duality_gap_bound,
        neko_dual_rel_gap: dual_cert.relative_gap,
        neko_dual_kkt_residual: dual_cert.kkt_residual,
        neko_dual_ritz_residual: dual_cert.ritz_residual,
        neko_dual_primal_cost: dual_cert.primal_cost,
        neko_dual_rcg_iters: dual_cert.rcg_iters,
        neko_dual_saddle_escapes: dual_cert.saddle_escapes,
        cert_viba_certified: viba_cert.certified_global_optimal,
        cert_viba_covis_edges: viba_cert.covis_edges,
        cert_viba_active_landmarks: viba_cert.active_landmarks,
        cert_viba_gnc_inliers: viba_cert.gnc_inliers,
        cert_viba_gnc_outliers: viba_cert.gnc_outliers,
        cert_viba_lambda_min_perp: viba_cert.lambda_min_perp,
        cert_viba_gap_bound: viba_cert.duality_gap_bound,
        cert_viba_ritz_residual: viba_cert.ritz_residual,
        cert_viba_ldlt_pivots: viba_cert.ldlt_pivots_verified,
        cert_viba_ldlt_nnz_l: viba_cert.ldlt_nnz_l,
        cert_viba_ldlt_min_pivot: viba_cert.ldlt_min_pivot,
        cert_viba_ldlt_shift_eps: viba_cert.ldlt_shift_eps,
        cert_viba_grounded_zero_shift_ok: viba_cert.grounded_zero_shift_ok,
        cert_viba_rcg_iters: viba_cert.rcg_iters,
        cert_se3_certified: se3_cert.certified_global_optimal,
        cert_se3_has_gravity: se3_cert.has_gravity_anchor,
        cert_se3_ldlt_dim: se3_cert.ldlt_dim,
        cert_se3_ldlt_pivots: se3_cert.ldlt_pivots_verified,
        cert_se3_ldlt_nnz_l: se3_cert.ldlt_nnz_l,
        cert_se3_ldlt_min_pivot: se3_cert.ldlt_min_pivot,
        cert_se3_ldlt_shift_eps: se3_cert.ldlt_shift_eps,
        cert_se3_grounded_zero_shift_ok: se3_cert.grounded_zero_shift_ok,
        cert_se3_gap_bound: se3_cert.duality_gap_bound,
        cert_se3_kkt_residual: se3_cert.kkt_residual,
        cert_se3_rcg_iters: se3_cert.rcg_iters,
        cert_se3_saddle_escapes: se3_cert.saddle_escapes,
        cert_ba_se3_certified: ba_se3_cert.certified_global_optimal,
        cert_ba_se3_gate_kind: ba_se3_cert.cert_gate_kind.as_str().to_string(),
        cert_ba_se3_landmarks_eliminated: ba_se3_cert.landmarks_eliminated,
        cert_ba_se3_stereo_obs: ba_se3_cert.stereo_obs_used,
        cert_ba_se3_covis_pairs: ba_se3_cert.covis_pair_blocks,
        cert_ba_se3_dropped_lms_pair_cap: ba_se3_cert.dropped_lms_pair_cap,
        cert_ba_se3_ldlt_pivots: ba_se3_cert.ldlt_pivots_verified,
        cert_ba_se3_ldlt_nnz_l: ba_se3_cert.ldlt_nnz_l,
        cert_ba_se3_ldlt_shift_eps: ba_se3_cert.ldlt_shift_eps,
        cert_ba_se3_grounded_zero_shift_ok: ba_se3_cert.grounded_zero_shift_ok,
        cert_ba_se3_grounded_mu_lb: ba_se3_cert.grounded_mu_lb,
        cert_ba_se3_primal_cost: ba_se3_cert.primal_cost,
        cert_ba_se3_gap_bound: ba_se3_cert.duality_gap_bound,
        cert_ba_se3_relative_gap: ba_se3_cert.relative_gap,
        cert_ba_se3_kkt_residual: ba_se3_cert.kkt_residual,
        cert_ba_se3_free_grad_frob: ba_se3_cert.free_grad_frob,
        cert_ba_se3_rump_alpha: ba_se3_cert.rump_alpha,
        cert_ba_se3_schur_assembly_err: ba_se3_cert.schur_assembly_err,
        cert_ba_se3_mat_assembly_err: ba_se3_cert.mat_assembly_err,
        cert_ba_se3_delta_feas: ba_se3_cert.delta_feas,
        cert_ba_se3_delta_h: ba_se3_cert.delta_h,
        cert_ba_se3_gap_iso_bound: ba_se3_cert.gap_iso_bound,
        cert_ba_se3_writeback_applied: ba_se3_cert.writeback_status.is_applied(),
        cert_ba_se3_writeback_max_delta_mm: ba_se3_cert.writeback_max_delta_mm,
        cert_ba_se3_huber_cost_before: ba_se3_cert.huber_cost_before,
        cert_ba_se3_huber_cost_after: ba_se3_cert.huber_cost_after,
        cert_ba_se3_ate_se3_rmse_m,
        neuro_inferences: n_inf,
        neuro_proposals: n_prop,
        neuro_accepted: n_acc,
        neuro_rejected_kinematic: n_rk,
        neuro_rejected_epipolar: n_re,
        neuro_rejected_pcm_dual: n_rp,
        neuro_live_loop_proposed: graph.neuro_live_loop_stats().0,
        neuro_live_loop_accepted: graph.neuro_live_loop_stats().1,
        neuro_live_loop_rejected_geo: graph.neuro_live_loop_stats().2,
        neuro_live_loop_rejected_pcm: graph.neuro_live_loop_stats().3,
        neuro_live_frame_alerts: graph.neuro_live_loop_stats().4,
        neuro_live_gt_tp_acc,
        neuro_live_gt_fp_acc,
        neuro_live_gt_tp_rej,
        neuro_live_gt_fp_rej,
        neuro_live_gt_grey,
        neuro_live_gt_unmatched,
        tail_breakdown,
        neko_slice_quanta: ns_quanta,
        neko_slice_kfs: ns_kfs,
        neko_slice_coalesced: ns_coalesced,
        neko_slice_max_queue: ns_max_q,
        neko_atlas_splits: na_splits,
        neko_atlas_merges: na_merges,
        self_occlusion_masked_cells: phys.0,
        self_occlusion_purged_landmarks: phys.1,
        mono_triang_seeded: phys.2,
        mono_triang_promoted: phys.3,
        stereo_epipolar_dy_px: phys.4,
        stereo_epipolar_so3_active: graph.epipolar_so3_stats().0,
        stereo_epipolar_so3_theta_mrad: graph.epipolar_so3_stats().1,
        stereo_epipolar_so3_updates: graph.epipolar_so3_stats().2,
        stereo_epipolar_so3_active_frames: graph.epipolar_so3_active_frames(),
        blur_klt_active_frames,
        blur_klt_rescued_tracks,
        global_sba_landmarks: sba_lms,
        global_sba_obs: sba_obs,
        pose_graph_optimizations: pg_opts,
        global_kf_count,
        global_kf_ate_se3_rmse_m,
        total_apriltags_detected: total_apriltags,
        hot_path_alloc_blocks: assert_zero_alloc.then_some(hot_alloc_blocks),
        hot_path_alloc_bytes: assert_zero_alloc.then_some(hot_alloc_bytes),
        trajectory_sha256: hasher.finalize_hex(),
        evaluation,
    })
}

fn nearest_gt_pose(gt: &[StampedPose], ts_ns: u64, max_diff_ns: u64) -> Option<Pose3> {
    if gt.is_empty() {
        return None;
    }
    let idx = gt.partition_point(|g| g.timestamp.raw() < ts_ns);
    let mut best: Option<(u64, Pose3)> = None;
    for cand in [idx.saturating_sub(1), idx] {
        if let Some(g) = gt.get(cand) {
            let d = g.timestamp.raw().abs_diff(ts_ns);
            if d <= max_diff_ns && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, g.pose));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn label_live_neuro_proposals(
    records: &[rp_vision::neuro_place::LiveNeuroProposalRecord],
    pg_kf_poses: &[StampedPose],
    gt: &[StampedPose],
) -> (u64, u64, u64, u64, u64, u64) {
    let (mut tp_acc, mut fp_acc, mut tp_rej, mut fp_rej, mut grey, mut unmatched) =
        (0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64);
    for rec in records {
        let Some(p_old) = pg_kf_poses.get(usize::from(rec.old_pg_idx)) else {
            unmatched += 1;
            continue;
        };
        let Some(p_cur) = pg_kf_poses.get(usize::from(rec.cur_pg_idx)) else {
            unmatched += 1;
            continue;
        };
        let (Some(g_old), Some(g_cur)) = (
            nearest_gt_pose(gt, p_old.timestamp.raw(), 35_000_000),
            nearest_gt_pose(gt, p_cur.timestamp.raw(), 35_000_000),
        ) else {
            unmatched += 1;
            continue;
        };
        let dist = g_old.translation_error_m(&g_cur);
        if dist <= 2.5 {
            if rec.accepted {
                tp_acc += 1;
            } else {
                tp_rej += 1;
            }
        } else if dist > 3.0 {
            if rec.accepted {
                fp_acc += 1;
            } else {
                fp_rej += 1;
            }
        } else {
            grey += 1;
        }
    }
    (tp_acc, fp_acc, tp_rej, fp_rej, grey, unmatched)
}

fn compute_revisit_angle_bins(pg_kf_poses: &[StampedPose]) -> ([usize; 4], [usize; 4]) {
    let mut revisit = [0_usize; 4];
    let mut start_end = [0_usize; 4];
    let n = pg_kf_poses.len();
    let n_third = n / 3;
    let bin_deg = |deg: f64| {
        if deg < 45.0 {
            0
        } else if deg < 90.0 {
            1
        } else if deg < 135.0 {
            2
        } else {
            3
        }
    };
    for j in (2 * n_third)..n {
        let pj = &pg_kf_poses[j].pose;
        for pi_item in &pg_kf_poses[..n_third] {
            if pj.translation_error_m(&pi_item.pose) < 3.5 {
                start_end[bin_deg(pj.rotation_error_rad(&pi_item.pose).to_degrees())] += 1;
            }
        }
    }
    for j in 40..n {
        let pj = &pg_kf_poses[j].pose;
        for pi_item in &pg_kf_poses[..=(j - 40)] {
            if pj.translation_error_m(&pi_item.pose) < 3.0 {
                revisit[bin_deg(pj.rotation_error_rad(&pi_item.pose).to_degrees())] += 1;
            }
        }
    }
    (revisit, start_end)
}

pub(crate) fn run_ablation_euroc(
    dataset_dir: &Path,
    start_frame: usize,
    max_frames: Option<usize>,
    out_path: Option<&Path>,
    worker_threads: usize,
    assert_zero_alloc: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let modes = [
        CliStereoMode::Kabsch,
        CliStereoMode::KltPnp,
        CliStereoMode::LocalMapBa,
        CliStereoMode::LocalMapBaGyro,
        CliStereoMode::TightViBa,
        CliStereoMode::CertiVioLoop,
    ];
    let mut runs = Vec::with_capacity(modes.len());
    for mode in modes {
        let mut bits = RunEurocFlags::STEREO;
        if assert_zero_alloc {
            bits |= RunEurocFlags::ASSERT_ZERO_ALLOC;
        }
        let summary = run_euroc(&RunEurocOpts {
            dataset_dir,
            log_path: None,
            jsonl_path: None,
            rrd_path: None,
            aligned_trace_path: None,
            export_cert_bundle_path: None,
            stereo_mode: mode,
            icp_mode: IcpMode::PointToPoint,
            start_frame,
            start_time_offset_s: 0.0,
            max_frames,
            worker_threads,
            async_os_pg: false,
            no_cam1_bridge: false,
            flags: RunEurocFlags::new(bits),
        })?;
        runs.push(summary);
    }

    let report = AblationReport {
        dataset: dataset_dir.display().to_string(),
        start_frame,
        runs,
    };
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out_path {
        std::fs::write(p, &json)?;
    }
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{json}")?;
    Ok(())
}
