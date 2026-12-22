use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;
use std::time::Instant;

use rp_domain::{FrameId, FrameInput};
use rp_replay::{ReplayReader, TrajectoryHasher};
use rp_runtime::{ClockMode, GraphConfig, IcpMode, PerceptionGraph};
use rp_viz::{RerunSink, TelemetrySink};

use crate::{BenchSummary, euroc, wire_id_to_stereo_mode};

pub(crate) fn run_replay(
    log_path: &Path,
    seek_frame: Option<u64>,
    rrd_path: Option<&Path>,
    verify_bit_exact: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = BufReader::new(File::open(log_path)?);
    let mut reader = ReplayReader::open(file)?;
    let header = reader.header();

    let mut cfg = GraphConfig::euroc_default(ClockMode::Replay);
    cfg.intrinsics = header.intrinsics;
    cfg.vo.run_seed = header.run_seed;
    cfg.stereo_calib = header.stereo_calib;
    cfg.stereo_tracker.mode = wire_id_to_stereo_mode(header.stereo_mode);
    cfg.enable_apriltag = header.enable_apriltag;
    cfg.icp_mode = if header.icp_point_to_plane {
        IcpMode::PointToPlane
    } else {
        IcpMode::PointToPoint
    };

    let mut graph = PerceptionGraph::build(cfg)?;
    graph.start()?;
    let active_stereo = header.stereo_calib.is_some();
    let eff_intr = graph.effective_intrinsics();

    let mut rerun_sink = match rrd_path {
        Some(p) => Some(RerunSink::save_rrd(p)?),
        None => None,
    };

    if let Some(target_id) = seek_frame {
        let frame = reader.read_by_frame_id(FrameId::new(target_id))?;
        let mut stdout = std::io::stdout().lock();
        writeln!(
            stdout,
            "seek frame_id={} timestamp_ns={} keypoints={} vo_inliers={} icp_inliers={} stereo={} imu_samples={}",
            frame.frame_id.raw(),
            frame.timestamp.raw(),
            frame.recorded_telemetry.keypoint_count,
            frame.recorded_telemetry.vo_inlier_count,
            frame.recorded_telemetry.icp_inlier_count,
            frame.right_gray_pixels.is_some(),
            frame.imu_samples.len(),
        )?;
        return Ok(());
    }

    let mut live_hasher = TrajectoryHasher::new();
    let mut replay_hasher = TrajectoryHasher::new();
    let mut mismatches = 0_u64;

    for idx in 0..reader.len() {
        let frame = reader.read_at_index(idx)?;
        live_hasher.update(&frame.recorded_telemetry);

        let input = frame.as_frame_input();
        let replayed = if active_stereo {
            graph.tick_stereo(&input, frame.right_gray_pixels.as_deref())?
        } else {
            graph.tick(&input)?
        };
        replay_hasher.update(&replayed);

        if replayed.to_canonical_bytes() != frame.recorded_telemetry.to_canonical_bytes() {
            mismatches += 1;
        }

        if let Some(ref mut sink) = rerun_sink {
            sink.log_frame(
                eff_intr,
                graph.last_undistorted_pixels(),
                graph.last_keypoints(),
                graph.last_point_cloud(),
                graph.last_apriltags(),
                &replayed,
                None,
            )?;
        }
    }
    graph.drain()?;
    if let Some(ref mut sink) = rerun_sink {
        sink.flush()?;
    }

    let live_sha = live_hasher.finalize_hex();
    let replay_sha = replay_hasher.finalize_hex();

    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "replayed {} frames (stereo={active_stereo}, mode={}) | live_sha256={live_sha} | replay_sha256={replay_sha} | mismatches={mismatches}",
        reader.len(),
        header.stereo_mode
    )?;

    if verify_bit_exact && (mismatches > 0 || live_sha != replay_sha) {
        return Err(format!(
            "bit-exact replay verification failed ({mismatches} mismatched frames)"
        )
        .into());
    }
    Ok(())
}

pub(crate) fn run_bench(
    frames_count: usize,
    runs: usize,
    seed: u64,
    out_path: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let tmp_dir = std::env::temp_dir().join("robopercept_bench_euroc");
    euroc::generate_synthetic_euroc(&tmp_dir, frames_count, seed, false)?;
    let loaded = euroc::load_euroc_dataset(&tmp_dir, 0, Some(frames_count), false)?;

    let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
    cfg.intrinsics = loaded.intrinsics;
    let mut graph = PerceptionGraph::build(cfg)?;

    let run_count = runs.max(1);
    let mut runs_hz = Vec::with_capacity(run_count);
    let mut all_frame_ms = Vec::with_capacity(run_count * loaded.frames.len());
    let mut total_keypoints = 0_u64;
    let mut total_icp_inliers = 0_u64;
    let mut error_count = 0_u64;
    let mut last_sha = String::new();

    for _ in 0..run_count {
        graph.reset();
        graph.start()?;
        let mut hasher = TrajectoryHasher::new();

        let run_start = Instant::now();
        for frame in &loaded.frames {
            let input = FrameInput {
                timestamp: frame.timestamp,
                frame_id: frame.frame_id,
                width: frame.width,
                height: frame.height,
                gray_pixels: &frame.gray_pixels,
                point_cloud: &frame.point_cloud,
                imu_samples: &frame.imu_samples,
                metric_scale_hint: None,
            };
            let f_start = Instant::now();
            match graph.tick(&input) {
                Ok(tel) => {
                    all_frame_ms.push(f_start.elapsed().as_secs_f64() * 1000.0);
                    total_keypoints += u64::from(tel.keypoint_count);
                    total_icp_inliers += u64::from(tel.icp_inlier_count);
                    hasher.update(&tel);
                }
                Err(_) => {
                    error_count += 1;
                }
            }
        }
        let run_secs = run_start.elapsed().as_secs_f64();
        runs_hz.push((loaded.frames.len() as f64) / run_secs.max(1e-9));
        last_sha = hasher.finalize_hex();
        graph.drain()?;
    }

    let mut sorted_hz = runs_hz.clone();
    sorted_hz.sort_unstable_by(f64::total_cmp);
    all_frame_ms.sort_unstable_by(f64::total_cmp);

    let p50_idx = all_frame_ms.len() / 2;
    let p95_idx = ((all_frame_ms.len() * 95) / 100).min(all_frame_ms.len().saturating_sub(1));
    let p99_idx = ((all_frame_ms.len() * 99) / 100).min(all_frame_ms.len().saturating_sub(1));

    let summary = BenchSummary {
        frames_per_run: loaded.frames.len(),
        run_count,
        median_hz: sorted_hz[sorted_hz.len() / 2],
        min_hz: sorted_hz[0],
        max_hz: sorted_hz[sorted_hz.len() - 1],
        median_frame_ms: all_frame_ms[p50_idx],
        p95_frame_ms: all_frame_ms[p95_idx],
        p99_frame_ms: all_frame_ms[p99_idx],
        total_keypoints_processed: total_keypoints,
        total_icp_inliers,
        error_count,
        trajectory_sha256: last_sha,
        runs_hz,
    };

    let json = serde_json::to_string_pretty(&summary)?;
    if let Some(p) = out_path {
        std::fs::write(p, &json)?;
    }
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{json}")?;
    Ok(())
}

pub(crate) fn run_profile_stages(
    frames_count: usize,
    seed: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let tmp_dir = std::env::temp_dir().join("robopercept_bench_euroc");
    euroc::generate_synthetic_euroc(&tmp_dir, frames_count, seed, false)?;
    let loaded = euroc::load_euroc_dataset(&tmp_dir, 0, Some(frames_count), false)?;

    let intr = loaded.intrinsics;
    let lut = rp_vision::UndistortLut::build(intr);
    let mut scratch = rp_vision::VisionScratch::new(intr)?;
    let feat_cfg = rp_vision::FeatureConfig::default();
    let vo_cfg = rp_vision::VoConfig::default();
    let icp_cfg = rp_vision::IcpConfig::default();

    let mut t_undistort = 0.0_f64;
    let mut t_fast_brief = 0.0_f64;
    let mut t_match = 0.0_f64;
    let mut t_vo = 0.0_f64;
    let mut t_icp = 0.0_f64;
    let mut prev_delta = rp_domain::Pose3::identity();

    for (idx, frame) in loaded.frames.iter().enumerate() {
        let t0 = Instant::now();
        lut.remap_into(
            &frame.gray_pixels,
            frame.width,
            frame.height,
            &mut scratch.undistorted,
        )?;
        t_undistort += t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        rp_vision::detect_fast9_on_undistorted_scratch(feat_cfg, &mut scratch);
        t_fast_brief += t1.elapsed().as_secs_f64() * 1000.0;

        scratch.curr_cloud.clear();
        for &pt in &frame.point_cloud {
            if scratch.curr_cloud.push(pt).is_err() {
                break;
            }
        }

        if idx > 0 {
            let t2 = Instant::now();
            rp_vision::match_descriptors_spatial(frame.width, frame.height, feat_cfg, &mut scratch);
            t_match += t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let icp = rp_vision::register_icp_point_to_point(prev_delta, icp_cfg, &mut scratch);
            prev_delta = icp.delta_pose;
            t_icp += t3.elapsed().as_secs_f64() * 1000.0;

            let t4 = Instant::now();
            let _vo =
                rp_vision::estimate_relative_pose(intr, frame.frame_id, vo_cfg, 0.05, &mut scratch);
            t_vo += t4.elapsed().as_secs_f64() * 1000.0;
        }
        scratch.swap_feature_history();
        scratch.swap_cloud_history();
    }

    let n = loaded.frames.len().max(1) as f64;
    let pairs = (loaded.frames.len().saturating_sub(1)).max(1) as f64;
    let total = (t_undistort / n)
        + (t_fast_brief / n)
        + (t_match / pairs)
        + (t_vo / pairs)
        + (t_icp / pairs);
    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "Stage breakdown (avg ms/frame over {} frames):\n  undistort : {:.3} ms ({:.1}%)\n  fast+brief: {:.3} ms ({:.1}%)\n  match     : {:.3} ms ({:.1}%)\n  vo_ransac : {:.3} ms ({:.1}%)\n  icp_3d    : {:.3} ms ({:.1}%)\n  TOTAL     : {:.3} ms ({:.1} Hz)",
        loaded.frames.len(),
        t_undistort / n,
        (t_undistort / n) / total * 100.0,
        t_fast_brief / n,
        (t_fast_brief / n) / total * 100.0,
        t_match / pairs,
        (t_match / pairs) / total * 100.0,
        t_vo / pairs,
        (t_vo / pairs) / total * 100.0,
        t_icp / pairs,
        (t_icp / pairs) / total * 100.0,
        total,
        1000.0 / total
    )?;
    Ok(())
}
