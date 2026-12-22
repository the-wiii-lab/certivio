use std::collections::{BTreeSet, VecDeque};
use std::io::Write;
use std::path::Path;
use std::sync::mpsc::channel;
use std::thread;
use std::time::{Duration, Instant};

use rp_domain::{FrameInput, Pose3};
use rp_runtime::{ClockMode, GraphConfig, PerceptionGraph};
use rp_vision::{CompactPgJob, PoseGraph, PoseGraphEdge, PoseGraphNode};
use serde::Serialize;

use crate::sched_bench::{Fnv128, hash_schedule, median_f64, quantiles_ms};
use crate::{CliStereoMode, euroc};

#[derive(Debug, Serialize)]
struct PartBRunRecord {
    repeat: usize,
    order_pos: usize,
    mode: String,
    frames: usize,
    jobs_executed: usize,
    total_lm_iters: usize,
    coalesced_jobs: usize,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    p99_9_ms: f64,
    max_ms: f64,
    miss_20hz_count: usize,
    miss_50hz_count: usize,
    miss_20hz_pct: f64,
    miss_50hz_pct: f64,
    drain_quanta: usize,
    drain_elapsed_ms: f64,
    median_completion_lag_frames: f64,
    max_completion_lag_frames: usize,
    cloned_payload_bytes: usize,
    pg_output_hash: String,
    schedule_hash: String,
    completion_frames: Vec<usize>,
}

#[derive(Debug, Serialize)]
struct PartBModeSummary {
    mode: String,
    repeats: usize,
    jobs_executed: usize,
    total_lm_iters: usize,
    coalesced_jobs: usize,
    median_p50_ms: f64,
    median_p99_ms: f64,
    median_p99_9_ms: f64,
    p99_9_min_ms: f64,
    p99_9_max_ms: f64,
    median_max_ms: f64,
    worst_repeat_max_ms: f64,
    median_miss_20hz_pct: f64,
    median_miss_50hz_pct: f64,
    pooled_frames: usize,
    pooled_miss_20hz_count: usize,
    pooled_miss_50hz_count: usize,
    pooled_miss_50hz_pct: f64,
    median_drain_quanta: usize,
    median_drain_elapsed_ms: f64,
    median_completion_lag_frames: f64,
    max_completion_lag_frames: usize,
    cloned_payload_bytes: usize,
    unique_pg_output_hashes: usize,
    matches_sync_pg_output_bit_exact: bool,
    unique_completion_schedules: usize,
    max_arrival_frame_jitter: usize,
    deterministic_schedule: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct PartBSequenceReport {
    sequence: String,
    frames: usize,
    recorded_pg_jobs: usize,
    recorded_total_lm_iters: usize,
    recorded_max_nodes: usize,
    median_frontend_ms_calibrated: f64,
    frontend_cpu_iters: usize,
    summaries: Vec<PartBModeSummary>,
    runs: Vec<PartBRunRecord>,
}

/// Captures the exact sequence of real `PoseGraph::optimize()` jobs from a `Sync` flight,
/// plus the median frontend non-PG frame compute time.
fn capture_sync_pg_jobs(
    dataset_dir: &Path,
    threads: usize,
) -> Result<(usize, f64, Vec<CompactPgJob>), Box<dyn std::error::Error>> {
    let mut stream = euroc::EurocStreamReader::open(dataset_dir, 0, None, true, true)?;
    stream.enable_prefetch(threads);
    let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
    cfg.intrinsics = stream.intrinsics();
    cfg.worker_threads = threads;
    cfg.stereo_tracker.mode = CliStereoMode::CertiVioLoop.to_pipeline_mode();
    cfg.stereo_tracker.sync_global_backend = true;
    cfg.stereo_calib = stream.stereo_calib();
    let mut graph = PerceptionGraph::build(cfg)?;
    graph.enable_pg_job_recording();
    graph.start()?;

    let mut non_pg_ms = Vec::with_capacity(stream.remaining_frames());
    let mut frames = 0_usize;
    let mut prev_pg_opts = 0_u64;
    while let Some(frame) = stream.next_frame()? {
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
        let t0 = Instant::now();
        let _ = graph.tick_stereo(&input, frame.right_gray_pixels)?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cur_pg_opts = graph.certivio_stats().3;
        if cur_pg_opts == prev_pg_opts {
            non_pg_ms.push(dt_ms);
        }
        prev_pg_opts = cur_pg_opts;
        frames += 1;
    }
    let jobs = graph.take_recorded_pg_jobs();
    let med_fe_ms = median_f64(&non_pg_ms).clamp(1.5, 12.0);
    Ok((frames, med_fe_ms, jobs))
}

/// Real CPU-bound FP work loop (no `sleep`, real ALU/cache competition with OS threads).
#[inline(never)]
fn burn_frontend_cpu(iters: usize, seed: usize) -> f64 {
    let mut x = 1.000_000_1_f64 + (seed as f64) * 1e-7;
    let mut y = 0.999_999_7_f64;
    for _ in 0..iters {
        x = x.mul_add(0.999_999_3, y * 1.0e-6 + 1.0e-9);
        y = y.mul_add(0.999_999_1, x * 1.0e-6 + 2.0e-9);
    }
    std::hint::black_box(x + y)
}

fn calibrate_frontend_iters(target_ms: f64) -> usize {
    let probe = 200_000_usize;
    let _ = burn_frontend_cpu(probe, 0);
    let t0 = Instant::now();
    let _ = burn_frontend_cpu(probe, 1);
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let per_ms = (probe as f64) / dt_ms.max(0.05);
    ((target_ms * per_ms).round() as usize).clamp(50_000, 20_000_000)
}

fn compute_completion_lags(jobs: &[CompactPgJob], completions: &[usize]) -> (f64, usize) {
    if jobs.is_empty() || completions.is_empty() {
        return (0.0, 0);
    }
    let mut lags = Vec::with_capacity(jobs.len());
    let mut max_lag = 0_usize;
    for (job, &cf) in jobs.iter().zip(completions.iter()) {
        let lag = cf.saturating_sub(job.frame_idx);
        max_lag = max_lag.max(lag);
        lags.push(lag as f64);
    }
    (median_f64(&lags), max_lag)
}

fn replay_part_b_sync(
    total_frames: usize,
    fe_iters: usize,
    jobs: &[CompactPgJob],
    repeat: usize,
    order_pos: usize,
) -> PartBRunRecord {
    let mut pg = PoseGraph::new();
    let mut frame_ms = Vec::with_capacity(total_frames);
    let mut next_job = 0_usize;
    let mut pg_hash = Fnv128::new();
    let mut completions = Vec::with_capacity(jobs.len());
    let total_lm: usize = jobs.iter().map(|j| j.iters).sum();

    for t in 0..total_frames {
        let mut frame_dur = Duration::ZERO;
        let t_fe = Instant::now();
        let _ = burn_frontend_cpu(fe_iters, t);
        frame_dur += t_fe.elapsed();
        while next_job < jobs.len() && jobs[next_job].frame_idx <= t {
            let job = &jobs[next_job];
            let t_j = Instant::now();
            pg.load_compact_job(job);
            let _ = pg.optimize(job.iters);
            frame_dur += t_j.elapsed();
            completions.push(t);
            next_job += 1;
            // Hash strictly OUTSIDE ALL frame/job timers (100% symmetric with DetSlice & Async-OS)
            for nd in pg.nodes_slice() {
                pg_hash.mix_pose(&nd.t_wc);
            }
        }
        frame_ms.push(frame_dur.as_secs_f64() * 1000.0);
    }
    let (p50, p95, p99, p99_9, max_ms, m20, m50) = quantiles_ms(&frame_ms);
    let miss_20_cnt = frame_ms.iter().filter(|&&x| x > 50.0).count();
    let miss_50_cnt = frame_ms.iter().filter(|&&x| x > 20.0).count();
    let (med_lag, max_lag) = compute_completion_lags(jobs, &completions);
    PartBRunRecord {
        repeat,
        order_pos,
        mode: "sync_identical".to_string(),
        frames: total_frames,
        jobs_executed: jobs.len(),
        total_lm_iters: total_lm,
        coalesced_jobs: 0,
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
        p99_9_ms: p99_9,
        max_ms,
        miss_20hz_count: miss_20_cnt,
        miss_50hz_count: miss_50_cnt,
        miss_20hz_pct: m20,
        miss_50hz_pct: m50,
        drain_quanta: 0,
        drain_elapsed_ms: 0.0,
        median_completion_lag_frames: med_lag,
        max_completion_lag_frames: max_lag,
        cloned_payload_bytes: 0,
        pg_output_hash: pg_hash.hex(),
        schedule_hash: hash_schedule(&completions),
        completion_frames: completions,
    }
}

fn replay_part_b_detslice(
    total_frames: usize,
    fe_iters: usize,
    jobs: &[CompactPgJob],
    repeat: usize,
    order_pos: usize,
) -> PartBRunRecord {
    let mut pg = PoseGraph::new();
    let mut frame_ms = Vec::with_capacity(total_frames);
    let mut next_job = 0_usize;
    let mut fifo: VecDeque<usize> = VecDeque::with_capacity(jobs.len());
    let mut active: Option<(usize, rp_vision::pose_graph::PgSliceState)> = None;
    let mut pg_hash = Fnv128::new();
    let mut completions = vec![0_usize; jobs.len()];
    let total_lm: usize = jobs.iter().map(|j| j.iters).sum();

    for t in 0..total_frames {
        let mut completed_now = false;
        let t0 = Instant::now();
        let _ = burn_frontend_cpu(fe_iters, t);
        while next_job < jobs.len() && jobs[next_job].frame_idx <= t {
            fifo.push_back(next_job);
            next_job += 1;
        }
        if active.is_none()
            && let Some(j_idx) = fifo.pop_front()
        {
            pg.load_compact_job(&jobs[j_idx]);
            if let Some(st) = pg.begin_sliced_optimize(jobs[j_idx].iters) {
                active = Some((j_idx, st));
            }
        }
        if let Some((j_idx, mut st)) = active.take() {
            let done = pg.step_sliced_optimize(&mut st);
            if done {
                if st.accepted() > 0 {
                    let _ = pg.commit_sliced_tail(st);
                }
                completions[j_idx] = t;
                completed_now = true;
            } else {
                active = Some((j_idx, st));
            }
        }
        frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        // Hash strictly OUTSIDE frame timer (symmetric with Sync & Async-OS)
        if completed_now {
            for nd in pg.nodes_slice() {
                pg_hash.mix_pose(&nd.t_wc);
            }
        }
    }
    let mut drain_quanta = 0_usize;
    let mut drain_dur = Duration::ZERO;
    loop {
        let t_step = Instant::now();
        if active.is_none()
            && let Some(j_idx) = fifo.pop_front()
        {
            pg.load_compact_job(&jobs[j_idx]);
            if let Some(st) = pg.begin_sliced_optimize(jobs[j_idx].iters) {
                active = Some((j_idx, st));
            }
        }
        let Some((j_idx, mut st)) = active.take() else {
            break;
        };
        drain_quanta += 1;
        let done = pg.step_sliced_optimize(&mut st);
        if done {
            if st.accepted() > 0 {
                let _ = pg.commit_sliced_tail(st);
            }
            drain_dur += t_step.elapsed();
            completions[j_idx] = total_frames + drain_quanta;
            // Hash strictly OUTSIDE drain timer (100% symmetric with Async-OS)
            for nd in pg.nodes_slice() {
                pg_hash.mix_pose(&nd.t_wc);
            }
        } else {
            drain_dur += t_step.elapsed();
            active = Some((j_idx, st));
        }
    }
    let drain_elapsed_ms = drain_dur.as_secs_f64() * 1000.0;
    let (p50, p95, p99, p99_9, max_ms, m20, m50) = quantiles_ms(&frame_ms);
    let miss_20_cnt = frame_ms.iter().filter(|&&x| x > 50.0).count();
    let miss_50_cnt = frame_ms.iter().filter(|&&x| x > 20.0).count();
    let (med_lag, max_lag) = compute_completion_lags(jobs, &completions);
    PartBRunRecord {
        repeat,
        order_pos,
        mode: "detslice_identical".to_string(),
        frames: total_frames,
        jobs_executed: jobs.len(),
        total_lm_iters: total_lm,
        coalesced_jobs: 0,
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
        p99_9_ms: p99_9,
        max_ms,
        miss_20hz_count: miss_20_cnt,
        miss_50hz_count: miss_50_cnt,
        miss_20hz_pct: m20,
        miss_50hz_pct: m50,
        drain_quanta,
        drain_elapsed_ms,
        median_completion_lag_frames: med_lag,
        max_completion_lag_frames: max_lag,
        cloned_payload_bytes: 0,
        pg_output_hash: pg_hash.hex(),
        schedule_hash: hash_schedule(&completions),
        completion_frames: completions,
    }
}

fn replay_part_b_async_os(
    total_frames: usize,
    fe_iters: usize,
    jobs: &[CompactPgJob],
    repeat: usize,
    order_pos: usize,
) -> PartBRunRecord {
    let (tx, job_rx) = channel::<(usize, CompactPgJob)>();
    let (res_tx, rx) = channel::<(usize, Vec<Pose3>)>();
    let handle = thread::spawn(move || {
        let mut pg = PoseGraph::new();
        while let Ok((j_idx, job)) = job_rx.recv() {
            pg.load_compact_job(&job);
            let _ = pg.optimize(job.iters);
            let poses: Vec<Pose3> = pg.nodes_slice().iter().map(|nd| nd.t_wc).collect();
            if res_tx.send((j_idx, poses)).is_err() {
                break;
            }
        }
    });

    let mut frame_ms = Vec::with_capacity(total_frames);
    let mut next_job = 0_usize;
    let mut heap_bytes = 0_usize;
    let mut results: Vec<Option<Vec<Pose3>>> = vec![None; jobs.len()];
    let mut completions = vec![0_usize; jobs.len()];
    let mut completed_count = 0_usize;
    let total_lm: usize = jobs.iter().map(|j| j.iters).sum();

    for t in 0..total_frames {
        let t0 = Instant::now();
        let _ = burn_frontend_cpu(fe_iters, t);
        while next_job < jobs.len() && jobs[next_job].frame_idx <= t {
            let cloned = jobs[next_job].clone();
            heap_bytes += cloned.nodes.len() * size_of::<PoseGraphNode>()
                + cloned.edges.len() * size_of::<PoseGraphEdge>();
            let _ = tx.send((next_job, cloned));
            next_job += 1;
        }
        while let Ok((j_idx, poses)) = rx.try_recv() {
            heap_bytes += poses.len() * size_of::<Pose3>();
            results[j_idx] = Some(poses);
            completions[j_idx] = t;
            completed_count += 1;
        }
        frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    drop(tx);
    let t_drain = Instant::now();
    let mut drain_extra = 0_usize;
    while completed_count < jobs.len() {
        if let Ok((j_idx, poses)) = rx.recv() {
            drain_extra += 1;
            heap_bytes += poses.len() * size_of::<Pose3>();
            results[j_idx] = Some(poses);
            completions[j_idx] = total_frames + drain_extra;
            completed_count += 1;
        } else {
            break;
        }
    }
    let _ = handle.join();
    let drain_elapsed_ms = t_drain.elapsed().as_secs_f64() * 1000.0;

    let mut pg_hash = Fnv128::new();
    for res in results.into_iter().flatten() {
        for p in &res {
            pg_hash.mix_pose(p);
        }
    }
    let (p50, p95, p99, p99_9, max_ms, m20, m50) = quantiles_ms(&frame_ms);
    let miss_20_cnt = frame_ms.iter().filter(|&&x| x > 50.0).count();
    let miss_50_cnt = frame_ms.iter().filter(|&&x| x > 20.0).count();
    let (med_lag, max_lag) = compute_completion_lags(jobs, &completions);
    PartBRunRecord {
        repeat,
        order_pos,
        mode: "async_os_identical".to_string(),
        frames: total_frames,
        jobs_executed: jobs.len(),
        total_lm_iters: total_lm,
        coalesced_jobs: 0,
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
        p99_9_ms: p99_9,
        max_ms,
        miss_20hz_count: miss_20_cnt,
        miss_50hz_count: miss_50_cnt,
        miss_20hz_pct: m20,
        miss_50hz_pct: m50,
        drain_quanta: drain_extra,
        drain_elapsed_ms,
        median_completion_lag_frames: med_lag,
        max_completion_lag_frames: max_lag,
        cloned_payload_bytes: heap_bytes,
        pg_output_hash: pg_hash.hex(),
        schedule_hash: hash_schedule(&completions),
        completion_frames: completions,
    }
}

pub(crate) fn run_part_b_sequence(
    dataset_dir: &Path,
    name: &str,
    threads: usize,
    repeats: usize,
) -> Result<PartBSequenceReport, Box<dyn std::error::Error>> {
    let (frames, med_fe_ms, jobs) = capture_sync_pg_jobs(dataset_dir, threads)?;
    let fe_iters = calibrate_frontend_iters(med_fe_ms);
    let total_lm: usize = jobs.iter().map(|j| j.iters).sum();
    let max_nodes = jobs.iter().map(|j| j.nodes.len()).max().unwrap_or(0);
    let mode_ids = [0_usize, 1, 2];
    let mut runs = Vec::with_capacity(repeats * 3);

    for rep in 0..repeats {
        for pos in 0..3 {
            let m = mode_ids[(rep + pos) % 3];
            let rec = match m {
                0 => replay_part_b_sync(frames, fe_iters, &jobs, rep, pos),
                1 => replay_part_b_detslice(frames, fe_iters, &jobs, rep, pos),
                _ => replay_part_b_async_os(frames, fe_iters, &jobs, rep, pos),
            };
            let mut err = std::io::stderr().lock();
            let _ = writeln!(
                err,
                "[PartB] {name} rep={rep} mode={:18} jobs={} p99={:5.2} p99.9={:5.2} max={:5.2} pg={} sched={}",
                rec.mode,
                rec.jobs_executed,
                rec.p99_ms,
                rec.p99_9_ms,
                rec.max_ms,
                &rec.pg_output_hash[..10],
                &rec.schedule_hash[..10],
            );
            runs.push(rec);
        }
    }

    let sync_hash = runs
        .iter()
        .find(|r| r.mode == "sync_identical")
        .map(|r| r.pg_output_hash.clone())
        .unwrap_or_default();

    let mut summaries = Vec::with_capacity(3);
    for lbl in ["sync_identical", "detslice_identical", "async_os_identical"] {
        let sub: Vec<&PartBRunRecord> = runs.iter().filter(|r| r.mode == lbl).collect();
        let p999s: Vec<f64> = sub.iter().map(|r| r.p99_9_ms).collect();
        let pg_hashes: BTreeSet<&str> = sub.iter().map(|r| r.pg_output_hash.as_str()).collect();
        let sched_hashes: BTreeSet<&str> = sub.iter().map(|r| r.schedule_hash.as_str()).collect();
        let mut max_jitter = 0_usize;
        if let Some(first) = sub.first() {
            for j_idx in 0..first.completion_frames.len() {
                let mut f_min = usize::MAX;
                let mut f_max = 0_usize;
                for r in &sub {
                    if let Some(&cf) = r.completion_frames.get(j_idx) {
                        f_min = f_min.min(cf);
                        f_max = f_max.max(cf);
                    }
                }
                if f_max >= f_min {
                    max_jitter = max_jitter.max(f_max - f_min);
                }
            }
        }
        let pooled_frames: usize = sub.iter().map(|r| r.frames).sum();
        let pooled_m20: usize = sub.iter().map(|r| r.miss_20hz_count).sum();
        let pooled_m50: usize = sub.iter().map(|r| r.miss_50hz_count).sum();
        let pooled_m50_pct = if pooled_frames > 0 {
            100.0 * (pooled_m50 as f64) / (pooled_frames as f64)
        } else {
            0.0
        };
        summaries.push(PartBModeSummary {
            mode: lbl.to_string(),
            repeats: sub.len(),
            jobs_executed: jobs.len(),
            total_lm_iters: total_lm,
            coalesced_jobs: 0,
            median_p50_ms: median_f64(&sub.iter().map(|r| r.p50_ms).collect::<Vec<_>>()),
            median_p99_ms: median_f64(&sub.iter().map(|r| r.p99_ms).collect::<Vec<_>>()),
            median_p99_9_ms: median_f64(&p999s),
            p99_9_min_ms: p999s.iter().copied().fold(f64::INFINITY, f64::min),
            p99_9_max_ms: p999s.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            median_max_ms: median_f64(&sub.iter().map(|r| r.max_ms).collect::<Vec<_>>()),
            worst_repeat_max_ms: sub
                .iter()
                .map(|r| r.max_ms)
                .fold(f64::NEG_INFINITY, f64::max),
            median_miss_20hz_pct: median_f64(
                &sub.iter().map(|r| r.miss_20hz_pct).collect::<Vec<_>>(),
            ),
            median_miss_50hz_pct: median_f64(
                &sub.iter().map(|r| r.miss_50hz_pct).collect::<Vec<_>>(),
            ),
            pooled_frames,
            pooled_miss_20hz_count: pooled_m20,
            pooled_miss_50hz_count: pooled_m50,
            pooled_miss_50hz_pct: pooled_m50_pct,
            median_drain_quanta: median_f64(
                &sub.iter().map(|r| r.drain_quanta as f64).collect::<Vec<_>>(),
            )
            .round() as usize,
            median_drain_elapsed_ms: median_f64(
                &sub.iter().map(|r| r.drain_elapsed_ms).collect::<Vec<_>>(),
            ),
            median_completion_lag_frames: median_f64(
                &sub.iter()
                    .map(|r| r.median_completion_lag_frames)
                    .collect::<Vec<_>>(),
            ),
            max_completion_lag_frames: sub
                .iter()
                .map(|r| r.max_completion_lag_frames)
                .max()
                .unwrap_or(0),
            cloned_payload_bytes: sub.first().map_or(0, |r| r.cloned_payload_bytes),
            unique_pg_output_hashes: pg_hashes.len(),
            matches_sync_pg_output_bit_exact: pg_hashes.len() == 1
                && pg_hashes.contains(sync_hash.as_str()),
            unique_completion_schedules: sched_hashes.len(),
            max_arrival_frame_jitter: max_jitter,
            deterministic_schedule: sched_hashes.len() == 1,
        });
    }

    Ok(PartBSequenceReport {
        sequence: name.to_string(),
        frames,
        recorded_pg_jobs: jobs.len(),
        recorded_total_lm_iters: total_lm,
        recorded_max_nodes: max_nodes,
        median_frontend_ms_calibrated: med_fe_ms,
        frontend_cpu_iters: fe_iters,
        summaries,
        runs,
    })
}

