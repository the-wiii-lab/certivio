use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rp_domain::Pose3;
use rp_runtime::IcpMode;
use serde::Serialize;

use crate::run_euroc::{RunEurocFlags, RunEurocOpts, run_euroc};
use crate::sched_bench_replay::{PartBSequenceReport, run_part_b_sequence};
use crate::{CliStereoMode, euroc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartAMode {
    Sync,
    DetSlice,
    AsyncOsPg,
}

impl PartAMode {
    const fn label(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::DetSlice => "detslice",
            Self::AsyncOsPg => "async_os_pg",
        }
    }
}

#[derive(Debug, Serialize)]
struct PartARunRecord {
    repeat: usize,
    order_pos: usize,
    mode: String,
    frames: usize,
    io_decode_ms: f64,
    compute_ms: f64,
    wall_ms: f64,
    compute_hz: f64,
    wall_hz: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    p99_9_ms: f64,
    max_ms: f64,
    finalize_ms: f64,
    miss_20hz_pct: f64,
    miss_50hz_pct: f64,
    pg_opts: u64,
    global_loops: u64,
    quanta: u64,
    coalesced: u64,
    online_ate_m: f64,
    final_kf_ate_m: Option<f64>,
    trajectory_sha256: String,
}

#[derive(Debug, Serialize)]
struct PartAModeSummary {
    mode: String,
    repeats: usize,
    median_io_decode_ms: f64,
    median_compute_hz: f64,
    median_wall_hz: f64,
    median_p50_ms: f64,
    median_p99_ms: f64,
    median_p99_9_ms: f64,
    p99_9_min_ms: f64,
    p99_9_max_ms: f64,
    median_max_ms: f64,
    worst_repeat_max_ms: f64,
    median_finalize_ms: f64,
    median_miss_20hz_pct: f64,
    median_miss_50hz_pct: f64,
    median_pg_opts: u64,
    median_loops: u64,
    median_coalesced: u64,
    unique_sha256: usize,
    bit_exact: bool,
    online_ate_min_m: f64,
    online_ate_median_m: f64,
    online_ate_max_m: f64,
    online_ate_spread_m: f64,
    final_kf_ate_median_m: Option<f64>,
}

#[derive(Debug, Serialize)]
struct PartASequenceReport {
    sequence: String,
    frames: usize,
    warmup_io_ms: f64,
    summaries: Vec<PartAModeSummary>,
    runs: Vec<PartARunRecord>,
}

#[derive(Debug, Serialize)]
struct ControlledSchedulingReport {
    version: String,
    threads: usize,
    part_a_repeats: usize,
    part_b_repeats: usize,
    part_a_closed_loop: Vec<PartASequenceReport>,
    part_b_identical_work_replay: Vec<PartBSequenceReport>,
}

pub(crate) fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn median_u64(vals: &[u64]) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    let mut v = vals.to_vec();
    v.sort_unstable();
    v[v.len() / 2]
}

pub(crate) fn quantiles_ms(frame_ms: &[f64]) -> (f64, f64, f64, f64, f64, f64, f64) {
    let n = frame_ms.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted = frame_ms.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let p50 = sorted[n / 2];
    let p95 = sorted[((n * 95) / 100).min(n - 1)];
    let p99 = sorted[((n * 99) / 100).min(n - 1)];
    let p99_9 = sorted[((n * 999) / 1000).min(n - 1)];
    let max_ms = sorted[n - 1];
    let miss_20 = 100.0 * (sorted.iter().filter(|&&x| x > 50.0).count() as f64) / (n as f64);
    let miss_50 = 100.0 * (sorted.iter().filter(|&&x| x > 20.0).count() as f64) / (n as f64);
    (p50, p95, p99, p99_9, max_ms, miss_20, miss_50)
}

#[derive(Clone, Copy)]
pub(crate) struct Fnv128 {
    lo: u64,
    hi: u64,
}

impl Fnv128 {
    pub(crate) const fn new() -> Self {
        Self {
            lo: 0xcbf2_9ce4_8422_2325,
            hi: 0x8422_2325_cbf2_9ce4,
        }
    }

    pub(crate) fn mix_u64(&mut self, v: u64) {
        self.lo ^= v;
        self.lo = self.lo.wrapping_mul(0x0100_0000_01b3);
        self.hi ^= v.rotate_left(29).wrapping_add(self.lo);
        self.hi = self.hi.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    pub(crate) fn mix_pose(&mut self, p: &Pose3) {
        let r = p.rotation_matrix();
        let t = p.translation();
        for x in r.iter().copied().chain([t.x, t.y, t.z]) {
            self.mix_u64(x.to_bits());
        }
    }

    pub(crate) fn hex(&self) -> String {
        format!("{:016x}{:016x}", self.hi, self.lo)
    }
}

pub(crate) fn hash_schedule(frames: &[usize]) -> String {
    let mut h = Fnv128::new();
    h.mix_u64(frames.len() as u64);
    for &f in frames {
        h.mix_u64(f as u64);
    }
    h.hex()
}

fn warmup_dataset_cache(dataset_dir: &Path) -> Result<(usize, f64), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let mut stream = euroc::EurocStreamReader::open(dataset_dir, 0, None, true, true)?;
    let mut frames = 0_usize;
    while stream.next_frame()?.is_some() {
        frames += 1;
    }
    Ok((frames, t0.elapsed().as_secs_f64() * 1000.0))
}

fn run_part_a_sequence(
    dataset_dir: &Path,
    name: &str,
    threads: usize,
    repeats: usize,
) -> Result<PartASequenceReport, Box<dyn std::error::Error>> {
    let (frames_total, warmup_io_ms) = warmup_dataset_cache(dataset_dir)?;
    let modes = [PartAMode::Sync, PartAMode::DetSlice, PartAMode::AsyncOsPg];
    let mut runs = Vec::with_capacity(repeats * modes.len());
    for rep in 0..repeats {
        // Balanced Latin-square permutation across repeats to cancel thermal/boost drift
        for pos in 0..modes.len() {
            let mode = modes[(rep + pos) % modes.len()];
            let mut bits = RunEurocFlags::STEREO;
            if mode == PartAMode::Sync {
                bits |= RunEurocFlags::SYNC_BACKEND;
            }
            let summary = run_euroc(&RunEurocOpts {
                dataset_dir,
                log_path: None,
                jsonl_path: None,
                rrd_path: None,
                aligned_trace_path: None,
                export_cert_bundle_path: None,
                stereo_mode: CliStereoMode::CertiVioLoop,
                icp_mode: IcpMode::PointToPoint,
                start_frame: 0,
                start_time_offset_s: 0.0,
                max_frames: None,
                worker_threads: threads,
                async_os_pg: mode == PartAMode::AsyncOsPg,
                no_cam1_bridge: false,
                flags: RunEurocFlags::new(bits),
            })?;
            let online_ate = summary
                .evaluation
                .as_ref()
                .map_or(f64::NAN, |e| e.ate_se3.rmse_m);
            let mut err = std::io::stderr().lock();
            let _ = writeln!(
                err,
                "[PartA] {name} rep={rep} mode={:11} hz={:6.1} wall={:5.1} io={:5.0}ms p99={:5.1} p99.9={:5.1} ate={:.4} sha={}",
                mode.label(),
                summary.compute_hz,
                summary.wall_hz,
                summary.io_decode_elapsed_ms,
                summary.p99_compute_ms,
                summary.p99_9_compute_ms,
                online_ate,
                &summary.trajectory_sha256[..12],
            );
            runs.push(PartARunRecord {
                repeat: rep,
                order_pos: pos,
                mode: mode.label().to_string(),
                frames: summary.frames_processed,
                io_decode_ms: summary.io_decode_elapsed_ms,
                compute_ms: summary.compute_elapsed_ms,
                wall_ms: summary.wall_elapsed_ms,
                compute_hz: summary.compute_hz,
                wall_hz: summary.wall_hz,
                p50_ms: summary.p50_compute_ms,
                p95_ms: summary.p95_compute_ms,
                p99_ms: summary.p99_compute_ms,
                p99_9_ms: summary.p99_9_compute_ms,
                max_ms: summary.max_compute_ms,
                finalize_ms: summary.finalize_elapsed_ms,
                miss_20hz_pct: summary.deadline_miss_20hz_pct,
                miss_50hz_pct: summary.deadline_miss_50hz_pct,
                pg_opts: summary.pose_graph_optimizations,
                global_loops: summary.global_loop_closures,
                quanta: summary.neko_slice_quanta,
                coalesced: summary.neko_slice_coalesced,
                online_ate_m: online_ate,
                final_kf_ate_m: summary.global_kf_ate_se3_rmse_m,
                trajectory_sha256: summary.trajectory_sha256,
            });
        }
    }

    let mut summaries = Vec::with_capacity(modes.len());
    for mode in modes {
        let lbl = mode.label();
        let sub: Vec<&PartARunRecord> = runs.iter().filter(|r| r.mode == lbl).collect();
        let p999s: Vec<f64> = sub.iter().map(|r| r.p99_9_ms).collect();
        let ates: Vec<f64> = sub.iter().map(|r| r.online_ate_m).collect();
        let kf_ates: Vec<f64> = sub.iter().filter_map(|r| r.final_kf_ate_m).collect();
        let hashes: BTreeSet<&str> = sub.iter().map(|r| r.trajectory_sha256.as_str()).collect();
        let ate_min = ates.iter().copied().fold(f64::INFINITY, f64::min);
        let ate_max = ates.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        summaries.push(PartAModeSummary {
            mode: lbl.to_string(),
            repeats: sub.len(),
            median_io_decode_ms: median_f64(&sub.iter().map(|r| r.io_decode_ms).collect::<Vec<_>>()),
            median_compute_hz: median_f64(&sub.iter().map(|r| r.compute_hz).collect::<Vec<_>>()),
            median_wall_hz: median_f64(&sub.iter().map(|r| r.wall_hz).collect::<Vec<_>>()),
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
            median_finalize_ms: median_f64(&sub.iter().map(|r| r.finalize_ms).collect::<Vec<_>>()),
            median_miss_20hz_pct: median_f64(
                &sub.iter().map(|r| r.miss_20hz_pct).collect::<Vec<_>>(),
            ),
            median_miss_50hz_pct: median_f64(
                &sub.iter().map(|r| r.miss_50hz_pct).collect::<Vec<_>>(),
            ),
            median_pg_opts: median_u64(&sub.iter().map(|r| r.pg_opts).collect::<Vec<_>>()),
            median_loops: median_u64(&sub.iter().map(|r| r.global_loops).collect::<Vec<_>>()),
            median_coalesced: median_u64(&sub.iter().map(|r| r.coalesced).collect::<Vec<_>>()),
            unique_sha256: hashes.len(),
            bit_exact: hashes.len() == 1,
            online_ate_min_m: ate_min,
            online_ate_median_m: median_f64(&ates),
            online_ate_max_m: ate_max,
            online_ate_spread_m: (ate_max - ate_min).max(0.0),
            final_kf_ate_median_m: (!kf_ates.is_empty()).then(|| median_f64(&kf_ates)),
        });
    }

    Ok(PartASequenceReport {
        sequence: name.to_string(),
        frames: frames_total,
        warmup_io_ms,
        summaries,
        runs,
    })
}

pub(crate) fn run_bench_scheduling(
    datasets: &[PathBuf],
    names: &[String],
    threads: usize,
    part_a_repeats: usize,
    part_b_repeats: usize,
    out_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if datasets.len() != names.len() || datasets.is_empty() {
        return Err("--datasets and --names must be non-empty and have equal length".into());
    }
    let mut part_a = Vec::with_capacity(datasets.len());
    let mut part_b = Vec::with_capacity(datasets.len());

    for (ds, name) in datasets.iter().zip(names.iter()) {
        part_a.push(run_part_a_sequence(ds, name, threads, part_a_repeats)?);
        part_b.push(run_part_b_sequence(ds, name, threads, part_b_repeats)?);
    }

    let report = ControlledSchedulingReport {
        version: "CertiVIO v22.0 Controlled Scheduling Benchmark (Strictly Post-Timer Hashing in All Modes & Drain, Pooled Miss Counts, Cloned Payload Bytes)".to_string(),
        threads,
        part_a_repeats,
        part_b_repeats,
        part_a_closed_loop: part_a,
        part_b_identical_work_replay: part_b,
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}
