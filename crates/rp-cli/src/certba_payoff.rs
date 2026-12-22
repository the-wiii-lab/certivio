//! Practical Robotics Payoff & Degraded-Initialization Local-Minimum Escape Benchmark for
//!
//! Directly tests on identical pre-SBA real-flight states `(PoseGraph, GlobalSparseBa)`:
//!   - Exp 2A (25 core flights): `Pre-SBA Init` vs `Perspective SBA-12` vs `SBA-24 (2x budget)`
//!     vs `CertBA-SE3 (surrogate)` vs `CertBA -> SBA-12` vs `Monotone CertBA-Guided SBA`.
//!   - Exp 2B (8 diverse flights x 3 deterministic tiers = 24 trials + 4 flights x 3 random
//!     seeds = 12 trials): `SBA-24`, `SBA-72` (compute-matched control), `MultiStart-SBA`,
//!     `1-Stage CertBA (no-escape / escape)`, `2-Stage NoEscape` (certification-disabled control),
//!     and `2-Stage CertBA` under BOTH `1.25x` and `1.5x` recovery thresholds.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rp_domain::{FrameInput, Pose3, StampedPose, TimestampNs};
use rp_eval::{associate_by_timestamp, evaluate_trajectory};
use rp_runtime::{ClockMode, GraphConfig, IcpMode, PerceptionGraph};
use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
use rp_vision::{
    CertBaSe3Certifier, FEAT_ALL, GlobalSparseBa, PoseGraph, eval_perspective_huber_cost,
};
use serde::Serialize;

use crate::certba_payoff_degraded::{DegradedRecoveryRow, run_degraded_trials_for_sequence};
use crate::{CliStereoMode, euroc};

#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
struct CleanPayoffRow {
    sequence: String,
    keyframes: usize,
    edges: usize,
    sba_landmarks: usize,
    sba_obs: usize,
    certba_landmarks: usize,
    certba_obs: usize,
    certba_landmark_coverage_pct: f64,
    ate_init_m: f64,
    rpe_init_m: f64,
    huber_init: f64,
    joint_init: f64,
    ate_sba12_m: f64,
    rpe_sba12_m: f64,
    huber_sba12: f64,
    joint_sba12: f64,
    ms_sba12: f64,
    ate_sba24_m: f64,
    huber_sba24: f64,
    joint_sba24: f64,
    ms_sba24: f64,
    ate_certba_m: f64,
    rpe_certba_m: f64,
    huber_certba: f64,
    joint_certba: f64,
    certba_certified: bool,
    certba_gate_kind: String,
    certba_grounded_zero_ok: bool,
    certba_rel_gap: f64,
    certba_surrogate_cost: f64,
    certba_rcg_iters: u32,
    certba_escapes: u32,
    ms_certba: f64,
    ate_certba_sba_m: f64,
    rpe_certba_sba_m: f64,
    huber_certba_sba: f64,
    joint_certba_sba: f64,
    ms_certba_sba_total: f64,
    huber_improved_by_certba_sba: bool,
    joint_improved_by_certba_sba: bool,
    monotone_selected_certba_sba: bool,
    ate_monotone_m: f64,
    joint_monotone: f64,
}

#[derive(Debug, Serialize)]
struct DegradedSummaryCounts {
    trials_count: usize,
    sba24_recovered_125: usize,
    sba24_recovered_150: usize,
    sba72_recovered_125: usize,
    sba72_recovered_150: usize,
    sba_timematched_recovered_125: usize,
    sba_timematched_recovered_150: usize,
    multistart_recovered_125: usize,
    multistart_recovered_150: usize,
    multistart_tm_recovered_125: usize,
    multistart_tm_recovered_150: usize,
    certba_noesc_recovered_125: usize,
    certba_noesc_recovered_150: usize,
    certba_esc_recovered_125: usize,
    certba_esc_recovered_150: usize,
    certba_2stage_optonly_recovered_125: usize,
    certba_2stage_optonly_recovered_150: usize,
    certba_2stage_recovered_125: usize,
    certba_2stage_recovered_150: usize,
    sba24_recovered_125_plus3cm: usize,
    sba24_recovered_150_plus3cm: usize,
    sba72_recovered_125_plus3cm: usize,
    sba72_recovered_150_plus3cm: usize,
    sba_timematched_recovered_125_plus3cm: usize,
    sba_timematched_recovered_150_plus3cm: usize,
    multistart_recovered_125_plus3cm: usize,
    multistart_recovered_150_plus3cm: usize,
    multistart_tm_recovered_125_plus3cm: usize,
    multistart_tm_recovered_150_plus3cm: usize,
    certba_noesc_recovered_125_plus3cm: usize,
    certba_noesc_recovered_150_plus3cm: usize,
    certba_esc_recovered_125_plus3cm: usize,
    certba_esc_recovered_150_plus3cm: usize,
    certba_2stage_optonly_recovered_125_plus3cm: usize,
    certba_2stage_optonly_recovered_150_plus3cm: usize,
    certba_2stage_recovered_125_plus3cm: usize,
    certba_2stage_recovered_150_plus3cm: usize,
    certba_2stage_stage1_certified: usize,
    certba_2stage_stage2_certified: usize,
    paired_overhead_pct_min: f64,
    paired_overhead_pct_median: f64,
    paired_overhead_pct_max: f64,
    paired_overhead_ms_median: f64,
    cert_first_count: usize,
    optonly_first_count: usize,
    cert_first_overhead_pct_median: f64,
    optonly_first_overhead_pct_median: f64,
    paired_negative_diff_count: usize,
    zero_escape_2stage_trials: usize,
    zero_escape_2stage_max_ate_diff_mm: f64,
    zero_escape_2stage_max_pose_diff_mm: f64,
    zero_escape_2stage_max_rot_diff_deg: f64,
    zero_escape_1stage_trials: usize,
    zero_escape_1stage_max_ate_diff_mm: f64,
}

fn median_sorted(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_unstable_by(f64::total_cmp);
    if xs.len() % 2 == 1 {
        xs[xs.len() / 2]
    } else {
        0.5 * (xs[xs.len() / 2 - 1] + xs[xs.len() / 2])
    }
}

fn summarize_degraded(rows: &[DegradedRecoveryRow]) -> DegradedSummaryCounts {
    let pct = |r: &DegradedRecoveryRow| {
        100.0 * (r.certba_2stage_ms - r.certba_2stage_optonly_ms) / r.certba_2stage_ms.max(1e-9)
    };
    let mut ov_pcts: Vec<f64> = rows.iter().map(pct).collect();
    let ov_med = median_sorted(&mut ov_pcts);
    let ov_min = ov_pcts.first().copied().unwrap_or(0.0);
    let ov_max = ov_pcts.last().copied().unwrap_or(0.0);
    let mut ov_ms: Vec<f64> = rows
        .iter()
        .map(|r| r.certba_2stage_ms - r.certba_2stage_optonly_ms)
        .collect();
    let ov_ms_med = median_sorted(&mut ov_ms);
    let mut cf_pcts: Vec<f64> = rows
        .iter()
        .filter(|r| r.pair_order == "cert_first")
        .map(pct)
        .collect();
    let mut of_pcts: Vec<f64> = rows
        .iter()
        .filter(|r| r.pair_order == "optonly_first")
        .map(pct)
        .collect();
    let cf_n = cf_pcts.len();
    let of_n = of_pcts.len();
    let cf_med = median_sorted(&mut cf_pcts);
    let of_med = median_sorted(&mut of_pcts);
    let z2: Vec<&DegradedRecoveryRow> = rows.iter().filter(|r| r.certba_2stage_escapes == 0).collect();
    let z1: Vec<&DegradedRecoveryRow> = rows.iter().filter(|r| r.certba_esc_escapes == 0).collect();
    DegradedSummaryCounts {
        trials_count: rows.len(),
        sba24_recovered_125: rows.iter().filter(|r| r.sba24_recovered_125).count(),
        sba24_recovered_150: rows.iter().filter(|r| r.sba24_recovered_150).count(),
        sba72_recovered_125: rows.iter().filter(|r| r.sba72_recovered_125).count(),
        sba72_recovered_150: rows.iter().filter(|r| r.sba72_recovered_150).count(),
        sba_timematched_recovered_125: rows.iter().filter(|r| r.sba_timematched_recovered_125).count(),
        sba_timematched_recovered_150: rows.iter().filter(|r| r.sba_timematched_recovered_150).count(),
        multistart_recovered_125: rows.iter().filter(|r| r.multistart_recovered_125).count(),
        multistart_recovered_150: rows.iter().filter(|r| r.multistart_recovered_150).count(),
        multistart_tm_recovered_125: rows.iter().filter(|r| r.multistart_tm_recovered_125).count(),
        multistart_tm_recovered_150: rows.iter().filter(|r| r.multistart_tm_recovered_150).count(),
        certba_noesc_recovered_125: rows.iter().filter(|r| r.certba_noesc_recovered_125).count(),
        certba_noesc_recovered_150: rows.iter().filter(|r| r.certba_noesc_recovered_150).count(),
        certba_esc_recovered_125: rows.iter().filter(|r| r.certba_esc_recovered_125).count(),
        certba_esc_recovered_150: rows.iter().filter(|r| r.certba_esc_recovered_150).count(),
        certba_2stage_optonly_recovered_125: rows.iter().filter(|r| r.certba_2stage_optonly_recovered_125).count(),
        certba_2stage_optonly_recovered_150: rows.iter().filter(|r| r.certba_2stage_optonly_recovered_150).count(),
        certba_2stage_recovered_125: rows.iter().filter(|r| r.certba_2stage_recovered_125).count(),
        certba_2stage_recovered_150: rows.iter().filter(|r| r.certba_2stage_recovered_150).count(),
        sba24_recovered_125_plus3cm: rows.iter().filter(|r| r.sba24_recovered_125_plus3cm).count(),
        sba24_recovered_150_plus3cm: rows.iter().filter(|r| r.sba24_recovered_150_plus3cm).count(),
        sba72_recovered_125_plus3cm: rows.iter().filter(|r| r.sba72_recovered_125_plus3cm).count(),
        sba72_recovered_150_plus3cm: rows.iter().filter(|r| r.sba72_recovered_150_plus3cm).count(),
        sba_timematched_recovered_125_plus3cm: rows.iter().filter(|r| r.sba_timematched_recovered_125_plus3cm).count(),
        sba_timematched_recovered_150_plus3cm: rows.iter().filter(|r| r.sba_timematched_recovered_150_plus3cm).count(),
        multistart_recovered_125_plus3cm: rows.iter().filter(|r| r.multistart_recovered_125_plus3cm).count(),
        multistart_recovered_150_plus3cm: rows.iter().filter(|r| r.multistart_recovered_150_plus3cm).count(),
        multistart_tm_recovered_125_plus3cm: rows.iter().filter(|r| r.multistart_tm_recovered_125_plus3cm).count(),
        multistart_tm_recovered_150_plus3cm: rows.iter().filter(|r| r.multistart_tm_recovered_150_plus3cm).count(),
        certba_noesc_recovered_125_plus3cm: rows.iter().filter(|r| r.certba_noesc_recovered_125_plus3cm).count(),
        certba_noesc_recovered_150_plus3cm: rows.iter().filter(|r| r.certba_noesc_recovered_150_plus3cm).count(),
        certba_esc_recovered_125_plus3cm: rows.iter().filter(|r| r.certba_esc_recovered_125_plus3cm).count(),
        certba_esc_recovered_150_plus3cm: rows.iter().filter(|r| r.certba_esc_recovered_150_plus3cm).count(),
        certba_2stage_optonly_recovered_125_plus3cm: rows.iter().filter(|r| r.certba_2stage_optonly_recovered_125_plus3cm).count(),
        certba_2stage_optonly_recovered_150_plus3cm: rows.iter().filter(|r| r.certba_2stage_optonly_recovered_150_plus3cm).count(),
        certba_2stage_recovered_125_plus3cm: rows.iter().filter(|r| r.certba_2stage_recovered_125_plus3cm).count(),
        certba_2stage_recovered_150_plus3cm: rows.iter().filter(|r| r.certba_2stage_recovered_150_plus3cm).count(),
        certba_2stage_stage1_certified: rows.iter().filter(|r| r.certba_2stage_coarse_certified).count(),
        certba_2stage_stage2_certified: rows.iter().filter(|r| r.certba_2stage_certified).count(),
        paired_overhead_pct_min: ov_min,
        paired_overhead_pct_median: ov_med,
        paired_overhead_pct_max: ov_max,
        paired_overhead_ms_median: ov_ms_med,
        cert_first_count: cf_n,
        optonly_first_count: of_n,
        cert_first_overhead_pct_median: cf_med,
        optonly_first_overhead_pct_median: of_med,
        paired_negative_diff_count: rows.iter().filter(|r| r.certba_2stage_ms < r.certba_2stage_optonly_ms).count(),
        zero_escape_2stage_trials: z2.len(),
        zero_escape_2stage_max_ate_diff_mm: z2.iter().map(|r| r.zero_escape_2stage_ate_diff_mm).fold(0.0_f64, f64::max),
        zero_escape_2stage_max_pose_diff_mm: z2.iter().map(|r| r.zero_escape_2stage_max_pose_diff_mm).fold(0.0_f64, f64::max),
        zero_escape_2stage_max_rot_diff_deg: z2.iter().map(|r| r.zero_escape_2stage_max_rot_diff_deg).fold(0.0_f64, f64::max),
        zero_escape_1stage_trials: z1.len(),
        zero_escape_1stage_max_ate_diff_mm: z1.iter().map(|r| r.zero_escape_1stage_ate_diff_mm).fold(0.0_f64, f64::max),
    }
}

#[derive(Debug, Serialize)]
struct CertbaPayoffReport {
    version: String,
    frozen_binary_sha256: String,
    clean_flights_count: usize,
    clean_certba_sba_huber_wins: usize,
    clean_certba_sba_joint_wins: usize,
    clean_certba_sba_ate_wins_vs_sba12: usize,
    clean_monotone_selected_count: usize,
    clean_monotone_mean_ate_m: f64,
    clean_sba12_mean_ate_m: f64,
    clean_sba24_mean_ate_m: f64,
    clean_certba_sba_mean_ate_m: f64,
    degraded_sinusoidal_summary: DegradedSummaryCounts,
    degraded_random_summary: DegradedSummaryCounts,
    clean_rows: Vec<CleanPayoffRow>,
    degraded_rows: Vec<DegradedRecoveryRow>,
    degraded_random_rows: Vec<DegradedRecoveryRow>,
}

pub(crate) fn eval_pg_ate_rpe(
    pg: &PoseGraph,
    t_b_r0: Pose3,
    kf_ts: &[TimestampNs],
    gt_all: &[StampedPose],
) -> (f64, f64) {
    let tb_inv = t_b_r0.inverse();
    let n = pg.node_count().min(kf_ts.len());
    let mut est = Vec::with_capacity(n);
    for (i, &ts) in kf_ts.iter().enumerate().take(n) {
        if let Some(p_wc) = pg.node_pose(i) {
            let p_wb = t_b_r0.compose(&p_wc).compose(&tb_inv);
            est.push(StampedPose {
                timestamp: ts,
                frame_id: rp_domain::FrameId::new(i as u64),
                pose: p_wb,
            });
        }
    }
    let pairs = associate_by_timestamp(&est, gt_all, 25_000_000);
    if pairs.len() < 3 {
        return (f64::NAN, f64::NAN);
    }
    evaluate_trajectory(&pairs, 1).map_or((f64::NAN, f64::NAN), |r| {
        (
            r.ate_se3.rmse_m,
            r.rpe_1s.as_ref().map_or(f64::NAN, |x| x.trans_rmse_m),
        )
    })
}

pub(crate) fn apply_poses_to_pg(pg: &mut PoseGraph, poses: &[Pose3]) {
    let n = pg.node_count().min(poses.len());
    for (i, &p) in poses.iter().enumerate().take(n).skip(1) {
        pg.set_node_pose(i, p);
    }
}

pub(crate) fn reset_sba_world_landmarks(sba: &mut GlobalSparseBa, pg: &PoseGraph) {
    sba.reinit_world_landmarks_from_poses(pg);
}

pub(crate) fn run_bench_certba_payoff(
    datasets: &[PathBuf],
    names: &[String],
    degraded_names: &[String],
    threads: usize,
    binary_sha256: &str,
    out_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if datasets.len() != names.len() {
        return Err("--datasets and --names must have identical length".into());
    }
    let mut cert_ba = CertBaSe3Certifier::new();
    let mut ldlt = SparseRealSe3Ldlt::new();
    let mut clean_rows = Vec::with_capacity(datasets.len());
    let mut degraded_rows = Vec::new();
    let mut degraded_random_rows = Vec::new();

    for (ds_path, seq_name) in datasets.iter().zip(names.iter()) {
        let mut stream = euroc::EurocStreamReader::open(ds_path, 0, None, true, true)?;
        stream.enable_prefetch(threads);
        let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
        cfg.intrinsics = stream.intrinsics();
        cfg.worker_threads = threads;
        cfg.icp_mode = IcpMode::PointToPlane;
        cfg.stereo_tracker.mode = CliStereoMode::CertiVioLoop.to_pipeline_mode();
        cfg.stereo_tracker.feature_flags = FEAT_ALL;
        cfg.stereo_calib = stream.stereo_calib();

        let mut graph = PerceptionGraph::build(cfg)?;
        graph.start()?;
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
            let _ = graph.tick_stereo(&input, frame.right_gray_pixels)?;
        }
        graph.drain_to_pre_sba()?;
        let Some((pg_pre, sba_pre, intr, baseline_m, t_b_r0, kf_ts)) = graph.clone_pre_sba_state()
        else {
            continue;
        };
        let gt_all = stream.ground_truth();
        let n_kfs = pg_pre.node_count();
        let n_edges = pg_pre.edge_count();
        let sba_lms = sba_pre.landmark_count();
        let sba_obs = sba_pre.obs_count();

        // 0. Pre-SBA Init
        let (ate_init, rpe_init) = eval_pg_ate_rpe(&pg_pre, t_b_r0, &kf_ts, gt_all);
        let (huber_init, joint_init) =
            eval_perspective_huber_cost(&pg_pre, &sba_pre, intr, baseline_m);

        // 1. Perspective SBA-12
        let mut pg_sba12 = pg_pre.clone();
        let mut sba_12 = sba_pre.clone();
        let t0 = Instant::now();
        let _ = sba_12.optimize_pose_graph(&mut pg_sba12, intr, baseline_m, 12);
        let ms_sba12 = t0.elapsed().as_secs_f64() * 1000.0;
        let (ate_sba12, rpe_sba12) = eval_pg_ate_rpe(&pg_sba12, t_b_r0, &kf_ts, gt_all);
        let (huber_sba12, joint_sba12) =
            eval_perspective_huber_cost(&pg_sba12, &sba_12, intr, baseline_m);

        // 2. Perspective SBA-24
        let mut pg_sba24 = pg_pre.clone();
        let mut sba_24 = sba_pre.clone();
        let t1 = Instant::now();
        let _ = sba_24.optimize_pose_graph(&mut pg_sba24, intr, baseline_m, 24);
        let ms_sba24 = t1.elapsed().as_secs_f64() * 1000.0;
        let (ate_sba24, _) = eval_pg_ate_rpe(&pg_sba24, t_b_r0, &kf_ts, gt_all);
        let (huber_sba24, joint_sba24) =
            eval_perspective_huber_cost(&pg_sba24, &sba_24, intr, baseline_m);

        // 3. CertBA-SE3
        let mut pg_cb_in = pg_pre.clone();
        let t2 = Instant::now();
        let cert = cert_ba.certify_and_polish_stereo_ba_opts(
            &mut pg_cb_in,
            &sba_pre,
            intr,
            baseline_m,
            &mut ldlt,
            3,
            true,
            false,
            false,
        );
        let ms_certba = t2.elapsed().as_secs_f64() * 1000.0;
        let cb_poses = cert_ba.certified_poses();
        let mut pg_cb = pg_pre.clone();
        apply_poses_to_pg(&mut pg_cb, &cb_poses);
        let (ate_certba, rpe_certba) = eval_pg_ate_rpe(&pg_cb, t_b_r0, &kf_ts, gt_all);
        let (huber_certba, joint_certba) =
            eval_perspective_huber_cost(&pg_cb, &sba_pre, intr, baseline_m);

        // 4. CertBA -> Perspective SBA-12
        let mut pg_cb_sba = pg_cb.clone();
        let mut sba_cb = sba_pre.clone();
        reset_sba_world_landmarks(&mut sba_cb, &pg_cb_sba);
        let t3 = Instant::now();
        let _ = sba_cb.optimize_pose_graph(&mut pg_cb_sba, intr, baseline_m, 12);
        let ms_polish = t3.elapsed().as_secs_f64() * 1000.0;
        let ms_certba_sba_total = ms_certba + ms_polish;
        let (ate_cb_sba, rpe_cb_sba) = eval_pg_ate_rpe(&pg_cb_sba, t_b_r0, &kf_ts, gt_all);
        let (huber_cb_sba, joint_cb_sba) =
            eval_perspective_huber_cost(&pg_cb_sba, &sba_cb, intr, baseline_m);

        let huber_improved = huber_cb_sba + 1e-6 < huber_sba12;
        let joint_improved = joint_cb_sba + 1e-6 < joint_sba12;
        let mono_sel = cert.certified_global_optimal && joint_improved;
        let ate_mono = if mono_sel { ate_cb_sba } else { ate_sba12 };
        let joint_mono = if mono_sel { joint_cb_sba } else { joint_sba12 };
        let lm_cov = if sba_lms > 0 {
            100.0 * (cert.landmarks_eliminated as f64) / (sba_lms as f64)
        } else {
            0.0
        };

        let _ = writeln!(
            std::io::stderr(),
            "[PAYOFF-2A] {seq_name:<18} SBA12={ate_sba12:.4}m SBA24={ate_sba24:.4}m CertBA={ate_certba:.4}m CB->SBA={ate_cb_sba:.4}m | joint: {joint_sba12:.0}->{joint_cb_sba:.0} (wb={mono_sel}) cert={} gate={} gap={:.2e}",
            cert.certified_global_optimal,
            cert.cert_gate_kind.as_str(),
            if cert.relative_gap.is_finite() {
                cert.relative_gap
            } else {
                9.99
            }
        );

        clean_rows.push(CleanPayoffRow {
            sequence: seq_name.clone(),
            keyframes: n_kfs,
            edges: n_edges,
            sba_landmarks: sba_lms,
            sba_obs,
            certba_landmarks: cert.landmarks_eliminated,
            certba_obs: cert.stereo_obs_used,
            certba_landmark_coverage_pct: lm_cov,
            ate_init_m: ate_init,
            rpe_init_m: rpe_init,
            huber_init,
            joint_init,
            ate_sba12_m: ate_sba12,
            rpe_sba12_m: rpe_sba12,
            huber_sba12,
            joint_sba12,
            ms_sba12,
            ate_sba24_m: ate_sba24,
            huber_sba24,
            joint_sba24,
            ms_sba24,
            ate_certba_m: ate_certba,
            rpe_certba_m: rpe_certba,
            huber_certba,
            joint_certba,
            certba_certified: cert.certified_global_optimal,
            certba_gate_kind: cert.cert_gate_kind.as_str().to_string(),
            certba_grounded_zero_ok: cert.grounded_zero_shift_ok,
            certba_rel_gap: if cert.relative_gap.is_finite() {
                cert.relative_gap
            } else {
                1.0e300
            },
            certba_surrogate_cost: cert.primal_cost,
            certba_rcg_iters: cert.rcg_iters,
            certba_escapes: cert.saddle_escapes,
            ms_certba,
            ate_certba_sba_m: ate_cb_sba,
            rpe_certba_sba_m: rpe_cb_sba,
            huber_certba_sba: huber_cb_sba,
            joint_certba_sba: joint_cb_sba,
            ms_certba_sba_total,
            huber_improved_by_certba_sba: huber_improved,
            joint_improved_by_certba_sba: joint_improved,
            monotone_selected_certba_sba: mono_sel,
            ate_monotone_m: ate_mono,
            joint_monotone: joint_mono,
        });

        if degraded_names.iter().any(|d| d == seq_name) {
            run_degraded_trials_for_sequence(
                seq_name,
                ate_sba12,
                &pg_pre,
                &sba_pre,
                intr,
                baseline_m,
                t_b_r0,
                &kf_ts,
                gt_all,
                &mut cert_ba,
                &mut ldlt,
                &mut degraded_rows,
                &mut degraded_random_rows,
            );
        }
    }

    let n_clean = clean_rows.len().max(1) as f64;
    let report = CertbaPayoffReport {
        version: "CertiVIO v28.0 Practical Robotics Payoff & Basin-Recovery Benchmark (Strict 1.25x/1.50x + 3cm Sensitivity, Counterbalanced Order-Stratified AB/BA CertBA vs OptOnly, Bit-Identical 0.000mm Zero-Escape Parity, Per-Trial Time-Matched SBA & MultiStart)".to_string(),
        frozen_binary_sha256: binary_sha256.to_string(),
        clean_flights_count: clean_rows.len(),
        clean_certba_sba_huber_wins: clean_rows
            .iter()
            .filter(|r| r.huber_improved_by_certba_sba)
            .count(),
        clean_certba_sba_joint_wins: clean_rows
            .iter()
            .filter(|r| r.joint_improved_by_certba_sba)
            .count(),
        clean_certba_sba_ate_wins_vs_sba12: clean_rows
            .iter()
            .filter(|r| r.ate_certba_sba_m + 1e-6 < r.ate_sba12_m)
            .count(),
        clean_monotone_selected_count: clean_rows
            .iter()
            .filter(|r| r.monotone_selected_certba_sba)
            .count(),
        clean_monotone_mean_ate_m: clean_rows.iter().map(|r| r.ate_monotone_m).sum::<f64>()
            / n_clean,
        clean_sba12_mean_ate_m: clean_rows.iter().map(|r| r.ate_sba12_m).sum::<f64>() / n_clean,
        clean_sba24_mean_ate_m: clean_rows.iter().map(|r| r.ate_sba24_m).sum::<f64>() / n_clean,
        clean_certba_sba_mean_ate_m: clean_rows.iter().map(|r| r.ate_certba_sba_m).sum::<f64>()
            / n_clean,
        degraded_sinusoidal_summary: summarize_degraded(&degraded_rows),
        degraded_random_summary: summarize_degraded(&degraded_random_rows),
        clean_rows,
        degraded_rows,
        degraded_random_rows,
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}
