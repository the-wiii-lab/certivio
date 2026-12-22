mod cert_audit;
mod cert_audit_asm;
mod cert_audit_kkt;
mod cert_audit_ldlt;
#[cfg(test)]
mod cert_audit_edge_tests;
#[cfg(test)]
mod cert_audit_tests;
mod cert_bench;
mod cert_bench_syn;
mod certba_payoff;
mod certba_payoff_degraded;
mod euroc;
mod euroc_calib;
mod eval_tum;
mod neuro_stress;
mod neuro_vpr;
mod neuro_vpr_audit;
mod replay_bench;
mod run_euroc;
mod sched_bench;
mod sched_bench_replay;

#[cfg(feature = "zero-alloc-audit")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use rp_eval::{CrlbCalibrationMetrics, EllipsoidEvalMetrics, TrajectoryReport};
use rp_replay::{ReplayReader, export_rplog_to_mcap};
use rp_runtime::{IcpMode, StereoPipelineMode, static_dag_dot};
use serde::Serialize;

use crate::replay_bench::{run_bench, run_profile_stages, run_replay};
use crate::run_euroc::{RunEurocFlags, RunEurocOpts, run_ablation_euroc, run_euroc};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliIcpMode {
    PointToPoint,
    PointToPlane,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(crate) enum CliStereoMode {
    Kabsch,
    KltPnp,
    LocalMapBa,
    LocalMapBaGyro,
    TightViBa,
    CertiVioLoop,
}

impl CliStereoMode {
    pub(crate) const fn to_pipeline_mode(self) -> StereoPipelineMode {
        match self {
            Self::Kabsch => StereoPipelineMode::FrameToFrameKabsch,
            Self::KltPnp => StereoPipelineMode::PyramidalKltPnp,
            Self::LocalMapBa => StereoPipelineMode::LocalMapBa,
            Self::LocalMapBaGyro => StereoPipelineMode::LocalMapBaGyro,
            Self::TightViBa => StereoPipelineMode::TightViSchurBa,
            Self::CertiVioLoop => StereoPipelineMode::CertiVioGlobalLoop,
        }
    }

    pub(crate) const fn to_wire_id(self) -> u8 {
        match self {
            Self::Kabsch => 1,
            Self::KltPnp => 2,
            Self::LocalMapBa => 3,
            Self::LocalMapBaGyro => 4,
            Self::TightViBa => 5,
            Self::CertiVioLoop => 6,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Kabsch => "A1-stereo-klt-kabsch",
            Self::KltPnp => "A2-pyr-klt-stereo-pnp",
            Self::LocalMapBa => "A3-local-map-schur-ba",
            Self::LocalMapBaGyro => "A4-local-map-ba-gyro-vio",
            Self::TightViBa => "A5-se23-vi-schur-ba",
            Self::CertiVioLoop => "A6-certivio-global-loop",
        }
    }
}

pub(crate) const fn wire_id_to_stereo_mode(id: u8) -> StereoPipelineMode {
    match id {
        1 => StereoPipelineMode::FrameToFrameKabsch,
        2 => StereoPipelineMode::PyramidalKltPnp,
        3 => StereoPipelineMode::LocalMapBa,
        5 => StereoPipelineMode::TightViSchurBa,
        6 => StereoPipelineMode::CertiVioGlobalLoop,
        _ => StereoPipelineMode::LocalMapBaGyro,
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "robopercept",
    version,
    about = "Deterministic Robot Perception Pipeline (Stereo VIO / Schur Local BA / AprilTag / 3D ICP) with Bit-Exact Time-Travel Replay"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    GenerateEuroc {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 60)]
        frames: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = false)]
        with_apriltag: bool,
    },
    RunEuroc {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        log: Option<PathBuf>,
        #[arg(long)]
        report: Option<PathBuf>,
        #[arg(long)]
        jsonl: Option<PathBuf>,
        #[arg(long)]
        rrd: Option<PathBuf>,
        #[arg(long)]
        aligned_trace: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        apriltag: bool,
        #[arg(long, default_value_t = false)]
        stereo: bool,
        #[arg(long, value_enum, default_value_t = CliStereoMode::LocalMapBaGyro)]
        stereo_mode: CliStereoMode,
        #[arg(long, value_enum, default_value_t = CliIcpMode::PointToPoint)]
        icp_mode: CliIcpMode,
        #[arg(long, default_value_t = false)]
        oracle_mono_scale: bool,
        #[arg(long, default_value_t = 0)]
        start_frame: usize,
        #[arg(long, default_value_t = 0.0)]
        start_time_offset_s: f64,
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = false)]
        assert_zero_alloc: bool,
        #[arg(long, default_value_t = false)]
        sync_backend: bool,
        #[arg(long, default_value_t = false)]
        async_os_pg: bool,
        #[arg(long, default_value_t = false)]
        no_cam1_bridge: bool,
        #[arg(long, default_value_t = false)]
        disable_so3_epipolar: bool,
        #[arg(long, default_value_t = false)]
        disable_lie_blur: bool,
        #[arg(long, default_value_t = false)]
        disable_live_neuro: bool,
        #[arg(long)]
        export_cert_bundle: Option<PathBuf>,
    },
    AblationEuroc {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 21)]
        start_frame: usize,
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = false)]
        assert_zero_alloc: bool,
    },
    Replay {
        #[arg(long)]
        log: PathBuf,
        #[arg(long)]
        seek_frame: Option<u64>,
        #[arg(long)]
        rrd: Option<PathBuf>,
        #[arg(long, default_value_t = true)]
        verify_bit_exact: bool,
    },
    ExportMcap {
        #[arg(long)]
        log: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    DagDot,
    Bench {
        #[arg(long, default_value_t = 120)]
        frames: usize,
        #[arg(long, default_value_t = 7)]
        runs: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    ProfileStages {
        #[arg(long, default_value_t = 60)]
        frames: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    TrainNeuroVpr {
        #[arg(long, num_args = 1..)]
        datasets: Vec<PathBuf>,
        #[arg(long)]
        weights_out: PathBuf,
        #[arg(long)]
        report_out: PathBuf,
    },
    AuditNeuroVpr {
        #[arg(long, num_args = 1..)]
        datasets: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        names: Vec<String>,
        #[arg(long)]
        report_out: PathBuf,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    EvalTum {
        #[arg(long)]
        est: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
    },
    VerifyCert {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        report_out: Option<PathBuf>,
    },
    ExportSyntheticCertSuite {
        #[arg(long)]
        out_dir: PathBuf,
    },
    BenchCertifiers {
        #[arg(long, num_args = 1..)]
        bundles: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    BenchCertbaPayoff {
        #[arg(long, num_args = 1..)]
        datasets: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        names: Vec<String>,
        #[arg(long, num_args = 0..)]
        degraded_names: Vec<String>,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value = "")]
        binary_sha256: String,
        #[arg(long)]
        out: PathBuf,
    },
    BenchScheduling {
        #[arg(long, num_args = 1..)]
        datasets: Vec<PathBuf>,
        #[arg(long, num_args = 1..)]
        names: Vec<String>,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 3)]
        part_a_repeats: usize,
        #[arg(long, default_value_t = 5)]
        part_b_repeats: usize,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct RunSummary {
    pub(crate) mode: String,
    pub(crate) frames_processed: usize,
    pub(crate) cam1_bridge_frames: u64,
    pub(crate) compute_elapsed_ms: f64,
    pub(crate) compute_hz: f64,
    pub(crate) io_decode_elapsed_ms: f64,
    pub(crate) wall_elapsed_ms: f64,
    pub(crate) wall_hz: f64,
    pub(crate) p50_compute_ms: f64,
    pub(crate) p95_compute_ms: f64,
    pub(crate) p99_compute_ms: f64,
    pub(crate) p99_9_compute_ms: f64,
    pub(crate) max_compute_ms: f64,
    pub(crate) finalize_elapsed_ms: f64,
    pub(crate) deadline_miss_20hz_pct: f64,
    pub(crate) deadline_miss_50hz_pct: f64,
    pub(crate) static_arena_mb: f64,
    pub(crate) dhat_graph_live_bytes: Option<u64>,
    pub(crate) dhat_graph_peak_bytes: Option<u64>,
    world_map_landmarks: usize,
    world_map_anchor_locks: u64,
    world_map_reobs_inliers: u64,
    vi_initialized: bool,
    vi_gravity_w: [f64; 3],
    vi_gyro_bias: [f64; 3],
    vi_accel_bias: [f64; 3],
    degeneracy_frames: u64,
    pub(crate) global_loop_closures: u64,
    brief_loop_funnel: [u64; 8],
    direct_photo_loops: u64,
    direct_photo_funnel: [u64; 5],
    submap_icp_funnel: [u64; 6],
    submap_icp_best: [f64; 6],
    pg_revisit_angles: [usize; 4],
    pg_start_end_revisits: [usize; 4],
    pg_long_loop_spans: Vec<[usize; 2]>,
    pcm_loops_accepted: u64,
    pcm_loops_rejected: u64,
    pcm_clique_size: usize,
    certified_frame_pct: f64,
    mean_crlb_pos_mm: f64,
    p50_crlb_pos_mm: f64,
    p90_crlb_pos_mm: f64,
    crlb_calibration: Option<CrlbCalibrationMetrics>,
    conformal_mean_gamma: f64,
    conformal_self_sup_cov_pct: f64,
    conformal_p50_mm: f64,
    conformal_p90_mm: f64,
    conformal_calibration: Option<CrlbCalibrationMetrics>,
    cert_bound_mean_mm: f64,
    cert_bound_p50_mm: f64,
    cert_bound_p90_mm: f64,
    cert_bound_blackout_steps: u64,
    cert_bound_aci_mean_kappa: f64,
    cert_bound_aci_self_sup_cov_pct: f64,
    cert_bound_calibration: Option<CrlbCalibrationMetrics>,
    cert_bound_ellipsoid: Option<EllipsoidEvalMetrics>,
    neko_dual_certified: bool,
    neko_dual_lambda_min_perp: f64,
    neko_dual_gap_bound: f64,
    neko_dual_rel_gap: f64,
    neko_dual_kkt_residual: f64,
    neko_dual_ritz_residual: f64,
    neko_dual_primal_cost: f64,
    neko_dual_rcg_iters: u32,
    neko_dual_saddle_escapes: u32,
    cert_viba_certified: bool,
    cert_viba_covis_edges: usize,
    cert_viba_active_landmarks: usize,
    cert_viba_gnc_inliers: usize,
    cert_viba_gnc_outliers: usize,
    cert_viba_lambda_min_perp: f64,
    cert_viba_gap_bound: f64,
    cert_viba_ritz_residual: f64,
    cert_viba_ldlt_pivots: usize,
    cert_viba_ldlt_nnz_l: usize,
    cert_viba_ldlt_min_pivot: f64,
    cert_viba_ldlt_shift_eps: f64,
    cert_viba_grounded_zero_shift_ok: bool,
    cert_viba_rcg_iters: u32,
    cert_se3_certified: bool,
    cert_se3_has_gravity: bool,
    cert_se3_ldlt_dim: usize,
    cert_se3_ldlt_pivots: usize,
    cert_se3_ldlt_nnz_l: usize,
    cert_se3_ldlt_min_pivot: f64,
    cert_se3_ldlt_shift_eps: f64,
    cert_se3_grounded_zero_shift_ok: bool,
    cert_se3_gap_bound: f64,
    cert_se3_kkt_residual: f64,
    cert_se3_rcg_iters: u32,
    cert_se3_saddle_escapes: u32,
    cert_ba_se3_certified: bool,
    cert_ba_se3_gate_kind: String,
    cert_ba_se3_landmarks_eliminated: usize,
    cert_ba_se3_stereo_obs: usize,
    cert_ba_se3_covis_pairs: usize,
    cert_ba_se3_dropped_lms_pair_cap: usize,
    cert_ba_se3_ldlt_pivots: usize,
    cert_ba_se3_ldlt_nnz_l: usize,
    cert_ba_se3_ldlt_shift_eps: f64,
    cert_ba_se3_grounded_zero_shift_ok: bool,
    cert_ba_se3_grounded_mu_lb: f64,
    cert_ba_se3_primal_cost: f64,
    cert_ba_se3_gap_bound: f64,
    cert_ba_se3_relative_gap: f64,
    cert_ba_se3_kkt_residual: f64,
    cert_ba_se3_free_grad_frob: f64,
    cert_ba_se3_rump_alpha: f64,
    cert_ba_se3_schur_assembly_err: f64,
    cert_ba_se3_mat_assembly_err: f64,
    cert_ba_se3_delta_feas: f64,
    cert_ba_se3_delta_h: f64,
    cert_ba_se3_gap_iso_bound: f64,
    cert_ba_se3_writeback_applied: bool,
    cert_ba_se3_writeback_max_delta_mm: f64,
    cert_ba_se3_huber_cost_before: f64,
    cert_ba_se3_huber_cost_after: f64,
    cert_ba_se3_ate_se3_rmse_m: Option<f64>,
    neuro_inferences: u64,
    neuro_proposals: u64,
    neuro_accepted: u64,
    neuro_rejected_kinematic: u64,
    neuro_rejected_epipolar: u64,
    neuro_rejected_pcm_dual: u64,
    neuro_live_loop_proposed: u64,
    neuro_live_loop_accepted: u64,
    neuro_live_loop_rejected_geo: u64,
    neuro_live_loop_rejected_pcm: u64,
    neuro_live_frame_alerts: u64,
    neuro_live_gt_tp_acc: u64,
    neuro_live_gt_fp_acc: u64,
    neuro_live_gt_tp_rej: u64,
    neuro_live_gt_fp_rej: u64,
    neuro_live_gt_grey: u64,
    neuro_live_gt_unmatched: u64,
    tail_breakdown: Vec<(String, usize, f64, f64)>,
    pub(crate) neko_slice_quanta: u64,
    pub(crate) neko_slice_kfs: u64,
    pub(crate) neko_slice_coalesced: u64,
    pub(crate) neko_slice_max_queue: u8,
    neko_atlas_splits: u32,
    neko_atlas_merges: u32,
    self_occlusion_masked_cells: usize,
    self_occlusion_purged_landmarks: u64,
    mono_triang_seeded: u64,
    mono_triang_promoted: u64,
    stereo_epipolar_dy_px: isize,
    stereo_epipolar_so3_active: bool,
    stereo_epipolar_so3_theta_mrad: [f64; 3],
    stereo_epipolar_so3_updates: u64,
    stereo_epipolar_so3_active_frames: u64,
    blur_klt_active_frames: u64,
    blur_klt_rescued_tracks: u64,
    global_sba_landmarks: usize,
    global_sba_obs: usize,
    pub(crate) pose_graph_optimizations: u64,
    pub(crate) global_kf_count: usize,
    pub(crate) global_kf_ate_se3_rmse_m: Option<f64>,
    pub(crate) total_apriltags_detected: u64,
    pub(crate) hot_path_alloc_blocks: Option<u64>,
    pub(crate) hot_path_alloc_bytes: Option<u64>,
    pub(crate) trajectory_sha256: String,
    pub(crate) evaluation: Option<TrajectoryReport>,
}

#[derive(Debug, Serialize)]
pub(crate) struct AlignedTraceExport {
    mode: String,
    scale: f64,
    timestamps_ns: Vec<u64>,
    est_aligned_m: Vec<[f64; 3]>,
    gt_positions_m: Vec<[f64; 3]>,
    per_frame_ate_m: Vec<f64>,
    est_raw_timestamps_ns: Vec<u64>,
    est_raw_positions_m: Vec<[f64; 3]>,
    est_raw_quats_xyzw: Vec<[f64; 4]>,
}

impl AlignedTraceExport {
    pub(crate) fn from_aligned_and_raw(
        mode: String,
        aligned: &rp_eval::AlignedTrajectories,
        raw: &[rp_domain::StampedPose],
    ) -> Self {
        let mut est_raw_timestamps_ns = Vec::with_capacity(raw.len());
        let mut est_raw_positions_m = Vec::with_capacity(raw.len());
        let mut est_raw_quats_xyzw = Vec::with_capacity(raw.len());
        for sp in raw {
            let t = sp.pose.translation();
            let q = nalgebra::UnitQuaternion::from_matrix(&sp.pose.rotation_matrix());
            est_raw_timestamps_ns.push(sp.timestamp.raw());
            est_raw_positions_m.push([t.x, t.y, t.z]);
            est_raw_quats_xyzw.push([q.i, q.j, q.k, q.w]);
        }
        Self {
            mode,
            scale: aligned.scale,
            timestamps_ns: aligned.timestamps_ns.clone(),
            est_aligned_m: aligned.est_aligned_m.clone(),
            gt_positions_m: aligned.gt_positions_m.clone(),
            per_frame_ate_m: aligned.per_frame_ate_m.clone(),
            est_raw_timestamps_ns,
            est_raw_positions_m,
            est_raw_quats_xyzw,
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct AblationReport {
    dataset: String,
    start_frame: usize,
    runs: Vec<RunSummary>,
}

#[derive(Debug, Serialize)]
pub(crate) struct BenchSummary {
    frames_per_run: usize,
    run_count: usize,
    median_hz: f64,
    min_hz: f64,
    max_hz: f64,
    median_frame_ms: f64,
    p95_frame_ms: f64,
    p99_frame_ms: f64,
    total_keypoints_processed: u64,
    total_icp_inliers: u64,
    error_count: u64,
    trajectory_sha256: String,
    runs_hz: Vec<f64>,
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    if let Err(err) = dispatch(cli) {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "error: {err}");
        std::process::exit(1);
    }
}

fn dispatch(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Command::GenerateEuroc {
            out,
            frames,
            seed,
            with_apriltag,
        } => {
            euroc::generate_synthetic_euroc(&out, frames, seed, with_apriltag)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "generated synthetic EuRoC dataset at {} ({frames} frames, seed={seed}, apriltag={with_apriltag})",
                out.display()
            )?;
        }
        Command::RunEuroc {
            dataset,
            log,
            report,
            jsonl,
            rrd,
            aligned_trace,
            apriltag,
            stereo,
            stereo_mode,
            icp_mode,
            oracle_mono_scale,
            start_frame,
            start_time_offset_s,
            max_frames,
            threads,
            assert_zero_alloc,
            sync_backend,
            async_os_pg,
            no_cam1_bridge,
            disable_so3_epipolar,
            disable_lie_blur,
            disable_live_neuro,
            export_cert_bundle,
        } => {
            let mode = match icp_mode {
                CliIcpMode::PointToPoint => IcpMode::PointToPoint,
                CliIcpMode::PointToPlane => IcpMode::PointToPlane,
            };
            let mut flag_bits = 0_u8;
            if apriltag {
                flag_bits |= RunEurocFlags::APRILTAG;
            }
            if stereo {
                flag_bits |= RunEurocFlags::STEREO;
            }
            if oracle_mono_scale {
                flag_bits |= RunEurocFlags::ORACLE_MONO_SCALE;
            }
            if assert_zero_alloc {
                flag_bits |= RunEurocFlags::ASSERT_ZERO_ALLOC;
            }
            if sync_backend {
                flag_bits |= RunEurocFlags::SYNC_BACKEND;
            }
            if disable_so3_epipolar {
                flag_bits |= RunEurocFlags::DISABLE_SO3_EPIPOLAR;
            }
            if disable_lie_blur {
                flag_bits |= RunEurocFlags::DISABLE_LIE_BLUR;
            }
            if disable_live_neuro {
                flag_bits |= RunEurocFlags::DISABLE_LIVE_NEURO;
            }
            let summary = run_euroc(&RunEurocOpts {
                dataset_dir: &dataset,
                log_path: log.as_deref(),
                jsonl_path: jsonl.as_deref(),
                rrd_path: rrd.as_deref(),
                aligned_trace_path: aligned_trace.as_deref(),
                export_cert_bundle_path: export_cert_bundle.as_deref(),
                stereo_mode,
                icp_mode: mode,
                start_frame,
                start_time_offset_s,
                max_frames,
                worker_threads: threads,
                async_os_pg,
                no_cam1_bridge,
                flags: RunEurocFlags::new(flag_bits),
            })?;
            let json = serde_json::to_string_pretty(&summary)?;
            if let Some(p) = report {
                std::fs::write(p, &json)?;
            }
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{json}")?;
        }
        Command::AblationEuroc {
            dataset,
            start_frame,
            max_frames,
            out,
            threads,
            assert_zero_alloc,
        } => {
            run_ablation_euroc(
                &dataset,
                start_frame,
                max_frames,
                out.as_deref(),
                threads,
                assert_zero_alloc,
            )?;
        }
        Command::Replay {
            log,
            seek_frame,
            rrd,
            verify_bit_exact,
        } => {
            run_replay(&log, seek_frame, rrd.as_deref(), verify_bit_exact)?;
        }
        Command::ExportMcap { log, out } => {
            let file = BufReader::new(File::open(&log)?);
            let mut reader = ReplayReader::open(file)?;
            let out_file = BufWriter::new(File::create(&out)?);
            let msgs = export_rplog_to_mcap(&mut reader, out_file)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "exported {} frames ({msgs} MCAP messages) from {} to {}",
                reader.len(),
                log.display(),
                out.display()
            )?;
        }
        Command::DagDot => {
            let mut stdout = std::io::stdout().lock();
            write!(stdout, "{}", static_dag_dot())?;
        }
        Command::Bench {
            frames,
            runs,
            seed,
            out,
        } => {
            run_bench(frames, runs, seed, out.as_deref())?;
        }
        Command::ProfileStages { frames, seed } => {
            run_profile_stages(frames, seed)?;
        }
        Command::TrainNeuroVpr {
            datasets,
            weights_out,
            report_out,
        } => {
            let rep = neuro_vpr::run_train_neuro_vpr(&datasets, &weights_out, &report_out)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{}", serde_json::to_string_pretty(&rep)?)?;
        }
        Command::AuditNeuroVpr {
            datasets,
            names,
            report_out,
            threads,
        } => {
            let rep = neuro_vpr::run_audit_neuro_vpr(&datasets, &names, &report_out, threads)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{}", serde_json::to_string_pretty(&rep)?)?;
        }
        Command::EvalTum { est, dataset } => {
            let rep = eval_tum::run_eval_tum(&est, &dataset)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{}", serde_json::to_string_pretty(&rep)?)?;
        }
        Command::VerifyCert { bundle, report_out } => {
            let rep = cert_audit::verify_cert_bundle_file(&bundle)?;
            let json = serde_json::to_string_pretty(&rep)?;
            if let Some(p) = report_out {
                std::fs::write(p, &json)?;
            }
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{json}")?;
            if !rep.independent_pass {
                return Err("independent CertBA-SE3 verification failed".into());
            }
        }
        Command::ExportSyntheticCertSuite { out_dir } => {
            cert_bench_syn::export_synthetic_cert_suite(&out_dir)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "exported 10 synthetic adversarial CertBA-SE3 bundles to {}",
                out_dir.display()
            )?;
        }
        Command::BenchCertifiers { bundles, out } => {
            cert_bench::run_bench_certifiers(&bundles, &out)?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "wrote static-arena quantitative certifier benchmark to {}",
                out.display()
            )?;
        }
        Command::BenchCertbaPayoff {
            datasets,
            names,
            degraded_names,
            threads,
            binary_sha256,
            out,
        } => {
            certba_payoff::run_bench_certba_payoff(
                &datasets,
                &names,
                &degraded_names,
                threads,
                &binary_sha256,
                &out,
            )?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "wrote CertBA-SE3 practical robotics payoff & basin-recovery report to {}",
                out.display()
            )?;
        }
        Command::BenchScheduling {
            datasets,
            names,
            threads,
            part_a_repeats,
            part_b_repeats,
            out,
        } => {
            sched_bench::run_bench_scheduling(
                &datasets,
                &names,
                threads,
                part_a_repeats,
                part_b_repeats,
                &out,
            )?;
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "wrote controlled scheduling (Part A closed-loop + Part B identical-work replay) report to {}",
                out.display()
            )?;
        }
    }
    Ok(())
}
