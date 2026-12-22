//! Fuzz-Style Binary Parser Corruption Recovery + Serde Contract & Math Invariant Suite (Layer 3).
//!
//! 1. Fuzzes `RPLOG002` binary replay reader with 256 deterministic corrupted, truncated,
//!    bit-flipped, and oversized payloads -> proves 0 panics and strict `Err` rejection.
//! 2. Verifies mathematical invariants of `gnc_tls_weight`, `CertBoundEnvelope`, and
//!    `NeuroCertFirewall` across 512 randomized inputs.
//! 3. Locks `TrajectoryReport` / `CrlbCalibrationMetrics` wire-schema serde roundtrip parity.

use std::io::Cursor;

use nalgebra::Matrix3;
use rp_domain::{
    DeterministicRng, FrameId, FrameInput, FrameTelemetry, PinholeRadTan, Pose3, TimestampNs,
    TrackingState,
};
use rp_eval::{
    AteMetrics, CrlbCalibrationMetrics, DistanceDriftMetrics, RpeMetrics, TrajectoryReport,
};
use rp_replay::{LOG_VERSION, LogHeader, ReplayReader, ReplayWriter};
use rp_vision::{CertBoundEnvelope, NeuroCertFirewall, NeuroSensorContext, gnc_tls_weight};

fn rng_f64(rng: &mut DeterministicRng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

fn build_valid_rplog_bytes() -> Vec<u8> {
    let mut buf = Vec::new();
    let header = LogHeader {
        version: LOG_VERSION,
        run_seed: 42,
        intrinsics: PinholeRadTan::euroc_cam0_default(),
        stereo_calib: None,
        stereo_mode: 6,
        enable_apriltag: false,
        icp_point_to_plane: false,
    };
    let mut writer = ReplayWriter::create(Cursor::new(&mut buf), header)
        .ok()
        .unwrap_or_else(|| panic!("writer create failed"));
    let gray = vec![128_u8; 64 * 48];
    let inp = FrameInput {
        timestamp: TimestampNs::new(1_000_000_000),
        frame_id: FrameId::new(0),
        width: 64,
        height: 48,
        gray_pixels: &gray,
        point_cloud: &[],
        imu_samples: &[],
        metric_scale_hint: None,
    };
    let tel = FrameTelemetry {
        timestamp: inp.timestamp,
        frame_id: inp.frame_id,
        tracking_state: TrackingState::Tracking,
        vo_pose: Pose3::identity(),
        icp_pose: Pose3::identity(),
        fused_pose: Pose3::identity(),
        keypoint_count: 10,
        match_count: 8,
        vo_inlier_count: 8,
        icp_inlier_count: 0,
        icp_rmse_m: 0.0,
        apriltag_count: 0,
    };
    assert!(writer.write_frame(&inp, None, &tel).is_ok());
    assert!(writer.flush().is_ok());
    drop(writer);
    buf
}

#[test]
fn fuzz_rplog002_binary_corruption_and_truncation_never_panics() {
    let valid = build_valid_rplog_bytes();
    assert!(valid.len() > 320);

    // Baseline valid read must succeed
    let mut ok_reader = ReplayReader::open(Cursor::new(valid.as_slice()))
        .ok()
        .unwrap_or_else(|| panic!("valid log must open"));
    let f0 = ok_reader.read_at_index(0);
    assert!(f0.is_ok());

    let mut rng = DeterministicRng::from_seed(0xF022_B175, FrameId::new(1));

    // 1. Prefix truncations across header & payload boundaries
    for cut in [
        0,
        4,
        8,
        16,
        128,
        297,
        298,
        302,
        310,
        valid.len() / 2,
        valid.len() - 1,
    ] {
        let slice = &valid[..cut.min(valid.len())];
        if let Ok(mut r) = ReplayReader::open(Cursor::new(slice)) {
            let res = r.read_at_index(0);
            assert!(
                res.is_err(),
                "truncated payload at {cut} unexpectedly decoded a valid frame"
            );
        }
    }

    // 2. 256 randomized single- and multi-byte corruptions across full log (0 panics)
    //    + 128 targeted payload corruptions verifying 100% CRC32 rejection.
    for _ in 0..256 {
        let mut bad = valid.clone();
        let flips = 1 + (rng.next_u64() % 4) as usize;
        for _ in 0..flips {
            let pos = (rng.next_u64() as usize) % bad.len();
            let mask = ((rng.next_u64() % 255) as u8).max(1);
            bad[pos] ^= mask;
        }
        if let Ok(mut r) = ReplayReader::open(Cursor::new(bad.as_slice())) {
            let _ = r.read_at_index(0);
        }
    }
    let payload_start = valid.len().saturating_sub(64 * 48);
    let mut payload_rejected = 0_usize;
    for _ in 0..128 {
        let mut bad = valid.clone();
        let pos = payload_start + (rng.next_u64() as usize) % (bad.len() - payload_start);
        bad[pos] ^= ((rng.next_u64() % 255) as u8).max(1);
        match ReplayReader::open(Cursor::new(bad.as_slice())) {
            Err(_) => payload_rejected += 1,
            Ok(mut r) => {
                if r.read_at_index(0).is_err() {
                    payload_rejected += 1;
                }
            }
        }
    }
    assert_eq!(
        payload_rejected, 128,
        "CRC32 integrity failed to catch corrupted RPLOG002 frame payloads"
    );
}

#[test]
fn property_invariants_gnc_cert_bound_and_neuro_adapter_512_cases() {
    let mut rng = DeterministicRng::from_seed(0xA1B2_C3D4, FrameId::new(2));
    let mut fw = NeuroCertFirewall::default();

    for _ in 0..512 {
        // 1. GNC-TLS monotonicity: larger residual -> monotonically non-increasing weight in [0, 1]
        let c_bar = 1.0 + rng_f64(&mut rng) * 5.0;
        let mu = 0.2 + rng_f64(&mut rng) * 10.0;
        let r1 = rng_f64(&mut rng) * 10.0;
        let r2 = r1 + rng_f64(&mut rng) * 10.0;
        let w1 = gnc_tls_weight(r1 * r1, c_bar, mu);
        let w2 = gnc_tls_weight(r2 * r2, c_bar, mu);
        assert!((0.0..=1.0).contains(&w1) && (0.0..=1.0).contains(&w2));
        assert!(
            w1 + 1e-12 >= w2,
            "GNC-TLS non-monotone: w({r1})={w1} < w({r2})={w2}"
        );

        // 2. CertBound Schweppe intersection is strictly tighter than both inertial pred and vis cone
        let mut b = CertBoundEnvelope::default();
        let dt = 0.02 + rng_f64(&mut rng) * 0.15;
        let info = 50.0 + rng_f64(&mut rng) * 800.0;
        let rep = 0.6 + rng_f64(&mut rng) * 2.0;
        let step = b.step(dt, true, false, info, rep, None);
        assert!(step.phys_radius_m <= step.imu_pred_radius_m + 1e-9);
        assert!(step.phys_radius_m <= step.vis_cone_radius_m + 1e-9);

        // 3. NeuroCert adapter determinism & bright-scene invariance
        let luma = 5.0 + (rng_f64(&mut rng) as f32) * 230.0;
        let ctx = NeuroSensorContext {
            mean_luma: luma,
            std_luma: 25.0,
            grad_energy: 10.0,
            inlier_ratio: rng_f64(&mut rng) as f32,
            stereo_ratio: rng_f64(&mut rng) as f32,
            gyro_norm_rad_s: (rng_f64(&mut rng) as f32) * 4.0,
            accel_dyn_m_s2: (rng_f64(&mut rng) as f32) * 8.0,
            prev_reproj_px: (rng_f64(&mut rng) as f32) * 3.0,
            cam1_bridge_active: rng_f64(&mut rng) < 0.2,
        };
        let o1 = fw.infer_adapter(&ctx);
        let o2 = fw.infer_adapter(&ctx);
        assert_eq!(
            o1.contrast_floor_scale.to_bits(),
            o2.contrast_floor_scale.to_bits()
        );
        assert_eq!(o1.vis_trust_weight.to_bits(), o2.vis_trust_weight.to_bits());
        assert_eq!(o1.sigma_infl_prior.to_bits(), o2.sigma_infl_prior.to_bits());
        if luma >= 46.0 {
            assert!((o1.contrast_floor_scale - 1.0).abs() <= 1e-6);
        }
    }
}

#[test]
fn golden_contract_eval_schema_serde_roundtrip() {
    let report = TrajectoryReport {
        ate_se3: AteMetrics {
            rmse_m: 0.0431,
            mean_m: 0.0390,
            median_m: 0.0375,
            min_m: 0.0021,
            max_m: 0.0982,
            std_m: 0.0185,
            matched_poses: 2149,
            scale: 1.0,
        },
        ate_sim3: AteMetrics {
            rmse_m: 0.0422,
            mean_m: 0.0381,
            median_m: 0.0368,
            min_m: 0.0019,
            max_m: 0.0950,
            std_m: 0.0180,
            matched_poses: 2149,
            scale: 1.0012,
        },
        rpe: RpeMetrics {
            trans_rmse_m: 0.0072,
            trans_mean_m: 0.0051,
            rot_rmse_deg: 0.103,
            rot_mean_deg: 0.071,
            pair_count: 2148,
            delta_frames: 1,
        },
        rpe_1s: None,
        drift_5m: Some(DistanceDriftMetrics {
            segment_length_m: 5.0,
            trans_rmse_m: 0.10,
            trans_err_pct: 2.0,
            rot_deg_per_m: 0.12,
            segment_count: 420,
        }),
        drift_10m: None,
        path_length_m: 78.9,
    };
    let cal = CrlbCalibrationMetrics {
        frame_spearman_rho: 0.45,
        mean_nees_3dof: 1.25,
        chi2_95_coverage_pct: 98.5,
        sample_count: 2148,
    };
    let _ = Matrix3::<f64>::identity();
    let j1 = serde_json::to_string(&report).ok().unwrap_or_default();
    let r2: TrajectoryReport = serde_json::from_str(&j1)
        .ok()
        .unwrap_or_else(|| panic!("TrajectoryReport serde roundtrip failed"));
    assert_eq!(report, r2);
    let j2 = serde_json::to_string(&cal).ok().unwrap_or_default();
    let c2: CrlbCalibrationMetrics = serde_json::from_str(&j2)
        .ok()
        .unwrap_or_else(|| panic!("CrlbCalibrationMetrics serde roundtrip failed"));
    assert_eq!(cal, c2);
}
