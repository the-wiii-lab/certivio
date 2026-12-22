use std::io::Cursor;

use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
use rp_domain::{
    DeterministicRng, FrameId, FrameInput, ImuSample, PinholeRadTan, Point3d, Pose3, StampedPose,
    StereoCalibration, TimestampNs,
};
use rp_eval::{associate_by_timestamp, evaluate_trajectory};
use rp_replay::{
    LOG_VERSION, LogHeader, ReplayReader, ReplayWriter, TrajectoryHasher, export_rplog_to_mcap,
};
use rp_runtime::{ClockMode, GraphConfig, PerceptionGraph, StereoPipelineMode};

#[test]
fn end_to_end_live_and_time_travel_replay_are_bit_exact_with_low_ate_rpe() {
    let intrinsics = PinholeRadTan::euroc_cam0_default();
    let w = intrinsics.width();
    let h = intrinsics.height();

    let mut rng = DeterministicRng::from_seed(777, FrameId::new(0));
    let mut landmarks = Vec::with_capacity(400);
    for _ in 0..400 {
        landmarks.push(Point3::new(
            (rng.next_f64_unit() - 0.5) * 9.0,
            (rng.next_f64_unit() - 0.5) * 6.0,
            2.5 + rng.next_f64_unit() * 7.0,
        ));
    }

    let cfg_live = GraphConfig::euroc_default(ClockMode::Live);
    let mut live_graph = PerceptionGraph::build(cfg_live)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(live_graph.start().is_ok());

    let mut log_bytes = Vec::new();
    let mut writer = ReplayWriter::create(
        Cursor::new(&mut log_bytes),
        LogHeader {
            version: LOG_VERSION,
            run_seed: cfg_live.vo.run_seed,
            intrinsics,
            stereo_calib: None,
            stereo_mode: 0,
            enable_apriltag: false,
            icp_point_to_plane: false,
        },
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    let mut live_hasher = TrajectoryHasher::new();
    let mut est_poses = Vec::new();
    let mut gt_poses = Vec::new();

    for idx in 0..30_usize {
        let t = (idx as f64) * 0.05;
        let rot = Rotation3::from_euler_angles(0.015 * t.sin(), 0.02 * t.cos() - 0.02, 0.06 * t);
        let pos = Vector3::new(0.22 * t, 0.06 * t.sin(), 0.02 * t.cos() - 0.02);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(*rot.matrix(), pos)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let cam_from_world = gt_pose.inverse();

        let mut pixels = vec![30_u8; w * h];
        let mut cloud = Vec::with_capacity(400);
        for &pt_w in &landmarks {
            let pt_c = cam_from_world.transform_point(pt_w);
            if pt_c.z > 0.5 && pt_c.z < 12.0 {
                cloud.push(Point3d::new(pt_c.x, pt_c.y, pt_c.z));
                draw_patch(intrinsics, pt_c, w, h, &mut pixels);
            }
        }

        let ts = TimestampNs::new(1_700_000_000_000_000_000 + (idx as u64) * 50_000_000);
        let fid = FrameId::new(idx as u64);

        let input = FrameInput {
            timestamp: ts,
            frame_id: fid,
            width: w,
            height: h,
            gray_pixels: &pixels,
            point_cloud: &cloud,
            imu_samples: &[],
            metric_scale_hint: None,
        };
        let tel = live_graph
            .tick(&input)
            .ok()
            .unwrap_or_else(|| unreachable!());
        live_hasher.update(&tel);
        assert!(writer.write_frame(&input, None, &tel).is_ok());

        est_poses.push(StampedPose {
            timestamp: ts,
            frame_id: fid,
            pose: tel.fused_pose,
        });
        gt_poses.push(StampedPose {
            timestamp: ts,
            frame_id: fid,
            pose: gt_pose,
        });
    }
    assert!(live_graph.drain().is_ok());
    assert!(writer.flush().is_ok());
    let live_sha = live_hasher.finalize_hex();

    let mut reader = ReplayReader::open(Cursor::new(&log_bytes))
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(reader.len(), 30);

    let cfg_replay = GraphConfig::euroc_default(ClockMode::Replay);
    let mut replay_graph = PerceptionGraph::build(cfg_replay)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(replay_graph.start().is_ok());

    let mut replay_hasher = TrajectoryHasher::new();
    for i in 0..reader.len() {
        let frame = reader
            .read_at_index(i)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let input = frame.as_frame_input();
        let tel = replay_graph
            .tick(&input)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert_eq!(
            tel.to_canonical_bytes(),
            frame.recorded_telemetry.to_canonical_bytes(),
            "mono replay diverged at frame {i}"
        );
        replay_hasher.update(&tel);
    }
    let replay_sha = replay_hasher.finalize_hex();
    assert_eq!(live_sha, replay_sha, "SHA-256 trajectory digest mismatch");

    let f17 = reader.read_by_frame_id(FrameId::new(17)).ok();
    assert!(f17.is_some());

    let pairs = associate_by_timestamp(&est_poses, &gt_poses, 1_000_000);
    assert_eq!(pairs.len(), 30);
    let report = evaluate_trajectory(&pairs, 1)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(
        report.ate_se3.rmse_m < 0.05,
        "ATE SE(3) RMSE too high: {:.6} m",
        report.ate_se3.rmse_m
    );
    assert!(
        report.rpe.trans_rmse_m < 0.01,
        "RPE trans RMSE too high: {:.6} m",
        report.rpe.trans_rmse_m
    );
}

#[test]
fn stereo_imu_local_ba_live_and_replay_are_bit_exact() {
    let intrinsics = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let w = intrinsics.width();
    let h = intrinsics.height();

    let mut rng = DeterministicRng::from_seed(888, FrameId::new(0));
    let mut landmarks = Vec::with_capacity(320);
    for _ in 0..320 {
        landmarks.push(Point3::new(
            (rng.next_f64_unit() - 0.5) * 6.0,
            (rng.next_f64_unit() - 0.5) * 4.0,
            2.2 + rng.next_f64_unit() * 5.0,
        ));
    }

    let t_b_c1 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(baseline_m, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let right_from_left = t_b_c1.inverse();

    let stereo_calib = StereoCalibration {
        cam1_intrinsics: intrinsics,
        t_body_from_cam0: Pose3::identity(),
        t_body_from_cam1: t_b_c1,
    };

    let mut cfg_live = GraphConfig::euroc_default(ClockMode::Live);
    cfg_live.stereo_calib = Some(stereo_calib);
    cfg_live.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;

    let mut live_graph = PerceptionGraph::build(cfg_live)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(live_graph.start().is_ok());

    let mut log_bytes = Vec::new();
    let mut writer = ReplayWriter::create(
        Cursor::new(&mut log_bytes),
        LogHeader {
            version: LOG_VERSION,
            run_seed: cfg_live.vo.run_seed,
            intrinsics,
            stereo_calib: Some(stereo_calib),
            stereo_mode: 6,
            enable_apriltag: false,
            icp_point_to_plane: false,
        },
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    let mut live_hasher = TrajectoryHasher::new();
    for idx in 0..20_usize {
        let t = (idx as f64) * 0.05;
        let rot = Rotation3::from_euler_angles(0.01 * t, 0.02 * t.sin(), 0.04 * t);
        let pos = Vector3::new(0.24 * t, 0.05 * t.sin(), 0.02 * t.cos() - 0.02);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(*rot.matrix(), pos)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let cam_from_world = gt_pose.inverse();

        let mut left_px = vec![30_u8; w * h];
        let mut right_px = vec![30_u8; w * h];
        for &pt_w in &landmarks {
            let pt_l = cam_from_world.transform_point(pt_w);
            if pt_l.z > 0.5 && pt_l.z < 12.0 {
                draw_patch(intrinsics, pt_l, w, h, &mut left_px);
                let pt_r = right_from_left.transform_point(pt_l);
                draw_patch(intrinsics, pt_r, w, h, &mut right_px);
            }
        }

        let ts_raw = 1_700_000_000_000_000_000 + (idx as u64) * 50_000_000;
        let mut imu = Vec::with_capacity(11);
        for k in 0..=10_u64 {
            imu.push(ImuSample {
                timestamp: TimestampNs::new(ts_raw - 50_000_000 + k * 5_000_000),
                gyro_rad_s: [0.01, 0.02 * t.cos(), 0.04],
                accel_m_s2: [0.0, 0.0, 9.81],
            });
        }

        let input = FrameInput {
            timestamp: TimestampNs::new(ts_raw),
            frame_id: FrameId::new(idx as u64),
            width: w,
            height: h,
            gray_pixels: &left_px,
            point_cloud: &[],
            imu_samples: &imu,
            metric_scale_hint: None,
        };
        let tel = live_graph
            .tick_stereo(&input, Some(&right_px))
            .ok()
            .unwrap_or_else(|| unreachable!());
        live_hasher.update(&tel);
        assert!(writer.write_frame(&input, Some(&right_px), &tel).is_ok());
    }
    assert!(live_graph.drain().is_ok());
    assert!(writer.flush().is_ok());
    let live_sha = live_hasher.finalize_hex();

    let mut reader = ReplayReader::open(Cursor::new(&log_bytes))
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(reader.header().stereo_calib.is_some());
    assert_eq!(reader.header().stereo_mode, 6);

    let mut cfg_replay = GraphConfig::euroc_default(ClockMode::Replay);
    cfg_replay.stereo_calib = reader.header().stereo_calib;
    cfg_replay.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;

    let mut replay_graph = PerceptionGraph::build(cfg_replay)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(replay_graph.start().is_ok());

    let mut replay_hasher = TrajectoryHasher::new();
    for i in 0..reader.len() {
        let frame = reader
            .read_at_index(i)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let input = frame.as_frame_input();
        let tel = replay_graph
            .tick_stereo(&input, frame.right_gray_pixels.as_deref())
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert_eq!(
            tel.to_canonical_bytes(),
            frame.recorded_telemetry.to_canonical_bytes(),
            "stereo+IMU+LocalBA replay diverged at frame {i}"
        );
        replay_hasher.update(&tel);
    }
    assert_eq!(live_sha, replay_hasher.finalize_hex());
}

#[test]
fn multicore_1t_2t_4t_full_a6_is_bit_exact_sha256() {
    let intrinsics = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let w = intrinsics.width();
    let h = intrinsics.height();

    let mut rng = DeterministicRng::from_seed(909, FrameId::new(0));
    let mut landmarks = Vec::with_capacity(380);
    for _ in 0..380 {
        landmarks.push(Point3::new(
            (rng.next_f64_unit() - 0.5) * 7.5,
            (rng.next_f64_unit() - 0.5) * 4.8,
            2.0 + rng.next_f64_unit() * 5.5,
        ));
    }

    let t_b_c1 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(baseline_m, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let right_from_left = t_b_c1.inverse();
    let stereo_calib = StereoCalibration {
        cam1_intrinsics: intrinsics,
        t_body_from_cam0: Pose3::identity(),
        t_body_from_cam1: t_b_c1,
    };

    // Pre-generate 36 synthetic stereo+IMU frames spanning multiple keyframes & VI-BA solves
    let num_frames = 36_usize;
    let mut frames_l = Vec::with_capacity(num_frames);
    let mut frames_r = Vec::with_capacity(num_frames);
    let mut frames_imu = Vec::with_capacity(num_frames);
    for idx in 0..num_frames {
        let t = (idx as f64) * 0.05;
        let rot = Rotation3::from_euler_angles(0.03 * t.sin(), 0.025 * t.cos() - 0.025, 0.08 * t);
        let pos = Vector3::new(0.45 * t, 0.14 * t.sin(), 0.05 * t.cos() - 0.05);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(*rot.matrix(), pos)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let cam_from_world = gt_pose.inverse();

        let mut left_px = vec![34_u8; w * h];
        let mut right_px = vec![34_u8; w * h];
        for &pt_w in &landmarks {
            let pt_l = cam_from_world.transform_point(pt_w);
            if pt_l.z > 0.5 && pt_l.z < 12.0 {
                draw_patch(intrinsics, pt_l, w, h, &mut left_px);
                let pt_r = right_from_left.transform_point(pt_l);
                draw_patch(intrinsics, pt_r, w, h, &mut right_px);
            }
        }
        let ts_raw = 1_700_000_000_000_000_000 + (idx as u64) * 50_000_000;
        let mut imu = Vec::with_capacity(11);
        for k in 0..=10_u64 {
            imu.push(ImuSample {
                timestamp: TimestampNs::new(ts_raw - 50_000_000 + k * 5_000_000),
                gyro_rad_s: [0.03 * t.cos(), -0.025 * t.sin(), 0.08],
                accel_m_s2: [0.0, 0.0, 9.81],
            });
        }
        frames_l.push(left_px);
        frames_r.push(right_px);
        frames_imu.push((ts_raw, imu));
    }

    let run_with_threads = |threads: usize| -> (String, Vec<Vec<u8>>, Vec<StampedPose>) {
        let mut cfg = GraphConfig::euroc_default(ClockMode::Replay);
        cfg.stereo_calib = Some(stereo_calib);
        cfg.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;
        cfg.worker_threads = threads;
        let mut graph = PerceptionGraph::build(cfg)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(graph.start().is_ok());

        let mut hasher = TrajectoryHasher::new();
        let mut bytes_per_frame = Vec::with_capacity(num_frames);
        for idx in 0..num_frames {
            let (ts_raw, ref imu) = frames_imu[idx];
            let input = FrameInput {
                timestamp: TimestampNs::new(ts_raw),
                frame_id: FrameId::new(idx as u64),
                width: w,
                height: h,
                gray_pixels: &frames_l[idx],
                point_cloud: &[],
                imu_samples: imu,
                metric_scale_hint: None,
            };
            let tel = graph
                .tick_stereo(&input, Some(&frames_r[idx]))
                .ok()
                .unwrap_or_else(|| unreachable!());
            hasher.update(&tel);
            bytes_per_frame.push(tel.to_canonical_bytes().to_vec());
        }
        assert!(graph.drain().is_ok());
        (
            hasher.finalize_hex(),
            bytes_per_frame,
            graph.pose_graph_keyframe_poses(),
        )
    };

    let (sha_1t, bytes_1t, kfs_1t) = run_with_threads(1);
    let (sha_2t, bytes_2t, kfs_2t) = run_with_threads(2);
    let (sha_4t, bytes_4t, kfs_4t) = run_with_threads(4);

    assert_eq!(sha_1t, sha_2t, "2T SHA-256 diverged from 1T");
    assert_eq!(sha_1t, sha_4t, "4T SHA-256 diverged from 1T");
    assert_eq!(
        bytes_1t, bytes_2t,
        "2T per-frame telemetry diverged from 1T"
    );
    assert_eq!(
        bytes_1t, bytes_4t,
        "4T per-frame telemetry diverged from 1T"
    );
    assert_eq!(kfs_1t.len(), kfs_2t.len());
    assert_eq!(kfs_1t.len(), kfs_4t.len());
    for i in 0..kfs_1t.len() {
        assert_eq!(kfs_1t[i].timestamp, kfs_4t[i].timestamp);
        assert_eq!(
            kfs_1t[i].pose.translation().as_slice(),
            kfs_4t[i].pose.translation().as_slice(),
            "4T KF pose {i} translation bit-diverged from 1T"
        );
        assert_eq!(
            kfs_1t[i].pose.rotation_matrix().as_slice(),
            kfs_4t[i].pose.rotation_matrix().as_slice(),
            "4T KF pose {i} rotation bit-diverged from 1T"
        );
    }
}

#[test]
fn cam1_bridge_single_camera_drop_recovers_pose_replays_bit_exact_and_exports_mcap() {
    let intrinsics = PinholeRadTan::euroc_cam0_default();
    let w = intrinsics.width();
    let h = intrinsics.height();
    let baseline_m = 0.11;
    let t_b_c1 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(baseline_m, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let stereo_calib = StereoCalibration {
        cam1_intrinsics: intrinsics,
        t_body_from_cam0: Pose3::identity(),
        t_body_from_cam1: t_b_c1,
    };
    let right_from_left = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(-baseline_m, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);

    let mut rng = DeterministicRng::from_seed(8080, FrameId::new(0));
    let mut landmarks = Vec::with_capacity(320);
    for _ in 0..320 {
        landmarks.push(Point3::new(
            (rng.next_f64_unit() - 0.5) * 6.0,
            (rng.next_f64_unit() - 0.5) * 4.5,
            2.2 + rng.next_f64_unit() * 5.0,
        ));
    }

    let num_frames = 30_usize;
    let mut frames_l = Vec::with_capacity(num_frames);
    let mut frames_r = Vec::with_capacity(num_frames);
    let mut frames_imu = Vec::with_capacity(num_frames);
    for idx in 0..num_frames {
        let t = (idx as f64) * 0.05;
        let rot = Rotation3::from_euler_angles(0.025 * t.sin(), 0.02 * t.cos() - 0.02, 0.07 * t);
        let pos = Vector3::new(0.28 * t, 0.08 * t.sin(), 0.04 * t.cos() - 0.04);
        let world_from_cam = Pose3::from_rotation_matrix_and_translation(*rot.matrix(), pos)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let cam_from_world = world_from_cam.inverse();

        let mut left_px = vec![34_u8; w * h];
        let mut right_px = vec![34_u8; w * h];
        for &pt_w in &landmarks {
            let pt_l = cam_from_world.transform_point(pt_w);
            if pt_l.z > 0.5 && pt_l.z < 12.0 {
                draw_patch(intrinsics, pt_l, w, h, &mut left_px);
                draw_patch(
                    intrinsics,
                    right_from_left.transform_point(pt_l),
                    w,
                    h,
                    &mut right_px,
                );
            }
        }
        let ts_raw = 1_700_000_000_000_000_000_u64 + (idx as u64) * 50_000_000;
        let mut imu = Vec::with_capacity(11);
        for k in 0..=10_u64 {
            imu.push(ImuSample {
                timestamp: TimestampNs::new(ts_raw - 50_000_000 + k * 5_000_000),
                gyro_rad_s: [0.025 * t.cos(), -0.02 * t.sin(), 0.07],
                accel_m_s2: [0.0, 0.0, 9.81],
            });
        }
        // Drop cam0 on alternating frames 11, 13, 15, 17, 19 (identical to EuRoC V2_03 10 Hz drop pattern)
        let drop_left = matches!(idx, 11 | 13 | 15 | 17 | 19);
        frames_l.push(if drop_left { Vec::new() } else { left_px });
        frames_r.push(right_px);
        frames_imu.push((ts_raw, imu));
    }

    let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
    cfg.stereo_calib = Some(stereo_calib);
    cfg.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;
    cfg.worker_threads = 4;
    let mut live_graph = PerceptionGraph::build(cfg)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(live_graph.start().is_ok());

    let mut log_bytes = Vec::new();
    let mut writer = ReplayWriter::create(
        Cursor::new(&mut log_bytes),
        LogHeader {
            version: LOG_VERSION,
            run_seed: 42,
            intrinsics,
            stereo_calib: Some(stereo_calib),
            stereo_mode: 6,
            enable_apriltag: false,
            icp_point_to_plane: false,
        },
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    let mut live_hasher = TrajectoryHasher::new();
    for idx in 0..num_frames {
        let (ts_raw, ref imu) = frames_imu[idx];
        let input = FrameInput {
            timestamp: TimestampNs::new(ts_raw),
            frame_id: FrameId::new(idx as u64),
            width: w,
            height: h,
            gray_pixels: &frames_l[idx],
            point_cloud: &[],
            imu_samples: imu,
            metric_scale_hint: None,
        };
        let tel = live_graph
            .tick_stereo(&input, Some(&frames_r[idx]))
            .ok()
            .unwrap_or_else(|| unreachable!());
        if matches!(idx, 11 | 13 | 15 | 17 | 19) {
            assert!(
                tel.vo_inlier_count >= 12,
                "cam1_bridge should keep strong PnP lock on dropped cam0 frame {idx}, got {}",
                tel.vo_inlier_count
            );
        }
        live_hasher.update(&tel);
        assert!(
            writer
                .write_frame(&input, Some(&frames_r[idx]), &tel)
                .is_ok()
        );
    }
    assert_eq!(live_graph.cam1_bridge_frames(), 5);
    assert!(live_graph.drain().is_ok());
    assert!(writer.flush().is_ok());
    let live_sha = live_hasher.finalize_hex();

    // Replay on 1 thread AND verify bit-exact 0 mismatches vs 4T live run + MCAP export
    let mut reader = ReplayReader::open(Cursor::new(&log_bytes))
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(reader.len(), num_frames);
    let mut cfg_1t = GraphConfig::euroc_default(ClockMode::Replay);
    cfg_1t.stereo_calib = Some(stereo_calib);
    cfg_1t.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;
    cfg_1t.worker_threads = 1;
    let mut replay_graph = PerceptionGraph::build(cfg_1t)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(replay_graph.start().is_ok());
    let mut replay_hasher = TrajectoryHasher::new();
    for i in 0..reader.len() {
        let rec = reader
            .read_at_index(i)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let inp = rec.as_frame_input();
        let tel = replay_graph
            .tick_stereo(&inp, rec.right_gray_pixels.as_deref())
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert_eq!(
            tel.to_canonical_bytes(),
            rec.recorded_telemetry.to_canonical_bytes(),
            "cam1_bridge replay diverged on frame {i}"
        );
        replay_hasher.update(&tel);
    }
    assert!(replay_graph.drain().is_ok());
    assert_eq!(live_sha, replay_hasher.finalize_hex());

    let mut mcap_bytes = Vec::new();
    let msg_count = export_rplog_to_mcap(&mut reader, Cursor::new(&mut mcap_bytes))
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert_eq!(msg_count, (num_frames * 2) as u64);
    assert!(!mcap_bytes.is_empty());
}

fn draw_patch(intr: PinholeRadTan, pt_c: Point3<f64>, w: usize, h: usize, pixels: &mut [u8]) {
    if let Some((u, v)) = intr.project_distorted(pt_c) {
        let cx = u.round() as isize;
        let cy = v.round() as isize;
        if cx >= 4 && cy >= 4 && cx < (w as isize - 4) && cy < (h as isize - 4) {
            for dy in -3_isize..=3 {
                let row = ((cy + dy) as usize) * w;
                for dx in -3_isize..=3 {
                    pixels[row + ((cx + dx) as usize)] =
                        if (dx >= 0) ^ (dy >= 0) { 235 } else { 10 };
                }
            }
        }
    }
}
