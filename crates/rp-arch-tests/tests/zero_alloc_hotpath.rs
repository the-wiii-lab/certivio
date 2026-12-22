use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
use rp_domain::{
    DeterministicRng, FrameId, FrameInput, ImuSample, PinholeRadTan, Point3d, Pose3,
    StereoCalibration, TimestampNs,
};
use rp_runtime::{ClockMode, GraphConfig, IcpMode, PerceptionGraph, StereoPipelineMode};

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

struct SyntheticStereoFrame {
    timestamp: TimestampNs,
    frame_id: FrameId,
    left_pixels: Vec<u8>,
    right_pixels: Vec<u8>,
    point_cloud: Vec<Point3d>,
    imu_samples: Vec<ImuSample>,
}

fn build_synthetic_stereo_frames(
    intrinsics: PinholeRadTan,
    baseline_m: f64,
    count: usize,
) -> Vec<SyntheticStereoFrame> {
    let w = intrinsics.width();
    let h = intrinsics.height();
    let mut rng = DeterministicRng::from_seed(2026, FrameId::new(0));
    let mut landmarks = Vec::with_capacity(320);
    for _ in 0..320 {
        landmarks.push((
            Point3::new(
                (rng.next_f64_unit() - 0.5) * 6.0,
                (rng.next_f64_unit() - 0.5) * 4.0,
                2.2 + rng.next_f64_unit() * 5.0,
            ),
            225_u8,
        ));
    }

    let right_from_left = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(-baseline_m, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);

    let mut frames = Vec::with_capacity(count);
    for idx in 0..count {
        let t = (idx as f64) * 0.05;
        let rot = Rotation3::from_euler_angles(
            0.05 * (1.2 * t).sin(),
            0.06 * (0.9 * t).cos() - 0.06,
            0.12 * t,
        );
        let pos = Vector3::new(
            0.42 * t,
            0.14 * (1.1 * t).sin(),
            0.08 * (0.8 * t).cos() - 0.08,
        );
        let world_from_cam = Pose3::from_rotation_matrix_and_translation(*rot.matrix(), pos)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let cam_from_world = world_from_cam.inverse();

        let mut left_px = vec![32_u8; w * h];
        let mut right_px = vec![32_u8; w * h];
        let mut cloud = Vec::with_capacity(320);

        for &(pt_w, lum) in &landmarks {
            let pt_l = cam_from_world.transform_point(pt_w);
            if pt_l.z > 0.5 && pt_l.z < 12.0 {
                cloud.push(Point3d::new(pt_l.x, pt_l.y, pt_l.z));
                draw_projected_patch(intrinsics, pt_l, lum, w, h, &mut left_px);
                let pt_r = right_from_left.transform_point(pt_l);
                draw_projected_patch(intrinsics, pt_r, lum, w, h, &mut right_px);
            }
        }

        let base_ts = 1_000_000_000_u64 + (idx as u64) * 50_000_000;
        let mut imu = Vec::with_capacity(11);
        for k in 0..=10_u64 {
            let tk = t - 0.05 + (k as f64) * 0.005;
            let r_k = Rotation3::from_euler_angles(
                0.05 * (1.2 * tk).sin(),
                0.06 * (0.9 * tk).cos() - 0.06,
                0.12 * tk,
            );
            let g_body = r_k.matrix().transpose() * Vector3::new(0.0, 0.0, 9.81);
            imu.push(ImuSample {
                timestamp: TimestampNs::new(base_ts.saturating_sub(50_000_000) + k * 5_000_000),
                gyro_rad_s: [0.06 * (1.2 * tk).cos(), -0.054 * (0.9 * tk).sin(), 0.12],
                accel_m_s2: [g_body.x, g_body.y, g_body.z],
            });
        }

        frames.push(SyntheticStereoFrame {
            timestamp: TimestampNs::new(base_ts),
            frame_id: FrameId::new(idx as u64),
            left_pixels: left_px,
            right_pixels: right_px,
            point_cloud: cloud,
            imu_samples: imu,
        });
    }
    frames
}

fn draw_projected_patch(
    intr: PinholeRadTan,
    pt_c: Point3<f64>,
    lum: u8,
    w: usize,
    h: usize,
    pixels: &mut [u8],
) {
    if let Some((u, v)) = intr.project_distorted(pt_c) {
        let cx = u.round() as isize;
        let cy = v.round() as isize;
        if cx >= 4 && cy >= 4 && cx < (w as isize - 4) && cy < (h as isize - 4) {
            for dy in -3_isize..=3 {
                let row = ((cy + dy) as usize) * w;
                for dx in -3_isize..=3 {
                    pixels[row + ((cx + dx) as usize)] =
                        if (dx >= 0) ^ (dy >= 0) { lum } else { 10 };
                }
            }
        }
    }
}

#[test]
fn all_three_perception_hot_paths_execute_with_strict_zero_heap_allocations() {
    let _profiler = dhat::Profiler::builder().testing().build();

    let intrinsics = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let frames = build_synthetic_stereo_frames(intrinsics, baseline_m, 25);
    let a6_frames = build_synthetic_stereo_frames(intrinsics, baseline_m, 55);

    // 1. Mono VO + Point-to-Point ICP hot path
    {
        let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
        cfg.icp_mode = IcpMode::PointToPoint;
        let mut graph = PerceptionGraph::build(cfg)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(graph.start().is_ok());

        let before = dhat::HeapStats::get();
        let mut total_kps = 0_u64;
        let mut total_icp = 0_u64;
        for f in &frames {
            let input = FrameInput {
                timestamp: f.timestamp,
                frame_id: f.frame_id,
                width: intrinsics.width(),
                height: intrinsics.height(),
                gray_pixels: &f.left_pixels,
                point_cloud: &f.point_cloud,
                imu_samples: &[],
                metric_scale_hint: None,
            };
            let tel = graph.tick(&input).ok().unwrap_or_else(|| unreachable!());
            total_kps += u64::from(tel.keypoint_count);
            total_icp += u64::from(tel.icp_inlier_count);
        }
        let after = dhat::HeapStats::get();
        assert!(graph.drain().is_ok());
        assert_eq!(
            after.total_blocks.saturating_sub(before.total_blocks),
            0,
            "PointToPoint tick allocated heap blocks"
        );
        assert_eq!(
            after.total_bytes.saturating_sub(before.total_bytes),
            0,
            "PointToPoint tick allocated heap bytes"
        );
        assert!(total_kps > 500 && total_icp > 2000);
    }

    // 2. Mono VO + Point-to-Plane ICP hot path
    {
        let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
        cfg.icp_mode = IcpMode::PointToPlane;
        let mut graph = PerceptionGraph::build(cfg)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(graph.start().is_ok());

        let before = dhat::HeapStats::get();
        let mut total_icp = 0_u64;
        for f in &frames {
            let input = FrameInput {
                timestamp: f.timestamp,
                frame_id: f.frame_id,
                width: intrinsics.width(),
                height: intrinsics.height(),
                gray_pixels: &f.left_pixels,
                point_cloud: &f.point_cloud,
                imu_samples: &[],
                metric_scale_hint: None,
            };
            let tel = graph.tick(&input).ok().unwrap_or_else(|| unreachable!());
            total_icp += u64::from(tel.icp_inlier_count);
        }
        let after = dhat::HeapStats::get();
        assert!(graph.drain().is_ok());
        assert_eq!(
            after.total_blocks.saturating_sub(before.total_blocks),
            0,
            "PointToPlane tick allocated heap blocks"
        );
        assert_eq!(
            after.total_bytes.saturating_sub(before.total_bytes),
            0,
            "PointToPlane tick allocated heap bytes"
        );
        assert!(total_icp > 500);
    }

    // 3. Full CertiVIO A6 (4-Level Affine KLT + 15-DoF SE2(3) VI-Schur-BA + Degeneracy PnP + WorldMap + LSH PlaceDb + PoseGraph)
    {
        let t_b_c1 = Pose3::from_rotation_matrix_and_translation(
            Matrix3::identity(),
            Vector3::new(baseline_m, 0.0, 0.0),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        let mut cfg = GraphConfig::euroc_default(ClockMode::Live);
        cfg.stereo_calib = Some(StereoCalibration {
            cam1_intrinsics: intrinsics,
            t_body_from_cam0: Pose3::identity(),
            t_body_from_cam1: t_b_c1,
        });
        cfg.stereo_tracker.mode = StereoPipelineMode::CertiVioGlobalLoop;
        cfg.stereo_tracker.kf_min_trans_m = 0.06;
        cfg.stereo_tracker.kf_max_frame_gap = 3;
        cfg.worker_threads = 4;

        let mut graph = PerceptionGraph::build(cfg)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert!(graph.start().is_ok());

        let before = dhat::HeapStats::get();
        let mut total_tracks = 0_u64;
        let mut total_inliers = 0_u64;
        for (idx, f) in a6_frames.iter().enumerate() {
            // Exercise cam1_bridge single-camera-drop recovery + cam1-to-cam0 return rescue inside dhat 0 B proof
            let drop_left = matches!(idx, 21 | 23 | 25);
            let input = FrameInput {
                timestamp: f.timestamp,
                frame_id: f.frame_id,
                width: intrinsics.width(),
                height: intrinsics.height(),
                gray_pixels: if drop_left { &[] } else { &f.left_pixels },
                point_cloud: &[],
                imu_samples: &f.imu_samples,
                metric_scale_hint: None,
            };
            let tel = graph
                .tick_stereo(&input, Some(&f.right_pixels))
                .ok()
                .unwrap_or_else(|| unreachable!());
            total_tracks += u64::from(tel.match_count);
            total_inliers += u64::from(tel.vo_inlier_count);
        }
        assert!(graph.drain().is_ok());
        let after = dhat::HeapStats::get();
        let (vi_init, _, _, _) = graph.certivio_stats();
        let (sba_lms, sba_obs, sba_solves) = graph.global_sba_stats();
        let kf_count = graph.pose_graph_keyframe_poses().len();

        let delta_blocks = after.total_blocks.saturating_sub(before.total_blocks);
        let delta_bytes = after.total_bytes.saturating_sub(before.total_bytes);
        assert_eq!(
            delta_blocks, 0,
            "CertiVIO v6.0 A6 hot path + GlobalSparseBa drain allocated {delta_blocks} heap blocks ({delta_bytes} bytes); expected 0"
        );
        assert_eq!(
            delta_bytes, 0,
            "CertiVIO v6.0 A6 hot path + GlobalSparseBa drain allocated {delta_bytes} heap bytes; expected 0"
        );
        assert!(
            total_tracks > 400
                && total_inliers > 300
                && vi_init
                && kf_count >= 6
                && sba_lms > 0
                && sba_obs > 0
                && sba_solves >= 1,
            "A6 hot path did not exercise full VI+FEJ+GlobalSparseBa: tracks={total_tracks}, inliers={total_inliers}, vi_init={vi_init}, kf_count={kf_count}, sba={sba_lms}/{sba_obs}/{sba_solves}"
        );
    }

    // 4. Deterministic 4-thread pure-stdlib worker pool steady-state dispatch must allocate 0 B
    {
        let pool = rp_vision::DeterministicPool::new(4, 752, 480);
        let before = dhat::HeapStats::get();
        for _ in 0..200_u64 {
            pool.ping_zero_alloc();
        }
        let after = dhat::HeapStats::get();
        let delta_blocks = after.total_blocks.saturating_sub(before.total_blocks);
        let delta_bytes = after.total_bytes.saturating_sub(before.total_bytes);
        assert_eq!(
            delta_blocks, 0,
            "DeterministicPool::ping_zero_alloc allocated {delta_blocks} blocks ({delta_bytes} bytes); expected 0"
        );
        assert_eq!(
            delta_bytes, 0,
            "DeterministicPool::ping_zero_alloc allocated {delta_bytes} bytes; expected 0"
        );
    }
}
