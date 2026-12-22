pub mod apriltag;
pub(crate) mod arena_accounting;
pub mod atlas_merger;
pub mod blur_klt;
pub mod cam1_bridge;
pub mod cert_ba_export;
pub(crate) mod cert_ba_schur;
pub mod cert_ba_se3;
pub(crate) mod cert_ba_solve;
pub mod cert_bound;
pub mod cert_pcm;
pub mod cert_se3;
pub mod cert_viba;
pub mod certivio;
pub mod epipolar_manifold;
pub mod error;
pub mod features;
pub mod fp_verify;
pub mod global_ba;
pub mod global_sba;
pub(crate) mod global_sba_ops;
pub(crate) mod global_sba_pcg;
pub mod icp;
pub mod imu;
pub mod imu_se23;
pub mod klt;
pub mod local_ba;
pub mod local_map;
pub mod mono_triang;
pub mod multiview_loop;
pub mod neko_conformal;
pub mod neko_dual;
pub(crate) mod neko_dual_ops;
pub mod neko_ldlt;
pub mod neko_slice;
pub mod neko_slice_fsm;
pub(crate) mod neko_slice_ops;
pub(crate) mod neko_slice_sync;
pub mod neuro_cert;
pub mod neuro_place;
pub(crate) mod neuro_weights;
pub mod parallel;
pub(crate) mod parallel_place;
pub mod parallel_vi;
pub(crate) mod parallel_world;
pub mod photo_loop;
pub mod photometric;
pub mod place_db;
pub mod pnp;
pub mod pose_graph;
pub mod pose_graph_ops;
pub mod pyramid;
pub mod scratch;
pub mod se3_ldlt;
pub(crate) mod se3_ldlt_ops;
pub(crate) mod se3_staircase;
pub mod stereo_match;
pub mod submap_icp;
pub(crate) mod submap_icp_ops;
pub mod undistort;
pub mod vi_ba;
pub mod vi_marg;
pub mod vo;
pub mod world_map;

pub use apriltag::{
    AprilTagEngine, estimate_planar_tag_pose, render_projected_tag36h11, tag36h11_grid_10x10,
};
pub use blur_klt::{
    BlurKinematics, BlurKltParams, compute_se3_blur_streak_px, track_point_forward_blur_rescue,
    track_single_level_forward_blur,
};
pub use cam1_bridge::{Cam1BridgeState, compute_cam1_return_rescue, step_stereo_cam1_fallback};
pub use cert_ba_export::{CertBaEdgeSnapshot, CertBaPairSnapshot, CertBaProblemSnapshot};
pub use cert_ba_schur::eval_perspective_huber_cost;
pub use cert_ba_se3::{
    CertBaSe3Certificate, CertBaSe3Certifier, CertBaWritebackStatus, CertGateKind,
    SyntheticStereoObs,
};
pub use cert_bound::{CertBoundConfig, CertBoundEnvelope, CertBoundStep};
pub use cert_pcm::{
    FEAT_ALL, FEAT_LIE_BLUR, FEAT_LIVE_NEURO, FEAT_SO3_EPIPOLAR, MAX_PCM_LOOPS,
    ObservabilityCertificate, ObservabilityStatus, PcmLoopEntry, PcmLoopFilter,
};
pub use cert_se3::{CertSe3Certificate, CertSe3Certifier};
pub use cert_viba::{
    CertViBaCertificate, CertViBaCertifier, CovisSchurEdge, MAX_COVIS_EDGES, gnc_tls_weight,
};
pub use certivio::CertiVioState;
pub use epipolar_manifold::{EpipolarWarpModel, So3EpipolarTracker};
pub use error::VisionError;
pub use features::{
    FeatureConfig, compute_brief_at, detect_fast9_and_describe, detect_fast9_corners_only_scratch,
    detect_fast9_corners_only_with_pool, detect_fast9_on_undistorted_scratch, match_descriptors,
    match_descriptors_spatial,
};
pub use global_ba::{
    GlobalLoopBa, MAX_GLOBAL_LOOP_FACTORS, minimal_gravity_alignment, ransac_1pt_stereo_given_rot,
    ransac_gravity_2pt_or_kabsch_reproj, solve_2pt_gravity_se3, solve_3pt_gravity_mono_pnp,
    warp_point_by_rotation,
};
pub use global_sba::{GlobalSparseBa, MAX_SBA_LMS, MAX_SBA_OBS, SbaLandmark, SbaObs};
pub use icp::{IcpConfig, IcpResult, register_icp_point_to_plane, register_icp_point_to_point};
pub use imu::{ImuPreintegrationResult, ImuPreintegrator};
pub use imu_se23::{
    GRAVITY_MAGNITUDE_M_S2, ImuNoiseParams, PreintegratedImu, ViInitResult,
    eval_imu_factor_cam_frame, initialize_vi_from_stereo_window,
};
pub use klt::{
    KltConfig, StereoConfig, StereoKltRequest, estimate_stereo_klt_pose,
    track_klt_forward_backward, triangulate_stereo_keypoints,
};
pub use local_ba::{
    KeyframeEntry, KfObservation, LOCAL_BA_MAX_KFS, LocalBaConfig, LocalBaScratch,
    MAX_MAP_LANDMARKS, MapLandmark, run_local_bundle_adjustment,
};
pub use local_map::{
    LocalMapState, StereoPipelineMode, StereoStepOutput, StereoTrackInputs, StereoTrackerConfig,
    step_stereo_commit_keyframe, step_stereo_commit_keyframe_with_pool, step_stereo_track_and_pnp,
};
pub use mono_triang::{
    MAX_MONO_TRACKS, MonoTrack, MonoTriangPool, OCC_GRID_CELLS, SelfOcclusionMask,
    triangulate_two_view_midpoint,
};
pub use multiview_loop::{MultiViewLoopMatch, MultiViewLoopMatcher};
pub use neko_conformal::{CONFORMAL_WINDOW, NekoConformalEnvelope};
pub use neko_dual::{NekoDualCertificate, NekoDualCertifier};
pub use neko_ldlt::{DualProofKind, SparseHermitianLdlt};
pub use neko_slice::{FrozenKfSnapshot, NekoSliceScheduler};
pub use neko_slice_sync::{AsyncPgCompleted, AsyncPgDispatch};
pub use neuro_cert::{FirewallVerdict, NeuroAdapterOutput, NeuroCertFirewall, NeuroSensorContext};
pub use neuro_place::{
    LiveNeuroPlaceEngine, NEURO_PLACE_BYTES, NEURO_PLACE_DIM, NEURO_PLACE_GRID_H,
    NEURO_PLACE_GRID_W, NEURO_PLACE_H1, NEURO_PLACE_IN, NEURO_PLACE_PARAMS, NeuroLoopVerifyScratch,
    NeuroPlaceEncoder, NeuroVprRing, verify_neural_loop_pair, verify_neural_loop_pair_with_scratch,
};
pub use parallel::{DeterministicPool, POOL_CHUNKS, TrackBatchParams, run_klt_stereo_slice};
pub use parallel_world::SpinParkBarrier;
pub use photo_loop::{DirectPhotoAlignResult, align_direct_photometric_loop, sym3_min_eigenvalue};
pub use photometric::{
    MAX_PHOTO_KFS, MAX_PHOTO_SEMI_PTS, PHOTO_H, PHOTO_LEN, PHOTO_W, PhotoKeyframe, PhotoLoopDb,
    PhotoSemiPt, PhotoThumbnail, PhotometricPlaceDb, shifted_zncc, shifted_zncc_with_shift,
};
pub use place_db::{LoopDetection, MAX_PLACE_FEATS, MAX_PLACE_KFS, PlaceDb, PlaceKeyframe};
pub use pnp::{
    MAX_PNP_OBS, PosePrior6D, StereoObservation, StereoPnpConfig, StereoPnpResult,
    solve_stereo_pnp_gn, solve_stereo_pnp_gn_with_prior,
};
pub use pose_graph::{MAX_PG_EDGES, MAX_PG_NODES, PoseGraph, PoseGraphEdge, PoseGraphNode};
pub use pose_graph_ops::CompactPgJob;
pub use pyramid::{
    PyramidHalfLevels, downsample_2x, track_point_pyramidal_fb, track_point_pyramidal_fb_warped,
};
pub use scratch::{GridMatchScratch, VOXEL_TABLE_SIZE, VisionScratch, VoxelHashScratch};
pub use stereo_match::{OnlineEpipolarCalib, stereo_disparity_zncc_lr};
pub use submap_icp::{SubmapIcpCloser, SubmapLoopResult};
pub use undistort::{StereoRectifier, UndistortLut};
pub use vi_ba::{
    KeyframeViState, VI_BA_MAX_DIM, ViBaConfig, ViBaScratch, run_visual_inertial_local_ba,
    run_visual_inertial_local_ba_with_prior,
};
pub use vi_marg::{MARG_MAX_KEEP_DIM, ViMargPrior};
pub use vo::{VoConfig, VoStepResult, estimate_relative_pose, normalized_eight_point_essential};
pub use world_map::{MAX_WORLD_MAP_LANDMARKS, WorldLandmark, WorldMap, WorldMapMatch};

#[cfg(test)]
mod tests {
    use nalgebra::{Point3, Rotation3, UnitQuaternion, Vector3};
    use rp_domain::{DeterministicRng, FrameId, PinholeRadTan, Point3d, Pose3};

    use super::*;

    #[test]
    fn icp_recovers_rigid_se3_transform_with_outliers() {
        let intrinsics = PinholeRadTan::euroc_cam0_default();
        let mut scratch = VisionScratch::new(intrinsics).ok();
        assert!(scratch.is_some());
        let Some(ref mut sc) = scratch else {
            return;
        };

        let mut rng = DeterministicRng::from_seed(42, FrameId::new(1));
        let gt_rot = UnitQuaternion::from_euler_angles(0.05, -0.08, 0.12);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(
            *gt_rot.to_rotation_matrix().matrix(),
            Vector3::new(0.18, -0.11, 0.07),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);

        let inv_gt = gt_pose.inverse();

        for i in 0..400_usize {
            let x = (rng.next_f64_unit() - 0.5) * 6.0;
            let y = (rng.next_f64_unit() - 0.5) * 6.0;
            let z = 2.0 + rng.next_f64_unit() * 4.0;
            let pt_prev = Point3::new(x, y, z);
            let _ = sc
                .prev_cloud
                .push(Point3d::new(pt_prev.x, pt_prev.y, pt_prev.z));

            let mut pt_curr = inv_gt.transform_point(pt_prev);
            if i % 10 == 0 {
                pt_curr.x += 2.5;
            }
            let _ = sc
                .curr_cloud
                .push(Point3d::new(pt_curr.x, pt_curr.y, pt_curr.z));
        }

        let res = register_icp_point_to_point(Pose3::identity(), IcpConfig::default(), sc);
        assert!(res.converged, "ICP did not converge: {res:?}");
        assert!(res.inlier_count >= 300);
        let t_err = res.delta_pose.translation_error_m(&gt_pose);
        let r_err = res.delta_pose.rotation_error_rad(&gt_pose);
        assert!(t_err < 2e-3, "translation error too large: {t_err}");
        assert!(r_err < 2e-3, "rotation error too large: {r_err}");
    }

    #[test]
    fn vo_eight_point_recovers_relative_rotation_and_translation_direction() {
        let intrinsics = PinholeRadTan::euroc_cam0_default();
        let mut scratch = VisionScratch::new(intrinsics).ok();
        assert!(scratch.is_some());
        let Some(ref mut sc) = scratch else {
            return;
        };

        let rot = Rotation3::from_euler_angles(0.03, -0.06, 0.02);
        let gt_delta = Pose3::from_rotation_matrix_and_translation(
            *rot.matrix(),
            Vector3::new(0.25, -0.05, 0.10),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        let c2_from_c1 = gt_delta.inverse();
        let true_scale = gt_delta.translation().norm();

        let mut rng = DeterministicRng::from_seed(99, FrameId::new(2));
        for _ in 0..80 {
            let p1 = Point3::new(
                (rng.next_f64_unit() - 0.5) * 4.0,
                (rng.next_f64_unit() - 0.5) * 3.0,
                3.0 + rng.next_f64_unit() * 5.0,
            );
            let p2 = c2_from_c1.transform_point(p1);
            if let (Some((u1, v1)), Some((u2, v2))) = (
                intrinsics.project_pinhole(p1),
                intrinsics.project_pinhole(p2),
            ) {
                let idx = sc.prev_keypoints.len() as u16;
                let _ = sc.prev_keypoints.push(rp_domain::Keypoint {
                    x: u1 as f32,
                    y: v1 as f32,
                    response: 100.0,
                });
                let _ = sc.curr_keypoints.push(rp_domain::Keypoint {
                    x: u2 as f32,
                    y: v2 as f32,
                    response: 100.0,
                });
                let _ = sc.matches.push(rp_domain::FeatureMatch {
                    prev_idx: idx,
                    curr_idx: idx,
                    distance: 0,
                });
            }
        }

        let res = estimate_relative_pose(
            intrinsics,
            FrameId::new(2),
            VoConfig::default(),
            true_scale,
            sc,
        );
        assert!(res.valid, "VO failed: {res:?}");
        assert!(res.inlier_count >= 50);
        let r_err = res.delta_pose.rotation_error_rad(&gt_delta);
        let t_err = res.delta_pose.translation_error_m(&gt_delta);
        assert!(r_err < 1e-3, "rotation err={r_err}");
        assert!(t_err < 2e-3, "translation err={t_err}");
    }

    #[test]
    fn planar_apriltag_pose_recovers_synthetic_projection() {
        let intrinsics = PinholeRadTan::euroc_cam0_default();
        let tag_size = 0.20;
        let half = 0.5 * tag_size;
        let gt_rot = Rotation3::from_euler_angles(0.1, -0.15, 0.2);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(
            *gt_rot.matrix(),
            Vector3::new(0.12, -0.08, 1.6),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);

        let obj = [
            Point3::new(-half, -half, 0.0),
            Point3::new(half, -half, 0.0),
            Point3::new(half, half, 0.0),
            Point3::new(-half, half, 0.0),
        ];
        let mut corners = [[0.0_f64; 2]; 4];
        for (i, pt) in obj.into_iter().enumerate() {
            let p_cam = gt_pose.transform_point(pt);
            let proj = intrinsics.project_pinhole(p_cam);
            assert!(proj.is_some());
            if let Some((u, v)) = proj {
                corners[i] = [u, v];
            }
        }

        let est = estimate_planar_tag_pose(&corners, intrinsics, tag_size);
        assert!(est.is_some());
        if let Some(p) = est {
            assert!(p.translation_error_m(&gt_pose) < 1e-3);
            assert!(p.rotation_error_rad(&gt_pose) < 1e-3);
        }
    }

    #[test]
    fn apriltag_engine_detects_real_projected_tag36h11_and_recovers_6dof_pose() {
        let intrinsics = PinholeRadTan::new(
            640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        .ok()
        .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
        let tag_size_m = 0.24;
        let rot = Rotation3::from_euler_angles(0.08, -0.12, 0.15);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(
            *rot.matrix(),
            Vector3::new(0.05, -0.04, 1.25),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);

        let mut img = rp_domain::GrayImageBuf::new(640, 480)
            .ok()
            .unwrap_or_else(|| unreachable!());
        img.as_mut_slice().fill(130);
        assert!(render_projected_tag36h11(
            1, gt_pose, tag_size_m, intrinsics, &mut img
        ));

        let mut engine = AprilTagEngine::new(640, 480, tag_size_m)
            .ok()
            .unwrap_or_else(|| unreachable!());
        let mut out = rp_domain::BoundedVec::with_capacity(rp_domain::MAX_APRILTAGS);
        assert!(engine.detect(&img, intrinsics, &mut out).is_ok());
        assert_eq!(out.len(), 1, "expected Tag36h11 ID 1 to be detected");
        let det = out.as_slice()[0];
        assert_eq!(det.id.raw(), 1);
        assert!(det.pose_in_camera.is_some());
        if let Some(est_pose) = det.pose_in_camera {
            let t_err = est_pose.translation_error_m(&gt_pose);
            let r_err_deg = est_pose.rotation_error_rad(&gt_pose).to_degrees();
            assert!(
                t_err < 0.03,
                "AprilTag 6-DoF translation err too high: {t_err} m"
            );
            assert!(
                r_err_deg < 3.0,
                "AprilTag 6-DoF rotation err too high: {r_err_deg} deg"
            );
        }
    }

    #[test]
    fn icp_point_to_plane_recovers_planar_room_transform() {
        let intrinsics = PinholeRadTan::euroc_cam0_default();
        let mut scratch = VisionScratch::new(intrinsics)
            .ok()
            .unwrap_or_else(|| unreachable!());

        let gt_rot = UnitQuaternion::from_euler_angles(0.03, -0.04, 0.05);
        let gt_pose = Pose3::from_rotation_matrix_and_translation(
            *gt_rot.to_rotation_matrix().matrix(),
            Vector3::new(0.08, -0.06, 0.05),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        let inv_gt = gt_pose.inverse();

        let mut pts = Vec::new();
        for a in -6..=6 {
            for b in -6..=6 {
                let u = f64::from(a) * 0.25;
                let v = f64::from(b) * 0.25;
                pts.push(Point3::new(u, v, 3.0));
                pts.push(Point3::new(u, -1.5, 2.0 + (v + 1.5) * 0.5));
                pts.push(Point3::new(2.0, u, 2.0 + (v + 1.5) * 0.5));
            }
        }
        for p in pts {
            let _ = scratch.prev_cloud.push(Point3d::new(p.x, p.y, p.z));
            let q = inv_gt.transform_point(p);
            let _ = scratch.curr_cloud.push(Point3d::new(q.x, q.y, q.z));
        }

        let p2p_cfg = IcpConfig {
            voxel_size_m: 0.22,
            ..IcpConfig::default()
        };
        let res = register_icp_point_to_plane(Pose3::identity(), p2p_cfg, &mut scratch);
        assert!(res.inlier_count >= 200);
        let t_err = res.delta_pose.translation_error_m(&gt_pose);
        let r_err = res.delta_pose.rotation_error_rad(&gt_pose);
        assert!(t_err < 5e-3, "Point-to-Plane translation err={t_err}");
        assert!(r_err < 5e-3, "Point-to-Plane rotation err={r_err}");
    }

    #[test]
    fn stereo_pnp_recovers_exact_pose_under_pixel_noise_and_outliers() {
        let intr = PinholeRadTan::euroc_cam0_default();
        let baseline_m = 0.11;
        let gt_rot = Rotation3::from_euler_angles(0.06, -0.09, 0.11);
        let gt_t_cw = Pose3::from_rotation_matrix_and_translation(
            *gt_rot.matrix(),
            Vector3::new(-0.18, 0.09, 0.14),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);

        let mut rng = DeterministicRng::from_seed(1337, FrameId::new(7));
        let mut obs = Vec::new();
        for i in 0..80_usize {
            let p_w = Point3::new(
                (rng.next_f64_unit() - 0.5) * 4.5,
                (rng.next_f64_unit() - 0.5) * 3.0,
                2.0 + rng.next_f64_unit() * 4.5,
            );
            let p_c = gt_t_cw.transform_point(p_w);
            if let Some((u, v)) = intr.project_pinhole(p_c) {
                let noise_u = (rng.next_f64_unit() - 0.5) * 0.4;
                let noise_v = (rng.next_f64_unit() - 0.5) * 0.4;
                let noise_r = (rng.next_f64_unit() - 0.5) * 0.4;
                let u_r = intr.fx() * (p_c.x - baseline_m) / p_c.z + intr.cx();
                // Inject 15% gross outliers
                let outlier = if i % 7 == 0 { 28.0 } else { 0.0 };
                obs.push(StereoObservation {
                    landmark_idx: i as u16,
                    world_pt: p_w,
                    u_left: u + noise_u + outlier,
                    v_left: v + noise_v - outlier * 0.5,
                    u_right: u_r + noise_r,
                    has_stereo: true,
                    weight: 1.0,
                });
            }
        }

        let mut mask = vec![0_u8; obs.len()];
        let res = solve_stereo_pnp_gn(
            &obs,
            Pose3::identity(),
            intr,
            baseline_m,
            None,
            StereoPnpConfig::default(),
            &mut mask,
        );
        assert!(res.valid, "Stereo PnP failed: {res:?}");
        assert!(res.inlier_count >= 55, "inliers={}", res.inlier_count);
        let t_err = res.t_cam_from_world.translation_error_m(&gt_t_cw);
        let r_err_deg = res
            .t_cam_from_world
            .rotation_error_rad(&gt_t_cw)
            .to_degrees();
        assert!(t_err < 0.01, "Stereo PnP trans err too high: {t_err} m");
        assert!(
            r_err_deg < 0.25,
            "Stereo PnP rot err too high: {r_err_deg} deg"
        );
    }

    #[test]
    fn imu_preintegrator_removes_stationary_bias_and_integrates_rotation() {
        let mut imu = ImuPreintegrator::new(Pose3::identity());
        let bias = [0.005, -0.018, 0.077];
        let mut static_samples = Vec::new();
        for i in 0..40_u64 {
            static_samples.push(rp_domain::ImuSample {
                timestamp: rp_domain::TimestampNs::new(i * 5_000_000),
                gyro_rad_s: bias,
                accel_m_s2: [0.0, 0.0, 9.81],
            });
        }
        imu.observe_stationary_samples(&static_samples);
        assert!(imu.is_bias_initialized());
        assert!((imu.gyro_bias().z - 0.077).abs() < 1e-6);

        // Rotate at true 1.0 rad/s around Z for 0.1 s (20 samples @ 200 Hz)
        let mut rot_samples = Vec::new();
        let t0 = 1_000_000_000_u64;
        for i in 0..=20_u64 {
            rot_samples.push(rp_domain::ImuSample {
                timestamp: rp_domain::TimestampNs::new(t0 + i * 5_000_000),
                gyro_rad_s: [bias[0], bias[1], bias[2] + 1.0],
                accel_m_s2: [0.0, 0.0, 9.81],
            });
        }
        let res = imu.preintegrate_interval(
            rp_domain::TimestampNs::new(t0),
            rp_domain::TimestampNs::new(t0 + 100_000_000),
            &rot_samples,
        );
        assert!(res.valid);
        let rot_vec = rp_domain::so3_log(&res.delta_rot_body);
        assert!(
            (rot_vec.z - 0.1).abs() < 1e-4,
            "expected 0.1 rad, got {rot_vec:?}"
        );
    }

    #[test]
    fn schur_local_ba_reduces_pose_and_landmark_perturbation_error() {
        let intr = PinholeRadTan::euroc_cam0_default();
        let baseline_m = 0.11;
        let mut gt_kfs = [KeyframeEntry::default(); LOCAL_BA_MAX_KFS];
        for (i, slot) in gt_kfs.iter_mut().enumerate().take(4) {
            let t = (i as f64) * 0.25;
            let rot = Rotation3::from_euler_angles(0.02 * t, -0.04 * t, 0.05 * t);
            let t_wc = Pose3::from_rotation_matrix_and_translation(
                *rot.matrix(),
                Vector3::new(t, 0.08 * t, 0.03 * t),
            )
            .ok()
            .unwrap_or_else(Pose3::identity);
            *slot = KeyframeEntry {
                kf_id: (i + 1) as u64,
                t_cw: t_wc.inverse(),
                valid: true,
            };
        }

        let mut rng = DeterministicRng::from_seed(9001, FrameId::new(3));
        let mut landmarks = vec![MapLandmark::default(); MAX_MAP_LANDMARKS];
        let mut gt_pts = Vec::new();
        for lm in landmarks.iter_mut().take(60) {
            let p_w = Point3::new(
                (rng.next_f64_unit() - 0.5) * 3.5 + 0.4,
                (rng.next_f64_unit() - 0.5) * 2.5,
                2.5 + rng.next_f64_unit() * 3.5,
            );
            gt_pts.push(p_w);
            let mut kf_obs = [KfObservation::default(); LOCAL_BA_MAX_KFS];
            for k in 0..4 {
                let p_c = gt_kfs[k].t_cw.transform_point(p_w);
                if let Some((u, v)) = intr.project_pinhole(p_c) {
                    let u_r = intr.fx() * (p_c.x - baseline_m) / p_c.z + intr.cx();
                    kf_obs[k] = KfObservation {
                        kf_id: gt_kfs[k].kf_id,
                        u_left: u,
                        v_left: v,
                        u_right: u_r,
                        has_stereo: true,
                    };
                }
            }
            // Perturb landmark by ~2.5 cm
            let perturbed_pt = Point3::new(
                p_w.x + (rng.next_f64_unit() - 0.5) * 0.05,
                p_w.y + (rng.next_f64_unit() - 0.5) * 0.05,
                p_w.z + (rng.next_f64_unit() - 0.5) * 0.06,
            );
            *lm = MapLandmark {
                active: true,
                world_pt: perturbed_pt,
                kf_obs,
                ..MapLandmark::default()
            };
        }

        // Perturb free keyframe poses 1..4 by ~2 cm & 1 deg
        let mut noisy_kfs = gt_kfs;
        for k in 1..4 {
            let pert = rp_domain::se3_exp(&[0.012, -0.01, 0.015, 0.02, -0.018, 0.022]);
            noisy_kfs[k].t_cw = pert.compose(&gt_kfs[k].t_cw);
        }
        let err_before = noisy_kfs[3].t_cw.translation_error_m(&gt_kfs[3].t_cw);

        let mut ba_scratch = LocalBaScratch::new();
        let active_slots = [0_usize, 1, 2, 3];
        let iters = run_local_bundle_adjustment(
            &mut noisy_kfs,
            &active_slots,
            &mut landmarks,
            intr,
            baseline_m,
            LocalBaConfig::default(),
            &mut ba_scratch,
        );
        let err_after = noisy_kfs[3].t_cw.translation_error_m(&gt_kfs[3].t_cw);
        assert!(iters >= 1, "Local BA accepted 0 iterations");
        assert!(
            err_after < err_before * 0.15,
            "Local BA did not converge: before={err_before:.5} m, after={err_after:.5} m"
        );
    }

    #[test]
    fn world_map_deduplicates_nearby_landmarks_and_preserves_distinct_ones() {
        let mut img = rp_domain::GrayImageBuf::new(128, 128)
            .ok()
            .unwrap_or_else(|| unreachable!());
        for y in 0..128_usize {
            for x in 0..128_usize {
                let v = ((x * 7 + y * 13) ^ (x.wrapping_mul(y))) & 0xFF;
                img.as_mut_slice()[y * 128 + x] = v as u8;
            }
        }
        let kp = rp_domain::Keypoint {
            x: 64.0,
            y: 64.0,
            response: 50.0,
        };
        let mut wm = WorldMap::new();
        let cam = Point3::origin();
        let id0 = wm.insert_or_update(u16::MAX, Point3::new(0.0, 0.0, 2.0), cam, &img, kp, 1);
        assert_eq!(id0, 0);
        assert_eq!(wm.len(), 1);

        // Within 6 cm spatial dedup radius -> returns existing id 0 without inserting duplicate
        let id_dup = wm.insert_or_update(u16::MAX, Point3::new(0.02, 0.01, 2.01), cam, &img, kp, 2);
        assert_eq!(id_dup, 0);
        assert_eq!(wm.len(), 1);

        // Distinct point > 6 cm away -> creates slot 1
        let id1 = wm.insert_or_update(u16::MAX, Point3::new(0.50, 0.0, 2.0), cam, &img, kp, 3);
        assert_eq!(id1, 1);
        assert_eq!(wm.len(), 2);
    }

    #[test]
    fn gravity_tilt_prior_reduces_tilt_error_for_static_1g_accel() {
        let mut imu = ImuPreintegrator::new(Pose3::identity());
        let mut static_samples = Vec::new();
        for i in 0..30_u64 {
            static_samples.push(rp_domain::ImuSample {
                timestamp: rp_domain::TimestampNs::new(i * 5_000_000),
                gyro_rad_s: [0.0, 0.0, 0.0],
                accel_m_s2: [0.0, 0.0, 9.81],
            });
        }
        imu.observe_stationary_samples(&static_samples);

        let tilted = *Rotation3::from_euler_angles(0.08, -0.05, 0.40).matrix();
        let preint = ImuPreintegrationResult {
            delta_rot_body: nalgebra::Matrix3::identity(),
            delta_rot_rect0: nalgebra::Matrix3::identity(),
            mean_accel_body: Vector3::new(0.0, 0.0, 9.81),
            has_accel: true,
            dt_sec: 0.05,
            sample_count: 10,
            valid: true,
        };
        let corrected = imu.apply_gravity_tilt_prior(&tilted, &preint, 0.20);
        let z_before = tilted.transpose() * Vector3::z();
        let z_after = corrected.transpose() * Vector3::z();
        let tilt_before = z_before.z.clamp(-1.0, 1.0).acos();
        let tilt_after = z_after.z.clamp(-1.0, 1.0).acos();
        assert!(
            tilt_after < tilt_before * 0.85,
            "tilt did not decrease: before={tilt_before:.4} rad, after={tilt_after:.4} rad"
        );
    }
}
