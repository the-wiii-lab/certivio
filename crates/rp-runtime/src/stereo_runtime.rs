use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{self, JoinHandle};

use rp_domain::{FrameInput, FrameTelemetry, PinholeRadTan, Pose3, TrackingState};
use rp_vision::{
    AsyncPgCompleted, AsyncPgDispatch, StereoKltRequest, detect_fast9_on_undistorted_scratch,
    estimate_stereo_klt_pose, track_klt_forward_backward, triangulate_stereo_keypoints,
};

use crate::graph::{PerceptionGraph, TaskNodeSpec};

pub const STATIC_DAG_NODES: &[TaskNodeSpec] = &[
    TaskNodeSpec { id: "clock_ingest", kind: "RobotClock::advance", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "undistort_rectify", kind: "UndistortLut / Bouguet StereoRectifier", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "pyramid_klt", kind: "3-Level Zero-Mean Pyramidal KLT + FB", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "imu_preint", kind: "Forster SO(3) Gyro Preintegration", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "stereo_pnp_ba", kind: "3-Residual Stereo PnP + 6-KF Schur Local BA", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "fast9_rbrief", kind: "detect_fast9_on_undistorted_scratch", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "spatial_match", kind: "match_descriptors_spatial", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "vo_ransac_8pt", kind: "estimate_relative_pose", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "icp_voxel_3d", kind: "register_icp_point_to_point|plane", zero_alloc_hotpath: true },
    TaskNodeSpec { id: "apriltag_36h11", kind: "AprilTagEngine::detect (opt-in)", zero_alloc_hotpath: false },
];

pub const STATIC_DAG_EDGES: &[(&str, &str)] = &[
    ("clock_ingest", "undistort_rectify"),
    ("clock_ingest", "imu_preint"),
    ("clock_ingest", "icp_voxel_3d"),
    ("undistort_rectify", "pyramid_klt"),
    ("undistort_rectify", "fast9_rbrief"),
    ("undistort_rectify", "apriltag_36h11"),
    ("imu_preint", "pyramid_klt"),
    ("imu_preint", "stereo_pnp_ba"),
    ("pyramid_klt", "stereo_pnp_ba"),
    ("fast9_rbrief", "spatial_match"),
    ("spatial_match", "vo_ransac_8pt"),
];

#[must_use]
pub fn static_dag_dot() -> String {
    use std::fmt::Write;
    let mut dot = String::from("digraph RoboPerceptStaticDAG {\n  rankdir=LR;\n");
    for node in STATIC_DAG_NODES {
        let style = if node.zero_alloc_hotpath {
            "shape=box,style=filled,fillcolor=\"#d9f2e6\""
        } else {
            "shape=box,style=dashed"
        };
        let _ = writeln!(dot, "  {} [label=\"{}\\n({})\",{}];", node.id, node.id, node.kind, style);
    }
    for (src, dst) in STATIC_DAG_EDGES {
        let _ = writeln!(dot, "  {src} -> {dst};");
    }
    dot.push_str("}\n");
    dot
}

#[derive(Debug)]
pub(crate) struct AsyncPgWorker {
    tx: Option<Sender<AsyncPgDispatch>>,
    rx: Receiver<AsyncPgCompleted>,
    handle: Option<JoinHandle<()>>,
    pub(crate) in_flight: bool,
    pub(crate) dispatched: u64,
    pub(crate) completed: u64,
}

impl AsyncPgWorker {
    pub(crate) fn spawn() -> Self {
        let (tx, job_rx) = channel::<AsyncPgDispatch>();
        let (res_tx, rx) = channel::<AsyncPgCompleted>();
        let handle = thread::spawn(move || {
            while let Ok(req) = job_rx.recv() {
                let out = req.execute_on_worker();
                if res_tx.send(out).is_err() {
                    break;
                }
            }
        });
        Self { tx: Some(tx), rx, handle: Some(handle), in_flight: false, dispatched: 0, completed: 0 }
    }

    pub(crate) fn try_poll(&mut self) -> Option<AsyncPgCompleted> {
        if !self.in_flight { return None; }
        match self.rx.try_recv() {
            Ok(done) => { self.in_flight = false; self.completed = self.completed.saturating_add(1); Some(done) }
            Err(_) => None,
        }
    }

    pub(crate) fn wait_in_flight(&mut self) -> Option<AsyncPgCompleted> {
        if !self.in_flight { return None; }
        self.in_flight = false;
        self.rx.recv().ok().inspect(|_| { self.completed = self.completed.saturating_add(1); })
    }

    pub(crate) fn dispatch(&mut self, req: AsyncPgDispatch) {
        if let Some(ref tx) = self.tx && tx.send(req).is_ok() {
            self.in_flight = true;
            self.dispatched = self.dispatched.saturating_add(1);
        }
    }
}

impl Drop for AsyncPgWorker {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() { let _ = h.join(); }
    }
}

impl PerceptionGraph {
    pub(crate) fn tick_stereo_legacy_kabsch(
        &mut self,
        input: &FrameInput<'_>,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        apriltag_count: u32,
    ) -> FrameTelemetry {
        detect_fast9_on_undistorted_scratch(self.config.feature, &mut self.scratch);

        let triangulated = triangulate_stereo_keypoints(
            &self.scratch.undistorted,
            &self.scratch.right_rectified,
            self.scratch.curr_keypoints.as_slice(),
            rect_intr,
            baseline_m,
            self.config.stereo,
            &mut self.scratch.curr_cloud,
        );

        let keypoint_count = self.scratch.curr_keypoints.len() as u32;

        if !self.has_prev_frame {
            self.scratch.swap_feature_history();
            self.scratch.swap_cloud_history();
            if let Some(ref mut prev_r) = self.prev_right_rectified {
                std::mem::swap(prev_r, &mut self.scratch.right_rectified);
            }
            self.has_prev_frame = true;
            return FrameTelemetry {
                timestamp: input.timestamp,
                frame_id: input.frame_id,
                tracking_state: TrackingState::Initializing,
                vo_pose: self.vo_world_pose,
                icp_pose: self.icp_world_pose,
                fused_pose: self.fused_world_pose,
                keypoint_count,
                match_count: 0,
                vo_inlier_count: 0,
                icp_inlier_count: triangulated as u32,
                icp_rmse_m: 0.0,
                apriltag_count,
            };
        }

        let klt_tracked = track_klt_forward_backward(self.config.klt, &mut self.scratch);

        let stereo_pose_res = self.prev_right_rectified.as_ref().and_then(|prev_r| {
            estimate_stereo_klt_pose(&StereoKltRequest {
                left_prev: &self.scratch.prev_undistorted,
                right_prev: prev_r,
                left_curr: &self.scratch.undistorted,
                right_curr: &self.scratch.right_rectified,
                prev_kps: self.scratch.prev_keypoints.as_slice(),
                curr_kps: self.scratch.klt_tracked_curr.as_slice(),
                valid_mask: &self.scratch.klt_valid_mask,
                rect_intrinsics: rect_intr,
                baseline_m,
                stereo_cfg: self.config.stereo,
                frame_id: input.frame_id,
                run_seed: self.config.vo.run_seed,
            })
        });

        let (tracking_state, vo_inliers) = if let Some((delta_rect, inliers)) = stereo_pose_res {
            let dt = delta_rect.translation().norm();
            let dr = delta_rect.rotation_error_rad(&Pose3::identity());
            if inliers >= 12 && dt < 0.18 && dr < 0.25 {
                let delta_body = self
                    .t_body_from_rect0
                    .compose(&delta_rect)
                    .compose(&self.t_body_from_rect0.inverse());
                self.vo_world_pose = self.vo_world_pose.compose(&delta_body);
                self.fused_world_pose = self.vo_world_pose;
                self.prev_stereo_delta = delta_body;
                (TrackingState::Tracking, inliers as u32)
            } else {
                self.prev_stereo_delta = Pose3::identity();
                (TrackingState::Degraded, inliers as u32)
            }
        } else {
            self.prev_stereo_delta = Pose3::identity();
            (TrackingState::Degraded, 0)
        };

        self.scratch.swap_feature_history();
        self.scratch.swap_cloud_history();
        if let Some(ref mut prev_r) = self.prev_right_rectified {
            std::mem::swap(prev_r, &mut self.scratch.right_rectified);
        }

        FrameTelemetry {
            timestamp: input.timestamp,
            frame_id: input.frame_id,
            tracking_state,
            vo_pose: self.vo_world_pose,
            icp_pose: self.icp_world_pose,
            fused_pose: self.fused_world_pose,
            keypoint_count,
            match_count: klt_tracked as u32,
            vo_inlier_count: vo_inliers,
            icp_inlier_count: triangulated as u32,
            icp_rmse_m: 0.0,
            apriltag_count,
        }
    }

    /// Zero-allocation single-camera-drop `cam1`-fallback bridge executed when `cam0` drops
    /// a frame (`input.gray_pixels.is_empty()`) while calibrated `cam1` delivers a valid image.
    pub(crate) fn tick_stereo_cam1_fallback(
        &mut self,
        input: &FrameInput<'_>,
        right_pixels: &[u8],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
    ) -> Result<FrameTelemetry, crate::RuntimeError> {
        let Some(ref rectifier) = self.stereo_rectifier else {
            return Err(crate::RuntimeError::StereoNotConfigured);
        };
        rectifier.right_lut.remap_into(
            right_pixels,
            input.width,
            input.height,
            &mut self.scratch.right_rectified,
        )?;
        self.scratch
            .curr_right_pyramid
            .build_from_l0(&self.scratch.right_rectified);
        if let Some(ref prev_r) = self.prev_right_rectified
            && self.local_map.cam1_bridge.has_prev_right
        {
            if self.local_map.cam1_bridge.cam0_dropped_streak == 0 {
                self.scratch.prev_right_pyramid.build_from_l0(prev_r);
            }
            let step_out = rp_vision::step_stereo_cam1_fallback(
                input.timestamp,
                prev_r,
                &self.scratch.prev_right_pyramid,
                &self.scratch.right_rectified,
                &self.scratch.curr_right_pyramid,
                input.imu_samples,
                rect_intr,
                baseline_m,
                self.config.klt,
                self.config.stereo_tracker,
                &mut self.local_map,
            );
            let body_pose = self
                .t_body_from_rect0
                .compose(&step_out.world_from_rect0)
                .compose(&self.t_body_from_rect0.inverse());
            self.vo_world_pose = body_pose;
            self.fused_world_pose = body_pose;
            self.last_mean_reproj_px = step_out.mean_reproj_px;
            self.last_active_tracks = step_out.active_tracks as usize;
            self.last_tick_tag = "cam1_bridge";
            if let Some(ref mut prev_r_mut) = self.prev_right_rectified {
                std::mem::swap(prev_r_mut, &mut self.scratch.right_rectified);
            }
            std::mem::swap(
                &mut self.scratch.prev_right_pyramid,
                &mut self.scratch.curr_right_pyramid,
            );
            return Ok(FrameTelemetry {
                timestamp: input.timestamp,
                frame_id: input.frame_id,
                tracking_state: step_out.tracking_state,
                vo_pose: self.vo_world_pose,
                icp_pose: self.icp_world_pose,
                fused_pose: self.fused_world_pose,
                keypoint_count: self.scratch.curr_keypoints.len() as u32,
                match_count: step_out.active_tracks,
                vo_inlier_count: step_out.pnp_inliers,
                icp_inlier_count: 0,
                icp_rmse_m: 0.0,
                apriltag_count: 0,
            });
        }
        Ok(FrameTelemetry {
            timestamp: input.timestamp,
            frame_id: input.frame_id,
            tracking_state: TrackingState::Degraded,
            vo_pose: self.vo_world_pose,
            icp_pose: self.icp_world_pose,
            fused_pose: self.fused_world_pose,
            keypoint_count: 0,
            match_count: 0,
            vo_inlier_count: 0,
            icp_inlier_count: 0,
            icp_rmse_m: 0.0,
            apriltag_count: 0,
        })
    }

    #[must_use]
    pub const fn cam1_bridge_frames(&self) -> u64 {
        self.local_map.cam1_bridge.total_cam1_bridge_frames
    }

    #[must_use]
    pub const fn neko_dual_cert(&self) -> rp_vision::NekoDualCertificate {
        self.local_map.certivio.last_pg_dual_cert
    }

    #[must_use]
    pub const fn cert_viba_cert(&self) -> rp_vision::CertViBaCertificate {
        self.local_map.certivio.cert_viba.last_cert
    }

    #[must_use]
    pub const fn last_cert_bound_sigma_m(&self) -> f64 {
        self.local_map.certivio.cert_bound.last_step.phys_sigma_m
    }

    #[must_use]
    pub fn last_cert_bound_info_mat_w(&self) -> [[f64; 3]; 3] {
        let m = self.local_map.certivio.cert_bound.last_step.info_matrix_w;
        [
            [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
            [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
            [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
        ]
    }

    #[must_use]
    pub fn cert_bound_stats(&self) -> (f64, f64, f64, u64) {
        let b = &self.local_map.certivio.cert_bound;
        (
            b.mean_radius_mm(),
            b.quantile_radius_mm(0.50),
            b.quantile_radius_mm(0.90),
            b.blackout_steps,
        )
    }

    #[must_use]
    pub fn cert_bound_aci_stats(&self) -> (f64, f64) {
        let b = &self.local_map.certivio.cert_bound;
        (b.aci_mean_kappa(), b.aci_self_sup_cov_pct())
    }

    #[must_use]
    pub const fn neuro_live_loop_stats(&self) -> (u64, u64, u64, u64, u64) {
        let f = &self.local_map.certivio.neuro_firewall;
        (
            f.live_neural_loops_proposed,
            f.live_neural_loops_accepted,
            f.live_neural_loops_rejected_geo,
            f.live_neural_loops_rejected_pcm,
            f.live_frame_alerts,
        )
    }

    #[must_use]
    pub const fn neuro_firewall_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        let f = &self.local_map.certivio.neuro_firewall;
        (
            f.total_inferences,
            f.total_proposals,
            f.accepted_proposals,
            f.rejected_kinematic,
            f.rejected_epipolar,
            f.rejected_pcm_gnc + f.rejected_dual,
        )
    }

    #[must_use]
    pub const fn last_tick_tag(&self) -> &'static str {
        self.last_tick_tag
    }

    #[must_use]
    pub const fn last_conformal_sigma_m(&self) -> f64 {
        self.local_map.certivio.conformal.last_sigma_m
    }

    #[must_use]
    pub fn conformal_stats(&self) -> (f64, f64, f64, f64) {
        let c = &self.local_map.certivio.conformal;
        (
            c.mean_gamma(),
            c.self_sup_coverage_pct(),
            c.quantile_sigma_mm(0.50),
            c.quantile_sigma_mm(0.90),
        )
    }

    #[must_use]
    pub fn certivio_vi_params(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let g = self.local_map.certivio.gravity_w;
        let bg = self.local_map.certivio.bg;
        let ba = self.local_map.certivio.ba;
        ([g.x, g.y, g.z], [bg.x, bg.y, bg.z], [ba.x, ba.y, ba.z])
    }

    #[must_use]
    pub fn pose_graph_loop_edges(&self) -> Vec<(usize, usize)> {
        self.local_map
            .certivio
            .pose_graph
            .edges_slice()
            .iter()
            .filter(|e| e.is_loop)
            .map(|e| (usize::from(e.from_idx), usize::from(e.to_idx)))
            .collect()
    }

    /// Exports post-loop-closure globally optimized body-frame keyframe poses (cold path only).
    #[must_use]
    pub fn pose_graph_keyframe_poses(&self) -> Vec<rp_domain::StampedPose> {
        let t_bc = self.t_body_from_rect0;
        let t_cb = t_bc.inverse();
        self.local_map
            .certivio
            .pose_graph
            .nodes_slice()
            .iter()
            .filter(|n| n.valid && n.timestamp.raw() > 0)
            .map(|n| rp_domain::StampedPose {
                timestamp: n.timestamp,
                frame_id: rp_domain::FrameId::new(n.kf_id),
                pose: t_bc.compose(&n.t_wc).compose(&t_cb),
            })
            .collect()
    }

    #[must_use]
    pub const fn certivio_stats(&self) -> (bool, u64, u64, u64) {
        (
            self.local_map.certivio.vi_initialized,
            self.local_map.certivio.degeneracy_frames,
            self.local_map.certivio.place_db.total_verified_loops,
            self.local_map.certivio.pose_graph.total_optimizations,
        )
    }

    #[must_use]
    pub fn certivio_cert_stats(&self) -> (u64, u64, u64, f64, f64, usize) {
        let cv = &self.local_map.certivio;
        (
            cv.place_db.photo_loop_db.total_direct_loops,
            cv.pcm.total_accepted,
            cv.pcm.total_rejected,
            cv.obs_cert.certified_ratio(),
            cv.obs_cert.mean_crlb_pos_mm(),
            cv.pcm.consistent_clique_size(),
        )
    }

    #[must_use]
    pub fn certivio_crlb_quantiles_mm(&self) -> (f64, f64) {
        let cert = &self.local_map.certivio.obs_cert;
        (cert.p50_crlb_pos_mm(), cert.p90_crlb_pos_mm())
    }

    #[must_use]
    pub const fn last_crlb_pos_m(&self) -> f64 {
        self.local_map.certivio.obs_cert.last_crlb_pos_m
    }

    #[must_use]
    pub const fn photo_diag_funnel(&self) -> [u64; 5] {
        self.local_map.certivio.place_db.photo_loop_db.diag_funnel
    }

    #[must_use]
    pub const fn brief_diag_funnel(&self) -> [u64; 8] {
        self.local_map.certivio.place_db.brief_diag_funnel
    }

    #[must_use]
    pub const fn submap_icp_funnel(&self) -> [u64; 6] {
        self.local_map.certivio.submap_icp.diag_funnel()
    }

    #[must_use]
    pub const fn submap_icp_best(&self) -> [f64; 6] {
        self.local_map.certivio.submap_icp.diag_best
    }

    #[must_use]
    pub const fn global_sba_stats(&self) -> (usize, usize, u64) {
        let sba = &self.local_map.certivio.global_sba;
        (
            sba.last_active_landmarks,
            sba.last_active_obs,
            sba.total_solves,
        )
    }

    #[must_use]
    pub const fn neko_slice_stats(&self) -> (u64, u64, u64, u8) {
        let ns = &self.local_map.neko_slice;
        (
            ns.total_quanta_executed,
            ns.total_kfs_sliced,
            ns.total_kfs_coalesced,
            ns.max_queue_depth,
        )
    }

    #[must_use]
    pub const fn neko_atlas_stats(&self) -> (u32, u32) {
        let pg = &self.local_map.certivio.pose_graph;
        (pg.atlas_splits, pg.atlas_merges)
    }

    #[must_use]
    pub fn epipolar_so3_stats(&self) -> (bool, [f64; 3], u64) {
        let ep = &self.local_map.certivio.epipolar_so3;
        let t = ep.theta_rad();
        (
            ep.active,
            [t.x * 1000.0, t.y * 1000.0, t.z * 1000.0],
            ep.total_updates(),
        )
    }

    #[must_use]
    pub const fn v14_physics_stats(&self) -> (usize, u64, u64, u64, isize) {
        let cv = &self.local_map.certivio;
        (
            cv.occ_mask.total_masked_cells,
            cv.occ_mask.total_purged_landmarks,
            cv.mono_pool.total_seeded,
            cv.mono_pool.total_promoted,
            cv.epipolar_calib.epipolar_dy_px(),
        )
    }

    #[must_use]
    pub const fn global_kf_count(&self) -> usize {
        self.local_map.certivio.pose_graph.node_count()
    }

    #[must_use]
    pub fn rectified_left_image(&self) -> &rp_domain::GrayImageBuf {
        &self.scratch.undistorted
    }

    #[must_use]
    pub fn place_db_ref(&self) -> &rp_vision::PlaceDb {
        &self.local_map.certivio.place_db
    }

    #[must_use]
    pub fn rectified_stereo_params(&self) -> (PinholeRadTan, f64) {
        self.stereo_rectifier
            .as_ref()
            .map_or((self.config.intrinsics, 0.11), |r| {
                (r.rect_intrinsics, r.baseline_m)
            })
    }

    #[must_use]
    pub const fn cert_se3_cert(&self) -> rp_vision::CertSe3Certificate {
        self.local_map.certivio.cert_se3.last_cert
    }

    #[must_use]
    pub const fn cert_ba_se3_cert(&self) -> rp_vision::CertBaSe3Certificate {
        self.local_map.certivio.cert_ba_se3.last_cert
    }

    #[must_use]
    pub const fn epipolar_so3_active_frames(&self) -> u64 {
        self.local_map.certivio.epipolar_so3.active_frames()
    }

    #[must_use]
    pub const fn blur_klt_stats(&self) -> (u64, u64) {
        let ep = &self.local_map.certivio.epipolar_so3;
        (ep.blur_active_frames, ep.blur_rescued_tracks)
    }

    #[must_use]
    pub fn live_neuro_proposal_log(&self) -> &[rp_vision::neuro_place::LiveNeuroProposalRecord] {
        &self.local_map.certivio.place_db.neuro_vpr.proposal_log
    }

    /// Returns the certified 6-DoF `CertBA-SE3` trajectory in body/IMU coordinates (offline eval).
    #[must_use]
    pub fn cert_ba_se3_certified_poses_body(&self) -> Vec<Pose3> {
        let tb = self.t_body_from_rect0;
        let tb_inv = tb.inverse();
        self.local_map
            .certivio
            .cert_ba_se3
            .certified_poses()
            .into_iter()
            .map(|p_wc| tb.compose(&p_wc).compose(&tb_inv))
            .collect()
    }

    /// Exports the full normalized `CertBA-SE3` snapshot for independent external verification.
    #[must_use]
    pub fn cert_ba_se3_export_snapshot(&self) -> Option<rp_vision::CertBaProblemSnapshot> {
        self.local_map
            .certivio
            .cert_ba_se3
            .export_problem_snapshot()
    }

    /// Exhaustive capacity-accounted pre-allocated static arena footprint in bytes across every
    /// `PerceptionGraph` subsystem (certifiers, SBA, LSH/neural/photometric DBs, `NekoSlice`
    /// snapshots, `WorldMap`, rectification LUTs, image scratch, and deterministic worker pool).
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        let local_map_bytes = self.local_map.static_arena_bytes();
        let scratch_bytes = self.scratch.static_arena_bytes();
        let lut_bytes = self.undistort_lut.static_arena_bytes()
            + self
                .stereo_rectifier
                .as_ref()
                .map_or(0, rp_vision::StereoRectifier::static_arena_bytes);
        let right_prev_bytes = self
            .prev_right_rectified
            .as_ref()
            .map_or(0, |img| img.as_slice().len());
        let pool_bytes = self.pool.static_arena_bytes();
        local_map_bytes + scratch_bytes + lut_bytes + right_prev_bytes + pool_bytes
    }

    #[must_use]
    pub fn clone_audit_sba_local(&self, max_span: usize) -> rp_vision::GlobalSparseBa {
        self.local_map
            .certivio
            .global_sba
            .clone_local_odometry_only(max_span)
    }

    #[must_use]
    pub fn clone_pre_sba_state(
        &self,
    ) -> Option<(
        rp_vision::PoseGraph,
        rp_vision::GlobalSparseBa,
        PinholeRadTan,
        f64,
        Pose3,
        Vec<rp_domain::TimestampNs>,
    )> {
        let rect = self.stereo_rectifier.as_ref()?;
        let n = self.local_map.certivio.pose_graph.node_count();
        let ts = self.local_map.certivio.pose_graph.nodes_slice()[..n]
            .iter()
            .map(|nd| nd.timestamp)
            .collect();
        Some((
            self.local_map.certivio.pose_graph.clone(),
            self.local_map.certivio.global_sba.clone(),
            rect.rect_intrinsics,
            rect.baseline_m,
            self.t_body_from_rect0,
            ts,
        ))
    }

    #[must_use]
    pub fn clone_audit_backend(
        &self,
    ) -> (
        rp_vision::PoseGraph,
        rp_vision::PcmLoopFilter,
        rp_vision::CertBoundEnvelope,
        Pose3,
    ) {
        (
            self.local_map.certivio.pose_graph.clone(),
            self.local_map.certivio.pcm.clone(),
            self.local_map.certivio.cert_bound,
            self.t_body_from_rect0,
        )
    }
}
