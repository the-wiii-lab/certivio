use rp_domain::{
    AprilTagDetection, DomainError, FrameInput, FrameTelemetry, GrayImageBuf, Keypoint,
    PinholeRadTan, Point3d, Pose3, StereoCalibration, TrackingState,
};
use rp_vision::{
    AprilTagEngine, CompactPgJob, DeterministicPool, FeatureConfig, IcpConfig, KltConfig,
    LocalMapState, StereoConfig, StereoPipelineMode, StereoRectifier, StereoTrackInputs,
    StereoTrackerConfig, UndistortLut, VisionError, VisionScratch, VoConfig,
    detect_fast9_corners_only_with_pool, detect_fast9_on_undistorted_scratch,
    estimate_relative_pose, match_descriptors_spatial, register_icp_point_to_plane,
    register_icp_point_to_point, step_stereo_commit_keyframe_with_pool, step_stereo_track_and_pnp,
};
use thiserror::Error;

use crate::clock::{ClockMode, RobotClock};
use crate::stereo_runtime::AsyncPgWorker;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Domain(#[from] DomainError),
    #[error(transparent)]
    Vision(#[from] VisionError),
    #[error("invalid pipeline lifecycle transition from {from:?} during {action}")]
    InvalidLifecycle {
        from: GraphLifecycle,
        action: &'static str,
    },
    #[error("stereo tick called without stereo rectifier configured")]
    StereoNotConfigured,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphLifecycle {
    Configured,
    Running,
    Drained,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcpMode {
    PointToPoint,
    PointToPlane,
}

#[derive(Debug, Clone, Copy)]
pub struct TaskNodeSpec {
    pub id: &'static str,
    pub kind: &'static str,
    pub zero_alloc_hotpath: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GraphConfig {
    pub intrinsics: PinholeRadTan,
    pub feature: FeatureConfig,
    pub vo: VoConfig,
    pub icp: IcpConfig,
    pub icp_mode: IcpMode,
    pub klt: KltConfig,
    pub stereo: StereoConfig,
    pub stereo_tracker: StereoTrackerConfig,
    pub stereo_calib: Option<StereoCalibration>,
    pub enable_apriltag: bool,
    pub apriltag_size_m: f64,
    pub clock_mode: ClockMode,
    /// Deterministic worker threads (`0` = auto-detect up to 4 cores, `1` = single-threaded).
    pub worker_threads: usize,
}

impl GraphConfig {
    #[must_use]
    pub fn euroc_default(clock_mode: ClockMode) -> Self {
        Self {
            intrinsics: PinholeRadTan::euroc_cam0_default(),
            feature: FeatureConfig::default(),
            vo: VoConfig::default(),
            icp: IcpConfig::default(),
            icp_mode: IcpMode::PointToPoint,
            klt: KltConfig::default(),
            stereo: StereoConfig::default(),
            stereo_tracker: StereoTrackerConfig::default(),
            stereo_calib: None,
            enable_apriltag: false,
            apriltag_size_m: 0.16,
            clock_mode,
            worker_threads: 0,
        }
    }
}

#[derive(Debug)]
pub struct PerceptionGraph {
    pub(crate) config: GraphConfig,
    lifecycle: GraphLifecycle,
    clock: RobotClock,
    pub(crate) undistort_lut: UndistortLut,
    pub(crate) stereo_rectifier: Option<StereoRectifier>,
    pub(crate) prev_right_rectified: Option<GrayImageBuf>,
    pub(crate) scratch: VisionScratch,
    pub(crate) local_map: LocalMapState,
    pub(crate) pool: DeterministicPool,
    apriltag_engine: Option<AprilTagEngine>,
    async_pg: Option<AsyncPgWorker>,
    frame_tick_counter: usize,
    pub(crate) has_prev_frame: bool,
    pub(crate) vo_world_pose: Pose3,
    pub(crate) icp_world_pose: Pose3,
    pub(crate) fused_world_pose: Pose3,
    prev_icp_delta: Pose3,
    pub(crate) prev_stereo_delta: Pose3,
    pub(crate) t_body_from_rect0: Pose3,
    pub(crate) last_mean_reproj_px: f64,
    pub(crate) last_active_tracks: usize,
    pub(crate) last_tick_tag: &'static str,
}

impl PerceptionGraph {
    pub fn build(config: GraphConfig) -> Result<Self, RuntimeError> {
        let stereo_rectifier = if let Some(sc) = config.stereo_calib {
            Some(StereoRectifier::build(
                config.intrinsics,
                sc.cam1_intrinsics,
                sc.t_body_from_cam0,
                sc.t_body_from_cam1,
            )?)
        } else {
            None
        };

        let undistort_lut = if let Some(ref rect) = stereo_rectifier {
            rect.left_lut.clone()
        } else {
            UndistortLut::build(config.intrinsics)
        };

        let effective_intr = stereo_rectifier
            .as_ref()
            .map_or(config.intrinsics, |r| r.rect_intrinsics);
        let scratch = VisionScratch::new(effective_intr)?;

        let prev_right_rectified = if stereo_rectifier.is_some() {
            Some(GrayImageBuf::new(
                effective_intr.width(),
                effective_intr.height(),
            )?)
        } else {
            None
        };

        let apriltag_engine = if config.enable_apriltag {
            Some(AprilTagEngine::new(
                effective_intr.width(),
                effective_intr.height(),
                config.apriltag_size_m,
            )?)
        } else {
            None
        };

        let t_body_from_rect0 = stereo_rectifier
            .as_ref()
            .map_or_else(Pose3::identity, |r| r.t_body_from_rect0);

        let eff_w = effective_intr.width();
        let eff_h = effective_intr.height();
        let local_map = LocalMapState::new_with_dims(t_body_from_rect0, eff_w, eff_h);
        let pool = if config.worker_threads == 0 {
            DeterministicPool::auto_detect(eff_w, eff_h)
        } else {
            DeterministicPool::new(config.worker_threads, eff_w, eff_h)
        };
        if let Some(ref rect) = stereo_rectifier {
            pool.set_luts(rect.left_lut.clone(), Some(rect.right_lut.clone()));
        } else {
            pool.set_luts(undistort_lut.clone(), None);
        }

        let async_pg = config
            .stereo_tracker
            .async_os_pg_bench
            .then(AsyncPgWorker::spawn);

        Ok(Self {
            config,
            lifecycle: GraphLifecycle::Configured,
            clock: RobotClock::new(config.clock_mode),
            undistort_lut,
            stereo_rectifier,
            prev_right_rectified,
            scratch,
            local_map,
            pool,
            apriltag_engine,
            async_pg,
            frame_tick_counter: 0,
            has_prev_frame: false,
            vo_world_pose: Pose3::identity(),
            icp_world_pose: Pose3::identity(),
            fused_world_pose: Pose3::identity(),
            prev_icp_delta: Pose3::identity(),
            prev_stereo_delta: Pose3::identity(),
            t_body_from_rect0,
            last_mean_reproj_px: 0.0,
            last_active_tracks: 0,
            last_tick_tag: "init",
        })
    }

    pub fn start(&mut self) -> Result<(), RuntimeError> {
        match self.lifecycle {
            GraphLifecycle::Configured | GraphLifecycle::Drained => {
                self.pool.ping_zero_alloc();
                self.lifecycle = GraphLifecycle::Running;
                Ok(())
            }
            GraphLifecycle::Running => Err(RuntimeError::InvalidLifecycle {
                from: self.lifecycle,
                action: "start",
            }),
        }
    }

    /// Flushes `NekoSlice` and runs pre-SBA atlas/loop preparation ONLY (stopping right before
    /// final Global SBA / CertBA-SE3) for controlled finalization payoff & basin-recovery benchmarks.
    pub fn drain_to_pre_sba(&mut self) -> Result<(), RuntimeError> {
        match self.lifecycle {
            GraphLifecycle::Running => {
                if self.config.stereo_tracker.mode == StereoPipelineMode::CertiVioGlobalLoop
                    && let Some(ref rect) = self.stereo_rectifier
                {
                    self.local_map.flush_neko_slice(
                        rect.rect_intrinsics,
                        rect.baseline_m,
                        self.config.stereo,
                        self.config.stereo_tracker,
                        Some(&self.pool),
                    );
                    self.local_map.certivio.prepare_pre_sba(
                        rect.rect_intrinsics,
                        rect.baseline_m,
                        self.config.stereo_tracker.pnp,
                    );
                }
                self.lifecycle = GraphLifecycle::Drained;
                Ok(())
            }
            other => Err(RuntimeError::InvalidLifecycle {
                from: other,
                action: "drain_to_pre_sba",
            }),
        }
    }

    pub fn enable_pg_job_recording(&mut self) {
        self.local_map.certivio.pose_graph.job_recorder = Some(Vec::new());
    }

    pub fn take_recorded_pg_jobs(&mut self) -> Vec<CompactPgJob> {
        self.local_map
            .certivio
            .pose_graph
            .job_recorder
            .take()
            .unwrap_or_default()
    }

    #[must_use]
    pub fn async_pg_stats(&self) -> (u64, u64) {
        self.async_pg
            .as_ref()
            .map_or((0, 0), |w| (w.dispatched, w.completed))
    }

    pub fn drain(&mut self) -> Result<(), RuntimeError> {
        match self.lifecycle {
            GraphLifecycle::Running => {
                if self.config.stereo_tracker.mode == StereoPipelineMode::CertiVioGlobalLoop
                    && let Some(ref rect) = self.stereo_rectifier
                {
                    if let Some(ref mut worker) = self.async_pg {
                        for _ in 0..2048 {
                            if let Some(done) = worker.wait_in_flight() {
                                let _ = self.local_map.commit_async_pg(done);
                            }
                            if let Some(req) = self.local_map.take_pending_pg_async() {
                                worker.dispatch(req);
                                continue;
                            }
                            if self.local_map.neko_slice.is_idle() {
                                break;
                            }
                            let _ = self.local_map.step_neko_slice_quantum(
                                rect.rect_intrinsics,
                                rect.baseline_m,
                                self.config.stereo,
                                self.config.stereo_tracker,
                                Some(&self.pool),
                            );
                        }
                    }
                    self.local_map.flush_neko_slice(
                        rect.rect_intrinsics,
                        rect.baseline_m,
                        self.config.stereo,
                        self.config.stereo_tracker,
                        Some(&self.pool),
                    );
                    self.local_map.certivio.finalize_global_ba(
                        rect.rect_intrinsics,
                        rect.baseline_m,
                        self.config.stereo_tracker.pnp,
                    );
                }
                self.lifecycle = GraphLifecycle::Drained;
                Ok(())
            }
            other => Err(RuntimeError::InvalidLifecycle {
                from: other,
                action: "drain",
            }),
        }
    }

    pub fn reset(&mut self) {
        self.clock.reset();
        self.has_prev_frame = false;
        self.vo_world_pose = Pose3::identity();
        self.icp_world_pose = Pose3::identity();
        self.fused_world_pose = Pose3::identity();
        self.prev_icp_delta = Pose3::identity();
        self.prev_stereo_delta = Pose3::identity();
        self.last_mean_reproj_px = 0.0;
        self.last_active_tracks = 0;
        self.local_map.reset();
        self.scratch.prev_keypoints.clear();
        self.scratch.curr_keypoints.clear();
        self.scratch.prev_descriptors.clear();
        self.scratch.curr_descriptors.clear();
        self.scratch.prev_cloud.clear();
        self.scratch.curr_cloud.clear();
        self.scratch.matches.clear();
        self.scratch.apriltags.clear();
        self.lifecycle = GraphLifecycle::Configured;
    }

    pub fn tick(&mut self, input: &FrameInput<'_>) -> Result<FrameTelemetry, RuntimeError> {
        if self.lifecycle != GraphLifecycle::Running {
            return Err(RuntimeError::InvalidLifecycle {
                from: self.lifecycle,
                action: "tick",
            });
        }

        let _dt_ns = self.clock.advance(input.timestamp)?;
        self.local_map.certivio.pose_graph.current_frame_idx = self.frame_tick_counter;
        self.frame_tick_counter = self.frame_tick_counter.saturating_add(1);

        self.undistort_lut.remap_into(
            input.gray_pixels,
            input.width,
            input.height,
            &mut self.scratch.undistorted,
        )?;

        detect_fast9_on_undistorted_scratch(self.config.feature, &mut self.scratch);

        self.scratch.apriltags.clear();
        if let Some(ref mut tag_engine) = self.apriltag_engine {
            tag_engine.detect(
                &self.scratch.undistorted,
                self.config.intrinsics,
                &mut self.scratch.apriltags,
            )?;
        }

        self.scratch.curr_cloud.clear();
        for &pt in input.point_cloud {
            if self.scratch.curr_cloud.push(pt).is_err() {
                break;
            }
        }

        let keypoint_count = self.scratch.curr_keypoints.len() as u32;
        let apriltag_count = self.scratch.apriltags.len() as u32;

        if !self.has_prev_frame {
            self.scratch.swap_feature_history();
            self.scratch.swap_cloud_history();
            self.has_prev_frame = true;
            return Ok(FrameTelemetry {
                timestamp: input.timestamp,
                frame_id: input.frame_id,
                tracking_state: TrackingState::Initializing,
                vo_pose: self.vo_world_pose,
                icp_pose: self.icp_world_pose,
                fused_pose: self.fused_world_pose,
                keypoint_count,
                match_count: 0,
                vo_inlier_count: 0,
                icp_inlier_count: 0,
                icp_rmse_m: 0.0,
                apriltag_count,
            });
        }

        match_descriptors_spatial(
            input.width,
            input.height,
            self.config.feature,
            &mut self.scratch,
        );
        let match_count = self.scratch.matches.len() as u32;

        let icp_res = if !self.scratch.prev_cloud.is_empty() && !self.scratch.curr_cloud.is_empty()
        {
            match self.config.icp_mode {
                IcpMode::PointToPoint => register_icp_point_to_point(
                    self.prev_icp_delta,
                    self.config.icp,
                    &mut self.scratch,
                ),
                IcpMode::PointToPlane => register_icp_point_to_plane(
                    self.prev_icp_delta,
                    self.config.icp,
                    &mut self.scratch,
                ),
            }
        } else {
            rp_vision::IcpResult {
                delta_pose: Pose3::identity(),
                inlier_count: 0,
                rmse_m: 0.0,
                iterations: 0,
                converged: false,
            }
        };

        let icp_valid = icp_res.inlier_count >= self.config.icp.min_inliers;
        if icp_valid {
            self.icp_world_pose = self.icp_world_pose.compose(&icp_res.delta_pose);
            self.prev_icp_delta = icp_res.delta_pose;
        }

        let scale_for_vo = input.metric_scale_hint.unwrap_or_else(|| {
            if icp_valid {
                icp_res.delta_pose.translation().norm()
            } else {
                0.05
            }
        });

        let vo_res = estimate_relative_pose(
            self.config.intrinsics,
            input.frame_id,
            self.config.vo,
            scale_for_vo,
            &mut self.scratch,
        );
        if vo_res.valid {
            self.vo_world_pose = self.vo_world_pose.compose(&vo_res.delta_pose);
        }

        let tracking_state = if icp_valid {
            self.fused_world_pose = self.icp_world_pose;
            TrackingState::Tracking
        } else if vo_res.valid {
            self.fused_world_pose = self.vo_world_pose;
            TrackingState::Degraded
        } else {
            TrackingState::Lost
        };

        self.scratch.swap_feature_history();
        self.scratch.swap_cloud_history();

        Ok(FrameTelemetry {
            timestamp: input.timestamp,
            frame_id: input.frame_id,
            tracking_state,
            vo_pose: self.vo_world_pose,
            icp_pose: self.icp_world_pose,
            fused_pose: self.fused_world_pose,
            keypoint_count,
            match_count,
            vo_inlier_count: vo_res.inlier_count as u32,
            icp_inlier_count: icp_res.inlier_count as u32,
            icp_rmse_m: icp_res.rmse_m,
            apriltag_count,
        })
    }

    pub fn tick_stereo(
        &mut self,
        input: &FrameInput<'_>,
        right_gray_pixels: Option<&[u8]>,
    ) -> Result<FrameTelemetry, RuntimeError> {
        if self.lifecycle != GraphLifecycle::Running {
            return Err(RuntimeError::InvalidLifecycle {
                from: self.lifecycle,
                action: "tick_stereo",
            });
        }
        let Some(ref rectifier) = self.stereo_rectifier else {
            return Err(RuntimeError::StereoNotConfigured);
        };
        let rect_intr = rectifier.rect_intrinsics;
        let baseline_m = rectifier.baseline_m;

        let _dt_ns = self.clock.advance(input.timestamp)?;
        self.local_map.certivio.pose_graph.current_frame_idx = self.frame_tick_counter;
        self.frame_tick_counter = self.frame_tick_counter.saturating_add(1);

        if input.width != rectifier.left_lut.width() || input.height != rectifier.left_lut.height()
        {
            return Err(RuntimeError::Vision(VisionError::DimensionMismatch {
                expected_w: rectifier.left_lut.width(),
                expected_h: rectifier.left_lut.height(),
                actual_w: input.width,
                actual_h: input.height,
            }));
        }
        if input.gray_pixels.is_empty()
            && let Some(right_px) = right_gray_pixels
        {
            return self.tick_stereo_cam1_fallback(input, right_px, rect_intr, baseline_m);
        }
        let has_right = right_gray_pixels.is_some();
        let is_legacy_kabsch =
            self.config.stereo_tracker.mode == StereoPipelineMode::FrameToFrameKabsch;
        if is_legacy_kabsch {
            self.pool.rectify_stereo_pair(
                &rectifier.left_lut,
                &rectifier.right_lut,
                input.gray_pixels,
                right_gray_pixels,
                &mut self.scratch.undistorted,
                &mut self.scratch.right_rectified,
            );
        } else {
            self.pool.rectify_and_pyramid_stereo_pair(
                &rectifier.left_lut,
                &rectifier.right_lut,
                input.gray_pixels,
                right_gray_pixels,
                &mut self.scratch.undistorted,
                &mut self.scratch.right_rectified,
                &mut self.scratch.curr_pyramid,
            );
        }

        self.scratch.apriltags.clear();
        if let Some(ref mut tag_engine) = self.apriltag_engine {
            tag_engine.detect(
                &self.scratch.undistorted,
                rect_intr,
                &mut self.scratch.apriltags,
            )?;
        }
        let apriltag_count = self.scratch.apriltags.len() as u32;

        if is_legacy_kabsch {
            return Ok(self.tick_stereo_legacy_kabsch(
                input,
                rect_intr,
                baseline_m,
                apriltag_count,
            ));
        }

        if has_right
            && self.local_map.cam1_bridge.cam0_dropped_streak > 0
            && self.local_map.cam1_bridge.has_prev_right
            && let Some(ref prev_r) = self.prev_right_rectified
        {
            self.scratch
                .curr_right_pyramid
                .build_from_l0(&self.scratch.right_rectified);
            rp_vision::compute_cam1_return_rescue(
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
        }

        let right_opt = has_right.then_some(&self.scratch.right_rectified);
        let mut step_out = {
            let step_in = StereoTrackInputs {
                timestamp: input.timestamp,
                prev_left_l0: &self.scratch.prev_undistorted,
                prev_left_half: &self.scratch.prev_pyramid,
                curr_left_l0: &self.scratch.undistorted,
                curr_left_half: &self.scratch.curr_pyramid,
                curr_right_l0: right_opt,
                imu_samples: input.imu_samples,
                rect_intr,
                baseline_m,
                klt_cfg: self.config.klt,
                stereo_cfg: self.config.stereo,
                feat_cfg: self.config.feature,
                tracker_cfg: self.config.stereo_tracker,
                pool: Some(&self.pool),
            };
            step_stereo_track_and_pnp(&step_in, &mut self.local_map)
        };

        // Run adaptive FAST-9 corner detection ONLY on keyframes (~12% of frames)
        if step_out.need_keyframe {
            self.last_tick_tag = "kf";
            detect_fast9_corners_only_with_pool(
                self.config.feature,
                &mut self.scratch,
                Some(&self.pool),
            );
            let right_kf = has_right.then_some(&self.scratch.right_rectified);
            let (refined_wc, added) = step_stereo_commit_keyframe_with_pool(
                &self.scratch.undistorted,
                right_kf,
                Some(&self.scratch.curr_pyramid),
                self.scratch.curr_keypoints.as_slice(),
                rect_intr,
                baseline_m,
                self.config.stereo,
                self.config.stereo_tracker,
                step_out.pnp_valid,
                &mut self.local_map,
                Some(&self.pool),
            );
            step_out.world_from_rect0 = refined_wc;
            if step_out.tracking_state == TrackingState::Initializing {
                step_out.active_tracks = added as u32;
                step_out.stereo_triangulated = added as u32;
            }
        } else if self.config.stereo_tracker.mode == StereoPipelineMode::CertiVioGlobalLoop {
            if let Some(ref mut worker) = self.async_pg {
                if let Some(done) = worker.try_poll() {
                    let _ = self.local_map.commit_async_pg(done);
                }
                if !worker.in_flight
                    && let Some(req) = self.local_map.take_pending_pg_async()
                {
                    worker.dispatch(req);
                }
            }
            let ran_q = self.local_map.step_neko_slice_quantum(
                rect_intr,
                baseline_m,
                self.config.stereo,
                self.config.stereo_tracker,
                Some(&self.pool),
            );
            if let Some(ref mut worker) = self.async_pg
                && !worker.in_flight
                && let Some(req) = self.local_map.take_pending_pg_async()
            {
                worker.dispatch(req);
            }
            self.last_tick_tag = if ran_q {
                self.local_map.neko_slice.last_quantum_tag
            } else {
                "track_idle"
            };
            step_out.world_from_rect0 = self.local_map.world_from_rect0;
        } else {
            self.last_tick_tag = "track_idle";
        }

        // Exact conjugation from rectified left camera frame to body/IMU frame
        let body_pose = self
            .t_body_from_rect0
            .compose(&step_out.world_from_rect0)
            .compose(&self.t_body_from_rect0.inverse());
        self.vo_world_pose = body_pose;
        self.fused_world_pose = body_pose;
        self.last_mean_reproj_px = step_out.mean_reproj_px;
        self.last_active_tracks = step_out.active_tracks as usize;

        self.local_map.export_active_map_and_keypoints(
            &mut self.scratch.curr_keypoints,
            &mut self.scratch.curr_cloud,
        );

        self.local_map.cam1_bridge.snapshot_from_left_step(
            &self.local_map.world_from_rect0,
            &self.local_map.landmarks,
            rect_intr,
            baseline_m,
            has_right,
        );
        if has_right && let Some(ref mut prev_r) = self.prev_right_rectified {
            std::mem::swap(prev_r, &mut self.scratch.right_rectified);
        }
        let keypoint_count = self.scratch.curr_keypoints.len() as u32;
        self.scratch.swap_feature_history();
        self.scratch.swap_cloud_history();
        self.has_prev_frame = true;

        Ok(FrameTelemetry {
            timestamp: input.timestamp,
            frame_id: input.frame_id,
            tracking_state: step_out.tracking_state,
            vo_pose: self.vo_world_pose,
            icp_pose: self.icp_world_pose,
            fused_pose: self.fused_world_pose,
            keypoint_count,
            match_count: step_out.active_tracks,
            vo_inlier_count: step_out.pnp_inliers,
            icp_inlier_count: step_out.stereo_triangulated,
            icp_rmse_m: 0.0,
            apriltag_count,
        })
    }

    #[must_use]
    pub const fn lifecycle(&self) -> GraphLifecycle {
        self.lifecycle
    }

    #[must_use]
    pub const fn clock(&self) -> &RobotClock {
        &self.clock
    }

    #[must_use]
    pub const fn config(&self) -> &GraphConfig {
        &self.config
    }

    #[must_use]
    pub const fn last_mean_reproj_px(&self) -> f64 {
        self.last_mean_reproj_px
    }

    #[must_use]
    pub const fn world_map_stats(&self) -> (usize, u64, u64) {
        (
            self.local_map.world_map.len(),
            self.local_map.world_map.total_anchor_locks,
            self.local_map.world_map.total_reobs_inliers,
        )
    }

    #[must_use]
    pub fn effective_intrinsics(&self) -> PinholeRadTan {
        self.stereo_rectifier
            .as_ref()
            .map_or(self.config.intrinsics, |r| r.rect_intrinsics)
    }

    #[must_use]
    pub fn last_undistorted_pixels(&self) -> &[u8] {
        self.scratch.prev_undistorted.as_slice()
    }

    #[must_use]
    pub fn last_keypoints(&self) -> &[Keypoint] {
        self.scratch.prev_keypoints.as_slice()
    }

    #[must_use]
    pub fn last_point_cloud(&self) -> &[Point3d] {
        self.scratch.prev_cloud.as_slice()
    }

    #[must_use]
    pub fn last_apriltags(&self) -> &[AprilTagDetection] {
        self.scratch.apriltags.as_slice()
    }
}
