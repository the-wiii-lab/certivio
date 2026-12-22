use nalgebra::{Matrix3, Vector3};
use rp_domain::{GrayImageBuf, ImuSample, PinholeRadTan, Pose3, TimestampNs, TrackingState};

use crate::global_ba::warp_point_by_rotation;
use crate::klt::KltConfig;
use crate::local_ba::{MAX_MAP_LANDMARKS, MapLandmark};
use crate::local_map::{LocalMapState, StereoPipelineMode, StereoStepOutput, StereoTrackerConfig};
use crate::pnp::{MAX_PNP_OBS, StereoObservation, solve_stereo_pnp_guarded};
use crate::pyramid::{PyramidHalfLevels, track_point_pyramidal_fb_warped};

/// Zero-allocation state for single-camera-drop fault-tolerant stereo bridging (`cam1`-fallback).
/// Preserves the last `cam0` world pose and right-camera epipolar tracks so that when `cam0`
/// drops frames due to hardware/bus contention (e.g., 414 dropped frames in `EuRoC` `V2_03`),
/// `cam1` bridges continuously at full 20 Hz using monocular `PnP` in the rectified `rect1` plane.
#[derive(Debug, Clone)]
pub struct Cam1BridgeState {
    pub right_tracks: Vec<(f32, f32, bool)>,
    pub prev_left_world_from_rect0: Pose3,
    pub cam0_dropped_streak: u32,
    pub total_cam1_bridge_frames: u64,
    pub has_prev_right: bool,
    pub pending_rescue: Option<(Pose3, usize, f64, bool)>,
}

impl Cam1BridgeState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            right_tracks: vec![(0.0_f32, 0.0_f32, false); MAX_MAP_LANDMARKS],
            prev_left_world_from_rect0: Pose3::identity(),
            cam0_dropped_streak: 0,
            total_cam1_bridge_frames: 0,
            has_prev_right: false,
            pending_rescue: None,
        }
    }

    pub fn reset(&mut self) {
        self.right_tracks.fill((0.0_f32, 0.0_f32, false));
        self.prev_left_world_from_rect0 = Pose3::identity();
        self.cam0_dropped_streak = 0;
        self.total_cam1_bridge_frames = 0;
        self.has_prev_right = false;
        self.pending_rescue = None;
    }

    /// Snapshots rectified right-camera coordinates after a normal `cam0` stereo step
    /// (`O(MAX_MAP_LANDMARKS)`, 0 heap allocs): uses exact matched `(last_u_right, last_v)` when
    /// stereo disparity succeeded and falls back to calibrated `T_rect1_rect0` projection of
    /// active 3D landmarks so `cam1` tracks all visible map points even on blurry/dark frames.
    pub fn snapshot_from_left_step(
        &mut self,
        world_from_rect0: &Pose3,
        landmarks: &[MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        has_right: bool,
    ) {
        self.prev_left_world_from_rect0 = *world_from_rect0;
        self.cam0_dropped_streak = 0;
        self.has_prev_right = has_right;
        let n = landmarks.len().min(self.right_tracks.len());
        if !has_right {
            for rt in &mut self.right_tracks[..n] {
                rt.2 = false;
            }
            return;
        }
        let t_rect1_from_rect0 = Pose3::from_rotation_matrix_and_translation(
            Matrix3::identity(),
            Vector3::new(-baseline_m, 0.0, 0.0),
        )
        .unwrap_or_else(|_| Pose3::identity());
        let t_rect1_w = t_rect1_from_rect0.compose(&world_from_rect0.inverse());
        let max_u = (rect_intr.width().saturating_sub(12)) as f64;
        let max_v = (rect_intr.height().saturating_sub(12)) as f64;
        for (rt, lm) in self.right_tracks[..n].iter_mut().zip(&landmarks[..n]) {
            if !lm.active {
                rt.2 = false;
            } else if lm.has_last_stereo && lm.last_u_right.is_finite() {
                *rt = (lm.last_u_right as f32, lm.last_v, true);
            } else if lm.track_len >= 2 {
                let p_r = t_rect1_w.transform_point(lm.world_pt);
                if p_r.z > 0.35
                    && let Some((ur, vr)) = rect_intr.project_pinhole(p_r)
                    && ur >= 12.0
                    && ur < max_u
                    && vr >= 12.0
                    && vr < max_v
                {
                    *rt = (ur as f32, vr as f32, true);
                } else {
                    rt.2 = false;
                }
            } else {
                rt.2 = false;
            }
        }
    }
}

impl Default for Cam1BridgeState {
    fn default() -> Self {
        Self::new()
    }
}

/// Executes one zero-allocation `cam1`-only monocular `PnP` + IMU bridge step in the rectified
/// `rect1` camera plane (`T_rect1_rect0 = Translation(-baseline_m, 0, 0)`) when `cam0` drops.
/// Keeps `prev_left` image buffers and `lm.last_u/v` untouched so the returning `cam0` frame
/// warps seamlessly from `prev_left_world_from_rect0` with fresh 50 ms pose & velocity.
#[allow(clippy::too_many_arguments)]
pub fn step_stereo_cam1_fallback(
    timestamp: TimestampNs,
    prev_right_l0: &GrayImageBuf,
    prev_right_half: &PyramidHalfLevels,
    curr_right_l0: &GrayImageBuf,
    curr_right_half: &PyramidHalfLevels,
    imu_samples: &[ImuSample],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    klt_cfg: KltConfig,
    tracker_cfg: StereoTrackerConfig,
    state: &mut LocalMapState,
) -> StereoStepOutput {
    let use_gyro = matches!(
        tracker_cfg.mode,
        StereoPipelineMode::LocalMapBaGyro
            | StereoPipelineMode::TightViSchurBa
            | StereoPipelineMode::CertiVioGlobalLoop
    );
    let use_se23 = matches!(
        tracker_cfg.mode,
        StereoPipelineMode::TightViSchurBa | StereoPipelineMode::CertiVioGlobalLoop
    );

    if !state.initialized {
        return StereoStepOutput {
            world_from_rect0: state.world_from_rect0,
            tracking_state: TrackingState::Initializing,
            active_tracks: 0,
            pnp_inliers: 0,
            stereo_triangulated: 0,
            mean_reproj_px: 0.0,
            need_keyframe: false,
            pnp_valid: false,
        };
    }

    let dt_sec = state.prev_timestamp.map_or(0.05, |prev_ts| {
        ((timestamp.raw().saturating_sub(prev_ts.raw())) as f64) * 1e-9
    });
    if use_se23 && let Some(prev_ts) = state.prev_timestamp {
        state
            .certivio
            .integrate_frame_imu(prev_ts, timestamp, imu_samples);
    }
    let preint = if use_gyro && let Some(prev_ts) = state.prev_timestamp {
        state
            .imu
            .preintegrate_interval(prev_ts, timestamp, imu_samples)
    } else {
        crate::imu::ImuPreintegrationResult {
            delta_rot_body: Matrix3::identity(),
            delta_rot_rect0: Matrix3::identity(),
            mean_accel_body: Vector3::zeros(),
            has_accel: false,
            dt_sec: 0.0,
            sample_count: 0,
            valid: false,
        }
    };

    let se23_pred = if use_se23 {
        state.certivio.predict_se23_pose(&state.world_from_rect0)
    } else {
        None
    };

    let pred_world_from_rect0 = if let Some((pred_wc, _, _)) = se23_pred {
        pred_wc
    } else if preint.valid {
        let pred_rot = state.world_from_rect0.rotation_matrix() * preint.delta_rot_rect0;
        let pred_t = state.world_from_rect0.translation()
            + state.world_from_rect0.rotation_matrix() * state.prev_delta_rect0.translation();
        Pose3::from_rotation_matrix_and_translation(pred_rot, pred_t)
            .unwrap_or_else(|_| state.world_from_rect0.compose(&state.prev_delta_rect0))
    } else {
        state.world_from_rect0.compose(&state.prev_delta_rect0)
    };

    // Rectified right camera shares identical rotation & intrinsics with left, shifted by -baseline_m along X
    let t_rect1_from_rect0 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(-baseline_m, 0.0, 0.0),
    )
    .unwrap_or_else(|_| Pose3::identity());
    let pred_t_rect1_w = t_rect1_from_rect0.compose(&pred_world_from_rect0.inverse());

    let delta_r_curr_from_prev = if preint.valid && state.imu.is_bias_initialized() {
        preint.delta_rot_rect0.transpose()
    } else if use_se23 && let Some(dr_rect) = state.certivio.bias_corrected_frame_delta_rot_rect0()
    {
        dr_rect.transpose()
    } else if preint.valid {
        preint.delta_rot_rect0.transpose()
    } else {
        state.prev_delta_rect0.rotation_matrix().transpose()
    };
    let has_gyro_rot = preint.valid
        || (use_se23
            && state
                .certivio
                .bias_corrected_frame_delta_rot_rect0()
                .is_some());
    let bwd_rot_warp = has_gyro_rot.then_some((rect_intr, delta_r_curr_from_prev.transpose()));

    let cam1_klt_cfg = KltConfig {
        fb_max_error_px: klt_cfg.fb_max_error_px.max(1.65),
        min_eigenvalue: klt_cfg.min_eigenvalue.min(3.5),
        ..klt_cfg
    };

    state.pnp_obs.clear();
    let mut tracked_count = 0_usize;
    let n = state
        .landmarks
        .len()
        .min(state.cam1_bridge.right_tracks.len());
    for (i, (rt, lm)) in state.cam1_bridge.right_tracks[..n]
        .iter_mut()
        .zip(&state.landmarks[..n])
        .enumerate()
    {
        let (ru, rv, valid_r) = *rt;
        if !lm.active || !valid_r {
            rt.2 = false;
            continue;
        }
        let (rx, ry) = if has_gyro_rot {
            warp_point_by_rotation(rect_intr, &delta_r_curr_from_prev, ru, rv)
        } else {
            (ru, rv)
        };
        let (x_init, y_init) = {
            let p_pred = pred_t_rect1_w.transform_point(lm.world_pt);
            if se23_pred.is_some()
                && p_pred.z > 0.25
                && let Some((pu, pv)) = rect_intr.project_pinhole(p_pred)
                && ((pu as f32 - rx).abs() + (pv as f32 - ry).abs()) < 45.0
            {
                (pu as f32, pv as f32)
            } else {
                (rx, ry)
            }
        };
        let Some((nx, ny)) = track_point_pyramidal_fb_warped(
            prev_right_l0,
            prev_right_half,
            curr_right_l0,
            curr_right_half,
            ru,
            rv,
            x_init,
            y_init,
            bwd_rot_warp,
            cam1_klt_cfg,
        ) else {
            rt.2 = false;
            continue;
        };
        *rt = (nx, ny, true);
        tracked_count += 1;
        if state.pnp_obs.len() < MAX_PNP_OBS {
            state.pnp_obs.push(StereoObservation {
                landmark_idx: i as u16,
                world_pt: lm.world_pt,
                u_left: f64::from(nx),
                v_left: f64::from(ny),
                u_right: 0.0,
                has_stereo: false,
                weight: if lm.is_anchored { 3.0 } else { 1.0 },
            });
        }
    }

    let gyro_prior_r_cw = if preint.valid && state.imu.is_bias_initialized() {
        Some(pred_t_rect1_w.rotation_matrix())
    } else {
        None
    };
    let pose_prior_6d = se23_pred.map(|(_, _, mut pr)| {
        pr.t_cw_prior = t_rect1_from_rect0.compose(&pr.t_cw_prior);
        pr.degeneracy_trans_crit *= 0.45;
        pr
    });
    let mut pnp_cfg = tracker_cfg.pnp;
    if !use_gyro {
        pnp_cfg.gyro_prior_weight = 0.0;
    }

    let prev_world_from_rect1 = state
        .world_from_rect0
        .compose(&t_rect1_from_rect0.inverse());
    let pred_world_from_rect1 = pred_world_from_rect0.compose(&t_rect1_from_rect0.inverse());
    let pnp_res = solve_stereo_pnp_guarded(
        &state.pnp_obs,
        pred_t_rect1_w,
        prev_world_from_rect1,
        pred_world_from_rect1,
        rect_intr,
        baseline_m,
        gyro_prior_r_cw,
        pose_prior_6d,
        pnp_cfg,
        &mut state.pnp_mask,
    );
    if pnp_res.degeneracy_active {
        state.certivio.degeneracy_frames = state.certivio.degeneracy_frames.saturating_add(1);
    }

    let mut tracking_state = TrackingState::Degraded;
    let mut pnp_accepted = false;
    let mut new_world_from_rect0 = pred_world_from_rect0;
    let has_trusted_gyro = se23_pred.is_some() || (preint.valid && state.imu.is_bias_initialized());
    if pnp_res.valid {
        let cand_wc = pnp_res
            .t_cam_from_world
            .inverse()
            .compose(&t_rect1_from_rect0);
        let delta_rect = state.world_from_rect0.relative_to(&cand_wc);
        let dt = delta_rect.translation().norm();
        let dr = delta_rect.rotation_error_rad(&Pose3::identity());
        let gyro_rot_ok =
            !has_trusted_gyro || cand_wc.rotation_error_rad(&pred_world_from_rect0) <= 0.25;
        let low_inl_ok = pnp_res.inlier_count >= 12
            || se23_pred.is_none()
            || cand_wc.translation_error_m(&pred_world_from_rect0) <= 0.22;
        if dt < 0.55 && dr < 0.55 && gyro_rot_ok && low_inl_ok {
            new_world_from_rect0 = cand_wc;
            state.prev_delta_rect0 = delta_rect;
            tracking_state = TrackingState::Tracking;
            pnp_accepted = true;
            for (idx, obs) in state.pnp_obs.iter().enumerate() {
                if state.pnp_mask[idx] == 0 {
                    state.cam1_bridge.right_tracks[usize::from(obs.landmark_idx)].2 = false;
                }
            }
            if use_gyro && preint.valid {
                state.imu.update_bias_from_visual_delta(
                    &preint,
                    &delta_rect.rotation_matrix(),
                    pnp_res.inlier_count,
                );
            }
        }
    }
    if !pnp_accepted && se23_pred.is_some() {
        state.prev_delta_rect0 = state.world_from_rect0.relative_to(&pred_world_from_rect0);
    }

    if use_se23 {
        let _ = state.certivio.obs_cert.record_frame(
            pnp_accepted,
            pnp_res.degeneracy_active,
            pnp_res.min_trans_info,
            pnp_res.mean_reproj_px,
        );
        let imu_vis_innov = if pnp_accepted && dt_sec > 0.005 && dt_sec <= 0.15 {
            se23_pred.map(|(pred_wc, _, _)| new_world_from_rect0.translation_error_m(&pred_wc))
        } else {
            None
        };
        let _ = state.certivio.conformal.predict_and_update(
            pnp_accepted,
            pnp_res.degeneracy_active,
            pnp_res.min_trans_info,
            pnp_res.mean_reproj_px,
            imu_vis_innov,
        );
        state.certivio.update_online_velocity(
            &state.world_from_rect0,
            &new_world_from_rect0,
            dt_sec,
            pnp_accepted,
            pnp_res.degeneracy_active,
            pnp_res.inlier_count,
        );
    }

    state.world_from_rect0 = new_world_from_rect0;
    state.prev_timestamp = Some(timestamp);
    state.frames_since_kf = state.frames_since_kf.saturating_add(1);
    state.cam1_bridge.cam0_dropped_streak = state.cam1_bridge.cam0_dropped_streak.saturating_add(1);
    state.cam1_bridge.total_cam1_bridge_frames =
        state.cam1_bridge.total_cam1_bridge_frames.saturating_add(1);

    StereoStepOutput {
        world_from_rect0: state.world_from_rect0,
        tracking_state,
        active_tracks: tracked_count as u32,
        pnp_inliers: pnp_res.inlier_count as u32,
        stereo_triangulated: 0,
        mean_reproj_px: pnp_res.mean_reproj_px,
        need_keyframe: false,
        pnp_valid: pnp_accepted,
    }
}

/// Read-only `50 ms` `cam1` epipolar rescue executed on a returning stereo frame immediately
/// after a `cam0` drop (`bridged_gap`): tracks `prev_right (50 ms) -> curr_right` without
/// mutating filter state or landmarks, storing a verified visual pose in `pending_rescue` to
/// warp `cam0`'s `100 ms` KLT search and rescue pose if `cam0` suffers motion-blur degradation.
#[allow(clippy::too_many_arguments)]
pub fn compute_cam1_return_rescue(
    timestamp: TimestampNs,
    prev_right_l0: &GrayImageBuf,
    prev_right_half: &PyramidHalfLevels,
    curr_right_l0: &GrayImageBuf,
    curr_right_half: &PyramidHalfLevels,
    imu_samples: &[ImuSample],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    klt_cfg: KltConfig,
    tracker_cfg: StereoTrackerConfig,
    state: &mut LocalMapState,
) {
    state.cam1_bridge.pending_rescue = None;
    if !state.initialized || state.cam1_bridge.cam0_dropped_streak == 0 {
        return;
    }
    let Some(prev_ts) = state.prev_timestamp else {
        return;
    };
    let dt_sec = ((timestamp.raw().saturating_sub(prev_ts.raw())) as f64) * 1e-9;
    let preint = state
        .imu
        .preintegrate_interval(prev_ts, timestamp, imu_samples);
    let pred_world_from_rect0 = if preint.valid {
        let pred_rot = state.world_from_rect0.rotation_matrix() * preint.delta_rot_rect0;
        let pred_t = if state.certivio.vi_initialized && dt_sec > 1e-4 && dt_sec <= 0.15 {
            state.world_from_rect0.translation()
                + state.certivio.curr_vel_w * dt_sec
                + 0.5 * state.certivio.gravity_w * dt_sec * dt_sec
        } else {
            state.world_from_rect0.translation()
                + state.world_from_rect0.rotation_matrix() * state.prev_delta_rect0.translation()
        };
        Pose3::from_rotation_matrix_and_translation(pred_rot, pred_t)
            .unwrap_or_else(|_| state.world_from_rect0.compose(&state.prev_delta_rect0))
    } else {
        state.world_from_rect0.compose(&state.prev_delta_rect0)
    };
    let t_rect1_from_rect0 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(-baseline_m, 0.0, 0.0),
    )
    .unwrap_or_else(|_| Pose3::identity());
    let pred_t_rect1_w = t_rect1_from_rect0.compose(&pred_world_from_rect0.inverse());
    let delta_r_curr_from_prev = if preint.valid {
        preint.delta_rot_rect0.transpose()
    } else {
        state.prev_delta_rect0.rotation_matrix().transpose()
    };
    let bwd_rot_warp = preint
        .valid
        .then_some((rect_intr, delta_r_curr_from_prev.transpose()));
    let cam1_klt_cfg = KltConfig {
        fb_max_error_px: klt_cfg.fb_max_error_px.max(1.65),
        min_eigenvalue: klt_cfg.min_eigenvalue.min(3.5),
        ..klt_cfg
    };

    state.pnp_obs.clear();
    let n = state
        .landmarks
        .len()
        .min(state.cam1_bridge.right_tracks.len());
    for (i, (&(ru, rv, valid_r), lm)) in state.cam1_bridge.right_tracks[..n]
        .iter()
        .zip(&state.landmarks[..n])
        .enumerate()
    {
        if !lm.active || !valid_r {
            continue;
        }
        let (rx, ry) = if preint.valid {
            warp_point_by_rotation(rect_intr, &delta_r_curr_from_prev, ru, rv)
        } else {
            (ru, rv)
        };
        let (x_init, y_init) = {
            let p_pred = pred_t_rect1_w.transform_point(lm.world_pt);
            if p_pred.z > 0.25
                && let Some((pu, pv)) = rect_intr.project_pinhole(p_pred)
                && ((pu as f32 - rx).abs() + (pv as f32 - ry).abs()) < 45.0
            {
                (pu as f32, pv as f32)
            } else {
                (rx, ry)
            }
        };
        let Some((nx, ny)) = track_point_pyramidal_fb_warped(
            prev_right_l0,
            prev_right_half,
            curr_right_l0,
            curr_right_half,
            ru,
            rv,
            x_init,
            y_init,
            bwd_rot_warp,
            cam1_klt_cfg,
        ) else {
            continue;
        };
        if state.pnp_obs.len() < MAX_PNP_OBS {
            state.pnp_obs.push(StereoObservation {
                landmark_idx: i as u16,
                world_pt: lm.world_pt,
                u_left: f64::from(nx),
                v_left: f64::from(ny),
                u_right: 0.0,
                has_stereo: false,
                weight: if lm.is_anchored { 3.0 } else { 1.0 },
            });
        }
    }
    if state.pnp_obs.len() < 6 {
        return;
    }
    let gyro_prior_r_cw = (preint.valid && state.imu.is_bias_initialized())
        .then_some(pred_t_rect1_w.rotation_matrix());
    let mut pr = crate::pnp::PosePrior6D::from_se23_prediction_with_elapsed(
        pred_t_rect1_w,
        dt_sec.clamp(0.02, 0.15),
        state.certivio.poor_elapsed_sec,
    );
    pr.degeneracy_trans_crit *= 0.45;
    let prev_world_from_rect1 = state
        .world_from_rect0
        .compose(&t_rect1_from_rect0.inverse());
    let pred_world_from_rect1 = pred_world_from_rect0.compose(&t_rect1_from_rect0.inverse());
    let pnp_res = solve_stereo_pnp_guarded(
        &state.pnp_obs,
        pred_t_rect1_w,
        prev_world_from_rect1,
        pred_world_from_rect1,
        rect_intr,
        baseline_m,
        gyro_prior_r_cw,
        state.certivio.vi_initialized.then_some(pr),
        tracker_cfg.pnp,
        &mut state.pnp_mask,
    );
    if !pnp_res.valid || pnp_res.inlier_count < 7 {
        return;
    }
    let cand_wc = pnp_res
        .t_cam_from_world
        .inverse()
        .compose(&t_rect1_from_rect0);
    let delta_rect = state.world_from_rect0.relative_to(&cand_wc);
    let dt = delta_rect.translation().norm();
    let dr = delta_rect.rotation_error_rad(&Pose3::identity());
    let rot_ok = !preint.valid || cand_wc.rotation_error_rad(&pred_world_from_rect0) <= 0.22;
    if dt < 0.45 && dr < 0.45 && rot_ok {
        state.cam1_bridge.pending_rescue = Some((
            cand_wc,
            pnp_res.inlier_count,
            pnp_res.mean_reproj_px,
            pnp_res.degeneracy_active,
        ));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_stereo_commit_keyframe(
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    candidates: &[rp_domain::Keypoint],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: crate::klt::StereoConfig,
    tracker_cfg: StereoTrackerConfig,
    pnp_valid: bool,
    state: &mut LocalMapState,
) -> (Pose3, usize) {
    crate::local_map::step_stereo_commit_keyframe_with_pool(
        left_l0,
        right_l0,
        None,
        candidates,
        rect_intr,
        baseline_m,
        stereo_cfg,
        tracker_cfg,
        pnp_valid,
        state,
        None,
    )
}

pub(crate) fn push_keyframe(state: &mut LocalMapState, t_cw: Pose3) -> usize {
    let slot = state.kf_head;
    let kf_id = state.next_kf_id;
    state.next_kf_id = state.next_kf_id.saturating_add(1);
    state.keyframes[slot] = crate::local_ba::KeyframeEntry {
        kf_id,
        t_cw,
        valid: true,
    };
    for lm in &mut state.landmarks {
        lm.kf_obs[slot] = crate::local_ba::KfObservation::default();
    }
    state.kf_head = (state.kf_head + 1) % crate::local_ba::LOCAL_BA_MAX_KFS;
    if state.kf_count < crate::local_ba::LOCAL_BA_MAX_KFS {
        state.kf_count += 1;
    }
    slot
}

pub(crate) fn collect_ordered_kf_slots(
    state: &LocalMapState,
    out: &mut [usize; crate::local_ba::LOCAL_BA_MAX_KFS],
) -> usize {
    let count = state.kf_count.min(crate::local_ba::LOCAL_BA_MAX_KFS);
    let oldest = if state.kf_count < crate::local_ba::LOCAL_BA_MAX_KFS {
        0
    } else {
        state.kf_head
    };
    for (i, slot_ref) in out.iter_mut().take(count).enumerate() {
        *slot_ref = (oldest + i) % crate::local_ba::LOCAL_BA_MAX_KFS;
    }
    count
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn replenish_landmarks(
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    candidates: &[rp_domain::Keypoint],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: crate::klt::StereoConfig,
    tracker_cfg: StereoTrackerConfig,
    state: &mut LocalMapState,
    kf_slot: Option<usize>,
    pool: Option<&crate::parallel::DeterministicPool>,
) -> usize {
    let kf_id = kf_slot.map_or(0, |s| state.keyframes[s].kf_id);
    let eff_cands = state.certivio.occ_mask.filter_candidates(
        candidates,
        left_l0.width(),
        left_l0.height(),
        &mut state.filtered_cands,
    );
    let added = crate::world_map::replenish_stereo_landmarks(
        left_l0,
        right_l0,
        eff_cands,
        rect_intr,
        baseline_m,
        stereo_cfg,
        tracker_cfg.target_tracks,
        tracker_cfg.min_track_spacing_px,
        tracker_cfg.min_zncc,
        state.world_from_rect0,
        kf_slot,
        kf_id,
        &state.keyframes,
        &mut state.landmarks,
        &mut state.cell_counts,
        &mut state.disp_cache,
        pool,
    );
    if state.certivio.vi_initialized && state.certivio.poor_elapsed_sec == 0.0 {
        let active_now = state.landmarks.iter().filter(|l| l.active).count();
        if active_now < 40 {
            let _ = state.certivio.mono_pool.seed_far_candidates(
                eff_cands,
                rect_intr,
                &state.world_from_rect0,
                &state.landmarks,
                active_now,
                40,
                tracker_cfg.min_track_spacing_px,
            );
        }
    }
    added
}

pub(crate) fn step_mono_triang(
    inp: &crate::local_map::StereoTrackInputs<'_>,
    state: &mut LocalMapState,
    delta_r: &Matrix3<f64>,
    bwd_rot_warp: Option<(PinholeRadTan, Matrix3<f64>)>,
    eff_klt_cfg: KltConfig,
    allow_promote: bool,
) {
    let _ = state.certivio.mono_pool.track_and_promote(
        inp.prev_left_l0,
        inp.prev_left_half,
        inp.curr_left_l0,
        inp.curr_left_half,
        inp.rect_intr,
        &state.world_from_rect0,
        delta_r,
        bwd_rot_warp,
        eff_klt_cfg,
        allow_promote,
        inp.tracker_cfg.target_tracks,
        &state.keyframes,
        &mut state.landmarks,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_online_certivio_telemetry(
    state: &mut LocalMapState,
    new_world_from_rect0: &Pose3,
    se23_pred_wc: Option<Pose3>,
    preint: &crate::imu::ImuPreintegrationResult,
    curr_left_pixels: &[u8],
    dt_sec: f64,
    pnp_accepted: bool,
    eff_deg: bool,
    tracked_count: usize,
    eff_inliers: usize,
    stereo_count: usize,
    min_trans_info: f64,
    trans_info_mat: &Matrix3<f64>,
    eff_reproj: f64,
) {
    let imu_vis_innov_vec = if pnp_accepted && dt_sec > 0.005 && dt_sec <= 0.15 {
        se23_pred_wc.map(|pred_wc| new_world_from_rect0.translation() - pred_wc.translation())
    } else {
        None
    };
    let imu_vis_innov = imu_vis_innov_vec.map(|v| v.norm());
    let specific_force = if preint.has_accel {
        preint
            .mean_accel_body
            .norm()
            .max(crate::imu_se23::GRAVITY_MAGNITUDE_M_S2)
    } else {
        crate::imu_se23::GRAVITY_MAGNITUDE_M_S2
    };
    let _ = state.certivio.conformal.predict_and_update(
        pnp_accepted,
        eff_deg,
        min_trans_info,
        eff_reproj,
        imu_vis_innov,
    );
    let r_wc_now = new_world_from_rect0.rotation_matrix();
    let _ = state.certivio.cert_bound.step_schweppe_se23(
        dt_sec,
        pnp_accepted,
        eff_deg,
        &r_wc_now,
        trans_info_mat,
        eff_reproj,
        imu_vis_innov_vec,
        specific_force,
        state.certivio.curr_vel_w.norm(),
        state.certivio.ba.norm(),
    );
    let gyro_ang = ((preint.delta_rot_rect0.trace() - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos();
    let (_adapter_out, _live_verdict) = state.certivio.neuro_firewall.audit_live_frame(
        curr_left_pixels,
        tracked_count,
        eff_inliers,
        stereo_count,
        gyro_ang,
        dt_sec,
        eff_reproj,
        pnp_accepted,
        min_trans_info,
        imu_vis_innov,
        &state.certivio.cert_bound,
    );
    state.certivio.update_online_velocity(
        &state.world_from_rect0,
        new_world_from_rect0,
        dt_sec,
        pnp_accepted,
        eff_deg,
        eff_inliers,
    );
}
