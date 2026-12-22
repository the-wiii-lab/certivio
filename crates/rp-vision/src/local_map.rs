use nalgebra::Matrix3;
use rp_domain::{
    GrayImageBuf, ImuSample, Keypoint, PinholeRadTan, Pose3, TimestampNs, TrackingState,
};

use crate::cam1_bridge::{collect_ordered_kf_slots, push_keyframe, replenish_landmarks};
use crate::certivio::CertiVioState;
pub use crate::certivio::{StereoPipelineMode, StereoStepOutput, StereoTrackerConfig};
use crate::features::FeatureConfig;
use crate::imu::ImuPreintegrator;
use crate::klt::{KltConfig, StereoConfig};
use crate::local_ba::{
    KeyframeEntry, KfObservation, LOCAL_BA_MAX_KFS, LocalBaScratch, MAX_MAP_LANDMARKS, MapLandmark,
    run_local_bundle_adjustment,
};
use crate::parallel::{DeterministicPool, TrackBatchParams};
use crate::pnp::{MAX_PNP_OBS, StereoObservation, solve_stereo_pnp_guarded};
use crate::pyramid::PyramidHalfLevels;
use crate::world_map::{WorldMap, WorldMapMatch};

#[derive(Debug)]
pub struct LocalMapState {
    pub landmarks: Vec<MapLandmark>,
    pub keyframes: [KeyframeEntry; LOCAL_BA_MAX_KFS],
    pub kf_head: usize,
    pub kf_count: usize,
    pub next_kf_id: u64,
    pub frames_since_kf: u32,
    pub last_kf_world_from_rect0: Pose3,
    pub world_from_rect0: Pose3,
    pub prev_delta_rect0: Pose3,
    pub prev_timestamp: Option<TimestampNs>,
    pub initialized: bool,
    pub pnp_obs: Vec<StereoObservation>,
    pub pnp_mask: Vec<u8>,
    pub ba_scratch: LocalBaScratch,
    pub imu: ImuPreintegrator,
    pub certivio: CertiVioState,
    pub neko_slice: crate::neko_slice::NekoSliceScheduler,
    pub cam1_bridge: crate::cam1_bridge::Cam1BridgeState,
    pub world_map: WorldMap,
    pub reobs_matches: Vec<WorldMapMatch>,
    pub reobs_obs: Vec<StereoObservation>,
    pub reobs_mask: Vec<u8>,
    pub cell_counts: [u16; 48],
    pub disp_cache: Vec<Option<f64>>,
    pub filtered_cands: Vec<Keypoint>,
}

impl LocalMapState {
    #[must_use]
    pub fn new(t_body_from_rect0: Pose3) -> Self {
        Self::new_with_dims(t_body_from_rect0, 16, 16)
    }

    #[must_use]
    pub fn new_with_dims(t_body_from_rect0: Pose3, width: usize, height: usize) -> Self {
        Self {
            landmarks: vec![MapLandmark::default(); MAX_MAP_LANDMARKS],
            keyframes: [KeyframeEntry::default(); LOCAL_BA_MAX_KFS],
            kf_head: 0,
            kf_count: 0,
            next_kf_id: 1,
            frames_since_kf: 0,
            last_kf_world_from_rect0: Pose3::identity(),
            world_from_rect0: Pose3::identity(),
            prev_delta_rect0: Pose3::identity(),
            prev_timestamp: None,
            initialized: false,
            pnp_obs: Vec::with_capacity(MAX_PNP_OBS),
            pnp_mask: vec![0_u8; MAX_PNP_OBS],
            ba_scratch: LocalBaScratch::new(),
            imu: ImuPreintegrator::new(t_body_from_rect0),
            certivio: CertiVioState::new(t_body_from_rect0),
            neko_slice: crate::neko_slice::NekoSliceScheduler::new(width, height),
            cam1_bridge: crate::cam1_bridge::Cam1BridgeState::new(),
            world_map: WorldMap::new(),
            reobs_matches: vec![WorldMapMatch::default(); 128],
            reobs_obs: Vec::with_capacity(MAX_PNP_OBS + 128),
            reobs_mask: vec![0_u8; MAX_PNP_OBS + 128],
            cell_counts: [0_u16; 48],
            disp_cache: vec![None; rp_domain::MAX_KEYPOINTS],
            filtered_cands: Vec::with_capacity(rp_domain::MAX_KEYPOINTS),
        }
    }

    pub fn reset(&mut self) {
        for lm in &mut self.landmarks {
            lm.active = false;
            lm.world_map_id = u16::MAX;
            lm.kf_obs = [KfObservation::default(); LOCAL_BA_MAX_KFS];
        }
        self.keyframes = [KeyframeEntry::default(); LOCAL_BA_MAX_KFS];
        self.kf_head = 0;
        self.kf_count = 0;
        self.next_kf_id = 1;
        self.frames_since_kf = 0;
        self.last_kf_world_from_rect0 = Pose3::identity();
        self.world_from_rect0 = Pose3::identity();
        self.prev_delta_rect0 = Pose3::identity();
        self.prev_timestamp = None;
        self.initialized = false;
        self.pnp_obs.clear();
        self.reobs_obs.clear();
        self.world_map.reset();
        self.imu.reset();
        self.certivio.reset();
        self.neko_slice.reset();
        self.cam1_bridge.reset();
    }
}

#[derive(Debug)]
pub struct StereoTrackInputs<'a> {
    pub timestamp: TimestampNs,
    pub prev_left_l0: &'a GrayImageBuf,
    pub prev_left_half: &'a PyramidHalfLevels,
    pub curr_left_l0: &'a GrayImageBuf,
    pub curr_left_half: &'a PyramidHalfLevels,
    pub curr_right_l0: Option<&'a GrayImageBuf>,
    pub imu_samples: &'a [ImuSample],
    pub rect_intr: PinholeRadTan,
    pub baseline_m: f64,
    pub klt_cfg: KltConfig,
    pub stereo_cfg: StereoConfig,
    pub feat_cfg: FeatureConfig,
    pub tracker_cfg: StereoTrackerConfig,
    pub pool: Option<&'a DeterministicPool>,
}

pub fn step_stereo_track_and_pnp(
    inp: &StereoTrackInputs<'_>,
    state: &mut LocalMapState,
) -> StereoStepOutput {
    let use_local_ba = matches!(
        inp.tracker_cfg.mode,
        StereoPipelineMode::LocalMapBa
            | StereoPipelineMode::LocalMapBaGyro
            | StereoPipelineMode::TightViSchurBa
            | StereoPipelineMode::CertiVioGlobalLoop
    );
    let use_gyro = matches!(
        inp.tracker_cfg.mode,
        StereoPipelineMode::LocalMapBaGyro
            | StereoPipelineMode::TightViSchurBa
            | StereoPipelineMode::CertiVioGlobalLoop
    );
    let use_se23 = matches!(
        inp.tracker_cfg.mode,
        StereoPipelineMode::TightViSchurBa | StereoPipelineMode::CertiVioGlobalLoop
    );

    if !state.initialized {
        if use_gyro {
            state.imu.observe_stationary_samples(inp.imu_samples);
        }
        if use_se23 {
            state.certivio.seed_stationary_bias(inp.imu_samples);
        }
        state.world_from_rect0 = Pose3::identity();
        state.last_kf_world_from_rect0 = Pose3::identity();
        state.prev_delta_rect0 = Pose3::identity();
        state.prev_timestamp = Some(inp.timestamp);
        state.initialized = true;
        return StereoStepOutput {
            world_from_rect0: state.world_from_rect0,
            tracking_state: TrackingState::Initializing,
            active_tracks: 0,
            pnp_inliers: 0,
            stereo_triangulated: 0,
            mean_reproj_px: 0.0,
            need_keyframe: true,
            pnp_valid: true,
        };
    }

    let dt_sec = state.prev_timestamp.map_or(0.05, |prev_ts| {
        ((inp.timestamp.raw().saturating_sub(prev_ts.raw())) as f64) * 1e-9
    });
    if use_se23 && let Some(prev_ts) = state.prev_timestamp {
        state
            .certivio
            .integrate_frame_imu(prev_ts, inp.timestamp, inp.imu_samples);
    }

    let preint = if use_gyro && let Some(prev_ts) = state.prev_timestamp {
        state
            .imu
            .preintegrate_interval(prev_ts, inp.timestamp, inp.imu_samples)
    } else {
        crate::imu::ImuPreintegrationResult {
            delta_rot_body: Matrix3::identity(),
            delta_rot_rect0: Matrix3::identity(),
            mean_accel_body: nalgebra::Vector3::zeros(),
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
    let cam1_rescue = state.cam1_bridge.pending_rescue.take();
    let warp_world_from_rect0 = cam1_rescue.map_or(pred_world_from_rect0, |(wc, _, _, _)| wc);
    let pred_t_cw = warp_world_from_rect0.inverse();

    let bridged_gap = state.cam1_bridge.cam0_dropped_streak > 0;
    let delta_r_curr_from_prev = if bridged_gap {
        warp_world_from_rect0.rotation_matrix().transpose()
            * state
                .cam1_bridge
                .prev_left_world_from_rect0
                .rotation_matrix()
    } else if preint.valid && state.imu.is_bias_initialized() {
        preint.delta_rot_rect0.transpose()
    } else if use_se23 && let Some(dr_rect) = state.certivio.bias_corrected_frame_delta_rot_rect0()
    {
        dr_rect.transpose()
    } else if preint.valid {
        preint.delta_rot_rect0.transpose()
    } else {
        state.prev_delta_rect0.rotation_matrix().transpose()
    };

    let has_gyro_rot = bridged_gap
        || preint.valid
        || (use_se23
            && state
                .certivio
                .bias_corrected_frame_delta_rot_rect0()
                .is_some());
    let bwd_rot_warp = if has_gyro_rot {
        Some((inp.rect_intr, delta_r_curr_from_prev.transpose()))
    } else {
        None
    };

    state.pnp_obs.clear();
    let eff_klt_cfg = if use_se23 && (dt_sec > 0.075 || bridged_gap) {
        KltConfig {
            fb_max_error_px: inp.klt_cfg.fb_max_error_px.max(1.85),
            min_eigenvalue: inp.klt_cfg.min_eigenvalue.min(5.0),
            ..inp.klt_cfg
        }
    } else {
        inp.klt_cfg
    };

    let (eff_stereo_cfg, blur_min_disp_px, vel_cam_m_s, omega_cam_rad_s) =
        crate::epipolar_manifold::prepare_stereo_epipolar_and_blur(
            &mut state.certivio.epipolar_calib,
            &mut state.certivio.epipolar_so3,
            use_se23,
            inp.tracker_cfg.feature_flags,
            inp.curr_left_l0,
            inp.curr_right_l0,
            inp.rect_intr,
            inp.stereo_cfg,
            &preint.delta_rot_rect0,
            &pred_t_cw.rotation_matrix(),
            state.certivio.curr_vel_w,
            dt_sec,
        );

    let track_params = TrackBatchParams {
        rect_intr: inp.rect_intr,
        baseline_m: inp.baseline_m,
        pred_t_cw,
        delta_r_curr_from_prev,
        bwd_rot_warp,
        eff_klt_cfg,
        stereo_cfg: eff_stereo_cfg,
        min_zncc: inp.tracker_cfg.min_zncc,
        use_se23_init: se23_pred.is_some()
            && state.certivio.poor_elapsed_sec <= 1.50
            && dt_sec <= 0.15,
        use_gyro_init: preint.valid,
        has_right: inp.curr_right_l0.is_some(),
        lm_count: state.landmarks.len(),
        blur_min_disp_px,
        vel_cam_m_s,
        omega_cam_rad_s,
        dt_sec,
    };
    let (tracked_count, stereo_count) = crate::parallel_vi::dispatch_klt_stereo(
        inp.pool,
        inp.prev_left_l0,
        inp.prev_left_half,
        inp.curr_left_l0,
        inp.curr_left_half,
        inp.curr_right_l0,
        &track_params,
        &mut state.landmarks,
        &mut state.certivio.epipolar_so3,
    );

    if use_se23 && has_gyro_rot && !bridged_gap {
        state.certivio.occ_mask.step_and_purge(
            inp.prev_left_l0,
            inp.curr_left_l0,
            inp.rect_intr,
            &delta_r_curr_from_prev,
            &mut state.landmarks,
            &mut state.certivio.mono_pool,
        );
    }

    // Deterministic index-order observation packing (bit-exact across 1..4 threads)
    for (lm_idx, lm) in state.landmarks.iter().enumerate() {
        if !lm.active {
            continue;
        }
        if state.pnp_obs.len() < MAX_PNP_OBS {
            state.pnp_obs.push(StereoObservation {
                landmark_idx: lm_idx as u16,
                world_pt: lm.world_pt,
                u_left: f64::from(lm.last_u),
                v_left: f64::from(lm.last_v),
                u_right: lm.last_u_right,
                has_stereo: lm.has_last_stereo,
                weight: if lm.is_anchored { 3.0 } else { 1.0 },
            });
        }
    }

    let gyro_prior_r_cw = if preint.valid && state.imu.is_bias_initialized() {
        Some(pred_t_cw.rotation_matrix())
    } else {
        None
    };
    let pose_prior_6d = se23_pred.map(|(_, _, pr)| pr);

    let mut pnp_cfg = inp.tracker_cfg.pnp;
    if !use_gyro {
        pnp_cfg.gyro_prior_weight = 0.0;
    }

    let pnp_res = solve_stereo_pnp_guarded(
        &state.pnp_obs,
        pred_t_cw,
        state.world_from_rect0,
        pred_world_from_rect0,
        inp.rect_intr,
        inp.baseline_m,
        gyro_prior_r_cw,
        pose_prior_6d,
        pnp_cfg,
        &mut state.pnp_mask,
    );

    let mut tracking_state = TrackingState::Degraded;
    let mut pnp_accepted = false;
    let mut new_world_from_rect0 = pred_world_from_rect0;
    let dt_scale = (dt_sec / 0.05).clamp(1.0, 6.0);
    let pred_step_t = pred_world_from_rect0.translation_error_m(&state.world_from_rect0);
    let max_step_t = (0.45 * dt_scale).max(pred_step_t * 1.85).min(1.60);
    let max_step_r = (0.45 * dt_scale).min(2.2);
    let has_trusted_gyro = se23_pred.is_some() || (preint.valid && state.imu.is_bias_initialized());

    if pnp_res.valid {
        let cand_wc = pnp_res.t_cam_from_world.inverse();
        let delta_rect = state.world_from_rect0.relative_to(&cand_wc);
        let dt = delta_rect.translation().norm();
        let dr = delta_rect.rotation_error_rad(&Pose3::identity());
        // Gyro + low-inlier innovation gates block blurred-wall flips and 6-inlier teleports
        let gyro_rot_ok =
            !has_trusted_gyro || cand_wc.rotation_error_rad(&pred_world_from_rect0) <= 0.25;
        let low_inl_ok = pnp_res.inlier_count >= 12
            || se23_pred.is_none()
            || cand_wc.translation_error_m(&pred_world_from_rect0) <= 0.22;
        if dt < max_step_t && dr < max_step_r && gyro_rot_ok && low_inl_ok {
            new_world_from_rect0 = cand_wc;
            state.prev_delta_rect0 = delta_rect;
            tracking_state = TrackingState::Tracking;
            pnp_accepted = true;

            for (i, obs) in state.pnp_obs.iter().enumerate() {
                if state.pnp_mask[i] == 0 {
                    let lm = &mut state.landmarks[usize::from(obs.landmark_idx)];
                    let p_c = pnp_res.t_cam_from_world.transform_point(lm.world_pt);
                    let keep_mono = if p_c.z > 0.25 {
                        let ru =
                            inp.rect_intr.fx() * (p_c.x / p_c.z) + inp.rect_intr.cx() - obs.u_left;
                        let rv =
                            inp.rect_intr.fy() * (p_c.y / p_c.z) + inp.rect_intr.cy() - obs.v_left;
                        (ru * ru + rv * rv) <= inp.tracker_cfg.pnp.chi2_mono_thresh
                    } else {
                        false
                    };
                    if keep_mono && lm.has_last_stereo {
                        lm.has_last_stereo = false;
                    } else {
                        lm.active = false;
                    }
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
    let mut eff_deg = pnp_res.degeneracy_active;
    let mut eff_inliers = pnp_res.inlier_count;
    let mut eff_reproj = pnp_res.mean_reproj_px;
    if let Some((r_wc, r_inl, r_reproj, r_deg)) = cam1_rescue
        && (!pnp_accepted
            || ((eff_deg || eff_inliers < 10) && r_inl >= eff_inliers.saturating_add(3) && !r_deg))
    {
        new_world_from_rect0 = r_wc;
        state.prev_delta_rect0 = state.world_from_rect0.relative_to(&r_wc);
        tracking_state = TrackingState::Tracking;
        pnp_accepted = true;
        eff_deg = r_deg;
        eff_inliers = r_inl;
        eff_reproj = r_reproj;
    }
    if eff_deg {
        state.certivio.degeneracy_frames = state.certivio.degeneracy_frames.saturating_add(1);
    }
    if !pnp_accepted {
        if se23_pred.is_some() {
            let delta_rect = state.world_from_rect0.relative_to(&pred_world_from_rect0);
            new_world_from_rect0 = pred_world_from_rect0;
            state.prev_delta_rect0 = delta_rect;
        } else {
            let prev_t = state.prev_delta_rect0.translation() * 0.85;
            let damped_rot = if preint.valid {
                preint.delta_rot_rect0
            } else {
                state.prev_delta_rect0.rotation_matrix()
            };
            if let Ok(damped) = Pose3::from_rotation_matrix_and_translation(damped_rot, prev_t) {
                new_world_from_rect0 = state.world_from_rect0.compose(&damped);
                state.prev_delta_rect0 = damped;
            }
        }
    }

    if use_se23 {
        let _ = state.certivio.obs_cert.record_frame(
            pnp_accepted,
            eff_deg,
            pnp_res.min_trans_info,
            eff_reproj,
        );
        crate::cam1_bridge::step_online_certivio_telemetry(
            state,
            &new_world_from_rect0,
            se23_pred.map(|(p, _, _)| p),
            &preint,
            inp.curr_left_l0.as_slice(),
            dt_sec,
            pnp_accepted,
            eff_deg,
            tracked_count,
            eff_inliers,
            stereo_count,
            pnp_res.min_trans_info,
            &pnp_res.trans_info_mat,
            eff_reproj,
        );
    }

    state.world_from_rect0 = new_world_from_rect0;
    state.prev_timestamp = Some(inp.timestamp);
    state.frames_since_kf = state.frames_since_kf.saturating_add(1);
    if use_se23 && state.certivio.vi_initialized && state.certivio.mono_pool.active_count() > 0 {
        crate::cam1_bridge::step_mono_triang(
            inp,
            state,
            &delta_r_curr_from_prev,
            bwd_rot_warp,
            eff_klt_cfg,
            pnp_accepted && !eff_deg,
        );
    }

    let rel_from_kf = state
        .last_kf_world_from_rect0
        .relative_to(&state.world_from_rect0);
    let kf_trans = rel_from_kf.translation().norm();
    let kf_rot = rel_from_kf.rotation_error_rad(&Pose3::identity());

    let need_keyframe = if use_local_ba {
        let has_min_motion = kf_trans >= 0.025 || kf_rot >= 0.025;
        let urgent_low = pnp_res.inlier_count < 22
            && (!pnp_accepted
                || (state.frames_since_kf >= 2 && (kf_trans >= 0.015 || kf_rot >= 0.015))
                || state.frames_since_kf >= 6);
        let moved_enough =
            kf_trans >= inp.tracker_cfg.kf_min_trans_m || kf_rot >= inp.tracker_cfg.kf_min_rot_rad;
        let low_inliers = pnp_res.inlier_count < inp.tracker_cfg.kf_min_inliers && has_min_motion;
        let gap_exceeded =
            state.frames_since_kf >= inp.tracker_cfg.kf_max_frame_gap && has_min_motion;
        urgent_low || (state.frames_since_kf >= 2 && (moved_enough || low_inliers)) || gap_exceeded
    } else {
        true
    };

    let _ = inp.feat_cfg;
    StereoStepOutput {
        world_from_rect0: state.world_from_rect0,
        tracking_state,
        active_tracks: tracked_count as u32,
        pnp_inliers: eff_inliers as u32,
        stereo_triangulated: stereo_count as u32,
        mean_reproj_px: eff_reproj,
        need_keyframe,
        pnp_valid: pnp_accepted,
    }
}

pub use crate::cam1_bridge::step_stereo_commit_keyframe;

#[allow(clippy::too_many_arguments)]
pub fn step_stereo_commit_keyframe_with_pool(
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    curr_half: Option<&PyramidHalfLevels>,
    candidates: &[Keypoint],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: StereoConfig,
    tracker_cfg: StereoTrackerConfig,
    pnp_valid: bool,
    state: &mut LocalMapState,
    pool: Option<&DeterministicPool>,
) -> (Pose3, usize) {
    let use_local_ba = matches!(
        tracker_cfg.mode,
        StereoPipelineMode::LocalMapBa
            | StereoPipelineMode::LocalMapBaGyro
            | StereoPipelineMode::TightViSchurBa
            | StereoPipelineMode::CertiVioGlobalLoop
    );
    let use_se23 = matches!(
        tracker_cfg.mode,
        StereoPipelineMode::TightViSchurBa | StereoPipelineMode::CertiVioGlobalLoop
    );
    let use_global_loop = matches!(tracker_cfg.mode, StereoPipelineMode::CertiVioGlobalLoop);
    let stereo_cfg = state.certivio.epipolar_so3.apply_to_kf_stereo_cfg(
        state.certivio.epipolar_calib.epipolar_dy_px(),
        tracker_cfg.feature_flags,
        rect_intr,
        stereo_cfg,
    );
    let pre_kf_wc = state.world_from_rect0;

    if !use_local_ba {
        for lm in &mut state.landmarks {
            lm.active = false;
        }
        let added = replenish_landmarks(
            left_l0,
            right_l0,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            tracker_cfg,
            state,
            None,
            pool,
        );
        return (state.world_from_rect0, added);
    }

    if !pnp_valid && state.kf_count > 0 {
        if !use_se23 || state.certivio.poor_elapsed_sec >= 0.15 {
            for lm in &mut state.landmarks {
                if !use_se23 || lm.track_len > 2 {
                    lm.active = false;
                }
            }
        }
        let added = replenish_landmarks(
            left_l0,
            right_l0,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            tracker_cfg,
            state,
            None,
            pool,
        );
        return (state.world_from_rect0, added);
    }

    let cur_kf_id = state.next_kf_id;
    let wm_cands = state.certivio.occ_mask.filter_candidates(
        candidates,
        left_l0.width(),
        left_l0.height(),
        &mut state.filtered_cands,
    );
    let covis_anchor = state.world_map.anchor_pose_with_reobservations_with_pool(
        &mut state.world_from_rect0,
        &mut state.keyframes,
        left_l0,
        right_l0,
        wm_cands,
        &mut state.landmarks,
        rect_intr,
        baseline_m,
        stereo_cfg,
        tracker_cfg.min_zncc,
        tracker_cfg.pnp,
        cur_kf_id,
        &mut state.reobs_matches,
        &mut state.reobs_obs,
        &mut state.reobs_mask,
        pool,
    );
    if let Some(anc) = covis_anchor
        && use_se23
    {
        state.certivio.apply_coherent_world_shift(&anc.delta_w);
    }

    if use_se23 && state.certivio.vi_initialized && state.kf_count >= LOCAL_BA_MAX_KFS {
        let mut prev_ord = [0_usize; LOCAL_BA_MAX_KFS];
        let prev_cnt = collect_ordered_kf_slots(state, &mut prev_ord);
        let _ = state.certivio.marginalize_oldest_keyframe(
            &state.keyframes,
            &prev_ord[..prev_cnt],
            &mut state.landmarks,
            rect_intr,
            baseline_m,
        );
    }

    let kf_slot = push_keyframe(state, state.world_from_rect0.inverse());
    let kf_id = state.keyframes[kf_slot].kf_id;

    for lm in &mut state.landmarks {
        if !lm.active {
            continue;
        }
        lm.kf_obs[kf_slot] = KfObservation {
            kf_id,
            u_left: f64::from(lm.last_u),
            v_left: f64::from(lm.last_v),
            u_right: lm.last_u_right,
            has_stereo: lm.has_last_stereo,
        };
    }

    let mut ordered = [0_usize; LOCAL_BA_MAX_KFS];
    let count = collect_ordered_kf_slots(state, &mut ordered);
    let vi_ba_ran = if use_se23 {
        let ran = state.certivio.commit_keyframe_and_run_vi_ba(
            kf_slot,
            &mut state.keyframes,
            &ordered[..count],
            &mut state.landmarks,
            rect_intr,
            baseline_m,
            pool,
        );
        if state.certivio.vi_initialized && !state.imu.is_bias_initialized() {
            state.imu.set_bias_from_vi(state.certivio.bg);
        }
        ran
    } else {
        false
    };
    if !vi_ba_ran && count >= 2 {
        let _iters = run_local_bundle_adjustment(
            &mut state.keyframes,
            &ordered[..count],
            &mut state.landmarks,
            rect_intr,
            baseline_m,
            tracker_cfg.ba,
            &mut state.ba_scratch,
        );
    }
    if count >= 2 {
        state.world_from_rect0 = state.keyframes[kf_slot].t_cw.inverse();
    }

    if use_global_loop {
        let kf_ts = state.prev_timestamp.unwrap_or_else(|| TimestampNs::new(0));
        let loop_cands = if state.certivio.occ_mask.total_masked_cells == 0 {
            candidates
        } else {
            &state.filtered_cands
        };
        if let Some((new_node_idx, g_opt, reloc_mode, should_query)) =
            state.certivio.record_global_kf_node(
                kf_id,
                kf_ts,
                &state.world_from_rect0,
                &mut state.landmarks,
                &state.world_map,
                &state.reobs_matches,
                &state.reobs_mask,
            )
            && (tracker_cfg.sync_global_backend
                || !state.neko_slice.enqueue_kf(
                    &mut state.certivio,
                    kf_id,
                    new_node_idx,
                    state.world_from_rect0,
                    g_opt,
                    reloc_mode,
                    should_query,
                    left_l0,
                    right_l0,
                    curr_half,
                    loop_cands,
                    &state.landmarks,
                    covis_anchor,
                    &state.reobs_obs,
                ))
        {
            let _ = state.certivio.process_global_loop_closure_for_node(
                kf_id,
                new_node_idx,
                g_opt,
                reloc_mode,
                should_query,
                &mut state.world_from_rect0,
                &mut state.keyframes,
                &mut state.landmarks,
                &mut state.world_map,
                covis_anchor,
                &state.reobs_obs,
                left_l0,
                right_l0,
                curr_half,
                loop_cands,
                rect_intr,
                baseline_m,
                stereo_cfg,
                tracker_cfg.min_zncc,
                tracker_cfg.pnp,
                pool,
            );
        }
    }

    state.world_map.persist_mature_landmarks(
        &state.world_from_rect0,
        left_l0,
        rect_intr,
        kf_id,
        state.certivio.last_pg_node_idx,
        &mut state.landmarks,
    );
    state.last_kf_world_from_rect0 = state.world_from_rect0;
    state.frames_since_kf = 0;
    let added = replenish_landmarks(
        left_l0,
        right_l0,
        candidates,
        rect_intr,
        baseline_m,
        stereo_cfg,
        tracker_cfg,
        state,
        Some(kf_slot),
        pool,
    );
    if use_se23 {
        let kf_shift = pre_kf_wc.translation_error_m(&state.world_from_rect0);
        state.certivio.conformal.record_pose_correction(kf_shift);
        state.certivio.cert_bound.record_loop_shift(kf_shift);
    }
    (state.world_from_rect0, added)
}
