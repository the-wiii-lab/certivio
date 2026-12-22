use nalgebra::{Matrix3, Vector3};
use rp_domain::{GrayImageBuf, ImuSample, Keypoint, PinholeRadTan, Pose3, TimestampNs};

use crate::cert_pcm::{ObservabilityCertificate, PcmLoopFilter};
pub use crate::cert_pcm::{StereoPipelineMode, StereoStepOutput, StereoTrackerConfig};
use crate::global_ba::GlobalLoopBa;
use crate::global_sba::GlobalSparseBa;
use crate::imu_se23::{
    GRAVITY_MAGNITUDE_M_S2, ImuNoiseParams, PreintegratedImu, initialize_vi_from_stereo_window,
};
use crate::klt::StereoConfig;
use crate::local_ba::{KeyframeEntry, LOCAL_BA_MAX_KFS, MapLandmark};
use crate::place_db::{LoopDetection, PlaceDb};
use crate::pnp::{PosePrior6D, StereoPnpConfig};
use crate::pose_graph::PoseGraph;
use crate::vi_ba::{
    KeyframeViState, ViBaConfig, ViBaScratch, run_visual_inertial_local_ba_with_prior_and_pool,
};
use crate::vi_marg::ViMargPrior;
use crate::world_map::{WorldMap, WorldMapAnchorResult};

/// Full `CertiVIO` state encapsulating 15-DoF `SE_2(3)` IMU preintegration, closed-form VI init,
/// zero-alloc VI-Schur-BA, multi-probe LSH `PlaceDb`, and global SE(3) `PoseGraph` relaxation.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct CertiVioState {
    pub t_body_from_rect0: Pose3,
    pub noise: ImuNoiseParams,
    pub vi_ba_cfg: ViBaConfig,
    pub vi_ba_scratch: ViBaScratch,
    pub vi_marg: ViMargPrior,
    pub vi_states: [KeyframeViState; LOCAL_BA_MAX_KFS],
    pub frame_preint: PreintegratedImu,
    pub kf_preint: PreintegratedImu,
    pub gravity_w: Vector3<f64>,
    pub bg: Vector3<f64>,
    pub ba: Vector3<f64>,
    pub curr_vel_w: Vector3<f64>,
    pub vi_initialized: bool,
    pub vi_gravity_refined: bool,
    pub init_attempts: u32,
    pub poor_elapsed_sec: f64,
    pub degeneracy_frames: u64,
    pub degraded_frames_since_pg: u16,
    pub place_db: PlaceDb,
    pub pose_graph: PoseGraph,
    pub global_ba: GlobalLoopBa,
    pub global_sba: GlobalSparseBa,
    pub submap_icp: crate::submap_icp::SubmapIcpCloser,
    pub multiview_loop: crate::multiview_loop::MultiViewLoopMatcher,
    pub neko_dual: crate::neko_dual::NekoDualCertifier,
    pub last_pg_dual_cert: crate::neko_dual::NekoDualCertificate,
    pub cert_viba: crate::cert_viba::CertViBaCertifier,
    pub cert_se3: crate::cert_se3::CertSe3Certifier,
    pub cert_ba_se3: crate::cert_ba_se3::CertBaSe3Certifier,
    pub pcm: PcmLoopFilter,
    pub obs_cert: ObservabilityCertificate,
    pub conformal: crate::neko_conformal::NekoConformalEnvelope,
    pub cert_bound: crate::cert_bound::CertBoundEnvelope,
    pub neuro_firewall: crate::neuro_cert::NeuroCertFirewall,
    pub mono_pool: crate::mono_triang::MonoTriangPool,
    pub occ_mask: crate::mono_triang::SelfOcclusionMask,
    pub epipolar_calib: crate::stereo_match::OnlineEpipolarCalib,
    pub epipolar_so3: crate::epipolar_manifold::So3EpipolarTracker,
    pub last_loop_kf_id: u64,
    pub last_pg_node_idx: Option<usize>,
    pub last_pg_pose: Pose3,
    pub has_pg_node: bool,
    pub kfs_since_pg: u32,
    pub reloc_kfs_remaining: u8,
    pub current_atlas_map: u16,
    atlas_blackout_armed: bool,
    // Pre-allocated scratch for VI initialization (zero heap allocs)
    init_body_poses: [Pose3; LOCAL_BA_MAX_KFS],
    init_preints: [PreintegratedImu; LOCAL_BA_MAX_KFS],
    init_vels: [Vector3<f64>; LOCAL_BA_MAX_KFS],
}

impl CertiVioState {
    #[must_use]
    pub fn new(t_body_from_rect0: Pose3) -> Self {
        Self {
            t_body_from_rect0,
            noise: ImuNoiseParams::default(),
            vi_ba_cfg: ViBaConfig::default(),
            vi_ba_scratch: ViBaScratch::new(),
            vi_marg: ViMargPrior::new(),
            vi_states: [KeyframeViState::default(); LOCAL_BA_MAX_KFS],
            frame_preint: PreintegratedImu::default(),
            kf_preint: PreintegratedImu::default(),
            gravity_w: Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2),
            bg: Vector3::zeros(),
            ba: Vector3::zeros(),
            curr_vel_w: Vector3::zeros(),
            vi_initialized: false,
            vi_gravity_refined: false,
            init_attempts: 0,
            poor_elapsed_sec: 0.0,
            degeneracy_frames: 0,
            degraded_frames_since_pg: 0,
            place_db: PlaceDb::new(),
            pose_graph: PoseGraph::new(),
            global_ba: GlobalLoopBa::new(),
            global_sba: GlobalSparseBa::new(),
            submap_icp: crate::submap_icp::SubmapIcpCloser::new(),
            multiview_loop: crate::multiview_loop::MultiViewLoopMatcher::new(),
            neko_dual: crate::neko_dual::NekoDualCertifier::new(),
            last_pg_dual_cert: crate::neko_dual::NekoDualCertificate::default(),
            cert_viba: crate::cert_viba::CertViBaCertifier::new(),
            cert_se3: crate::cert_se3::CertSe3Certifier::new(),
            cert_ba_se3: crate::cert_ba_se3::CertBaSe3Certifier::new(),
            pcm: PcmLoopFilter::new(),
            obs_cert: ObservabilityCertificate::default(),
            conformal: crate::neko_conformal::NekoConformalEnvelope::default(),
            cert_bound: crate::cert_bound::CertBoundEnvelope::default(),
            neuro_firewall: crate::neuro_cert::NeuroCertFirewall::default(),
            mono_pool: crate::mono_triang::MonoTriangPool::new(),
            occ_mask: crate::mono_triang::SelfOcclusionMask::new(),
            epipolar_calib: crate::stereo_match::OnlineEpipolarCalib::new(),
            epipolar_so3: crate::epipolar_manifold::So3EpipolarTracker::new(),
            last_loop_kf_id: 0,
            last_pg_node_idx: None,
            last_pg_pose: Pose3::identity(),
            has_pg_node: false,
            kfs_since_pg: 0,
            reloc_kfs_remaining: 0,
            current_atlas_map: 0,
            atlas_blackout_armed: false,
            init_body_poses: [Pose3::identity(); LOCAL_BA_MAX_KFS],
            init_preints: [PreintegratedImu::default(); LOCAL_BA_MAX_KFS],
            init_vels: [Vector3::zeros(); LOCAL_BA_MAX_KFS],
        }
    }

    pub fn reset(&mut self) {
        self.vi_states = [KeyframeViState::default(); LOCAL_BA_MAX_KFS];
        self.vi_marg.reset();
        self.frame_preint.reset(Vector3::zeros(), Vector3::zeros());
        self.kf_preint.reset(Vector3::zeros(), Vector3::zeros());
        self.gravity_w = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);
        self.bg = Vector3::zeros();
        self.ba = Vector3::zeros();
        self.curr_vel_w = Vector3::zeros();
        self.vi_initialized = false;
        self.vi_gravity_refined = false;
        self.init_attempts = 0;
        self.poor_elapsed_sec = 0.0;
        self.degeneracy_frames = 0;
        self.degraded_frames_since_pg = 0;
        self.place_db.reset();
        self.pose_graph.reset();
        self.global_ba.reset();
        self.global_sba.reset();
        self.submap_icp.reset();
        self.neko_dual.reset();
        self.last_pg_dual_cert = crate::neko_dual::NekoDualCertificate::default();
        self.cert_viba.reset();
        self.cert_se3.reset();
        self.cert_ba_se3.reset();
        self.pcm.reset();
        self.obs_cert.reset();
        self.conformal.reset();
        self.cert_bound.reset();
        self.neuro_firewall.reset();
        self.mono_pool.reset();
        self.occ_mask.reset();
        self.epipolar_calib.reset();
        self.epipolar_so3.reset();
        self.last_loop_kf_id = 0;
        self.last_pg_node_idx = None;
        self.last_pg_pose = Pose3::identity();
        self.has_pg_node = false;
        self.kfs_since_pg = 0;
        self.reloc_kfs_remaining = 0;
        self.current_atlas_map = 0;
        self.atlas_blackout_armed = false;
    }

    pub fn seed_stationary_bias(&mut self, samples: &[ImuSample]) {
        if samples.len() < 5 {
            return;
        }
        let (mut sum_g, mut sum_gsq) = (Vector3::<f64>::zeros(), 0.0_f64);
        for s in samples {
            let g = Vector3::from(s.gyro_rad_s);
            sum_g += g;
            sum_gsq += g.norm_squared();
        }
        let n = samples.len() as f64;
        let mean_g = sum_g / n;
        let g_std = (sum_gsq / n - mean_g.norm_squared()).max(0.0).sqrt();
        if g_std < 0.08 && mean_g.norm() < 0.25 {
            self.bg = mean_g;
            self.kf_preint.reset(self.bg, self.ba);
        }
    }

    /// Integrates 200 Hz IMU samples across `[prev_ts, curr_ts]`.
    pub fn integrate_frame_imu(
        &mut self,
        prev_ts: TimestampNs,
        curr_ts: TimestampNs,
        samples: &[ImuSample],
    ) -> f64 {
        self.frame_preint.reset(self.bg, self.ba);
        self.frame_preint
            .integrate_interval(prev_ts, curr_ts, samples, self.noise);
        self.kf_preint
            .integrate_interval(prev_ts, curr_ts, samples, self.noise);
        self.frame_preint.dt_sec
    }

    /// Returns bias-corrected frame-to-frame rotation in rectified left camera frame.
    #[must_use]
    pub fn bias_corrected_frame_delta_rot_rect0(&self) -> Option<Matrix3<f64>> {
        if self.frame_preint.dt_sec <= 1e-4 {
            return None;
        }
        let (dr_body, _, _) = self.frame_preint.bias_corrected(self.bg, self.ba);
        let r_bc = self.t_body_from_rect0.rotation_matrix();
        Some(r_bc.transpose() * dr_body * r_bc)
    }

    /// Predicts next `world_from_rect0` pose and velocity via `SE_2(3)` dynamics.
    #[must_use]
    pub fn predict_se23_pose(
        &self,
        prev_world_from_rect0: &Pose3,
    ) -> Option<(Pose3, Vector3<f64>, PosePrior6D)> {
        if !self.vi_initialized || self.frame_preint.dt_sec <= 1e-4 {
            return None;
        }
        let t_cb = self.t_body_from_rect0.inverse();
        let t_wb_prev = prev_world_from_rect0.compose(&t_cb);
        let (t_wb_pred, v_pred) = self.frame_preint.predict_body_state(
            &t_wb_prev,
            self.curr_vel_w,
            self.gravity_w,
            self.bg,
            self.ba,
        );
        // Preserve SE_2(3) bridge across <=2.5s dark/blur passes; cap dead-reckoning beyond 2.5s.
        let pred_wb = if self.poor_elapsed_sec > 2.5 || self.frame_preint.dt_sec > 0.45 {
            let dp = t_wb_pred.translation() - t_wb_prev.translation();
            let dp_norm = dp.norm();
            let capped_dp = if dp_norm > 0.30 {
                dp * (0.30 / dp_norm)
            } else {
                dp
            };
            Pose3::from_rotation_matrix_and_translation(
                t_wb_pred.rotation_matrix(),
                t_wb_prev.translation() + capped_dp,
            )
            .unwrap_or(t_wb_pred)
        } else {
            t_wb_pred
        };
        let pred_wc = pred_wb.compose(&self.t_body_from_rect0);
        let prior = PosePrior6D::from_se23_prediction_with_elapsed(
            pred_wc.inverse(),
            self.frame_preint.dt_sec,
            self.poor_elapsed_sec,
        );
        Some((pred_wc, v_pred, prior))
    }

    /// Updates online body velocity estimate after a frame pose solve.
    pub fn update_online_velocity(
        &mut self,
        prev_world_from_rect0: &Pose3,
        curr_world_from_rect0: &Pose3,
        dt_sec: f64,
        pnp_accepted: bool,
        degeneracy_active: bool,
        inlier_count: usize,
    ) {
        if !pnp_accepted || degeneracy_active {
            self.degraded_frames_since_pg = self.degraded_frames_since_pg.saturating_add(1);
        }
        // Keep a 25-KF post-blackout relocalization window alive once visual texture returns.
        if pnp_accepted && !degeneracy_active && inlier_count >= 22 {
            self.poor_elapsed_sec = (self.poor_elapsed_sec - 2.0 * dt_sec.max(0.05)).max(0.0);
        } else if !pnp_accepted || degeneracy_active || inlier_count < 12 {
            self.poor_elapsed_sec = (self.poor_elapsed_sec + dt_sec.max(0.05)).min(10.0);
            if self.poor_elapsed_sec >= 0.45 {
                self.reloc_kfs_remaining = 25;
            }
            if self.poor_elapsed_sec >= 0.85 {
                self.atlas_blackout_armed = true;
            }
        }
        if dt_sec <= 1e-4 {
            return;
        }
        let t_cb = self.t_body_from_rect0.inverse();
        let t_wb_prev = prev_world_from_rect0.compose(&t_cb);
        let t_wb_curr = curr_world_from_rect0.compose(&t_cb);
        if pnp_accepted && !degeneracy_active {
            let v_kin = (t_wb_curr.translation() - t_wb_prev.translation()) / dt_sec;
            if self.vi_initialized && self.frame_preint.dt_sec > 1e-4 {
                let (_, v_imu) = self.frame_preint.predict_body_state(
                    &t_wb_prev,
                    self.curr_vel_w,
                    self.gravity_w,
                    self.bg,
                    self.ba,
                );
                // Innovation gate: only snap to visual velocity when well-supported (>=24 inliers);
                // on sparse/blurred frames (<20 inliers), preserve 200 Hz IMU velocity momentum.
                let blended = if inlier_count >= 24 && (v_imu - v_kin).norm() > 1.8 {
                    v_kin
                } else if inlier_count < 20 {
                    v_imu * 0.85 + v_kin * 0.15
                } else {
                    v_imu * 0.45 + v_kin * 0.55
                };
                if blended.norm() < 18.0 {
                    self.curr_vel_w = blended;
                }
            } else if v_kin.norm() < 18.0 {
                self.curr_vel_w = v_kin;
            }
        } else if pnp_accepted && degeneracy_active {
            let v_kin = (t_wb_curr.translation() - t_wb_prev.translation()) / dt_sec;
            let v_base = if self.vi_initialized && self.frame_preint.dt_sec > 1e-4 {
                self.frame_preint
                    .predict_body_state(
                        &t_wb_prev,
                        self.curr_vel_w,
                        self.gravity_w,
                        self.bg,
                        self.ba,
                    )
                    .1
            } else {
                self.curr_vel_w
            };
            let v_hi = self.curr_vel_w.norm().clamp(4.8, 16.0);
            let (w_imu, damp, max_v) = if self.poor_elapsed_sec <= 0.60 {
                (0.75, 1.0, (v_hi * 1.12).min(18.0))
            } else if self.poor_elapsed_sec <= 2.5 {
                (0.70, 1.0, v_hi.min(12.0))
            } else {
                (0.55, 0.94, 2.5)
            };
            let blended = v_base * w_imu + v_kin * (1.0 - w_imu);
            self.curr_vel_w = (blended * damp).map(|c| c.clamp(-max_v, max_v));
        } else if self.vi_initialized && self.frame_preint.dt_sec > 1e-4 {
            let (_, v_imu) = self.frame_preint.predict_body_state(
                &t_wb_prev,
                self.curr_vel_w,
                self.gravity_w,
                self.bg,
                self.ba,
            );
            let v_hi = self.curr_vel_w.norm().clamp(4.8, 16.0);
            let (damp, max_v) = if self.poor_elapsed_sec <= 0.60 {
                (0.992, (v_hi * 1.12).min(18.0))
            } else if self.poor_elapsed_sec <= 1.2 {
                (0.988, v_hi.min(12.0))
            } else if self.poor_elapsed_sec <= 2.5 {
                (0.960, 3.4)
            } else {
                (0.90, 2.2)
            };
            self.curr_vel_w = (v_imu * damp).map(|c| c.clamp(-max_v, max_v));
        }
    }

    /// Transforms gravity, velocities, and FEJ prior coherently by `delta_w`.
    pub fn apply_coherent_world_shift(&mut self, delta_w: &Pose3) {
        let r_delta = delta_w.rotation_matrix();
        self.gravity_w = r_delta * self.gravity_w;
        self.curr_vel_w = r_delta * self.curr_vel_w;
        for st in &mut self.vi_states {
            st.vel_w = r_delta * st.vel_w;
        }
        self.vi_marg.apply_coherent_world_shift(delta_w);
        self.mono_pool.apply_coherent_world_shift(delta_w);
    }

    /// Marginalizes oldest keyframe `ordered_slots[0]` via FEJ Schur complement.
    pub fn marginalize_oldest_keyframe(
        &mut self,
        keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS],
        ordered_slots: &[usize],
        landmarks: &mut [MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
    ) -> bool {
        if !self.vi_initialized || ordered_slots.len() < LOCAL_BA_MAX_KFS {
            return false;
        }
        self.vi_marg.marginalize_oldest_keyframe(
            keyframes,
            &self.vi_states,
            ordered_slots,
            landmarks,
            rect_intr,
            baseline_m,
            &self.t_body_from_rect0,
            self.gravity_w,
            self.bg,
            self.ba,
            self.vi_ba_cfg,
        )
    }

    /// Commits a new keyframe's inertial preintegration, runs closed-form VI init if pending,
    /// and executes bounded first-stage 15-DoF `SE_2(3)` VI-Schur-BA (splitting polish iterations
    /// onto the next non-KF frame via `NekoSlice` when `slice_budget` is active).
    /// Returns `(vi_ba_ran, needs_polish)`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_keyframe_and_run_vi_ba_budgeted(
        &mut self,
        kf_slot: usize,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        ordered_slots: &[usize],
        landmarks: &mut [MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pool: Option<&crate::parallel::DeterministicPool>,
        max_iters_cap: Option<usize>,
    ) -> (bool, bool) {
        let has_preint = ordered_slots.len() >= 2
            && self.kf_preint.dt_sec > 1e-3
            && self.kf_preint.dt_sec <= 1.8;
        self.vi_states[kf_slot] = KeyframeViState {
            vel_w: self.curr_vel_w,
            preint_from_prev: self.kf_preint,
            has_preint,
        };
        self.kf_preint.reset(self.bg, self.ba);

        let kf_n = ordered_slots.len();
        let need_init_or_pre_marg_refine = (!self.vi_initialized && kf_n >= 6)
            || (self.vi_initialized
                && !self.vi_gravity_refined
                && !self.vi_marg.active
                && kf_n == LOCAL_BA_MAX_KFS);
        if need_init_or_pre_marg_refine {
            let t_cb = self.t_body_from_rect0.inverse();
            let mut all_valid = true;
            for (ord, &slot) in ordered_slots.iter().enumerate() {
                self.init_body_poses[ord] = keyframes[slot].t_cw.inverse().compose(&t_cb);
                if ord > 0 {
                    if !self.vi_states[slot].has_preint {
                        all_valid = false;
                        break;
                    }
                    self.init_preints[ord - 1] = self.vi_states[slot].preint_from_prev;
                }
            }
            if all_valid {
                self.init_attempts = self.init_attempts.saturating_add(1);
                let res = initialize_vi_from_stereo_window(
                    &self.init_body_poses[..kf_n],
                    &self.init_preints[..(kf_n - 1)],
                    self.bg,
                    &mut self.init_vels[..kf_n],
                );
                if res.valid {
                    let was_init = self.vi_initialized;
                    self.gravity_w = res.gravity_w;
                    self.bg = res.bg;
                    self.ba = res.ba;
                    for (ord, &slot) in ordered_slots.iter().enumerate() {
                        self.vi_states[slot].vel_w = self.init_vels[ord];
                    }
                    self.curr_vel_w = self.init_vels[kf_n - 1];
                    self.vi_initialized = true;
                    if was_init {
                        self.vi_gravity_refined = true;
                        self.pose_graph.refresh_gravity_world(self.gravity_w);
                    } else {
                        self.pose_graph.set_gravity_world(self.gravity_w);
                    }
                    self.kf_preint.reset(self.bg, self.ba);
                }
            }
        }

        if !self.vi_initialized || kf_n < 2 {
            return (false, false);
        }

        let mut cfg = self.vi_ba_cfg;
        let full_iters = cfg.visual.max_iterations;
        if let Some(cap) = max_iters_cap {
            cfg.visual.max_iterations = cap.min(full_iters);
        }
        let pre_ba_newest = keyframes[kf_slot].t_cw;
        let iters = run_visual_inertial_local_ba_with_prior_and_pool(
            keyframes,
            &mut self.vi_states,
            ordered_slots,
            landmarks,
            rect_intr,
            baseline_m,
            &self.t_body_from_rect0,
            self.gravity_w,
            &mut self.bg,
            &mut self.ba,
            Some(&self.vi_marg),
            cfg,
            &mut self.vi_ba_scratch,
            pool,
        );
        if pre_ba_newest.translation_error_m(&keyframes[kf_slot].t_cw) > 0.50 {
            keyframes[kf_slot].t_cw = pre_ba_newest;
        }
        self.bg = self.bg.map(|c| c.clamp(-0.14, 0.14));
        self.ba = self.ba.map(|c| c.clamp(-0.70, 0.70));
        self.curr_vel_w = self.vi_states[kf_slot].vel_w.map(|c| c.clamp(-18.0, 18.0));
        let needs_polish = max_iters_cap.is_some_and(|cap| cap < full_iters && iters >= cap);
        (true, needs_polish)
    }

    /// Runs the deferred second-stage polish quantum of 15-DoF `VI-Schur-Local-BA` on the next
    /// non-KF tracking frame (`NekoSlice` Priority 0, `0 B` heap, bit-exact `1T == 2T == 4T`).
    #[allow(clippy::too_many_arguments)]
    pub fn polish_vi_ba_quantum(
        &mut self,
        kf_slot: usize,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        ordered_slots: &[usize],
        landmarks: &mut [MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pool: Option<&crate::parallel::DeterministicPool>,
        polish_iters: usize,
    ) -> Option<Pose3> {
        if !self.vi_initialized || ordered_slots.len() < 2 || !keyframes[kf_slot].valid {
            return None;
        }
        let old_wc = keyframes[kf_slot].t_cw.inverse();
        let mut cfg = self.vi_ba_cfg;
        cfg.visual.max_iterations = polish_iters.min(cfg.visual.max_iterations);
        let pre_cw = keyframes[kf_slot].t_cw;
        let _ = run_visual_inertial_local_ba_with_prior_and_pool(
            keyframes,
            &mut self.vi_states,
            ordered_slots,
            landmarks,
            rect_intr,
            baseline_m,
            &self.t_body_from_rect0,
            self.gravity_w,
            &mut self.bg,
            &mut self.ba,
            Some(&self.vi_marg),
            cfg,
            &mut self.vi_ba_scratch,
            pool,
        );
        if pre_cw.translation_error_m(&keyframes[kf_slot].t_cw) > 0.25 {
            keyframes[kf_slot].t_cw = pre_cw;
            return None;
        }
        self.bg = self.bg.map(|c| c.clamp(-0.14, 0.14));
        self.ba = self.ba.map(|c| c.clamp(-0.70, 0.70));
        self.curr_vel_w = self.vi_states[kf_slot].vel_w.map(|c| c.clamp(-18.0, 18.0));
        let new_wc = keyframes[kf_slot].t_cw.inverse();
        let delta_w = new_wc.compose(&old_wc.inverse());
        if delta_w.translation().norm() < 0.20 && new_wc.rotation_error_rad(&old_wc) < 0.15 {
            Some(delta_w)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_keyframe_and_run_vi_ba(
        &mut self,
        kf_slot: usize,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        ordered_slots: &[usize],
        landmarks: &mut [MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pool: Option<&crate::parallel::DeterministicPool>,
    ) -> bool {
        self.commit_keyframe_and_run_vi_ba_budgeted(
            kf_slot,
            keyframes,
            ordered_slots,
            landmarks,
            rect_intr,
            baseline_m,
            pool,
            None,
        )
        .0
    }

    /// Fast O(1) synchronous keyframe registration for `NekoSlice`: decides whether to spawn a
    /// `PoseGraph` node and records odometry, `PCM`, and `GlobalSparseBa` observations (`~0.1 ms`).
    /// Returns `Some((new_node_idx, g_opt, reloc_mode, should_query_place))`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_global_kf_node(
        &mut self,
        kf_id: u64,
        timestamp: TimestampNs,
        world_from_rect0: &Pose3,
        landmarks: &mut [MapLandmark],
        world_map: &WorldMap,
        reobs_matches: &[crate::world_map::WorldMapMatch],
        reobs_mask: &[u8],
    ) -> Option<(usize, Option<Vector3<f64>>, bool, bool)> {
        let reloc_mode = self.reloc_kfs_remaining > 0;
        self.kfs_since_pg = self.kfs_since_pg.saturating_add(1);
        let pg_moved = !self.has_pg_node
            || self.last_pg_pose.translation_error_m(world_from_rect0) >= 0.18
            || self.last_pg_pose.rotation_error_rad(world_from_rect0) >= 0.16
            || self.kfs_since_pg >= 6;
        if !(pg_moved || (reloc_mode && self.kfs_since_pg >= 3)) {
            return None;
        }
        if reloc_mode {
            self.reloc_kfs_remaining = self.reloc_kfs_remaining.saturating_sub(1);
        }
        let g_opt = self.vi_initialized.then_some(self.gravity_w);
        let should_query = reloc_mode || kf_id > self.last_loop_kf_id.saturating_add(6);

        let prev_pg_pose = self.last_pg_pose;
        let rel_odom = self
            .has_pg_node
            .then(|| prev_pg_pose.relative_to(world_from_rect0));
        let trigger_atlas_split = self.has_pg_node
            && ((self.atlas_blackout_armed && self.poor_elapsed_sec < 0.30)
                || self.degraded_frames_since_pg >= 10);
        let (odom_scale, extra_arc_m, is_atlas_tether) = if trigger_atlas_split {
            self.current_atlas_map = self.current_atlas_map.saturating_add(1);
            self.pose_graph.active_atlas_map = self.current_atlas_map;
            self.pose_graph.atlas_splits = self.pose_graph.atlas_splits.saturating_add(1);
            self.atlas_blackout_armed = false;
            (0.06, 1.50, true)
        } else {
            match self.degraded_frames_since_pg {
                0 => (1.0, 0.0, false),
                1 => (0.35, 0.25, false),
                _ => (0.06, 0.90, false),
            }
        };
        self.degraded_frames_since_pg = 0;
        let map_id = self.pose_graph.active_atlas_map;
        let new_node_idx = self.pose_graph.add_node_with_atlas_map(
            kf_id,
            timestamp,
            *world_from_rect0,
            rel_odom,
            g_opt,
            odom_scale,
            map_id,
            is_atlas_tether,
        )?;
        self.pcm
            .record_odometry_node_with_extra_arc(new_node_idx, rel_odom, extra_arc_m);
        self.global_sba
            .record_keyframe_landmarks(new_node_idx, world_from_rect0, landmarks);
        self.global_sba.record_world_reobs(
            new_node_idx,
            world_map,
            reobs_matches,
            reobs_mask,
            landmarks,
        );
        self.last_pg_node_idx = Some(new_node_idx);
        self.last_pg_pose = *world_from_rect0;
        self.has_pg_node = true;
        self.kfs_since_pg = 0;
        Some((new_node_idx, g_opt, reloc_mode, should_query))
    }

    /// Synchronous fallback for global loop closure (used when snapshot dims do not match).
    #[allow(clippy::too_many_arguments)]
    pub fn process_global_loop_closure_for_node(
        &mut self,
        kf_id: u64,
        new_node_idx: usize,
        g_opt: Option<Vector3<f64>>,
        reloc_mode: bool,
        should_query: bool,
        world_from_rect0: &mut Pose3,
        keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
        landmarks: &mut [MapLandmark],
        world_map: &mut WorldMap,
        covis_anchor: Option<WorldMapAnchorResult>,
        covis_obs: &[crate::pnp::StereoObservation],
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        curr_half: Option<&crate::pyramid::PyramidHalfLevels>,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        pool: Option<&crate::parallel::DeterministicPool>,
    ) -> Option<LoopDetection> {
        crate::neko_slice_sync::process_global_loop_sync_fallback(
            self,
            kf_id,
            new_node_idx,
            g_opt,
            reloc_mode,
            should_query,
            world_from_rect0,
            keyframes,
            landmarks,
            world_map,
            covis_anchor,
            covis_obs,
            left_l0,
            right_l0,
            curr_half,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pnp_cfg,
            pool,
        )
    }

    /// Prepares the pose graph up to the exact pre-Global-SBA state (`0` allocs).
    pub fn prepare_pre_sba(
        &mut self,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pnp_cfg: StereoPnpConfig,
    ) {
        crate::atlas_merger::prepare_certivio_pre_sba(self, rect_intr, baseline_m, pnp_cfg);
    }

    /// Finalizes global BA and certifies 6-DoF global optimality (`0` allocs).
    pub fn finalize_global_ba(
        &mut self,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pnp_cfg: StereoPnpConfig,
    ) {
        crate::atlas_merger::finalize_certivio_global_ba(self, rect_intr, baseline_m, pnp_cfg);
    }
}
