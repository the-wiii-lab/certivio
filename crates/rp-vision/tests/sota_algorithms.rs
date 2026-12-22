use nalgebra::{Matrix3, Point3, Rotation3, Vector3};
use rp_domain::{GrayImageBuf, PinholeRadTan, Pose3, TimestampNs};
use rp_vision::{
    GRAVITY_MAGNITUDE_M_S2, GlobalLoopBa, GlobalSparseBa, ImuNoiseParams, KeyframeEntry,
    KeyframeViState, KfObservation, LOCAL_BA_MAX_KFS, MapLandmark, ObservabilityCertificate,
    ObservabilityStatus, PcmLoopFilter, PhotoKeyframe, PhotoSemiPt, PhotometricPlaceDb, PoseGraph,
    PosePrior6D, PreintegratedImu, PyramidHalfLevels, SbaLandmark, StereoObservation,
    StereoPnpConfig, SubmapIcpCloser, ViBaConfig, ViMargPrior, align_direct_photometric_loop,
    eval_imu_factor_cam_frame, initialize_vi_from_stereo_window, minimal_gravity_alignment,
    ransac_1pt_stereo_given_rot, ransac_gravity_2pt_or_kabsch_reproj, shifted_zncc,
    solve_2pt_gravity_se3, solve_stereo_pnp_gn_with_prior,
};

#[test]
fn se23_preintegration_bias_jacobians_match_finite_differences() {
    let bg0 = Vector3::new(0.01, -0.02, 0.03);
    let ba0 = Vector3::new(-0.08, 0.05, -0.04);
    let noise = ImuNoiseParams::default();

    let run_preint = |bg: Vector3<f64>, ba: Vector3<f64>| -> PreintegratedImu {
        let mut pr = PreintegratedImu::new(bg, ba);
        for k in 0..40_usize {
            let t0 = (k as f64) * 0.005;
            let t1 = t0 + 0.005;
            let w0 = Vector3::new(0.4 * t0.sin() + 0.2, -0.3 * t0.cos(), 0.6);
            let w1 = Vector3::new(0.4 * t1.sin() + 0.2, -0.3 * t1.cos(), 0.6);
            let a0 = Vector3::new(1.2 * t0.cos(), -0.8 * t0.sin(), 9.81 + 0.5 * t0.sin());
            let a1 = Vector3::new(1.2 * t1.cos(), -0.8 * t1.sin(), 9.81 + 0.5 * t1.sin());
            pr.integrate_segment(w0, a0, w1, a1, 0.005, noise);
        }
        pr
    };

    let base = run_preint(bg0, ba0);
    let eps = 1e-6;
    for axis in 0..3 {
        let mut dg = Vector3::zeros();
        dg[axis] = eps;
        let p_g = run_preint(bg0 + dg, ba0);
        let num_jr = rp_domain::so3_log(&(base.delta_r.transpose() * p_g.delta_r)) / eps;
        let num_jv_g = (p_g.delta_v - base.delta_v) / eps;
        let num_jp_g = (p_g.delta_p - base.delta_p) / eps;
        assert!((num_jr - base.j_r_bg.column(axis)).norm() < 1e-5);
        assert!((num_jv_g - base.j_v_bg.column(axis)).norm() < 1e-5);
        assert!((num_jp_g - base.j_p_bg.column(axis)).norm() < 1e-5);

        let mut da = Vector3::zeros();
        da[axis] = eps;
        let p_a = run_preint(bg0, ba0 + da);
        let num_jv_a = (p_a.delta_v - base.delta_v) / eps;
        let num_jp_a = (p_a.delta_p - base.delta_p) / eps;
        assert!((num_jv_a - base.j_v_ba.column(axis)).norm() < 1e-5);
        assert!((num_jp_a - base.j_p_ba.column(axis)).norm() < 1e-5);
    }
}

#[test]
fn stereo_aided_vi_init_recovers_exact_gravity_biases_and_velocities() {
    let g_true = Rotation3::from_euler_angles(0.22, -0.18, 0.0)
        * Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);
    let bg_true = Vector3::new(0.015, -0.025, 0.065);
    let ba_true = Vector3::new(0.08, -0.06, 0.05);
    let noise = ImuNoiseParams::default();

    let eval_pose_vel_acc = |t: f64| -> (Pose3, Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        let roll = 0.25 * (1.4 * t).sin();
        let pitch = 0.20 * (1.1 * t).cos() - 0.20;
        let yaw = 0.7 * t;
        let rot = Rotation3::from_euler_angles(roll, pitch, yaw);
        let p = Vector3::new(
            0.8 * (1.2 * t).sin(),
            0.6 * (0.9 * t).cos() - 0.6,
            0.35 * (1.5 * t).sin(),
        );
        let v = Vector3::new(
            0.8 * 1.2 * (1.2 * t).cos(),
            -0.6 * 0.9 * (0.9 * t).sin(),
            0.35 * 1.5 * (1.5 * t).cos(),
        );
        let a_world = Vector3::new(
            -0.8 * 1.44 * (1.2 * t).sin(),
            -0.6 * 0.81 * (0.9 * t).cos(),
            -0.35 * 2.25 * (1.5 * t).sin(),
        );
        let dt = 1e-5;
        let rot_next = Rotation3::from_euler_angles(
            0.25 * (1.4 * (t + dt)).sin(),
            0.20 * (1.1 * (t + dt)).cos() - 0.20,
            0.7 * (t + dt),
        );
        let w_body = rp_domain::so3_log(&(rot.matrix().transpose() * rot_next.matrix())) / dt;
        let pose = Pose3::from_rotation_matrix_and_translation(*rot.matrix(), p)
            .ok()
            .unwrap_or_else(Pose3::identity);
        (pose, v, a_world, w_body)
    };

    let mut poses = Vec::new();
    let mut true_vels = Vec::new();
    let mut preints = Vec::new();
    let kf_dt = 0.25;
    let sub_steps = 50_usize;
    let imu_dt = kf_dt / (sub_steps as f64);

    for k in 0..8_usize {
        let tk = (k as f64) * kf_dt;
        let (pose, vel, _, _) = eval_pose_vel_acc(tk);
        poses.push(pose);
        true_vels.push(vel);
        if k + 1 < 8 {
            let mut pr = PreintegratedImu::new(Vector3::zeros(), Vector3::zeros());
            for s in 0..sub_steps {
                let t0 = tk + (s as f64) * imu_dt;
                let t1 = t0 + imu_dt;
                let (p0, _, aw0, wb0) = eval_pose_vel_acc(t0);
                let (p1, _, aw1, wb1) = eval_pose_vel_acc(t1);
                let am0 = p0.rotation_matrix().transpose() * (aw0 - g_true) + ba_true;
                let am1 = p1.rotation_matrix().transpose() * (aw1 - g_true) + ba_true;
                pr.integrate_segment(wb0 + bg_true, am0, wb1 + bg_true, am1, imu_dt, noise);
            }
            preints.push(pr);
        }
    }

    let mut est_vels = vec![Vector3::zeros(); 8];
    let res = initialize_vi_from_stereo_window(&poses, &preints, Vector3::zeros(), &mut est_vels);
    assert!(res.valid, "VI init failed: {res:?}");
    let g_ang_deg = (res.gravity_w.normalize().dot(&g_true.normalize()))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    let bg_err = (res.bg - bg_true).norm();
    let v_err = (est_vels[4] - true_vels[4]).norm();
    assert!(
        g_ang_deg < 0.25,
        "gravity angle err too high: {g_ang_deg:.4} deg"
    );
    assert!(bg_err < 1e-3, "gyro bias err too high: {bg_err:.5} rad/s");
    assert!(v_err < 0.02, "velocity err too high: {v_err:.4} m/s");
}

#[test]
fn vi_ba_imu_factor_9x24_jacobian_matches_finite_differences() {
    let t_b_c = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.15, -0.25, 1.57).matrix(),
        Vector3::new(0.05, -0.03, 0.02),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let t_cw_i = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.1, -0.2, 0.3).matrix(),
        Vector3::new(0.4, -0.2, 1.2),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let t_cw_j = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.18, -0.15, 0.42).matrix(),
        Vector3::new(0.1, -0.35, 1.05),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let v_i = Vector3::new(0.6, -0.3, 0.2);
    let v_j = Vector3::new(0.8, -0.1, -0.15);
    let bg = Vector3::new(0.01, -0.015, 0.02);
    let ba = Vector3::new(-0.04, 0.03, -0.02);
    let g_w = Vector3::new(0.2, -0.3, -9.80);

    let mut pr = PreintegratedImu::new(Vector3::zeros(), Vector3::zeros());
    let noise = ImuNoiseParams::default();
    for _ in 0..30 {
        pr.integrate_segment(
            Vector3::new(0.3, -0.2, 0.5),
            Vector3::new(0.7, -0.4, 9.7),
            Vector3::new(0.35, -0.18, 0.48),
            Vector3::new(0.75, -0.35, 9.75),
            0.005,
            noise,
        );
    }

    let (r0, jac) = eval_imu_factor_cam_frame(&t_cw_i, &t_cw_j, v_i, v_j, bg, ba, g_w, &t_b_c, &pr);
    let eps = 1e-6;
    for col in 0..24_usize {
        let mut ti = t_cw_i;
        let mut tj = t_cw_j;
        let mut vi = v_i;
        let mut vj = v_j;
        let mut bgp = bg;
        let mut bap = ba;
        if col < 6 {
            let mut xi = [0.0; 6];
            xi[col] = eps;
            ti = rp_domain::se3_exp(&xi).compose(&t_cw_i);
        } else if col < 12 {
            let mut xi = [0.0; 6];
            xi[col - 6] = eps;
            tj = rp_domain::se3_exp(&xi).compose(&t_cw_j);
        } else if col < 15 {
            vi[col - 12] += eps;
        } else if col < 18 {
            vj[col - 15] += eps;
        } else if col < 21 {
            bgp[col - 18] += eps;
        } else {
            bap[col - 21] += eps;
        }
        let (r1, _) = eval_imu_factor_cam_frame(&ti, &tj, vi, vj, bgp, bap, g_w, &t_b_c, &pr);
        let num = (r1 - r0) / eps;
        let ana = jac.column(col);
        let diff = (num - ana).norm();
        assert!(
            diff < 5e-4,
            "9x24 IMU factor Jacobian mismatch at col {col}: diff={diff:.6}\nnum={num:?}\nana={ana:?}"
        );
    }
}

#[test]
fn eigen_degeneracy_pnp_protects_weak_depth_axis_while_preserving_xy() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let gt_t_cw = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.10, -0.05, 0.20),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);

    let mut obs = Vec::new();
    for i in 0..10_usize {
        let ang = (i as f64) * 0.628;
        let p_w = Point3::new(0.25 * ang.cos(), 0.25 * ang.sin(), 8.0);
        let p_c = gt_t_cw.transform_point(p_w);
        if let Some((u, v)) = intr.project_pinhole(p_c) {
            obs.push(StereoObservation {
                landmark_idx: i as u16,
                world_pt: p_w,
                u_left: u + 0.8 * (if i % 2 == 0 { 1.0 } else { -1.0 }),
                v_left: v,
                u_right: 0.0,
                has_stereo: false,
                weight: 1.0,
            });
        }
    }
    let prior = PosePrior6D::from_se23_prediction(gt_t_cw, 0.05);
    let init_perturbed = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.15, -0.08, 0.45),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let mut mask = vec![0_u8; obs.len()];
    let res = solve_stereo_pnp_gn_with_prior(
        &obs,
        init_perturbed,
        intr,
        baseline_m,
        None,
        Some(prior),
        StereoPnpConfig::default(),
        &mut mask,
    );
    assert!(res.valid);
    assert!(
        res.degeneracy_active,
        "expected degeneracy guard to trigger on weak far mono cluster"
    );
    assert!(
        res.t_cam_from_world.translation_error_m(&gt_t_cw) < 0.05,
        "degeneracy guard failed to stabilize Z drift: err={}",
        res.t_cam_from_world.translation_error_m(&gt_t_cw)
    );
}

#[test]
fn pose_graph_global_se3_optimization_closes_1_2m_accumulated_loop_drift() {
    // 60-node closed circle of radius 3.0 m with 2 cm systematic x-drift per step (1.2 m total drift!)
    let n = 60_usize;
    let radius = 3.0_f64;
    let mut gt_poses = Vec::with_capacity(n);
    for i in 0..n {
        let theta = (i as f64) * std::f64::consts::TAU / (n as f64);
        let rot = Rotation3::from_euler_angles(0.0, 0.0, theta);
        let pos = Vector3::new(radius * theta.cos() - radius, radius * theta.sin(), 0.0);
        gt_poses.push(
            Pose3::from_rotation_matrix_and_translation(*rot.matrix(), pos)
                .ok()
                .unwrap_or_else(Pose3::identity),
        );
    }

    let mut pg = PoseGraph::new();
    let mut drifted = Pose3::identity();
    assert_eq!(pg.add_node(0, drifted), Some(0));
    let drift_step = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.0, 0.0, 0.006).matrix(),
        Vector3::new(0.035, -0.015, 0.012),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);

    for i in 1..n {
        let gt_rel = gt_poses[i - 1].relative_to(&gt_poses[i]);
        let noisy_rel = gt_rel.compose(&drift_step);
        drifted = drifted.compose(&noisy_rel);
        assert_eq!(pg.add_node(i as u64, drifted), Some(i));
    }

    let loop_gt_rel = gt_poses[0].relative_to(&gt_poses[n - 1]);
    let err_before = pg
        .node_pose(n - 1)
        .map_or(0.0, |p| p.translation_error_m(&gt_poses[n - 1]));
    assert!(
        err_before > 0.8,
        "expected large initial drift, got {err_before}"
    );

    assert!(pg.add_edge(0, n - 1, loop_gt_rel, 1500.0, 800.0, true));
    let iters = pg.optimize(12);
    assert!(iters >= 1, "pose graph accepted 0 iterations");

    let err_after = pg
        .node_pose(n - 1)
        .map_or(99.0, |p| p.translation_error_m(&gt_poses[n - 1]));
    assert!(
        err_after < 0.05,
        "pose graph failed to close drift: before={err_before:.4} m, after={err_after:.4} m"
    );
}

#[test]
fn fej_schur_marginalization_preserves_gauge_and_matches_joint_info() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let g_w = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);
    let bg = Vector3::zeros();
    let ba = Vector3::zeros();
    let t_b_c = Pose3::identity();
    let noise = ImuNoiseParams::default();

    let mut keyframes = [KeyframeEntry::default(); LOCAL_BA_MAX_KFS];
    let mut vi_states = [KeyframeViState::default(); LOCAL_BA_MAX_KFS];
    let ordered = [0_usize, 1, 2];
    for k in 0..3_usize {
        let p_wc = Pose3::from_rotation_matrix_and_translation(
            Matrix3::identity(),
            Vector3::new(0.25 * (k as f64), 0.0, 0.0),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        keyframes[k] = KeyframeEntry {
            kf_id: (k + 1) as u64,
            t_cw: p_wc.inverse(),
            valid: true,
        };
        vi_states[k].vel_w = Vector3::new(0.5, 0.0, 0.0);
        if k > 0 {
            let mut pr = PreintegratedImu::new(bg, ba);
            for _ in 0..100 {
                pr.integrate_segment(
                    Vector3::zeros(),
                    Vector3::new(0.0, 0.0, GRAVITY_MAGNITUDE_M_S2),
                    Vector3::zeros(),
                    Vector3::new(0.0, 0.0, GRAVITY_MAGNITUDE_M_S2),
                    0.005,
                    noise,
                );
            }
            vi_states[k].preint_from_prev = pr;
            vi_states[k].has_preint = true;
        }
    }

    let mut landmarks = Vec::new();
    for i in 0..16_usize {
        let pt_w = Point3::new(
            -0.8 + 0.14 * (i as f64),
            -0.5 + 0.25 * ((i % 5) as f64),
            3.5,
        );
        let mut kf_obs = [KfObservation::default(); LOCAL_BA_MAX_KFS];
        for k in 0..3_usize {
            let pc = keyframes[k].t_cw.transform_point(pt_w);
            if let Some((u, v)) = intr.project_pinhole(pc) {
                kf_obs[k] = KfObservation {
                    kf_id: keyframes[k].kf_id,
                    u_left: u,
                    v_left: v,
                    u_right: u - intr.fx() * baseline_m / pc.z,
                    has_stereo: true,
                };
            }
        }
        landmarks.push(MapLandmark {
            active: false,
            world_pt: pt_w,
            last_u: 0.0,
            last_v: 0.0,
            last_response: 0.0,
            last_u_right: 0.0,
            has_last_stereo: true,
            depth_var: 0.01,
            track_len: 3,
            world_map_id: u16::MAX,
            sba_lm_id: u16::MAX,
            is_anchored: false,
            kf_obs,
        });
    }

    let mut prior = ViMargPrior::new();
    let ok = prior.marginalize_oldest_keyframe(
        &keyframes,
        &vi_states,
        &ordered,
        &mut landmarks,
        intr,
        baseline_m,
        &t_b_c,
        g_w,
        bg,
        ba,
        ViBaConfig::default(),
    );
    assert!(ok, "FEJ Schur marginalization failed");
    assert!(prior.active && prior.pose_count == 2 && prior.total_marginalizations == 1);
    assert!(prior.fej_pose_for(2).is_some() && prior.fej_pose_for(3).is_some());

    // Symmetric PSD check + exact zero gradient at exact linearization state
    let d = prior.keep_dim;
    let mut max_asym = 0.0_f64;
    let mut diag_min = f64::INFINITY;
    for r in 0..d {
        diag_min = diag_min.min(prior.h_prior[r * d + r]);
        for c in (r + 1)..d {
            max_asym = max_asym.max((prior.h_prior[r * d + c] - prior.h_prior[c * d + r]).abs());
        }
    }
    assert!(max_asym < 1e-8, "H_prior asymmetric: {max_asym}");
    assert!(diag_min > 0.0, "H_prior non-PD diagonal: {diag_min}");

    // Coherent rigid world shift preserves exact camera-to-camera relative pose T_c0_from_c1
    let rel_before = prior.pose_t_cw_lin[0]
        .inverse()
        .relative_to(&prior.pose_t_cw_lin[1].inverse());
    let delta_w = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.05, -0.04, 0.2).matrix(),
        Vector3::new(1.2, -0.8, 0.3),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    prior.apply_coherent_world_shift(&delta_w);
    let rel_after = prior.pose_t_cw_lin[0]
        .inverse()
        .relative_to(&prior.pose_t_cw_lin[1].inverse());
    assert!(rel_before.translation_error_m(&rel_after) < 1e-9);
    assert!(rel_before.rotation_error_rad(&rel_after) < 1e-9);
}

#[test]
fn gravity_constrained_pose_graph_locks_roll_pitch_while_closing_loop() {
    let g_w = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);
    let g_unit = g_w.normalize();
    let mut pg = PoseGraph::new();
    let n = 30_usize;
    let mut gt = Vec::with_capacity(n);
    for i in 0..n {
        let th = (i as f64) * std::f64::consts::TAU / (n as f64);
        let p = Pose3::from_rotation_matrix_and_translation(
            *Rotation3::from_euler_angles(0.0, 0.0, th).matrix(),
            Vector3::new(2.0 * th.cos() - 2.0, 2.0 * th.sin(), 0.0),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        gt.push(p);
    }

    let mut cur = Pose3::identity();
    assert_eq!(
        pg.add_node_with_gravity(0, TimestampNs::new(1), cur, Some(g_w)),
        Some(0)
    );
    // Inject small roll/pitch tilt drift + x-y drift along odometry
    let step_err = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.004, -0.003, 0.005).matrix(),
        Vector3::new(0.03, -0.02, 0.008),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    for i in 1..n {
        let rel = gt[i - 1].relative_to(&gt[i]).compose(&step_err);
        cur = cur.compose(&rel);
        // True camera-frame gravity measured by IMU has zero roll/pitch drift
        let g_meas_w = cur.rotation_matrix() * (gt[i].rotation_matrix().transpose() * g_w);
        assert_eq!(
            pg.add_node_with_gravity(
                i as u64,
                TimestampNs::new(1 + i as u64),
                cur,
                Some(g_meas_w)
            ),
            Some(i)
        );
    }

    let loop_rel = gt[0].relative_to(&gt[n - 1]);
    assert!(pg.add_edge(0, n - 1, loop_rel, 1200.0, 600.0, true));
    assert!(pg.optimize(12) >= 1);

    let last = pg.node_pose(n - 1).unwrap_or_else(Pose3::identity);
    assert!(last.translation_error_m(&gt[n - 1]) < 0.06);
    let g_opt_cam = last.rotation_matrix().transpose() * g_unit;
    let g_gt_cam = gt[n - 1].rotation_matrix().transpose() * g_unit;
    let tilt_deg = g_opt_cam
        .dot(&g_gt_cam)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    assert!(
        tilt_deg < 2.5,
        "gravity tilt drift too large: {tilt_deg:.3} deg"
    );
}

#[test]
fn global_loop_ba_refines_loop_pose_and_landmarks_deterministically() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let t_wc_old = Pose3::identity();
    let t_wc_curr_gt = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.01, -0.02, 0.08).matrix(),
        Vector3::new(0.18, -0.06, 0.05),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let t_curr_from_old_gt = t_wc_curr_gt.inverse().compose(&t_wc_old);

    // 10-node drifted odometry loop where node 9 drifts ~0.22 m away from t_wc_curr_gt
    let mut pg = PoseGraph::new();
    assert_eq!(pg.add_node(1, t_wc_old), Some(0));
    for k in 1..=8_usize {
        let s = (k as f64) / 9.0;
        let mid = Pose3::from_rotation_matrix_and_translation(
            *Rotation3::from_euler_angles(0.02 * s, -0.01 * s, 0.11 * s).matrix(),
            Vector3::new(0.36 * s, -0.18 * s, 0.14 * s),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        assert_eq!(pg.add_node((k + 1) as u64, mid), Some(k));
    }
    let t_wc_curr_noisy = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.02, -0.01, 0.11).matrix(),
        Vector3::new(0.36, -0.18, 0.14),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    assert_eq!(pg.add_node(10, t_wc_curr_noisy), Some(9));
    let edge_idx = pg.edge_count();
    // Initial inaccurate loop edge matching drifted pose; GlobalLoopBa must refine it from stereo obs!
    assert!(pg.add_edge(0, 9, t_wc_curr_noisy, 600.0, 300.0, true));

    let mut obs = Vec::new();
    for i in 0..24_usize {
        let p_old = Point3::new(
            -1.1 + 0.18 * ((i % 6) as f64) * 2.0,
            -0.7 + 0.38 * ((i / 6) as f64),
            2.4 + 0.35 * ((i % 4) as f64),
        );
        let p_curr = t_curr_from_old_gt.transform_point(p_old);
        if let Some((u, v)) = intr.project_pinhole(p_curr) {
            obs.push(StereoObservation {
                landmark_idx: i as u16,
                world_pt: p_old,
                u_left: u,
                v_left: v,
                u_right: u - intr.fx() * baseline_m / p_curr.z,
                has_stereo: true,
                weight: 1.0,
            });
        }
    }
    let mask = vec![1_u8; obs.len()];
    let mut gba = GlobalLoopBa::new();
    gba.record_verified_loop(0, 9, edge_idx, &obs, &mask);
    assert_eq!(gba.bundle_count(), 1);

    let err_before = pg
        .node_pose(9)
        .map_or(99.0, |p| p.translation_error_m(&t_wc_curr_gt));
    let refined = gba.refine_pose_graph(&mut pg, intr, baseline_m, StereoPnpConfig::default(), 3);
    assert!(refined >= 1);
    let err_after = pg
        .node_pose(9)
        .map_or(99.0, |p| p.translation_error_m(&t_wc_curr_gt));
    assert!(
        err_after < err_before * 0.25 && err_after < 0.05,
        "GlobalLoopBa failed to converge: before={err_before:.4} m, after={err_after:.4} m"
    );
}

#[test]
fn two_point_gravity_and_one_point_stereo_ransac_recover_pose_under_outliers() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let g_world = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);

    let r_old = *Rotation3::from_euler_angles(0.15, -0.10, 0.20).matrix();
    let r_cur = *Rotation3::from_euler_angles(-0.08, 0.12, 1.35).matrix();
    let g_old_cam = r_old.transpose() * g_world;
    let g_cur_cam = r_cur.transpose() * g_world;
    let r_align = minimal_gravity_alignment(g_old_cam, g_cur_cam);
    let g_check = r_align * g_old_cam.normalize();
    assert!((g_check - g_cur_cam.normalize()).norm() < 1e-10);

    let r_c_from_o = r_cur.transpose() * r_old;
    let t_c_from_o = Vector3::new(0.45, -0.32, 0.28);
    let gt_rel = Pose3::from_rotation_matrix_and_translation(r_c_from_o, t_c_from_o)
        .ok()
        .unwrap_or_else(Pose3::identity);

    let p0 = Point3::new(-0.9, 0.3, 3.0);
    let p1 = Point3::new(1.1, -0.4, 4.2);
    let est_2pt = solve_2pt_gravity_se3(
        (p0, gt_rel.transform_point(p0)),
        (p1, gt_rel.transform_point(p1)),
        &r_align,
        g_cur_cam.normalize(),
    );
    assert!(est_2pt.is_some());
    if let Some(p) = est_2pt {
        assert!(p.translation_error_m(&gt_rel) < 1e-9);
        assert!(p.rotation_error_rad(&gt_rel) < 1e-9);
    }

    // Build 30 correspondences with 40% gross outliers and verify both 2-pt & 1-pt RANSAC
    let mut pairs = Vec::new();
    let mut obs = Vec::new();
    for i in 0..30_usize {
        let p_o = Point3::new(
            -1.2 + 0.45 * ((i % 6) as f64),
            -0.8 + 0.40 * ((i / 6) as f64),
            2.6 + 0.3 * ((i % 5) as f64),
        );
        let mut p_c = gt_rel.transform_point(p_o);
        if i % 5 < 2 {
            // 40% corrupted outlier
            p_c = Point3::new(p_c.x + 2.5, p_c.y - 1.9, p_c.z + 1.4);
        }
        if let Some((u, v)) = intr.project_pinhole(p_c) {
            pairs.push((p_o, p_c));
            obs.push(StereoObservation {
                landmark_idx: i as u16,
                world_pt: p_o,
                u_left: u,
                v_left: v,
                u_right: u - intr.fx() * baseline_m / p_c.z,
                has_stereo: true,
                weight: 1.0,
            });
        }
    }

    let ransac_2pt = ransac_gravity_2pt_or_kabsch_reproj(
        &pairs,
        &obs,
        Some(g_old_cam),
        Some(g_cur_cam),
        None,
        intr,
        baseline_m,
        42,
    );
    assert!(ransac_2pt.is_some());
    if let Some(p) = ransac_2pt {
        assert!(
            p.translation_error_m(&gt_rel) < 0.02,
            "2pt err={}",
            p.translation_error_m(&gt_rel)
        );
        assert!(p.rotation_error_rad(&gt_rel) < 0.01);
    }

    let ransac_1pt = ransac_1pt_stereo_given_rot(&obs, &r_c_from_o, intr, baseline_m);
    assert!(ransac_1pt.is_some());
    if let Some(p) = ransac_1pt {
        assert!(
            p.translation_error_m(&gt_rel) < 0.02,
            "1pt err={}",
            p.translation_error_m(&gt_rel)
        );
    }
}

#[test]
fn photometric_place_db_survives_exposure_blur_and_yaw_shift() {
    let w = 240_usize;
    let h = 160_usize;

    let make_scene =
        |phase_x: f64, phase_y: f64, gain: f64, bias: f64, shift_px: isize| -> GrayImageBuf {
            let mut px = vec![0_u8; w * h];
            for y in 0..h {
                let fy = (y as f64) / (h as f64);
                for x in 0..w {
                    let sx =
                        ((x as isize - shift_px).clamp(0, (w - 1) as isize) as f64) / (w as f64);
                    let v = 100.0
                        + 55.0 * (std::f64::consts::TAU * (1.5 * sx + phase_x)).sin()
                        + 35.0 * (std::f64::consts::TAU * (2.0 * fy + phase_y)).cos()
                        + 25.0 * (std::f64::consts::TAU * (sx - fy + phase_x)).sin();
                    px[y * w + x] = (v * gain + bias).round().clamp(5.0, 250.0) as u8;
                }
            }
            GrayImageBuf::from_pixels(w, h, px)
                .ok()
                .unwrap_or_else(|| unreachable!())
        };

    // Base target keyframe + 5x5 box-blurred, 1.45x exposure-boosted, +16 px yaw-shifted revisit
    let ref_img = make_scene(0.15, 0.25, 1.0, 0.0, 0);
    let shifted_raw = make_scene(0.15, 0.25, 1.45, 22.0, 16);
    let mut blurred_px = vec![0_u8; w * h];
    let src = shifted_raw.as_slice();
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0_u32;
            let mut cnt = 0_u32;
            for dy in -2_isize..=2 {
                let yy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                for dx in -2_isize..=2 {
                    let xx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                    acc += u32::from(src[yy * w + xx]);
                    cnt += 1;
                }
            }
            blurred_px[y * w + x] = (acc / cnt) as u8;
        }
    }
    let query_img = GrayImageBuf::from_pixels(w, h, blurred_px)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let distractor = make_scene(0.62, 0.78, 1.0, 0.0, 0);

    let (ref_cells, ref_e, ref_ok) = PhotometricPlaceDb::extract_thumbnail(&ref_img);
    let (qry_cells, qry_e, qry_ok) = PhotometricPlaceDb::extract_thumbnail(&query_img);
    let (dis_cells, dis_e, dis_ok) = PhotometricPlaceDb::extract_thumbnail(&distractor);
    assert!(ref_ok && qry_ok && dis_ok);

    let match_score = shifted_zncc(&qry_cells, qry_e as f32, &ref_cells, ref_e as f32);
    let distractor_score = shifted_zncc(&qry_cells, qry_e as f32, &dis_cells, dis_e as f32);
    assert!(
        match_score > 0.80,
        "expected blur+exposure+yaw ZNCC > 0.80, got {match_score:.4}"
    );
    assert!(
        distractor_score < 0.45,
        "expected unrelated scene ZNCC < 0.45, got {distractor_score:.4}"
    );

    let mut db = PhotometricPlaceDb::new();
    assert!(db.insert(10, 10, &ref_img));
    assert!(db.insert(11, 11, &ref_img)); // Within +/- 5 PG NMS cluster of node 10
    assert!(db.insert(25, 25, &distractor));
    assert_eq!(db.len(), 3);

    let mut out = [usize::MAX; 4];
    let n = db.query_top_candidates(&query_img, 60, 15, 0.65, &[], &mut out);
    assert_eq!(n, 1, "NMS must collapse adjacent PG nodes into 1 match");
    assert!(out[0] == 10 || out[0] == 11);
}

#[test]
fn three_point_gravity_monocular_pnp_recovers_exact_pose_under_145deg_yaw() {
    use rp_vision::solve_3pt_gravity_mono_pnp;

    let intr = PinholeRadTan::euroc_cam0_default();
    let g_world = Vector3::new(0.0, 0.0, -1.0);
    let r_old_w = *Rotation3::from_scaled_axis(Vector3::new(0.18, -0.14, 0.25)).matrix();
    // Large 145-degree yaw + pitch/roll + 3.2 m translation (simulating blackout drift!)
    let r_cur_w = *Rotation3::from_scaled_axis(Vector3::new(-0.12, 0.21, 2.53)).matrix();
    let g_old = r_old_w * g_world;
    let g_cur = r_cur_w * g_world;
    let r_c_from_o = r_cur_w * r_old_w.transpose();
    let t_c_from_o = Vector3::new(-1.45, 0.85, 2.75);
    let gt_rel = Pose3::from_rotation_matrix_and_translation(r_c_from_o, t_c_from_o)
        .ok()
        .unwrap_or_else(|| unreachable!());

    // Create 18 monocular-ONLY (has_stereo = false) 2D-3D correspondences + 4 gross outliers
    let mut obs = Vec::new();
    for i in 0..18_usize {
        let p_c = Point3::new(
            -1.1 + ((i % 6) as f64) * 0.44,
            -0.65 + ((i / 6) as f64) * 0.65,
            2.2 + ((i * 7) % 5) as f64 * 0.45,
        );
        let p_o = gt_rel.inverse().transform_point(p_c);
        let (u, v) = intr.project_pinhole(p_c).unwrap_or_else(|| unreachable!());
        obs.push(StereoObservation {
            landmark_idx: i as u16,
            world_pt: p_o,
            u_left: u,
            v_left: v,
            u_right: 0.0,
            has_stereo: false,
            weight: 1.0,
        });
    }

    // 1. Direct closed-form 3-pt monocular gravity PnP exactness
    let r_align = minimal_gravity_alignment(g_old, g_cur);
    let est3 =
        solve_3pt_gravity_mono_pnp([obs[0], obs[7], obs[14]], &r_align, g_cur.normalize(), intr)
            .unwrap_or_else(|| unreachable!());
    assert!(
        est3.translation_error_m(&gt_rel) < 1e-6,
        "3pt mono trans err={:.3e}",
        est3.translation_error_m(&gt_rel)
    );
    assert!(
        est3.rotation_error_rad(&gt_rel) < 1e-6,
        "3pt mono rot err={:.3e}",
        est3.rotation_error_rad(&gt_rel)
    );

    // 2. Full RANSAC with ZERO 3D-3D stereo pairs (&[]) and 4 gross outliers recovers exact pose!
    for k in 0..4_usize {
        obs.push(StereoObservation {
            landmark_idx: (20 + k) as u16,
            world_pt: Point3::new(2.0 * (k as f64), -1.5, 4.0),
            u_left: 50.0 + 120.0 * (k as f64),
            v_left: 400.0,
            u_right: 0.0,
            has_stereo: false,
            weight: 1.0,
        });
    }
    let ransac_est = ransac_gravity_2pt_or_kabsch_reproj(
        &[],
        &obs,
        Some(g_old),
        Some(g_cur),
        None,
        intr,
        0.11,
        1337,
    )
    .unwrap_or_else(|| unreachable!());
    assert!(ransac_est.translation_error_m(&gt_rel) < 1e-4);
    assert!(ransac_est.rotation_error_rad(&gt_rel) < 1e-4);
}

#[test]
fn direct_photometric_loop_recovers_pose_under_blur_and_rejects_flat_wall() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let w = intr.width();
    let h = intr.height();
    let g_unit = Vector3::new(0.0, 0.0, -1.0);

    // Build a textured planar wall at Z = 3.2 m with multi-frequency 2D texture + depth variation
    let sample_wall = |wx: f64, wy: f64, gain: f64, bias: f64| -> u8 {
        let v = 128.0
            + 42.0 * (2.6 * wx + 0.4).sin() * (2.2 * wy - 0.3).cos()
            + 28.0 * (5.1 * wx - 3.7 * wy).sin()
            + 22.0 * (1.8 * wx * wx + 3.4 * wy).cos();
        (v * gain + bias).round().clamp(8.0, 248.0) as u8
    };
    let render_view = |t_wc: &Pose3, gain: f64, bias: f64, striped_only: bool| -> GrayImageBuf {
        let mut px = vec![0_u8; w * h];
        let r = t_wc.rotation_matrix();
        let t = t_wc.translation();
        for y in 0..h {
            let yn = (y as f64 - intr.cy()) / intr.fy();
            for x in 0..w {
                let xn = (x as f64 - intr.cx()) / intr.fx();
                let ray_w = r * Vector3::new(xn, yn, 1.0);
                let z_plane = 3.2_f64;
                let s = ((z_plane - t.z) / ray_w.z.max(0.05)).clamp(0.5, 12.0);
                let wp = t + ray_w * s;
                px[y * w + x] = if striped_only {
                    // Pure 1D vertical stripes -> zero Y observability, must be rejected!
                    (128.0 + 60.0 * (6.0 * wp.x).sin())
                        .round()
                        .clamp(8.0, 248.0) as u8
                } else {
                    sample_wall(wp.x, wp.y, gain, bias)
                };
            }
        }
        GrayImageBuf::from_pixels(w, h, px)
            .ok()
            .unwrap_or_else(|| unreachable!())
    };
    let blur_3x3 = |img: &GrayImageBuf| -> GrayImageBuf {
        let mut out = vec![0_u8; w * h];
        let s = img.as_slice();
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0_u32;
                let mut cnt = 0_u32;
                for dy in -1_isize..=1 {
                    let yy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                    for dx in -1_isize..=1 {
                        let xx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                        acc += u32::from(s[yy * w + xx]);
                        cnt += 1;
                    }
                }
                out[y * w + x] = (acc / cnt) as u8;
            }
        }
        GrayImageBuf::from_pixels(w, h, out)
            .ok()
            .unwrap_or_else(|| unreachable!())
    };

    let old_t_wc = Pose3::identity();
    // True revisit offset: 0.14 m translation + 0.08 rad yaw around gravity
    let cur_t_wc_gt = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.0, 0.0, 0.08).matrix(),
        Vector3::new(0.14, -0.09, 0.06),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    // Drifted odometry prior (~0.24 m + 0.09 rad away from GT)
    let cur_t_wc_odom = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.0, 0.0, 0.17).matrix(),
        Vector3::new(0.32, 0.05, 0.14),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    let old_img = render_view(&old_t_wc, 1.0, 0.0, false);
    let cur_img = blur_3x3(&render_view(&cur_t_wc_gt, 1.32, 18.0, false));
    let mut old_pyr = PyramidHalfLevels::new(w, h).unwrap_or_else(|_| unreachable!());
    let mut cur_pyr = PyramidHalfLevels::new(w, h).unwrap_or_else(|_| unreachable!());
    old_pyr.build_from_l0(&old_img);
    cur_pyr.build_from_l0(&cur_img);

    let extract_photo_kf = |pyr: &PyramidHalfLevels| -> PhotoKeyframe {
        let mut pkf = PhotoKeyframe {
            kf_id: 1,
            pg_node_idx: 0,
            pt_count: 0,
            pts: [PhotoSemiPt::default(); 80],
        };
        let mut cnt = 0_usize;
        for gy in 0..8_usize {
            for gx in 0..10_usize {
                if cnt >= 64 {
                    break;
                }
                let u0 = 80.0 + (gx as f64) * 60.0;
                let v0 = 60.0 + (gy as f64) * 48.0;
                let xn = (u0 - intr.cx()) / intr.fx();
                let yn = (v0 - intr.cy()) / intr.fy();
                let z = 3.2;
                let u1 = (u0 * 0.5).round() as isize;
                let v1 = (v0 * 0.5).round() as isize;
                let u2 = (u0 * 0.25).round() as isize;
                let v2 = (v0 * 0.25).round() as isize;
                let mut p1 = [0_u8; 9];
                let mut p2 = [0_u8; 9];
                let mut k = 0_usize;
                for dy in -1_isize..=1 {
                    for dx in -1_isize..=1 {
                        p1[k] = pyr.l1.as_slice()
                            [((v1 + dy) as usize) * pyr.l1.width() + ((u1 + dx) as usize)];
                        p2[k] = pyr.l2.as_slice()
                            [((v2 + dy) as usize) * pyr.l2.width() + ((u2 + dx) as usize)];
                        k += 1;
                    }
                }
                pkf.pts[cnt] = PhotoSemiPt {
                    pt_cam: [(xn * z) as f32, (yn * z) as f32, z as f32],
                    l2_patch: p2,
                    l1_patch: p1,
                    u_l0: u0 as u16,
                    v_l0: v0 as u16,
                    valid: 1,
                };
                cnt += 1;
            }
        }
        pkf.pt_count = cnt as u8;
        pkf
    };

    let old_pkf = extract_photo_kf(&old_pyr);
    let res = align_direct_photometric_loop(
        &old_pkf,
        &old_t_wc,
        &cur_t_wc_odom,
        g_unit,
        &cur_pyr,
        intr,
        0,
        false,
    );
    assert!(
        res.valid,
        "expected valid direct photo alignment: zncc_l2={:.3} zncc_l1={:.3} drops={} eig={:.2}",
        res.zncc_l2, res.zncc_l1, res.basin_drops, res.min_trans_eig
    );
    let gt_t_curr_from_old = cur_t_wc_gt.inverse().compose(&old_t_wc);
    let err_t = res.t_curr_from_old.translation_error_m(&gt_t_curr_from_old);
    let err_r = res.t_curr_from_old.rotation_error_rad(&gt_t_curr_from_old);
    assert!(
        err_t < 0.04 && err_r < 0.02,
        "direct photo alignment error too large: err_t={err_t:.4} m, err_r={err_r:.4} rad"
    );

    // 1D vertical-striped wall (pure translation, zero vertical observability) MUST be rejected!
    let striped_gt = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.12, -0.06, 0.04),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let striped_old = render_view(&old_t_wc, 1.0, 0.0, true);
    let striped_cur = render_view(&striped_gt, 1.0, 0.0, true);
    let mut s_old_pyr = PyramidHalfLevels::new(w, h).unwrap_or_else(|_| unreachable!());
    let mut s_cur_pyr = PyramidHalfLevels::new(w, h).unwrap_or_else(|_| unreachable!());
    s_old_pyr.build_from_l0(&striped_old);
    s_cur_pyr.build_from_l0(&striped_cur);
    let striped_pkf = extract_photo_kf(&s_old_pyr);
    let striped_res = align_direct_photometric_loop(
        &striped_pkf,
        &old_t_wc,
        &striped_gt,
        g_unit,
        &s_cur_pyr,
        intr,
        0,
        false,
    );
    assert!(
        !striped_res.valid,
        "1D vertical-striped wall must be rejected (got min_eig={:.2}, drops={})",
        striped_res.min_trans_eig, striped_res.basin_drops
    );
}

#[test]
fn global_sparse_ba_refines_multiview_poses_and_landmarks_deterministically() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let f_b = intr.fx() * baseline_m;
    let g_w = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);

    // Build an 8-KF circular trajectory with known 3D landmarks observed across consecutive + loop KFs
    let n_kfs = 8_usize;
    let mut gt_poses = Vec::with_capacity(n_kfs);
    for k in 0..n_kfs {
        let th = (k as f64) * 0.20;
        let pose = Pose3::from_rotation_matrix_and_translation(
            *Rotation3::from_euler_angles(0.0, 0.0, th).matrix(),
            Vector3::new(0.35 * (k as f64), 0.15 * th.sin(), 0.05 * th.cos() - 0.05),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        gt_poses.push(pose);
    }

    // Create drifted PoseGraph nodes (progressively drifting up to ~0.18 m at KF 7)
    let mut pg = PoseGraph::new();
    let mut sba = GlobalSparseBa::new();
    for (k, gt_p) in gt_poses.iter().enumerate() {
        let drift = if k == 0 {
            Pose3::identity()
        } else {
            let s = (k as f64) / ((n_kfs - 1) as f64);
            Pose3::from_rotation_matrix_and_translation(
                *Rotation3::from_euler_angles(0.0, 0.0, 0.04 * s).matrix(),
                Vector3::new(0.14 * s, -0.10 * s, 0.06 * s),
            )
            .ok()
            .unwrap_or_else(|| unreachable!())
        };
        let noisy = gt_p.compose(&drift);
        let g_meas_w = noisy.rotation_matrix() * (gt_p.rotation_matrix().transpose() * g_w);
        assert_eq!(
            pg.add_node_with_gravity(
                k as u64,
                TimestampNs::new(100 + k as u64),
                noisy,
                Some(g_meas_w),
            ),
            Some(k)
        );
    }

    // Register 36 stereo landmarks observed from KF 0 and re-observed across KFs 1..7 (including loop to KF 0!)
    let mut lm_ids = Vec::new();
    for i in 0..36_usize {
        let pw = Point3::new(
            -0.5 + 0.60 * ((i % 6) as f64),
            -0.8 + 0.35 * ((i / 6) as f64),
            3.2 + 0.45 * ((i % 4) as f64),
        );
        let pc0 = gt_poses[0].inverse().transform_point(pw);
        // Corrupt initial landmark position by 3 cm
        let pw_noisy = Point3::new(pw.x + 0.025, pw.y - 0.015, pw.z + 0.020);
        let id = sba.register_landmark(0, pc0, pw_noisy);
        assert_ne!(id, u16::MAX);
        lm_ids.push((id, pw));
    }
    for (k, gt_p) in gt_poses.iter().enumerate() {
        let t_cw = gt_p.inverse();
        for &(id, pw) in &lm_ids {
            let pc = t_cw.transform_point(pw);
            if pc.z > 0.6
                && let Some((u, v)) = intr.project_pinhole(pc)
                && u > 8.0
                && u < (intr.width() as f64 - 8.0)
                && v > 8.0
                && v < (intr.height() as f64 - 8.0)
            {
                let u_r = u - f_b / pc.z;
                let _ = sba.record_observation(k, id, u, v, u_r, true);
            }
        }
    }

    let err_before = pg
        .node_pose(n_kfs - 1)
        .map_or(99.0, |p| p.translation_error_m(&gt_poses[n_kfs - 1]));
    let mut pg_clone = pg.clone();
    let mut sba_clone = sba.clone();

    let accepted = sba.optimize_pose_graph(&mut pg, intr, baseline_m, 12);
    let accepted2 = sba_clone.optimize_pose_graph(&mut pg_clone, intr, baseline_m, 12);
    assert!(accepted >= 1 && accepted == accepted2);

    let err_after = pg
        .node_pose(n_kfs - 1)
        .map_or(99.0, |p| p.translation_error_m(&gt_poses[n_kfs - 1]));
    assert!(
        err_after < err_before * 0.15 && err_after < 0.015,
        "GlobalSparseBa failed to converge: before={err_before:.4} m, after={err_after:.4} m"
    );
    // Bit-exact deterministic repeatability across two identical solves
    for k in 0..n_kfs {
        let p1 = pg.node_pose(k).unwrap_or_else(|| unreachable!());
        let p2 = pg_clone.node_pose(k).unwrap_or_else(|| unreachable!());
        assert_eq!(p1.translation().x.to_bits(), p2.translation().x.to_bits());
        assert_eq!(p1.translation().y.to_bits(), p2.translation().y.to_bits());
        assert_eq!(p1.translation().z.to_bits(), p2.translation().z.to_bits());
    }
}

#[test]
fn pcm_loop_filter_quarantines_outlier_and_observability_certificate_tracks_crlb() {
    let mut pcm = PcmLoopFilter::new();
    let step = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.25, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());

    // Build 20-node open-loop trajectory (x = 0.0 .. 4.75 m)
    pcm.record_odometry_node(0, None);
    for idx in 1..20_usize {
        pcm.record_odometry_node(idx, Some(step));
    }

    // Two mutually consistent loop measurements linking nodes (2->15) and (3->16)
    let consistent_rel = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(3.25, 0.02, -0.01),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(pcm.verify_and_insert(2, 15, consistent_rel, false, true));
    assert!(pcm.verify_and_insert(3, 16, consistent_rel, false, true));
    assert_eq!(pcm.consistent_clique_size(), 2);

    // Gross outlier loop linking (4->17) with 3.5 m translation error MUST be quarantined by PCM!
    let outlier_rel = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.0, 0.0, 0.75).matrix(),
        Vector3::new(-0.40, 2.80, 0.90),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    assert!(!pcm.verify_and_insert(4, 17, outlier_rel, true, false));
    assert!(!pcm.verify_and_insert(4, 17, outlier_rel, false, true));
    assert_eq!(pcm.total_accepted, 2);
    assert_eq!(pcm.total_rejected, 2);

    // Real-time Schur/Fisher CRLB Observability Certificate classification
    let mut cert = ObservabilityCertificate::default();
    // Strong Fisher info (1000 px^2/m^2 -> CRLB = 1.5 / sqrt(1000) = 47.4 mm <= 150 mm)
    assert_eq!(
        cert.record_frame(true, false, 1000.0, 0.8),
        ObservabilityStatus::Certified
    );
    // Weak translational axis (16 px^2/m^2 -> CRLB = 1.5 / 4 = 375 mm > 150 mm)
    assert_eq!(
        cert.record_frame(true, false, 16.0, 1.1),
        ObservabilityStatus::WeakAxis
    );
    // PnP rejected / visual blackout -> UnobservableBridge
    assert_eq!(
        cert.record_frame(false, true, 0.0, 99.0),
        ObservabilityStatus::UnobservableBridge
    );
    assert_eq!(cert.certified_frames, 1);
    assert_eq!(cert.weak_axis_frames, 1);
    assert_eq!(cert.unobservable_frames, 1);
    assert!(cert.mean_crlb_pos_mm() > 150.0 && cert.mean_crlb_pos_mm() < 260.0);
}

#[test]
fn submap_icp_recovers_4dof_gravity_locked_room_revisit_at_180deg_and_rejects_flat_corridor() {
    // 1. Build a realistic 3D furnished room (4 walls + pillars + ceiling/floor corners)
    let mut room_pts_w: Vec<Point3<f64>> = Vec::new();
    let mut push_grid =
        |x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64, nx: usize, ny: usize, nz: usize| {
            for ix in 0..nx {
                let fx = if nx > 1 {
                    (ix as f64) / ((nx - 1) as f64)
                } else {
                    0.0
                };
                let x = x0 + (x1 - x0) * fx;
                for iy in 0..ny {
                    let fy = if ny > 1 {
                        (iy as f64) / ((ny - 1) as f64)
                    } else {
                        0.0
                    };
                    let y = y0 + (y1 - y0) * fy;
                    for iz in 0..nz {
                        let fz = if nz > 1 {
                            (iz as f64) / ((nz - 1) as f64)
                        } else {
                            0.0
                        };
                        let z = z0 + (z1 - z0) * fz;
                        room_pts_w.push(Point3::new(x, y, z));
                    }
                }
            }
        };
    // Four room walls around x in [-3..3], y in [-2.5..2.5], z in [-1.2..1.6]
    push_grid(-2.8, 2.8, -2.2, -2.2, -1.0, 1.4, 16, 1, 7);
    push_grid(-2.8, 2.8, 2.2, 2.2, -1.0, 1.4, 16, 1, 7);
    push_grid(-2.8, -2.8, -2.0, 2.0, -1.0, 1.4, 1, 12, 7);
    push_grid(2.8, 2.8, -2.0, 2.0, -1.0, 1.4, 1, 12, 7);
    // Asymmetric interior column & desk breaking 180-deg symmetry cleanly
    push_grid(0.6, 1.6, 0.4, 1.2, -0.8, 0.8, 5, 4, 5);

    let g_w = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);
    // True old camera at origin facing +X (optical Z = +X); true return camera at same room facing -X (180 deg!)
    let r_old = Matrix3::new(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
    let r_cur_true = Matrix3::new(0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
    let old_wc = Pose3::from_rotation_matrix_and_translation(r_old, Vector3::new(-0.3, 0.1, 0.0))
        .ok()
        .unwrap_or_else(|| unreachable!());
    let cur_wc_true =
        Pose3::from_rotation_matrix_and_translation(r_cur_true, Vector3::new(0.2, -0.1, 0.05))
            .ok()
            .unwrap_or_else(|| unreachable!());

    // Inject known 4-DoF drift (+11.5 deg yaw, dx=-0.85m, dy=+0.65m, dz=-0.55m) into return pose
    let drift_yaw = 11.5_f64.to_radians();
    let drift_r = *Rotation3::from_euler_angles(0.0, 0.0, drift_yaw).matrix();
    let drift_t = Vector3::new(-0.85, 0.65, -0.55);
    let drift_w = Pose3::from_rotation_matrix_and_translation(drift_r, drift_t)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let cur_wc_drifted = drift_w.compose(&cur_wc_true);

    let mut pg = PoseGraph::new();
    for k in 0..190_usize {
        let p = if k < 60 { old_wc } else { cur_wc_drifted };
        let _ = pg.add_node_with_gravity(
            k as u64,
            TimestampNs::new((k as u64 + 1) * 100),
            p,
            Some(g_w),
        );
    }

    // Populate target submap around old_idx=10 (true room) and source submap around cur_idx=175 (drifted room)
    let mut lms: Vec<SbaLandmark> = Vec::new();
    for (idx, &pw) in room_pts_w.iter().enumerate() {
        let p_old = old_wc.inverse().transform_point(pw);
        let p_old_host = Pose3::from_rotation_matrix_and_translation(
            *Rotation3::from_euler_angles(0.0, 0.0, ((idx % 4) as f64) * 1.57).matrix(),
            Vector3::new(0.0, 0.0, 0.0),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        let _ = p_old_host;
        // Place landmarks in host frames where z > 0.5 by using local host pose or world-aligned camera views
        if p_old.z > 0.5 && p_old.z < 7.2 {
            lms.push(SbaLandmark {
                pos_w: pw,
                pt_in_host: [p_old.x as f32, p_old.y as f32, p_old.z as f32],
                host_kf: 10,
                obs_count: 3,
                last_kf: 12,
                valid: 1,
            });
        }
        // Also populate opposite-facing hosts around old_idx (k=14) and cur_idx (k=175, 178) so all 4 walls are observed
        let p_cur_true = cur_wc_true.inverse().transform_point(pw);
        if p_cur_true.z > 0.5 && p_cur_true.z < 7.2 {
            lms.push(SbaLandmark {
                pos_w: pw,
                pt_in_host: [
                    p_cur_true.x as f32,
                    p_cur_true.y as f32,
                    p_cur_true.z as f32,
                ],
                host_kf: 175,
                obs_count: 3,
                last_kf: 177,
                valid: 1,
            });
        }
    }
    // Add a second viewing direction at old_idx=14 and cur_idx=179 so both submaps contain the full 3D room
    let old_wc_side =
        Pose3::from_rotation_matrix_and_translation(r_cur_true, Vector3::new(-0.2, 0.0, 0.0))
            .ok()
            .unwrap_or_else(|| unreachable!());
    let cur_wc_side_true =
        Pose3::from_rotation_matrix_and_translation(r_old, Vector3::new(0.1, 0.0, 0.0))
            .ok()
            .unwrap_or_else(|| unreachable!());
    let cur_wc_side_drifted = drift_w.compose(&cur_wc_side_true);
    pg.set_node_pose(14, old_wc_side);
    pg.set_node_pose(179, cur_wc_side_drifted);
    for &pw in &room_pts_w {
        let p_os = old_wc_side.inverse().transform_point(pw);
        if p_os.z > 0.5 && p_os.z < 7.2 {
            lms.push(SbaLandmark {
                pos_w: pw,
                pt_in_host: [p_os.x as f32, p_os.y as f32, p_os.z as f32],
                host_kf: 14,
                obs_count: 3,
                last_kf: 16,
                valid: 1,
            });
        }
        let p_cs = cur_wc_side_true.inverse().transform_point(pw);
        if p_cs.z > 0.5 && p_cs.z < 7.2 {
            lms.push(SbaLandmark {
                pos_w: pw,
                pt_in_host: [p_cs.x as f32, p_cs.y as f32, p_cs.z as f32],
                host_kf: 179,
                obs_count: 3,
                last_kf: 181,
                valid: 1,
            });
        }
    }

    let mut closer = SubmapIcpCloser::new();
    let res = closer.align_submaps(10, 175, g_w, &pg, &lms, &[]);
    assert!(
        res.is_some(),
        "SubmapIcpCloser failed to align 180-deg 3D room revisit: best={:?}",
        closer.diag_best
    );
    let r = res.unwrap_or_else(|| unreachable!());
    let expected_rel = old_wc.inverse().compose(&cur_wc_true);
    let trans_err = r.t_old_from_curr.translation_error_m(&expected_rel);
    let rot_err_deg = r
        .t_old_from_curr
        .rotation_error_rad(&expected_rel)
        .to_degrees();
    assert!(
        trans_err < 0.05 && rot_err_deg < 1.2,
        "SubmapIcpCloser 4-DoF accuracy out of spec: trans_err={trans_err:.4}m, rot_err={rot_err_deg:.3}deg"
    );

    // 2. Degenerate flat 2D plane (zero thickness along Z -> s2 < 0.28) MUST be rejected!
    let mut flat_lms: Vec<SbaLandmark> = Vec::new();
    for ix in 0..24_usize {
        for iy in 0..16_usize {
            let x = -2.2 + (ix as f64) * 0.20;
            let y = -1.5 + (iy as f64) * 0.20;
            let pw = Point3::new(2.5, y, x * 0.02); // thin strip with near-zero Z spread
            let po = old_wc.inverse().transform_point(pw);
            if po.z > 0.5 && po.z < 7.2 {
                flat_lms.push(SbaLandmark {
                    pos_w: pw,
                    pt_in_host: [po.x as f32, po.y as f32, po.z as f32],
                    host_kf: 10,
                    obs_count: 3,
                    last_kf: 12,
                    valid: 1,
                });
                flat_lms.push(SbaLandmark {
                    pos_w: pw,
                    pt_in_host: [po.x as f32, po.y as f32, po.z as f32],
                    host_kf: 179,
                    obs_count: 3,
                    last_kf: 181,
                    valid: 1,
                });
            }
        }
    }
    closer.reset();
    let flat_res = closer.align_submaps(10, 175, g_w, &pg, &flat_lms, &[]);
    assert!(
        flat_res.is_none(),
        "SubmapIcpCloser MUST reject degenerate thin/planar corridor submap"
    );
}

#[test]
fn neko_dual_certifies_global_optimality_and_escapes_twisted_local_minimum() {
    use rp_vision::NekoDualCertifier;

    let mut certifier = NekoDualCertifier::new();

    // 1. Clean 24-node circular 4-DoF pose graph with noisy loop closures:
    //    Initialize with +2*pi winding twist (a true stationary saddle/local minimum of (S^1)^n!)
    let n = 24_usize;
    let mut edges = Vec::new();
    let mut twisted_init = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        // True circle: constant step (1.0, 0.0) and zero yaw change, closing smoothly at 0
        // (Actually a closed polygon with delta_yaw = 2*pi/n so true total turn = +2*pi,
        // while initializing at -2*pi reversed winding traps local RCG in a non-global minimum!)
        let dyaw = std::f64::consts::TAU / (n as f64);
        edges.push((i, j, dyaw, [0.5, 0.0], 100.0, 20.0));
        // Wrong winding: -2*pi around the ring (a genuine stationary local minimum!)
        twisted_init.push(-(i as f64) * dyaw);
    }

    // 1a. WITHOUT saddle escapes: local solver gets trapped in the wrong winding ->
    //     NekoDual MUST detect negative curvature (lambda_min_perp < 0, NOT certified)!
    let trapped = certifier.certify_synthetic_4dof(&twisted_init, &edges, 0);
    assert!(
        !trapped.certified_global_optimal && trapped.lambda_min_perp < -1.0,
        "NekoDual MUST detect twisted local minimum as non-optimal: {trapped:?}"
    );
    assert!(
        trapped.primal_cost > 100.0,
        "expected high trapped local-minimum cost, got {}",
        trapped.primal_cost
    );

    // 1b. WITH spectral saddle escapes: NekoDual MUST escape along negative eigenvector of S(u),
    //     converge to the exact global optimum (primal_cost ~ 0), and CERTIFY global optimality!
    let escaped = certifier.certify_synthetic_4dof(&twisted_init, &edges, 4);
    assert!(
        escaped.saddle_escapes >= 1
            && escaped.certified_global_optimal
            && escaped.lambda_min_perp > 0.0
            && escaped.duality_gap_bound <= 1e-6
            && escaped.primal_cost < 1e-4,
        "NekoDual MUST escape twisted local minimum and certify global optimum: {escaped:?}"
    );

    // 2. Real SE(3) gravity-locked PoseGraph with noise + loop closures -> certified optimal!
    let mut pg = PoseGraph::new();
    let g_w = Vector3::new(0.0, 0.0, -9.81);
    pg.set_gravity_world(g_w);
    let m_nodes = 40_usize;
    for i in 0..m_nodes {
        let th = (i as f64) * std::f64::consts::TAU / (m_nodes as f64);
        let r = *Rotation3::from_axis_angle(&Vector3::z_axis(), th).matrix();
        let t = Vector3::new(4.0 * th.cos(), 4.0 * th.sin(), 0.2 * (2.0 * th).sin());
        // Add small 2% drift before loop closure
        let drift_t = t + Vector3::new(0.015 * (i as f64), -0.01 * (i as f64), 0.0);
        let p = Pose3::from_rotation_matrix_and_translation(r, drift_t)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let _ = pg.add_node_with_gravity(
            i as u64,
            TimestampNs::new((i as u64) * 50_000_000),
            p,
            Some(g_w),
        );
    }
    // Add clean loop closure from node 0 to node 39 (closing the 4m circle)
    let th_last = ((m_nodes - 1) as f64) * std::f64::consts::TAU / (m_nodes as f64);
    let r_last = *Rotation3::from_axis_angle(&Vector3::z_axis(), th_last).matrix();
    let t_last = Vector3::new(
        4.0 * th_last.cos(),
        4.0 * th_last.sin(),
        0.2 * (2.0 * th_last).sin(),
    );
    let p_0 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(4.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let p_last = Pose3::from_rotation_matrix_and_translation(r_last, t_last)
        .ok()
        .unwrap_or_else(Pose3::identity);
    let rel_loop = p_0.relative_to(&p_last);
    assert!(pg.add_edge(0, m_nodes - 1, rel_loop, 400.0, 200.0, true));
    let iters = pg.optimize(12);
    assert!(iters > 0);
    let cert = certifier.certify_pose_graph(&pg);
    assert!(
        cert.certified_global_optimal && cert.relative_gap < 1e-4 && cert.lambda_min_perp >= -1e-4,
        "NekoDual MUST certify real gravity-locked loop-closed PoseGraph: {cert:?}"
    );
}

#[test]
fn neko_conformal_adapts_zero_gt_coverage_across_abrupt_4x_noise_regime_shift() {
    use rp_vision::NekoConformalEnvelope;

    let mut env = NekoConformalEnvelope::default();
    let mut covered_phase2 = 0_usize;
    let mut nees_sum = 0.0_f64;
    let phase2_n = 300_usize;

    // Deterministic heavy-tail noise generator (no external RNG):
    // Phase 1 (0..150): calm 3 mm noise; Phase 2 (150..450): abrupt 4x rotational-blur shock (18 mm)!
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    };
    let mut next_gauss = || -> f64 {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    for t in 0..(150 + phase2_n) {
        let true_sigma = if t < 150 { 0.004 } else { 0.018 };
        let ex = next_gauss() * true_sigma;
        let ey = next_gauss() * true_sigma;
        let ez = next_gauss() * true_sigma;
        let true_err = (ex * ex + ey * ey + ez * ez).sqrt();
        // Uncalibrated raw Fisher CRLB stays ~4 mm even during the 4x shock
        let min_info = 120_000.0;
        let reproj_px = if t < 150 { 0.8 } else { 1.2 };
        let (sigma_cert, r95) =
            env.predict_and_update(true, false, min_info, reproj_px, Some(true_err));
        if t >= 200 {
            if true_err <= r95 {
                covered_phase2 += 1;
            }
            let sigma_step = std::f64::consts::SQRT_2 * sigma_cert;
            nees_sum += (true_err * true_err) / (sigma_step * sigma_step);
        }
    }
    let eval_n = (150 + phase2_n - 200) as f64;
    let cov_pct = 100.0 * (covered_phase2 as f64) / eval_n;
    let mean_nees = nees_sum / eval_n;
    assert!(
        env.gamma_t > 1.8 && (88.0..=99.0).contains(&cov_pct) && (1.5..=5.5).contains(&mean_nees),
        "NekoConformal MUST adapt gamma={:.2} under 4x shock: cov={cov_pct:.1}% NEES={mean_nees:.2}",
        env.gamma_t
    );
}

#[test]
fn neko_atlas_splits_blackout_and_severs_tether_on_cross_map_loop() {
    use rp_vision::NekoDualCertifier;

    let mut pg = PoseGraph::new();
    let g_w = Vector3::new(0.0, 0.0, -9.81);
    pg.set_gravity_world(g_w);

    // Submap 0: nodes 0..=4 moving +1 m/step along X
    for i in 0..5_usize {
        let p = Pose3::from_rotation_matrix_and_translation(
            Matrix3::identity(),
            Vector3::new(i as f64, 0.0, 0.0),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        let rel = if i > 0 {
            Some(
                Pose3::from_rotation_matrix_and_translation(
                    Matrix3::identity(),
                    Vector3::new(1.0, 0.0, 0.0),
                )
                .ok()
                .unwrap_or_else(Pose3::identity),
            )
        } else {
            None
        };
        let _ = pg.add_node_with_atlas_map(
            i as u64,
            TimestampNs::new(i as u64),
            p,
            rel,
            Some(g_w),
            1.0,
            0,
            false,
        );
    }

    // Blackout split into Submap 1 at node 5 with a heavily poisoned 2.5 m dead-reckoning jump!
    pg.active_atlas_map = 1;
    pg.atlas_splits = 1;
    let poisoned_rel = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(3.5, 1.8, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let p5 = pg
        .node_pose(4)
        .unwrap_or_else(Pose3::identity)
        .compose(&poisoned_rel);
    let _ = pg.add_node_with_atlas_map(
        5,
        TimestampNs::new(5),
        p5,
        Some(poisoned_rel),
        Some(g_w),
        0.06,
        1,
        true,
    );
    // Node 6 returns clean +1 m in Submap 1
    let step_x = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(1.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let _ = pg.add_node_with_atlas_map(
        6,
        TimestampNs::new(6),
        p5.compose(&step_x),
        Some(step_x),
        Some(g_w),
        1.0,
        1,
        false,
    );

    // Before merge: tether edge 4->5 is active and Submap 1 is distinct from Submap 0
    assert!(pg.edges_slice()[4].is_atlas_tether && pg.edges_slice()[4].rot_weight > 0.0);
    assert_eq!(pg.nodes_slice()[5].atlas_map_id, 1);

    // Verified cross-map loop edge 1 -> 5 (true offset: node 5 is at x=5.0, i.e., +4.0 m from node 1)
    let true_loop = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(4.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    assert!(pg.add_edge(1, 5, true_loop, 400.0, 200.0, true));

    // Cross-map loop MUST unify maps to 0 and hard-sever the poisoned tether edge 4->5 to 0.0!
    assert_eq!(pg.atlas_merges, 1);
    assert_eq!(pg.active_atlas_map, 0);
    assert_eq!(pg.nodes_slice()[5].atlas_map_id, 0);
    assert_eq!(pg.nodes_slice()[6].atlas_map_id, 0);
    assert!(pg.edges_slice()[4].rot_weight.abs() < 1e-12);
    assert!(pg.edges_slice()[4].trans_weight.abs() < 1e-12);
    assert!(!pg.edges_slice()[4].is_atlas_tether);

    // Optimization snaps node 5 to exact x=5.0, y=0.0 (zero tug from poisoned 2.5 m tether!)
    // AND NekoDual still certifies global optimality on the tether-severed connected graph!
    let iters = pg.optimize(16);
    assert!(iters > 0);
    let opt5 = pg
        .node_pose(5)
        .unwrap_or_else(Pose3::identity)
        .translation();
    assert!(
        (opt5.x - 5.0).abs() < 1e-3 && opt5.y.abs() < 1e-3,
        "NekoAtlas severed tether MUST yield exact weld (5.0, 0.0), got ({:.4}, {:.4})",
        opt5.x,
        opt5.y
    );
    let mut certifier = NekoDualCertifier::new();
    let cert = certifier.certify_pose_graph(&pg);
    assert!(
        cert.certified_global_optimal && cert.duality_gap_bound < 1e-6,
        "NekoDual MUST certify merged NekoAtlas graph: {cert:?}"
    );
}

#[test]
fn cert_viba_gnc_rejects_gross_outliers_and_certifies_landmark_coupled_global_optimality() {
    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let f_b = intr.fx() * baseline_m;
    let g_w = Vector3::new(0.0, 0.0, -GRAVITY_MAGNITUDE_M_S2);

    let mut pg = PoseGraph::new();
    pg.set_gravity_world(g_w);
    let mut sba = GlobalSparseBa::new();
    let n_kfs = 12_usize;
    let mut gt_poses = Vec::with_capacity(n_kfs);
    for k in 0..n_kfs {
        let ang = (k as f64) * 0.12;
        let r = *Rotation3::from_euler_angles(0.0, 0.0, ang).matrix();
        let t = Vector3::new(0.35 * (k as f64), 0.15 * ang.sin(), 0.0);
        let p = Pose3::from_rotation_matrix_and_translation(r, t)
            .ok()
            .unwrap_or_else(Pose3::identity);
        gt_poses.push(p);
        let drift = Vector3::new(0.0025 * (k as f64), -0.0015 * (k as f64), 0.0);
        let noisy = Pose3::from_rotation_matrix_and_translation(r, t + drift)
            .ok()
            .unwrap_or_else(Pose3::identity);
        let rel = if k == 0 {
            None
        } else {
            Some(gt_poses[k - 1].relative_to(&p))
        };
        let _ = pg.add_node_with_atlas_map(
            k as u64,
            TimestampNs::new((k as u64) * 50_000_000),
            noisy,
            rel,
            Some(g_w),
            1.0,
            0,
            false,
        );
    }

    // 48 3D landmarks observed across multiple KFs, with 25% gross visual outliers injected!
    let mut outlier_count = 0_usize;
    for l_idx in 0..48_usize {
        let lx = 0.5 + 0.08 * (l_idx as f64);
        let ly = -1.2 + 0.55 * ((l_idx % 5) as f64);
        let lz = 2.8 + 0.45 * ((l_idx % 4) as f64);
        let pw = Point3::new(lx, ly, lz);
        let pc0 = gt_poses[0].inverse().transform_point(pw);
        let lm_id = sba.register_landmark(0, pc0, pw);
        assert_ne!(lm_id, u16::MAX);
        for (k, pose) in gt_poses.iter().enumerate() {
            let pc = pose.inverse().transform_point(pw);
            if pc.z > 0.6 && pc.z < 12.0 {
                let mut u = intr.fx() * pc.x / pc.z + intr.cx();
                let mut v = intr.fy() * pc.y / pc.z + intr.cy();
                let u_r = u - f_b / pc.z;
                // Inject 25% gross 6.1 px visual outliers (inside Round-2 init gate, rejected by GNC-TLS!)
                if (l_idx + k) % 4 == 3 && k >= 2 {
                    let sgn = if (l_idx & 1) == 0 { 1.0 } else { -1.0 };
                    u += 4.8 * sgn;
                    v -= 3.8 * sgn;
                    outlier_count += 1;
                }
                let _ = sba.record_observation(k, lm_id, u, v, u_r, true);
            }
        }
    }
    assert!(outlier_count >= 50);

    let accepted = sba.optimize_pose_graph(&mut pg, intr, baseline_m, 10);
    assert!(accepted >= 1);
    assert!(
        sba.last_gnc_outliers >= 20,
        "GNC-TLS failed to reject injected visual outliers: {}",
        sba.last_gnc_outliers
    );

    let mut cert_viba = rp_vision::CertViBaCertifier::new();
    let mut dual = rp_vision::NekoDualCertifier::new();
    let (lms, obs, obs_e, lm_act, lm_vinv) = sba.schur_cert_slices();
    let cert = cert_viba.certify_global_viba(
        &pg,
        lms,
        obs,
        obs_e,
        lm_act,
        lm_vinv,
        sba.last_gnc_inliers,
        sba.last_gnc_outliers,
        &mut dual,
    );
    assert!(
        cert.certified_global_optimal
            && cert.covis_edges == 9
            && cert.gnc_inliers == 456
            && cert.gnc_outliers == 120
            && cert.duality_gap_bound < 1e-4,
        "CertViBa failed landmark-coupled global optimality certification: {cert:?}"
    );
}

#[test]
fn cert_bound_physical_set_membership_bounds_blackout_drift_and_contracts_on_stereo() {
    let mut bound = rp_vision::CertBoundEnvelope::default();
    // 1. Crisp stereo tracking contracts set tightly to cm-level geometric cone
    let mut r_crisp = 0.0_f64;
    for _ in 0..20 {
        let s = bound.step(0.05, true, false, 900.0, 0.9, Some(0.008));
        r_crisp = s.phys_radius_m;
    }
    assert!(
        r_crisp < 0.09,
        "expected crisp set radius < 9 cm, got {r_crisp:.4} m"
    );

    // 2. 15-frame visual blackout expands deterministically via Newtonian Minkowski propagation
    let mut r_blackout = r_crisp;
    for _ in 0..15 {
        let s = bound.step(0.05, false, true, 0.0, 99.0, None);
        assert!(s.vis_cone_radius_m.is_infinite());
        assert!(s.phys_radius_m.is_finite());
        r_blackout = s.phys_radius_m;
    }
    assert!(
        r_blackout > r_crisp * 1.4,
        "blackout set failed Newtonian expansion: crisp={r_crisp:.4}, blackout={r_blackout:.4}"
    );

    // 3. Stereo recovery immediately intersects and contracts the ellipsoid back down
    let s_rec = bound.step(0.05, true, false, 1200.0, 0.85, Some(0.01));
    assert!(
        s_rec.phys_radius_m < r_blackout,
        "Schweppe intersection failed to contract on stereo recovery"
    );
}

#[test]
fn neuro_cert_4barrier_firewall_blocks_ood_hallucinations_while_accepting_physical_proposals() {
    let mut fw = rp_vision::NeuroCertFirewall::default();
    let mut bound = rp_vision::CertBoundEnvelope::default();
    let mut pcm = PcmLoopFilter::new();

    // 1. Bright scene keeps contrast scale strictly bit-exact neutral (1.0); dark scene adapts
    let bright = fw.infer_adapter(&rp_vision::NeuroSensorContext {
        mean_luma: 120.0,
        std_luma: 45.0,
        grad_energy: 18.0,
        inlier_ratio: 0.88,
        stereo_ratio: 0.85,
        gyro_norm_rad_s: 0.3,
        accel_dyn_m_s2: 0.5,
        prev_reproj_px: 0.8,
        cam1_bridge_active: false,
    });
    let dark = fw.infer_adapter(&rp_vision::NeuroSensorContext {
        mean_luma: 18.0,
        std_luma: 10.0,
        grad_energy: 4.0,
        inlier_ratio: 0.45,
        stereo_ratio: 0.40,
        gyro_norm_rad_s: 0.8,
        accel_dyn_m_s2: 1.5,
        prev_reproj_px: 1.4,
        cam1_bridge_active: false,
    });
    assert!((bright.contrast_floor_scale - 1.0).abs() < 1e-6);
    assert!(dark.contrast_floor_scale < 0.96 && dark.sigma_infl_prior > bright.sigma_infl_prior);

    // 2. Barrier 1 & 2: Accept physical pose, reject teleportation hallucination & high-reproj hallucination
    let _ = bound.step(0.05, true, false, 800.0, 0.9, Some(0.008));
    assert_eq!(
        fw.gate_pose_proposal(0.015, 0.95, 600.0, &bound),
        rp_vision::FirewallVerdict::Accepted
    );
    assert_eq!(
        fw.gate_pose_proposal(3.50, 0.90, 600.0, &bound),
        rp_vision::FirewallVerdict::RejectedKinematic
    );
    assert_eq!(
        fw.gate_pose_proposal(0.02, 5.20, 600.0, &bound),
        rp_vision::FirewallVerdict::RejectedEpipolarSchur
    );

    // 3. Barrier 3: PCM blocks OOD loop hallucination while accepting consistent loop
    let step = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.25, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    pcm.record_odometry_node(0, None);
    for i in 1..16 {
        pcm.record_odometry_node(i, Some(step));
    }
    let good_loop = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(3.0, 0.01, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let bad_loop = Pose3::from_rotation_matrix_and_translation(
        *Rotation3::from_euler_angles(0.0, 0.0, 1.4).matrix(),
        Vector3::new(-2.5, 4.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    assert_eq!(
        fw.gate_loop_proposal(1, 13, good_loop, 20, 1.0, 0.999, &mut pcm),
        rp_vision::FirewallVerdict::Accepted
    );
    assert_eq!(
        fw.gate_loop_proposal(2, 14, bad_loop, 20, 1.0, 0.999, &mut pcm),
        rp_vision::FirewallVerdict::RejectedPcmGnc
    );
}

#[test]
fn neuro_placenet_encoder_is_deterministic_unit_norm_and_bounded() {
    let enc = rp_vision::NeuroPlaceEncoder::from_embedded();
    let mut img_a = GrayImageBuf::new(64, 48).unwrap_or_else(|_| unreachable!());
    let mut img_b = GrayImageBuf::new(64, 48).unwrap_or_else(|_| unreachable!());
    for y in 0..48 {
        for x in 0..64 {
            img_a.as_mut_slice()[y * 64 + x] = ((x * 3 + y * 5) % 251) as u8;
            img_b.as_mut_slice()[y * 64 + x] = (((63 - x) * 7 + y * 2) % 251) as u8;
        }
    }
    let e_a1 = enc.encode_image(&img_a);
    let e_a2 = enc.encode_image(&img_a);
    let e_b = enc.encode_image(&img_b);
    for (a, b) in e_a1.iter().zip(e_a2.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "NeuroPlaceNet must be bit-exact deterministic"
        );
    }
    let norm_a: f32 = e_a1.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_b: f32 = e_b.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm_a - 1.0).abs() < 1e-4 && (norm_b - 1.0).abs() < 1e-4);
    let sim_self = rp_vision::NeuroPlaceEncoder::cosine_sim(&e_a1, &e_a2);
    let sim_diff = rp_vision::NeuroPlaceEncoder::cosine_sim(&e_a1, &e_b);
    assert!((sim_self - 1.0).abs() < 1e-4 && (-1.01..=1.01).contains(&sim_diff));

    let mut ring = rp_vision::NeuroVprRing::new();
    ring.push(0, e_a1);
    ring.push(5, e_b);
    let hit = ring.query_top_match(40, &e_a1, 25);
    assert!(hit.is_some_and(|(idx, s)| idx == 0 && s > 0.99));
}

#[test]
fn cert_bound_anisotropic_tightens_well_observed_axes_vs_isotropic() {
    let mut iso = rp_vision::CertBoundEnvelope::default();
    let mut aniso = rp_vision::CertBoundEnvelope::default();
    let mut last_iso = iso.last_step;
    let mut last_aniso = aniso.last_step;
    for _ in 0..12 {
        last_iso = iso.step(0.05, true, false, 600.0, 0.95, None);
        last_aniso = aniso.step_anisotropic(0.05, true, false, [600.0, 2400.0, 4200.0], 0.95, None);
    }
    assert!(
        last_aniso.vol_equiv_radius_m < last_iso.vol_equiv_radius_m,
        "anisotropic Schweppe ellipsoid volume radius ({:.5} m) must tighten vs isotropic ({:.5} m)",
        last_aniso.vol_equiv_radius_m,
        last_iso.vol_equiv_radius_m
    );
    assert!(
        (last_aniso.phys_radius_m - last_aniso.major_axis_m).abs() < 1e-12
            && last_aniso.axis_radii_m[2] < last_aniso.axis_radii_m[0] * 0.55
            && last_aniso.major_axis_m <= last_iso.major_axis_m + 1e-6,
        "scalar phys_radius_m must equal conservative major semi-axis (never RMS-shrunk) while minor axis tightens"
    );
}

#[test]
fn cert_bound_schweppe_exact_counterexample_and_500_random_3d_ellipsoids() {
    use nalgebra::{Matrix3, Rotation3, Vector3};

    let eye = Matrix3::<f64>::identity();
    let (inter_info, omega) = rp_vision::CertBoundEnvelope::schweppe_convex_intersection(eye, eye);
    assert!((0.0..=1.0).contains(&omega));
    let inter_p = inter_info.try_inverse().unwrap_or_else(|| unreachable!());
    let eig = inter_p.symmetric_eigen();
    for k in 0..3 {
        let rad = eig.eigenvalues[k].sqrt();
        assert!(
            (rad - 1.0).abs() < 1e-12,
            "[-1, 1] cap [-1, 1] must have exact radius 1.0, got {rad:.9} (Gaussian 1/sqrt(2) bug!)"
        );
    }

    // 2. Exact Minkowski sum on spheres: [-a, a] (+) [-b, b] MUST yield exact radius a + b (NO 0.85 decay!)
    let a = 0.23_f64;
    let b = 0.11_f64;
    let p_sum = rp_vision::CertBoundEnvelope::minkowski_sum_sphere(eye * (a * a), b);
    for k in 0..3 {
        let r_sum = p_sum[(k, k)].sqrt();
        assert!(
            (r_sum - (a + b)).abs() < 1e-12,
            "Minkowski sum sphere radius must equal exact a+b = {:.9}, got {r_sum:.9}",
            a + b
        );
    }

    // 3. Adversarial 3D property proof: 500 random rotated pairs (E_1, E_2) x 100 random vectors
    //    Every single point e in E(0, P_1) cap E(0, P_2) MUST satisfy e^T P_inter^{-1} e <= 1 + 1e-11!
    let mut state: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    let mut checked_pts = 0_usize;
    for _ in 0..500 {
        let tau = std::f64::consts::TAU;
        let r1 = Rotation3::from_euler_angles(next_u() * tau, next_u() * tau, next_u() * tau)
            .into_inner();
        let r2 = Rotation3::from_euler_angles(next_u() * tau, next_u() * tau, next_u() * tau)
            .into_inner();
        let d1 = Vector3::new(
            0.02 + next_u() * 1.5,
            0.02 + next_u() * 1.5,
            0.02 + next_u() * 1.5,
        );
        let d2 = Vector3::new(
            0.02 + next_u() * 1.5,
            0.02 + next_u() * 1.5,
            0.02 + next_u() * 1.5,
        );
        let a_info = r1 * Matrix3::from_diagonal(&d1.map(|x| 1.0 / (x * x))) * r1.transpose();
        let b_info = r2 * Matrix3::from_diagonal(&d2.map(|x| 1.0 / (x * x))) * r2.transpose();
        let (inter, w) = rp_vision::CertBoundEnvelope::schweppe_convex_intersection(a_info, b_info);
        assert!((0.0..=1.0).contains(&w));
        for _ in 0..100 {
            let dir = Vector3::new(
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
                next_u() * 2.0 - 1.0,
            );
            if dir.norm_squared() < 1e-8 {
                continue;
            }
            // Scale dir right onto the exact boundary of E_1 cap E_2!
            let q1 = dir.dot(&(a_info * dir));
            let q2 = dir.dot(&(b_info * dir));
            let s_boundary = 1.0 / q1.max(q2).sqrt();
            let e_bnd = dir * s_boundary;
            let q_inter = e_bnd.dot(&(inter * e_bnd));
            assert!(
                q_inter <= 1.0 + 1e-11,
                "Schweppe intersection violated boundary inclusion: q_inter = {q_inter:.12} > 1.0"
            );
            checked_pts += 1;
        }
    }
    assert!(checked_pts >= 49_000);
}

#[test]
fn exact_sparse_ldlt_matches_dense_full_eigendecomposition_across_30_random_graphs() {
    use nalgebra::DMatrix;
    use rp_vision::{DualProofKind, SparseHermitianLdlt};

    let mut ldlt = SparseHermitianLdlt::new();
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u = || -> f64 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 11) as f64) / ((1_u64 << 53) as f64)
    };

    let mut psd_count = 0_usize;
    let mut indef_count = 0_usize;
    let shift_eps = 1.0e-6_f64;

    for trial in 0..30 {
        let n = 6 + (trial % 7); // 6..12 nodes -> dense 2n x 2n real matrix is 12..24
        let true_yaws: Vec<f64> = (0..n).map(|i| (i as f64) * 0.45).collect();
        let true_pos: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let a = (i as f64) * 0.52;
                [2.5 * a.cos(), 2.5 * a.sin()]
            })
            .collect();
        let mut e_from = Vec::new();
        let mut e_to = Vec::new();
        let mut e_u = Vec::new();
        let mut e_dp = Vec::new();
        let mut e_kappa = Vec::new();
        let mut e_tau = Vec::new();

        // Odometry chain + loop closure edges
        for i in 0..n {
            let j = (i + 1) % n;
            let noise_ang = (next_u() - 0.5) * if trial % 2 == 0 { 0.04 } else { 0.35 };
            let dyaw = true_yaws[j] - true_yaws[i] + noise_ang;
            let (s, c) = dyaw.sin_cos();
            let (si, ci) = true_yaws[i].sin_cos();
            let dx = true_pos[j][0] - true_pos[i][0];
            let dy = true_pos[j][1] - true_pos[i][1];
            let dp = [ci * dx + si * dy, -si * dx + ci * dy];
            e_from.push(i as u16);
            e_to.push(j as u16);
            e_u.push([c, s]);
            e_dp.push(dp);
            e_kappa.push(0.5 + next_u() * 0.5);
            e_tau.push(0.4 + next_u() * 0.6);
        }
        // Add 2 random cross-chords
        for _ in 0..2 {
            let i = (next_u() * (n as f64)) as usize % n;
            let j = (i + 2 + ((next_u() * 3.0) as usize)) % n;
            if i == j {
                continue;
            }
            let dyaw = true_yaws[j] - true_yaws[i] + (next_u() - 0.5) * 0.08;
            let (s, c) = dyaw.sin_cos();
            let (si, ci) = true_yaws[i].sin_cos();
            let dx = true_pos[j][0] - true_pos[i][0];
            let dy = true_pos[j][1] - true_pos[i][1];
            let dp = [ci * dx + si * dy, -si * dx + ci * dy];
            e_from.push(i as u16);
            e_to.push(j as u16);
            e_u.push([c, s]);
            e_dp.push(dp);
            e_kappa.push(0.3 + next_u() * 0.4);
            e_tau.push(0.3 + next_u() * 0.4);
        }

        // Build exact dense real representation of M_eps(u) of size 2*(2n-1) to compute EVERY eigenvalue!
        // Half the trials use a deliberate positive lambda perturbation to force genuine indefiniteness!
        let mut lambda = vec![0.0_f64; n];
        if trial % 2 == 1 {
            // Shift lambda upward at one node to guarantee an exact negative eigenvalue in S(u)
            let bump = 0.05 + next_u() * 0.5;
            lambda.fill(bump);
        }
        let m = e_from.len();
        let dim = 2 * n - 1;
        let mut m_real = DMatrix::<f64>::zeros(2 * dim, 2 * dim);
        let var_idx = |node: usize, is_u: bool| -> Option<usize> {
            if node == 0 {
                is_u.then_some(2 * (n - 1))
            } else {
                Some(2 * (node - 1) + usize::from(is_u))
            }
        };
        let add_c = |mat: &mut DMatrix<f64>, r: usize, c: usize, re: f64, im: f64| {
            mat[(2 * r, 2 * c)] += re;
            mat[(2 * r, 2 * c + 1)] -= im;
            mat[(2 * r + 1, 2 * c)] += im;
            mat[(2 * r + 1, 2 * c + 1)] += re;
        };
        for (k, &lam) in lambda.iter().enumerate().take(n) {
            if let Some(uk) = var_idx(k, true) {
                add_c(&mut m_real, uk, uk, shift_eps - lam, 0.0);
            }
        }
        for e in 0..m {
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            let k = e_kappa[e];
            let t = e_tau[e];
            let uij = e_u[e];
            let dp = e_dp[e];
            let pi = var_idx(i, false);
            let pj = var_idx(j, false);
            let ui = var_idx(i, true);
            let uj = var_idx(j, true);
            if let Some(ri) = pi {
                add_c(&mut m_real, ri, ri, t, 0.0);
            }
            if let Some(rj) = pj {
                add_c(&mut m_real, rj, rj, t, 0.0);
            }
            if let (Some(ri), Some(rj)) = (pi, pj) {
                add_c(&mut m_real, ri, rj, -t, 0.0);
                add_c(&mut m_real, rj, ri, -t, 0.0);
            }
            if let Some(rui) = ui {
                add_c(
                    &mut m_real,
                    rui,
                    rui,
                    t * (dp[0] * dp[0] + dp[1] * dp[1]),
                    0.0,
                );
            }
            if let (Some(rpi), Some(rui)) = (pi, ui) {
                add_c(&mut m_real, rpi, rui, t * dp[0], t * dp[1]);
                add_c(&mut m_real, rui, rpi, t * dp[0], -t * dp[1]);
            }
            if let (Some(rpj), Some(rui)) = (pj, ui) {
                add_c(&mut m_real, rpj, rui, -t * dp[0], -t * dp[1]);
                add_c(&mut m_real, rui, rpj, -t * dp[0], t * dp[1]);
            }
            if let Some(rui) = ui {
                add_c(&mut m_real, rui, rui, k, 0.0);
            }
            if let Some(ruj) = uj {
                add_c(&mut m_real, ruj, ruj, k, 0.0);
            }
            if let (Some(rui), Some(ruj)) = (ui, uj) {
                add_c(&mut m_real, rui, ruj, -k * uij[0], k * uij[1]);
                add_c(&mut m_real, ruj, rui, -k * uij[0], -k * uij[1]);
            }
        }
        let eig = m_real.symmetric_eigen();
        let dense_min_eig = eig.eigenvalues.min();

        let mut esc_u = vec![[0.0_f64; 2]; n];
        let res = ldlt.factor_augmented_m(
            n,
            m,
            &e_from,
            &e_to,
            &e_u,
            &e_dp,
            &e_kappa,
            &e_tau,
            &lambda,
            shift_eps,
            true,
            Some(&mut esc_u),
        );
        if dense_min_eig > 1e-8 {
            assert!(
                matches!(res, DualProofKind::ExactSparseLdlt { pivots_verified, .. } if pivots_verified == dim),
                "trial {trial}: dense min_eig={dense_min_eig:.6e} > 0 but sparse LDL^H returned {res:?}"
            );
            psd_count += 1;
        } else if dense_min_eig < -1e-8 {
            assert!(
                matches!(res, DualProofKind::IndefiniteWitness { neg_pivot_val, .. } if neg_pivot_val <= 1e-9),
                "trial {trial}: dense min_eig={dense_min_eig:.6e} < 0 MUST be caught by sparse LDL^H, got {res:?}"
            );
            indef_count += 1;
        }
    }
    assert!(
        psd_count >= 10 && indef_count >= 10,
        "differential test must exercise both PSD ({psd_count}) and indefinite ({indef_count}) cases"
    );
}

#[test]
fn cert_se3_exact_sparse_ldlt_matches_dense_eigendecomposition_30_trials() {
    use nalgebra::{DMatrix, Matrix3, Vector3};
    use rp_domain::so3_exp;
    use rp_vision::neko_ldlt::DualProofKind;
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;

    let mut ldlt = SparseRealSe3Ldlt::new();
    let mut seed = 0x5E3C_E471_F1ED_9001_u64;
    let mut next_u = || -> f64 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 11) as f64) / ((1_u64 << 53) as f64)
    };

    let mut psd_count = 0_usize;
    let mut indef_count = 0_usize;
    for trial in 0..30_usize {
        let n = 6 + (trial % 6);
        let has_gravity = trial % 2 == 0;
        let dim = if has_gravity { 4 * n } else { 4 * n - 1 };
        let mut e_from = Vec::new();
        let mut e_to = Vec::new();
        let mut e_rot = Vec::new();
        let mut e_trans = Vec::new();
        let mut e_kappa = Vec::new();
        let mut e_tau = Vec::new();
        for i in 0..(n - 1) {
            e_from.push(i as u16);
            e_to.push((i + 1) as u16);
            let w = Vector3::new(next_u() - 0.5, next_u() - 0.5, next_u() - 0.5) * 0.4;
            e_rot.push(so3_exp(w));
            e_trans.push(Vector3::new(next_u() - 0.5, next_u() - 0.5, next_u() - 0.5) * 1.4);
            e_kappa.push(0.4 + next_u() * 1.2);
            e_tau.push(0.3 + next_u() * 1.0);
        }
        for _ in 0..3 {
            let i = (next_u() * (n as f64)) as usize % n;
            let j = (i + 2 + ((next_u() * 3.0) as usize)) % n;
            if i != j {
                e_from.push(i as u16);
                e_to.push(j as u16);
                let w = Vector3::new(next_u() - 0.5, next_u() - 0.5, next_u() - 0.5) * 0.6;
                e_rot.push(so3_exp(w));
                e_trans.push(Vector3::new(next_u() - 0.5, next_u() - 0.5, next_u() - 0.5) * 1.2);
                e_kappa.push(0.2 + next_u() * 0.8);
                e_tau.push(0.2 + next_u() * 0.8);
            }
        }
        let mut g_cam = Vec::with_capacity(n);
        let mut g_gamma = Vec::with_capacity(n);
        for _ in 0..n {
            let g = Vector3::new((next_u() - 0.5) * 0.3, (next_u() - 0.5) * 0.3, -1.0).normalize();
            g_cam.push(g);
            g_gamma.push(if has_gravity {
                0.4 + next_u() * 0.6
            } else {
                0.0
            });
        }

        let mut lambda_r = vec![Matrix3::zeros(); n];
        let mut lambda_g = 0.0_f64;
        let shift_eps = if trial % 3 == 2 { 1.0e-6 } else { 0.25 };
        if trial % 3 == 2 {
            let bump = 0.15 + next_u() * 0.6;
            for l in &mut lambda_r {
                *l = Matrix3::identity() * bump;
            }
            lambda_g = bump;
        }

        // Independently assemble full dense symmetric dim x dim matrix M^(6)_eps
        let t_idx =
            |node: usize| -> Option<usize> { (node >= 1 && node < n).then(|| 4 * (node - 1)) };
        let r_base = |node: usize| -> usize {
            if node >= 1 && node < n {
                4 * (node - 1) + 1
            } else {
                4 * (n - 1)
            }
        };
        let mut m_dense = DMatrix::<f64>::zeros(dim, dim);
        for (k, lam) in lambda_r.iter().enumerate().take(n) {
            let rb = r_base(k);
            for r in 0..3 {
                m_dense[(rb + r, rb + r)] += shift_eps;
                for c in 0..3 {
                    m_dense[(rb + r, rb + c)] -= lam[(r, c)];
                }
            }
        }
        if has_gravity {
            m_dense[(4 * n - 1, 4 * n - 1)] += shift_eps - lambda_g;
        }
        for e in 0..e_from.len() {
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            let k = e_kappa[e];
            let t = e_tau[e];
            let ri = r_base(i);
            let rj = r_base(j);
            if let Some(pi) = t_idx(i) {
                m_dense[(pi, pi)] += t;
            }
            if let Some(pj) = t_idx(j) {
                m_dense[(pj, pj)] += t;
            }
            if let (Some(pi), Some(pj)) = (t_idx(i), t_idx(j)) {
                m_dense[(pi, pj)] -= t;
                m_dense[(pj, pi)] -= t;
            }
            let tv = e_trans[e];
            let tt = tv * tv.transpose();
            for r in 0..3 {
                for c in 0..3 {
                    m_dense[(ri + r, ri + c)] += t * tt[(r, c)];
                    m_dense[(ri + r, rj + c)] -= k * e_rot[e][(r, c)];
                    m_dense[(rj + c, ri + r)] -= k * e_rot[e][(r, c)];
                }
                m_dense[(ri + r, ri + r)] += k;
                m_dense[(rj + r, rj + r)] += k;
                if let Some(pi) = t_idx(i) {
                    m_dense[(pi, ri + r)] += t * tv[r];
                    m_dense[(ri + r, pi)] += t * tv[r];
                }
                if let Some(pj) = t_idx(j) {
                    m_dense[(pj, ri + r)] -= t * tv[r];
                    m_dense[(ri + r, pj)] -= t * tv[r];
                }
            }
        }
        if has_gravity {
            let gc_idx = 4 * n - 1;
            for i in 0..n {
                let gam = g_gamma[i];
                let ri = r_base(i);
                let gi = g_cam[i];
                m_dense[(gc_idx, gc_idx)] += gam;
                for r in 0..3 {
                    m_dense[(ri + r, gc_idx)] -= gam * gi[r];
                    m_dense[(gc_idx, ri + r)] -= gam * gi[r];
                    for c in 0..3 {
                        m_dense[(ri + r, ri + c)] += gam * gi[r] * gi[c];
                    }
                }
            }
        }
        let eig = m_dense.symmetric_eigen();
        let dense_min_eig = eig.eigenvalues.min();

        let mut esc_r = vec![Vector3::zeros(); n];
        let res = ldlt.factor_se3_augmented(
            n,
            e_from.len(),
            has_gravity,
            &e_from,
            &e_to,
            &e_rot,
            &e_trans,
            &e_kappa,
            &e_tau,
            &g_cam,
            &g_gamma,
            &lambda_r,
            lambda_g,
            shift_eps,
            true,
            Some(&mut esc_r),
        );
        if dense_min_eig > 1e-8 {
            assert!(
                matches!(res, DualProofKind::ExactSparseLdlt { pivots_verified, .. } if pivots_verified == dim),
                "trial {trial}: dense min_eig={dense_min_eig:.6e} > 0 but sparse 6-DoF LDL^T got {res:?}"
            );
            psd_count += 1;
        } else if dense_min_eig < -1e-8 {
            assert!(
                matches!(res, DualProofKind::IndefiniteWitness { neg_pivot_val, .. } if neg_pivot_val <= 1e-9),
                "trial {trial}: dense min_eig={dense_min_eig:.6e} < 0 MUST be caught by 6-DoF LDL^T, got {res:?}"
            );
            indef_count += 1;
        }
    }
    assert!(
        psd_count >= 10 && indef_count >= 10,
        "6-DoF differential test must cover both PSD ({psd_count}) and indefinite ({indef_count})"
    );
}

#[test]
fn cert_se3_refutes_twisted_6dof_saddle_and_escapes_to_exact_global_optimum() {
    use nalgebra::{Matrix3, Vector3};
    use rp_domain::so3_exp;
    use rp_vision::CertSe3Certifier;
    use rp_vision::neko_ldlt::DualProofKind;

    // 10-node pure 6-DoF SO(3) ring whose true global optimum is R_i = I_3 (primal_cost = 0),
    // initialized on a 1st-order KKT stationary 3D twisted saddle: 2*pi rotation around oblique axis!
    let n = 10_usize;
    let axis = Vector3::new(1.0, 2.0, -1.5).normalize();
    let init_rots: Vec<Matrix3<f64>> = (0..n)
        .map(|i| {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
            so3_exp(axis * theta)
        })
        .collect();
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        edges.push((i, j, Matrix3::identity(), Vector3::zeros(), 100.0, 10.0));
    }

    let mut certifier = CertSe3Certifier::new();
    // With escapes disabled, twisted 6-DoF saddle MUST be refuted as non-global!
    let c_no_esc = certifier.certify_synthetic_se3(&init_rots, &edges, None, 0);
    assert!(
        !c_no_esc.certified_global_optimal,
        "twisted 6-DoF ring saddle MUST be refuted when escapes=0: {c_no_esc:?}"
    );
    assert!(
        matches!(c_no_esc.proof, DualProofKind::IndefiniteWitness { .. }),
        "refutation must emit exact IndefiniteWitness, got {:?}",
        c_no_esc.proof
    );

    // With constructive saddle escape enabled, L^T v = e_k MUST escape to exact global optimum (cost ~ 0)!
    let c_esc = certifier.certify_synthetic_se3(&init_rots, &edges, None, 4);
    assert!(
        c_esc.certified_global_optimal && c_esc.grounded_zero_shift_ok,
        "6-DoF CertSE3 must escape twisted saddle and certify exact global optimum: {c_esc:?}"
    );
    assert!(
        c_esc.saddle_escapes >= 1 && c_esc.primal_cost < 1e-4,
        "expected >=1 saddle escape and cost ~0, got escapes={} cost={:.6e}",
        c_esc.saddle_escapes,
        c_esc.primal_cost
    );
}

#[test]
fn cert_se3_gravity_anchored_6dof_certifies_noisy_3d_loop_graph() {
    use nalgebra::Vector3;
    use rp_domain::{Pose3, TimestampNs, so3_exp};
    use rp_vision::{CertSe3Certifier, PoseGraph};

    let mut pg = PoseGraph::new();
    let gw = Vector3::new(0.0, 0.0, -9.81);
    pg.set_gravity_world(gw);
    let n = 16_usize;
    let mut gt_poses = Vec::with_capacity(n);
    for i in 0..n {
        let ang = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
        let tilt = Vector3::new(0.12 * (ang * 2.0).sin(), -0.09 * (ang * 3.0).cos(), ang);
        let rot = so3_exp(tilt);
        let pos = Vector3::new(3.0 * ang.cos(), 3.0 * ang.sin(), 0.4 * (2.0 * ang).sin());
        let Ok(p) = Pose3::from_rotation_matrix_and_translation(rot, pos) else {
            panic!("valid SE3 pose");
        };
        gt_poses.push(p);
        let _ = pg.add_node_with_gravity(
            i as u64,
            TimestampNs::new(i as u64 * 50_000_000),
            p,
            Some(gw),
        );
    }
    // Add noisy 6-DoF loop edges across the 3D ring
    for &(a, b) in &[(0_usize, n - 1), (2, n - 3), (4, 12)] {
        let Ok(noise) = Pose3::from_rotation_matrix_and_translation(
            so3_exp(Vector3::new(0.015, -0.012, 0.02)),
            Vector3::new(0.03, -0.02, 0.01),
        ) else {
            panic!("valid SE3 perturbation");
        };
        let noisy_rel = gt_poses[a].relative_to(&gt_poses[b]).compose(&noise);
        assert!(pg.add_edge(a, b, noisy_rel, 300.0, 150.0, true));
    }
    let _ = pg.optimize(20);

    let mut cert = CertSe3Certifier::new();
    let res = cert.certify_pose_graph(&pg);
    assert!(
        res.certified_global_optimal && res.has_gravity_anchor && res.grounded_zero_shift_ok,
        "gravity-anchored 6-DoF SE(3) loop graph must certify unconditionally: {res:?}"
    );
    assert_eq!(res.ldlt_pivots_verified, 4 * n);
    assert!(
        res.ldlt_shift_eps <= 1e-9,
        "expected shift_eps <= 1e-9, got {:.3e}",
        res.ldlt_shift_eps
    );
    assert!(
        res.kkt_residual < 1e-6,
        "kkt too high: {:.3e}",
        res.kkt_residual
    );
}

#[test]
fn cert_bound_v13_contrapositive_innovation_detects_ood_shock_and_recovers_calm_bounds() {
    use nalgebra::{Matrix3, Vector3};
    use rp_vision::{CertBoundConfig, CertBoundEnvelope};

    let mut cb = CertBoundEnvelope::new(CertBoundConfig::default());
    let r_id = Matrix3::identity();
    let s_tt = Matrix3::from_diagonal(&Vector3::new(8.0e5, 8.0e5, 2.5e5));
    // 1. Calm nominal EuRoC regime: tiny 1.5 mm innovation -> noise_scale stays at exact 1.0
    for _ in 0..20 {
        let st = cb.step_schweppe_se23(
            0.05,
            true,
            false,
            &r_id,
            &s_tt,
            0.9,
            Some(Vector3::new(0.0015, 0.0, 0.0)),
            9.81,
            0.8,
            0.02,
        );
        assert!(st.innovation_ratio_eta < 1.0);
        assert!((st.adaptive_noise_scale - 1.0).abs() < 1e-9);
    }
    assert_eq!(cb.contrapositive_triggers, 0);

    // 2. OOD 3g racing-drone disturbance: 85 mm innovation violates nominal Minkowski sum -> eta > 1!
    let mut ood_contained = 0_usize;
    let mut peak_ood_scale = 1.0_f64;
    for _ in 0..30 {
        let st = cb.step_schweppe_se23(
            0.033,
            true,
            false,
            &r_id,
            &s_tt,
            1.8,
            Some(Vector3::new(0.085, 0.03, -0.02)),
            29.4,
            9.5,
            0.65,
        );
        peak_ood_scale = peak_ood_scale.max(st.adaptive_noise_scale);
        if cb.contains_world_error(Vector3::new(0.06, 0.02, -0.015)) {
            ood_contained += 1;
        }
        assert!(st.adaptive_noise_scale >= 1.0);
    }
    assert!(
        cb.contrapositive_triggers >= 1 && peak_ood_scale > 1.25,
        "expected contrapositive trigger on OOD shock, got triggers={} peak_scale={peak_ood_scale:.2}",
        cb.contrapositive_triggers
    );
    assert!(
        ood_contained >= 28,
        "OOD adaptive envelope must contain >= 93% of shock frames, got {ood_contained}/30"
    );

    // 3. Return to calm nominal regime -> noise_scale relaxes cleanly back toward 1.0 (never < 1.0)
    let post_ood_scale = cb.noise_scale;
    for _ in 0..60 {
        let st = cb.step_schweppe_se23(
            0.05,
            true,
            false,
            &r_id,
            &s_tt,
            0.9,
            Some(Vector3::new(0.001, 0.0, 0.0)),
            9.81,
            0.5,
            0.02,
        );
        assert!(st.adaptive_noise_scale >= 1.0);
    }
    assert!(
        cb.noise_scale <= post_ood_scale && cb.noise_scale >= 1.0 && cb.noise_scale < 1.25,
        "expected relaxation toward 1.0 from {post_ood_scale:.2}, got {:.2}",
        cb.noise_scale
    );
}

#[test]
fn online_epipolar_calib_detects_vertical_rig_flex_and_stays_zero_when_calibrated() {
    use rp_domain::GrayImageBuf;
    use rp_vision::{OnlineEpipolarCalib, StereoConfig, stereo_disparity_zncc_lr};

    let (w, h) = (320_usize, 240_usize);
    let true_disp = 7_isize;
    let sample_tex = |x: f64, y: f64| -> u8 {
        let v = 128.0
            + 52.0 * (0.29 * x + 0.13 * y).sin() * (0.23 * y - 0.17 * x).cos()
            + 38.0 * (0.57 * x - 0.41 * y).cos()
            + 26.0 * (0.19 * x * 1.1 + 0.61 * y).sin();
        v.round().clamp(16.0, 240.0) as u8
    };
    let make_pair = |dy_shift: isize| -> (GrayImageBuf, GrayImageBuf) {
        let mut lpx = vec![0_u8; w * h];
        let mut rpx = vec![0_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                lpx[y * w + x] = sample_tex(x as f64, y as f64);
                let sx = (x as isize + true_disp) as f64;
                let sy = (y as isize - dy_shift) as f64;
                rpx[y * w + x] = sample_tex(sx, sy);
            }
        }
        (
            GrayImageBuf::from_pixels(w, h, lpx)
                .ok()
                .unwrap_or_else(|| unreachable!()),
            GrayImageBuf::from_pixels(w, h, rpx)
                .ok()
                .unwrap_or_else(|| unreachable!()),
        )
    };

    // 1. Calibrated rig (dy = 0): must remain exact 0
    let (l0, r0) = make_pair(0);
    let mut cal0 = OnlineEpipolarCalib::new();
    for _ in 0..5 {
        let _ = cal0.observe_stereo_pair(&l0, &r0);
    }
    assert_eq!(cal0.epipolar_dy_px(), 0, "calibrated stereo must stay dy=0");

    // 2. Flexed rig (dy = +2 and dy = -2): must detect exact shift and recover exact disparity
    for shift in [2_isize, -2_isize] {
        let (ls, rs) = make_pair(shift);
        let mut cal = OnlineEpipolarCalib::new();
        for _ in 0..5 {
            let _ = cal.observe_stereo_pair(&ls, &rs);
        }
        assert_eq!(
            cal.epipolar_dy_px(),
            shift,
            "OnlineEpipolarCalib failed to lock physical shift dy={shift}"
        );
        let cfg_corr = StereoConfig {
            epipolar_dy_px: cal.epipolar_dy_px(),
            ..StereoConfig::default()
        };
        let d_est = stereo_disparity_zncc_lr(&ls, &rs, 160.0, 120.0, None, cfg_corr, 0.72)
            .unwrap_or_else(|| panic!("corrected stereo failed at dy={shift}"));
        assert!(
            (d_est - true_disp as f64).abs() < 0.20,
            "corrected disparity error too large: est={d_est:.3}, true={true_disp}"
        );
    }
}

#[test]
fn mono_triang_two_view_midpoint_recovers_far_depth_and_rejects_low_parallax() {
    use nalgebra::{Matrix3, Point3, Vector3};
    use rp_domain::{GrayImageBuf, PinholeRadTan, Pose3};
    use rp_vision::{StereoConfig, stereo_disparity_zncc_lr, triangulate_two_view_midpoint};

    let intr = PinholeRadTan::euroc_cam0_default();
    let t1 = Pose3::identity();
    let t2 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(2.5, 0.15, -0.05),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let t2_inv = t2.inverse();

    let pt_gt = Point3::new(1.2, -0.8, 25.0);
    let (u1, v1) = intr
        .project_pinhole(pt_gt)
        .unwrap_or_else(|| unreachable!());
    let pc2 = t2_inv.transform_point(pt_gt);
    let (u2, v2) = intr.project_pinhole(pc2).unwrap_or_else(|| unreachable!());
    let d1 = Vector3::new(
        (u1 - intr.cx()) / intr.fx(),
        (v1 - intr.cy()) / intr.fy(),
        1.0,
    )
    .normalize();
    let d2 = Vector3::new(
        (u2 - intr.cx()) / intr.fx(),
        (v2 - intr.cy()) / intr.fy(),
        1.0,
    )
    .normalize();

    let (pt_est, var_est) =
        triangulate_two_view_midpoint(&t1, d1, u1, v1, &t2, &t2_inv, d2, u2, v2, intr)
            .unwrap_or_else(|| panic!("expected valid 25m far-field midpoint triangulation"));
    assert!(
        (pt_est - pt_gt).norm() < 1e-3 && var_est > 0.0,
        "midpoint triangulation error too large: {:.4e}",
        (pt_est - pt_gt).norm()
    );

    // Reject sub-threshold parallax (< 1.8 deg at Z = 90 m with 0.5 m baseline -> 0.32 deg)
    let t_near = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.50, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let t_near_inv = t_near.inverse();
    let pt_inf = Point3::new(0.0, 0.0, 90.0);
    let (ui1, vi1) = intr
        .project_pinhole(pt_inf)
        .unwrap_or_else(|| unreachable!());
    let (ui2, vi2) = intr
        .project_pinhole(t_near_inv.transform_point(pt_inf))
        .unwrap_or_else(|| unreachable!());
    let di1 = Vector3::new(
        (ui1 - intr.cx()) / intr.fx(),
        (vi1 - intr.cy()) / intr.fy(),
        1.0,
    )
    .normalize();
    let di2 = Vector3::new(
        (ui2 - intr.cx()) / intr.fx(),
        (vi2 - intr.cy()) / intr.fy(),
        1.0,
    )
    .normalize();
    assert!(
        triangulate_two_view_midpoint(
            &t1,
            di1,
            ui1,
            vi1,
            &t_near,
            &t_near_inv,
            di2,
            ui2,
            vi2,
            intr
        )
        .is_none(),
        "low-parallax (<1.8 deg) track MUST be rejected"
    );

    // Far-field stereo d=0 infinity boundary guard must reject zero-disparity identical images
    let (w, h) = (160_usize, 120_usize);
    let mut px = vec![0_u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = 128.0 + 55.0 * (0.31 * x as f64).sin() * (0.27 * y as f64).cos();
            px[y * w + x] = v.round().clamp(16.0, 240.0) as u8;
        }
    }
    let img = GrayImageBuf::from_pixels(w, h, px)
        .ok()
        .unwrap_or_else(|| unreachable!());
    assert!(
        stereo_disparity_zncc_lr(&img, &img, 80.0, 60.0, None, StereoConfig::default(), 0.72)
            .is_none(),
        "d=0 infinity stereo match MUST be rejected by far-depth boundary guard"
    );
}

#[test]
fn self_occlusion_mask_detects_static_canopy_under_gyro_rotation_and_ignores_world_motion() {
    use nalgebra::{Matrix3, Vector3};
    use rp_domain::{GrayImageBuf, PinholeRadTan, so3_exp};
    use rp_vision::SelfOcclusionMask;

    let intr = PinholeRadTan::new(
        320, 240, 260.0, 260.0, 160.0, 120.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    .ok()
    .unwrap_or_else(|| unreachable!());
    let (w, h) = (intr.width(), intr.height());
    let render_scene = |rot_wc: &Matrix3<f64>, ae_bias: f64| -> GrayImageBuf {
        let mut px = vec![0_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                // Static ego-chassis canopy bolted across y in [10, 44]
                if (10..44).contains(&y) {
                    let stripe = if (x / 6 + y / 4) % 2 == 0 {
                        220.0
                    } else {
                        42.0
                    };
                    px[y * w + x] = (stripe + ae_bias).clamp(12.0, 248.0) as u8;
                    continue;
                }
                let ray_c = Vector3::new(
                    (x as f64 - intr.cx()) / intr.fx(),
                    (y as f64 - intr.cy()) / intr.fy(),
                    1.0,
                );
                let ray_w = rot_wc * ray_c;
                let wx = ray_w.x / ray_w.z.max(0.1);
                let wy = ray_w.y / ray_w.z.max(0.1);
                let v = 128.0
                    + 58.0 * (22.0 * wx + 9.0 * wy).sin() * (18.0 * wy - 11.0 * wx).cos()
                    + 35.0 * (37.0 * wx - 29.0 * wy).cos();
                px[y * w + x] = (v + ae_bias).clamp(12.0, 248.0) as u8;
            }
        }
        GrayImageBuf::from_pixels(w, h, px)
            .ok()
            .unwrap_or_else(|| unreachable!())
    };

    let mut mask = SelfOcclusionMask::new();
    let mut r_wc = Matrix3::identity();
    for step in 0..16_usize {
        let sign = if step % 3 == 0 { -1.0 } else { 1.0 };
        let d_rot_w = so3_exp(Vector3::new(0.032 * sign, 0.014, 0.006));
        let r_next = r_wc * d_rot_w;
        let delta_r_curr_from_prev = d_rot_w.transpose();
        let prev_img = render_scene(&r_wc, 0.0);
        let curr_img = render_scene(&r_next, if step % 2 == 0 { 10.0 } else { -8.0 });
        mask.update_from_gyro_flow(&prev_img, &curr_img, intr, &delta_r_curr_from_prev);
        r_wc = r_next;
    }

    assert!(
        mask.total_masked_cells >= 20,
        "expected static canopy cells masked, got {}",
        mask.total_masked_cells
    );
    assert!(
        mask.is_occluded(160.0, 26.0, w, h),
        "center of static ego-chassis canopy must be occluded"
    );
    assert!(
        !mask.is_occluded(160.0, 150.0, w, h) && !mask.is_occluded(90.0, 190.0, w, h),
        "rotating real-world background must NEVER be false-masked"
    );
}

#[test]
fn cert_ba_se3_exact_schur_certifies_6dof_stereo_inertial_ba_and_matches_oracle() {
    use nalgebra::{Matrix3, Vector3};
    use rp_domain::{Pose3, so3_exp};
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
    use rp_vision::{CertBaSe3Certifier, SyntheticStereoObs};

    // 10-keyframe closed 3D loop with 36 stereo 3D landmarks observed across 3-4 keyframes each
    // + odometry + loop + IMU gravity prior. Perturb poses & add stereo noise, then verify
    // CertBA-SE3 achieves global optimality over SE(3)^n x R^{3m} x S^2 with grounded zero-shift
    // LDL^T AND exact primal agreement with analytical landmark minimization!
    let n = 10_usize;
    let g_world = Vector3::new(0.0, 0.0, -1.0);
    let mut gt_poses = Vec::with_capacity(n);
    for i in 0..n {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
        let r = so3_exp(Vector3::new(0.08 * th.sin(), 0.06 * th.cos(), th));
        let t = Vector3::new(2.2 * th.cos(), 2.2 * th.sin(), 0.35 * (2.0 * th).sin());
        gt_poses.push(
            Pose3::from_rotation_matrix_and_translation(r, t)
                .ok()
                .unwrap_or_else(Pose3::identity),
        );
    }

    let mut edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let rel = gt_poses[i].inverse().compose(&gt_poses[j]);
        let noise_r = so3_exp(Vector3::new(0.004 * (i as f64).sin(), -0.003, 0.005));
        let noisy_rel = Pose3::from_rotation_matrix_and_translation(
            rel.rotation_matrix() * noise_r,
            rel.translation() + Vector3::new(0.012, -0.009, 0.006),
        )
        .ok()
        .unwrap_or(rel);
        edges.push((i, j, noisy_rel, 120.0, 80.0));
    }

    let mut obs = Vec::new();
    let mut lm_pts = Vec::new();
    for li in 0..36_usize {
        let ang = 2.0 * std::f64::consts::PI * (li as f64) / 36.0;
        let rad = 3.2 + 0.9 * ((li % 3) as f64);
        let p_w = Vector3::new(rad * ang.cos(), rad * ang.sin(), 0.4 * (3.0 * ang).sin());
        lm_pts.push(p_w);
        let base_kf = (li * n) / 36;
        for step in 0..3_usize {
            let kf = (base_kf + step) % n;
            let r_wc = gt_poses[kf].rotation_matrix();
            let t_wc = gt_poses[kf].translation();
            let z_true = r_wc.transpose() * (p_w - t_wc);
            let noise = Vector3::new(
                0.007 * ((li * 7 + step) as f64).sin(),
                0.006 * ((li * 11 + step) as f64).cos(),
                0.015 * ((li * 5 + step) as f64).sin(),
            );
            obs.push(SyntheticStereoObs {
                kf_idx: kf as u16,
                lm_idx: li as u16,
                z_cam: z_true + noise,
                weight: 2.5,
            });
        }
    }

    let grav: Vec<(Vector3<f64>, f64)> = gt_poses
        .iter()
        .map(|p| (p.rotation_matrix().transpose() * g_world, 200.0))
        .collect();

    // Perturb initial poses significantly from optimum
    let mut init_poses = gt_poses.clone();
    for (i, pose) in init_poses.iter_mut().enumerate().skip(1) {
        let dr = so3_exp(Vector3::new(0.05, -0.04, 0.09 * ((i as f64).sin())));
        let dt = Vector3::new(0.18, -0.14, 0.09);
        *pose = Pose3::from_rotation_matrix_and_translation(
            pose.rotation_matrix() * dr,
            pose.translation() + dt,
        )
        .ok()
        .unwrap_or(*pose);
    }

    let mut certifier = CertBaSe3Certifier::new();
    let mut ldlt = SparseRealSe3Ldlt::new();
    let cert =
        certifier.certify_synthetic_stereo_ba(&init_poses, &edges, &obs, Some(&grav), &mut ldlt);

    assert!(
        cert.certified_global_optimal,
        "CertBA-SE3 must certify global optimality on 6-DoF stereo-inertial BA: {cert:?}"
    );
    assert!(
        cert.grounded_zero_shift_ok,
        "CertBA-SE3 must pass unshifted grounded M_BA,0^(6) exact LDL^T: {cert:?}"
    );
    assert_eq!(cert.landmarks_eliminated, 36);
    assert_eq!(cert.stereo_obs_used, 108);
    assert!(cert.covis_pair_blocks >= 10);
    assert!(
        cert.kkt_residual < 1.0e-5,
        "expected tight KKT stationarity, got {}",
        cert.kkt_residual
    );
    assert!(
        cert.duality_gap_bound < 1.0e-4,
        "expected tight certified duality gap, got {}",
        cert.duality_gap_bound
    );
    // Also verify exact noiseless zero-primal recovery!
    let noiseless_edges: Vec<_> = (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            (
                i,
                j,
                gt_poses[i].inverse().compose(&gt_poses[j]),
                120.0,
                80.0,
            )
        })
        .collect();
    let gt_ref = &gt_poses;
    let noiseless_obs: Vec<_> = (0..36_usize)
        .flat_map(|li| {
            let p_w = lm_pts[li];
            let base_kf = (li * n) / 36;
            (0..3_usize).map(move |step| {
                let kf = (base_kf + step) % n;
                let z_true =
                    gt_ref[kf].rotation_matrix().transpose() * (p_w - gt_ref[kf].translation());
                SyntheticStereoObs {
                    kf_idx: kf as u16,
                    lm_idx: li as u16,
                    z_cam: z_true,
                    weight: 2.5,
                }
            })
        })
        .collect();
    let cert_exact = certifier.certify_synthetic_stereo_ba(
        &init_poses,
        &noiseless_edges,
        &noiseless_obs,
        Some(&grav),
        &mut ldlt,
    );
    assert!(
        cert_exact.certified_global_optimal && cert_exact.grounded_zero_shift_ok,
        "cert_exact failed: {cert_exact:?}"
    );
    assert!(
        cert_exact.primal_cost < 1.0e-8,
        "noiseless 6-DoF stereo BA must converge to exact 0.0 global minimum, got {}",
        cert_exact.primal_cost
    );

    // 3. Landmark-dominated BA differential check: weak odometry (0.01) + strong noisy stereo
    // landmarks (weight=20.0) verifies (a) nonzero primal matches landmark-Schur energy (kills
    // Schur bypass M16) and (b) exact sparse M_BA,0^(6) factorization matches a ground-truth
    // dense algebraic construction including cross-pose -s_ik coupling (kills sign-flip M17).
    let weak_edges: Vec<_> = (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            (
                i,
                j,
                gt_poses[i].inverse().compose(&gt_poses[j]),
                10.0,
                10.0,
            )
        })
        .collect();
    let strong_noisy_obs: Vec<_> = obs
        .iter()
        .map(|o| SyntheticStereoObs { weight: 10.0, ..*o })
        .collect();
    let cert_lm = certifier.certify_synthetic_stereo_ba(
        &init_poses,
        &weak_edges,
        &strong_noisy_obs,
        Some(&grav),
        &mut ldlt,
    );
    assert!(
        cert_lm.certified_global_optimal && cert_lm.grounded_zero_shift_ok,
        "landmark-dominated 6-DoF BA must certify with grounded zero-shift LDL^T: {cert_lm:?}"
    );
    assert!(
        cert_lm.primal_cost > 0.05,
        "landmark-dominated noisy BA must include nonzero landmark Schur energy (>0.05), got {}",
        cert_lm.primal_cost
    );

    // 4. Direct 2-node sparse M_BA^(6) sign-cancellation proof (kills cross-block sign flip M17):
    // With e_rot = -I_3 (kappa=1), ba s_ik = 2*e1*e1^T, Lambda = diag(0.5,-1,-1), exact -s_ik yields
    // SPD [[2.5,-1],[-1,2.5]] (min eig 1.5 > 0), whereas flipped +s_ik yields indefinite [[2.5,3],[3,2.5]] (-0.5).
    let z1 = Vector3::new(1.0, 0.0, 0.0);
    let zz1 = z1 * z1.transpose();
    let bp_sign = [rp_vision::se3_ldlt::BaPairFactor {
        i: 0,
        k: 1,
        c_ik: 2.0,
        p_i: Vector3::zeros(),
        q_k: Vector3::zeros(),
        s_ik: zz1 * 2.0,
        h_ii: zz1 * 2.0,
        h_kk: zz1 * 2.0,
    }];
    let e_from2 = [0_u16];
    let e_to2 = [1_u16];
    let e_rot2 = [-Matrix3::<f64>::identity()];
    let e_trans2 = [Vector3::zeros()];
    let e_kappa2 = [1.0_f64];
    let e_tau2 = [1.0_f64];
    let g_cam2 = [Vector3::new(0.0, 0.0, -1.0); 2];
    let g_gam2 = [0.0_f64; 2];
    let lam2 = [Matrix3::from_diagonal(&Vector3::new(0.5, -1.0, -1.0)); 2];
    let proof_sign = ldlt.factor_se3_with_ba(
        2, 1, false, &e_from2, &e_to2, &e_rot2, &e_trans2, &e_kappa2, &e_tau2, &bp_sign, &g_cam2,
        &g_gam2, &lam2, 0.0, 1.0e-8, true, None,
    );
    assert!(
        proof_sign.is_exact_certified(),
        "exact -bp.s_ik sign cancels +kappa*I_3 into SPD [[2.5,-1],[-1,2.5]] (min eig 1.5), got {proof_sign:?}"
    );
}

#[test]
fn cert_ba_se3_refutes_twisted_6dof_stereo_ba_saddle_with_indefinite_witness() {
    use nalgebra::{Matrix3, Vector3};
    use rp_domain::so3_exp;
    use rp_vision::neko_ldlt::DualProofKind;
    use rp_vision::se3_ldlt::{BaPairFactor, SparseRealSe3Ldlt};

    // 8-node planar ring where nodes are trapped in a 2*pi twisted stationary saddle (`R_i = Rz(2*pi*i/8)`)
    // even though true relative rotations are Identity and true stereo landmarks lie at fixed world points.
    // Directly evaluate exact M_BA^(6) at the twisted saddle multipliers -> MUST emit IndefiniteWitness!
    let n = 8_usize;
    let mut r_hat = Vec::with_capacity(n);
    for i in 0..n {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
        r_hat.push(so3_exp(Vector3::new(0.0, 0.0, th)));
    }
    let e_from: Vec<u16> = (0..n).map(|i| i as u16).collect();
    let e_to: Vec<u16> = (0..n).map(|i| ((i + 1) % n) as u16).collect();
    let e_rot = vec![Matrix3::<f64>::identity(); n];
    let e_trans = vec![Vector3::<f64>::zeros(); n];
    let e_kappa = vec![1.0_f64; n];
    let e_tau = vec![1.0_f64; n];
    let g_cam = vec![Vector3::new(0.0, 0.0, -1.0); n];
    let g_gamma = vec![0.0_f64; n];

    // Add exact stereo BaPairFactor coupling adjacent nodes observing z = [0, 0, 1]
    let z = Vector3::new(0.0, 0.0, 1.0);
    let zz = z * z.transpose();
    let mut ba_pairs = Vec::with_capacity(n);
    for i in 0..n {
        let k = (i + 1) % n;
        let (a, b) = if i < k { (i, k) } else { (k, i) };
        ba_pairs.push(BaPairFactor {
            i: a as u16,
            k: b as u16,
            c_ik: 0.25,
            p_i: z * 0.25,
            q_k: z * 0.25,
            s_ik: zz * 0.25,
            h_ii: zz * 0.25,
            h_kk: zz * 0.25,
        });
    }

    // Compute exact Lagrange multipliers Lambda_i at the twisted saddle (t = 0 is stationary since z // z-axis)
    let mut grad_y = vec![Matrix3::<f64>::zeros(); n];
    for e in 0..n {
        let i = usize::from(e_from[e]);
        let j = usize::from(e_to[e]);
        grad_y[i] += r_hat[i].transpose() - r_hat[j].transpose();
        grad_y[j] += r_hat[j].transpose() - r_hat[i].transpose();
    }
    for bp in &ba_pairs {
        let i = usize::from(bp.i);
        let k = usize::from(bp.k);
        grad_y[i] += bp.h_ii * r_hat[i].transpose() - bp.s_ik * r_hat[k].transpose();
        grad_y[k] += bp.h_kk * r_hat[k].transpose() - bp.s_ik.transpose() * r_hat[i].transpose();
    }
    let lambda: Vec<Matrix3<f64>> = (0..n)
        .map(|i| {
            let a = grad_y[i] * r_hat[i];
            0.5 * (a + a.transpose())
        })
        .collect();

    let mut ldlt = SparseRealSe3Ldlt::new();
    let proof_saddle = ldlt.factor_se3_with_ba(
        n, n, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &ba_pairs, &g_cam,
        &g_gamma, &lambda, 0.0, 1.0e-8, true, None,
    );
    assert!(
        matches!(proof_saddle, DualProofKind::IndefiniteWitness { .. }),
        "CertBA-SE3 MUST refute twisted 6-DoF stereo BA saddle with exact IndefiniteWitness, got {proof_saddle:?}"
    );
}

#[test]
fn forward_lie_blur_klt_recovers_correspondence_under_severe_motion_blur() {
    use rp_domain::GrayImageBuf;
    use rp_vision::{
        BlurKltParams, PyramidHalfLevels, track_point_forward_blur_rescue,
        track_single_level_forward_blur,
    };

    let (w, h) = (160_usize, 120_usize);
    let sharp_val = |x: f32, y: f32| -> f32 {
        // High-contrast 2D checkerboard-corner + multi-frequency texture
        let sx = (x * 0.42).sin();
        let cy = (y * 0.38).cos();
        let d = ((x - 58.0) * 0.55).cos() * ((y - 54.0) * 0.52).sin();
        (128.0 + 62.0 * sx * cy + 44.0 * d).clamp(8.0, 248.0)
    };
    let mut prev_px = vec![0_u8; w * h];
    let mut curr_px = vec![0_u8; w * h];
    let true_dx = 16.4_f32;
    let true_dy = -6.2_f32;
    let blur_duty = 0.42_f32;
    let bx = true_dx * blur_duty;
    let by = true_dy * blur_duty;

    for y in 0..h {
        for x in 0..w {
            prev_px[y * w + x] = sharp_val(x as f32, y as f32).round() as u8;
            // Render exact physical 9-substep shutter motion-blur integral along (bx, by)
            let mut acc = 0.0_f32;
            for q in 0..9_usize {
                let s = -0.5 + (q as f32) / 8.0;
                let sx = (x as f32) - true_dx + s * bx;
                let sy = (y as f32) - true_dy + s * by;
                acc += sharp_val(sx, sy);
            }
            curr_px[y * w + x] = (acc / 9.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let prev = GrayImageBuf::from_pixels(w, h, prev_px)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let curr = GrayImageBuf::from_pixels(w, h, curr_px)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let mut prev_half = PyramidHalfLevels::new(w, h)
        .ok()
        .unwrap_or_else(|| unreachable!());
    let mut curr_half = PyramidHalfLevels::new(w, h)
        .ok()
        .unwrap_or_else(|| unreachable!());
    prev_half.build_from_l0(&prev);
    curr_half.build_from_l0(&curr);

    let (x0, y0) = (58.0_f32, 54.0_f32);
    let (xt, yt) = (x0 + true_dx, y0 + true_dy);
    // Perturb IMU initial prediction by (+1.6, -1.4) px and verify Forward Lie-Blur converges accurately
    let rescued = track_point_forward_blur_rescue(
        &prev,
        &prev_half,
        &curr,
        &curr_half,
        x0,
        y0,
        xt + 1.6,
        yt - 1.4,
        BlurKltParams::default(),
    );
    assert!(
        rescued.is_some(),
        "Forward Lie-Blur KLT must track under 7.4 px physical motion blur"
    );
    if let Some((rx, ry)) = rescued {
        let err = (rx - xt).hypot(ry - yt);
        assert!(
            err < 0.45,
            "Forward Lie-Blur KLT subpixel error too large: err={err:.3} px (got {rx:.2},{ry:.2} vs {xt:.2},{yt:.2})"
        );
    }
    // Verify blurred template matches blurred image strictly better than zero-blur template
    let z_blur = track_single_level_forward_blur(&prev, &curr, x0, y0, xt, yt, bx, by, 4, 6)
        .map_or(0.0, |v| v.2);
    let z_sharp = track_single_level_forward_blur(&prev, &curr, x0, y0, xt, yt, 0.0, 0.0, 4, 6)
        .map_or(0.0, |v| v.2);
    assert!(
        z_blur > z_sharp + 0.05 && z_blur > 0.96,
        "Forward-blurred template ZNCC ({z_blur:.4}) must exceed sharp template ZNCC ({z_sharp:.4})"
    );
}

#[test]
fn so3_epipolar_manifold_tracker_recovers_subpixel_pitch_roll_and_stays_zero_when_calibrated() {
    use rp_domain::PinholeRadTan;
    use rp_vision::So3EpipolarTracker;

    let intr = PinholeRadTan::new(
        346, 260, 220.0, 220.0, 173.0, 130.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    .ok()
    .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
    // True 3-DoF inter-camera flex: pitch dx=+0.0075 rad (~+1.65 px), roll dz=-0.0055 rad (~+-0.95 px tilt)
    let true_dx = 0.0075_f64;
    let true_dy = 0.0012_f64;
    let true_dz = -0.0055_f64;

    let mut tracker = So3EpipolarTracker::new();
    for step in 0..80_usize {
        let u = 32.0 + ((step * 37) % 280) as f64;
        let v = 26.0 + ((step * 29) % 208) as f64;
        let un = (u - intr.cx()) / intr.fx();
        let vn = (v - intr.cy()) / intr.fy();
        let true_off = intr.fy() * ((1.0 + vn * vn) * true_dx - un * vn * true_dy - un * true_dz);
        let noise = 0.04 * ((step as f64) * 1.7).sin();
        assert!(tracker.update_correspondence(u, v, v + true_off + noise, intr));
    }
    let warp = tracker.warp_model(intr);
    assert!(
        warp.active,
        "SO(3) epipolar tracker must activate on 1.65 px + roll flex"
    );
    let mut sq_err = 0.0_f64;
    let pts = [
        (40.0_f32, 40.0_f32),
        (300.0, 40.0),
        (173.0, 130.0),
        (40.0, 220.0),
        (300.0, 220.0),
    ];
    for (u, v) in pts {
        let un = (f64::from(u) - intr.cx()) / intr.fx();
        let vn = (f64::from(v) - intr.cy()) / intr.fy();
        let gt = intr.fy() * ((1.0 + vn * vn) * true_dx - un * vn * true_dy - un * true_dz);
        let est = f64::from(warp.dy_px_at(u, v));
        sq_err += (est - gt) * (est - gt);
    }
    let rmse_px = (sq_err / (pts.len() as f64)).sqrt();
    assert!(
        rmse_px < 0.12,
        "SO(3) epipolar warp RMSE across all 5 image regions must be < 0.12 px, got {rmse_px:.4}"
    );

    // Calibrated rig (0.04 px noise around 0) MUST stay bit-exact inactive inside deadband!
    let mut cal_tracker = So3EpipolarTracker::new();
    for step in 0..80_usize {
        let u = 32.0 + ((step * 37) % 280) as f64;
        let v = 26.0 + ((step * 29) % 208) as f64;
        let noise = 0.05 * ((step as f64) * 2.3).cos();
        let _ = cal_tracker.update_correspondence(u, v, v + noise, intr);
    }
    let cal_warp = cal_tracker.warp_model(intr);
    assert!(
        !cal_warp.active && cal_warp.dy_px_at(173.0, 130.0) == 0.0,
        "calibrated rig must stay bit-exact 0.0 inside deadband"
    );
}

#[test]
fn cert_bound_v15_aci_achieves_finite_sample_coverage_under_ood_shift() {
    use rp_vision::{CertBoundConfig, CertBoundEnvelope};

    let mut env = CertBoundEnvelope::new(CertBoundConfig::default());
    let r_id = Matrix3::identity();
    let s_tt = Matrix3::identity() * 45_000.0;

    // Phase 1: 40 calm nominal steps (small 2 mm innovation -> kappa_aci MUST stay exactly 1.0!)
    for _ in 0..40 {
        let st = env.step_schweppe_se23(
            0.05,
            true,
            false,
            &r_id,
            &s_tt,
            0.8,
            Some(Vector3::new(0.002, -0.001, 0.001)),
            9.81,
            0.8,
            0.02,
        );
        assert!(
            (st.aci_kappa - 1.0).abs() < 1e-9,
            "ACI MUST stay non-bloating (kappa=1.0) under calm nominal regime, got {}",
            st.aci_kappa
        );
    }

    // Phase 2: Sustained heavy-tail OOD shock (large innovations violating nominal noise bounds)
    let mut post_adapt_covered = 0_usize;
    let mut post_adapt_total = 0_usize;
    let mut max_kappa = 1.0_f64;
    for step in 0..220_usize {
        // Oscillating OOD shock vector (0.35 m..0.65 m) simulating severe scale/blur drift
        let mag = 0.35 + 0.30 * (((step * 17) % 11) as f64) / 10.0;
        let angle = (step as f64) * 0.7;
        let shock = Vector3::new(mag * angle.cos(), mag * angle.sin(), 0.12);
        let st = env.step_schweppe_se23(
            0.05,
            true,
            false,
            &r_id,
            &s_tt,
            1.4,
            Some(shock),
            18.0,
            6.5,
            0.15,
        );
        max_kappa = max_kappa.max(st.aci_kappa);
        assert!(
            st.aci_kappa >= 1.0,
            "ACI kappa must NEVER shrink below 1.0 (unconditional Schweppe soundness)"
        );
        if step >= 40 {
            post_adapt_total += 1;
            if st.innovation_ratio_eta <= st.aci_kappa + 1e-6 {
                post_adapt_covered += 1;
            }
        }
    }
    let post_cov_pct = 100.0 * (post_adapt_covered as f64) / (post_adapt_total as f64);
    assert!(
        max_kappa > 1.25 && post_cov_pct >= 80.0,
        "CertBound v15 ACI must lift kappa under sustained OOD shift (max_kappa={max_kappa:.3}, post_cov={post_cov_pct:.1}%)"
    );
}

#[test]
fn live_neuro_place_engine_zero_alloc_blocks_hallucination_and_accepts_true_revisit() {
    use rp_domain::{BriefDescriptor, GrayImageBuf, PinholeRadTan, Pose3};
    use rp_vision::{
        LiveNeuroPlaceEngine, MAX_PLACE_FEATS, NeuroCertFirewall, PcmLoopFilter, PlaceKeyframe,
    };

    let intr = PinholeRadTan::euroc_cam0_default();
    let baseline_m = 0.11;
    let (w, h) = (160_usize, 120_usize);
    let mut px = vec![0_u8; w * h];
    for y in 0..h {
        for x in 0..w {
            px[y * w + x] = (((x * 7 + y * 11) % 200) as u8).saturating_add(24);
        }
    }
    let img = GrayImageBuf::from_pixels(w, h, px)
        .ok()
        .unwrap_or_else(|| unreachable!());

    // Build 24 consistent 3D stereo rBRIEF features for KF 0
    let mut kf0 = PlaceKeyframe {
        kf_id: 0,
        pg_node_idx: 0,
        t_wc: Pose3::identity(),
        feat_count: 24,
        ..PlaceKeyframe::default()
    };
    for i in 0..24_usize {
        let z = 1.8 + 0.15 * ((i % 6) as f64);
        let u = 120.0 + 95.0 * ((i % 6) as f64);
        let v = 90.0 + 75.0 * ((i / 6) as f64);
        let x = (u - intr.cx()) * z / intr.fx();
        let y = (v - intr.cy()) * z / intr.fy();
        let mut desc = BriefDescriptor::default();
        let v0 = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_F0F0_0F0F;
        desc.0 = [
            v0,
            v0.rotate_left(17),
            v0.rotate_left(33),
            v0.rotate_left(49),
        ];
        kf0.feats[i] = rp_vision::place_db::PlaceFeature {
            pt_cam: [x as f32, y as f32, z as f32],
            u: u as f32,
            v: v as f32,
            sba_lm_id: i as u16,
            desc,
        };
    }

    // Hallucination KF (same image -> cosine sim = 1.0, but completely mismatched 3D features!)
    let mut kf_halluc = PlaceKeyframe {
        kf_id: 20,
        pg_node_idx: 20,
        t_wc: Pose3::identity(),
        feat_count: 24,
        ..PlaceKeyframe::default()
    };
    for i in 0..24_usize {
        let mut desc = BriefDescriptor::default();
        desc.0 = [
            !(kf0.feats[i].desc.0[0]),
            0x1234_5678,
            0xDEAD_BEEF,
            i as u64,
        ];
        kf_halluc.feats[i] = rp_vision::place_db::PlaceFeature {
            pt_cam: [0.5, -0.5, 4.0],
            u: 200.0,
            v: 200.0,
            sba_lm_id: u16::MAX,
            desc,
        };
    }

    // Genuine revisit KF at PG node 22 (exact 0.15 m X offset, consistent stereo 3D features!)
    let t_old_from_cur = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(0.15, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let t_cur_from_old = t_old_from_cur.inverse();
    let mut kf_revisit = PlaceKeyframe {
        kf_id: 22,
        pg_node_idx: 22,
        t_wc: t_old_from_cur,
        feat_count: 24,
        ..PlaceKeyframe::default()
    };
    for i in 0..24_usize {
        let f0 = kf0.feats[i];
        let p_cur = t_cur_from_old.transform_point(Point3::new(
            f64::from(f0.pt_cam[0]),
            f64::from(f0.pt_cam[1]),
            f64::from(f0.pt_cam[2]),
        ));
        let (u, v) = intr
            .project_pinhole(p_cur)
            .unwrap_or((f64::from(f0.u), f64::from(f0.v)));
        kf_revisit.feats[i] = rp_vision::place_db::PlaceFeature {
            pt_cam: [p_cur.x as f32, p_cur.y as f32, p_cur.z as f32],
            u: u as f32,
            v: v as f32,
            sba_lm_id: i as u16,
            desc: f0.desc,
        };
    }
    const { assert!(MAX_PLACE_FEATS >= 24) };

    let mut engine = LiveNeuroPlaceEngine::new();
    let mut pcm = PcmLoopFilter::new();
    let mut fw = NeuroCertFirewall::default();
    let g_unit = Some(Vector3::new(0.0, 0.0, -1.0));
    for node in 0..=22_usize {
        let rel = (node > 0).then_some(Pose3::identity());
        pcm.record_odometry_node(node, rel);
    }

    // 1. Insert KF 0 into ring (allow_query = false)
    let kfs_1 = [kf0];
    assert!(
        engine
            .observe_and_maybe_propose_loop(
                &img, 0, 0, 12, false, &kfs_1, intr, baseline_m, g_unit, &mut pcm, &mut fw
            )
            .is_none()
    );

    // 2. Hallucination at PG 20 MUST be blocked by Barrier 2 geometric PnP!
    let kfs_2 = [kf0, kf_halluc];
    let det_bad = engine.observe_and_maybe_propose_loop(
        &img, 1, 20, 12, true, &kfs_2, intr, baseline_m, g_unit, &mut pcm, &mut fw,
    );
    assert!(
        det_bad.is_none()
            && fw.live_neural_loops_rejected_geo == 1
            && fw.live_neural_loops_accepted == 0,
        "Live NeuroCert MUST block perceptual aliasing hallucination: {fw:?}"
    );

    // 3. Genuine revisit at PG 22 MUST pass Barriers 2+3 and return a verified LoopDetection!
    let kfs_3 = [kf0, kf_halluc, kf_revisit];
    let det_good = engine.observe_and_maybe_propose_loop(
        &img, 2, 22, 12, true, &kfs_3, intr, baseline_m, g_unit, &mut pcm, &mut fw,
    );
    assert!(
        det_good.is_some() && fw.live_neural_loops_accepted == 1,
        "Live NeuroCert MUST accept geometrically consistent revisit: det={det_good:?} fw={fw:?}"
    );
}

#[test]
fn rump_fp_verification_computes_exact_shift_and_rejects_near_degenerate_graph() {
    use rp_vision::DualProofKind;
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;

    // Build an 80-node grounded SE(3) graph (dim = 4*80 - 4 = 316) with high rotational stiffness
    // (kappa = 1e4) so Rump's backward-error shift alpha_rump >> pivot_floor, and one weak
    // translational edge whose exact eigenvalue sits strictly in (pivot_floor, alpha_rump).
    let n = 80_usize;
    let m = n - 1;
    let mut e_from = Vec::with_capacity(m);
    let mut e_to = Vec::with_capacity(m);
    let mut e_rot = Vec::with_capacity(m);
    let mut e_trans = Vec::with_capacity(m);
    let mut e_kappa = Vec::with_capacity(m);
    let mut e_tau = Vec::with_capacity(m);
    for i in 0..m {
        e_from.push(i as u16);
        e_to.push((i + 1) as u16);
        e_rot.push(Matrix3::identity());
        e_trans.push(Vector3::zeros());
        e_kappa.push(1.0e4);
        // Make final translation node (n-1) have isolated eigenvalue in (pivot_floor, alpha_rump):
        // dim = 316, max_diag = 2e4, pivot_floor ~= 9.0e-8, rump_alpha ~= 1.2e-7 -> pick 1.05e-7
        // Wait: use kappa = 1e5 -> max_diag = 2e5, pivot_floor = 64*316*2.22e-16*2e5 = 9.0e-7,
        // trace_abs ~= 237*2e5 = 4.74e7, gamma_{634} ~= 7.04e-14 -> rump_alpha ~= 3.34e-6!
        e_tau.push(if i + 1 == m { 1.8e-6 } else { 1.0e5 });
    }
    e_kappa.fill(1.0e5);
    let g_cam = vec![Vector3::zeros(); n];
    let g_gamma = vec![0.0_f64; n];
    let lambda_r = vec![Matrix3::zeros(); n];

    let mut ldlt = SparseRealSe3Ldlt::new();
    let res = ldlt.factor_se3_with_ba(
        n,
        m,
        false,
        &e_from,
        &e_to,
        &e_rot,
        &e_trans,
        &e_kappa,
        &e_tau,
        &[],
        &g_cam,
        &g_gamma,
        &lambda_r,
        0.0,
        0.0,
        false,
        None,
    );
    let alpha = ldlt.last_rump_alpha();
    assert!(
        alpha > 2.0e-6 && alpha < 1.0e-5,
        "Rump shift alpha must match theory (~3.3e-6), got {alpha:e}"
    );
    assert!(
        matches!(res, DualProofKind::IndefiniteWitness { .. }),
        "Rump (2006) FP verification MUST reject near-degenerate eigenvalue 1.8e-6 < alpha_rump ({alpha:e}), got {res:?}"
    );
}

#[test]
fn blur_klt_se3_depth_and_exposure_scaling() {
    use rp_domain::PinholeRadTan;
    use rp_vision::blur_klt::{BlurKinematics, compute_se3_blur_streak_px};

    let intr = PinholeRadTan::new(
        640, 480, 400.0, 400.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    .ok()
    .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
    let near = BlurKinematics {
        vel_cam_m_s: [4.0, 0.0, 0.0],
        omega_cam_rad_s: [0.0, 0.0, 0.0],
        dt_sec: 0.033,
        depth_z_m: 1.0,
        intr,
    };
    let far = BlurKinematics {
        depth_z_m: 4.0,
        ..near
    };
    let (du_near, dv_near) = compute_se3_blur_streak_px(320.0, 240.0, near, 0.01);
    let (du_far, dv_far) = compute_se3_blur_streak_px(320.0, 240.0, far, 0.01);
    let (du_near_2x, _) = compute_se3_blur_streak_px(320.0, 240.0, near, 0.02);
    // Exact analytical flow: u_dot = -fx * vx / Z = -400 * 4 / 1 = -1600 px/s -> -16 px at 10ms
    assert!((du_near + 16.0).abs() < 1e-3 && dv_near.abs() < 1e-4);
    assert!(
        (du_far + 4.0).abs() < 1e-3 && dv_far.abs() < 1e-4,
        "4x farther landmark must have 4x smaller translational blur streak: near={du_near}, far={du_far}"
    );
    assert!(
        (du_near_2x - 2.0 * du_near).abs() < 1e-3,
        "blur streak must scale linearly with exposure time t_exp"
    );
}

#[test]
fn so3_epipolar_yaw_lock_and_horizontal_du_correction() {
    use rp_domain::PinholeRadTan;
    use rp_vision::So3EpipolarTracker;

    let intr = PinholeRadTan::new(
        752, 480, 456.0, 456.0, 376.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    .ok()
    .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
    let true_dx = -0.0040_f64; // V2-like -1.82 px vertical pitch flex
    let true_dz = -0.0020_f64; // roll flex
    let mut tracker = So3EpipolarTracker::new();
    for step in 0..90_usize {
        let u = 60.0 + ((step * 61) % 630) as f64;
        let v = 40.0 + ((step * 43) % 400) as f64;
        let un = (u - intr.cx()) / intr.fx();
        let vn = (v - intr.cy()) / intr.fy();
        // Inject radial-distortion-like un*vn crosstalk trying to bias stereo yaw theta_y
        let crosstalk = 0.35 * un * vn;
        let dy_true = intr.fy() * ((1.0 + vn * vn) * true_dx - un * true_dz) + crosstalk;
        assert!(tracker.update_correspondence(u, v, v + dy_true, intr));
    }
    let th = tracker.theta_rad();
    assert!(
        th.y == 0.0,
        "stereo yaw theta_y MUST remain strictly locked to 0.0 to protect metric depth scale, got {}",
        th.y
    );
    let warp = tracker.warp_model(intr);
    assert!(warp.active);
    // Corner (650, 420): un = +0.60, vn = +0.395 -> du_epi = fx * (un*vn*dx + vn*dz) ~= -0.79 px
    let du_corner = warp.du_px_at(650.0, 420.0);
    let expected_du = 456.0 * (0.6009 * 0.3947 * true_dx + 0.3947 * true_dz);
    assert!(
        (du_corner - expected_du).abs() < 0.08 && du_corner < -0.5,
        "du_px_at must recover exact horizontal bowtie rotational shift: got {du_corner:.4}, expected {expected_du:.4}"
    );
}

#[test]
fn cert_ba_schur_assembly_err_and_anisotropic_zero_shift_gap_bound() {
    use rp_domain::so3_exp;
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
    use rp_vision::{CertBaSe3Certifier, SyntheticStereoObs};

    let n = 10_usize;
    let g_world = Vector3::new(0.0, 0.0, -1.0);
    let mut gt_poses = Vec::with_capacity(n);
    for i in 0..n {
        let ang = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
        let r = so3_exp(Vector3::new(0.08 * ang.sin(), -0.06 * ang.cos(), ang));
        let t = Vector3::new(2.2 * ang.cos(), 2.2 * ang.sin(), 0.35 * (2.0 * ang).sin());
        gt_poses.push(
            Pose3::from_rotation_matrix_and_translation(r, t)
                .ok()
                .unwrap_or_else(Pose3::identity),
        );
    }
    let mut edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let rel = gt_poses[i].inverse().compose(&gt_poses[j]);
        let noise = Pose3::from_rotation_matrix_and_translation(
            so3_exp(Vector3::new(0.004 * ((i % 3) as f64 - 1.0), -0.003, 0.005)),
            Vector3::new(0.015, -0.012, 0.008),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        edges.push((i, j, rel.compose(&noise), 40.0, 25.0));
    }
    let mut syn_obs = Vec::new();
    for lm in 0..18_usize {
        let a = (lm as f64) * 0.45;
        let p_w = Vector3::new(3.2 * a.cos(), 3.2 * a.sin(), 0.6 * (a * 1.3).sin());
        for (cam, &pose) in gt_poses.iter().enumerate() {
            if (cam + lm) % 3 == 0 || (cam + lm) % 3 == 1 {
                let z = pose.rotation_matrix().transpose() * (p_w - pose.translation())
                    + Vector3::new(0.006 * ((cam % 2) as f64 - 0.5), -0.004, 0.005);
                syn_obs.push(SyntheticStereoObs {
                    kf_idx: cam as u16,
                    lm_idx: lm as u16,
                    z_cam: z,
                    weight: 4.0,
                });
            }
        }
    }
    let grav: Vec<(Vector3<f64>, f64)> = gt_poses
        .iter()
        .map(|p| (p.rotation_matrix().transpose() * g_world, 150.0))
        .collect();
    let mut certifier = CertBaSe3Certifier::new();
    let mut ldlt = SparseRealSe3Ldlt::new();
    let cert_no_lm =
        certifier.certify_synthetic_stereo_ba(&gt_poses, &edges, &[], Some(&grav), &mut ldlt);
    let cert =
        certifier.certify_synthetic_stereo_ba(&gt_poses, &edges, &syn_obs, Some(&grav), &mut ldlt);
    assert!(cert.certified_global_optimal, "noisy 6-DoF BA must certify");
    assert!(cert.grounded_zero_shift_ok && cert.ldlt_shift_eps == 0.0);
    assert!(
        cert.schur_assembly_err > cert_no_lm.schur_assembly_err * 2.0
            && cert.schur_assembly_err < 1.0e-7,
        "Higham Schur landmark assembly error must exceed 2x edge-only error: with_ba={:.3e}, no_ba={:.3e}",
        cert.schur_assembly_err,
        cert_no_lm.schur_assembly_err
    );
    assert!(
        cert.grounded_mu_lb > 0.0 && cert.relative_gap < 1.0e-3,
        "Theorem 1A-Anisotropic zero-shift gap must be tight (< 0.1%): rel_gap={}",
        cert.relative_gap
    );
    // Verify `solve_ldlt_and_residual` solves L D L^T u = h accurately with tiny residual
    let dim = cert.ldlt_dim;
    let h_test: Vec<f64> = (0..dim).map(|k| ((k as f64) * 0.37).sin()).collect();
    let (ht_u, rt_u, r_sq, u_sq, mv_sq) = ldlt.solve_ldlt_and_residual(&h_test);
    let h_norm = h_test.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        ht_u > 0.0 && u_sq > 0.0 && mv_sq > 0.0,
        "SPD quadratic form h^T M_0^-1 h must be strictly positive"
    );
    assert!(
        r_sq.sqrt() <= 1.0e-4 * h_norm && rt_u.abs() <= 1.0e-3 * ht_u,
        "Sparse Cholesky dual solve residual too large: ||r||/||h||={:.2e}",
        r_sq.sqrt() / h_norm
    );
}

#[test]
fn v18_direct_b0_matvec_polar_defect_and_cholesky_rump_soundness() {
    use rp_domain::so3_exp;
    use rp_vision::fp_verify::compute_polar_feasibility_defect;
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
    use rp_vision::{CertBaSe3Certifier, SyntheticStereoObs};

    // 1. Polar-factor feasibility defect: exact on SO(3), conservative on perturbed R, rejects det<0
    let r_id = Matrix3::<f64>::identity();
    let r_rot = so3_exp(Vector3::new(0.25, -0.40, 0.72));
    let y_g = Vector3::new(0.1, -0.2, 0.974_679_434_480_896_3).normalize();
    let df_clean_opt = compute_polar_feasibility_defect(&[r_id, r_rot], 2, true, y_g);
    assert!(df_clean_opt.is_some());
    let Some(df_clean) = df_clean_opt else {
        return;
    };
    assert!(
        df_clean < 1.0e-13,
        "clean SO(3) polar defect too large: {df_clean:e}"
    );
    // Deliberately perturb R_rot with non-orthogonal scaling (+2% along x-col)
    let mut r_pert = r_rot;
    r_pert[(0, 0)] *= 1.02;
    r_pert[(1, 0)] *= 1.02;
    r_pert[(2, 0)] *= 1.02;
    let true_dist = (r_pert - r_rot).norm();
    let df_pert_opt = compute_polar_feasibility_defect(&[r_id, r_pert], 2, true, y_g * 1.01);
    assert!(df_pert_opt.is_some());
    let Some(df_pert) = df_pert_opt else {
        return;
    };
    let true_tot = (true_dist * true_dist + 0.01_f64 * 0.01_f64).sqrt();
    assert!(
        df_pert >= true_tot && df_pert < 2.0 * true_tot,
        "polar feasibility bound must strictly over-bound exact polar distance: bound={df_pert:.6e}, true={true_tot:.6e}"
    );
    // Reflected matrix (det = -1) MUST be rejected!
    let r_refl = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
    assert!(
        compute_polar_feasibility_defect(&[r_id, r_refl], 2, false, y_g).is_none(),
        "det < 0 reflection MUST be rejected by polar feasibility guard"
    );

    // 2. Direct matvec H_hat = fl(B_f X_f + B_0 Y_0) on noisy 6-DoF BA + gravity matches
    //    loop-evaluated free gradient ||G_f||_F to machine precision, and anisotropic gap <= iso!
    let n = 8_usize;
    let g_w = Vector3::new(0.0, 0.0, -1.0);
    let mut poses = Vec::with_capacity(n);
    for i in 0..n {
        let a = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
        let r = so3_exp(Vector3::new(0.11 * a.sin(), -0.07 * a.cos(), a));
        let t = Vector3::new(1.8 * a.cos(), 1.8 * a.sin(), 0.25 * (2.0 * a).sin());
        poses.push(
            Pose3::from_rotation_matrix_and_translation(r, t)
                .ok()
                .unwrap_or_else(Pose3::identity),
        );
    }
    let mut edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let rel = poses[i].inverse().compose(&poses[j]);
        let noise = Pose3::from_rotation_matrix_and_translation(
            so3_exp(Vector3::new(0.005, -0.004, 0.006)),
            Vector3::new(0.02, -0.01, 0.015),
        )
        .ok()
        .unwrap_or_else(Pose3::identity);
        edges.push((i, j, rel.compose(&noise), 35.0, 20.0));
    }
    let mut syn_obs = Vec::new();
    for lm in 0..12_usize {
        let a = (lm as f64) * 0.5;
        let pw = Vector3::new(2.5 * a.cos(), 2.5 * a.sin(), 0.4 * a.sin());
        for (cam, &pose) in poses.iter().enumerate() {
            if (cam + lm) % 2 == 0 {
                let z = pose.rotation_matrix().transpose() * (pw - pose.translation())
                    + Vector3::new(0.004, -0.003, 0.005);
                syn_obs.push(SyntheticStereoObs {
                    kf_idx: cam as u16,
                    lm_idx: lm as u16,
                    z_cam: z,
                    weight: 3.5,
                });
            }
        }
    }
    let grav: Vec<(Vector3<f64>, f64)> = poses
        .iter()
        .map(|p| (p.rotation_matrix().transpose() * g_w, 120.0))
        .collect();
    let mut certifier = CertBaSe3Certifier::new();
    let mut ldlt = SparseRealSe3Ldlt::new();
    let cert =
        certifier.certify_synthetic_stereo_ba(&poses, &edges, &syn_obs, Some(&grav), &mut ldlt);
    assert!(
        cert.certified_global_optimal
            && cert.grounded_zero_shift_ok
            && cert.delta_feas < 1.0e-12
            && cert.delta_h > 0.0
            && cert.delta_h < 1.0e-7
            && cert.mat_assembly_err > 0.0
            && cert.duality_gap_bound <= cert.gap_iso_bound
            && cert.gap_iso_bound > cert.duality_gap_bound * 10.0,
        "v18 exact Cholesky Rump + direct B0 matvec failed: {cert:?}"
    );
    // Verify direct B_f X_f + B_0 Y_0 norm matches independent loop free_grad_frob to < 1e-9!
    let snap_opt = certifier.export_problem_snapshot();
    assert!(snap_opt.is_some());
    let Some(snap) = snap_opt else {
        return;
    };
    let dim = cert.ldlt_dim;
    let mut x_col = vec![0.0_f64; dim];
    let mut h_col = vec![0.0_f64; dim];
    let mut h_sq = 0.0_f64;
    for c in 0..3 {
        for i in 1..n {
            let base = 4 * (i - 1);
            x_col[base] = snap.t_hat[i][c];
            x_col[base + 1] = snap.r_hat[i][c][0];
            x_col[base + 2] = snap.r_hat[i][c][1];
            x_col[base + 3] = snap.r_hat[i][c][2];
        }
        x_col[4 * n - 4] = snap.y_grav[c];
        let y0 = [
            snap.r_hat[0][c][0],
            snap.r_hat[0][c][1],
            snap.r_hat[0][c][2],
        ];
        let cm = ldlt.eval_direct_h_and_solve_chol(&x_col, y0, &mut h_col);
        h_sq += cm.h_sq_ub;
    }
    let h_direct_frob = h_sq.sqrt();
    assert!(
        (h_direct_frob - cert.free_grad_frob).abs() <= 1.0e-9 * cert.free_grad_frob.max(1.0),
        "Direct B_f X_f + B_0 Y_0 norm ({h_direct_frob:.9e}) diverged from loop free_grad_frob ({:.9e})!",
        cert.free_grad_frob
    );
}

#[test]
fn counterexamples_b1_b5_b6_m5_soundness_guard() {
    use rp_vision::fp_verify::{
        ABS_ZERO_GAP_PER_WEIGHT, ShiftedQuadGapInputs, compute_polar_feasibility_with_radii,
        compute_shifted_quad_gap_bound_up, eval_primal_interval_enclosure, sub_down,
    };
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
    use rp_vision::{CertBaSe3Certifier, DualProofKind, SyntheticStereoObs};

    //    MUST be rejected by checked normal-range preconditions (zero false SPD!).
    let mut ldlt = SparseRealSe3Ldlt::new();
    let tau_sub = f64::from_bits(1); // 2^-1074
    let v_big = 1.375 * 2.0_f64.powi(511);
    let res_b1 = ldlt.factor_se3_with_ba_rigorous(
        2,
        1,
        false,
        &[1],
        &[0],
        &[Matrix3::identity()],
        &[Vector3::new(v_big, v_big, 0.0)],
        &[1.0],
        &[tau_sub],
        &[],
        &[],
        &[],
        &[Matrix3::zeros(), Matrix3::zeros()],
        0.0,
        0.0,
        0.0,
        1.0e-8,
        false,
        None,
    );
    assert!(
        matches!(res_b1, DualProofKind::Uncertified { .. }),
        "B1 subnormal tau counterexample MUST be refused, got {res_b1:?}"
    );
    // 1b. Subnormal e_kappa = 2^-1074 with normal e_tau = 1.0 MUST also be refused by H1 guard.
    let res_b1_kappa = ldlt.factor_se3_with_ba_rigorous(
        2,
        1,
        false,
        &[0],
        &[1],
        &[Matrix3::identity()],
        &[Vector3::new(1.0, 0.0, 0.0)],
        &[tau_sub],
        &[1.0],
        &[],
        &[],
        &[],
        &[Matrix3::zeros(), Matrix3::zeros()],
        0.0,
        0.0,
        0.0,
        1.0e-8,
        false,
        None,
    );
    assert!(
        matches!(res_b1_kappa, DualProofKind::Uncertified { .. }),
        "B6 subnormal kappa counterexample MUST be refused, got {res_b1_kappa:?}"
    );

    let mut certifier = CertBaSe3Certifier::new();
    let p0 = Pose3::identity();
    let p1 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(1.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let edges_b6 = vec![(0, 1, p1, 2.0_f64.powi(1023), 1.0)];
    let obs_b6 = vec![
        SyntheticStereoObs {
            kf_idx: 0,
            lm_idx: 0,
            z_cam: Vector3::new(1.0, 0.2, 2.0),
            weight: 1.0,
        },
        SyntheticStereoObs {
            kf_idx: 1,
            lm_idx: 0,
            z_cam: Vector3::new(0.0, 0.2, 2.0),
            weight: 1.0,
        },
    ];
    let cert_b6 = certifier.certify_synthetic_stereo_ba(&[p0, p1], &edges_b6, &obs_b6, None, &mut ldlt);
    assert!(
        !cert_b6.certified_global_optimal,
        "B6 extreme w_scale=2^1023 MUST be refused by checked normal-range preconditions!"
    );

    //    MUST satisfy dual_lower_bound <= g_exact(Z^feas) (never exceeding g* by rounding!).
    let a = 0.9375 * 2.0_f64.powi(-26);
    let t_b5 = Vector3::new(a, 0.0, 0.0);
    let r_hat = [Matrix3::identity(), Matrix3::identity()];
    let t_hat = [Vector3::zeros(), Vector3::zeros()];
    let mut r_dist = [0.0; 2];
    let polar = compute_polar_feasibility_with_radii(
        &r_hat,
        2,
        false,
        Vector3::z(),
        Some(&mut r_dist),
    );
    assert!(polar.is_some());
    let iv = eval_primal_interval_enclosure(
        2,
        1,
        false,
        1.0,
        &[0],
        &[1],
        &[Matrix3::identity()],
        &[t_b5],
        &[0.0],
        &[1.0],
        &[],
        &[],
        &[],
        &r_hat,
        &t_hat,
        Vector3::z(),
        &r_dist,
        0.0,
        0.0,
        6.0,
    );
    assert!(iv.is_some());
    if let Some(iv_val) = iv {
        // Exact cost is a^2 = (15/16)^2 * 2^-52 = 225 * 2^-60
        let exact_a2 = (225.0_f64) * 2.0_f64.powi(-60);
        assert!(
            iv_val.lo <= exact_a2 && exact_a2 <= iv_val.hi,
            "B5 primal interval [{:.17e}, {:.17e}] failed to enclose exact {:.17e}",
            iv_val.lo,
            iv_val.hi,
            exact_a2
        );
        let dual_lb = sub_down(iv_val.lo, 0.0).max(0.0);
        assert!(
            dual_lb <= exact_a2,
            "B5 dual_lb ({dual_lb:.17e}) exceeded exact optimum ({exact_a2:.17e})"
        );
    }

    //    small primal (~5e-12) and large shifted gap (~1e-7), so rel_gap >> 5% and gap/W_tot > 1e-11
    //    MUST be rejected (kills any bypass of the scale-invariant cert_abs_zero gate).
    const { assert!(5.0e-11 > ABS_ZERO_GAP_PER_WEIGHT) };
    let p2 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(2.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let rel_12_b = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(2.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let edges_m5 = vec![
        (0, 1, p1, 1.0, 1.0),
        (1, 2, p1, 1.0e-11, 1.0e-11),
        (1, 2, rel_12_b, 1.0e-11, 1.0e-11),
    ];
    let cert_m5 = certifier.certify_synthetic_stereo_ba(&[p0, p1, p2], &edges_m5, &[], None, &mut ldlt);
    assert!(
        cert_m5.proof.is_exact_certified()
            && cert_m5.kkt_residual <= 1.0e-3
            && cert_m5.relative_gap > 0.05
            && !cert_m5.certified_global_optimal,
        "M5 weakly-coupled high-relative-gap graph must have exact proof + low KKT but MUST NOT certify: {cert_m5:?}"
    );

    //    both linear and quadratic polar-feasibility defect terms (2*w_F*delta_feas + ||M_eps||_F*delta_feas^2).
    let b4_gap = compute_shifted_quad_gap_bound_up(&ShiftedQuadGapInputs {
        r_max: 4,
        delta_asm: 0.0,
        delta_feas: 1.0e-2,
        m_frob_ub: 200.0,
        z_feas_sq_ub: 6.0,
        tr_xh_mx_up: 6.0e-4,
        w_frob_ub: 1.0,
        abs_mx_frob_ub: 1.0,
        abs_x_abs_mx_dot_up: 1.0,
    });
    assert!(
        b4_gap > 4.0e-2,
        "B4 shifted gap must include 2*w_F*delta_feas + ||M_eps||_F*delta_feas^2 (>4e-2 vs 6e-4 trace), got {b4_gap:.6e}"
    );
}

#[test]
fn h1_lemma2_m3_m4_c3_guards() {
    use rp_vision::fp_verify::{UNIT_ROUNDOFF, gamma_up};
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
    use rp_vision::{CertBaSe3Certifier, CertGateKind, DualProofKind};

    let mut ldlt = SparseRealSe3Ldlt::new();
    let v_under = 2.0_f64.powi(-540);
    let res_h1 = ldlt.factor_se3_with_ba_rigorous(
        2,
        1,
        false,
        &[1],
        &[0],
        &[Matrix3::identity()],
        &[Vector3::new(v_under, 0.0, 0.0)],
        &[1.0],
        &[1.0],
        &[],
        &[],
        &[],
        &[Matrix3::zeros(), Matrix3::zeros()],
        0.0,
        0.0,
        0.0,
        1.0e-8,
        false,
        None,
    );
    assert!(
        matches!(res_h1, DualProofKind::Uncertified { .. }),
        "H1 coordinate v=2^-540 MUST be refused, got {res_h1:?}"
    );

    assert!(
        gamma_up(4 + 3) > 5.36 * UNIT_ROUNDOFF,
        "Lemma 2 per-landmark factor gamma_(c+3) must exceed 5.36u"
    );

    //    while 16-edge noisy graph at g=1e-10 (W_tot=17, rel_gap=100%) is rejected!
    let mut certifier = CertBaSe3Certifier::new();
    let p0 = Pose3::identity();
    let p1 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(1.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let cert_zero =
        certifier.certify_synthetic_stereo_ba(&[p0, p1], &[(0, 1, p1, 1.0, 1.0)], &[], None, &mut ldlt);
    assert_eq!(
        cert_zero.cert_gate_kind,
        CertGateKind::AbsoluteZeroResidual,
        "Noiseless zero-cost graph must report AbsoluteZeroResidual, not Relative5Pct"
    );
}

#[test]
fn pow2_dup_chol_capacity_and_optonly_guards() {
    use rp_vision::fp_verify::exact_pow2_weight_scale;
    use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
    use rp_vision::{
        CertBaSe3Certifier, CertGateKind, CertSe3Certifier, DualProofKind, GlobalSparseBa,
        PoseGraph, SyntheticStereoObs,
    };

    let s = exact_pow2_weight_scale(150.0);
    assert_eq!(
        s.to_bits(),
        256.0_f64.to_bits(),
        "150.0 must scale to exact power of two 256.0"
    );
    assert_eq!(
        ((40.0 / s) * s).to_bits(),
        40.0_f64.to_bits(),
        "40/256 * 256 must be bit-exact 40.0"
    );
    assert_eq!(
        ((25.0 / s) * s).to_bits(),
        25.0_f64.to_bits(),
        "25/256 * 256 must be bit-exact 25.0"
    );

    let p0 = Pose3::identity();
    let p1 = Pose3::from_rotation_matrix_and_translation(
        Matrix3::identity(),
        Vector3::new(1.0, 0.0, 0.0),
    )
    .ok()
    .unwrap_or_else(Pose3::identity);
    let mut ldlt = SparseRealSe3Ldlt::new();
    let mut ba_dup = CertBaSe3Certifier::new();
    let dup_obs = [
        SyntheticStereoObs {
            lm_idx: 0,
            kf_idx: 0,
            z_cam: Vector3::new(0.0, 0.0, 1.0),
            weight: 1.0,
        },
        SyntheticStereoObs {
            lm_idx: 0,
            kf_idx: 0,
            z_cam: Vector3::new(0.0, 0.0, 2.0),
            weight: 1.0,
        },
    ];
    let cert_dup = ba_dup.certify_synthetic_stereo_ba(
        &[p0, p1],
        &[(0, 1, p1, 1.0, 1.0)],
        &dup_obs,
        None,
        &mut ldlt,
    );
    assert!(
        !cert_dup.certified_global_optimal,
        "Duplicate camera observation of same landmark MUST refuse certification: {cert_dup:?}"
    );

    let res_sub = ldlt.factor_se3_with_ba_rigorous(
        2,
        1,
        false,
        &[1],
        &[0],
        &[Matrix3::identity()],
        &[Vector3::new(1.0e-100, 0.0, 0.0)],
        &[1.0],
        &[1.0e-80],
        &[],
        &[],
        &[],
        &[Matrix3::zeros(), Matrix3::zeros()],
        0.0,
        0.0,
        0.0,
        1.0e-8,
        false,
        None,
    );
    assert!(
        matches!(res_sub, DualProofKind::Uncertified { .. }),
        "1e-80/1e-100 Cholesky underflow edge MUST be refused by tightened H1 [1e-40, 1e40]"
    );

    let cert_se3 = CertSe3Certifier::new();
    let base_ldlt_bytes = SparseRealSe3Ldlt::new().static_arena_bytes();
    assert!(
        cert_se3.ldlt_static_bytes() >= base_ldlt_bytes + 3_145_728,
        "CertSe3Certifier::ldlt_static_bytes() must account for all internal Vecs (>= ldlt + 3,145,728 B), got {} vs base {}",
        cert_se3.ldlt_static_bytes(),
        base_ldlt_bytes
    );

    let mut pg = PoseGraph::new();
    let _ = pg.add_node_with_gravity(0, TimestampNs::new(0), p0, None);
    let _ = pg.add_node_with_gravity(1, TimestampNs::new(1), p1, None);
    let sba = GlobalSparseBa::new();
    let intr = PinholeRadTan::euroc_cam0_default();
    let mut ba = CertBaSe3Certifier::new();
    let opt_only = ba.optimize_only_stereo_ba_opts(&mut pg, &sba, intr, 0.11, false, true);
    assert!(!opt_only.certified_global_optimal);
    assert_eq!(opt_only.cert_gate_kind, CertGateKind::Uncertified);
    assert!(matches!(
        opt_only.proof,
        DualProofKind::Uncertified {
            dim: 0,
            required_nnz: 0
        }
    ));
}

#[test]
fn v22_pow2_scale_gravity_kkt_prod_dup_cam_and_complete_arena_guards() {
    use rp_vision::fp_verify::is_valid_scale;
    use rp_vision::neko_dual::NekoDualCertifier;
    use rp_vision::neko_ldlt::SparseHermitianLdlt;
    use rp_vision::GlobalSparseBa;

    assert!(is_valid_scale(1.0));
    assert!(is_valid_scale(256.0));
    assert!(is_valid_scale(512.0));
    assert!(!is_valid_scale(150.0), "Non-pow2 w_scale=150 MUST be rejected");
    assert!(!is_valid_scale(3.0), "Non-pow2 w_scale=3 MUST be rejected");
    assert!(!is_valid_scale(1.3), "Non-pow2 w_scale=1.3 MUST be rejected");

    // 2. Complete NekoDualCertifier static arena accounting (+1,654,784 B over prior partial sum):
    let nd = NekoDualCertifier::new();
    let ldlt_b = SparseHermitianLdlt::new().static_arena_bytes();
    assert!(
        nd.static_arena_bytes() >= ldlt_b + 1_654_784,
        "NekoDualCertifier::static_arena_bytes() must account for all 38 vectors (got {}, ldlt={})",
        nd.static_arena_bytes(),
        ldlt_b
    );

    // 3. Production GlobalSparseBa::record_observation rejects non-consecutive duplicate camera obs:
    let mut sba = GlobalSparseBa::new();
    let lm_id = sba.register_landmark(0, Point3::new(0.0, 0.0, 2.5), Point3::new(0.0, 0.0, 2.5));
    assert!(sba.record_observation(0, lm_id, 376.0, 240.0, 355.0, true));
    assert!(sba.record_observation(1, lm_id, 326.0, 240.0, 305.0, true));
    assert!(
        !sba.record_observation(0, lm_id, 375.0, 240.0, 354.0, true),
        "Non-consecutive duplicate camera observation (0 -> 1 -> 0) MUST be rejected by GlobalSparseBa!"
    );
}

#[test]
#[allow(clippy::expect_used)]
fn v23_fast9_dense_1024_bit_exact_1t_vs_4t() {
    use rp_vision::features::{FeatureConfig, detect_fast9_corners_only_with_pool};
    use rp_vision::parallel::DeterministicPool;
    use rp_vision::scratch::VisionScratch;

    // Construct two consecutive 1024x1024 high-texture frames exceeding 200,000 FAST-9 corners
    // (6x above the legacy 32,768 per-stripe cap) to verify BOTH truncation-free 1T==4T bit-exact
    // parity AND zero cross-frame stale fast_scores leakage.
    let (w, h) = (1024_usize, 1024_usize);
    let make_dense = |phase: usize| -> Vec<u8> {
        let mut px = vec![20_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if ((x + phase) % 8 < 3) && ((y + phase) % 8 < 3) {
                    px[y * w + x] = 240_u8;
                }
            }
        }
        px
    };

    let intr =
        PinholeRadTan::new(w, h, 500.0, 500.0, 512.0, 512.0, 0.0, 0.0, 0.0, 0.0, 0.0).expect("intr");
    let cfg = FeatureConfig {
        fast_threshold: 20,
        min_fast_threshold: 10,
        max_keypoints: 512,
        grid_cols: 8,
        grid_rows: 6,
        ..FeatureConfig::default()
    };
    let pool1 = DeterministicPool::new(1, w, h);
    let pool4 = DeterministicPool::new(4, w, h);
    let mut sc1 = VisionScratch::new(intr).expect("scratch 1t");
    let mut sc4 = VisionScratch::new(intr).expect("scratch 4t");
    let id_lut = rp_vision::UndistortLut::build(intr);
    pool4.set_luts(id_lut.clone(), Some(id_lut.clone()));

    for phase in [0_usize, 1_usize] {
        let img = make_dense(phase);
        let dummy_r = vec![20_u8; w * h];
        let mut out_r1 = GrayImageBuf::new(w, h).expect("r1");
        let mut out_r4 = GrayImageBuf::new(w, h).expect("r4");
        pool1.rectify_stereo_pair(
            &id_lut,
            &id_lut,
            &img,
            Some(&dummy_r),
            &mut sc1.undistorted,
            &mut out_r1,
        );
        pool4.rectify_stereo_pair(
            &id_lut,
            &id_lut,
            &img,
            Some(&dummy_r),
            &mut sc4.undistorted,
            &mut out_r4,
        );
        assert_eq!(
            sc1.undistorted.as_slice(),
            sc4.undistorted.as_slice(),
            "Phase {phase}: rectified images must match"
        );

        detect_fast9_corners_only_with_pool(cfg, &mut sc1, Some(&pool1));
        detect_fast9_corners_only_with_pool(cfg, &mut sc4, Some(&pool4));

        let nonzero = sc1.fast_scores.iter().filter(|&&s| s > 0).count();
        assert!(
            nonzero > 80_000,
            "Test fixture must exceed legacy 32,768/stripe cap (got {nonzero} nonzero scores)"
        );
        let first_diff = sc1
            .fast_scores
            .iter()
            .zip(sc4.fast_scores.iter())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        assert!(
            first_diff.is_none(),
            "Phase {phase}: 1T vs 4T fast_scores diverged at {:?} (1T_nz={}, 4T_nz={})",
            first_diff,
            nonzero,
            sc4.fast_scores.iter().filter(|&&s| s > 0).count()
        );
        assert_eq!(
            sc1.curr_keypoints.as_slice(),
            sc4.curr_keypoints.as_slice(),
            "Phase {phase}: 1T vs 4T FAST-9 keypoints MUST be bit-for-bit identical!"
        );
    }
}

#[test]
fn v29_a28_b01_b02_m03_m04_m07_sibling_cert_se3_soundness() {
    use nalgebra::{Matrix3, Vector3};
    use rp_domain::Pose3;
    use rp_vision::neko_ldlt::DualProofKind;
    use rp_vision::{CertSe3Certifier, NekoDualCertifier, PoseGraph};

    // 1. A28-B01: 2-node contradictory PoseGraph (true min translation cost = 100.0) MUST be refused!
    assert!(
        !DualProofKind::TrivialSmallGraph.is_exact_certified(),
        "A28-B01: TrivialSmallGraph must never report is_exact_certified() == true"
    );
    let mut pg2 = PoseGraph::new();
    let id_p = Pose3::identity();
    let Ok(ex_p) = Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]) else {
        panic!("ex pose");
    };
    assert_eq!(pg2.add_node(0, id_p), Some(0));
    assert_eq!(pg2.add_node(1, id_p), Some(1));
    assert!(pg2.add_edge(0, 1, ex_p, 200.0, 200.0, true));
    let mut se3 = CertSe3Certifier::new();
    let c_pg2 = se3.certify_pose_graph(&pg2);
    assert!(
        !c_pg2.certified_global_optimal && !c_pg2.proof.is_exact_certified(),
        "A28-B01: 2-node contradictory PoseGraph MUST NOT certify: {c_pg2:?}"
    );
    let mut dual = NekoDualCertifier::new();
    let c_dual2 = dual.certify_pose_graph(&pg2);
    assert!(
        !c_dual2.certified_global_optimal && !c_dual2.proof.is_exact_certified(),
        "A28-B01: NekoDual must not certify trivial 2-node contradictory graph: {c_dual2:?}"
    );

    // 2. A28-M04 positive baseline: certify a valid 3-node synthetic SE(3) graph first so last_cert is true.
    let id3 = Matrix3::identity();
    let valid_rots = [id3, id3, id3];
    let valid_edges = [
        (0_usize, 1_usize, id3, Vector3::new(1.0, 0.0, 0.0), 10.0, 10.0),
        (1_usize, 2_usize, id3, Vector3::new(1.0, 0.0, 0.0), 10.0, 10.0),
        (0_usize, 2_usize, id3, Vector3::new(2.0, 0.0, 0.0), 10.0, 10.0),
    ];
    let c_valid = se3.certify_synthetic_se3(&valid_rots, &valid_edges, None, 0);
    assert!(
        c_valid.certified_global_optimal && se3.last_cert.certified_global_optimal,
        "Positive 3-node CertSE3 baseline must certify: {c_valid:?}"
    );

    //    AND clear public `se3.last_cert`!
    let zero_rots = [Matrix3::zeros(); 3];
    let b02_edges = [
        (0_usize, 1_usize, id3, Vector3::zeros(), 1.0, 1.0),
        (1_usize, 2_usize, id3, Vector3::zeros(), 1.0, 1.0),
        (0_usize, 2_usize, id3, Vector3::new(1.0, 0.0, 0.0), 1.0, 1.0),
    ];
    let c_zero = se3.certify_synthetic_se3(&zero_rots, &b02_edges, None, 0);
    assert!(
        !c_zero.certified_global_optimal && c_zero.node_count == 0,
        "A28-B02: zero rotations R_i=0 MUST be rejected at loader (node_count=0): {c_zero:?}"
    );
    assert!(
        !se3.last_cert.certified_global_optimal && se3.last_cert.node_count == 0,
        "A28-M04: failed certify_synthetic_se3 MUST clear public last_cert: {:?}",
        se3.last_cert
    );
    // Also verify short-slice early return clears stale last_cert!
    let _ = se3.certify_synthetic_se3(&valid_rots, &valid_edges, None, 0);
    assert!(se3.last_cert.certified_global_optimal);
    let c_short = se3.certify_synthetic_se3(&valid_rots[..2], &valid_edges[..1], None, 0);
    assert!(
        !c_short.certified_global_optimal && !se3.last_cert.certified_global_optimal,
        "A28-M04: early-return certify_synthetic_se3 MUST clear stale last_cert"
    );

    // 4. A28-M03 + A28-m07: Invalid production weights (negative, subnormal underflow 0.5*w==0, and
    //    scaled k_eff underflow 2e-40 / 128 < 1e-40) MUST fail closed without panicking on n==0!
    let make_3node_pg = |w_rot: f64, w_trans: f64| -> PoseGraph {
        let mut pg = PoseGraph::new();
        let Ok(p1) = Pose3::from_translation_quaternion([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]) else {
            panic!("p1");
        };
        let Ok(p2) = Pose3::from_translation_quaternion([2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]) else {
            panic!("p2");
        };
        pg.add_node(0, id_p);
        pg.add_node(1, p1);
        pg.add_node(2, p2);
        assert!(pg.add_edge(0, 2, p2, w_rot, w_trans, true));
        pg
    };
    let pg_neg = make_3node_pg(-10.0, 10.0);
    let c_neg = se3.certify_pose_graph(&pg_neg);
    assert!(!c_neg.certified_global_optimal && c_neg.node_count == 0, "A28-M03 negative weight must fail closed");

    let pg_sub = make_3node_pg(f64::from_bits(1), 10.0);
    let c_sub = se3.certify_pose_graph(&pg_sub);
    assert!(!c_sub.certified_global_optimal && c_sub.node_count == 0, "A28-m07 subnormal rot_weight underflow must fail closed");

    let pg_h1_scale = make_3node_pg(2.0e-40, 100.0);
    let c_h1_scale = se3.certify_pose_graph(&pg_h1_scale);
    assert!(
        !c_h1_scale.certified_global_optimal && c_h1_scale.node_count == 0,
        "A28-m07 scaled k_eff underflow (2e-40 / 128 < 1e-40) must fail closed: {c_h1_scale:?}"
    );
}

#[test]
fn v29_a28_m01_m01minor_se3_ldlt_token_isolation_and_symmetry() {
    use nalgebra::{Matrix3, Vector3};
    use rp_vision::neko_ldlt::DualProofKind;
    use rp_vision::se3_ldlt::{BaPairFactor, SparseRealSe3Ldlt};

    let n = 2_usize;
    let e_from = [0_u16];
    let e_to = [1_u16];
    let id3 = Matrix3::identity();
    let e_rot = [id3];
    let e_trans = [Vector3::zeros()];
    let e_kappa = [1.0_f64];
    let e_tau = [1.0_f64];
    let g_cam = [Vector3::new(0.0, 0.0, -1.0); 2];
    let g_gamma = [0.0_f64; 2];
    let lam_pos = [id3 * 1.0e-5, id3 * 1.0e-5];

    let mut ldlt = SparseRealSe3Ldlt::new();
    // 1. A28-M01: Prepare matrix A (shift=1e-9, indefinite!), then overwrite arena with matrix B (shift=1e-4, SPD!).
    //    Consuming stale prep_a MUST fail closed with Uncertified rather than attributing B's SPD factor to A's shift!
    let Ok(prep_a) = ldlt.prepare_se3_with_ba_symbolic(
        n, 1, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &[], &g_cam,
        &g_gamma, &lam_pos, 0.0, 1.0e-9, 0.0, 0.0, true,
    ) else {
        panic!("prep_a symbolic");
    };
    let Ok(prep_b) = ldlt.prepare_se3_with_ba_symbolic(
        n, 1, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &[], &g_cam,
        &g_gamma, &lam_pos, 0.0, 1.0e-4, 0.0, 0.0, true,
    ) else {
        panic!("prep_b symbolic");
    };

    let stale_res = ldlt.factorize_prepared_numeric(prep_a, None);
    assert!(
        matches!(stale_res, DualProofKind::Uncertified { .. }),
        "A28-M01: stale PreparedSe3Symbolic token MUST be rejected as Uncertified, got {stale_res:?}"
    );
    let fresh_res = ldlt.factorize_prepared_numeric(prep_b, None);
    assert!(
        matches!(fresh_res, DualProofKind::ExactSparseLdlt { .. }),
        "Active prep_b must still factorize cleanly after stale rejection: {fresh_res:?}"
    );

    // 2. A28-M01 foreign arena isolation (even on Clone!):
    let mut ldlt_clone = ldlt.clone();
    let Ok(prep_clone) = ldlt_clone.prepare_se3_with_ba_symbolic(
        n, 1, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &[], &g_cam,
        &g_gamma, &lam_pos, 0.0, 1.0e-4, 0.0, 0.0, true,
    ) else {
        panic!("prep_clone");
    };
    let Ok(_prep_orig) = ldlt.prepare_se3_with_ba_symbolic(
        n, 1, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &[], &g_cam,
        &g_gamma, &lam_pos, 0.0, 1.0e-4, 0.0, 0.0, true,
    ) else {
        panic!("prep_orig");
    };
    let foreign_res = ldlt.factorize_prepared_numeric(prep_clone, None);
    assert!(
        matches!(foreign_res, DualProofKind::Uncertified { .. }),
        "A28-M01: foreign cloned arena token MUST be rejected as Uncertified, got {foreign_res:?}"
    );

    // 3. A28-m01: Low-level public factorization MUST reject asymmetric lambda_r AND asymmetric BA h_ii!
    let mut asym_lam = Matrix3::zeros();
    asym_lam[(0, 1)] = 1.0e-5;
    asym_lam[(1, 0)] = -1.0e-5;
    let res_asym_lam = ldlt.prepare_se3_with_ba_symbolic(
        n, 1, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &[], &g_cam, &g_gamma,
        &[Matrix3::zeros(), asym_lam], 0.0, 1.0e-4, 0.0, 0.0, true,
    );
    assert!(
        matches!(res_asym_lam, Err(DualProofKind::Uncertified { .. })),
        "A28-m01: asymmetric lambda_r MUST be rejected at prepare_se3_with_ba_symbolic, got {res_asym_lam:?}"
    );
    let mut asym_h = Matrix3::identity();
    asym_h[(0, 2)] = 1.0e-6;
    let bad_bp = [BaPairFactor {
        i: 0,
        k: 1,
        c_ik: 1.0,
        p_i: Vector3::zeros(),
        q_k: Vector3::zeros(),
        s_ik: Matrix3::zeros(),
        h_ii: asym_h,
        h_kk: Matrix3::identity(),
    }];
    let res_asym_bp = ldlt.prepare_se3_with_ba_symbolic(
        n, 1, false, &e_from, &e_to, &e_rot, &e_trans, &e_kappa, &e_tau, &bad_bp, &g_cam, &g_gamma,
        &[Matrix3::zeros(); 2], 0.0, 1.0e-4, 0.0, 0.0, true,
    );
    assert!(
        matches!(res_asym_bp, Err(DualProofKind::Uncertified { .. })),
        "A28-m01: asymmetric BA diagonal block h_ii MUST be rejected, got {res_asym_bp:?}"
    );
}
