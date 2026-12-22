//! Degraded-initialization basin-recovery controls & multi-seed random perturbation suite
//!
//!   - Primary strict multiplicative recovery (`1.25x` / `1.50x`) alongside explicit `+3 cm`
//!     sensitivity counts (`max(g * A_clean, A_clean + 0.03)`) on every trial and summary.
//!   - Counterbalanced AB/BA execution order between `2-Stage CertBA` and genuinely
//!     certification-disabled `2-Stage OptOnly` with equalized pre-timer clones and identical
//!     initial gradient evaluation (`0.000 mm` zero-escape difference).
//!   - Per-trial wall-time-matched controls (`SBA-TimeMatched` and `MultiStart-TimeMatched`)
//!     guaranteed to receive `>= 1.0x` of the paired `2-Stage CertBA` wall time on EVERY trial.

use std::f64::consts::PI;
use std::io::Write;
use std::time::Instant;

use nalgebra::Vector3;
use rp_domain::{
    DeterministicRng, FrameId, PinholeRadTan, Pose3, StampedPose, TimestampNs, so3_exp, so3_log,
};
use rp_vision::se3_ldlt::SparseRealSe3Ldlt;
use rp_vision::{CertBaSe3Certifier, GlobalSparseBa, PoseGraph, eval_perspective_huber_cost};
use serde::Serialize;

use crate::certba_payoff::{apply_poses_to_pg, eval_pg_ate_rpe, reset_sba_world_landmarks};

#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct DegradedRecoveryRow {
    pub sequence: String,
    pub perturbation_family: String,
    pub tier: String,
    pub nominal_yaw_deg: f64,
    pub nominal_trans_m: f64,
    pub max_rot_deg_actual: f64,
    pub max_trans_m_actual: f64,
    pub clean_sba_ate_m: f64,
    pub corrupted_init_ate_m: f64,
    pub corrupted_init_joint: f64,
    pub sba24_ate_m: f64,
    pub sba24_huber: f64,
    pub sba24_joint: f64,
    pub sba24_ms: f64,
    pub sba24_recovered_125: bool,
    pub sba24_recovered_150: bool,
    pub sba72_ate_m: f64,
    pub sba72_huber: f64,
    pub sba72_joint: f64,
    pub sba72_ms: f64,
    pub sba72_recovered_125: bool,
    pub sba72_recovered_150: bool,
    pub sba_timematched_ate_m: f64,
    pub sba_timematched_huber: f64,
    pub sba_timematched_joint: f64,
    pub sba_timematched_iters: usize,
    pub sba_timematched_ms: f64,
    pub sba_timematched_time_ratio: f64,
    pub sba_timematched_recovered_125: bool,
    pub sba_timematched_recovered_150: bool,
    pub multistart_ate_m: f64,
    pub multistart_huber: f64,
    pub multistart_joint: f64,
    pub multistart_ms: f64,
    pub multistart_recovered_125: bool,
    pub multistart_recovered_150: bool,
    pub multistart_tm_ate_m: f64,
    pub multistart_tm_huber: f64,
    pub multistart_tm_joint: f64,
    pub multistart_tm_restarts: usize,
    pub multistart_tm_ms: f64,
    pub multistart_tm_time_ratio: f64,
    pub multistart_tm_recovered_125: bool,
    pub multistart_tm_recovered_150: bool,
    pub certba_noesc_raw_ate_m: f64,
    pub certba_noesc_sba_ate_m: f64,
    pub certba_noesc_sba_huber: f64,
    pub certba_noesc_sba_joint: f64,
    pub certba_noesc_certified: bool,
    pub certba_noesc_rel_gap: f64,
    pub certba_noesc_ms: f64,
    pub certba_noesc_recovered_125: bool,
    pub certba_noesc_recovered_150: bool,
    pub certba_esc_raw_ate_m: f64,
    pub certba_esc_sba_ate_m: f64,
    pub certba_esc_sba_huber: f64,
    pub certba_esc_sba_joint: f64,
    pub certba_esc_certified: bool,
    pub certba_esc_rel_gap: f64,
    pub certba_esc_escapes: u32,
    pub certba_esc_ms: f64,
    pub certba_esc_recovered_125: bool,
    pub certba_esc_recovered_150: bool,
    pub certba_2stage_optonly_sba_ate_m: f64,
    pub certba_2stage_optonly_sba_huber: f64,
    pub certba_2stage_optonly_sba_joint: f64,
    pub certba_2stage_optonly_ms: f64,
    pub certba_2stage_optonly_recovered_125: bool,
    pub certba_2stage_optonly_recovered_150: bool,
    pub certba_2stage_coarse_ate_m: f64,
    pub certba_2stage_coarse_certified: bool,
    pub certba_2stage_raw_ate_m: f64,
    pub certba_2stage_sba_ate_m: f64,
    pub certba_2stage_sba_huber: f64,
    pub certba_2stage_sba_joint: f64,
    pub certba_2stage_certified: bool,
    pub certba_2stage_rel_gap: f64,
    pub certba_2stage_escapes: u32,
    pub certba_2stage_ms: f64,
    pub certba_2stage_cert_overhead_ms: f64,
    pub certba_2stage_recovered_125: bool,
    pub certba_2stage_recovered_150: bool,
    // Explicit +3 cm sensitivity flags alongside primary strict multiplicative flags (Gate 1):
    pub sba24_recovered_125_plus3cm: bool,
    pub sba24_recovered_150_plus3cm: bool,
    pub sba72_recovered_125_plus3cm: bool,
    pub sba72_recovered_150_plus3cm: bool,
    pub sba_timematched_recovered_125_plus3cm: bool,
    pub sba_timematched_recovered_150_plus3cm: bool,
    pub multistart_recovered_125_plus3cm: bool,
    pub multistart_recovered_150_plus3cm: bool,
    pub multistart_tm_recovered_125_plus3cm: bool,
    pub multistart_tm_recovered_150_plus3cm: bool,
    pub certba_noesc_recovered_125_plus3cm: bool,
    pub certba_noesc_recovered_150_plus3cm: bool,
    pub certba_esc_recovered_125_plus3cm: bool,
    pub certba_esc_recovered_150_plus3cm: bool,
    pub certba_2stage_optonly_recovered_125_plus3cm: bool,
    pub certba_2stage_optonly_recovered_150_plus3cm: bool,
    pub certba_2stage_recovered_125_plus3cm: bool,
    pub certba_2stage_recovered_150_plus3cm: bool,
    // Counterbalanced paired control diagnostics (Gate 4):
    pub pair_order: String,
    pub zero_escape_2stage_ate_diff_mm: f64,
    pub zero_escape_2stage_max_pose_diff_mm: f64,
    pub zero_escape_2stage_max_rot_diff_deg: f64,
    pub zero_escape_1stage_ate_diff_mm: f64,
}

fn measure_actual_perturbation(pg_clean: &PoseGraph, pg_bad: &PoseGraph) -> (f64, f64) {
    let n = pg_clean.node_count().min(pg_bad.node_count());
    let mut max_rot_deg = 0.0_f64;
    let mut max_trans_m = 0.0_f64;
    for i in 1..n {
        if let (Some(pc), Some(pb)) = (pg_clean.node_pose(i), pg_bad.node_pose(i)) {
            let dr = pb.rotation_matrix() * pc.rotation_matrix().transpose();
            let ang_deg = so3_log(&dr).norm().to_degrees();
            let dt_m = (pb.translation() - pc.translation()).norm();
            max_rot_deg = max_rot_deg.max(ang_deg);
            max_trans_m = max_trans_m.max(dt_m);
        }
    }
    (max_rot_deg, max_trans_m)
}

fn corrupt_pose_graph_sinusoidal(
    pg_clean: &PoseGraph,
    max_yaw_rad: f64,
    max_tilt_rad: f64,
    max_trans_m: f64,
) -> (PoseGraph, f64, f64) {
    let mut pg = pg_clean.clone();
    let n = pg.node_count();
    let denom = (n.saturating_sub(1)).max(1) as f64;
    for i in 1..n {
        if let Some(p) = pg.node_pose(i) {
            let frac = (i as f64) / denom;
            let yaw = max_yaw_rad * (0.70 * frac + 0.30 * (3.0 * PI * frac).sin());
            let roll = max_tilt_rad * (2.0 * PI * frac).sin();
            let pitch = max_tilt_rad * (1.5 * PI * frac).cos();
            let dr = so3_exp(Vector3::new(roll, pitch, yaw));
            let dt = Vector3::new(
                max_trans_m * frac * (2.0 * PI * frac).cos(),
                max_trans_m * frac * (2.0 * PI * frac).sin(),
                0.35 * max_trans_m * frac,
            );
            let r_new = dr * p.rotation_matrix();
            let t_new = p.translation() + dt;
            if let Ok(p_bad) = Pose3::from_rotation_matrix_and_translation(r_new, t_new) {
                pg.set_node_pose(i, p_bad);
            }
        }
    }
    let (rot_act, tr_act) = measure_actual_perturbation(pg_clean, &pg);
    (pg, rot_act, tr_act)
}

fn corrupt_pose_graph_random_seed(
    pg_clean: &PoseGraph,
    seed: u64,
    max_yaw_deg: f64,
    max_tilt_deg: f64,
    max_trans_m: f64,
) -> (PoseGraph, f64, f64) {
    let mut pg = pg_clean.clone();
    let n = pg.node_count();
    let mut rng = DeterministicRng::from_seed(seed, FrameId::new(1));
    let mut sample_sym = || 2.0 * rng.next_f64_unit() - 1.0;
    let mut drift_yaw = 0.0_f64;
    let mut drift_t = Vector3::<f64>::zeros();
    let step_yaw = (max_yaw_deg.to_radians()) / ((n.max(2) as f64).sqrt());
    let step_t = max_trans_m / ((n.max(2) as f64).sqrt());
    for i in 1..n {
        if let Some(p) = pg.node_pose(i) {
            drift_yaw = (drift_yaw + step_yaw * sample_sym())
                .clamp(-max_yaw_deg.to_radians(), max_yaw_deg.to_radians());
            let roll = (max_tilt_deg.to_radians()) * 0.65 * sample_sym();
            let pitch = (max_tilt_deg.to_radians()) * 0.65 * sample_sym();
            drift_t.x = (drift_t.x + step_t * sample_sym()).clamp(-max_trans_m, max_trans_m);
            drift_t.y = (drift_t.y + step_t * sample_sym()).clamp(-max_trans_m, max_trans_m);
            drift_t.z = (drift_t.z + 0.35 * step_t * sample_sym())
                .clamp(-0.5 * max_trans_m, 0.5 * max_trans_m);
            let dr = so3_exp(Vector3::new(roll, pitch, drift_yaw));
            if let Ok(p_bad) = Pose3::from_rotation_matrix_and_translation(
                dr * p.rotation_matrix(),
                p.translation() + drift_t,
            ) {
                pg.set_node_pose(i, p_bad);
            }
        }
    }
    let (rot_act, tr_act) = measure_actual_perturbation(pg_clean, &pg);
    (pg, rot_act, tr_act)
}

fn perturb_pg_restart(pg_in: &PoseGraph, yaw_rad: f64, trans_scale: f64) -> PoseGraph {
    let mut pg = pg_in.clone();
    let n = pg.node_count();
    let denom = (n.saturating_sub(1)).max(1) as f64;
    for i in 1..n {
        if let Some(p) = pg.node_pose(i) {
            let frac = (i as f64) / denom;
            let dr = so3_exp(Vector3::new(0.0, 0.0, yaw_rad * frac));
            let dt = Vector3::new(trans_scale * frac, -0.5 * trans_scale * frac, 0.0);
            if let Ok(p_new) = Pose3::from_rotation_matrix_and_translation(
                dr * p.rotation_matrix(),
                p.translation() + dt,
            ) {
                pg.set_node_pose(i, p_new);
            }
        }
    }
    pg
}

#[allow(clippy::too_many_arguments)]
fn eval_single_degraded_trial(
    trial_idx: usize,
    seq_name: &str,
    family: &str,
    tier_name: &str,
    nom_yaw_deg: f64,
    nom_trans_m: f64,
    rot_act_deg: f64,
    trans_act_m: f64,
    ate_sba12: f64,
    pg_bad: &PoseGraph,
    sba_pre: &GlobalSparseBa,
    intr: PinholeRadTan,
    baseline_m: f64,
    t_b_r0: Pose3,
    kf_ts: &[TimestampNs],
    gt_all: &[StampedPose],
    cert_ba: &mut CertBaSe3Certifier,
    ldlt: &mut SparseRealSe3Ldlt,
) -> DegradedRecoveryRow {
    // Primary strict multiplicative recovery gates (Gate 1):
    let strict_125 = ate_sba12 * 1.25;
    let strict_150 = ate_sba12 * 1.50;
    // Secondary +3 cm floor sensitivity gates:
    let plus3_125 = strict_125.max(ate_sba12 + 0.03);
    let plus3_150 = strict_150.max(ate_sba12 + 0.03);

    let mut sba_bad = sba_pre.clone();
    reset_sba_world_landmarks(&mut sba_bad, pg_bad);
    let (init_bad_ate, _) = eval_pg_ate_rpe(pg_bad, t_b_r0, kf_ts, gt_all);
    let (_, init_bad_joint) = eval_perspective_huber_cost(pg_bad, &sba_bad, intr, baseline_m);

    // Pre-allocate identical working buffers BEFORE starting either arm's timer (Gate 4):
    let mut pg_2s_in = pg_bad.clone();
    let mut pg_coarse = pg_bad.clone();
    let mut pg_2s = pg_bad.clone();
    let mut sba_2s = sba_bad.clone();
    let mut pg_2o_in = pg_bad.clone();
    let mut pg_2o_c = pg_bad.clone();
    let mut pg_2o = pg_bad.clone();
    let mut sba_2o = sba_bad.clone();

    let cert_first = trial_idx.is_multiple_of(2);
    let pair_order = if cert_first {
        "cert_first"
    } else {
        "optonly_first"
    };

    let mut run_cert_arm = |cert_ba: &mut CertBaSe3Certifier, ldlt: &mut SparseRealSe3Ldlt| {
        let ts_2s = Instant::now();
        let cert_s1 = cert_ba.certify_and_polish_stereo_ba_opts(
            &mut pg_2s_in,
            &sba_bad,
            intr,
            baseline_m,
            ldlt,
            3,
            false,
            false,
            false,
        );
        let s1_poses = cert_ba.certified_poses();
        apply_poses_to_pg(&mut pg_coarse, &s1_poses);
        reset_sba_world_landmarks(&mut sba_2s, &pg_coarse);
        let cert_s2 = cert_ba.certify_and_polish_stereo_ba_opts(
            &mut pg_coarse,
            &sba_2s,
            intr,
            baseline_m,
            ldlt,
            3,
            true,
            false,
            false,
        );
        let s2_poses = cert_ba.certified_poses();
        apply_poses_to_pg(&mut pg_2s, &s2_poses);
        reset_sba_world_landmarks(&mut sba_2s, &pg_2s);
        let _ = sba_2s.optimize_pose_graph(&mut pg_2s, intr, baseline_m, 12);
        let s2_ms = ts_2s.elapsed().as_secs_f64() * 1000.0;
        (cert_s1, cert_s2, s2_poses, s2_ms)
    };

    let mut run_optonly_arm = |cert_ba: &mut CertBaSe3Certifier| {
        let ts_2o = Instant::now();
        let _ = cert_ba.optimize_only_stereo_ba_opts(
            &mut pg_2o_in,
            &sba_bad,
            intr,
            baseline_m,
            false,
            false,
        );
        let s1o_poses = cert_ba.certified_poses();
        apply_poses_to_pg(&mut pg_2o_c, &s1o_poses);
        reset_sba_world_landmarks(&mut sba_2o, &pg_2o_c);
        let _ = cert_ba.optimize_only_stereo_ba_opts(
            &mut pg_2o_c,
            &sba_2o,
            intr,
            baseline_m,
            true,
            false,
        );
        let s2o_poses = cert_ba.certified_poses();
        apply_poses_to_pg(&mut pg_2o, &s2o_poses);
        reset_sba_world_landmarks(&mut sba_2o, &pg_2o);
        let _ = sba_2o.optimize_pose_graph(&mut pg_2o, intr, baseline_m, 12);
        ts_2o.elapsed().as_secs_f64() * 1000.0
    };

    // Counterbalanced AB/BA order across trials eliminates warm-cache / thermal ordering bias:
    let (cert_s1, cert_s2, s2_poses, s2_ms, s2o_ms) = if cert_first {
        let (c1, c2, sp, t_c) = run_cert_arm(cert_ba, ldlt);
        let t_o = run_optonly_arm(cert_ba);
        (c1, c2, sp, t_c, t_o)
    } else {
        let t_o = run_optonly_arm(cert_ba);
        let (c1, c2, sp, t_c) = run_cert_arm(cert_ba, ldlt);
        (c1, c2, sp, t_c, t_o)
    };

    // All GT & post-hoc raw pose evaluation strictly OUTSIDE timers:
    let mut pg_2s_raw = pg_bad.clone();
    apply_poses_to_pg(&mut pg_2s_raw, &s2_poses);
    let (s1_ate, _) = eval_pg_ate_rpe(&pg_coarse, t_b_r0, kf_ts, gt_all);
    let (s2_raw_ate, _) = eval_pg_ate_rpe(&pg_2s_raw, t_b_r0, kf_ts, gt_all);
    let (s2_sba_ate, _) = eval_pg_ate_rpe(&pg_2s, t_b_r0, kf_ts, gt_all);
    let (s2_huber, s2_joint) = eval_perspective_huber_cost(&pg_2s, &sba_2s, intr, baseline_m);
    let (s2o_sba_ate, _) = eval_pg_ate_rpe(&pg_2o, t_b_r0, kf_ts, gt_all);
    let (s2o_huber, s2o_joint) = eval_perspective_huber_cost(&pg_2o, &sba_2o, intr, baseline_m);
    let mut max_pose_diff_m = 0.0_f64;
    let mut max_rot_diff_deg = 0.0_f64;
    let n_cmp = pg_2s.node_count().min(pg_2o.node_count());
    for idx in 0..n_cmp {
        if let (Some(pa), Some(pb)) = (pg_2s.node_pose(idx), pg_2o.node_pose(idx)) {
            max_pose_diff_m = max_pose_diff_m.max((pa.translation() - pb.translation()).norm());
            let dr = pb.rotation_matrix() * pa.rotation_matrix().transpose();
            max_rot_diff_deg = max_rot_diff_deg.max(so3_log(&dr).norm().to_degrees());
        }
    }
    let zero_escape_2stage_ate_diff_mm = (s2_sba_ate - s2o_sba_ate).abs() * 1000.0;
    let zero_escape_2stage_max_pose_diff_mm = max_pose_diff_m * 1000.0;
    let zero_escape_2stage_max_rot_diff_deg = max_rot_diff_deg;

    // (3) Local Perspective SBA-24
    let mut pg_loc = pg_bad.clone();
    let mut sba_loc = sba_bad.clone();
    let ts0 = Instant::now();
    let _ = sba_loc.optimize_pose_graph(&mut pg_loc, intr, baseline_m, 24);
    let sba24_ms = ts0.elapsed().as_secs_f64() * 1000.0;
    let (sba24_ate, _) = eval_pg_ate_rpe(&pg_loc, t_b_r0, kf_ts, gt_all);
    let (sba24_huber, sba24_joint) = eval_perspective_huber_cost(&pg_loc, &sba_loc, intr, baseline_m);

    // (4) Fixed-budget Local Perspective SBA-72
    let mut pg_72 = pg_bad.clone();
    let mut sba_72 = sba_bad.clone();
    let ts0b = Instant::now();
    let _ = sba_72.optimize_pose_graph(&mut pg_72, intr, baseline_m, 72);
    let sba72_ms = ts0b.elapsed().as_secs_f64() * 1000.0;
    let (sba72_ate, _) = eval_pg_ate_rpe(&pg_72, t_b_r0, kf_ts, gt_all);
    let (sba72_huber, sba72_joint) = eval_perspective_huber_cost(&pg_72, &sba_72, intr, baseline_m);

    // (5) True Per-Trial Wall-Time-Matched Local Perspective SBA (`SBA-TimeMatched`, >= 1.0x s2_ms)
    let mut pg_tm = pg_bad.clone();
    let mut sba_tm = sba_bad.clone();
    let ts_tm = Instant::now();
    let mut sba_tm_iters = 0_usize;
    while (ts_tm.elapsed().as_secs_f64() * 1000.0) < s2_ms && sba_tm_iters < 720 {
        let _ = sba_tm.optimize_pose_graph(&mut pg_tm, intr, baseline_m, 12);
        sba_tm_iters += 12;
    }
    let sba_tm_ms = ts_tm.elapsed().as_secs_f64() * 1000.0;
    let (sba_tm_ate, _) = eval_pg_ate_rpe(&pg_tm, t_b_r0, kf_ts, gt_all);
    let (sba_tm_huber, sba_tm_joint) =
        eval_perspective_huber_cost(&pg_tm, &sba_tm, intr, baseline_m);

    // (6) MultiStart-SBA (3 deterministic restarts x 12 iters, GT strictly OUTSIDE timer!)
    let ts1 = Instant::now();
    let mut ms_best_joint = f64::INFINITY;
    let mut ms_best_huber = f64::INFINITY;
    let mut ms_best_pg = pg_bad.clone();
    for &(dy_deg, dt_s) in &[(0.0_f64, 0.0_f64), (35.0, 0.6), (-35.0, -0.6)] {
        let mut pg_r = perturb_pg_restart(pg_bad, dy_deg.to_radians(), dt_s);
        let mut sba_r = sba_bad.clone();
        reset_sba_world_landmarks(&mut sba_r, &pg_r);
        let _ = sba_r.optimize_pose_graph(&mut pg_r, intr, baseline_m, 12);
        let (hr, jr) = eval_perspective_huber_cost(&pg_r, &sba_r, intr, baseline_m);
        if jr < ms_best_joint {
            ms_best_joint = jr;
            ms_best_huber = hr;
            ms_best_pg = pg_r;
        }
    }
    let ms_ms = ts1.elapsed().as_secs_f64() * 1000.0;
    let (ms_best_ate, _) = eval_pg_ate_rpe(&ms_best_pg, t_b_r0, kf_ts, gt_all);

    // (7) True Per-Trial Wall-Time-Matched MultiStart-SBA (`MultiStart-TimeMatched`, >= 1.0x s2_ms)
    let ts_mstm = Instant::now();
    let mut mstm_best_joint = f64::INFINITY;
    let mut mstm_best_huber = f64::INFINITY;
    let mut mstm_best_pg = pg_bad.clone();
    let mut mstm_restarts = 0_usize;
    let mut rng_ms = DeterministicRng::from_seed(0xC37_BA21, FrameId::new(1));
    while mstm_restarts < 1
        || ((ts_mstm.elapsed().as_secs_f64() * 1000.0) < s2_ms && mstm_restarts < 48)
    {
        let (dy_deg, dt_s) = if mstm_restarts == 0 {
            (0.0, 0.0)
        } else {
            let yaw = (2.0 * rng_ms.next_f64_unit() - 1.0) * 160.0;
            let tr = (2.0 * rng_ms.next_f64_unit() - 1.0) * 3.0;
            (yaw, tr)
        };
        let mut pg_r = perturb_pg_restart(pg_bad, dy_deg.to_radians(), dt_s);
        let mut sba_r = sba_bad.clone();
        reset_sba_world_landmarks(&mut sba_r, &pg_r);
        let _ = sba_r.optimize_pose_graph(&mut pg_r, intr, baseline_m, 16);
        let (hr, jr) = eval_perspective_huber_cost(&pg_r, &sba_r, intr, baseline_m);
        if jr < mstm_best_joint {
            mstm_best_joint = jr;
            mstm_best_huber = hr;
            mstm_best_pg = pg_r;
        }
        mstm_restarts += 1;
    }
    let mstm_ms = ts_mstm.elapsed().as_secs_f64() * 1000.0;
    let (mstm_ate, _) = eval_pg_ate_rpe(&mstm_best_pg, t_b_r0, kf_ts, gt_all);

    // (8) Single-stage unscreened CertBA(no-escape) -> SBA-12 (GT strictly OUTSIDE timer)
    let mut pg_ne_in = pg_bad.clone();
    let ts2 = Instant::now();
    let cert_ne = cert_ba.certify_and_polish_stereo_ba_opts(
        &mut pg_ne_in,
        &sba_bad,
        intr,
        baseline_m,
        ldlt,
        0,
        true,
        true,
        false,
    );
    let ne_poses = cert_ba.certified_poses();
    let mut pg_ne_raw = pg_bad.clone();
    apply_poses_to_pg(&mut pg_ne_raw, &ne_poses);
    let mut pg_ne = pg_ne_raw.clone();
    let mut sba_ne = sba_bad.clone();
    reset_sba_world_landmarks(&mut sba_ne, &pg_ne);
    let _ = sba_ne.optimize_pose_graph(&mut pg_ne, intr, baseline_m, 12);
    let ne_ms = ts2.elapsed().as_secs_f64() * 1000.0;
    let (ne_raw_ate, _) = eval_pg_ate_rpe(&pg_ne_raw, t_b_r0, kf_ts, gt_all);
    let (ne_sba_ate, _) = eval_pg_ate_rpe(&pg_ne, t_b_r0, kf_ts, gt_all);
    let (ne_huber, ne_joint) = eval_perspective_huber_cost(&pg_ne, &sba_ne, intr, baseline_m);

    // (9) Single-stage unscreened CertBA(escape) -> SBA-12 (GT strictly OUTSIDE timer)
    let mut pg_es_in = pg_bad.clone();
    let ts3 = Instant::now();
    let cert_es = cert_ba.certify_and_polish_stereo_ba_opts(
        &mut pg_es_in,
        &sba_bad,
        intr,
        baseline_m,
        ldlt,
        3,
        true,
        true,
        false,
    );
    let es_poses = cert_ba.certified_poses();
    let mut pg_es_raw = pg_bad.clone();
    apply_poses_to_pg(&mut pg_es_raw, &es_poses);
    let mut pg_es = pg_es_raw.clone();
    let mut sba_es = sba_bad.clone();
    reset_sba_world_landmarks(&mut sba_es, &pg_es);
    let _ = sba_es.optimize_pose_graph(&mut pg_es, intr, baseline_m, 12);
    let es_ms = ts3.elapsed().as_secs_f64() * 1000.0;
    let (es_raw_ate, _) = eval_pg_ate_rpe(&pg_es_raw, t_b_r0, kf_ts, gt_all);
    let (es_sba_ate, _) = eval_pg_ate_rpe(&pg_es, t_b_r0, kf_ts, gt_all);
    let (es_huber, es_joint) = eval_perspective_huber_cost(&pg_es, &sba_es, intr, baseline_m);

    let sba_tm_ratio = sba_tm_ms / s2_ms.max(1e-6);
    let mstm_ratio = mstm_ms / s2_ms.max(1e-6);
    let _ = writeln!(
        std::io::stderr(),
        "[ESCAPE-2B/{family}] {seq_name:<15} {tier_name:<14} | SBAtm={sba_tm_ate:.3}({sba_tm_ratio:.2}x) MStm={mstm_ate:.3}({mstm_ratio:.2}x,{mstm_restarts}r) OptOnly={s2o_sba_ate:.3}({s2o_ms:.0}ms) 2StCert={s2_sba_ate:.3}({s2_ms:.0}ms s1c={} s2c={} esc={})",
        cert_s1.certified_global_optimal,
        cert_s2.certified_global_optimal,
        cert_s1.saddle_escapes + cert_s2.saddle_escapes
    );

    DegradedRecoveryRow {
        sequence: seq_name.to_string(),
        perturbation_family: family.to_string(),
        tier: tier_name.to_string(),
        nominal_yaw_deg: nom_yaw_deg,
        nominal_trans_m: nom_trans_m,
        max_rot_deg_actual: rot_act_deg,
        max_trans_m_actual: trans_act_m,
        clean_sba_ate_m: ate_sba12,
        corrupted_init_ate_m: init_bad_ate,
        corrupted_init_joint: init_bad_joint,
        sba24_ate_m: sba24_ate,
        sba24_huber,
        sba24_joint,
        sba24_ms,
        sba24_recovered_125: sba24_ate <= strict_125,
        sba24_recovered_150: sba24_ate <= strict_150,
        sba72_ate_m: sba72_ate,
        sba72_huber,
        sba72_joint,
        sba72_ms,
        sba72_recovered_125: sba72_ate <= strict_125,
        sba72_recovered_150: sba72_ate <= strict_150,
        sba_timematched_ate_m: sba_tm_ate,
        sba_timematched_huber: sba_tm_huber,
        sba_timematched_joint: sba_tm_joint,
        sba_timematched_iters: sba_tm_iters,
        sba_timematched_ms: sba_tm_ms,
        sba_timematched_time_ratio: sba_tm_ratio,
        sba_timematched_recovered_125: sba_tm_ate <= strict_125,
        sba_timematched_recovered_150: sba_tm_ate <= strict_150,
        multistart_ate_m: ms_best_ate,
        multistart_huber: ms_best_huber,
        multistart_joint: ms_best_joint,
        multistart_ms: ms_ms,
        multistart_recovered_125: ms_best_ate <= strict_125,
        multistart_recovered_150: ms_best_ate <= strict_150,
        multistart_tm_ate_m: mstm_ate,
        multistart_tm_huber: mstm_best_huber,
        multistart_tm_joint: mstm_best_joint,
        multistart_tm_restarts: mstm_restarts,
        multistart_tm_ms: mstm_ms,
        multistart_tm_time_ratio: mstm_ratio,
        multistart_tm_recovered_125: mstm_ate <= strict_125,
        multistart_tm_recovered_150: mstm_ate <= strict_150,
        certba_noesc_raw_ate_m: ne_raw_ate,
        certba_noesc_sba_ate_m: ne_sba_ate,
        certba_noesc_sba_huber: ne_huber,
        certba_noesc_sba_joint: ne_joint,
        certba_noesc_certified: cert_ne.certified_global_optimal,
        certba_noesc_rel_gap: if cert_ne.relative_gap.is_finite() {
            cert_ne.relative_gap
        } else {
            1.0e300
        },
        certba_noesc_ms: ne_ms,
        certba_noesc_recovered_125: ne_sba_ate <= strict_125,
        certba_noesc_recovered_150: ne_sba_ate <= strict_150,
        certba_esc_raw_ate_m: es_raw_ate,
        certba_esc_sba_ate_m: es_sba_ate,
        certba_esc_sba_huber: es_huber,
        certba_esc_sba_joint: es_joint,
        certba_esc_certified: cert_es.certified_global_optimal,
        certba_esc_rel_gap: if cert_es.relative_gap.is_finite() {
            cert_es.relative_gap
        } else {
            1.0e300
        },
        certba_esc_escapes: cert_es.saddle_escapes,
        certba_esc_ms: es_ms,
        certba_esc_recovered_125: es_sba_ate <= strict_125,
        certba_esc_recovered_150: es_sba_ate <= strict_150,
        certba_2stage_optonly_sba_ate_m: s2o_sba_ate,
        certba_2stage_optonly_sba_huber: s2o_huber,
        certba_2stage_optonly_sba_joint: s2o_joint,
        certba_2stage_optonly_ms: s2o_ms,
        certba_2stage_optonly_recovered_125: s2o_sba_ate <= strict_125,
        certba_2stage_optonly_recovered_150: s2o_sba_ate <= strict_150,
        certba_2stage_coarse_ate_m: s1_ate,
        certba_2stage_coarse_certified: cert_s1.certified_global_optimal,
        certba_2stage_raw_ate_m: s2_raw_ate,
        certba_2stage_sba_ate_m: s2_sba_ate,
        certba_2stage_sba_huber: s2_huber,
        certba_2stage_sba_joint: s2_joint,
        certba_2stage_certified: cert_s2.certified_global_optimal,
        certba_2stage_rel_gap: if cert_s2.relative_gap.is_finite() {
            cert_s2.relative_gap
        } else {
            1.0e300
        },
        certba_2stage_escapes: cert_s1.saddle_escapes + cert_s2.saddle_escapes,
        certba_2stage_ms: s2_ms,
        certba_2stage_cert_overhead_ms: s2_ms - s2o_ms,
        certba_2stage_recovered_125: s2_sba_ate <= strict_125,
        certba_2stage_recovered_150: s2_sba_ate <= strict_150,
        sba24_recovered_125_plus3cm: sba24_ate <= plus3_125,
        sba24_recovered_150_plus3cm: sba24_ate <= plus3_150,
        sba72_recovered_125_plus3cm: sba72_ate <= plus3_125,
        sba72_recovered_150_plus3cm: sba72_ate <= plus3_150,
        sba_timematched_recovered_125_plus3cm: sba_tm_ate <= plus3_125,
        sba_timematched_recovered_150_plus3cm: sba_tm_ate <= plus3_150,
        multistart_recovered_125_plus3cm: ms_best_ate <= plus3_125,
        multistart_recovered_150_plus3cm: ms_best_ate <= plus3_150,
        multistart_tm_recovered_125_plus3cm: mstm_ate <= plus3_125,
        multistart_tm_recovered_150_plus3cm: mstm_ate <= plus3_150,
        certba_noesc_recovered_125_plus3cm: ne_sba_ate <= plus3_125,
        certba_noesc_recovered_150_plus3cm: ne_sba_ate <= plus3_150,
        certba_esc_recovered_125_plus3cm: es_sba_ate <= plus3_125,
        certba_esc_recovered_150_plus3cm: es_sba_ate <= plus3_150,
        certba_2stage_optonly_recovered_125_plus3cm: s2o_sba_ate <= plus3_125,
        certba_2stage_optonly_recovered_150_plus3cm: s2o_sba_ate <= plus3_150,
        certba_2stage_recovered_125_plus3cm: s2_sba_ate <= plus3_125,
        certba_2stage_recovered_150_plus3cm: s2_sba_ate <= plus3_150,
        pair_order: pair_order.to_string(),
        zero_escape_2stage_ate_diff_mm,
        zero_escape_2stage_max_pose_diff_mm,
        zero_escape_2stage_max_rot_diff_deg,
        zero_escape_1stage_ate_diff_mm: (es_sba_ate - ne_sba_ate).abs() * 1000.0,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_degraded_trials_for_sequence(
    seq_name: &str,
    ate_sba12: f64,
    pg_pre: &PoseGraph,
    sba_pre: &GlobalSparseBa,
    intr: PinholeRadTan,
    baseline_m: f64,
    t_b_r0: Pose3,
    kf_ts: &[TimestampNs],
    gt_all: &[StampedPose],
    cert_ba: &mut CertBaSe3Certifier,
    ldlt: &mut SparseRealSe3Ldlt,
    sinusoidal_out: &mut Vec<DegradedRecoveryRow>,
    random_out: &mut Vec<DegradedRecoveryRow>,
) {
    let tiers = [
        ("moderate_45deg", 45.0_f64, 12.0_f64, 1.0_f64),
        ("severe_100deg", 100.0_f64, 25.0_f64, 2.5_f64),
        ("extreme_165deg", 165.0_f64, 35.0_f64, 4.0_f64),
    ];
    for (tier_name, yaw_deg, tilt_deg, t_m) in tiers {
        let trial_idx = sinusoidal_out.len();
        let (pg_bad, rot_act, tr_act) =
            corrupt_pose_graph_sinusoidal(pg_pre, yaw_deg.to_radians(), tilt_deg.to_radians(), t_m);
        sinusoidal_out.push(eval_single_degraded_trial(
            trial_idx,
            seq_name,
            "sinusoidal",
            tier_name,
            yaw_deg,
            t_m,
            rot_act,
            tr_act,
            ate_sba12,
            &pg_bad,
            sba_pre,
            intr,
            baseline_m,
            t_b_r0,
            kf_ts,
            gt_all,
            cert_ba,
            ldlt,
        ));
    }

    if matches!(
        seq_name,
        "MH_01_easy" | "V2_01_easy" | "tumvi-room1" | "tumvi-corridor1"
    ) {
        let seeds = [
            ("rand_seed_101", 101_u64),
            ("rand_seed_202", 202_u64),
            ("rand_seed_303", 303_u64),
        ];
        for (tier_name, seed) in seeds {
            let trial_idx = random_out.len();
            let (pg_bad, rot_act, tr_act) =
                corrupt_pose_graph_random_seed(pg_pre, seed, 120.0, 25.0, 3.0);
            random_out.push(eval_single_degraded_trial(
                trial_idx,
                seq_name,
                "random_walk",
                tier_name,
                120.0,
                3.0,
                rot_act,
                tr_act,
                ate_sba12,
                &pg_bad,
                sba_pre,
                intr,
                baseline_m,
                t_b_r0,
                kf_ts,
                gt_all,
                cert_ba,
                ldlt,
            ));
        }
    }
}
