use nalgebra::{Matrix3, Vector3};
use rp_domain::{Pose3, StampedPose};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EvalError {
    #[error("insufficient matched poses: need at least {min}, got {actual}")]
    InsufficientPoses { min: usize, actual: usize },
    #[error("degenerate point set for Umeyama alignment: {0}")]
    DegenerateAlignment(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UmeyamaAlignment {
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AteMetrics {
    pub rmse_m: f64,
    pub mean_m: f64,
    pub median_m: f64,
    pub min_m: f64,
    pub max_m: f64,
    pub std_m: f64,
    pub matched_poses: usize,
    pub scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RpeMetrics {
    pub trans_rmse_m: f64,
    pub trans_mean_m: f64,
    pub rot_rmse_deg: f64,
    pub rot_mean_deg: f64,
    pub pair_count: usize,
    pub delta_frames: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistanceDriftMetrics {
    pub segment_length_m: f64,
    pub trans_rmse_m: f64,
    pub trans_err_pct: f64,
    pub rot_deg_per_m: f64,
    pub segment_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrlbCalibrationMetrics {
    pub frame_spearman_rho: f64,
    pub mean_nees_3dof: f64,
    pub chi2_95_coverage_pct: f64,
    pub sample_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EllipsoidEvalMetrics {
    /// Percentage of consecutive non-gap frames whose 1-step relative translation error satisfies
    /// exact 3D world-frame `e_1step^T P_t^{-1} e_1step <= 1.0` (1-step RPE set-membership).
    pub direct_inclusion_pct: f64,
    /// Mean 3D ellipsoidal quadratic form `e_1step^T P_t^{-1} e_1step` (`<= 1.0` when inside set).
    pub mean_quad_form: f64,
    /// Mean 3-DoF ellipsoidal NEES (`chi2_3_95 * e^T (2 P_t)^{-1} e`, ideal Gaussian `3.0`).
    pub mean_ellipsoid_nees_3dof: f64,
    /// Mean sorted 3D ellipsoid semiaxes `[a_min, a_mid, a_max]` in millimeters.
    pub mean_semiaxes_mm: [f64; 3],
    /// Mean 3D ellipsoid volume `(4/3) * pi * a_min * a_mid * a_max` in cubic centimeters.
    pub mean_volume_cm3: f64,
    pub sample_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryReport {
    pub ate_se3: AteMetrics,
    pub ate_sim3: AteMetrics,
    pub rpe: RpeMetrics,
    pub rpe_1s: Option<RpeMetrics>,
    pub drift_5m: Option<DistanceDriftMetrics>,
    pub drift_10m: Option<DistanceDriftMetrics>,
    pub path_length_m: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlignedTrajectories {
    pub est_aligned_m: Vec<[f64; 3]>,
    pub gt_positions_m: Vec<[f64; 3]>,
    pub per_frame_ate_m: Vec<f64>,
    pub timestamps_ns: Vec<u64>,
    pub scale: f64,
    pub alignment: UmeyamaAlignment,
}

#[must_use]
pub fn associate_by_timestamp(
    estimated: &[StampedPose],
    ground_truth: &[StampedPose],
    max_diff_ns: u64,
) -> Vec<(StampedPose, StampedPose)> {
    let mut matched = Vec::with_capacity(estimated.len());
    if ground_truth.is_empty() {
        return matched;
    }

    let mut gt_cursor = 0_usize;
    for &est in estimated {
        while gt_cursor + 1 < ground_truth.len()
            && ground_truth[gt_cursor + 1].timestamp.raw() <= est.timestamp.raw()
        {
            gt_cursor += 1;
        }
        let mut best_idx = gt_cursor;
        let mut best_diff = est
            .timestamp
            .raw()
            .abs_diff(ground_truth[gt_cursor].timestamp.raw());
        if gt_cursor + 1 < ground_truth.len() {
            let next_diff = est
                .timestamp
                .raw()
                .abs_diff(ground_truth[gt_cursor + 1].timestamp.raw());
            if next_diff < best_diff {
                best_diff = next_diff;
                best_idx = gt_cursor + 1;
            }
        }
        if best_diff <= max_diff_ns {
            matched.push((est, ground_truth[best_idx]));
        }
    }
    matched
}

pub fn align_umeyama(
    src_positions: &[Vector3<f64>],
    dst_positions: &[Vector3<f64>],
    estimate_scale: bool,
) -> Result<(Matrix3<f64>, Vector3<f64>, f64), EvalError> {
    let n = src_positions.len().min(dst_positions.len());
    if n < 3 {
        return Err(EvalError::InsufficientPoses { min: 3, actual: n });
    }

    let inv_n = 1.0 / (n as f64);
    let mut mean_src = Vector3::<f64>::zeros();
    let mut mean_dst = Vector3::<f64>::zeros();
    for i in 0..n {
        mean_src += src_positions[i];
        mean_dst += dst_positions[i];
    }
    mean_src *= inv_n;
    mean_dst *= inv_n;

    let mut sigma = Matrix3::<f64>::zeros();
    let mut var_src = 0.0_f64;
    for i in 0..n {
        let ds = src_positions[i] - mean_src;
        let dd = dst_positions[i] - mean_dst;
        var_src += ds.norm_squared();
        sigma += dd * ds.transpose();
    }
    var_src *= inv_n;
    sigma *= inv_n;

    let svd = sigma.svd(true, true);
    let u = svd.u.ok_or(EvalError::DegenerateAlignment(
        "missing left singular vectors",
    ))?;
    let v_t = svd.v_t.ok_or(EvalError::DegenerateAlignment(
        "missing right singular vectors",
    ))?;

    let mut d = Matrix3::<f64>::identity();
    if (u * v_t).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }

    let rot = u * d * v_t;
    let scale = if estimate_scale {
        if var_src < 1e-12 {
            1.0
        } else {
            let trace_sd = svd.singular_values[0] * d[(0, 0)]
                + svd.singular_values[1] * d[(1, 1)]
                + svd.singular_values[2] * d[(2, 2)];
            (trace_sd / var_src).max(1e-6)
        }
    } else {
        1.0
    };

    let trans = mean_dst - scale * (rot * mean_src);
    Ok((rot, trans, scale))
}

pub fn compute_aligned_trajectories(
    pairs: &[(StampedPose, StampedPose)],
    estimate_scale: bool,
) -> Result<AlignedTrajectories, EvalError> {
    if pairs.len() < 3 {
        return Err(EvalError::InsufficientPoses {
            min: 3,
            actual: pairs.len(),
        });
    }
    let src: Vec<Vector3<f64>> = pairs.iter().map(|(e, _)| e.pose.translation()).collect();
    let dst: Vec<Vector3<f64>> = pairs.iter().map(|(_, g)| g.pose.translation()).collect();
    let (rot, trans, scale) = align_umeyama(&src, &dst, estimate_scale)?;

    let mut est_aligned_m = Vec::with_capacity(pairs.len());
    let mut gt_positions_m = Vec::with_capacity(pairs.len());
    let mut per_frame_ate_m = Vec::with_capacity(pairs.len());
    let mut timestamps_ns = Vec::with_capacity(pairs.len());

    for i in 0..pairs.len() {
        let aligned = scale * (rot * src[i]) + trans;
        let err = (aligned - dst[i]).norm();
        est_aligned_m.push([aligned.x, aligned.y, aligned.z]);
        gt_positions_m.push([dst[i].x, dst[i].y, dst[i].z]);
        per_frame_ate_m.push(err);
        timestamps_ns.push(pairs[i].0.timestamp.raw());
    }

    let alignment = UmeyamaAlignment {
        rotation: [
            [rot[(0, 0)], rot[(0, 1)], rot[(0, 2)]],
            [rot[(1, 0)], rot[(1, 1)], rot[(1, 2)]],
            [rot[(2, 0)], rot[(2, 1)], rot[(2, 2)]],
        ],
        translation: [trans.x, trans.y, trans.z],
        scale,
    };

    Ok(AlignedTrajectories {
        est_aligned_m,
        gt_positions_m,
        per_frame_ate_m,
        timestamps_ns,
        scale,
        alignment,
    })
}

pub fn evaluate_ate(
    pairs: &[(StampedPose, StampedPose)],
    estimate_scale: bool,
) -> Result<AteMetrics, EvalError> {
    let aligned = compute_aligned_trajectories(pairs, estimate_scale)?;
    let mut errors = aligned.per_frame_ate_m;
    let sum: f64 = errors.iter().sum();
    let sq_sum: f64 = errors.iter().map(|e| e * e).sum();

    errors.sort_unstable_by(f64::total_cmp);
    let n = errors.len() as f64;
    let mean_m = sum / n;
    let rmse_m = (sq_sum / n).sqrt();
    let median_m = errors[errors.len() / 2];
    let min_m = errors[0];
    let max_m = errors[errors.len() - 1];
    let var = errors
        .iter()
        .map(|e| {
            let d = e - mean_m;
            d * d
        })
        .sum::<f64>()
        / n;

    Ok(AteMetrics {
        rmse_m,
        mean_m,
        median_m,
        min_m,
        max_m,
        std_m: var.sqrt(),
        matched_poses: errors.len(),
        scale: aligned.scale,
    })
}

pub fn evaluate_rpe(
    pairs: &[(StampedPose, StampedPose)],
    delta_frames: usize,
) -> Result<RpeMetrics, EvalError> {
    let step = delta_frames.max(1);
    if pairs.len() <= step {
        return Err(EvalError::InsufficientPoses {
            min: step + 1,
            actual: pairs.len(),
        });
    }

    let mut trans_sq_sum = 0.0_f64;
    let mut trans_sum = 0.0_f64;
    let mut rot_sq_sum = 0.0_f64;
    let mut rot_sum = 0.0_f64;
    let mut count = 0_usize;

    let max_dt_ns = (step as u64)
        .saturating_mul(200_000_000)
        .saturating_add(500_000_000);
    for i in 0..(pairs.len() - step) {
        let (e_i, g_i) = pairs[i];
        let (e_j, g_j) = pairs[i + step];
        // Never bridge across multi-second ground-truth blackout gaps (e.g. TUM-VI corridors)
        if g_j.timestamp.raw().saturating_sub(g_i.timestamp.raw()) > max_dt_ns {
            continue;
        }

        let rel_est = e_i.pose.relative_to(&e_j.pose);
        let rel_gt = g_i.pose.relative_to(&g_j.pose);
        let err_pose = rel_gt.inverse().compose(&rel_est);

        let t_err = err_pose.translation().norm();
        let r_err_deg = err_pose.rotation_error_rad(&Pose3::identity()).to_degrees();

        trans_sum += t_err;
        trans_sq_sum += t_err * t_err;
        rot_sum += r_err_deg;
        rot_sq_sum += r_err_deg * r_err_deg;
        count += 1;
    }

    if count == 0 {
        return Err(EvalError::InsufficientPoses { min: 1, actual: 0 });
    }
    let n = count as f64;
    Ok(RpeMetrics {
        trans_rmse_m: (trans_sq_sum / n).sqrt(),
        trans_mean_m: trans_sum / n,
        rot_rmse_deg: (rot_sq_sum / n).sqrt(),
        rot_mean_deg: rot_sum / n,
        pair_count: count,
        delta_frames: step,
    })
}

#[must_use]
pub fn compute_gt_path_length_m(pairs: &[(StampedPose, StampedPose)]) -> f64 {
    let mut dist = 0.0_f64;
    for w in pairs.windows(2) {
        dist += (w[1].1.pose.translation() - w[0].1.pose.translation()).norm();
    }
    dist
}

#[must_use]
pub fn evaluate_distance_drift(
    pairs: &[(StampedPose, StampedPose)],
    segment_length_m: f64,
) -> Option<DistanceDriftMetrics> {
    if pairs.len() < 4 || segment_length_m <= 0.1 {
        return None;
    }
    let mut cum_s = Vec::with_capacity(pairs.len());
    let mut seg_id = Vec::with_capacity(pairs.len());
    cum_s.push(0.0_f64);
    seg_id.push(0_usize);
    let mut cur_seg = 0_usize;
    for i in 1..pairs.len() {
        let dt_ns = pairs[i]
            .1
            .timestamp
            .raw()
            .saturating_sub(pairs[i - 1].1.timestamp.raw());
        if dt_ns > 2_000_000_000 {
            cur_seg += 1;
            cum_s.push(0.0);
        } else {
            let ds = (pairs[i].1.pose.translation() - pairs[i - 1].1.pose.translation()).norm();
            cum_s.push(cum_s[i - 1] + ds);
        }
        seg_id.push(cur_seg);
    }

    let mut trans_sq_sum = 0.0_f64;
    let mut pct_sum = 0.0_f64;
    let mut rot_per_m_sum = 0.0_f64;
    let mut count = 0_usize;

    let mut j = 1_usize;
    let stride = if pairs.len() > 600 { 4 } else { 1 };
    for i in (0..pairs.len()).step_by(stride) {
        if j <= i {
            j = i + 1;
        }
        let target_s = cum_s[i] + segment_length_m;
        while j < pairs.len() && seg_id[j] == seg_id[i] && cum_s[j] < target_s {
            j += 1;
        }
        if j >= pairs.len() || seg_id[j] != seg_id[i] {
            continue;
        }
        let seg_dist = (cum_s[j] - cum_s[i]).max(segment_length_m);
        let rel_est = pairs[i].0.pose.relative_to(&pairs[j].0.pose);
        let rel_gt = pairs[i].1.pose.relative_to(&pairs[j].1.pose);
        let err_pose = rel_gt.inverse().compose(&rel_est);

        let t_err = err_pose.translation().norm();
        let r_err_deg = err_pose.rotation_error_rad(&Pose3::identity()).to_degrees();
        trans_sq_sum += t_err * t_err;
        pct_sum += 100.0 * t_err / seg_dist;
        rot_per_m_sum += r_err_deg / seg_dist;
        count += 1;
    }

    if count == 0 {
        return None;
    }
    let n = count as f64;
    Some(DistanceDriftMetrics {
        segment_length_m,
        trans_rmse_m: (trans_sq_sum / n).sqrt(),
        trans_err_pct: pct_sum / n,
        rot_deg_per_m: rot_per_m_sum / n,
        segment_count: count,
    })
}

pub fn evaluate_trajectory(
    pairs: &[(StampedPose, StampedPose)],
    rpe_delta_frames: usize,
) -> Result<TrajectoryReport, EvalError> {
    let rpe_1s = if pairs.len() > 21 {
        evaluate_rpe(pairs, 20).ok()
    } else {
        None
    };
    Ok(TrajectoryReport {
        ate_se3: evaluate_ate(pairs, false)?,
        ate_sim3: evaluate_ate(pairs, true)?,
        rpe: evaluate_rpe(pairs, rpe_delta_frames)?,
        rpe_1s,
        drift_5m: evaluate_distance_drift(pairs, 5.0),
        drift_10m: evaluate_distance_drift(pairs, 10.0),
        path_length_m: compute_gt_path_length_m(pairs),
    })
}

/// Evaluates frame-level statistical calibration of the real-time Fisher CRLB certificate
/// against ground-truth 1-frame translational RPE (`rpe_1f`), computing exact average-rank
/// Spearman correlation, 3-DoF NEES, and empirical 95% Chi-Squared (`chi2_3(0.95) = 7.8147`) coverage.
#[must_use]
pub fn evaluate_crlb_calibration(
    pairs: &[(StampedPose, StampedPose)],
    frame_crlb_by_ts: &[(u64, f64)],
) -> Option<CrlbCalibrationMetrics> {
    const CHI2_3_95: f64 = 7.814_727_903_251_179;
    if pairs.len() < 10 || frame_crlb_by_ts.is_empty() {
        return None;
    }
    let mut xs = Vec::with_capacity(pairs.len());
    let mut ys = Vec::with_capacity(pairs.len());
    let mut nees_sum = 0.0_f64;
    let mut covered = 0_usize;
    let mut cursor = 0_usize;

    for i in 1..pairs.len() {
        let (e_prev, g_prev) = pairs[i - 1];
        let (e_curr, g_curr) = pairs[i];
        let dt_ns = g_curr
            .timestamp
            .raw()
            .saturating_sub(g_prev.timestamp.raw());
        if dt_ns == 0 || dt_ns > 150_000_000 {
            continue;
        }
        let target_ts = e_curr.timestamp.raw();
        while cursor + 1 < frame_crlb_by_ts.len() && frame_crlb_by_ts[cursor].0 < target_ts {
            cursor += 1;
        }
        if frame_crlb_by_ts[cursor].0 != target_ts {
            continue;
        }
        let crlb_m = frame_crlb_by_ts[cursor].1;
        if !crlb_m.is_finite() || crlb_m <= 0.0 {
            continue;
        }
        let rel_est = e_prev.pose.relative_to(&e_curr.pose);
        let rel_gt = g_prev.pose.relative_to(&g_curr.pose);
        let rpe_m = rel_gt.inverse().compose(&rel_est).translation().norm();

        let sigma_step = std::f64::consts::SQRT_2 * crlb_m.max(2.0e-3);
        let nees = (rpe_m * rpe_m) / (sigma_step * sigma_step);
        nees_sum += nees;
        if nees <= CHI2_3_95 {
            covered += 1;
        }
        xs.push(crlb_m);
        ys.push(rpe_m);
    }

    let n = xs.len();
    if n < 10 {
        return None;
    }
    let rx = average_ranks(&xs);
    let ry = average_ranks(&ys);
    let mean_r = 0.5 * ((n - 1) as f64);
    let mut cov = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    for i in 0..n {
        let dx = rx[i] - mean_r;
        let dy = ry[i] - mean_r;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let rho = if vx > 1e-12 && vy > 1e-12 {
        (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    Some(CrlbCalibrationMetrics {
        frame_spearman_rho: rho,
        mean_nees_3dof: nees_sum / (n as f64),
        chi2_95_coverage_pct: 100.0 * (covered as f64) / (n as f64),
        sample_count: n,
    })
}

/// Evaluates exact 3D world-frame Schweppe ellipsoidal set inclusion `e_w^T P_t^{-1} e_w <= 1.0`
/// directly on consecutive 1-frame translation errors (skipping multi-second mocap gaps).
#[must_use]
pub fn evaluate_ellipsoid_inclusion(
    pairs: &[(StampedPose, StampedPose)],
    frame_info_w_by_ts: &[(u64, [[f64; 3]; 3])],
) -> Option<EllipsoidEvalMetrics> {
    const CHI2_3_95: f64 = 7.814_727_903_251_179;
    if pairs.len() < 10 || frame_info_w_by_ts.is_empty() {
        return None;
    }
    let mut direct_in = 0_usize;
    let mut quad_sum = 0.0_f64;
    let mut nees_sum = 0.0_f64;
    let mut axes_sum_mm = [0.0_f64; 3];
    let mut vol_sum_cm3 = 0.0_f64;
    let mut n = 0_usize;
    let mut cursor = 0_usize;

    for i in 1..pairs.len() {
        let (e_prev, g_prev) = pairs[i - 1];
        let (e_curr, g_curr) = pairs[i];
        let dt_ns = g_curr
            .timestamp
            .raw()
            .saturating_sub(g_prev.timestamp.raw());
        if dt_ns == 0 || dt_ns > 150_000_000 {
            continue;
        }
        let target_ts = e_curr.timestamp.raw();
        while cursor + 1 < frame_info_w_by_ts.len() && frame_info_w_by_ts[cursor].0 < target_ts {
            cursor += 1;
        }
        if frame_info_w_by_ts[cursor].0 != target_ts {
            continue;
        }
        let im = frame_info_w_by_ts[cursor].1;
        let info_w = Matrix3::new(
            im[0][0], im[0][1], im[0][2], im[1][0], im[1][1], im[1][2], im[2][0], im[2][1],
            im[2][2],
        );
        let rel_est = e_prev.pose.relative_to(&e_curr.pose);
        let rel_gt = g_prev.pose.relative_to(&g_curr.pose);
        let e_local = rel_gt.inverse().compose(&rel_est).translation();
        let e_world = e_prev.pose.rotation_matrix() * e_local;
        let q = e_world.dot(&(info_w * e_world));
        if !q.is_finite() {
            continue;
        }
        if q <= 1.0 {
            direct_in += 1;
        }
        let sym = 0.5 * (info_w + info_w.transpose());
        let eig = sym.symmetric_eigenvalues();
        let mut lams = [eig.x.max(1e-6), eig.y.max(1e-6), eig.z.max(1e-6)];
        lams.sort_by(|a, b| b.total_cmp(a));
        let a_m = [
            1.0 / lams[0].sqrt(),
            1.0 / lams[1].sqrt(),
            1.0 / lams[2].sqrt(),
        ];
        for k in 0..3 {
            axes_sum_mm[k] += a_m[k] * 1000.0;
        }
        vol_sum_cm3 += (4.0 / 3.0) * std::f64::consts::PI * a_m[0] * a_m[1] * a_m[2] * 1.0e6;
        quad_sum += q;
        nees_sum += 0.5 * CHI2_3_95 * q;
        n += 1;
    }
    if n < 10 {
        return None;
    }
    let nf = n as f64;
    Some(EllipsoidEvalMetrics {
        direct_inclusion_pct: 100.0 * (direct_in as f64) / nf,
        mean_quad_form: quad_sum / nf,
        mean_ellipsoid_nees_3dof: nees_sum / nf,
        mean_semiaxes_mm: [
            axes_sum_mm[0] / nf,
            axes_sum_mm[1] / nf,
            axes_sum_mm[2] / nf,
        ],
        mean_volume_cm3: vol_sum_cm3 / nf,
        sample_count: n,
    })
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]).then(a.cmp(&b)));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0_usize;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]].total_cmp(&vals[order[i]]).is_eq() {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j - 1) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use nalgebra::Rotation3;
    use rp_domain::{FrameId, TimestampNs};

    use super::*;

    #[test]
    fn umeyama_recovers_exact_rigid_and_scaled_alignment() {
        let rot_gt = Rotation3::from_euler_angles(0.25, -0.4, 0.7);
        let t_gt = Vector3::new(1.5, -2.0, 0.8);
        let s_gt = 2.5_f64;

        let mut pairs = Vec::new();
        for i in 0..30_usize {
            let theta = (i as f64) * 0.2;
            let p_est = Vector3::new(theta.cos(), theta.sin(), (i as f64) * 0.1);
            let p_gt = s_gt * (*rot_gt.matrix() * p_est) + t_gt;

            let est_pose = Pose3::from_rotation_matrix_and_translation(Matrix3::identity(), p_est)
                .ok()
                .unwrap_or_else(Pose3::identity);
            let gt_pose = Pose3::from_rotation_matrix_and_translation(*rot_gt.matrix(), p_gt)
                .ok()
                .unwrap_or_else(Pose3::identity);

            let ts = TimestampNs::new((i as u64) * 50_000_000);
            let fid = FrameId::new(i as u64);
            pairs.push((
                StampedPose {
                    timestamp: ts,
                    frame_id: fid,
                    pose: est_pose,
                },
                StampedPose {
                    timestamp: ts,
                    frame_id: fid,
                    pose: gt_pose,
                },
            ));
        }

        let ate_sim3 = evaluate_ate(&pairs, true).ok();
        assert!(ate_sim3.is_some());
        if let Some(m) = ate_sim3 {
            assert!(m.rmse_m < 1e-10, "expected 0 ATE, got {}", m.rmse_m);
            assert!((m.scale - s_gt).abs() < 1e-10);
        }

        let drift = evaluate_distance_drift(&pairs, 5.0);
        assert!(drift.is_some());
        assert!(compute_gt_path_length_m(&pairs) > 10.0);
    }

    #[test]
    fn rpe_skips_mocap_blackout_gaps_and_crlb_calibration_is_exact() {
        let mut pairs = Vec::new();
        let mut crlbs = Vec::new();
        let mut est_x = 0.0_f64;
        for i in 0..24_usize {
            let ts_ns = if i < 12 {
                (i as u64) * 50_000_000
            } else {
                // 200-second mocap blackout gap between index 11 and 12
                200_000_000_000 + ((i - 12) as u64) * 50_000_000
            };
            let gt_x = (i as f64) * 0.05 + if i >= 12 { 10.0 } else { 0.0 };
            let step_err = 0.001 * ((i % 12) as f64 + 1.0);
            if i == 12 {
                est_x = gt_x + 2.0; // 2m jump across 200s blackout
            } else {
                est_x += 0.05 + step_err;
            }
            let est_p = Pose3::from_rotation_matrix_and_translation(
                Matrix3::identity(),
                Vector3::new(est_x, 0.0, 0.0),
            )
            .ok()
            .unwrap_or_else(Pose3::identity);
            let gt_p = Pose3::from_rotation_matrix_and_translation(
                Matrix3::identity(),
                Vector3::new(gt_x, 0.0, 0.0),
            )
            .ok()
            .unwrap_or_else(Pose3::identity);
            let ts = TimestampNs::new(ts_ns);
            let fid = FrameId::new(i as u64);
            pairs.push((
                StampedPose {
                    timestamp: ts,
                    frame_id: fid,
                    pose: est_p,
                },
                StampedPose {
                    timestamp: ts,
                    frame_id: fid,
                    pose: gt_p,
                },
            ));
            crlbs.push((ts_ns, step_err));
        }

        let rpe = evaluate_rpe(&pairs, 1).ok();
        assert!(rpe.is_some());
        if let Some(m) = rpe {
            assert_eq!(m.pair_count, 22);
            assert!(
                m.trans_rmse_m < 0.02,
                "blackout gap leaked into RPE: {}",
                m.trans_rmse_m
            );
        }

        let cal = evaluate_crlb_calibration(&pairs, &crlbs);
        assert!(cal.is_some());
        if let Some(c) = cal {
            assert_eq!(c.sample_count, 22);
            assert!(
                c.frame_spearman_rho > 0.99,
                "expected exact monotone Spearman ~1.0, got {}",
                c.frame_spearman_rho
            );
            assert!(
                c.chi2_95_coverage_pct >= 99.0,
                "expected 100% chi2_3(0.95) coverage, got {}",
                c.chi2_95_coverage_pct
            );
        }
    }
}
