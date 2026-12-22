use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, se3_exp};

pub const LOCAL_BA_MAX_KFS: usize = 10;
pub const LOCAL_BA_MAX_FREE: usize = LOCAL_BA_MAX_KFS - 1;
pub const LOCAL_BA_MAX_DIM: usize = LOCAL_BA_MAX_FREE * 6;
pub const MAX_MAP_LANDMARKS: usize = 768;

#[derive(Debug, Clone, Copy, Default)]
pub struct KfObservation {
    pub kf_id: u64,
    pub u_left: f64,
    pub v_left: f64,
    pub u_right: f64,
    pub has_stereo: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct KeyframeEntry {
    pub kf_id: u64,
    pub t_cw: Pose3,
    pub valid: bool,
}

impl Default for KeyframeEntry {
    fn default() -> Self {
        Self {
            kf_id: 0,
            t_cw: Pose3::identity(),
            valid: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MapLandmark {
    pub active: bool,
    pub world_pt: Point3<f64>,
    pub last_u: f32,
    pub last_v: f32,
    pub last_response: f32,
    pub last_u_right: f64,
    pub has_last_stereo: bool,
    pub depth_var: f64,
    pub track_len: u16,
    pub world_map_id: u16,
    pub sba_lm_id: u16,
    pub is_anchored: bool,
    pub kf_obs: [KfObservation; LOCAL_BA_MAX_KFS],
}

impl MapLandmark {
    /// Counts how many valid observations this landmark still holds inside the active keyframe window.
    #[must_use]
    pub fn window_obs_count(&self, keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS]) -> usize {
        let mut cnt = 0_usize;
        for (slot, kf) in keyframes.iter().enumerate() {
            if kf.valid && self.kf_obs[slot].kf_id != 0 && self.kf_obs[slot].kf_id == kf.kf_id {
                cnt += 1;
            }
        }
        cnt
    }

    #[must_use]
    pub fn has_any_window_obs(&self, keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS]) -> bool {
        self.window_obs_count(keyframes) > 0
    }
}

impl Default for MapLandmark {
    fn default() -> Self {
        Self {
            active: false,
            world_pt: Point3::origin(),
            last_u: 0.0,
            last_v: 0.0,
            last_response: 0.0,
            last_u_right: 0.0,
            has_last_stereo: false,
            depth_var: 0.1,
            track_len: 0,
            world_map_id: u16::MAX,
            sba_lm_id: u16::MAX,
            is_anchored: false,
            kf_obs: [KfObservation::default(); LOCAL_BA_MAX_KFS],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LmSchurRecord {
    lm_idx: usize,
    inv_hll: Matrix3<f64>,
    b_l: Vector3<f64>,
    free_count: usize,
    free_slots: [usize; LOCAL_BA_MAX_FREE],
    h_pl: [SMatrix<f64, 6, 3>; LOCAL_BA_MAX_FREE],
}

impl Default for LmSchurRecord {
    fn default() -> Self {
        Self {
            lm_idx: 0,
            inv_hll: Matrix3::identity(),
            b_l: Vector3::zeros(),
            free_count: 0,
            free_slots: [0; LOCAL_BA_MAX_FREE],
            h_pl: [SMatrix::zeros(); LOCAL_BA_MAX_FREE],
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalBaScratch {
    pub(crate) s_mat: Vec<f64>,
    pub(crate) chol_l: Vec<f64>,
    g_vec: [f64; LOCAL_BA_MAX_DIM],
    delta_p: [f64; LOCAL_BA_MAX_DIM],
    y_tmp: [f64; LOCAL_BA_MAX_DIM],
    pub(crate) lm_records: Vec<LmSchurRecord>,
    cand_poses: [Pose3; LOCAL_BA_MAX_KFS],
    pub(crate) cand_pts: Vec<Point3<f64>>,
    pub(crate) lm_touched: Vec<u8>,
}

impl LocalBaScratch {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s_mat: vec![0.0_f64; LOCAL_BA_MAX_DIM * LOCAL_BA_MAX_DIM],
            chol_l: vec![0.0_f64; LOCAL_BA_MAX_DIM * LOCAL_BA_MAX_DIM],
            g_vec: [0.0; LOCAL_BA_MAX_DIM],
            delta_p: [0.0; LOCAL_BA_MAX_DIM],
            y_tmp: [0.0; LOCAL_BA_MAX_DIM],
            lm_records: Vec::with_capacity(MAX_MAP_LANDMARKS),
            cand_poses: [Pose3::identity(); LOCAL_BA_MAX_KFS],
            cand_pts: vec![Point3::origin(); MAX_MAP_LANDMARKS],
            lm_touched: vec![0_u8; MAX_MAP_LANDMARKS],
        }
    }
}

impl Default for LocalBaScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LocalBaConfig {
    pub max_iterations: usize,
    pub huber_delta_px: f64,
    pub outlier_px: f64,
    pub min_depth_m: f64,
    pub max_depth_m: f64,
}

impl Default for LocalBaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 6,
            huber_delta_px: 2.2,
            outlier_px: 18.0,
            min_depth_m: 0.35,
            max_depth_m: 22.0,
        }
    }
}

pub fn run_local_bundle_adjustment(
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    active_kf_slots: &[usize],
    landmarks: &mut [MapLandmark],
    intr: PinholeRadTan,
    baseline_m: f64,
    cfg: LocalBaConfig,
    scratch: &mut LocalBaScratch,
) -> usize {
    let kf_n = active_kf_slots.len();
    if !(2..=LOCAL_BA_MAX_KFS).contains(&kf_n) {
        return 0;
    }
    let n_free = kf_n - 1;
    let dim = n_free * 6;
    let mut lambda = 1e-2_f64;
    let mut accepted_iters = 0_usize;

    let mut kf_ids = [0_u64; LOCAL_BA_MAX_KFS];
    for (ord, &slot) in active_kf_slots.iter().enumerate() {
        kf_ids[ord] = keyframes[slot].kf_id;
    }

    for _ in 0..cfg.max_iterations {
        scratch.s_mat[..dim * dim].fill(0.0);
        scratch.g_vec[..dim].fill(0.0);
        scratch.lm_records.clear();

        let _assembled_cost = assemble_schur_system(
            keyframes,
            active_kf_slots,
            &kf_ids[..kf_n],
            landmarks,
            intr,
            baseline_m,
            cfg,
            lambda,
            dim,
            scratch,
        );

        if scratch.lm_records.len() < 8 {
            break;
        }

        let lm_len = landmarks.len().min(MAX_MAP_LANDMARKS);
        scratch.lm_touched[..lm_len].fill(0);
        // Mark anchored landmarks as touched too so eval_ba_cost includes them consistently
        for (lm_idx, lm) in landmarks.iter().enumerate().take(lm_len) {
            if lm.is_anchored && (lm.active || lm.window_obs_count(keyframes) >= 1) {
                scratch.lm_touched[lm_idx] = 1;
                scratch.cand_pts[lm_idx] = lm.world_pt;
            }
        }
        for rec in &scratch.lm_records {
            scratch.lm_touched[rec.lm_idx] = 1;
            scratch.cand_pts[rec.lm_idx] = landmarks[rec.lm_idx].world_pt;
        }
        for (ord, &slot) in active_kf_slots.iter().enumerate() {
            scratch.cand_poses[ord] = keyframes[slot].t_cw;
        }
        let cost_before = eval_ba_cost(
            &scratch.cand_poses[..kf_n],
            active_kf_slots,
            &kf_ids[..kf_n],
            landmarks,
            &scratch.cand_pts[..lm_len],
            &scratch.lm_touched[..lm_len],
            intr,
            baseline_m,
            cfg,
        );

        for d in 0..dim {
            let idx = d * dim + d;
            scratch.s_mat[idx] += lambda * (1.0 + scratch.s_mat[idx].abs()) + 1e-4;
        }

        let solved = solve_dense_cholesky(
            &scratch.s_mat[..dim * dim],
            &scratch.g_vec[..dim],
            dim,
            &mut scratch.chol_l[..dim * dim],
            &mut scratch.y_tmp[..dim],
            &mut scratch.delta_p[..dim],
        );
        if !solved {
            lambda = (lambda * 10.0).min(1e5);
            continue;
        }

        // Build candidate keyframe poses (oldest kf_ord=0 stays fixed as gauge anchor)
        scratch.cand_poses[0] = keyframes[active_kf_slots[0]].t_cw;
        let mut step_norm_sq = 0.0_f64;
        for f in 0..n_free {
            let base = f * 6;
            let xi = [
                scratch.delta_p[base],
                scratch.delta_p[base + 1],
                scratch.delta_p[base + 2],
                scratch.delta_p[base + 3],
                scratch.delta_p[base + 4],
                scratch.delta_p[base + 5],
            ];
            for v in xi {
                step_norm_sq += v * v;
            }
            let prev_pose = keyframes[active_kf_slots[f + 1]].t_cw;
            scratch.cand_poses[f + 1] = se3_exp(&xi).compose(&prev_pose);
        }

        // Back-substitute candidate landmark 3D positions
        for rec in &scratch.lm_records {
            let mut rhs = rec.b_l;
            for k in 0..rec.free_count {
                let f = rec.free_slots[k];
                let base = f * 6;
                let dp = SVector::<f64, 6>::from_column_slice(&scratch.delta_p[base..base + 6]);
                rhs += rec.h_pl[k].transpose() * dp;
            }
            let d_pt = -(rec.inv_hll * rhs);
            let old_pt = landmarks[rec.lm_idx].world_pt;
            let next_pt = if d_pt.iter().all(|v| v.is_finite()) && d_pt.norm() < 0.8 {
                Point3::from(old_pt.coords + d_pt)
            } else {
                old_pt
            };
            scratch.cand_pts[rec.lm_idx] = next_pt;
        }

        let cost_after = eval_ba_cost(
            &scratch.cand_poses[..kf_n],
            active_kf_slots,
            &kf_ids[..kf_n],
            landmarks,
            &scratch.cand_pts[..lm_len],
            &scratch.lm_touched[..lm_len],
            intr,
            baseline_m,
            cfg,
        );

        if cost_after < cost_before {
            for f in 0..n_free {
                keyframes[active_kf_slots[f + 1]].t_cw = scratch.cand_poses[f + 1];
            }
            for rec in &scratch.lm_records {
                let pt = scratch.cand_pts[rec.lm_idx];
                // Keep landmark update if depth stays valid in its observing keyframes
                let ref_pose = keyframes[active_kf_slots[rec.free_slots[0] + 1]].t_cw;
                let p_c = ref_pose.transform_point(pt);
                if p_c.z >= cfg.min_depth_m && p_c.z <= cfg.max_depth_m {
                    landmarks[rec.lm_idx].world_pt = pt;
                }
            }
            accepted_iters += 1;
            lambda = (lambda * 0.35).max(1e-5);
            if step_norm_sq < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e5);
        }
    }

    accepted_iters
}

#[allow(clippy::too_many_arguments)]
fn assemble_schur_system(
    keyframes: &[KeyframeEntry; LOCAL_BA_MAX_KFS],
    active_kf_slots: &[usize],
    kf_ids: &[u64],
    landmarks: &[MapLandmark],
    intr: PinholeRadTan,
    baseline_m: f64,
    cfg: LocalBaConfig,
    lambda: f64,
    dim: usize,
    scratch: &mut LocalBaScratch,
) -> f64 {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let kf_n = active_kf_slots.len();
    let mut total_cost = 0.0_f64;

    for (lm_idx, lm) in landmarks.iter().enumerate() {
        if !lm.active && !lm.has_any_window_obs(keyframes) {
            continue;
        }
        let mut h_ll = Matrix3::<f64>::zeros();
        let mut b_l = Vector3::<f64>::zeros();
        let mut obs_count = 0_usize;
        let mut free_count = 0_usize;
        let mut free_slots = [0_usize; LOCAL_BA_MAX_FREE];
        let mut h_pp_list = [SMatrix::<f64, 6, 6>::zeros(); LOCAL_BA_MAX_FREE];
        let mut b_p_list = [SVector::<f64, 6>::zeros(); LOCAL_BA_MAX_FREE];
        let mut h_pl_list = [SMatrix::<f64, 6, 3>::zeros(); LOCAL_BA_MAX_FREE];
        let mut lm_cost = 0.0_f64;

        for (ord, &slot) in active_kf_slots.iter().enumerate() {
            let obs = lm.kf_obs[slot];
            if obs.kf_id == 0 || obs.kf_id != kf_ids[ord] {
                continue;
            }
            let t_cw = keyframes[slot].t_cw;
            let p_c = t_cw.transform_point(lm.world_pt);
            if p_c.z <= cfg.min_depth_m || p_c.z > cfg.max_depth_m * 1.5 {
                continue;
            }
            let x = p_c.x;
            let y = p_c.y;
            let z = p_c.z;
            let inv_z = 1.0 / z;
            let inv_z2 = inv_z * inv_z;

            let ru = fx * x * inv_z + cx - obs.u_left;
            let rv = fy * y * inv_z + cy - obs.v_left;
            let (err, rur) = if obs.has_stereo {
                let r = fx * (x - baseline_m) * inv_z + cx - obs.u_right;
                ((ru * ru + rv * rv + r * r).sqrt(), r)
            } else {
                ((ru * ru + rv * rv).sqrt(), 0.0)
            };
            if err > cfg.outlier_px {
                continue;
            }

            let w = if err <= cfg.huber_delta_px {
                1.0
            } else {
                cfg.huber_delta_px / err
            };
            lm_cost += huber_cost(err, cfg.huber_delta_px);

            let r_cw = t_cw.rotation_matrix();
            let ju_pc = Vector3::new(fx * inv_z, 0.0, -fx * x * inv_z2);
            let jv_pc = Vector3::new(0.0, fy * inv_z, -fy * y * inv_z2);
            let jl_u = r_cw.transpose() * ju_pc;
            let jl_v = r_cw.transpose() * jv_pc;

            let jp_u = SVector::<f64, 6>::from_column_slice(&[
                -fx * x * y * inv_z2,
                fx * (1.0 + x * x * inv_z2),
                -fx * y * inv_z,
                fx * inv_z,
                0.0,
                -fx * x * inv_z2,
            ]);
            let jp_v = SVector::<f64, 6>::from_column_slice(&[
                -fy * (1.0 + y * y * inv_z2),
                fy * x * y * inv_z2,
                fy * x * inv_z,
                0.0,
                fy * inv_z,
                -fy * y * inv_z2,
            ]);

            h_ll += (jl_u * jl_u.transpose() + jl_v * jl_v.transpose()) * w;
            b_l += (jl_u * ru + jl_v * rv) * w;

            let mut h_pp = (jp_u * jp_u.transpose() + jp_v * jp_v.transpose()) * w;
            let mut b_p = (jp_u * ru + jp_v * rv) * w;
            let mut h_pl = (jp_u * jl_u.transpose() + jp_v * jl_v.transpose()) * w;

            if obs.has_stereo {
                let x_r = x - baseline_m;
                let jur_pc = Vector3::new(fx * inv_z, 0.0, -fx * x_r * inv_z2);
                let jl_ur = r_cw.transpose() * jur_pc;
                let jp_ur = SVector::<f64, 6>::from_column_slice(&[
                    -fx * x_r * y * inv_z2,
                    fx * (1.0 + x * x_r * inv_z2),
                    -fx * y * inv_z,
                    fx * inv_z,
                    0.0,
                    -fx * x_r * inv_z2,
                ]);
                h_ll += (jl_ur * jl_ur.transpose()) * w;
                b_l += (jl_ur * rur) * w;
                h_pp += (jp_ur * jp_ur.transpose()) * w;
                b_p += (jp_ur * rur) * w;
                h_pl += (jp_ur * jl_ur.transpose()) * w;
            }

            obs_count += 1;
            if ord > 0 && free_count < LOCAL_BA_MAX_FREE {
                free_slots[free_count] = ord - 1;
                h_pp_list[free_count] = h_pp;
                b_p_list[free_count] = b_p;
                h_pl_list[free_count] = h_pl;
                free_count += 1;
            }
        }

        if free_count == 0 || (!lm.is_anchored && obs_count < 2) {
            continue;
        }
        total_cost += lm_cost;

        // Anchored persistent WorldMap landmarks stay fixed in 3D: add pure pose-only priors
        if lm.is_anchored {
            let anchor_gain = 3.0_f64;
            for k in 0..free_count {
                let base = free_slots[k] * 6;
                for r in 0..6 {
                    scratch.g_vec[base + r] += b_p_list[k][r] * anchor_gain;
                    for c in 0..6 {
                        scratch.s_mat[(base + r) * dim + (base + c)] +=
                            h_pp_list[k][(r, c)] * anchor_gain;
                    }
                }
            }
            continue;
        }

        for d in 0..3 {
            h_ll[(d, d)] += lambda * (1.0 + h_ll[(d, d)].abs()) + 1e-4;
        }
        let Some(chol_ll) = h_ll.cholesky() else {
            continue;
        };
        let inv_hll = chol_ll.inverse();
        if !inv_hll.iter().all(|v| v.is_finite()) {
            continue;
        }

        let mut w_list = [SMatrix::<f64, 6, 3>::zeros(); LOCAL_BA_MAX_FREE];
        for k in 0..free_count {
            let f = free_slots[k];
            let base = f * 6;
            w_list[k] = h_pl_list[k] * inv_hll;

            // Add pose diagonal block and pose gradient minus Schur term
            let g_corr = b_p_list[k] - w_list[k] * b_l;
            for r in 0..6 {
                scratch.g_vec[base + r] += g_corr[r];
                for c in 0..6 {
                    scratch.s_mat[(base + r) * dim + (base + c)] += h_pp_list[k][(r, c)];
                }
            }
        }

        // Subtract Schur complement cross-blocks: S_{ab} -= W_a * H_PL_b^T
        for a in 0..free_count {
            let base_a = free_slots[a] * 6;
            for b in 0..free_count {
                let base_b = free_slots[b] * 6;
                let block = w_list[a] * h_pl_list[b].transpose();
                for r in 0..6 {
                    for c in 0..6 {
                        scratch.s_mat[(base_a + r) * dim + (base_b + c)] -= block[(r, c)];
                    }
                }
            }
        }

        if scratch.lm_records.len() < MAX_MAP_LANDMARKS {
            scratch.lm_records.push(LmSchurRecord {
                lm_idx,
                inv_hll,
                b_l,
                free_count,
                free_slots,
                h_pl: h_pl_list,
            });
        }
    }

    let _ = kf_n;
    total_cost
}

#[allow(clippy::too_many_arguments)]
fn eval_ba_cost(
    cand_poses: &[Pose3],
    active_kf_slots: &[usize],
    kf_ids: &[u64],
    landmarks: &[MapLandmark],
    cand_pts: &[Point3<f64>],
    lm_touched: &[u8],
    intr: PinholeRadTan,
    baseline_m: f64,
    cfg: LocalBaConfig,
) -> f64 {
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let mut total_cost = 0.0_f64;

    for (lm_idx, lm) in landmarks.iter().enumerate() {
        if lm_touched[lm_idx] == 0 {
            continue;
        }
        let pt = cand_pts[lm_idx];
        for (ord, &slot) in active_kf_slots.iter().enumerate() {
            let obs = lm.kf_obs[slot];
            if obs.kf_id == 0 || obs.kf_id != kf_ids[ord] {
                continue;
            }
            let p_c = cand_poses[ord].transform_point(pt);
            if p_c.z <= cfg.min_depth_m {
                return f64::INFINITY;
            }
            let inv_z = 1.0 / p_c.z;
            let ru = fx * p_c.x * inv_z + cx - obs.u_left;
            let rv = fy * p_c.y * inv_z + cy - obs.v_left;
            let err = if obs.has_stereo {
                let rur = fx * (p_c.x - baseline_m) * inv_z + cx - obs.u_right;
                (ru * ru + rv * rv + rur * rur).sqrt()
            } else {
                (ru * ru + rv * rv).sqrt()
            };
            let gain = if lm.is_anchored { 3.0 } else { 1.0 };
            if err <= cfg.outlier_px {
                total_cost += gain * huber_cost(err, cfg.huber_delta_px);
            } else {
                total_cost += gain * huber_cost(cfg.outlier_px, cfg.huber_delta_px);
            }
        }
    }
    total_cost
}

#[inline]
fn huber_cost(err: f64, delta: f64) -> f64 {
    if err <= delta {
        0.5 * err * err
    } else {
        delta * (err - 0.5 * delta)
    }
}

pub(crate) fn solve_dense_cholesky(
    a: &[f64],
    g: &[f64],
    n: usize,
    l: &mut [f64],
    y: &mut [f64],
    x: &mut [f64],
) -> bool {
    l[..n * n].fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-12 || !sum.is_finite() {
                    return false;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L * y = -g
    for i in 0..n {
        let mut sum = -g[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }

    // Back substitution: L^T * x = y
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        let val = sum / l[i * n + i];
        if !val.is_finite() {
            return false;
        }
        x[i] = val;
    }
    true
}
