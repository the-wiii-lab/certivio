//! Exact zero-linearization stereo landmark Schur elimination into compact `BaPairFactor`
//! sufficient-statistics blocks (`0 B` runtime heap, `#![forbid(unsafe_code)]`).
//!
//! Implements the exact algebraic identity:
//! ```text
//! min_{p_j in R^3} sum_{i in O_j} w_ij ||p_j - t_i - R_i z_ij||_2^2
//!   = sum_{i < k in O_j} (w_ij w_kj / W_j) ||(t_k + R_k z_kj) - (t_i + R_i z_ij)||_2^2
//! ```
//! Because `D_pp = diag(W_1, ..., W_m) > 0` has strictly positive inertia, Haynsworth's
//! inertia additivity theorem guarantees exact equivalence of the reduced `4n`-dim Lagrangian
//! dual matrix with the full `(4n + m)`-dim Stereo-Inertial Bundle Adjustment Hessian.

use nalgebra::Vector3;
use rp_domain::PinholeRadTan;

use crate::fp_verify::{
    add_up, div_up, gamma_up, is_valid_scale, mul_up, sub_down,
};
use crate::global_sba::GlobalSparseBa;
use crate::pose_graph::{MAX_PG_NODES, PoseGraph};
use crate::se3_ldlt::BaPairFactor;

pub(crate) const MAX_CERTBA_LMS: usize = 8_192;
pub(crate) const MAX_BA_PAIRS: usize = 16_384;
const BA_HASH_CAP: usize = 32_768;
const BA_HASH_MASK: usize = BA_HASH_CAP - 1;
const LM_KF_WORDS: usize = MAX_PG_NODES.div_ceil(64);

/// Synthetic stereo landmark observation `(kf_idx, lm_idx, z_in_cam, weight)` for exact unit tests.
#[derive(Debug, Clone, Copy)]
pub struct SyntheticStereoObs {
    pub kf_idx: u16,
    pub lm_idx: u16,
    pub z_cam: Vector3<f64>,
    pub weight: f64,
}

/// Pre-allocated zero-heap landmark-to-pair Schur elimination scratch.
#[derive(Debug, Clone)]
pub(crate) struct BaLandmarkSchur {
    lm_kfs: Vec<[u16; 4]>,
    lm_z: Vec<[Vector3<f64>; 4]>,
    lm_w: Vec<[f64; 4]>,
    lm_cnt: Vec<u8>,
    lm_seen_kf: Vec<u64>,
    pub(crate) pairs: Vec<BaPairFactor>,
    pair_obs_cnt: Vec<u16>,
    hash_keys: Vec<u32>,
    hash_vals: Vec<u16>,
    pub(crate) schur_assembly_err_bound: f64,
    pub(crate) dropped_lms_pair_cap: usize,
}

impl BaLandmarkSchur {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            lm_kfs: vec![[0; 4]; MAX_CERTBA_LMS],
            lm_z: vec![[Vector3::zeros(); 4]; MAX_CERTBA_LMS],
            lm_w: vec![[0.0; 4]; MAX_CERTBA_LMS],
            lm_cnt: vec![0; MAX_CERTBA_LMS],
            lm_seen_kf: vec![0; MAX_CERTBA_LMS * LM_KF_WORDS],
            pairs: vec![BaPairFactor::default(); MAX_BA_PAIRS],
            pair_obs_cnt: vec![0; MAX_BA_PAIRS],
            hash_keys: vec![u32::MAX; BA_HASH_CAP],
            hash_vals: vec![u16::MAX; BA_HASH_CAP],
            schur_assembly_err_bound: 0.0,
            dropped_lms_pair_cap: 0,
        }
    }

    #[must_use]
    pub(crate) fn static_arena_bytes(&self) -> usize {
        self.lm_kfs.capacity() * size_of::<[u16; 4]>()
            + self.lm_z.capacity() * size_of::<[Vector3<f64>; 4]>()
            + self.lm_w.capacity() * size_of::<[f64; 4]>()
            + self.lm_cnt.capacity() * size_of::<u8>()
            + self.lm_seen_kf.capacity() * size_of::<u64>()
            + self.pairs.capacity() * size_of::<BaPairFactor>()
            + self.pair_obs_cnt.capacity() * size_of::<u16>()
            + self.hash_keys.capacity() * size_of::<u32>()
            + self.hash_vals.capacity() * size_of::<u16>()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_global_sba(
        &mut self,
        pg: &PoseGraph,
        sba: &GlobalSparseBa,
        intr: PinholeRadTan,
        baseline_m: f64,
        n: usize,
        w_scale: f64,
        pose_independent_weights: bool,
    ) -> (usize, usize, usize) {
        let (lms, obs) = sba.raw_landmarks_and_obs();
        let lm_n = lms.len().min(MAX_CERTBA_LMS);
        self.lm_cnt[..lm_n].fill(0);
        self.lm_seen_kf[..lm_n * LM_KF_WORDS].fill(0);
        let f_b = intr.fx() * baseline_m;
        let inv_fx = 1.0 / intr.fx().max(1e-6);
        let inv_fy = 1.0 / intr.fy().max(1e-6);
        let (cx, cy) = (intr.cx(), intr.cy());
        let nodes = pg.nodes_slice();

        for ob in obs {
            if ob.active == 0 || ob.has_stereo == 0 {
                continue;
            }
            let kf = usize::from(ob.kf_idx);
            let li = usize::from(ob.lm_idx);
            if kf >= n || li >= lm_n || lms[li].valid == 0 {
                continue;
            }
            let disp = f64::from(ob.u_l - ob.u_r);
            if disp < 0.8 {
                continue;
            }
            let z = f_b / disp;
            if !(0.4..=8.0).contains(&z) {
                continue;
            }
            let z_cam = Vector3::new(
                (f64::from(ob.u_l) - cx) * z * inv_fx,
                (f64::from(ob.v_l) - cy) * z * inv_fy,
                z,
            );
            let robust_w = if pose_independent_weights {
                1.0
            } else {
                let p_meas = nodes[kf]
                    .t_wc
                    .transform_point(nalgebra::Point3::from(z_cam));
                let err_sq = (p_meas - lms[li].pos_w).norm_squared();
                if err_sq > 0.12 * 0.12 {
                    continue;
                }
                1.0 / (1.0 + err_sq / (0.045 * 0.045))
            };
            // Exact physical stereo 3D isotropic variance: sigma_z = (Z^2 / (f_x * b)) * sigma_d
            // (sigma_d = 0.5 px) and lateral sigma_xy = (Z / f_x) * 0.5 px, with strictly positive
            // Cauchy/Huber downweighting on stereo depth outliers (preserves Theorem 1 exactness).
            let sigma_z = 0.5 * z * z / f_b.max(1e-3);
            let sigma_xy = 0.5 * z * inv_fx;
            let var_3d = 2.0 * sigma_xy * sigma_xy + sigma_z * sigma_z + 1.0e-4;
            let w_ij = ((0.22 / var_3d) * robust_w).clamp(0.02, 16.0);
            let word_idx = li * LM_KF_WORDS + (kf >> 6);
            let bit = 1_u64 << (kf & 63);
            if kf >= MAX_PG_NODES || (self.lm_seen_kf[word_idx] & bit) != 0 {
                self.schur_assembly_err_bound = f64::INFINITY;
                return (0, 0, 0);
            }
            self.lm_seen_kf[word_idx] |= bit;
            let c = usize::from(self.lm_cnt[li]);
            if c < 4 {
                self.lm_kfs[li][c] = ob.kf_idx;
                self.lm_z[li][c] = z_cam;
                self.lm_w[li][c] = w_ij;
                self.lm_cnt[li] = (c + 1) as u8;
            } else if ob.kf_idx > self.lm_kfs[li][3].saturating_add(2) {
                self.lm_kfs[li][3] = ob.kf_idx;
                self.lm_z[li][3] = z_cam;
                self.lm_w[li][3] = w_ij;
            }
        }
        self.eliminate_to_pairs(lm_n, w_scale)
    }

    pub(crate) fn load_synthetic(
        &mut self,
        obs: &[SyntheticStereoObs],
        n: usize,
        w_scale: f64,
    ) -> (usize, usize, usize) {
        let mut max_lm = 0_usize;
        for ob in obs {
            let li = usize::from(ob.lm_idx);
            if li < MAX_CERTBA_LMS {
                max_lm = max_lm.max(li + 1);
            }
        }
        self.lm_cnt[..max_lm].fill(0);
        self.lm_seen_kf[..max_lm * LM_KF_WORDS].fill(0);
        let mut has_dup_cam = false;
        for ob in obs {
            let li = usize::from(ob.lm_idx);
            let kf = usize::from(ob.kf_idx);
            if li >= max_lm || kf >= n || kf >= MAX_PG_NODES || ob.weight <= 0.0 {
                continue;
            }
            let word_idx = li * LM_KF_WORDS + (kf >> 6);
            let bit = 1_u64 << (kf & 63);
            if (self.lm_seen_kf[word_idx] & bit) != 0 {
                has_dup_cam = true;
                break;
            }
            self.lm_seen_kf[word_idx] |= bit;
            let c = usize::from(self.lm_cnt[li]);
            if c < 4 {
                self.lm_kfs[li][c] = ob.kf_idx;
                self.lm_z[li][c] = ob.z_cam;
                self.lm_w[li][c] = ob.weight;
                self.lm_cnt[li] = (c + 1) as u8;
            }
        }
        if has_dup_cam {
            self.schur_assembly_err_bound = f64::INFINITY;
            return (0, 0, 0);
        }
        self.eliminate_to_pairs(max_lm, w_scale)
    }

    fn eliminate_to_pairs(&mut self, lm_n: usize, w_scale: f64) -> (usize, usize, usize) {
        self.hash_keys.fill(u32::MAX);
        self.hash_vals.fill(u16::MAX);
        self.pair_obs_cnt.fill(0);
        self.dropped_lms_pair_cap = 0;
        let mut pair_n = 0_usize;
        let mut lms_elim = 0_usize;
        let mut obs_used = 0_usize;
        let mut schur_norm_sum = 0.0_f64;
        let mut max_pair_obs = 0_usize;
        if !is_valid_scale(w_scale) {
            self.schur_assembly_err_bound = f64::INFINITY;
            return (0, 0, 0);
        }
        let inv_scale = 1.0 / w_scale;

        for li in 0..lm_n {
            let c = usize::from(self.lm_cnt[li]);
            if c < 2 {
                continue;
            }
            let mut lm_valid = true;
            for a in 0..c {
                let w = self.lm_w[li][a];
                let z = self.lm_z[li][a];
                if !w.is_finite()
                    || !(1.0e-40..=1.0e40).contains(&w)
                    || !z.iter().all(|&v| {
                        v.is_finite() && (v == 0.0 || (1.0e-40..=1.0e20).contains(&v.abs()))
                    })
                {
                    lm_valid = false;
                    break;
                }
            }
            if !lm_valid {
                self.schur_assembly_err_bound = f64::INFINITY;
                return (0, 0, 0);
            }
            let needed = (c * (c - 1)) / 2;
            if pair_n + needed > MAX_BA_PAIRS && !self.all_lm_pairs_present(li, c) {
                self.dropped_lms_pair_cap = self.dropped_lms_pair_cap.saturating_add(1);
                continue;
            }
            let mut w_sum = 0.0_f64;
            for a in 0..c {
                w_sum += self.lm_w[li][a];
            }
            // Exact Higham relative error bound on `alpha_hat = (w_a * w_b / w_sum) * (1/w_scale)`:
            let alpha_rebase_den = sub_down(1.0, gamma_up(c + 3));
            if !alpha_rebase_den.is_finite() || alpha_rebase_den <= 0.0 || !w_sum.is_finite() || w_sum <= 0.0 {
                self.schur_assembly_err_bound = f64::INFINITY;
                return (0, 0, 0);
            }
            for a in 0..c {
                for b in (a + 1)..c {
                    let ka = self.lm_kfs[li][a];
                    let kb = self.lm_kfs[li][b];
                    if ka == kb {
                        continue;
                    }
                    let (i, k, zi, zk) = if ka < kb {
                        (ka, kb, self.lm_z[li][a], self.lm_z[li][b])
                    } else {
                        (kb, ka, self.lm_z[li][b], self.lm_z[li][a])
                    };
                    let alpha = (self.lm_w[li][a] * self.lm_w[li][b] / w_sum) * inv_scale;
                    if let Some(slot) = self.get_or_insert(i, k, &mut pair_n) {
                        let bp = &mut self.pairs[slot];
                        bp.c_ik += alpha;
                        bp.p_i += zi * alpha;
                        bp.q_k += zk * alpha;
                        bp.s_ik += (zi * zk.transpose()) * alpha;
                        bp.h_ii += (zi * zi.transpose()) * alpha;
                        bp.h_kk += (zk * zk.transpose()) * alpha;
                        // Exact directed-rounding rank-1 landmark block norm:
                        // ||alpha * u u^T||_F = alpha * (2 + ||z_i||^2 + ||z_k||^2)
                        let zi_sq = add_up(
                            add_up(mul_up(zi.x, zi.x), mul_up(zi.y, zi.y)),
                            mul_up(zi.z, zi.z),
                        );
                        let zk_sq = add_up(
                            add_up(mul_up(zk.x, zk.x), mul_up(zk.y, zk.y)),
                            mul_up(zk.z, zk.z),
                        );
                        let alpha_ub = div_up(alpha, alpha_rebase_den);
                        schur_norm_sum = add_up(
                            schur_norm_sum,
                            mul_up(alpha_ub, add_up(2.0, add_up(zi_sq, zk_sq))),
                        );
                        self.pair_obs_cnt[slot] = self.pair_obs_cnt[slot].saturating_add(1);
                        max_pair_obs = max_pair_obs.max(usize::from(self.pair_obs_cnt[slot]));
                    }
                }
            }
            lms_elim += 1;
            obs_used += c;
        }
        // Higham (2002, §3.1) rigorous directed-rounding IEEE-754 Schur assembly error bound:
        // ||Q_schur_hat - Q_schur_exact||_2 <= ||Q_schur_hat - Q_schur_exact||_F <= gamma_{K+12} * sum ||B_l||_F
        self.schur_assembly_err_bound = mul_up(gamma_up(max_pair_obs + 12), schur_norm_sum);
        (pair_n, lms_elim, obs_used)
    }

    pub(crate) fn apply_t_laplacian(
        &self,
        dims: (usize, usize, usize),
        edges: (&[u16], &[u16], &[f64]),
        x: &[Vector3<f64>],
        y: &mut [Vector3<f64>],
    ) {
        let (n, m, pair_n) = dims;
        let (e_from, e_to, e_tau) = edges;
        for v in y.iter_mut().take(n) {
            *v = Vector3::zeros();
        }
        for e in 0..m {
            let t = e_tau[e];
            if t <= 0.0 {
                continue;
            }
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            let diff = (x[i] - x[j]) * t;
            if i > 0 {
                y[i] += diff;
            }
            if j > 0 {
                y[j] -= diff;
            }
        }
        for bp in &self.pairs[..pair_n] {
            let i = usize::from(bp.i);
            let k = usize::from(bp.k);
            let diff = (x[i] - x[k]) * bp.c_ik;
            if i > 0 {
                y[i] += diff;
            }
            if k > 0 {
                y[k] -= diff;
            }
        }
    }

    fn all_lm_pairs_present(&self, li: usize, c: usize) -> bool {
        for a in 0..c {
            for b in (a + 1)..c {
                let (ka, kb) = (self.lm_kfs[li][a], self.lm_kfs[li][b]);
                if ka == kb {
                    continue;
                }
                let (i, k) = if ka < kb { (ka, kb) } else { (kb, ka) };
                if self.find_slot(i, k).is_none() {
                    return false;
                }
            }
        }
        true
    }

    /// Reconstructs exact closed-form optimal 3D landmark position `p_l*(R, t)` (Eq. 3) for any
    /// pose provider `(R_k, t_k)` (`0 B` heap) so before/after Huber evaluations are strictly apples-to-apples.
    pub(crate) fn optimal_landmark_pos_with<F>(
        &self,
        li: usize,
        n_poses: usize,
        pose_of: F,
    ) -> Option<Vector3<f64>>
    where
        F: Fn(usize) -> (nalgebra::Matrix3<f64>, Vector3<f64>),
    {
        if li >= self.lm_cnt.len() {
            return None;
        }
        let c = usize::from(self.lm_cnt[li]);
        if c < 2 {
            return None;
        }
        let mut w_sum = 0.0_f64;
        let mut p_acc = Vector3::<f64>::zeros();
        for a in 0..c {
            let kf = usize::from(self.lm_kfs[li][a]);
            let w = self.lm_w[li][a];
            if kf < n_poses && w > 0.0 {
                let (r_k, t_k) = pose_of(kf);
                p_acc += (t_k + r_k * self.lm_z[li][a]) * w;
                w_sum += w;
            }
        }
        (w_sum > 1e-12).then_some(p_acc / w_sum)
    }

    pub(crate) fn find_slot(&self, i: u16, k: u16) -> Option<usize> {
        let key = (u32::from(i) << 16) | u32::from(k);
        let mut h = ((key.wrapping_mul(2_654_435_761)) as usize) & BA_HASH_MASK;
        for _ in 0..BA_HASH_CAP {
            let cur = self.hash_keys[h];
            if cur == key {
                return Some(usize::from(self.hash_vals[h]));
            }
            if cur == u32::MAX {
                return None;
            }
            h = (h + 1) & BA_HASH_MASK;
        }
        None
    }

    #[inline]
    fn get_or_insert(&mut self, i: u16, k: u16, pair_n: &mut usize) -> Option<usize> {
        let key = (u32::from(i) << 16) | u32::from(k);
        let mut h = ((key.wrapping_mul(2_654_435_761)) as usize) & BA_HASH_MASK;
        for _ in 0..BA_HASH_CAP {
            let cur = self.hash_keys[h];
            if cur == key {
                return Some(usize::from(self.hash_vals[h]));
            }
            if cur == u32::MAX {
                if *pair_n >= MAX_BA_PAIRS {
                    return None;
                }
                let idx = *pair_n;
                *pair_n += 1;
                self.hash_keys[h] = key;
                self.hash_vals[h] = idx as u16;
                self.pairs[idx] = BaPairFactor {
                    i,
                    k,
                    ..BaPairFactor::default()
                };
                return Some(idx);
            }
            h = (h + 1) & BA_HASH_MASK;
        }
        None
    }
}

/// Outcome of perspective-Huber writeback check (reporting exact before/after Huber pixel cost).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WritebackEval {
    pub(crate) applied: bool,
    pub(crate) max_delta_mm: f64,
    pub(crate) huber_cost_before: f64,
    pub(crate) huber_cost_after: f64,
}

/// Evaluates stereo Huber pixel reprojection cost for candidate 6-DoF BA poses `(r_hat, p0_w + t_hat)`
/// with exact closed-form Eq. (3) optimal landmark positions `p_l*(R*, t*)` against `pg`'s current
/// poses, writing back strictly when the perspective objective does not worsen (`0 B` heap, 0 GT).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_perspective_verified_writeback(
    pg: &mut PoseGraph,
    sba: &GlobalSparseBa,
    schur: &BaLandmarkSchur,
    intr: PinholeRadTan,
    baseline_m: f64,
    n: usize,
    p0_w: Vector3<f64>,
    r_hat: &[nalgebra::Matrix3<f64>],
    t_hat: &[Vector3<f64>],
) -> WritebackEval {
    let mut max_delta_m = 0.0_f64;
    let mut max_rot = 0.0_f64;
    for i in 1..n {
        let r_wi = r_hat[i];
        let t_wi = p0_w + t_hat[i];
        if !t_wi.iter().all(|v| v.is_finite()) || r_wi.determinant() < 0.99 {
            return WritebackEval {
                max_delta_mm: max_delta_m * 1000.0,
                ..WritebackEval::default()
            };
        }
        if let Some(old_pose) = pg.node_pose(i) {
            max_delta_m = max_delta_m.max((t_wi - old_pose.translation()).norm());
            if let Ok(cand) = rp_domain::Pose3::from_rotation_matrix_and_translation(r_wi, t_wi) {
                max_rot = max_rot.max(old_pose.rotation_error_rad(&cand));
            } else {
                return WritebackEval {
                    max_delta_mm: max_delta_m * 1000.0,
                    ..WritebackEval::default()
                };
            }
        }
    }
    let (lms, obs) = sba.raw_landmarks_and_obs();
    let f_b = intr.fx() * baseline_m;
    let nodes = pg.nodes_slice();
    let eval_cost = |use_cand: bool| -> f64 {
        let mut total = 0.0_f64;
        for ob in obs {
            if ob.active == 0 {
                continue;
            }
            let kf = usize::from(ob.kf_idx);
            let li = usize::from(ob.lm_idx);
            if kf >= n || li >= lms.len() || lms[li].valid == 0 {
                continue;
            }
            let hk = usize::from(lms[li].host_kf);
            if hk >= n {
                continue;
            }
            let ph = nalgebra::Point3::new(
                f64::from(lms[li].pt_in_host[0]),
                f64::from(lms[li].pt_in_host[1]),
                f64::from(lms[li].pt_in_host[2]),
            );
            let pw_coords = if use_cand {
                schur
                    .optimal_landmark_pos_with(li, n, |k| (r_hat[k], p0_w + t_hat[k]))
                    .unwrap_or_else(|| r_hat[hk] * ph.coords + p0_w + t_hat[hk])
            } else {
                schur
                    .optimal_landmark_pos_with(li, n, |k| {
                        (nodes[k].t_wc.rotation_matrix(), nodes[k].t_wc.translation())
                    })
                    .unwrap_or_else(|| nodes[hk].t_wc.transform_point(ph).coords)
            };
            let pc = if use_cand {
                r_hat[kf].transpose() * (pw_coords - (p0_w + t_hat[kf]))
            } else {
                nodes[kf]
                    .t_wc
                    .inverse()
                    .transform_point(nalgebra::Point3::from(pw_coords))
                    .coords
            };
            if pc.z <= 0.15 {
                total += 25.0;
                continue;
            }
            let u = intr.fx() * (pc.x / pc.z) + intr.cx();
            let v = intr.fy() * (pc.y / pc.z) + intr.cy();
            let du = u - f64::from(ob.u_l);
            let dv = v - f64::from(ob.v_l);
            let mut e2 = du * du + dv * dv;
            if ob.has_stereo != 0 {
                let dur = (u - f_b / pc.z) - f64::from(ob.u_r);
                e2 += dur * dur;
            }
            let e = e2.sqrt();
            total += if e <= 2.0 { 0.5 * e2 } else { 2.0 * (e - 1.0) };
        }
        total
    };
    let cost_before = eval_cost(false);
    let cost_after = eval_cost(true);
    let within_trust = max_delta_m <= 0.25 && max_rot <= 0.06;
    if !within_trust || !cost_after.is_finite() || cost_after >= cost_before {
        return WritebackEval {
            applied: false,
            max_delta_mm: max_delta_m * 1000.0,
            huber_cost_before: cost_before,
            huber_cost_after: cost_after,
        };
    }
    for i in 1..n {
        if let Ok(cand) =
            rp_domain::Pose3::from_rotation_matrix_and_translation(r_hat[i], p0_w + t_hat[i])
        {
            pg.set_node_pose(i, cand);
        }
    }
    WritebackEval {
        applied: true,
        max_delta_mm: max_delta_m * 1000.0,
        huber_cost_before: cost_before,
        huber_cost_after: cost_after,
    }
}

/// Evaluates the exact stereo perspective Huber pixel reprojection cost + SE(3) pose-graph edge
/// cost + 2-DoF gravity cost for `pg` and `sba` (identical evaluation objective across all solvers).
#[must_use]
pub fn eval_perspective_huber_cost(
    pg: &PoseGraph,
    sba: &GlobalSparseBa,
    intr: PinholeRadTan,
    baseline_m: f64,
) -> (f64, f64) {
    let n = pg.node_count();
    let nodes = pg.nodes_slice();
    let (lms, obs) = sba.raw_landmarks_and_obs();
    let f_b = intr.fx() * baseline_m;
    let mut reproj_cost = 0.0_f64;
    for ob in obs {
        if ob.active == 0 {
            continue;
        }
        let kf = usize::from(ob.kf_idx);
        let li = usize::from(ob.lm_idx);
        if kf >= n || li >= lms.len() || lms[li].valid == 0 {
            continue;
        }
        let hk = usize::from(lms[li].host_kf);
        if hk >= n {
            continue;
        }
        let pw = if lms[li].pos_w.coords.iter().all(|v| v.is_finite())
            && lms[li].pos_w.coords.norm() > 1e-9
        {
            lms[li].pos_w
        } else {
            let ph = nalgebra::Point3::new(
                f64::from(lms[li].pt_in_host[0]),
                f64::from(lms[li].pt_in_host[1]),
                f64::from(lms[li].pt_in_host[2]),
            );
            nodes[hk].t_wc.transform_point(ph)
        };
        let pc = nodes[kf].t_wc.inverse().transform_point(pw).coords;
        if pc.z <= 0.15 {
            reproj_cost += 25.0;
            continue;
        }
        let u = intr.fx() * (pc.x / pc.z) + intr.cx();
        let v = intr.fy() * (pc.y / pc.z) + intr.cy();
        let du = u - f64::from(ob.u_l);
        let dv = v - f64::from(ob.v_l);
        let mut e2 = du * du + dv * dv;
        if ob.has_stereo != 0 {
            let dur = (u - f_b / pc.z) - f64::from(ob.u_r);
            e2 += dur * dur;
        }
        let e = e2.sqrt();
        reproj_cost += if e <= 2.0 { 0.5 * e2 } else { 2.0 * (e - 1.0) };
    }
    let mut edge_cost = 0.0_f64;
    for e in pg.edges_slice().iter().take(pg.edge_count()) {
        let i = usize::from(e.from_idx);
        let j = usize::from(e.to_idx);
        if i >= n || j >= n {
            continue;
        }
        let t_ij = nodes[i].t_wc.relative_to(&nodes[j].t_wc);
        let err = rp_domain::se3_log(&e.t_from_to.inverse().compose(&t_ij));
        let r2 = err[0] * err[0] + err[1] * err[1] + err[2] * err[2];
        let t2 = err[3] * err[3] + err[4] * err[4] + err[5] * err[5];
        edge_cost += 0.5 * (e.rot_weight * r2 + e.trans_weight * t2);
    }
    (reproj_cost, reproj_cost + edge_cost)
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix3, Point3, Vector3};
    use rp_domain::{PinholeRadTan, Pose3, TimestampNs};

    use crate::cert_ba_se3::{CertBaSe3Certifier, CertGateKind};
    use crate::global_sba::{GlobalSparseBa, SbaObs};
    use crate::pose_graph::PoseGraph;
    use crate::se3_ldlt::SparseRealSe3Ldlt;

    #[test]
    fn v22_load_from_global_sba_rejects_raw_duplicate_camera_obs() {
        let mut pg = PoseGraph::new();
        let p0 = Pose3::identity();
        let p1 = Pose3::from_rotation_matrix_and_translation(
            Matrix3::identity(),
            Vector3::new(0.25, 0.0, 0.0),
        )
        .ok()
        .unwrap_or_else(|| unreachable!());
        let _ = pg.add_node_with_gravity(0, TimestampNs::new(0), p0, None);
        let _ = pg.add_node_with_gravity(1, TimestampNs::new(1), p1, None);
        let mut sba = GlobalSparseBa::new();
        let lm_id = sba.register_landmark(0, Point3::new(0.0, 0.0, 2.5), Point3::new(0.0, 0.0, 2.5));
        assert!(sba.record_observation(0, lm_id, 376.0, 240.0, 355.0, true));
        assert!(sba.record_observation(1, lm_id, 326.0, 240.0, 305.0, true));
        // Bypass record_observation directly to test load_from_global_sba's defense-in-depth guard:
        let idx = sba.obs_count;
        sba.obs[idx] = SbaObs {
            kf_idx: 0,
            lm_idx: lm_id,
            u_l: 375.0,
            v_l: 240.0,
            u_r: 354.0,
            has_stereo: 1,
            active: 1,
        };
        sba.obs_count += 1;
        let mut ba = CertBaSe3Certifier::new();
        let mut ldlt = SparseRealSe3Ldlt::new();
        let cert = ba.certify_and_polish_stereo_ba_opts(
            &mut pg,
            &sba,
            PinholeRadTan::euroc_cam0_default(),
            0.11,
            &mut ldlt,
            0,
            true,
            true,
            false,
        );
        assert!(
            !cert.certified_global_optimal && cert.cert_gate_kind == CertGateKind::Uncertified,
            "Defense-in-depth duplicate camera observation guard MUST refuse certification: {cert:?}"
        );
    }

    #[test]
    fn v23_rejects_post_cap_duplicate_camera_0_1_2_3_4_4() {
        let mut pg = PoseGraph::new();
        for k in 0..5_usize {
            let pk = Pose3::from_rotation_matrix_and_translation(
                Matrix3::identity(),
                Vector3::new(0.1 * (k as f64), 0.0, 0.0),
            )
            .ok()
            .unwrap_or_else(|| unreachable!());
            let _ = pg.add_node_with_gravity(k as u64, TimestampNs::new(k as u64), pk, None);
        }
        let mut sba = GlobalSparseBa::new();
        let lm_id = sba.register_landmark(0, Point3::new(0.0, 0.0, 2.5), Point3::new(0.0, 0.0, 2.5));
        for k in 0..5_usize {
            let u = 376.0 - 10.0 * (k as f64);
            assert!(sba.record_observation(k, lm_id, u, 240.0, u - 21.0, true));
        }
        let idx = sba.obs_count;
        sba.obs[idx] = SbaObs {
            kf_idx: 4,
            lm_idx: lm_id,
            u_l: 336.0,
            v_l: 240.0,
            u_r: 315.0,
            has_stereo: 1,
            active: 1,
        };
        sba.obs_count += 1;
        let mut ba = CertBaSe3Certifier::new();
        let mut ldlt = SparseRealSe3Ldlt::new();
        let cert = ba.certify_and_polish_stereo_ba_opts(
            &mut pg,
            &sba,
            PinholeRadTan::euroc_cam0_default(),
            0.11,
            &mut ldlt,
            0,
            true,
            true,
            false,
        );
        assert!(
            !cert.certified_global_optimal && cert.cert_gate_kind == CertGateKind::Uncertified,
            "Production post-cap duplicate camera (0,1,2,3,4,4) MUST refuse: {cert:?}"
        );
    }
}
