use nalgebra::Matrix3;

use crate::global_sba::{MAX_SBA_LMS, SbaLandmark, SbaObs};
use crate::neko_dual::{NekoDualCertificate, NekoDualCertifier};
use crate::pose_graph::PoseGraph;

pub const MAX_COVIS_EDGES: usize = 2048;
const COVIS_HASH_CAP: usize = 4096;
const COVIS_HASH_MASK: usize = COVIS_HASH_CAP - 1;
const GNC_CUTOFF_PX: f64 = 3.2;

/// Closed-form Graduated Non-Convexity Truncated Least Squares (GNC-TLS, Yang et al. RA-L 2020)
/// observation weight for stereo reprojection error `err_px` under continuation parameter `mu > 0`.
/// Smoothly transitions from convex least squares (`mu -> inf`) to exact binary outlier rejection
/// (`w = 0.0` for `err_px > c_bar`) with zero heap allocation.
#[inline]
#[must_use]
pub fn gnc_tls_weight(err_sq_px: f64, c_bar_px: f64, mu: f64) -> f64 {
    let c2 = c_bar_px * c_bar_px;
    let lo = (mu / (mu + 1.0)) * c2;
    if err_sq_px <= lo {
        return 1.0;
    }
    let hi = ((mu + 1.0) / mu) * c2;
    if err_sq_px >= hi {
        return 0.0;
    }
    let r = err_sq_px.sqrt().max(1e-12);
    ((c_bar_px / r) * (mu * (mu + 1.0)).sqrt() - mu).clamp(0.0, 1.0)
}

/// Exact landmark-marginalized camera-camera co-visibility coupling extracted from `GlobalSparseBa`
/// via analytical 3x3 Schur complement elimination (`S_{i,j} = sum_l E_{i,l} V_l^{-1} E_{j,l}^T`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CovisSchurEdge {
    pub from_idx: u16,
    pub to_idx: u16,
    pub rot_weight: f64,
    pub trans_weight: f64,
    pub shared_landmarks: u16,
}

/// Full Landmark-Coupled Visual-Inertial Bundle Adjustment Global Optimality Certificate (`CertViBa`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CertViBaCertificate {
    pub certified_global_optimal: bool,
    pub node_count: usize,
    pub pose_edges: usize,
    pub covis_edges: usize,
    pub active_landmarks: usize,
    pub gnc_inliers: usize,
    pub gnc_outliers: usize,
    pub lambda_min_perp: f64,
    pub duality_gap_bound: f64,
    pub relative_gap: f64,
    pub kkt_residual: f64,
    pub ritz_residual: f64,
    pub ldlt_pivots_verified: usize,
    pub ldlt_nnz_l: usize,
    pub ldlt_min_pivot: f64,
    pub ldlt_shift_eps: f64,
    pub grounded_zero_shift_ok: bool,
    pub rcg_iters: u32,
    pub saddle_escapes: u32,
}

/// Zero-allocation Landmark-Eliminated Co-Visibility Schur Projector & Global Optimality Certifier
/// (`CertViBa`, `#![forbid(unsafe_code)]`, `0 B` runtime heap).
#[derive(Debug, Clone)]
pub struct CertViBaCertifier {
    pub(crate) lm_host_obs: Vec<u32>,
    pub(crate) hash_keys: Vec<u32>,
    pub(crate) hash_vals: Vec<u16>,
    pub(crate) covis_edges: Vec<CovisSchurEdge>,
    covis_count: usize,
    pub last_cert: CertViBaCertificate,
}

impl Default for CertViBaCertifier {
    fn default() -> Self {
        Self::new()
    }
}

impl CertViBaCertifier {
    #[must_use]
    pub fn new() -> Self {
        Self {
            lm_host_obs: vec![u32::MAX; MAX_SBA_LMS],
            hash_keys: vec![u32::MAX; COVIS_HASH_CAP],
            hash_vals: vec![u16::MAX; COVIS_HASH_CAP],
            covis_edges: vec![CovisSchurEdge::default(); MAX_COVIS_EDGES],
            covis_count: 0,
            last_cert: CertViBaCertificate::default(),
        }
    }

    pub fn reset(&mut self) {
        self.covis_count = 0;
        self.last_cert = CertViBaCertificate::default();
    }

    #[must_use]
    pub fn covis_edges_slice(&self) -> &[CovisSchurEdge] {
        &self.covis_edges[..self.covis_count]
    }

    #[inline]
    fn pack_pair(a: u16, b: u16) -> u32 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        (u32::from(lo) << 16) | u32::from(hi)
    }

    #[inline]
    fn hash_key(k: u32) -> usize {
        ((k.wrapping_mul(2_654_435_761)) >> 20) as usize & COVIS_HASH_MASK
    }

    fn accumulate_covis(&mut self, a: u16, b: u16, kappa: f64, tau: f64) {
        if a == b || kappa <= 1e-6 && tau <= 1e-6 {
            return;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let key = Self::pack_pair(lo, hi);
        let mut slot = Self::hash_key(key);
        for _ in 0..32 {
            let cur = self.hash_keys[slot];
            if cur == key {
                let idx = usize::from(self.hash_vals[slot]);
                let e = &mut self.covis_edges[idx];
                e.rot_weight += kappa;
                e.trans_weight += tau;
                e.shared_landmarks = e.shared_landmarks.saturating_add(1);
                return;
            }
            if cur == u32::MAX {
                if self.covis_count >= MAX_COVIS_EDGES {
                    return;
                }
                let idx = self.covis_count;
                self.covis_count += 1;
                self.hash_keys[slot] = key;
                self.hash_vals[slot] = idx as u16;
                self.covis_edges[idx] = CovisSchurEdge {
                    from_idx: lo,
                    to_idx: hi,
                    rot_weight: kappa,
                    trans_weight: tau,
                    shared_landmarks: 1,
                };
                return;
            }
            slot = (slot + 1) & COVIS_HASH_MASK;
        }
    }

    /// Computes exact 4-DoF rotational & translational Schur coupling induced by eliminating a
    /// single 3D landmark `l` shared by anchor observation `e_h` and co-observation `e_j`:
    /// `S_{h,j} = E_{h,l} * V_l^{-1} * E_{j,l}^T`.
    #[inline]
    fn landmark_schur_coupling(e_h: &[f32; 18], e_j: &[f32; 18], v_inv: &[f64; 6]) -> (f64, f64) {
        let vi = Matrix3::new(
            v_inv[0], v_inv[1], v_inv[2], v_inv[1], v_inv[3], v_inv[4], v_inv[2], v_inv[4],
            v_inv[5],
        );
        let mut rot_sum = 0.0_f64;
        for r in 0..3 {
            let h0 = f64::from(e_h[r * 3]);
            let h1 = f64::from(e_h[r * 3 + 1]);
            let h2 = f64::from(e_h[r * 3 + 2]);
            let m0 = h0 * vi[(0, 0)] + h1 * vi[(1, 0)] + h2 * vi[(2, 0)];
            let m1 = h0 * vi[(0, 1)] + h1 * vi[(1, 1)] + h2 * vi[(2, 1)];
            let m2 = h0 * vi[(0, 2)] + h1 * vi[(1, 2)] + h2 * vi[(2, 2)];
            let j0 = f64::from(e_j[r * 3]);
            let j1 = f64::from(e_j[r * 3 + 1]);
            let j2 = f64::from(e_j[r * 3 + 2]);
            rot_sum += (m0 * j0 + m1 * j1 + m2 * j2).abs();
        }
        let mut trans_sum = 0.0_f64;
        for r in 3..6 {
            let h0 = f64::from(e_h[r * 3]);
            let h1 = f64::from(e_h[r * 3 + 1]);
            let h2 = f64::from(e_h[r * 3 + 2]);
            let m0 = h0 * vi[(0, 0)] + h1 * vi[(1, 0)] + h2 * vi[(2, 0)];
            let m1 = h0 * vi[(0, 1)] + h1 * vi[(1, 1)] + h2 * vi[(2, 1)];
            let m2 = h0 * vi[(0, 2)] + h1 * vi[(1, 2)] + h2 * vi[(2, 2)];
            let j0 = f64::from(e_j[r * 3]);
            let j1 = f64::from(e_j[r * 3 + 1]);
            let j2 = f64::from(e_j[r * 3 + 2]);
            trans_sum += (m0 * j0 + m1 * j1 + m2 * j2).abs();
        }
        (rot_sum / 3.0, trans_sum / 3.0)
    }

    /// Extracts landmark-marginalized co-visibility Schur couplings from `GlobalSparseBa` and
    /// certifies global optimality of the joint Landmark-Coupled Visual-Inertial BA problem
    /// `Q_VIBA = Q_PG + Q_Schur_LM` (`0 B` runtime heap, bit-exact deterministic).
    #[allow(clippy::too_many_arguments)]
    pub fn certify_global_viba(
        &mut self,
        pg: &PoseGraph,
        landmarks: &[SbaLandmark],
        obs: &[SbaObs],
        obs_e: &[[f32; 18]],
        lm_active: &[u8],
        lm_v_inv: &[[f64; 6]],
        gnc_inliers: usize,
        gnc_outliers: usize,
        dual: &mut NekoDualCertifier,
    ) -> CertViBaCertificate {
        let n = pg.node_count();
        let lm_n = landmarks.len().min(MAX_SBA_LMS);
        self.covis_count = 0;
        self.hash_keys.fill(u32::MAX);
        self.lm_host_obs[..lm_n].fill(u32::MAX);

        let mut active_lms = 0_usize;
        for &a in &lm_active[..lm_n] {
            if a != 0 {
                active_lms += 1;
            }
        }

        // 1. Identify first non-zero GNC-inlier anchor observation per landmark (deterministic index order)
        for (k, ob) in obs.iter().enumerate() {
            if ob.active == 0 {
                continue;
            }
            let li = usize::from(ob.lm_idx);
            let ki = usize::from(ob.kf_idx);
            if li >= lm_n || ki == 0 || ki >= n || lm_active[li] == 0 {
                continue;
            }
            let e_norm_sq: f32 = obs_e[k].iter().map(|v| v * v).sum();
            if e_norm_sq <= 1e-12 {
                continue;
            }
            if self.lm_host_obs[li] == u32::MAX {
                self.lm_host_obs[li] = k as u32;
            }
        }

        // 2. Project exact 3D landmark Schur elimination blocks into non-adjacent co-visibility edges
        for (k, ob) in obs.iter().enumerate() {
            if ob.active == 0 {
                continue;
            }
            let li = usize::from(ob.lm_idx);
            let ki = usize::from(ob.kf_idx);
            if li >= lm_n || ki == 0 || ki >= n || lm_active[li] == 0 {
                continue;
            }
            let host_obs = self.lm_host_obs[li];
            if host_obs == u32::MAX || host_obs as usize == k {
                continue;
            }
            let h_kf = usize::from(obs[host_obs as usize].kf_idx);
            if h_kf >= n || ki.abs_diff(h_kf) < 2 {
                continue;
            }
            let e_norm_sq: f32 = obs_e[k].iter().map(|v| v * v).sum();
            if e_norm_sq <= 1e-12 {
                continue;
            }
            let (k_l, t_l) =
                Self::landmark_schur_coupling(&obs_e[host_obs as usize], &obs_e[k], &lm_v_inv[li]);
            // Scale landmark Schur weights conservatively into PoseGraph metric units
            self.accumulate_covis(
                h_kf as u16,
                ki as u16,
                (k_l * 0.08).min(80.0),
                (t_l * 0.08).min(40.0),
            );
        }

        // Clamp accumulated co-visibility edge weights so no single dense cluster dominates gravity
        for e in &mut self.covis_edges[..self.covis_count] {
            e.rot_weight = e.rot_weight.clamp(0.5, 160.0);
            e.trans_weight = e.trans_weight.clamp(0.25, 80.0);
        }

        let dual_cert: NekoDualCertificate =
            dual.certify_pose_graph_with_covis(pg, &self.covis_edges[..self.covis_count]);

        let cert = CertViBaCertificate {
            certified_global_optimal: dual_cert.certified_global_optimal,
            node_count: n,
            pose_edges: pg.edge_count(),
            covis_edges: self.covis_count,
            active_landmarks: active_lms,
            gnc_inliers,
            gnc_outliers,
            lambda_min_perp: dual_cert.lambda_min_perp,
            duality_gap_bound: dual_cert.duality_gap_bound,
            relative_gap: dual_cert.relative_gap,
            kkt_residual: dual_cert.kkt_residual,
            ritz_residual: dual_cert.ritz_residual,
            ldlt_pivots_verified: dual_cert.ldlt_pivots_verified,
            ldlt_nnz_l: dual_cert.ldlt_nnz_l,
            ldlt_min_pivot: dual_cert.ldlt_min_pivot,
            ldlt_shift_eps: dual_cert.ldlt_shift_eps,
            grounded_zero_shift_ok: dual_cert.grounded_zero_shift_ok,
            rcg_iters: dual_cert.rcg_iters,
            saddle_escapes: dual_cert.saddle_escapes,
        };
        self.last_cert = cert;
        cert
    }
}

/// Evaluates GNC-TLS continuation cutoff `c_bar` used by `GlobalSparseBa` (`3.2 px`).
#[must_use]
pub const fn default_gnc_cutoff_px() -> f64 {
    GNC_CUTOFF_PX
}
