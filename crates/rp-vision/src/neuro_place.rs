use nalgebra::{Point3, Vector3};
use rp_domain::{GrayImageBuf, PinholeRadTan, Pose3};

use crate::cert_pcm::PcmLoopFilter;
use crate::global_ba::ransac_gravity_2pt_or_kabsch_reproj;
use crate::neuro_cert::{FirewallVerdict, NeuroCertFirewall};
use crate::place_db::{LoopDetection, MAX_PLACE_FEATS, MAX_PLACE_KFS, PlaceKeyframe};
use crate::pnp::{StereoObservation, StereoPnpConfig, solve_stereo_pnp_gn};

pub const NEURO_PLACE_GRID_W: usize = 16;
pub const NEURO_PLACE_GRID_H: usize = 12;
pub const NEURO_PLACE_IN: usize = NEURO_PLACE_GRID_W * NEURO_PLACE_GRID_H;
pub const NEURO_PLACE_H1: usize = 64;
pub const NEURO_PLACE_DIM: usize = 32;
pub const NEURO_PLACE_W1_LEN: usize = NEURO_PLACE_H1 * NEURO_PLACE_IN;
pub const NEURO_PLACE_W2_LEN: usize = NEURO_PLACE_DIM * NEURO_PLACE_H1;
pub const NEURO_PLACE_PARAMS: usize =
    NEURO_PLACE_W1_LEN + NEURO_PLACE_H1 + NEURO_PLACE_W2_LEN + NEURO_PLACE_DIM;
pub const NEURO_PLACE_BYTES: usize = NEURO_PLACE_PARAMS * 4;

static NEURO_PLACE_W_BYTES: &[u8] = include_bytes!("neuro_place_w.bin");

/// Pure-Rust zero-allocation Self-Supervised Visual Place Recognition Encoder (`NeuroPlaceNet`).
///
/// Architecture: `16x12 (192)` zero-mean unit-variance spatial patch grid -> `64 [SiLU]` ->
/// `32 [L2-normalized]` (`14,432` frozen `f32` weights trained via self-supervised temporal
/// `InfoNCE` contrastive learning on 3 training flights with ZERO Ground-Truth pose access).
/// Runs in `~8 us/frame` with `0 B` runtime heap, `#![forbid(unsafe_code)]`, bit-exact `f32`.
#[derive(Debug, Clone)]
pub struct NeuroPlaceEncoder {
    pub(crate) w1: Vec<f32>,
    b1: [f32; NEURO_PLACE_H1],
    pub(crate) w2: Vec<f32>,
    b2: [f32; NEURO_PLACE_DIM],
}

impl Default for NeuroPlaceEncoder {
    fn default() -> Self {
        Self::from_embedded()
    }
}

impl NeuroPlaceEncoder {
    /// Decodes the compile-time embedded `neuro_place_w.bin` weight tensor (`0` unsafe, exact LE).
    #[must_use]
    pub fn from_embedded() -> Self {
        Self::from_le_bytes(NEURO_PLACE_W_BYTES)
    }

    #[must_use]
    pub fn from_le_bytes(bytes: &[u8]) -> Self {
        let mut w1 = vec![0.0_f32; NEURO_PLACE_W1_LEN];
        let mut b1 = [0.0_f32; NEURO_PLACE_H1];
        let mut w2 = vec![0.0_f32; NEURO_PLACE_W2_LEN];
        let mut b2 = [0.0_f32; NEURO_PLACE_DIM];
        if bytes.len() >= NEURO_PLACE_BYTES {
            let mut off = 0_usize;
            let mut read_f32 = |buf: &[u8]| -> f32 {
                let v = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                off += 4;
                if v.is_finite() { v } else { 0.0 }
            };
            for v in &mut w1 {
                *v = read_f32(bytes);
            }
            for v in &mut b1 {
                *v = read_f32(bytes);
            }
            for v in &mut w2 {
                *v = read_f32(bytes);
            }
            for v in &mut b2 {
                *v = read_f32(bytes);
            }
        }
        Self { w1, b1, w2, b2 }
    }

    /// Extracts a `16x12` zero-mean unit-variance photometric-invariant spatial grid (`0 B` heap).
    pub fn extract_grid_16x12(gray: &GrayImageBuf, out: &mut [f32; NEURO_PLACE_IN]) {
        let w = gray.width();
        let h = gray.height();
        let px = gray.as_slice();
        if w < NEURO_PLACE_GRID_W || h < NEURO_PLACE_GRID_H {
            out.fill(0.0);
            return;
        }
        let mut mean_all = 0.0_f32;
        for gy in 0..NEURO_PLACE_GRID_H {
            let y0 = (gy * h) / NEURO_PLACE_GRID_H;
            let y1 = (((gy + 1) * h) / NEURO_PLACE_GRID_H).max(y0 + 1);
            let sy = ((y1 - y0) / 4).max(1);
            for gx in 0..NEURO_PLACE_GRID_W {
                let x0 = (gx * w) / NEURO_PLACE_GRID_W;
                let x1 = (((gx + 1) * w) / NEURO_PLACE_GRID_W).max(x0 + 1);
                let sx = ((x1 - x0) / 4).max(1);
                let mut sum = 0_u32;
                let mut cnt = 0_u32;
                let mut y = y0;
                while y < y1 {
                    let row = y * w;
                    let mut x = x0;
                    while x < x1 {
                        sum += u32::from(px[row + x]);
                        cnt += 1;
                        x += sx;
                    }
                    y += sy;
                }
                let val = if cnt > 0 {
                    (sum as f32) / (cnt as f32)
                } else {
                    0.0
                };
                out[gy * NEURO_PLACE_GRID_W + gx] = val;
                mean_all += val;
            }
        }
        mean_all /= NEURO_PLACE_IN as f32;
        let mut var = 0.0_f32;
        for v in out.iter_mut() {
            *v -= mean_all;
            var += (*v) * (*v);
        }
        let inv_std = 1.0_f32 / (var / (NEURO_PLACE_IN as f32)).sqrt().max(4.0_f32);
        for v in out.iter_mut() {
            *v = (*v * inv_std).clamp(-3.5, 3.5);
        }
    }

    #[inline]
    fn silu(z: f32) -> f32 {
        z / (1.0 + (-z).exp())
    }

    /// Computes a deterministic L2-normalized 32-D neural place embedding (`0 B` runtime heap).
    #[must_use]
    pub fn encode_grid(&self, grid: &[f32; NEURO_PLACE_IN]) -> [f32; NEURO_PLACE_DIM] {
        let mut h1 = [0.0_f32; NEURO_PLACE_H1];
        for (i, hi) in h1.iter_mut().enumerate() {
            let mut acc = self.b1[i];
            let row = i * NEURO_PLACE_IN;
            for (j, &xj) in grid.iter().enumerate() {
                acc += self.w1[row + j] * xj;
            }
            *hi = Self::silu(acc);
        }
        let mut emb = [0.0_f32; NEURO_PLACE_DIM];
        let mut norm_sq = 0.0_f32;
        for (k, ek) in emb.iter_mut().enumerate() {
            let mut acc = self.b2[k];
            let row = k * NEURO_PLACE_H1;
            for (j, &hj) in h1.iter().enumerate() {
                acc += self.w2[row + j] * hj;
            }
            *ek = acc;
            norm_sq += acc * acc;
        }
        let inv_norm = 1.0_f32 / norm_sq.sqrt().max(1e-6_f32);
        for ek in &mut emb {
            *ek *= inv_norm;
        }
        emb
    }

    #[must_use]
    pub fn encode_image(&self, gray: &GrayImageBuf) -> [f32; NEURO_PLACE_DIM] {
        let mut grid = [0.0_f32; NEURO_PLACE_IN];
        Self::extract_grid_16x12(gray, &mut grid);
        self.encode_grid(&grid)
    }

    #[inline]
    #[must_use]
    pub fn cosine_sim(a: &[f32; NEURO_PLACE_DIM], b: &[f32; NEURO_PLACE_DIM]) -> f32 {
        let mut s = 0.0_f32;
        for i in 0..NEURO_PLACE_DIM {
            s += a[i] * b[i];
        }
        s
    }
}

/// Zero-allocation historical embedding ring for live neural visual place recognition (`256 KB`).
#[derive(Debug, Clone)]
pub struct NeuroVprRing {
    pub(crate) embs: Vec<[f32; NEURO_PLACE_DIM]>,
    pub(crate) pg_idxs: Vec<u16>,
    count: usize,
}

impl Default for NeuroVprRing {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuroVprRing {
    #[must_use]
    pub fn new() -> Self {
        Self {
            embs: vec![[0.0_f32; NEURO_PLACE_DIM]; MAX_PLACE_KFS],
            pg_idxs: vec![0_u16; MAX_PLACE_KFS],
            count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
    }

    pub fn push(&mut self, pg_idx: usize, emb: [f32; NEURO_PLACE_DIM]) {
        if self.count < MAX_PLACE_KFS {
            self.embs[self.count] = emb;
            self.pg_idxs[self.count] = pg_idx as u16;
            self.count += 1;
        }
    }

    /// Queries the highest-cosine-similarity historical keyframe at least `min_gap` PG nodes earlier.
    #[must_use]
    pub fn query_top_match(
        &self,
        cur_pg_idx: usize,
        emb: &[f32; NEURO_PLACE_DIM],
        min_gap: usize,
    ) -> Option<(usize, f32)> {
        let mut best_pg = usize::MAX;
        let mut best_sim = -2.0_f32;
        for i in 0..self.count {
            let old_pg = usize::from(self.pg_idxs[i]);
            if cur_pg_idx < old_pg + min_gap {
                continue;
            }
            let sim = NeuroPlaceEncoder::cosine_sim(&self.embs[i], emb);
            if sim > best_sim {
                best_sim = sim;
                best_pg = old_pg;
            }
        }
        (best_pg != usize::MAX).then_some((best_pg, best_sim))
    }
}

/// Pre-allocated zero-heap scratch buffers for live neural loop geometric verification.
#[derive(Debug, Clone)]
pub struct NeuroLoopVerifyScratch {
    pub match_obs: Vec<StereoObservation>,
    pub match_pairs: Vec<(Point3<f64>, Point3<f64>)>,
    pub pnp_mask: Vec<u8>,
}

impl Default for NeuroLoopVerifyScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuroLoopVerifyScratch {
    #[must_use]
    pub fn new() -> Self {
        Self {
            match_obs: Vec::with_capacity(MAX_PLACE_FEATS),
            match_pairs: Vec::with_capacity(MAX_PLACE_FEATS),
            pnp_mask: vec![0_u8; MAX_PLACE_FEATS],
        }
    }
}

/// Pre-allocated live neural loop proposal record (`0 B` heap) enabling independent offline
/// ground-truth TP/FP/grey-zone auditing of every production neural loop decision.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveNeuroProposalRecord {
    pub old_pg_idx: u16,
    pub cur_pg_idx: u16,
    pub accepted: bool,
    pub reject_stage: u8,
}

const MAX_LIVE_NEURO_LOG: usize = 2_048;

/// Live zero-allocation `NeuroPlaceNet` + `NeuroVprRing` engine embedded in `PlaceDb`.
#[derive(Debug, Clone)]
pub struct LiveNeuroPlaceEngine {
    pub encoder: NeuroPlaceEncoder,
    pub ring: NeuroVprRing,
    pub(crate) scratch: NeuroLoopVerifyScratch,
    pub proposal_log: Vec<LiveNeuroProposalRecord>,
}

impl Default for LiveNeuroPlaceEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveNeuroPlaceEngine {
    #[must_use]
    pub fn new() -> Self {
        Self {
            encoder: NeuroPlaceEncoder::from_embedded(),
            ring: NeuroVprRing::new(),
            scratch: NeuroLoopVerifyScratch::new(),
            proposal_log: Vec::with_capacity(MAX_LIVE_NEURO_LOG),
        }
    }

    pub fn reset(&mut self) {
        self.ring.reset();
        self.proposal_log.clear();
    }

    /// Encodes the live keyframe image (`~8 us`, `0 B` heap), optionally proposes a top-1 neural
    /// loop candidate when `allow_query` is true, verifies it geometrically with `0 B` heap, and
    /// gates it through `NeuroCertFirewall` Barriers 2 + 3 (`PCM` + gravity + stereo `PnP`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_and_maybe_propose_loop(
        &mut self,
        left_l0: &GrayImageBuf,
        cur_kf_idx: usize,
        cur_pg_idx: usize,
        min_gap: usize,
        allow_query: bool,
        keyframes: &[PlaceKeyframe],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        g_unit: Option<Vector3<f64>>,
        pcm: &mut PcmLoopFilter,
        firewall: &mut NeuroCertFirewall,
    ) -> Option<LoopDetection> {
        const LIVE_NEURO_MIN_COS_SIM: f32 = 0.90;
        let emb = self.encoder.encode_image(left_l0);
        let mut accepted_det = None;
        if allow_query
            && let Some((old_pg_idx, sim)) = self.ring.query_top_match(cur_pg_idx, &emb, min_gap)
            && sim >= LIVE_NEURO_MIN_COS_SIM
            && cur_kf_idx < keyframes.len()
            && let Some((old_kf_idx, old_kf)) = keyframes
                .iter()
                .enumerate()
                .find(|(_, kf)| usize::from(kf.pg_node_idx) == old_pg_idx)
        {
            let cur_kf = &keyframes[cur_kf_idx];
            let g_old = g_unit.map(|gu| old_kf.t_wc.rotation_matrix().transpose() * gu);
            let g_cur = g_unit.map(|gu| cur_kf.t_wc.rotation_matrix().transpose() * gu);
            if let Some((t_old_from_curr, inliers, reproj)) = verify_neural_loop_pair_with_scratch(
                old_kf,
                cur_kf,
                rect_intr,
                baseline_m,
                g_old,
                g_cur,
                &mut self.scratch,
            ) {
                let grav_cos = match (g_old, g_cur) {
                    (Some(go), Some(gc)) => go.dot(&(t_old_from_curr.rotation_matrix() * gc)),
                    _ => 1.0,
                };
                let verdict = firewall.gate_loop_proposal(
                    old_pg_idx,
                    cur_pg_idx,
                    t_old_from_curr,
                    inliers,
                    reproj,
                    grav_cos,
                    pcm,
                );
                firewall.record_live_neural_gate_outcome(verdict);
                let rej_stage = match verdict {
                    FirewallVerdict::Accepted => 0,
                    FirewallVerdict::RejectedKinematic => 1,
                    FirewallVerdict::RejectedEpipolarSchur => 2,
                    FirewallVerdict::RejectedPcmGnc | FirewallVerdict::RejectedDualCertificate => 3,
                };
                if self.proposal_log.len() < MAX_LIVE_NEURO_LOG {
                    self.proposal_log.push(LiveNeuroProposalRecord {
                        old_pg_idx: old_pg_idx as u16,
                        cur_pg_idx: cur_pg_idx as u16,
                        accepted: verdict == FirewallVerdict::Accepted,
                        reject_stage: rej_stage,
                    });
                }
                if verdict == FirewallVerdict::Accepted {
                    accepted_det = Some(LoopDetection {
                        old_kf_idx,
                        old_pg_node_idx: old_pg_idx,
                        old_kf_id: old_kf.kf_id,
                        t_old_from_curr,
                        inliers,
                        mean_reproj_px: reproj,
                        is_photometric: false,
                    });
                }
            } else {
                firewall.record_live_neural_geo_reject();
                if self.proposal_log.len() < MAX_LIVE_NEURO_LOG {
                    self.proposal_log.push(LiveNeuroProposalRecord {
                        old_pg_idx: old_pg_idx as u16,
                        cur_pg_idx: cur_pg_idx as u16,
                        accepted: false,
                        reject_stage: 2,
                    });
                }
            }
        }
        self.ring.push(cur_pg_idx, emb);
        accepted_det
    }
}

/// Real geometric 3D Stereo/Mono `PnP` RANSAC + Gravity verifier for a neural place-recognition
/// proposal `(old_kf, cur_kf)`. Computes the actual relative SE(3) transform `T_old_from_curr`
/// from stored 3D stereo-triangulated rBRIEF features (never uses `Pose3::identity()`).
#[must_use]
pub fn verify_neural_loop_pair(
    old_kf: &PlaceKeyframe,
    cur_kf: &PlaceKeyframe,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    g_old: Option<Vector3<f64>>,
    g_cur: Option<Vector3<f64>>,
) -> Option<(Pose3, usize, f64)> {
    let mut scratch = NeuroLoopVerifyScratch::new();
    verify_neural_loop_pair_with_scratch(
        old_kf,
        cur_kf,
        rect_intr,
        baseline_m,
        g_old,
        g_cur,
        &mut scratch,
    )
}

/// Zero-allocation version of `verify_neural_loop_pair` reusing pre-allocated scratch buffers.
#[must_use]
pub fn verify_neural_loop_pair_with_scratch(
    old_kf: &PlaceKeyframe,
    cur_kf: &PlaceKeyframe,
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    g_old: Option<Vector3<f64>>,
    g_cur: Option<Vector3<f64>>,
    scratch: &mut NeuroLoopVerifyScratch,
) -> Option<(Pose3, usize, f64)> {
    let old_n = usize::from(old_kf.feat_count);
    let cur_n = usize::from(cur_kf.feat_count);
    if old_n < 10 || cur_n < 10 {
        return None;
    }
    let f_b = rect_intr.fx() * baseline_m;
    scratch.match_obs.clear();
    scratch.match_pairs.clear();
    let mut cur_used = [false; MAX_PLACE_FEATS];

    for fi in 0..old_n {
        let fo = old_kf.feats[fi];
        if fo.pt_cam[2] <= 0.25 || fo.pt_cam[2] > 25.0 {
            continue;
        }
        let mut best_d = u32::MAX;
        let mut second_d = u32::MAX;
        let mut best_ci = usize::MAX;
        for (ci, &used) in cur_used.iter().enumerate().take(cur_n) {
            if used {
                continue;
            }
            let d = fo.desc.hamming_distance(&cur_kf.feats[ci].desc);
            if d < best_d {
                second_d = best_d;
                best_d = d;
                best_ci = ci;
            } else if d < second_d {
                second_d = d;
            }
        }
        if best_ci == usize::MAX
            || best_d > 72
            || (second_d < u32::MAX && (best_d as f32) > 0.92 * (second_d as f32))
        {
            continue;
        }
        let fc = cur_kf.feats[best_ci];
        if fc.pt_cam[2] <= 0.25 || fc.pt_cam[2] > 25.0 {
            continue;
        }
        cur_used[best_ci] = true;
        let p_old = Point3::new(
            f64::from(fo.pt_cam[0]),
            f64::from(fo.pt_cam[1]),
            f64::from(fo.pt_cam[2]),
        );
        let p_cur = Point3::new(
            f64::from(fc.pt_cam[0]),
            f64::from(fc.pt_cam[1]),
            f64::from(fc.pt_cam[2]),
        );
        let disp = f_b / p_cur.z;
        scratch.match_pairs.push((p_old, p_cur));
        scratch.match_obs.push(StereoObservation {
            landmark_idx: fi as u16,
            world_pt: p_old,
            u_left: f64::from(fc.u),
            v_left: f64::from(fc.v),
            u_right: f64::from(fc.u) - disp,
            has_stereo: true,
            weight: 1.0,
        });
    }
    if scratch.match_pairs.len() < 8 {
        return None;
    }

    // 2-pt gravity-aligned or 3-pt Kabsch RANSAC -> T_curr_from_old
    let seed = (old_kf.kf_id.wrapping_mul(31)) ^ cur_kf.kf_id ^ 0x9E37_79B9_7F4A_7C15;
    let t_curr_from_old_init = ransac_gravity_2pt_or_kabsch_reproj(
        &scratch.match_pairs,
        &scratch.match_obs,
        g_old,
        g_cur,
        None,
        rect_intr,
        baseline_m,
        seed,
    )?;

    // Guided SearchByProjection re-matching over all stored old/curr 3D rBRIEF features
    scratch.match_obs.clear();
    cur_used.fill(false);
    for fi in 0..old_n {
        let fo = old_kf.feats[fi];
        if fo.pt_cam[2] <= 0.25 || fo.pt_cam[2] > 25.0 {
            continue;
        }
        let p_old = Point3::new(
            f64::from(fo.pt_cam[0]),
            f64::from(fo.pt_cam[1]),
            f64::from(fo.pt_cam[2]),
        );
        let p_proj = t_curr_from_old_init.transform_point(p_old);
        if p_proj.z <= 0.25 {
            continue;
        }
        let Some((up, vp)) = rect_intr.project_pinhole(p_proj) else {
            continue;
        };
        let mut best_d = u32::MAX;
        let mut best_ci = usize::MAX;
        for (ci, &used) in cur_used.iter().enumerate().take(cur_n) {
            if used {
                continue;
            }
            let fc = cur_kf.feats[ci];
            let du = f64::from(fc.u) - up;
            let dv = f64::from(fc.v) - vp;
            if du * du + dv * dv > 24.0 * 24.0 {
                continue;
            }
            let d = fo.desc.hamming_distance(&fc.desc);
            if d < best_d {
                best_d = d;
                best_ci = ci;
            }
        }
        if best_ci == usize::MAX || best_d > 78 {
            continue;
        }
        let fc = cur_kf.feats[best_ci];
        if fc.pt_cam[2] <= 0.25 || fc.pt_cam[2] > 25.0 {
            continue;
        }
        cur_used[best_ci] = true;
        let disp = f_b / f64::from(fc.pt_cam[2]);
        scratch.match_obs.push(StereoObservation {
            landmark_idx: fi as u16,
            world_pt: p_old,
            u_left: f64::from(fc.u),
            v_left: f64::from(fc.v),
            u_right: f64::from(fc.u) - disp,
            has_stereo: true,
            weight: 1.0,
        });
    }
    let obs_len = scratch.match_obs.len();
    if obs_len < 12 {
        return None;
    }

    if scratch.pnp_mask.len() < obs_len {
        return None;
    }
    let mask = &mut scratch.pnp_mask[..obs_len];
    mask.fill(0);
    let pnp_cfg = StereoPnpConfig {
        max_iterations: 12,
        huber_delta_px: 2.0,
        chi2_mono_thresh: 5.991,
        chi2_stereo_thresh: 7.815,
        gyro_prior_weight: 0.0,
        min_inliers: 12,
    };
    let res = solve_stereo_pnp_gn(
        &scratch.match_obs,
        t_curr_from_old_init,
        rect_intr,
        baseline_m,
        None,
        pnp_cfg,
        mask,
    );
    if !res.valid || res.inlier_count < 12 || res.mean_reproj_px > 1.65 {
        return None;
    }
    let (span_u, span_v) = crate::parallel_world::inlier_uv_span(&scratch.match_obs, mask);
    if span_u < 65.0 && span_v < 65.0 {
        return None;
    }
    let t_old_from_curr = res.t_cam_from_world.inverse();
    if t_old_from_curr.translation().norm() > 4.5 {
        return None;
    }
    if let (Some(go), Some(gc)) = (g_old, g_cur) {
        let g_rot = t_old_from_curr.rotation_matrix() * gc;
        if go.dot(&g_rot) < 0.978 {
            return None;
        }
    }
    Some((t_old_from_curr, res.inlier_count, res.mean_reproj_px))
}
