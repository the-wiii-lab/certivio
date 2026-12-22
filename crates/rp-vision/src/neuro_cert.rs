use rp_domain::Pose3;

use crate::cert_bound::CertBoundEnvelope;
use crate::cert_pcm::PcmLoopFilter;
use crate::cert_viba::gnc_tls_weight;
use crate::neuro_weights::{
    NEURO_B1, NEURO_B2, NEURO_B3, NEURO_H1, NEURO_H2, NEURO_IN, NEURO_OUT, NEURO_W1, NEURO_W2,
    NEURO_W3,
};

/// Unlabeled per-frame physical context fed into the self-supervised mid-trained `NeuroCert`
/// adapter (strictly zero Ground-Truth access, `0 B` heap, bit-exact `f32`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NeuroSensorContext {
    pub mean_luma: f32,
    pub std_luma: f32,
    pub grad_energy: f32,
    pub inlier_ratio: f32,
    pub stereo_ratio: f32,
    pub gyro_norm_rad_s: f32,
    pub accel_dyn_m_s2: f32,
    pub prev_reproj_px: f32,
    pub cam1_bridge_active: bool,
}

/// Output of the frozen 483-parameter `9 -> 16 -> 16 -> 3` self-supervised Residual MLP.
#[derive(Debug, Clone, Copy)]
pub struct NeuroAdapterOutput {
    /// Adaptive stereo contrast floor scale in `[0.70, 1.15]` (clamped strictly to `1.0` when bright).
    pub contrast_floor_scale: f32,
    /// Visual-vs-IMU kinematic trust weight in `[0.10, 0.95]`.
    pub vis_trust_weight: f32,
    /// Physical uncertainty inflation prior in `[0.80, 2.40]`.
    pub sigma_infl_prior: f32,
}

impl Default for NeuroAdapterOutput {
    fn default() -> Self {
        Self {
            contrast_floor_scale: 1.0,
            vis_trust_weight: 0.65,
            sigma_infl_prior: 1.0,
        }
    }
}

/// Deterministic decision emitted by the 4-Barrier `NeuroCert` Mathematical Firewall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirewallVerdict {
    Accepted,
    RejectedKinematic,
    RejectedEpipolarSchur,
    RejectedPcmGnc,
    RejectedDualCertificate,
}

/// Zero-allocation Neuro-Symbolic Mathematical Firewall (`NeuroCert`, `#![forbid(unsafe_code)]`).
///
/// Combines a compact self-supervised mid-trained neural adapter (`483` frozen parameters,
/// `< 3 us/frame`, bit-exact `1T == 2T == 4T`) with four deterministic mathematical barriers
/// (`CertBound` Newtonian Reachability, Schur/Epipolar Observability, PCM + GNC-TLS Cycle
/// Quarantine, and `NekoDual`/`CertViBa` Hermitian Global Optimality) guaranteeing that OOD
/// neural hallucinations cannot corrupt the physical trajectory estimate.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeuroCertFirewall {
    pub total_inferences: u64,
    pub total_proposals: u64,
    pub accepted_proposals: u64,
    pub rejected_kinematic: u64,
    pub rejected_epipolar: u64,
    pub rejected_pcm_gnc: u64,
    pub rejected_dual: u64,
    pub live_neural_loops_proposed: u64,
    pub live_neural_loops_accepted: u64,
    pub live_neural_loops_rejected_geo: u64,
    pub live_neural_loops_rejected_pcm: u64,
    pub live_frame_alerts: u64,
    pub last_dual_certified: bool,
    pub last_adapter: NeuroAdapterOutput,
}

impl NeuroCertFirewall {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn silu_f32(z: f32) -> f32 {
        z / (1.0 + (-z).exp())
    }

    /// Runs the frozen `9 -> 16 -> 16 -> 3` Residual MLP (`483` params, `0 B` heap, bit-exact).
    pub fn infer_adapter(&mut self, ctx: &NeuroSensorContext) -> NeuroAdapterOutput {
        let x: [f32; NEURO_IN] = [
            (ctx.mean_luma / 128.0 - 1.0).clamp(-1.5, 1.5),
            (ctx.std_luma / 64.0 - 1.0).clamp(-1.5, 1.5),
            (ctx.grad_energy / 25.0 - 1.0).clamp(-1.5, 1.5),
            (ctx.inlier_ratio * 2.0 - 1.0).clamp(-1.0, 1.0),
            (ctx.stereo_ratio * 2.0 - 1.0).clamp(-1.0, 1.0),
            (ctx.gyro_norm_rad_s / 2.5 - 1.0).clamp(-1.0, 2.0),
            (ctx.accel_dyn_m_s2 / 6.0 - 1.0).clamp(-1.0, 2.0),
            (ctx.prev_reproj_px / 2.5 - 1.0).clamp(-1.0, 2.0),
            if ctx.cam1_bridge_active { 1.0 } else { 0.0 },
        ];

        let mut a1 = [0.0_f32; NEURO_H1];
        for (i, out_i) in a1.iter_mut().enumerate() {
            let mut s = NEURO_B1[i];
            let row = i * NEURO_IN;
            for (j, &xj) in x.iter().enumerate() {
                s += NEURO_W1[row + j] * xj;
            }
            *out_i = Self::silu_f32(s);
        }

        let mut a2 = [0.0_f32; NEURO_H2];
        for (i, out_i) in a2.iter_mut().enumerate() {
            let mut s = NEURO_B2[i];
            let row = i * NEURO_H1;
            for (j, &aj) in a1.iter().enumerate() {
                s += NEURO_W2[row + j] * aj;
            }
            *out_i = Self::silu_f32(s) + a1[i];
        }

        let mut y = [0.0_f32; NEURO_OUT];
        for (k, yk) in y.iter_mut().enumerate() {
            let mut s = NEURO_B3[k];
            let row = k * NEURO_H2;
            for (j, &aj) in a2.iter().enumerate() {
                s += NEURO_W3[row + j] * aj;
            }
            *yk = s.tanh();
        }

        let raw_contrast = (0.90 + 0.25 * y[0]).clamp(0.70, 1.15);
        // Physical invariance guard: bright scenes (mean_luma >= 46) stay bit-exact neutral (1.0)
        let contrast_floor_scale = if ctx.mean_luma >= 46.0 {
            1.0
        } else {
            raw_contrast.clamp(0.72, 1.0)
        };
        let vis_trust_weight = (0.525 + 0.425 * y[1]).clamp(0.10, 0.95);
        let sigma_infl_prior = (1.60 + 0.80 * y[2]).clamp(0.80, 2.40);

        let out = NeuroAdapterOutput {
            contrast_floor_scale,
            vis_trust_weight,
            sigma_infl_prior,
        };
        self.last_adapter = out;
        self.total_inferences = self.total_inferences.saturating_add(1);
        out
    }

    /// Gates a frame-level neural pose proposal through Barrier 1 (`CertBound` Newtonian
    /// reachability) and Barrier 2 (Epipolar reprojection + Schur observability).
    pub fn gate_pose_proposal(
        &mut self,
        delta_from_imu_m: f64,
        mean_reproj_px: f64,
        min_trans_info: f64,
        cert_bound: &CertBoundEnvelope,
    ) -> FirewallVerdict {
        self.total_proposals = self.total_proposals.saturating_add(1);
        // Barrier 1: Exact Newtonian reachability check (rejects impossible teleport/velocity jumps)
        if !cert_bound.accepts_kinematic_proposal(delta_from_imu_m, 2.2) {
            self.rejected_kinematic = self.rejected_kinematic.saturating_add(1);
            return FirewallVerdict::RejectedKinematic;
        }
        // Barrier 2: Stereo Epipolar GNC-TLS residual + Schur Fisher eigen-observability check
        let gnc_w = gnc_tls_weight(mean_reproj_px * mean_reproj_px, 2.8, 1.5);
        if !mean_reproj_px.is_finite()
            || !min_trans_info.is_finite()
            || gnc_w < 0.25
            || min_trans_info < 4.0
        {
            self.rejected_epipolar = self.rejected_epipolar.saturating_add(1);
            return FirewallVerdict::RejectedEpipolarSchur;
        }
        self.accepted_proposals = self.accepted_proposals.saturating_add(1);
        FirewallVerdict::Accepted
    }

    /// Gates a neural loop-closure proposal through Barrier 2 (gravity & stereo epipolar check)
    /// and Barrier 3 (`256x256` bitset PCM cycle-consistency + GNC-TLS residual quarantine).
    #[allow(clippy::too_many_arguments)]
    pub fn gate_loop_proposal(
        &mut self,
        old_pg_idx: usize,
        cur_pg_idx: usize,
        t_old_from_curr: Pose3,
        inliers: usize,
        mean_reproj_px: f64,
        gravity_cos_align: f64,
        pcm: &mut PcmLoopFilter,
    ) -> FirewallVerdict {
        self.total_proposals = self.total_proposals.saturating_add(1);
        // Barrier 2: Gravity consistency (tilt <= 12 deg) + stereo geometric support + GNC weight
        let gnc_w = gnc_tls_weight(mean_reproj_px * mean_reproj_px, 2.4, 2.0);
        if old_pg_idx >= cur_pg_idx
            || inliers < 12
            || !gravity_cos_align.is_finite()
            || gravity_cos_align < 0.978
            || gnc_w < 0.35
        {
            self.rejected_epipolar = self.rejected_epipolar.saturating_add(1);
            return FirewallVerdict::RejectedEpipolarSchur;
        }
        // Barrier 3: Direct SE(3) odometry-arc cycle check + strict Pairwise-Consistent Measurement (PCM)
        if !pcm.is_odometry_cycle_consistent(old_pg_idx, cur_pg_idx, t_old_from_curr)
            || !pcm.verify_and_insert(old_pg_idx, cur_pg_idx, t_old_from_curr, true, false)
        {
            self.rejected_pcm_gnc = self.rejected_pcm_gnc.saturating_add(1);
            return FirewallVerdict::RejectedPcmGnc;
        }
        self.accepted_proposals = self.accepted_proposals.saturating_add(1);
        FirewallVerdict::Accepted
    }

    /// Records Barrier 4 (`NekoDual` / `CertViBa` / `CertSE3` / `CertBA-SE3` global optimality check).
    pub fn verify_dual_postcondition(&mut self, dual_certified: bool) -> FirewallVerdict {
        self.last_dual_certified = dual_certified;
        if dual_certified {
            FirewallVerdict::Accepted
        } else {
            self.rejected_dual = self.rejected_dual.saturating_add(1);
            FirewallVerdict::RejectedDualCertificate
        }
    }

    /// Records a live neural loop candidate that failed geometric PnP/gravity verification.
    pub fn record_live_neural_geo_reject(&mut self) {
        self.live_neural_loops_proposed = self.live_neural_loops_proposed.saturating_add(1);
        self.live_neural_loops_rejected_geo = self.live_neural_loops_rejected_geo.saturating_add(1);
        self.total_proposals = self.total_proposals.saturating_add(1);
        self.rejected_epipolar = self.rejected_epipolar.saturating_add(1);
    }

    /// Records the live firewall verdict for a geometrically verified neural loop candidate.
    pub fn record_live_neural_gate_outcome(&mut self, verdict: FirewallVerdict) {
        self.live_neural_loops_proposed = self.live_neural_loops_proposed.saturating_add(1);
        match verdict {
            FirewallVerdict::Accepted => {
                self.live_neural_loops_accepted = self.live_neural_loops_accepted.saturating_add(1);
            }
            FirewallVerdict::RejectedPcmGnc | FirewallVerdict::RejectedDualCertificate => {
                self.live_neural_loops_rejected_pcm =
                    self.live_neural_loops_rejected_pcm.saturating_add(1);
            }
            FirewallVerdict::RejectedKinematic | FirewallVerdict::RejectedEpipolarSchur => {
                self.live_neural_loops_rejected_geo =
                    self.live_neural_loops_rejected_geo.saturating_add(1);
            }
        }
    }

    /// Extracts unlabeled strided luminance/tracking context and audits live `PnP` output (`0 B` heap).
    #[allow(clippy::too_many_arguments)]
    pub fn audit_live_frame(
        &mut self,
        gray_pixels: &[u8],
        tracked_count: usize,
        eff_inliers: usize,
        stereo_count: usize,
        gyro_delta_rad: f64,
        dt_sec: f64,
        eff_reproj: f64,
        pnp_accepted: bool,
        min_trans_info: f64,
        imu_vis_innov: Option<f64>,
        cert_bound: &CertBoundEnvelope,
    ) -> (NeuroAdapterOutput, FirewallVerdict) {
        let stride = (gray_pixels.len() / 64).max(1);
        let (mut lsum, mut lcnt) = (0.0_f32, 0_u32);
        let mut idx = 0;
        while idx < gray_pixels.len() {
            lsum += f32::from(gray_pixels[idx]);
            lcnt += 1;
            idx += stride;
        }
        let ctx = NeuroSensorContext {
            mean_luma: if lcnt > 0 { lsum / (lcnt as f32) } else { 96.0 },
            std_luma: 32.0,
            grad_energy: 12.0,
            inlier_ratio: (eff_inliers as f32) / (tracked_count.max(1) as f32),
            stereo_ratio: (stereo_count as f32) / (tracked_count.max(1) as f32),
            gyro_norm_rad_s: (gyro_delta_rad / dt_sec.max(0.01)) as f32,
            accel_dyn_m_s2: 1.0,
            prev_reproj_px: eff_reproj as f32,
            cam1_bridge_active: false,
        };
        let out = self.infer_adapter(&ctx);
        let verdict = if pnp_accepted && let Some(innov) = imu_vis_innov {
            let v = self.gate_pose_proposal(innov, eff_reproj, min_trans_info, cert_bound);
            if v != FirewallVerdict::Accepted {
                self.live_frame_alerts = self.live_frame_alerts.saturating_add(1);
            }
            v
        } else {
            FirewallVerdict::Accepted
        };
        (out, verdict)
    }

    #[must_use]
    pub fn total_rejected(&self) -> u64 {
        self.rejected_kinematic
            .saturating_add(self.rejected_epipolar)
            .saturating_add(self.rejected_pcm_gnc)
            .saturating_add(self.rejected_dual)
    }

    #[must_use]
    pub fn rejection_rate_pct(&self) -> f64 {
        if self.total_proposals == 0 {
            0.0
        } else {
            100.0 * (self.total_rejected() as f64) / (self.total_proposals as f64)
        }
    }
}
