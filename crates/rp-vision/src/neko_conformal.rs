/// Zero-allocation Online Adaptive Conformal Inference (ACI) Safety Envelope (`NekoConformal`).
///
/// Combines local visual Schur Fisher geometry (`min_trans_info` + observed frame `mean_reproj_px`)
/// with a causal, zero-GT self-supervised cross-modal Visual-vs-IMU innovation non-conformity
/// stream (`||p_vis - p_imu||_2`) inside a fixed 128-frame ring buffer (`0` heap allocs,
/// `#![forbid(unsafe_code)]`, bit-exact deterministic).
///
/// By the Online Adaptive Conformal Inference theorem (Gibbs & Candès 2021), updating the
/// miscoverage target `alpha_{t+1} = clamp(alpha_t + eta * (alpha_target - err_t))` yields
/// distribution-free finite-sample long-run coverage `P(e_t <= R_95(t)) -> 1 - alpha_target`
/// even under severe non-stationary motion blur or aggressive rotations.
pub const CONFORMAL_WINDOW: usize = 128;
const CHI2_3_95: f64 = 7.814_727_903_251_179;
const SQRT_CHI2_3_95: f64 = 2.795_483_482_915_107;
const SQRT_2_CHI2_3_95: f64 = 3.953_410_664_185_813;
const TARGET_ALPHA: f64 = 0.05;
const ACI_STEP: f64 = 0.015;
const HIST_BINS: usize = 256;
const HIST_MIN_M: f64 = 5.0e-4;
const HIST_MAX_M: f64 = 5.0;

#[derive(Debug, Clone, Copy)]
pub struct NekoConformalEnvelope {
    scores: [f64; CONFORMAL_WINDOW],
    head: usize,
    count: usize,
    pub alpha_t: f64,
    pub gamma_t: f64,
    pub last_sigma_m: f64,
    pub last_radius_95_m: f64,
    pub total_predictions: u64,
    pub self_sup_samples: u64,
    pub self_sup_covered: u64,
    pub gamma_sum: f64,
    pub gamma_min: f64,
    pub gamma_max: f64,
    sigma_hist: [u32; HIST_BINS],
}

impl Default for NekoConformalEnvelope {
    fn default() -> Self {
        Self {
            scores: [0.0; CONFORMAL_WINDOW],
            head: 0,
            count: 0,
            alpha_t: TARGET_ALPHA,
            gamma_t: 1.0,
            last_sigma_m: 0.0,
            last_radius_95_m: 0.0,
            total_predictions: 0,
            self_sup_samples: 0,
            self_sup_covered: 0,
            gamma_sum: 0.0,
            gamma_min: f64::INFINITY,
            gamma_max: 0.0,
            sigma_hist: [0; HIST_BINS],
        }
    }
}

impl NekoConformalEnvelope {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn hist_bin(val_m: f64) -> usize {
        let log_min = HIST_MIN_M.ln();
        let log_span = HIST_MAX_M.ln() - log_min;
        let t = ((val_m.clamp(HIST_MIN_M, HIST_MAX_M).ln() - log_min) / log_span).clamp(0.0, 1.0);
        (t * ((HIST_BINS - 1) as f64)).round() as usize
    }

    #[inline]
    fn bin_center_mm(bin: usize) -> f64 {
        let log_min = HIST_MIN_M.ln();
        let log_span = HIST_MAX_M.ln() - log_min;
        let t = (bin as f64) / ((HIST_BINS - 1) as f64);
        (log_min + t * log_span).exp() * 1000.0
    }

    /// Emits a strictly causal conformalized `(sigma_cert_m, safety_radius_95_m)` BEFORE observing
    /// the current frame's cross-modal innovation, then updates the ACI quantile state (`0` allocs).
    pub fn predict_and_update(
        &mut self,
        pnp_accepted: bool,
        degeneracy_active: bool,
        min_trans_info: f64,
        mean_reproj_px: f64,
        imu_vis_innovation_m: Option<f64>,
    ) -> (f64, f64) {
        let eff_sigma_px = mean_reproj_px.clamp(0.85, 4.5);
        let raw_sigma_m = if pnp_accepted && min_trans_info > 1e-3 && min_trans_info.is_finite() {
            let base = eff_sigma_px / min_trans_info.sqrt();
            if degeneracy_active {
                (base * 1.35).clamp(2.0e-3, HIST_MAX_M)
            } else {
                base.clamp(2.0e-3, HIST_MAX_M)
            }
        } else {
            HIST_MAX_M
        };

        // 1. Causal prediction emitted using ONLY past conformal multiplier gamma_t
        let sigma_cert = if pnp_accepted {
            (self.gamma_t * raw_sigma_m).clamp(2.0e-3, HIST_MAX_M)
        } else {
            f64::INFINITY
        };
        let radius_95 = if sigma_cert.is_finite() {
            SQRT_2_CHI2_3_95 * sigma_cert
        } else {
            f64::INFINITY
        };

        self.last_sigma_m = sigma_cert;
        self.last_radius_95_m = radius_95;
        if sigma_cert.is_finite() {
            self.total_predictions = self.total_predictions.saturating_add(1);
            self.gamma_sum += self.gamma_t;
            if self.gamma_t < self.gamma_min {
                self.gamma_min = self.gamma_t;
            }
            if self.gamma_t > self.gamma_max {
                self.gamma_max = self.gamma_t;
            }
            let b = Self::hist_bin(sigma_cert);
            self.sigma_hist[b] = self.sigma_hist[b].saturating_add(1);
        }

        // 2. Causal zero-GT self-supervised ACI update using independent IMU-vs-Vision innovation
        if pnp_accepted
            && !degeneracy_active
            && let Some(innov_m) = imu_vis_innovation_m
            && innov_m.is_finite()
            && innov_m >= 0.0
        {
            self.self_sup_samples = self.self_sup_samples.saturating_add(1);
            let covered = innov_m <= radius_95;
            if covered {
                self.self_sup_covered = self.self_sup_covered.saturating_add(1);
            }
            let err = if covered { 0.0 } else { 1.0 };
            self.alpha_t = (self.alpha_t + ACI_STEP * (TARGET_ALPHA - err)).clamp(0.004, 0.25);

            // Normalized non-conformity score (ratio of cross-modal innovation to base 1-step sigma)
            let denom = std::f64::consts::SQRT_2 * raw_sigma_m.max(2.0e-3);
            let score = (innov_m / denom).clamp(0.0, 25.0);
            self.scores[self.head] = score;
            self.head = (self.head + 1) % CONFORMAL_WINDOW;
            if self.count < CONFORMAL_WINDOW {
                self.count += 1;
            }

            if self.count >= 8 {
                let mut sorted = [0.0_f64; CONFORMAL_WINDOW];
                sorted[..self.count].copy_from_slice(&self.scores[..self.count]);
                sorted[..self.count].sort_unstable_by(f64::total_cmp);
                let q_level = (1.0 - self.alpha_t).clamp(0.50, 0.996);
                let rank = (((self.count + 1) as f64) * q_level).ceil() as usize;
                let idx = rank.saturating_sub(1).min(self.count - 1);
                let q_score = sorted[idx];
                // Convert 95% conformal quantile back into equivalent 1-sigma calibration scale
                let gamma_next = (q_score / SQRT_CHI2_3_95).clamp(0.42, 6.0);
                self.gamma_t = gamma_next;
            }
        }

        let _ = CHI2_3_95;
        (sigma_cert, radius_95)
    }

    /// Incorporates a self-observed rigid pose discontinuity (`WorldMap` anchor / `VI-BA` /
    /// `PoseGraph` loop closure shift `shift_m`) in quadrature into the current frame's
    /// conformal uncertainty (`0` GT, `0` allocs).
    pub fn record_pose_correction(&mut self, shift_m: f64) {
        if !self.last_sigma_m.is_finite() || !shift_m.is_finite() || shift_m <= 1e-4 {
            return;
        }
        let added_sigma = shift_m / std::f64::consts::SQRT_2;
        self.last_sigma_m = self.last_sigma_m.hypot(added_sigma).min(HIST_MAX_M);
        self.last_radius_95_m = SQRT_2_CHI2_3_95 * self.last_sigma_m;
    }

    #[must_use]
    pub fn self_sup_coverage_pct(&self) -> f64 {
        if self.self_sup_samples == 0 {
            0.0
        } else {
            100.0 * (self.self_sup_covered as f64) / (self.self_sup_samples as f64)
        }
    }

    #[must_use]
    pub fn mean_gamma(&self) -> f64 {
        if self.total_predictions == 0 {
            1.0
        } else {
            self.gamma_sum / (self.total_predictions as f64)
        }
    }

    #[must_use]
    pub fn quantile_sigma_mm(&self, q: f64) -> f64 {
        if self.total_predictions == 0 {
            return 0.0;
        }
        let target = ((self.total_predictions as f64) * q.clamp(0.0, 1.0)).ceil() as u64;
        let mut acc = 0_u64;
        for (bin, &cnt) in self.sigma_hist.iter().enumerate() {
            acc += u64::from(cnt);
            if acc >= target.max(1) {
                return Self::bin_center_mm(bin);
            }
        }
        HIST_MAX_M * 1000.0
    }
}
