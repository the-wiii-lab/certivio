//! Continuous 3-DoF `SO(3)` Stereo Epipolar Manifold Tracker (`#![forbid(unsafe_code)]`, `0 B` heap).
//!
//! Replaces integer-only frozen vertical shifts (`dy in {-3..+3}`) with a physical 3-DoF relative
//! rotation perturbation `delta_theta = (dx, dy, dz) in so(3)` between rectified `cam0` and `cam1`:
//! ```text
//! dy_epi(u, v; delta_theta) = fy * [(1 + v_n^2) * dx - u_n * v_n * dy - u_n * dz]
//! ```
//! Updated continuously via a 3x3 Huber-gated Joseph-form IEKF (`72 bytes` state) from high-ZNCC
//! 2D subpixel corner correspondences, tracking sub-pixel offsets, image-dependent roll/tilt warp,
//! and mid-flight thermal/mechanical flex while remaining bit-exact `0.0` inside its `0.25 px`
//! deadband on well-calibrated stereo rigs.

use nalgebra::{Matrix3, Vector3};
use rp_domain::{GrayImageBuf, PinholeRadTan};

/// Continuous stereo epipolar vertical warp model evaluated per keypoint `(u, v)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct EpipolarWarpModel {
    pub delta_theta: [f64; 3],
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub active: bool,
}

impl EpipolarWarpModel {
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            delta_theta: [0.0; 3],
            fx: 1.0,
            fy: 1.0,
            cx: 0.0,
            cy: 0.0,
            active: false,
        }
    }

    /// Evaluates exact continuous sub-pixel vertical epipolar offset `dy_epi(u, v)` in pixels.
    #[inline]
    #[must_use]
    pub fn dy_px_at(&self, u: f32, v: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let un = (f64::from(u) - self.cx) / self.fx.max(1e-6);
        let vn = (f64::from(v) - self.cy) / self.fy.max(1e-6);
        let dv_n = (1.0 + vn * vn) * self.delta_theta[0]
            - un * vn * self.delta_theta[1]
            - un * self.delta_theta[2];
        (self.fy * dv_n).clamp(-3.5, 3.5) as f32
    }

    /// Evaluates exact matching horizontal rotational pixel warp `du_epi(u, v)` induced by
    /// `delta_theta = (dx, dy, dz)` so stereo disparity `(u_l - u_r_meas) + du_epi` removes
    /// bowtie horizontal disparity distortion from inter-camera pitch/roll flex.
    #[inline]
    #[must_use]
    pub fn du_px_at(&self, u: f32, v: f32) -> f64 {
        if !self.active {
            return 0.0;
        }
        let un = (f64::from(u) - self.cx) / self.fx.max(1e-6);
        let vn = (f64::from(v) - self.cy) / self.fy.max(1e-6);
        let du_n = un * vn * self.delta_theta[0] - (1.0 + un * un) * self.delta_theta[1]
            + vn * self.delta_theta[2];
        (self.fx * du_n).clamp(-3.5, 3.5)
    }
}

/// Observable 2-DoF epipolar roll-pitch submanifold IEKF on `so(3)` (`theta_y === 0`, `0 B` heap).
///
/// Vertical epipolar residuals `v_r - v_l` strongly observe inter-camera pitch (`theta_x`) and
/// roll (`theta_z`), whereas stereo yaw (`theta_y`, Jacobian `-u_n * v_n`) aliases with lens
/// radial distortion and couples directly into horizontal disparity (metric depth scale).
/// Locking `theta_y === 0` guarantees sub-pixel epipolar alignment without corrupting metric scale.
#[derive(Debug, Clone)]
pub struct So3EpipolarTracker {
    theta: Vector3<f64>,
    cov: Matrix3<f64>,
    updates: u64,
    active_frames: u64,
    pub blur_active_frames: u64,
    pub blur_rescued_tracks: u64,
    pub feature_flags: u8,
    frames_seen: u32,
    seeded_coarse: bool,
    pub active: bool,
}

impl Default for So3EpipolarTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl So3EpipolarTracker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            theta: Vector3::zeros(),
            // Strictly observable epipolar roll-pitch submanifold: theta_y locked to 0 to protect
            // stereo horizontal disparity / metric depth scale from corner-distortion yaw bias.
            cov: Matrix3::from_diagonal(&Vector3::new(1.0e-4, 0.0, 1.0e-4)),
            updates: 0,
            active_frames: 0,
            blur_active_frames: 0,
            blur_rescued_tracks: 0,
            feature_flags: crate::cert_pcm::FEAT_ALL,
            frames_seen: 0,
            seeded_coarse: false,
            active: false,
        }
    }

    pub fn record_blur_frame(&mut self, triggered: bool, rescued: usize) {
        if triggered {
            self.blur_active_frames = self.blur_active_frames.saturating_add(1);
        }
        self.blur_rescued_tracks = self.blur_rescued_tracks.saturating_add(rescued as u64);
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[must_use]
    pub const fn theta_rad(&self) -> Vector3<f64> {
        self.theta
    }

    #[must_use]
    pub const fn total_updates(&self) -> u64 {
        self.updates
    }

    #[must_use]
    pub const fn active_frames(&self) -> u64 {
        self.active_frames
    }

    /// Exports current continuous epipolar warp model (returns exact identity inside deadband).
    #[must_use]
    pub fn warp_model(&self, intr: PinholeRadTan) -> EpipolarWarpModel {
        let model = EpipolarWarpModel {
            delta_theta: [self.theta.x, self.theta.y, self.theta.z],
            fx: intr.fx(),
            fy: intr.fy(),
            cx: intr.cx(),
            cy: intr.cy(),
            active: self.active,
        };
        if !self.active {
            return EpipolarWarpModel::identity();
        }
        model
    }

    /// Feeds one verified 2D stereo correspondence `(u_l, v_l) -> v_r_meas` into the 3x3
    /// Huber-gated Joseph-form IEKF on `so(3)`.
    pub fn update_correspondence(
        &mut self,
        u_l: f64,
        v_l: f64,
        v_r_meas: f64,
        intr: PinholeRadTan,
    ) -> bool {
        let fx = intr.fx().max(1e-6);
        let fy = intr.fy().max(1e-6);
        let un = (u_l - intr.cx()) / fx;
        let vn = (v_l - intr.cy()) / fy;
        let h = Vector3::new(1.0 + vn * vn, 0.0, -un);
        let z_meas = (v_r_meas - v_l) / fy;
        let z_pred = h.dot(&self.theta);
        let innov = z_meas - z_pred;
        let innov_px = (innov * fy).abs();
        if !innov.is_finite() || innov_px > 3.5 {
            return false;
        }
        // Huber robust measurement variance (tight 0.35 px nominal noise, linear tail above 0.6 px)
        let sigma_n = 0.35 / fy;
        let huber_mult = if innov_px <= 0.6 { 1.0 } else { innov_px / 0.6 };
        let r_var = sigma_n * sigma_n * huber_mult;
        let ph = self.cov * h;
        let s = h.dot(&ph) + r_var;
        if s <= 1e-18 || !s.is_finite() {
            return false;
        }
        let k = ph / s;
        self.theta += k * innov;
        // Clamp physical rig flex: pitch/roll <= 2 deg, stereo yaw strictly locked to 0.0
        let max_rad = 0.035_f64;
        self.theta.x = self.theta.x.clamp(-max_rad, max_rad);
        self.theta.y = 0.0;
        self.theta.z = self.theta.z.clamp(-max_rad, max_rad);
        // Joseph stabilized covariance update: P = (I - K H) P (I - K H)^T + K R K^T
        let i_kh = Matrix3::identity() - k * h.transpose();
        let p_new = i_kh * self.cov * i_kh.transpose() + (k * k.transpose()) * r_var;
        self.cov = 0.5 * (p_new + p_new.transpose());
        self.updates = self.updates.saturating_add(1);
        self.refresh_active_flag(intr);
        true
    }

    fn refresh_active_flag(&mut self, intr: PinholeRadTan) {
        if self.seeded_coarse {
            self.active = true;
            return;
        }
        if self.updates < 72 {
            return;
        }
        let w = intr.width() as f32;
        let h = intr.height() as f32;
        let test = EpipolarWarpModel {
            delta_theta: [self.theta.x, self.theta.y, self.theta.z],
            fx: intr.fx(),
            fy: intr.fy(),
            cx: intr.cx(),
            cy: intr.cy(),
            active: true,
        };
        let corners = [
            (0.25 * w, 0.25 * h),
            (0.75 * w, 0.25 * h),
            (0.5 * w, 0.5 * h),
            (0.25 * w, 0.75 * h),
            (0.75 * w, 0.75 * h),
        ];
        let mut max_dy = 0.0_f32;
        let mut max_snr = 0.0_f64;
        for (u, v) in corners {
            let dy = test.dy_px_at(u, v).abs();
            let un = (f64::from(u) - intr.cx()) / intr.fx().max(1e-6);
            let vn = (f64::from(v) - intr.cy()) / intr.fy().max(1e-6);
            let jac = Vector3::new(1.0 + vn * vn, -un * vn, -un);
            let std_px = (jac.dot(&(self.cov * jac)).max(1e-18).sqrt()) * intr.fy();
            if dy > max_dy {
                max_dy = dy;
            }
            max_snr = max_snr.max(f64::from(dy) / std_px.max(0.05));
        }
        // Strict central-ROI statistical significance + hysteresis deadband: stays bit-exact
        // inactive on calibrated pinhole/fisheye rigs (< 1.15 px or < 6-sigma confidence),
        // while activating immediately on coarse-seeded uncalibrated rigs or strong rig flex.
        self.active = if self.active {
            max_dy >= 0.70 && max_snr >= 5.0
        } else {
            max_dy >= 1.35 && max_snr >= 8.5
        };
    }

    /// Build a consistent keyframe `StereoConfig` matching the live tracking epipolar warp.
    #[must_use]
    pub fn apply_to_kf_stereo_cfg(
        &self,
        epipolar_dy_px: isize,
        feature_flags: u8,
        rect_intr: PinholeRadTan,
        stereo_cfg: crate::klt::StereoConfig,
    ) -> crate::klt::StereoConfig {
        let epipolar_warp = if (feature_flags & crate::cert_pcm::FEAT_SO3_EPIPOLAR) != 0 {
            self.warp_model(rect_intr)
        } else {
            EpipolarWarpModel::identity()
        };
        crate::klt::StereoConfig {
            epipolar_dy_px,
            epipolar_warp,
            ..stereo_cfg
        }
    }

    /// Periodic online 2D subpixel stereo corner observation feeding the continuous `so(3)` IEKF.
    pub fn observe_stereo_pair(
        &mut self,
        left: &GrayImageBuf,
        right: &GrayImageBuf,
        intr: PinholeRadTan,
        coarse_dy_px: isize,
    ) -> EpipolarWarpModel {
        self.frames_seen = self.frames_seen.saturating_add(1);
        if coarse_dy_px != 0 && !self.seeded_coarse {
            self.theta.x = (coarse_dy_px as f64) / intr.fy().max(1.0);
            self.seeded_coarse = true;
            self.active = true;
        }
        // Fast initial convergence on frames 1..=15, then continuous thermal tracking every 15 frames
        if self.frames_seen > 15 && !self.frames_seen.is_multiple_of(15) {
            if self.active {
                self.active_frames = self.active_frames.saturating_add(1);
            }
            return self.warp_model(intr);
        }
        // Small thermal-drift process noise before periodic measurement batch (yaw stays locked 0)
        if self.frames_seen > 15 {
            self.cov += Matrix3::from_diagonal(&Vector3::new(4.0e-10, 0.0, 4.0e-10));
        }
        let w = left.width();
        let h = left.height();
        if w < 128 || h < 96 || right.width() != w || right.height() != h {
            return self.warp_model(intr);
        }
        let lpx = left.as_slice();
        let rpx = right.as_slice();
        let cur_model = self.warp_model(intr);

        let mut cy = 32_usize;
        while cy + 32 < h {
            let mut cx = 64_usize;
            while cx + 32 < w {
                if let Some((bx, by)) = pick_strong_2d_corner(lpx, w, h, cx, cy) {
                    let y_pred = (by as f32)
                        + if cur_model.active {
                            cur_model.dy_px_at(bx as f32, by as f32)
                        } else {
                            coarse_dy_px as f32
                        };
                    if let Some((_, vr_sub, zncc)) =
                        match_and_refine_2d_corner(lpx, rpx, w, h, bx, by, y_pred)
                        && zncc >= 0.88
                    {
                        self.update_correspondence(bx as f64, by as f64, f64::from(vr_sub), intr);
                    }
                }
                cx += 56;
            }
            cy += 48;
        }
        if self.active {
            self.active_frames = self.active_frames.saturating_add(1);
        }
        self.warp_model(intr)
    }
}

/// Updates stereo epipolar calibration (`OnlineEpipolarCalib` + `So3EpipolarTracker`) and computes
/// exact camera-frame `SE(3)` blur kinematics (`vel_cam`, `omega_cam`, `blur_min_disp_px`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_stereo_epipolar_and_blur(
    epipolar_calib: &mut crate::stereo_match::OnlineEpipolarCalib,
    epipolar_so3: &mut So3EpipolarTracker,
    use_se23: bool,
    feature_flags: u8,
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    intr: PinholeRadTan,
    base_stereo: crate::klt::StereoConfig,
    delta_rot_rect0: &Matrix3<f64>,
    r_cw_curr: &Matrix3<f64>,
    vel_w: Vector3<f64>,
    dt_sec: f64,
) -> (crate::klt::StereoConfig, f32, [f64; 3], [f64; 3]) {
    let enable_so3 = (feature_flags & crate::cert_pcm::FEAT_SO3_EPIPOLAR) != 0;
    let enable_blur = (feature_flags & crate::cert_pcm::FEAT_LIE_BLUR) != 0;
    epipolar_so3.feature_flags = feature_flags;
    let epipolar_warp = if use_se23 && let Some(r_img) = right_l0 {
        let dy = epipolar_calib.observe_stereo_pair(left_l0, r_img);
        if enable_so3 {
            epipolar_so3.observe_stereo_pair(left_l0, r_img, intr, dy)
        } else {
            EpipolarWarpModel::identity()
        }
    } else if enable_so3 {
        epipolar_so3.warp_model(intr)
    } else {
        EpipolarWarpModel::identity()
    };
    let eff_stereo_cfg = crate::klt::StereoConfig {
        epipolar_dy_px: epipolar_calib.epipolar_dy_px(),
        epipolar_warp,
        ..base_stereo
    };
    let dt = dt_sec.max(0.01);
    let rot_vec = rp_domain::so3_log(delta_rot_rect0);
    let omega_cam = rot_vec / dt;
    let vel_cam = r_cw_curr * vel_w;
    let gyro_rate = omega_cam.norm();
    let speed_m_s = vel_w.norm();
    let rot_flow_px_s = intr.fx() * gyro_rate;
    let blur_min_disp_px =
        if use_se23 && enable_blur && (rot_flow_px_s >= 780.0 || speed_m_s >= 4.2) {
            6.0
        } else {
            f32::INFINITY
        };
    (
        eff_stereo_cfg,
        blur_min_disp_px,
        [vel_cam.x, vel_cam.y, vel_cam.z],
        [omega_cam.x, omega_cam.y, omega_cam.z],
    )
}

fn pick_strong_2d_corner(
    lpx: &[u8],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
) -> Option<(usize, usize)> {
    let mut best_c = 38_i32;
    let mut bx = 0_usize;
    let mut by = 0_usize;
    let y_end = (cy + 24).min(h - 14);
    let x_end = (cx + 28).min(w - 14);
    let mut y = cy;
    while y < y_end {
        let row = y * w;
        let mut x = cx;
        while x < x_end {
            let gx = (i32::from(lpx[row + x + 1]) - i32::from(lpx[row + x - 1])).abs();
            let gy = (i32::from(lpx[(y + 1) * w + x]) - i32::from(lpx[(y - 1) * w + x])).abs();
            let c = gx.min(gy);
            if c > best_c {
                best_c = c;
                bx = x;
                by = y;
            }
            x += 2;
        }
        y += 2;
    }
    (bx > 0).then_some((bx, by))
}

/// Coarse 2D SAD search around `y_pred +- 2 px` followed by exact 2D subpixel zero-mean LK
/// (both `u_r` and `v_r`!) returning `(u_r, v_r, zncc)`.
fn match_and_refine_2d_corner(
    lpx: &[u8],
    rpx: &[u8],
    w: usize,
    h: usize,
    bx: usize,
    by: usize,
    y_pred: f32,
) -> Option<(f32, f32, f32)> {
    let xi = bx as isize;
    let yi = by as isize;
    let y_center = y_pred.round() as isize;
    if y_center < 8 || y_center >= (h as isize - 8) || xi < 16 || xi >= (w as isize - 8) {
        return None;
    }
    let mut l_zm = [0_i32; 25];
    let mut sum_l = 0_i32;
    let mut zeros = 0_u8;
    let mut k = 0_usize;
    for dy in -2_isize..=2 {
        let row = ((yi + dy) as usize) * w;
        for dx in -2_isize..=2 {
            let v = lpx[row + ((xi + dx) as usize)];
            if v == 0 {
                zeros += 1;
            }
            l_zm[k] = i32::from(v);
            sum_l += i32::from(v);
            k += 1;
        }
    }
    if zeros >= 2 {
        return None;
    }
    let mean_l = sum_l / 25;
    for v in &mut l_zm {
        *v -= mean_l;
    }

    let max_d = 48_isize.min(xi - 6);
    let mut b_sad = u32::MAX;
    let mut s_sad = u32::MAX;
    let mut b_d = 0_isize;
    let mut b_ry = y_center;
    for ry in (y_center - 2)..=(y_center + 2) {
        let mut d = 0_isize;
        while d <= max_d {
            let sad = sad5x5(&l_zm, rpx, w, xi - d, ry);
            if sad < b_sad {
                if (d - b_d).abs() > 2 || (ry - b_ry).abs() > 1 {
                    s_sad = b_sad;
                }
                b_sad = sad;
                b_d = d;
                b_ry = ry;
            } else if sad < s_sad && ((d - b_d).abs() > 2 || (ry - b_ry).abs() > 1) {
                s_sad = sad;
            }
            d += 2;
        }
    }
    for d in (b_d - 1).max(0)..=(b_d + 1).min(max_d) {
        let sad = sad5x5(&l_zm, rpx, w, xi - d, b_ry);
        if sad < b_sad {
            b_sad = sad;
            b_d = d;
        }
    }
    if b_sad >= 25 * 10 || b_sad * 10 >= s_sad * 7 {
        return None;
    }

    // 2D zero-mean subpixel Gauss-Newton LK around `(xi - b_d, b_ry)`
    let mut gx = [0.0_f32; 25];
    let mut gy = [0.0_f32; 25];
    let mut t_f = [0.0_f32; 25];
    let mut h00 = 0.0_f32;
    let mut h01 = 0.0_f32;
    let mut h11 = 0.0_f32;
    let mut t_e = 0.0_f32;
    let mut idx = 0_usize;
    for dy in -2_isize..=2 {
        let row = ((yi + dy) as usize) * w;
        for dx in -2_isize..=2 {
            let c = row + ((xi + dx) as usize);
            let tv = l_zm[idx] as f32;
            t_f[idx] = tv;
            t_e += tv * tv;
            let dxv = 0.5 * (f32::from(lpx[c + 1]) - f32::from(lpx[c - 1]));
            let dyv = 0.5 * (f32::from(lpx[c + w]) - f32::from(lpx[c - w]));
            gx[idx] = dxv;
            gy[idx] = dyv;
            h00 += dxv * dxv;
            h01 += dxv * dyv;
            h11 += dyv * dyv;
            idx += 1;
        }
    }
    let tr = h00 + h11;
    let det = h00 * h11 - h01 * h01;
    let min_eig = 0.5 * (tr - (tr * tr - 4.0 * det).max(0.0).sqrt());
    if min_eig < 45.0 || det < 1e-3 || t_e < 120.0 {
        return None;
    }
    let inv_det = 1.0 / det;
    let mut ur = (xi - b_d) as f32;
    let mut vr = b_ry as f32;
    let mut r_vals = [0.0_f32; 25];
    for _ in 0..5 {
        if ur < 4.0 || vr < 4.0 || ur >= (w as f32 - 5.0) || vr >= (h as f32 - 5.0) {
            return None;
        }
        let mut r_sum = 0.0_f32;
        let mut ri = 0_usize;
        for dy in -2_isize..=2 {
            for dx in -2_isize..=2 {
                let v = bilin(rpx, w, ur + (dx as f32), vr + (dy as f32));
                r_vals[ri] = v;
                r_sum += v;
                ri += 1;
            }
        }
        let mean_r = r_sum * 0.04;
        let mut b0 = 0.0_f32;
        let mut b1 = 0.0_f32;
        for i in 0..25 {
            let err = t_f[i] - (r_vals[i] - mean_r);
            b0 += gx[i] * err;
            b1 += gy[i] * err;
        }
        let du = (h11 * b0 - h01 * b1) * inv_det;
        let dv = (-h01 * b0 + h00 * b1) * inv_det;
        ur += du;
        vr += dv;
        if du * du + dv * dv < 1e-4 {
            break;
        }
    }
    if (vr - (b_ry as f32)).abs() > 1.2
        || ur < 4.0
        || vr < 4.0
        || ur >= (w as f32 - 5.0)
        || vr >= (h as f32 - 5.0)
    {
        return None;
    }
    let mut r_sum = 0.0_f32;
    let mut ri = 0_usize;
    for dy in -2_isize..=2 {
        for dx in -2_isize..=2 {
            let v = bilin(rpx, w, ur + (dx as f32), vr + (dy as f32));
            r_vals[ri] = v;
            r_sum += v;
            ri += 1;
        }
    }
    let mean_r = r_sum * 0.04;
    let mut dot = 0.0_f32;
    let mut r_e = 0.0_f32;
    for i in 0..25 {
        let rv = r_vals[i] - mean_r;
        dot += t_f[i] * rv;
        r_e += rv * rv;
    }
    let denom = (t_e * r_e).sqrt();
    if denom < 1e-4 {
        return None;
    }
    Some((ur, vr, dot / denom))
}

#[inline]
fn bilin(img: &[u8], w: usize, x: f32, y: f32) -> f32 {
    let xi = x.floor() as usize;
    let yi = y.floor() as usize;
    let fx = x - (xi as f32);
    let fy = y - (yi as f32);
    let base = yi * w + xi;
    (1.0 - fx) * (1.0 - fy) * f32::from(img[base])
        + fx * (1.0 - fy) * f32::from(img[base + 1])
        + (1.0 - fx) * fy * f32::from(img[base + w])
        + fx * fy * f32::from(img[base + w + 1])
}

#[inline]
fn sad5x5(l_zm: &[i32; 25], img: &[u8], w: usize, cx: isize, cy: isize) -> u32 {
    let x0 = (cx - 2) as usize;
    let y0 = (cy - 2) as usize;
    let mut vals = [0_i32; 25];
    let mut sum = 0_i32;
    for r in 0..5_usize {
        let s = (y0 + r) * w + x0;
        let row = &img[s..s + 5];
        for c in 0..5_usize {
            let v = i32::from(row[c]);
            vals[r * 5 + c] = v;
            sum += v;
        }
    }
    let mean = sum / 25;
    let mut sad = 0_u32;
    for i in 0..25 {
        sad += l_zm[i].abs_diff(vals[i] - mean);
    }
    sad
}
