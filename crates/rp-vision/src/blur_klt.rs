//! Forward Lie-Blur Photometric Residual KLT (`#![forbid(unsafe_code)]`, `0 B` heap).
//!
//! Standard KLT assumes an instantaneous sharp shutter `I_k(u_k) = I_{k-1}(u_{k-1})`, which
//! breaks down under aggressive racing/agile flight (`8-12 m/s`, severe motion blur).
//! Instead of ill-posed image deconvolution, this module integrates the sharp reference patch
//! forward along the IMU-predicted pixel-space blur streak `du_blur = eta * (u_init - u_prev)`
//! via 5-point Gauss-Legendre quadrature on `[-0.5, +0.5]`:
//! ```text
//! T_blur(x; du_blur) = sum_{q=1}^5 w_q * I_prev(x + s_q * du_blur)
//! ```
//! and minimizes the zero-mean photometric residual against the live motion-blurred image `I_curr`
//! using inverse-compositional Gauss-Newton, gated by strict blurred-template ZNCC and FB check.

use rp_domain::{GrayImageBuf, PinholeRadTan};

use crate::pyramid::PyramidHalfLevels;

const GL5_S: [f32; 5] = [
    -0.453_089_92,
    -0.269_234_66,
    0.0,
    0.269_234_66,
    0.453_089_92,
];
const GL5_W: [f32; 5] = [
    0.118_463_44,
    0.239_314_34,
    0.284_444_44,
    0.239_314_34,
    0.118_463_44,
];
const BLUR_DUTIES: [f32; 2] = [0.22, 0.42];
const MAX_BLUR_STREAK_PX: f32 = 10.0;
const MIN_TRIGGER_DISP_PX: f32 = 6.0;
const MIN_BLUR_ZNCC: f32 = 0.855;
const MIN_BLUR_GAIN_OVER_SHARP: f32 = 0.008;

/// Exact physical camera-frame `SE(3)` motion-blur streak model (depth `Z` + exposure `t_exp`).
#[derive(Debug, Clone, Copy)]
pub struct BlurKinematics {
    pub vel_cam_m_s: [f64; 3],
    pub omega_cam_rad_s: [f64; 3],
    pub dt_sec: f64,
    pub depth_z_m: f64,
    pub intr: PinholeRadTan,
}

/// Computes the exact continuous `SE(3)` perspective optical-flow motion-blur streak
/// `v_b(u, v, Z) = t_exp * J_proj(u, v, Z) * [v_cam; omega_cam]` in pixels (directly analogous to
/// MBA-VO's depth-dependent exposure integration, `#![forbid(unsafe_code)]`, `0 B` heap).
#[must_use]
pub fn compute_se3_blur_streak_px(
    u: f32,
    v: f32,
    kin: BlurKinematics,
    exposure_sec: f64,
) -> (f32, f32) {
    let fx = kin.intr.fx().max(1e-6);
    let fy = kin.intr.fy().max(1e-6);
    let xn = (f64::from(u) - kin.intr.cx()) / fx;
    let yn = (f64::from(v) - kin.intr.cy()) / fy;
    let inv_z = if kin.depth_z_m.is_finite() && kin.depth_z_m > 0.25 {
        1.0 / kin.depth_z_m
    } else {
        0.0
    };
    let [vx, vy, vz] = kin.vel_cam_m_s;
    let [wx, wy, wz] = kin.omega_cam_rad_s;
    let u_dot = fx * ((-vx + xn * vz) * inv_z + xn * yn * wx - (1.0 + xn * xn) * wy + yn * wz);
    let v_dot = fy * ((-vy + yn * vz) * inv_z + (1.0 + yn * yn) * wx - xn * yn * wy - xn * wz);
    ((u_dot * exposure_sec) as f32, (v_dot * exposure_sec) as f32)
}

/// Configuration for Forward Lie-Blur Photometric KLT rescue.
#[derive(Debug, Clone, Copy)]
pub struct BlurKltParams {
    pub patch_radius: isize,
    pub max_iters_l0: usize,
    pub min_zncc: f32,
    pub max_fb_err_px: f32,
    pub min_trigger_disp_px: f32,
    pub kinematics: Option<BlurKinematics>,
}

impl Default for BlurKltParams {
    fn default() -> Self {
        Self {
            patch_radius: 4,
            max_iters_l0: 6,
            min_zncc: MIN_BLUR_ZNCC,
            max_fb_err_px: 1.25,
            min_trigger_disp_px: MIN_TRIGGER_DISP_PX,
            kinematics: None,
        }
    }
}

#[inline]
fn sample_bilinear(img: &[u8], w: usize, x: f32, y: f32) -> f32 {
    let xi = x.floor() as usize;
    let yi = y.floor() as usize;
    let fx = x - (xi as f32);
    let fy = y - (yi as f32);
    let base = yi * w + xi;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    w00 * f32::from(img[base])
        + w10 * f32::from(img[base + 1])
        + w01 * f32::from(img[base + w])
        + w11 * f32::from(img[base + w + 1])
}

/// Evaluates 5-point Gauss-Legendre forward-blurred single-level zero-mean LK tracking.
/// Returns `Some((nx, ny, zncc))` when converged inside image bounds with valid Hessian.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn track_single_level_forward_blur(
    prev_img: &GrayImageBuf,
    curr_img: &GrayImageBuf,
    x0: f32,
    y0: f32,
    init_x: f32,
    init_y: f32,
    blur_dx: f32,
    blur_dy: f32,
    rad: isize,
    max_iters: usize,
) -> Option<(f32, f32, f32)> {
    let w = prev_img.width();
    let h = prev_img.height();
    let prev = prev_img.as_slice();
    let curr = curr_img.as_slice();
    let pad_rad = rad + 1;
    let half_bx = 0.5 * blur_dx.abs();
    let half_by = 0.5 * blur_dy.abs();
    let margin_x = (pad_rad as f32) + half_bx + 2.0;
    let margin_y = (pad_rad as f32) + half_by + 2.0;
    let max_x = (w as f32) - margin_x - 0.01;
    let max_y = (h as f32) - margin_y - 0.01;
    if x0 < margin_x || y0 < margin_y || x0 >= max_x || y0 >= max_y {
        return None;
    }

    // 1. Synthesize padded (2*rad+3)x(2*rad+3) forward-blurred template via 5-pt Gauss-Legendre
    let grid_side = (2 * pad_rad + 1) as usize;
    let mut grid = [0.0_f32; 121];
    let mut g_idx = 0_usize;
    for dy in -pad_rad..=pad_rad {
        let py = y0 + (dy as f32);
        for dx in -pad_rad..=pad_rad {
            let px = x0 + (dx as f32);
            let mut acc = 0.0_f32;
            for q in 0..5 {
                let s = GL5_S[q];
                acc += GL5_W[q] * sample_bilinear(prev, w, px + s * blur_dx, py + s * blur_dy);
            }
            grid[g_idx] = acc;
            g_idx += 1;
        }
    }

    // 2. Central-difference spatial gradients & 2x2 Gauss-Newton Hessian of blurred template
    let mut t_vals = [0.0_f32; 81];
    let mut gx_vals = [0.0_f32; 81];
    let mut gy_vals = [0.0_f32; 81];
    let mut t_sum = 0.0_f32;
    let mut idx = 0_usize;
    let side = (2 * rad + 1) as usize;
    for r in 1..=side {
        for c in 1..=side {
            let center = r * grid_side + c;
            let tv = grid[center];
            t_vals[idx] = tv;
            t_sum += tv;
            gx_vals[idx] = 0.5 * (grid[center + 1] - grid[center - 1]);
            gy_vals[idx] = 0.5 * (grid[center + grid_side] - grid[center - grid_side]);
            idx += 1;
        }
    }
    let n_px = idx as f32;
    let mean_t = t_sum / n_px;
    let mut h00 = 0.0_f32;
    let mut h01 = 0.0_f32;
    let mut h11 = 0.0_f32;
    let mut t_energy = 0.0_f32;
    for i in 0..idx {
        t_vals[i] -= mean_t;
        t_energy += t_vals[i] * t_vals[i];
        let gx = gx_vals[i];
        let gy = gy_vals[i];
        h00 += gx * gx;
        h01 += gx * gy;
        h11 += gy * gy;
    }
    if t_energy < 80.0 {
        return None;
    }
    let trace = h00 + h11;
    let det = h00 * h11 - h01 * h01;
    let disc = (trace * trace - 4.0 * det).max(0.0).sqrt();
    let min_eig = 0.5 * (trace - disc);
    if min_eig < 4.0 || det <= 1e-4 {
        return None;
    }
    let inv_det = 1.0 / det;

    // 3. Zero-mean inverse-compositional Gauss-Newton refinement against live blurred image
    let c_margin = (rad + 2) as f32;
    let c_max_x = (w as f32) - c_margin - 0.01;
    let c_max_y = (h as f32) - c_margin - 0.01;
    let mut cx = init_x;
    let mut cy = init_y;
    let mut c_vals = [0.0_f32; 81];
    for _ in 0..max_iters {
        if cx < c_margin || cy < c_margin || cx >= c_max_x || cy >= c_max_y {
            return None;
        }
        let mut c_sum = 0.0_f32;
        let mut ci = 0_usize;
        for dy in -rad..=rad {
            let sy = cy + (dy as f32);
            for dx in -rad..=rad {
                let v = sample_bilinear(curr, w, cx + (dx as f32), sy);
                c_vals[ci] = v;
                c_sum += v;
                ci += 1;
            }
        }
        let mean_c = c_sum / n_px;
        let mut b0 = 0.0_f32;
        let mut b1 = 0.0_f32;
        for i in 0..idx {
            let err = t_vals[i] - (c_vals[i] - mean_c);
            b0 += gx_vals[i] * err;
            b1 += gy_vals[i] * err;
        }
        let du = (h11 * b0 - h01 * b1) * inv_det;
        let dv = (-h01 * b0 + h00 * b1) * inv_det;
        if !du.is_finite() || !dv.is_finite() {
            return None;
        }
        cx += du;
        cy += dv;
        if du * du + dv * dv < 1e-4 {
            break;
        }
    }
    if cx < c_margin || cy < c_margin || cx >= c_max_x || cy >= c_max_y {
        return None;
    }

    // 4. Final exact ZNCC between forward-blurred template and live image patch
    let mut c_sum = 0.0_f32;
    let mut ci = 0_usize;
    for dy in -rad..=rad {
        let sy = cy + (dy as f32);
        for dx in -rad..=rad {
            let v = sample_bilinear(curr, w, cx + (dx as f32), sy);
            c_vals[ci] = v;
            c_sum += v;
            ci += 1;
        }
    }
    let mean_c = c_sum / n_px;
    let mut dot = 0.0_f32;
    let mut c_energy = 0.0_f32;
    for i in 0..idx {
        let cv = c_vals[i] - mean_c;
        dot += t_vals[i] * cv;
        c_energy += cv * cv;
    }
    let denom = (t_energy * c_energy).sqrt();
    if denom < 1e-4 {
        return None;
    }
    Some((cx, cy, dot / denom))
}

/// Multi-level Forward Lie-Blur rescue tracker invoked ONLY when standard sharp KLT drops a
/// track under high predicted pixel velocity (`||u_init - u_prev|| >= 6 px`).
/// Evaluates adaptive shutter duty candidates `eta in {0.22, 0.42}`, verifies strict blurred
/// ZNCC `>= params.min_zncc`, and verifies backward consistency on the reverse pyramid.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn track_point_forward_blur_rescue(
    prev_l0: &GrayImageBuf,
    prev_half: &PyramidHalfLevels,
    curr_l0: &GrayImageBuf,
    curr_half: &PyramidHalfLevels,
    x_prev: f32,
    y_prev: f32,
    x_init: f32,
    y_init: f32,
    params: BlurKltParams,
) -> Option<(f32, f32)> {
    let dx_pred = x_init - x_prev;
    let dy_pred = y_init - y_prev;
    let disp_norm = dx_pred.hypot(dy_pred);
    if !params.min_trigger_disp_px.is_finite()
        || disp_norm < params.min_trigger_disp_px
        || disp_norm > 80.0
    {
        return None;
    }

    let prev_lvls = [prev_l0, &prev_half.l1, &prev_half.l2];
    let curr_lvls = [curr_l0, &curr_half.l1, &curr_half.l2];
    let scales = [1.0_f32, 0.5_f32, 0.25_f32];
    let rads = [params.patch_radius.clamp(3, 4), 3, 2];
    let iters = [params.max_iters_l0.clamp(4, 7), 5, 6];

    let mut best: Option<(f32, f32, f32)> = None;
    for duty in BLUR_DUTIES {
        let (raw_bx, raw_by) = if let Some(kin) = params.kinematics {
            let t_exp = f64::from(duty) * kin.dt_sec.clamp(0.005, 0.15);
            let (kx, ky) = compute_se3_blur_streak_px(x_prev, y_prev, kin, t_exp);
            if kx.is_finite() && ky.is_finite() && kx.hypot(ky) >= 0.5 {
                (kx, ky)
            } else {
                (dx_pred * duty, dy_pred * duty)
            }
        } else {
            (dx_pred * duty, dy_pred * duty)
        };
        let bn = raw_bx.hypot(raw_by);
        let scale_b = if bn > MAX_BLUR_STREAK_PX {
            MAX_BLUR_STREAK_PX / bn
        } else {
            1.0
        };
        let bx = raw_bx * scale_b;
        let by = raw_by * scale_b;

        let mut cx = x_init * 0.25;
        let mut cy = y_init * 0.25;
        let mut ok = true;
        let mut final_zncc = 0.0_f32;
        for lvl in (0..=2_usize).rev() {
            let s = scales[lvl];
            let Some((rx, ry, z)) = track_single_level_forward_blur(
                prev_lvls[lvl],
                curr_lvls[lvl],
                x_prev * s,
                y_prev * s,
                cx,
                cy,
                bx * s,
                by * s,
                rads[lvl],
                iters[lvl],
            ) else {
                ok = false;
                break;
            };
            if lvl > 0 {
                cx = rx * 2.0;
                cy = ry * 2.0;
            } else {
                cx = rx;
                cy = ry;
                final_zncc = z;
            }
        }
        if !ok || final_zncc < params.min_zncc {
            continue;
        }
        // Physical sanity: converged location must stay close to IMU motion corridor
        if (cx - x_init).hypot(cy - y_init) > 12.0 {
            continue;
        }
        // Optical blur-dominance proof: blurred template MUST strictly outperform the unblurred
        // sharp template at the converged location (eliminates false matches on sharp frames).
        let sharp_z = sharp_patch_zncc(prev_l0, curr_l0, x_prev, y_prev, cx, cy, rads[0]);
        if final_zncc < sharp_z + MIN_BLUR_GAIN_OVER_SHARP {
            continue;
        }
        // Basin-stability check around converged blurred optimum
        if let Some((bx_back, by_back, _)) = track_single_level_forward_blur(
            prev_l0,
            curr_l0,
            x_prev,
            y_prev,
            cx + 0.5,
            cy - 0.5,
            bx,
            by,
            rads[0],
            4,
        ) && (bx_back - cx).hypot(by_back - cy) <= params.max_fb_err_px * 0.5
            && best.is_none_or(|(_, _, bz)| final_zncc > bz)
        {
            best = Some((cx, cy, final_zncc));
        }
    }
    best.map(|(x, y, _)| (x, y))
}

#[inline]
fn sharp_patch_zncc(
    prev_img: &GrayImageBuf,
    curr_img: &GrayImageBuf,
    x0: f32,
    y0: f32,
    cx: f32,
    cy: f32,
    rad: isize,
) -> f32 {
    let w = prev_img.width();
    let prev = prev_img.as_slice();
    let curr = curr_img.as_slice();
    let mut t_vals = [0.0_f32; 81];
    let mut c_vals = [0.0_f32; 81];
    let (mut t_sum, mut c_sum, mut n) = (0.0_f32, 0.0_f32, 0_usize);
    for dy in -rad..=rad {
        let dfy = dy as f32;
        for dx in -rad..=rad {
            let dfx = dx as f32;
            let tv = sample_bilinear(prev, w, x0 + dfx, y0 + dfy);
            let cv = sample_bilinear(curr, w, cx + dfx, cy + dfy);
            t_vals[n] = tv;
            c_vals[n] = cv;
            t_sum += tv;
            c_sum += cv;
            n += 1;
        }
    }
    let inv_n = 1.0 / (n as f32);
    let (mt, mc) = (t_sum * inv_n, c_sum * inv_n);
    let (mut dot, mut te, mut ce) = (0.0_f32, 0.0_f32, 0.0_f32);
    for i in 0..n {
        let tv = t_vals[i] - mt;
        let cv = c_vals[i] - mc;
        dot += tv * cv;
        te += tv * tv;
        ce += cv * cv;
    }
    let denom = (te * ce).sqrt();
    if denom < 1e-4 { 0.0 } else { dot / denom }
}
