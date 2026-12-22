use rp_domain::GrayImageBuf;

use crate::error::VisionError;
use crate::klt::KltConfig;

#[derive(Debug, Clone)]
pub struct PyramidHalfLevels {
    pub l1: GrayImageBuf,
    pub l2: GrayImageBuf,
    pub l3: GrayImageBuf,
}

impl PyramidHalfLevels {
    pub fn new(width: usize, height: usize) -> Result<Self, VisionError> {
        let w1 = (width / 2).max(1);
        let h1 = (height / 2).max(1);
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let w3 = (w2 / 2).max(1);
        let h3 = (h2 / 2).max(1);
        Ok(Self {
            l1: GrayImageBuf::new(w1, h1)?,
            l2: GrayImageBuf::new(w2, h2)?,
            l3: GrayImageBuf::new(w3, h3)?,
        })
    }

    pub fn build_from_l0(&mut self, l0: &GrayImageBuf) {
        downsample_2x(l0, &mut self.l1);
        downsample_2x(&self.l1, &mut self.l2);
        downsample_2x(&self.l2, &mut self.l3);
    }

    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.l1.capacity_bytes() + self.l2.capacity_bytes() + self.l3.capacity_bytes()
    }
}

pub fn downsample_2x(src: &GrayImageBuf, dst: &mut GrayImageBuf) {
    let dw = dst.width();
    let dh = dst.height();
    downsample_2x_rows(src, dw, 0, dh, dst.as_mut_slice());
}

/// Safe AVX2-friendly 8-pixel-chunked 2x2 box downsampling over output rows `[y_start, y_end)`.
/// Zero `unsafe`, bit-exact parity with scalar `downsample_2x`.
pub fn downsample_2x_rows(
    src: &GrayImageBuf,
    dw: usize,
    y_start: usize,
    y_end: usize,
    dst_stripe: &mut [u8],
) {
    let sw = src.width();
    let s = src.as_slice();
    let src_stripe = &s[(2 * y_start) * sw..(2 * y_end) * sw];
    downsample_2x_stripe(src_stripe, sw, dw, y_end - y_start, dst_stripe);
}

/// Cache-hot 2x2 box downsampling operating directly on a rectified horizontal `src_stripe`
/// containing `2 * dy_count` rows of width `sw`. Bit-exact match with `downsample_2x_rows`.
pub fn downsample_2x_stripe(
    src_stripe: &[u8],
    sw: usize,
    dw: usize,
    dy_count: usize,
    dst_stripe: &mut [u8],
) {
    let chunks_w = dw / 8;
    let rem_start = chunks_w * 8;

    for y in 0..dy_count {
        let r0 = &src_stripe[(2 * y) * sw..(2 * y + 1) * sw];
        let r1 = &src_stripe[(2 * y + 1) * sw..(2 * y + 2) * sw];
        let out_row = &mut dst_stripe[y * dw..(y + 1) * dw];

        // 8-wide auto-vectorized chunk loop (emits AVX2 vpmovzxbw / vpaddw / vpsrlw)
        for (dst8, (c0, c1)) in out_row[..rem_start].chunks_exact_mut(8).zip(
            r0[..rem_start * 2]
                .chunks_exact(16)
                .zip(r1[..rem_start * 2].chunks_exact(16)),
        ) {
            for (k, dst_px) in dst8.iter_mut().enumerate() {
                let sx = k * 2;
                let sum = u16::from(c0[sx])
                    + u16::from(c0[sx + 1])
                    + u16::from(c1[sx])
                    + u16::from(c1[sx + 1])
                    + 2;
                *dst_px = (sum >> 2) as u8;
            }
        }
        for (x, dst_px) in out_row[rem_start..dw].iter_mut().enumerate() {
            let sx = (rem_start + x) * 2;
            let sum = u16::from(r0[sx])
                + u16::from(r0[sx + 1])
                + u16::from(r1[sx])
                + u16::from(r1[sx + 1])
                + 2;
            *dst_px = (sum >> 2) as u8;
        }
    }
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn track_point_pyramidal_fb(
    prev_l0: &GrayImageBuf,
    prev_half: &PyramidHalfLevels,
    curr_l0: &GrayImageBuf,
    curr_half: &PyramidHalfLevels,
    x_prev: f32,
    y_prev: f32,
    x_init: f32,
    y_init: f32,
    cfg: KltConfig,
) -> Option<(f32, f32)> {
    track_point_pyramidal_fb_warped(
        prev_l0, prev_half, curr_l0, curr_half, x_prev, y_prev, x_init, y_init, None, cfg,
    )
}

/// Forward-backward 4-level affine gain-normalized pyramidal KLT with optional
/// rotation-only inverse gyro prediction for the backward pass (`bwd_rot_warp`).
/// Unbiased: `bwd_rot_warp` maps `(nx, ny)` using only IMU gyro rotation, never `(x_prev, y_prev)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn track_point_pyramidal_fb_warped(
    prev_l0: &GrayImageBuf,
    prev_half: &PyramidHalfLevels,
    curr_l0: &GrayImageBuf,
    curr_half: &PyramidHalfLevels,
    x_prev: f32,
    y_prev: f32,
    x_init: f32,
    y_init: f32,
    bwd_init_fn: Option<(rp_domain::PinholeRadTan, nalgebra::Matrix3<f64>)>,
    cfg: KltConfig,
) -> Option<(f32, f32)> {
    let prev_levels = [prev_l0, &prev_half.l1, &prev_half.l2, &prev_half.l3];
    let curr_levels = [curr_l0, &curr_half.l1, &curr_half.l2, &curr_half.l3];
    let use_l3 = prev_half.l3.width() >= 40 && prev_half.l3.height() >= 30;

    let (nx, ny) = track_point_pyramidal_one_way(
        &prev_levels,
        &curr_levels,
        use_l3,
        x_prev,
        y_prev,
        x_init,
        y_init,
        cfg,
    )?;

    // Unbiased backward check: either starts at (nx, ny) or inverse gyro rotation warp of (nx, ny)
    let (bx_init, by_init) = if let Some((intr, r_prev_from_curr)) = bwd_init_fn {
        crate::global_ba::warp_point_by_rotation(intr, &r_prev_from_curr, nx, ny)
    } else {
        (nx, ny)
    };
    let (bx, by) = track_point_pyramidal_one_way(
        &curr_levels,
        &prev_levels,
        use_l3,
        nx,
        ny,
        bx_init,
        by_init,
        cfg,
    )?;

    let dx = bx - x_prev;
    let dy = by - y_prev;
    if dx * dx + dy * dy <= cfg.fb_max_error_px * cfg.fb_max_error_px {
        Some((nx, ny))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn track_point_pyramidal_one_way(
    prev_levels: &[&GrayImageBuf; 4],
    curr_levels: &[&GrayImageBuf; 4],
    use_l3: bool,
    x_prev: f32,
    y_prev: f32,
    x_init: f32,
    y_init: f32,
    cfg: KltConfig,
) -> Option<(f32, f32)> {
    let top_lvl = if use_l3 { 3_usize } else { 2_usize };
    let scales = [1.0_f32, 0.5_f32, 0.25_f32, 0.125_f32];
    let mut cx = x_init * scales[top_lvl];
    let mut cy = y_init * scales[top_lvl];
    let iters = [
        cfg.max_iterations.min(6),
        cfg.max_iterations.min(5),
        cfg.max_iterations.min(6),
        cfg.max_iterations.clamp(8, 10),
    ];

    for lvl in (0..=top_lvl).rev() {
        let px = x_prev * scales[lvl];
        let py = y_prev * scales[lvl];
        let rad = if lvl == 0 {
            cfg.patch_radius.clamp(2, 4)
        } else if lvl == 3 {
            2
        } else {
            cfg.patch_radius.clamp(2, 3)
        };
        let (rx, ry) = lk_level_zero_mean(
            prev_levels[lvl],
            curr_levels[lvl],
            px,
            py,
            cx,
            cy,
            rad,
            iters[lvl],
            if lvl == 3 {
                cfg.min_eigenvalue * 0.4
            } else {
                cfg.min_eigenvalue
            },
        )?;
        if lvl > 0 {
            cx = rx * 2.0;
            cy = ry * 2.0;
        } else {
            cx = rx;
            cy = ry;
        }
    }
    Some((cx, cy))
}

#[allow(clippy::too_many_arguments)]
fn lk_level_zero_mean(
    prev_img: &GrayImageBuf,
    curr_img: &GrayImageBuf,
    x0: f32,
    y0: f32,
    init_x: f32,
    init_y: f32,
    rad: isize,
    max_iters: usize,
    min_eig_thresh: f32,
) -> Option<(f32, f32)> {
    let w = prev_img.width();
    let h = prev_img.height();
    let prev = prev_img.as_slice();
    let curr = curr_img.as_slice();
    let margin = (rad + 2) as f32;
    let max_x = (w as f32) - margin - 0.01;
    let max_y = (h as f32) - margin - 0.01;
    if x0 < margin || y0 < margin || x0 >= max_x || y0 >= max_y {
        return None;
    }

    // Pre-sample padded (2*rad+3)x(2*rad+3) grid ONCE so central differences cost 1x not 5x
    let pad_rad = rad + 1;
    let grid_side = (2 * pad_rad + 1) as usize;
    let mut grid = [0.0_f32; 121];
    let x0_i = x0.floor() as usize;
    let y0_i = y0.floor() as usize;
    let fx0 = x0 - (x0_i as f32);
    let fy0 = y0 - (y0_i as f32);
    let w00 = (1.0 - fx0) * (1.0 - fy0);
    let w10 = fx0 * (1.0 - fy0);
    let w01 = (1.0 - fx0) * fy0;
    let w11 = fx0 * fy0;

    let mut g_idx = 0_usize;
    for dy in -pad_rad..=pad_rad {
        let row = ((y0_i as isize + dy) as usize) * w;
        for dx in -pad_rad..=pad_rad {
            let base = row + ((x0_i as isize + dx) as usize);
            grid[g_idx] = w00 * f32::from(prev[base])
                + w10 * f32::from(prev[base + 1])
                + w01 * f32::from(prev[base + w])
                + w11 * f32::from(prev[base + w + 1]);
            g_idx += 1;
        }
    }

    let side = (2 * rad + 1) as usize;
    let k = side * side;
    let mut patch_t = [0.0_f32; 81];
    let mut patch_gx = [0.0_f32; 81];
    let mut patch_gy = [0.0_f32; 81];
    let mut gxx = 0.0_f32;
    let mut gxy = 0.0_f32;
    let mut gyy = 0.0_f32;
    let mut sum_t = 0.0_f32;
    let mut p_idx = 0_usize;

    for gy in 1..=side {
        let r_mid = gy * grid_side;
        let r_up = (gy - 1) * grid_side;
        let r_dn = (gy + 1) * grid_side;
        for gx in 1..=side {
            let t = grid[r_mid + gx];
            let ix = 0.5 * (grid[r_mid + gx + 1] - grid[r_mid + gx - 1]);
            let iy = 0.5 * (grid[r_dn + gx] - grid[r_up + gx]);
            patch_t[p_idx] = t;
            patch_gx[p_idx] = ix;
            patch_gy[p_idx] = iy;
            sum_t += t;
            gxx += ix * ix;
            gxy += ix * iy;
            gyy += iy * iy;
            p_idx += 1;
        }
    }

    let inv_k = 1.0 / (k as f32);
    let mean_t = sum_t * inv_k;
    let mut var_t = 0.0_f32;
    for val in &mut patch_t[..k] {
        *val -= mean_t;
        var_t += (*val) * (*val);
    }
    let std_t = (var_t * inv_k).sqrt();

    let det = gxx * gyy - gxy * gxy;
    let trace = gxx + gyy;
    let disc = (trace * trace - 4.0 * det).max(0.0).sqrt();
    let min_eig = 0.5 * (trace - disc);
    if det.abs() < 1e-4 || min_eig < min_eig_thresh {
        return None;
    }
    let inv_det = 1.0 / det;

    let mut cx = init_x.clamp(margin, max_x);
    let mut cy = init_y.clamp(margin, max_y);
    let mut patch_c = [0.0_f32; 81];

    for _ in 0..max_iters {
        let cx_i = cx.floor() as usize;
        let cy_i = cy.floor() as usize;
        let fxc = cx - (cx_i as f32);
        let fyc = cy - (cy_i as f32);
        let c00 = (1.0 - fxc) * (1.0 - fyc);
        let c10 = fxc * (1.0 - fyc);
        let c01 = (1.0 - fxc) * fyc;
        let c11 = fxc * fyc;

        let mut sum_c = 0.0_f32;
        let mut idx = 0_usize;
        for dy in -rad..=rad {
            let row = ((cy_i as isize + dy) as usize) * w;
            for dx in -rad..=rad {
                let base = row + ((cx_i as isize + dx) as usize);
                let ic = c00 * f32::from(curr[base])
                    + c10 * f32::from(curr[base + 1])
                    + c01 * f32::from(curr[base + w])
                    + c11 * f32::from(curr[base + w + 1]);
                patch_c[idx] = ic;
                sum_c += ic;
                idx += 1;
            }
        }
        let mean_c = sum_c * inv_k;
        let mut var_c = 0.0_f32;
        for val in &mut patch_c[..k] {
            *val -= mean_c;
            var_c += (*val) * (*val);
        }
        let std_c = (var_c * inv_k).sqrt();
        // Affine gain-contrast normalization cancels multiplicative auto-exposure jumps
        let gain_scale = if std_t > 3.0 && std_c > 3.0 {
            (std_t / std_c).clamp(0.45, 2.25)
        } else {
            1.0
        };

        let mut bx = 0.0_f32;
        let mut by = 0.0_f32;
        for i in 0..k {
            let diff = patch_t[i] - patch_c[i] * gain_scale;
            bx += diff * patch_gx[i];
            by += diff * patch_gy[i];
        }

        let step_x = inv_det * (gyy * bx - gxy * by);
        let step_y = inv_det * (-gxy * bx + gxx * by);
        cx += step_x;
        cy += step_y;

        if cx < margin || cy < margin || cx >= max_x || cy >= max_y {
            return None;
        }
        if step_x * step_x + step_y * step_y < 1e-4 {
            break;
        }
    }

    let max_shift = (w.max(h) as f32) * 0.25;
    if (cx - init_x).abs() > max_shift || (cy - init_y).abs() > max_shift {
        return None;
    }
    Some((cx, cy))
}
