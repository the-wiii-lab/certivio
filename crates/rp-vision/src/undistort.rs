use nalgebra::{Matrix3, Vector3};
use rp_domain::{GrayImageBuf, PinholeRadTan, Pose3};

use crate::error::VisionError;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LutEntry {
    idx_tl: u32,
    w00: u8,
    w10: u8,
    w01: u8,
    w11: u8,
}

#[derive(Debug, Clone)]
pub struct UndistortLut {
    width: usize,
    height: usize,
    pub(crate) entries: Vec<LutEntry>,
}

impl UndistortLut {
    #[must_use]
    pub fn build(intrinsics: PinholeRadTan) -> Self {
        Self::build_with_rectification(intrinsics, Matrix3::identity(), intrinsics)
    }

    #[must_use]
    pub fn build_with_rectification(
        src_intrinsics: PinholeRadTan,
        rot_rect_to_orig: Matrix3<f64>,
        rect_intrinsics: PinholeRadTan,
    ) -> Self {
        let width = rect_intrinsics.width();
        let height = rect_intrinsics.height();
        let src_w = src_intrinsics.width();
        let src_h = src_intrinsics.height();
        let mut entries = vec![LutEntry::default(); width * height];

        let max_x = (src_w.saturating_sub(2)) as f64;
        let max_y = (src_h.saturating_sub(2)) as f64;

        for y in 0..height {
            let yr = (y as f64 - rect_intrinsics.cy()) / rect_intrinsics.fy();
            for x in 0..width {
                let xr = (x as f64 - rect_intrinsics.cx()) / rect_intrinsics.fx();
                let ray_orig = rot_rect_to_orig * Vector3::new(xr, yr, 1.0);
                if ray_orig.z <= 1e-6 {
                    continue;
                }
                let xn = ray_orig.x / ray_orig.z;
                let yn = ray_orig.y / ray_orig.z;
                let (xd, yd) = src_intrinsics.distort_normalized(xn, yn);
                let ud = src_intrinsics.fx() * xd + src_intrinsics.cx();
                let vd = src_intrinsics.fy() * yd + src_intrinsics.cy();

                let dst_idx = y * width + x;
                if ud >= 0.0 && vd >= 0.0 && ud <= max_x && vd <= max_y {
                    let x0 = ud.floor() as usize;
                    let y0 = vd.floor() as usize;
                    let fx = ud - (x0 as f64);
                    let fy = vd - (y0 as f64);
                    let ifx = 1.0 - fx;
                    let ify = 1.0 - fy;

                    let mut w00 = (ifx * ify * 255.0).round() as u16;
                    let w10 = (fx * ify * 255.0).round() as u16;
                    let w01 = (ifx * fy * 255.0).round() as u16;
                    let w11 = (fx * fy * 255.0).round() as u16;
                    let sum = w00 + w10 + w01 + w11;
                    if sum < 255 {
                        w00 += 255 - sum;
                    }

                    entries[dst_idx] = LutEntry {
                        idx_tl: (y0 * src_w + x0) as u32,
                        w00: w00.min(255) as u8,
                        w10: w10.min(255) as u8,
                        w01: w01.min(255) as u8,
                        w11: w11.min(255) as u8,
                    };
                }
            }
        }

        Self {
            width,
            height,
            entries,
        }
    }

    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    pub fn remap_into(
        &self,
        src: &[u8],
        src_width: usize,
        src_height: usize,
        dst: &mut GrayImageBuf,
    ) -> Result<(), VisionError> {
        if src_width != self.width || src_height != self.height {
            return Err(VisionError::DimensionMismatch {
                expected_w: self.width,
                expected_h: self.height,
                actual_w: src_width,
                actual_h: src_height,
            });
        }
        if dst.width() != self.width || dst.height() != self.height {
            return Err(VisionError::DimensionMismatch {
                expected_w: self.width,
                expected_h: self.height,
                actual_w: dst.width(),
                actual_h: dst.height(),
            });
        }
        let expected_len = self.width * self.height;
        if src.len() != expected_len {
            return Err(VisionError::Domain(
                rp_domain::DomainError::ImageBufferLengthMismatch {
                    expected: expected_len,
                    actual: src.len(),
                },
            ));
        }

        remap_rows_into(self, src, 0, self.height, dst.as_mut_slice());
        Ok(())
    }
}

/// Bit-exact row-striped Bouguet bilinear LUT remap (`#![forbid(unsafe_code)]`, 0 heap allocs).
/// Processes rows `[y_start, y_end)` into `out_stripe` (length `(y_end - y_start) * lut.width()`).
pub fn remap_rows_into(
    lut: &UndistortLut,
    src: &[u8],
    y_start: usize,
    y_end: usize,
    out_stripe: &mut [u8],
) {
    let w = lut.width;
    let start_px = y_start * w;
    let end_px = (y_end * w).min(lut.entries.len());
    let len = end_px.saturating_sub(start_px).min(out_stripe.len());
    let entries = &lut.entries[start_px..start_px + len];
    let out = &mut out_stripe[..len];
    let src_len = src.len();
    for (pixel_out, entry) in out.iter_mut().zip(entries.iter()) {
        let base = entry.idx_tl as usize;
        if base + w + 1 < src_len {
            let p00 = u32::from(src[base]);
            let p10 = u32::from(src[base + 1]);
            let p01 = u32::from(src[base + w]);
            let p11 = u32::from(src[base + w + 1]);
            let acc = p00 * u32::from(entry.w00)
                + p10 * u32::from(entry.w10)
                + p01 * u32::from(entry.w01)
                + p11 * u32::from(entry.w11);
            *pixel_out = ((acc + 128) >> 8).min(255) as u8;
        } else {
            *pixel_out = 0;
        }
    }
}

#[derive(Debug, Clone)]
pub struct StereoRectifier {
    pub left_lut: UndistortLut,
    pub right_lut: UndistortLut,
    pub rect_intrinsics: PinholeRadTan,
    pub baseline_m: f64,
    pub rot_cam0_from_rect: Matrix3<f64>,
    pub t_body_from_rect0: Pose3,
}

impl StereoRectifier {
    pub fn build(
        cam0_intr: PinholeRadTan,
        cam1_intr: PinholeRadTan,
        t_body_from_cam0: Pose3,
        t_body_from_cam1: Pose3,
    ) -> Result<Self, VisionError> {
        let t_c0_from_c1 = t_body_from_cam0.inverse().compose(&t_body_from_cam1);
        let t_vec = t_c0_from_c1.translation();
        let baseline_m = t_vec.norm();
        if baseline_m < 1e-4 {
            return Err(VisionError::DegenerateGeometry(
                "stereo baseline must be positive",
            ));
        }

        let r_c0_from_c1 = t_c0_from_c1.rotation_matrix();

        // Bouguet stereo rectification: align rectified x-axis with baseline (cam0 -> cam1)
        let e1 = t_vec / baseline_m;
        let z_avg = (Vector3::z() + r_c0_from_c1 * Vector3::z()).normalize();
        let e2 = z_avg.cross(&e1).normalize();
        let e3 = e1.cross(&e2).normalize();

        // Rows of r_rect_from_c0 are rectified basis axes expressed in cam0 coordinates
        let r_rect_from_c0 = Matrix3::from_rows(&[e1.transpose(), e2.transpose(), e3.transpose()]);
        let r_c0_from_rect = r_rect_from_c0.transpose();
        let r_c1_from_rect = r_c0_from_c1.transpose() * r_c0_from_rect;

        let f_rect = 0.5 * (cam0_intr.fx() + cam1_intr.fx());
        let rect_intrinsics = PinholeRadTan::new(
            cam0_intr.width(),
            cam0_intr.height(),
            f_rect,
            f_rect,
            0.5 * (cam0_intr.cx() + cam1_intr.cx()),
            0.5 * (cam0_intr.cy() + cam1_intr.cy()),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )?;

        let left_lut =
            UndistortLut::build_with_rectification(cam0_intr, r_c0_from_rect, rect_intrinsics);
        let right_lut =
            UndistortLut::build_with_rectification(cam1_intr, r_c1_from_rect, rect_intrinsics);

        let r_c0_rect0 =
            Pose3::from_rotation_matrix_and_translation(r_c0_from_rect, Vector3::zeros())?;
        let t_body_from_rect0 = t_body_from_cam0.compose(&r_c0_rect0);

        Ok(Self {
            left_lut,
            right_lut,
            rect_intrinsics,
            baseline_m,
            rot_cam0_from_rect: r_c0_from_rect,
            t_body_from_rect0,
        })
    }
}
