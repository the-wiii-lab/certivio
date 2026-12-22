use kornia_apriltag::{AprilTagDecoder, DecodeTagsConfig};
use kornia_image::{Image, ImageSize};
use nalgebra::{Matrix3, SMatrix, Vector3};
use rp_domain::{AprilTagDetection, BoundedVec, GrayImageBuf, PinholeRadTan, Pose3, TagId};

use crate::error::VisionError;

pub struct AprilTagEngine {
    decoder: AprilTagDecoder,
    width: usize,
    height: usize,
    tag_size_m: f64,
    scratch_image: Image<u8, 1>,
}

impl std::fmt::Debug for AprilTagEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AprilTagEngine")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("tag_size_m", &self.tag_size_m)
            .finish_non_exhaustive()
    }
}

impl AprilTagEngine {
    pub fn new(width: usize, height: usize, tag_size_m: f64) -> Result<Self, VisionError> {
        let size = ImageSize { width, height };
        let config = DecodeTagsConfig::all().map_err(|e| VisionError::AprilTag(e.to_string()))?;
        let decoder =
            AprilTagDecoder::new(config, size).map_err(|e| VisionError::AprilTag(e.to_string()))?;
        let scratch_image = Image::new(size, vec![0_u8; width * height])
            .map_err(|e| VisionError::AprilTag(e.to_string()))?;
        Ok(Self {
            decoder,
            width,
            height,
            tag_size_m: tag_size_m.max(1e-3),
            scratch_image,
        })
    }

    pub fn detect(
        &mut self,
        gray: &GrayImageBuf,
        intrinsics: PinholeRadTan,
        out: &mut BoundedVec<AprilTagDetection>,
    ) -> Result<(), VisionError> {
        out.clear();
        if gray.width() != self.width || gray.height() != self.height {
            return Err(VisionError::DimensionMismatch {
                expected_w: self.width,
                expected_h: self.height,
                actual_w: gray.width(),
                actual_h: gray.height(),
            });
        }
        self.scratch_image
            .as_slice_mut()
            .copy_from_slice(gray.as_slice());

        let detections = self
            .decoder
            .decode(&self.scratch_image)
            .map_err(|e| VisionError::AprilTag(e.to_string()))?;

        for det in detections {
            // kornia-apriltag returns [TR, BR, BL, TL]; normalize at boundary to [TL, TR, BR, BL]
            let corners = [
                [
                    f64::from(det.quad.corners[3].x),
                    f64::from(det.quad.corners[3].y),
                ],
                [
                    f64::from(det.quad.corners[0].x),
                    f64::from(det.quad.corners[0].y),
                ],
                [
                    f64::from(det.quad.corners[1].x),
                    f64::from(det.quad.corners[1].y),
                ],
                [
                    f64::from(det.quad.corners[2].x),
                    f64::from(det.quad.corners[2].y),
                ],
            ];
            let center = [
                0.25 * (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]),
                0.25 * (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]),
            ];
            let pose = estimate_planar_tag_pose(&corners, intrinsics, self.tag_size_m);
            let _ = out.push(AprilTagDetection {
                id: TagId::new(det.id),
                corners_px: corners,
                center_px: center,
                decision_margin: det.decision_margin,
                pose_in_camera: pose,
            });
        }
        // Canonical deterministic ordering independent of kornia-apriltag rayon thread scheduling
        out.sort_by(|a, b| {
            a.id.cmp(&b.id)
                .then_with(|| a.center_px[0].total_cmp(&b.center_px[0]))
                .then_with(|| a.center_px[1].total_cmp(&b.center_px[1]))
        });
        self.decoder.clear();
        Ok(())
    }
}

#[must_use]
pub fn estimate_planar_tag_pose(
    corners_px: &[[f64; 2]; 4],
    intrinsics: PinholeRadTan,
    tag_size_m: f64,
) -> Option<Pose3> {
    let half = 0.5 * tag_size_m;
    let obj = [[-half, -half], [half, -half], [half, half], [-half, half]];

    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for i in 0..4 {
        let (xn, yn) = intrinsics.unproject_pinhole(corners_px[i][0], corners_px[i][1]);
        let ox = obj[i][0];
        let oy = obj[i][1];
        let r1 = nalgebra::SVector::<f64, 9>::from_column_slice(&[
            -ox,
            -oy,
            -1.0,
            0.0,
            0.0,
            0.0,
            xn * ox,
            xn * oy,
            xn,
        ]);
        let r2 = nalgebra::SVector::<f64, 9>::from_column_slice(&[
            0.0,
            0.0,
            0.0,
            -ox,
            -oy,
            -1.0,
            yn * ox,
            yn * oy,
            yn,
        ]);
        ata += r1 * r1.transpose() + r2 * r2.transpose();
    }

    let eig = ata.symmetric_eigen();
    let mut min_idx = 0_usize;
    let mut min_val = f64::INFINITY;
    for idx in 0..9 {
        if eig.eigenvalues[idx] < min_val {
            min_val = eig.eigenvalues[idx];
            min_idx = idx;
        }
    }
    let hv = eig.eigenvectors.column(min_idx);
    let mut h = Matrix3::new(
        hv[0], hv[1], hv[2], hv[3], hv[4], hv[5], hv[6], hv[7], hv[8],
    );
    if h[(2, 2)] < 0.0 {
        h = -h;
    }

    let h1 = h.column(0).into_owned();
    let h2 = h.column(1).into_owned();
    let h3 = h.column(2).into_owned();

    let lambda = 0.5 * (h1.norm() + h2.norm());
    if lambda < 1e-12 || !lambda.is_finite() {
        return None;
    }
    let r1 = h1 / lambda;
    let r2 = h2 / lambda;
    let mut t = h3 / lambda;
    let mut r3 = r1.cross(&r2);

    if t.z < 0.0 {
        t = -t;
        r3 = -r3;
    }

    let approx_rot = Matrix3::from_columns(&[r1, r2, r3]);
    let svd = approx_rot.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let mut rot = u * v_t;
    if rot.determinant() < 0.0 {
        let mut d = Matrix3::identity();
        d[(2, 2)] = -1.0;
        rot = u * d * v_t;
    }

    let init_pose =
        Pose3::from_rotation_matrix_and_translation(rot, Vector3::new(t.x, t.y, t.z)).ok()?;
    Some(refine_planar_pose_gn(
        init_pose, &obj, corners_px, intrinsics,
    ))
}

fn refine_planar_pose_gn(
    initial: Pose3,
    obj_xy: &[[f64; 2]; 4],
    corners_px: &[[f64; 2]; 4],
    intrinsics: PinholeRadTan,
) -> Pose3 {
    let mut pose = initial;
    let fx = intrinsics.fx();
    let fy = intrinsics.fy();

    for _ in 0..8 {
        let mut h_mat = SMatrix::<f64, 6, 6>::zeros();
        let mut b_vec = nalgebra::SVector::<f64, 6>::zeros();

        for i in 0..4 {
            let p_cam =
                pose.transform_point(nalgebra::Point3::new(obj_xy[i][0], obj_xy[i][1], 0.0));
            if p_cam.z <= 1e-4 {
                return pose;
            }
            let Some((u_pred, v_pred)) = intrinsics.project_pinhole(p_cam) else {
                return pose;
            };
            let ru = u_pred - corners_px[i][0];
            let rv = v_pred - corners_px[i][1];

            let x = p_cam.x;
            let y = p_cam.y;
            let z = p_cam.z;
            let inv_z = 1.0 / z;
            let inv_z2 = inv_z * inv_z;

            // Left-perturbation SE(3) Jacobian of projection: d(u,v)/d(omega, v)
            let ju = nalgebra::SVector::<f64, 6>::from_column_slice(&[
                -fx * x * y * inv_z2,
                fx * (1.0 + x * x * inv_z2),
                -fx * y * inv_z,
                fx * inv_z,
                0.0,
                -fx * x * inv_z2,
            ]);
            let jv = nalgebra::SVector::<f64, 6>::from_column_slice(&[
                -fy * (1.0 + y * y * inv_z2),
                fy * x * y * inv_z2,
                fy * x * inv_z,
                0.0,
                fy * inv_z,
                -fy * y * inv_z2,
            ]);

            h_mat += ju * ju.transpose() + jv * jv.transpose();
            b_vec += ju * ru + jv * rv;
        }

        for d in 0..6 {
            h_mat[(d, d)] += 1e-4;
        }
        let Some(chol) = h_mat.cholesky() else {
            break;
        };
        let xi = chol.solve(&(-b_vec));
        let w = Vector3::new(xi[0], xi[1], xi[2]);
        let v = Vector3::new(xi[3], xi[4], xi[5]);
        let theta = w.norm();
        let skew = Matrix3::new(0.0, -w.z, w.y, w.z, 0.0, -w.x, -w.y, w.x, 0.0);
        let d_rot = if theta < 1e-8 {
            Matrix3::identity() + skew
        } else {
            let a = theta.sin() / theta;
            let b = (1.0 - theta.cos()) / (theta * theta);
            Matrix3::identity() + skew * a + (skew * skew) * b
        };
        if let Ok(delta) = Pose3::from_rotation_matrix_and_translation(d_rot, v) {
            pose = delta.compose(&pose);
        }
        if xi.norm() < 1e-7 {
            break;
        }
    }
    pose
}

const TAG36H11_BIT_X: [usize; 36] = [
    1, 2, 3, 4, 5, 2, 3, 4, 3, 6, 6, 6, 6, 6, 5, 5, 5, 4, 6, 5, 4, 3, 2, 5, 4, 3, 4, 1, 1, 1, 1, 1,
    2, 2, 2, 3,
];
const TAG36H11_BIT_Y: [usize; 36] = [
    1, 1, 1, 1, 1, 2, 2, 2, 3, 1, 2, 3, 4, 5, 2, 3, 4, 3, 6, 6, 6, 6, 6, 5, 5, 5, 4, 6, 5, 4, 3, 2,
    5, 4, 3, 4,
];
const TAG36H11_CODES: [u64; 5] = [
    0x0000_000d_7e00_984b,
    0x0000_000d_da66_4ca7,
    0x0000_000d_c4a1_c821,
    0x0000_000e_17b4_70e9,
    0x0000_000e_f91d_01b1,
];

#[must_use]
pub fn tag36h11_grid_10x10(tag_id: usize) -> Option<[[u8; 10]; 10]> {
    let code = *TAG36H11_CODES.get(tag_id)?;
    let mut grid = [[245_u8; 10]; 10];
    for row in &mut grid[1..9] {
        row[1..9].fill(15_u8);
    }
    for bit_idx in 0..36_usize {
        let bit = (code >> (35 - bit_idx)) & 1;
        let gx = TAG36H11_BIT_X[bit_idx] + 1;
        let gy = TAG36H11_BIT_Y[bit_idx] + 1;
        grid[gy][gx] = if bit == 1 { 245_u8 } else { 15_u8 };
    }
    Some(grid)
}

pub fn render_projected_tag36h11(
    tag_id: usize,
    tag_pose_in_camera: Pose3,
    tag_size_m: f64,
    intrinsics: PinholeRadTan,
    dst: &mut GrayImageBuf,
) -> bool {
    let Some(grid) = tag36h11_grid_10x10(tag_id) else {
        return false;
    };
    let cam_from_tag = tag_pose_in_camera;
    let tag_from_cam = cam_from_tag.inverse();
    let r_tc = tag_from_cam.rotation_matrix();
    let t_tc = tag_from_cam.translation();

    // Outer quiet zone is 10/8 of inner black-border tag_size_m
    let half_border = 0.5 * tag_size_m;
    let cell_m = tag_size_m / 8.0;
    let half_total = half_border + cell_m;

    let w = dst.width();
    let h = dst.height();
    let pixels = dst.as_mut_slice();

    for y in 0..h {
        for x in 0..w {
            let (xn, yn) = intrinsics.unproject_pinhole(x as f64 + 0.5, y as f64 + 0.5);
            let ray_cam = Vector3::new(xn, yn, 1.0);
            let ray_tag = r_tc * ray_cam;
            if ray_tag.z.abs() < 1e-8 {
                continue;
            }
            let s = -t_tc.z / ray_tag.z;
            if s <= 0.05 {
                continue;
            }
            let p_tag = t_tc + ray_tag * s;
            if p_tag.x.abs() <= half_total && p_tag.y.abs() <= half_total {
                let gx = (((p_tag.x + half_total) / cell_m).floor() as isize).clamp(0, 9) as usize;
                let gy = (((p_tag.y + half_total) / cell_m).floor() as isize).clamp(0, 9) as usize;
                pixels[y * w + x] = grid[gy][gx];
            }
        }
    }
    true
}
