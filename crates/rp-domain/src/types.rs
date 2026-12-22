use nalgebra::{Isometry3, Matrix3, Point3, Quaternion, Translation3, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

use crate::buffers::validate_dimensions;
use crate::error::DomainError;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct TimestampNs(u64);

impl TimestampNs {
    #[must_use]
    pub const fn new(ns: u64) -> Self {
        Self(ns)
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[must_use]
    pub fn as_secs_f64(self) -> f64 {
        (self.0 as f64) * 1e-9
    }

    pub fn checked_delta_ns(self, earlier: Self) -> Result<u64, DomainError> {
        self.0
            .checked_sub(earlier.0)
            .ok_or(DomainError::NonMonotonicTimestamp {
                prev_ns: earlier.0,
                next_ns: self.0,
            })
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct FrameId(u64);

impl FrameId {
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct TagId(u16);

impl TagId {
    #[must_use]
    pub const fn new(id: u16) -> Self {
        Self(id)
    }

    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CameraDistortion {
    RadTan {
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
        k3: f64,
    },
    Equidistant {
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
    },
}

impl Default for CameraDistortion {
    fn default() -> Self {
        Self::RadTan {
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PinholeRadTan {
    width: usize,
    height: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    p1: f64,
    p2: f64,
    k3: f64,
    #[serde(default)]
    model: CameraDistortion,
}

impl PinholeRadTan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: usize,
        height: usize,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
        k3: f64,
    ) -> Result<Self, DomainError> {
        validate_dimensions(width, height)?;
        let all_finite = [fx, fy, cx, cy, k1, k2, p1, p2, k3]
            .into_iter()
            .all(f64::is_finite);
        if !all_finite {
            return Err(DomainError::InvalidIntrinsics {
                reason: "all intrinsic parameters must be finite",
            });
        }
        if fx <= 0.0 || fy <= 0.0 {
            return Err(DomainError::InvalidIntrinsics {
                reason: "focal lengths fx and fy must be strictly positive",
            });
        }
        Ok(Self {
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
            p1,
            p2,
            k3,
            model: CameraDistortion::RadTan { k1, k2, p1, p2, k3 },
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_equidistant(
        width: usize,
        height: usize,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
    ) -> Result<Self, DomainError> {
        validate_dimensions(width, height)?;
        let all_finite = [fx, fy, cx, cy, k1, k2, k3, k4]
            .into_iter()
            .all(f64::is_finite);
        if !all_finite {
            return Err(DomainError::InvalidIntrinsics {
                reason: "all intrinsic parameters must be finite",
            });
        }
        if fx <= 0.0 || fy <= 0.0 {
            return Err(DomainError::InvalidIntrinsics {
                reason: "focal lengths fx and fy must be strictly positive",
            });
        }
        Ok(Self {
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
            p1: k3,
            p2: k4,
            k3: 0.0,
            model: CameraDistortion::Equidistant { k1, k2, k3, k4 },
        })
    }

    #[must_use]
    pub fn euroc_cam0_default() -> Self {
        let (k1, k2, p1, p2, k3) = (
            -0.283_408_11,
            0.073_959_07,
            0.000_193_59,
            1.761_871_14e-5,
            0.0,
        );
        Self {
            width: 752,
            height: 480,
            fx: 458.654,
            fy: 457.296,
            cx: 367.215,
            cy: 248.375,
            k1,
            k2,
            p1,
            p2,
            k3,
            model: CameraDistortion::RadTan { k1, k2, p1, p2, k3 },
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

    #[must_use]
    pub const fn fx(&self) -> f64 {
        self.fx
    }

    #[must_use]
    pub const fn fy(&self) -> f64 {
        self.fy
    }

    #[must_use]
    pub const fn cx(&self) -> f64 {
        self.cx
    }

    #[must_use]
    pub const fn cy(&self) -> f64 {
        self.cy
    }

    #[must_use]
    pub const fn distortion(&self) -> [f64; 5] {
        [self.k1, self.k2, self.p1, self.p2, self.k3]
    }

    #[must_use]
    pub const fn distortion_model(&self) -> CameraDistortion {
        self.model
    }

    #[must_use]
    pub const fn is_equidistant(&self) -> bool {
        matches!(self.model, CameraDistortion::Equidistant { .. })
    }

    #[must_use]
    pub fn k_matrix(&self) -> Matrix3<f64> {
        Matrix3::new(self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0)
    }

    #[inline]
    #[must_use]
    pub fn distort_normalized(&self, x: f64, y: f64) -> (f64, f64) {
        match self.model {
            CameraDistortion::RadTan { k1, k2, p1, p2, k3 } => {
                let r2 = x * x + y * y;
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
                let xy = x * y;
                let xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x);
                let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy;
                (xd, yd)
            }
            CameraDistortion::Equidistant { k1, k2, k3, k4 } => {
                let r = x.hypot(y);
                if r < 1e-12 {
                    return (x, y);
                }
                let theta = r.atan();
                let t2 = theta * theta;
                let t4 = t2 * t2;
                let t6 = t4 * t2;
                let t8 = t4 * t4;
                let theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
                let scale = theta_d / r;
                (x * scale, y * scale)
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn project_pinhole(&self, point_cam: Point3<f64>) -> Option<(f64, f64)> {
        if point_cam.z <= 1e-6 {
            return None;
        }
        let u = self.fx * (point_cam.x / point_cam.z) + self.cx;
        let v = self.fy * (point_cam.y / point_cam.z) + self.cy;
        Some((u, v))
    }

    #[inline]
    #[must_use]
    pub fn project_distorted(&self, point_cam: Point3<f64>) -> Option<(f64, f64)> {
        if point_cam.z <= 1e-6 {
            return None;
        }
        let xn = point_cam.x / point_cam.z;
        let yn = point_cam.y / point_cam.z;
        let (xd, yd) = self.distort_normalized(xn, yn);
        Some((self.fx * xd + self.cx, self.fy * yd + self.cy))
    }

    #[inline]
    #[must_use]
    pub fn unproject_pinhole(&self, u: f64, v: f64) -> (f64, f64) {
        ((u - self.cx) / self.fx, (v - self.cy) / self.fy)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose3 {
    iso: Isometry3<f64>,
}

impl Default for Pose3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Pose3 {
    #[must_use]
    pub fn identity() -> Self {
        Self {
            iso: Isometry3::identity(),
        }
    }

    pub fn from_translation_quaternion(
        translation: [f64; 3],
        quat_wxyz: [f64; 4],
    ) -> Result<Self, DomainError> {
        if !translation.into_iter().all(f64::is_finite)
            || !quat_wxyz.into_iter().all(f64::is_finite)
        {
            return Err(DomainError::InvalidPose {
                reason: "translation and quaternion must be finite",
            });
        }
        let norm_sq = quat_wxyz[0] * quat_wxyz[0]
            + quat_wxyz[1] * quat_wxyz[1]
            + quat_wxyz[2] * quat_wxyz[2]
            + quat_wxyz[3] * quat_wxyz[3];
        if norm_sq < 1e-12 {
            return Err(DomainError::InvalidPose {
                reason: "quaternion norm is zero",
            });
        }
        let q = UnitQuaternion::new_normalize(Quaternion::new(
            quat_wxyz[0],
            quat_wxyz[1],
            quat_wxyz[2],
            quat_wxyz[3],
        ));
        let canonical_q = canonicalize_quaternion(q);
        let iso = Isometry3::from_parts(
            Translation3::new(translation[0], translation[1], translation[2]),
            canonical_q,
        );
        Ok(Self { iso })
    }

    pub fn from_rotation_matrix_and_translation(
        rotation: Matrix3<f64>,
        translation: Vector3<f64>,
    ) -> Result<Self, DomainError> {
        if !rotation.iter().all(|v| v.is_finite()) || !translation.iter().all(|v| v.is_finite()) {
            return Err(DomainError::InvalidPose {
                reason: "rotation or translation contains non-finite values",
            });
        }
        let det = rotation.determinant();
        if (det - 1.0).abs() > 1e-2 {
            return Err(DomainError::InvalidPose {
                reason: "rotation matrix determinant must be +1",
            });
        }
        let rot = nalgebra::Rotation3::from_matrix_unchecked(rotation);
        let q = canonicalize_quaternion(UnitQuaternion::from_rotation_matrix(&rot));
        Ok(Self {
            iso: Isometry3::from_parts(Translation3::from(translation), q),
        })
    }

    #[must_use]
    pub fn from_isometry_checked(iso: Isometry3<f64>) -> Self {
        let q = canonicalize_quaternion(UnitQuaternion::new_normalize(*iso.rotation.quaternion()));
        let t = iso.translation.vector;
        debug_assert!(t.iter().all(|v| v.is_finite()));
        Self {
            iso: Isometry3::from_parts(Translation3::from(t), q),
        }
    }

    #[must_use]
    pub fn isometry(&self) -> &Isometry3<f64> {
        &self.iso
    }

    #[must_use]
    pub fn translation(&self) -> Vector3<f64> {
        self.iso.translation.vector
    }

    #[must_use]
    pub fn rotation_matrix(&self) -> Matrix3<f64> {
        *self.iso.rotation.to_rotation_matrix().matrix()
    }

    #[must_use]
    pub fn quaternion_wxyz(&self) -> [f64; 4] {
        let q = canonicalize_quaternion(self.iso.rotation);
        [q.w, q.i, q.j, q.k]
    }

    #[must_use]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self::from_isometry_checked(self.iso * rhs.iso)
    }

    #[must_use]
    pub fn inverse(&self) -> Self {
        Self::from_isometry_checked(self.iso.inverse())
    }

    #[must_use]
    pub fn relative_to(&self, target: &Self) -> Self {
        Self::from_isometry_checked(self.iso.inverse() * target.iso)
    }

    #[must_use]
    pub fn transform_point(&self, pt: Point3<f64>) -> Point3<f64> {
        self.iso.transform_point(&pt)
    }

    #[must_use]
    pub fn transform_point3d(&self, pt: crate::perception::Point3d) -> crate::perception::Point3d {
        let p = self.iso.transform_point(&Point3::new(pt.x, pt.y, pt.z));
        crate::perception::Point3d::new(p.x, p.y, p.z)
    }

    #[must_use]
    pub fn translation_error_m(&self, other: &Self) -> f64 {
        (self.translation() - other.translation()).norm()
    }

    #[must_use]
    pub fn rotation_error_rad(&self, other: &Self) -> f64 {
        let rel = self.iso.rotation.inverse() * other.iso.rotation;
        rel.angle()
    }

    #[must_use]
    pub fn to_canonical_bytes(&self) -> [u8; 56] {
        let t = self.translation();
        let q = self.quaternion_wxyz();
        let vals = [t.x, t.y, t.z, q[0], q[1], q[2], q[3]];
        let mut out = [0_u8; 56];
        for (idx, val) in vals.into_iter().enumerate() {
            let normalized = if val == 0.0 { 0.0_f64 } else { val };
            out[idx * 8..(idx + 1) * 8].copy_from_slice(&normalized.to_le_bytes());
        }
        out
    }

    pub fn from_canonical_bytes(bytes: &[u8; 56]) -> Result<Self, DomainError> {
        let mut vals = [0.0_f64; 7];
        for (idx, slot) in vals.iter_mut().enumerate() {
            let mut chunk = [0_u8; 8];
            chunk.copy_from_slice(&bytes[idx * 8..(idx + 1) * 8]);
            *slot = f64::from_le_bytes(chunk);
        }
        if !vals.into_iter().all(f64::is_finite) {
            return Err(DomainError::InvalidPose {
                reason: "canonical pose bytes contain non-finite float",
            });
        }
        let norm_sq = vals[3] * vals[3] + vals[4] * vals[4] + vals[5] * vals[5] + vals[6] * vals[6];
        if (norm_sq - 1.0).abs() > 1e-6 {
            return Err(DomainError::InvalidPose {
                reason: "canonical pose quaternion is not unit length",
            });
        }
        let raw_q = Quaternion::new(vals[3], vals[4], vals[5], vals[6]);
        let unit_q = UnitQuaternion::new_unchecked(raw_q);
        let canonical_q = canonicalize_quaternion(unit_q);
        Ok(Self {
            iso: Isometry3::from_parts(Translation3::new(vals[0], vals[1], vals[2]), canonical_q),
        })
    }
}

#[inline]
fn canonicalize_quaternion(q: UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    let raw = q.quaternion();
    if raw.w < 0.0
        || (raw.w == 0.0 && raw.i < 0.0)
        || (raw.w == 0.0 && raw.i == 0.0 && raw.j < 0.0)
        || (raw.w == 0.0 && raw.i == 0.0 && raw.j == 0.0 && raw.k < 0.0)
    {
        UnitQuaternion::new_unchecked(-*raw)
    } else {
        q
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StampedPose {
    pub timestamp: TimestampNs,
    pub frame_id: FrameId,
    pub pose: Pose3,
}
