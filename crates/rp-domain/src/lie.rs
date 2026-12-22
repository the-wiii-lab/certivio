use nalgebra::{Matrix3, Vector3};

use crate::types::Pose3;

#[inline]
#[must_use]
pub fn skew3(w: Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -w.z, w.y, w.z, 0.0, -w.x, -w.y, w.x, 0.0)
}

#[must_use]
pub fn so3_exp(phi: Vector3<f64>) -> Matrix3<f64> {
    let theta2 = phi.norm_squared();
    let k = skew3(phi);
    if theta2 < 1e-12 {
        return Matrix3::identity() + k + (k * k) * 0.5;
    }
    let theta = theta2.sqrt();
    let a = theta.sin() / theta;
    let b = (1.0 - theta.cos()) / theta2;
    Matrix3::identity() + k * a + (k * k) * b
}

#[must_use]
pub fn so3_log(r: &Matrix3<f64>) -> Vector3<f64> {
    let trace = r[(0, 0)] + r[(1, 1)] + r[(2, 2)];
    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();

    if theta < 1e-7 {
        return Vector3::new(
            0.5 * (r[(2, 1)] - r[(1, 2)]),
            0.5 * (r[(0, 2)] - r[(2, 0)]),
            0.5 * (r[(1, 0)] - r[(0, 1)]),
        );
    }

    if (std::f64::consts::PI - theta) < 1e-5 {
        let mut axis = Vector3::new(
            ((r[(0, 0)] + 1.0) * 0.5).max(0.0).sqrt(),
            ((r[(1, 1)] + 1.0) * 0.5).max(0.0).sqrt(),
            ((r[(2, 2)] + 1.0) * 0.5).max(0.0).sqrt(),
        );
        if r[(2, 1)] - r[(1, 2)] < 0.0 {
            axis.x = -axis.x;
        }
        if r[(0, 2)] - r[(2, 0)] < 0.0 {
            axis.y = -axis.y;
        }
        if r[(1, 0)] - r[(0, 1)] < 0.0 {
            axis.z = -axis.z;
        }
        let n = axis.norm();
        if n > 1e-12 {
            return axis * (theta / n);
        }
        return Vector3::new(theta, 0.0, 0.0);
    }

    let factor = theta / (2.0 * theta.sin());
    Vector3::new(
        factor * (r[(2, 1)] - r[(1, 2)]),
        factor * (r[(0, 2)] - r[(2, 0)]),
        factor * (r[(1, 0)] - r[(0, 1)]),
    )
}

#[must_use]
pub fn so3_right_jacobian(phi: Vector3<f64>) -> Matrix3<f64> {
    let theta2 = phi.norm_squared();
    let k = skew3(phi);
    if theta2 < 1e-12 {
        return Matrix3::identity() - k * 0.5 + (k * k) * (1.0 / 6.0);
    }
    let theta = theta2.sqrt();
    let a = (1.0 - theta.cos()) / theta2;
    let b = (theta - theta.sin()) / (theta2 * theta);
    Matrix3::identity() - k * a + (k * k) * b
}

#[must_use]
pub fn so3_left_jacobian(phi: Vector3<f64>) -> Matrix3<f64> {
    so3_right_jacobian(-phi)
}

#[must_use]
pub fn so3_left_jacobian_inv(phi: Vector3<f64>) -> Matrix3<f64> {
    let theta2 = phi.norm_squared();
    let k = skew3(phi);
    if theta2 < 1e-12 {
        return Matrix3::identity() - k * 0.5 + (k * k) * (1.0 / 12.0);
    }
    let theta = theta2.sqrt();
    let half_theta = 0.5 * theta;
    let cot_half = half_theta.cos() / half_theta.sin();
    let c = (1.0 - half_theta * cot_half) / theta2;
    Matrix3::identity() - k * 0.5 + (k * k) * c
}

#[must_use]
pub fn so3_right_jacobian_inv(phi: Vector3<f64>) -> Matrix3<f64> {
    so3_left_jacobian_inv(-phi)
}

#[must_use]
pub fn se3_exp(xi: &[f64; 6]) -> Pose3 {
    let omega = Vector3::new(xi[0], xi[1], xi[2]);
    let v = Vector3::new(xi[3], xi[4], xi[5]);
    let rot = so3_exp(omega);
    let left_j = so3_left_jacobian(omega);
    let trans = left_j * v;
    Pose3::from_rotation_matrix_and_translation(rot, trans).unwrap_or_else(|_| Pose3::identity())
}

#[must_use]
pub fn se3_log(pose: &Pose3) -> [f64; 6] {
    let rot = pose.rotation_matrix();
    let omega = so3_log(&rot);
    let left_j_inv = so3_left_jacobian_inv(omega);
    let v = left_j_inv * pose.translation();
    [omega.x, omega.y, omega.z, v.x, v.y, v.z]
}
