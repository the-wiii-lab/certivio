pub mod buffers;
pub mod error;
pub mod lie;
pub mod perception;
pub mod rng;
pub mod types;

pub use buffers::{
    BoundedVec, GrayImageBuf, MAX_APRILTAGS, MAX_ICP_ITERATIONS, MAX_IMAGE_HEIGHT, MAX_IMAGE_WIDTH,
    MAX_IMU_SAMPLES_PER_FRAME, MAX_KEYPOINTS, MAX_LOG_RECORD_BYTES, MAX_MATCHES, MAX_POINTS_3D,
    MAX_RANSAC_ITERATIONS, validate_dimensions,
};
pub use error::DomainError;
pub use lie::{
    se3_exp, se3_log, skew3, so3_exp, so3_left_jacobian, so3_left_jacobian_inv, so3_log,
    so3_right_jacobian, so3_right_jacobian_inv,
};
pub use perception::{
    AprilTagDetection, BriefDescriptor, CANONICAL_TELEMETRY_BYTES, FeatureMatch, FrameInput,
    FrameTelemetry, ImuSample, Keypoint, Point3d, StereoCalibration, TrackingState,
};
pub use rng::DeterministicRng;
pub use types::{CameraDistortion, FrameId, PinholeRadTan, Pose3, StampedPose, TagId, TimestampNs};

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn intrinsics_reject_non_positive_focal_lengths() {
        assert!(
            PinholeRadTan::new(640, 480, 0.0, 400.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .is_err()
        );
        assert!(
            PinholeRadTan::new(640, 480, 400.0, -1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .is_err()
        );
        assert!(
            PinholeRadTan::new(
                640,
                480,
                f64::NAN,
                400.0,
                320.0,
                240.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0
            )
            .is_err()
        );
    }

    #[test]
    fn equidistant_fisheye_distortion_matches_kannala_brandt_model() {
        let cam = PinholeRadTan::new_equidistant(
            512, 512, 190.978, 190.973, 254.932, 256.897, 0.003_482, 0.000_715, -0.002_053,
            0.000_203,
        )
        .ok()
        .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
        assert!(cam.is_equidistant());
        let (xd0, yd0) = cam.distort_normalized(0.0, 0.0);
        assert!(xd0.abs() < 1e-12 && yd0.abs() < 1e-12);
        // 45-degree off-axis ray (x=1, y=0 -> r=1, theta=pi/4)
        let (xd, yd) = cam.distort_normalized(1.0, 0.0);
        let th = std::f64::consts::FRAC_PI_4;
        let expected = th
            * (1.0 + 0.003_482 * th.powi(2) + 0.000_715 * th.powi(4) - 0.002_053 * th.powi(6)
                + 0.000_203 * th.powi(8));
        assert!((xd - expected).abs() < 1e-12 && yd.abs() < 1e-12);
    }

    #[test]
    fn pose_canonical_bytes_unify_antipodal_quaternions_and_signed_zero() {
        let p1 = Pose3::from_translation_quaternion([-0.0, 1.0, -2.0], [1.0, 0.0, 0.0, 0.0])
            .ok()
            .unwrap_or_else(Pose3::identity);
        let p2 = Pose3::from_translation_quaternion([0.0, 1.0, -2.0], [-1.0, -0.0, -0.0, -0.0])
            .ok()
            .unwrap_or_else(Pose3::identity);
        assert_eq!(p1.to_canonical_bytes(), p2.to_canonical_bytes());
    }

    proptest! {
        #[test]
        fn pose_compose_inverse_is_identity(
            tx in -100.0_f64..100.0,
            ty in -100.0_f64..100.0,
            tz in -100.0_f64..100.0,
            qw in -1.0_f64..1.0,
            qx in -1.0_f64..1.0,
            qy in -1.0_f64..1.0,
            qz in -1.0_f64..1.0,
        ) {
            prop_assume!(qw*qw + qx*qx + qy*qy + qz*qz > 1e-4);
            let p = Pose3::from_translation_quaternion([tx, ty, tz], [qw, qx, qy, qz]).ok();
            prop_assert!(p.is_some());
            if let Some(pose) = p {
                let id = pose.compose(&pose.inverse());
                prop_assert!(id.translation_error_m(&Pose3::identity()) < 1e-9);
                prop_assert!(id.rotation_error_rad(&Pose3::identity()) < 1e-9);

                let bytes = pose.to_canonical_bytes();
                let decoded = Pose3::from_canonical_bytes(&bytes).ok();
                prop_assert!(decoded.is_some());
                if let Some(d) = decoded {
                    prop_assert_eq!(d.to_canonical_bytes(), bytes);
                }
            }
        }

        #[test]
        fn bounded_vec_never_exceeds_cap(items in proptest::collection::vec(any::<u32>(), 0..128)) {
            let mut bv = BoundedVec::<u32>::with_capacity(32);
            for (idx, item) in items.iter().enumerate() {
                let res = bv.push(*item);
                if idx < 32 {
                    prop_assert!(res.is_ok());
                } else {
                    prop_assert!(res.is_err());
                }
            }
            prop_assert!(bv.len() <= 32);
        }

        #[test]
        fn so3_and_se3_exp_log_are_exact_inverses(
            wx in -1.5_f64..1.5,
            wy in -1.5_f64..1.5,
            wz in -1.5_f64..1.5,
            vx in -5.0_f64..5.0,
            vy in -5.0_f64..5.0,
            vz in -5.0_f64..5.0,
        ) {
            let phi = nalgebra::Vector3::new(wx, wy, wz);
            prop_assume!(phi.norm() < 2.8);
            let rot = so3_exp(phi);
            let phi_rec = so3_log(&rot);
            prop_assert!((phi - phi_rec).norm() < 1e-10);

            let xi = [wx, wy, wz, vx, vy, vz];
            let pose = se3_exp(&xi);
            let xi_rec = se3_log(&pose);
            for i in 0..6 {
                prop_assert!((xi[i] - xi_rec[i]).abs() < 1e-9);
            }
        }
    }
}
