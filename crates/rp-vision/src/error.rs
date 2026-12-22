use rp_domain::DomainError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error(transparent)]
    Domain(#[from] DomainError),
    #[error(
        "undistort image dimension mismatch: expected {expected_w}x{expected_h}, got {actual_w}x{actual_h}"
    )]
    DimensionMismatch {
        expected_w: usize,
        expected_h: usize,
        actual_w: usize,
        actual_h: usize,
    },
    #[error("apriltag detector failed: {0}")]
    AprilTag(String),
    #[error("degenerate geometry: {0}")]
    DegenerateGeometry(&'static str),
}
