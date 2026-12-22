use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum DomainError {
    #[error("invalid image dimensions {width}x{height} (max {max_width}x{max_height})")]
    InvalidImageDimensions {
        width: usize,
        height: usize,
        max_width: usize,
        max_height: usize,
    },
    #[error("image buffer length mismatch: expected {expected} bytes, got {actual}")]
    ImageBufferLengthMismatch { expected: usize, actual: usize },
    #[error("invalid camera intrinsics: {reason}")]
    InvalidIntrinsics { reason: &'static str },
    #[error("invalid SE(3) pose: {reason}")]
    InvalidPose { reason: &'static str },
    #[error("non-monotonic timestamp: prev={prev_ns}ns, next={next_ns}ns")]
    NonMonotonicTimestamp { prev_ns: u64, next_ns: u64 },
    #[error("bounded buffer capacity exceeded: capacity={capacity}")]
    CapacityExceeded { capacity: usize },
}
