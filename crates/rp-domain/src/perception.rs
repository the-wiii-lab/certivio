use serde::{Deserialize, Serialize};

use crate::types::{FrameId, PinholeRadTan, Pose3, TagId, TimestampNs};

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ImuSample {
    pub timestamp: TimestampNs,
    pub gyro_rad_s: [f64; 3],
    pub accel_m_s2: [f64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StereoCalibration {
    pub cam1_intrinsics: PinholeRadTan,
    pub t_body_from_cam0: Pose3,
    pub t_body_from_cam1: Pose3,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub response: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BriefDescriptor(pub [u64; 4]);

impl BriefDescriptor {
    #[inline]
    #[must_use]
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        (self.0[0] ^ other.0[0]).count_ones()
            + (self.0[1] ^ other.0[1]).count_ones()
            + (self.0[2] ^ other.0[2]).count_ones()
            + (self.0[3] ^ other.0[3]).count_ones()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FeatureMatch {
    pub prev_idx: u16,
    pub curr_idx: u16,
    pub distance: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Point3d {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3d {
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub const fn as_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct AprilTagDetection {
    pub id: TagId,
    pub corners_px: [[f64; 2]; 4],
    pub center_px: [f64; 2],
    pub decision_margin: f32,
    pub pose_in_camera: Option<Pose3>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TrackingState {
    Initializing = 0,
    Tracking = 1,
    Degraded = 2,
    Lost = 3,
}

impl TrackingState {
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Initializing),
            1 => Some(Self::Tracking),
            2 => Some(Self::Degraded),
            3 => Some(Self::Lost),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FrameInput<'a> {
    pub timestamp: TimestampNs,
    pub frame_id: FrameId,
    pub width: usize,
    pub height: usize,
    pub gray_pixels: &'a [u8],
    pub point_cloud: &'a [Point3d],
    pub imu_samples: &'a [ImuSample],
    pub metric_scale_hint: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameTelemetry {
    pub timestamp: TimestampNs,
    pub frame_id: FrameId,
    pub tracking_state: TrackingState,
    pub vo_pose: Pose3,
    pub icp_pose: Pose3,
    pub fused_pose: Pose3,
    pub keypoint_count: u32,
    pub match_count: u32,
    pub vo_inlier_count: u32,
    pub icp_inlier_count: u32,
    pub icp_rmse_m: f64,
    pub apriltag_count: u32,
}

pub const CANONICAL_TELEMETRY_BYTES: usize = 213;

impl FrameTelemetry {
    #[must_use]
    pub fn to_canonical_bytes(&self) -> [u8; CANONICAL_TELEMETRY_BYTES] {
        let mut out = [0_u8; CANONICAL_TELEMETRY_BYTES];
        out[0..8].copy_from_slice(&self.timestamp.raw().to_le_bytes());
        out[8..16].copy_from_slice(&self.frame_id.raw().to_le_bytes());
        out[16] = self.tracking_state as u8;
        out[17..73].copy_from_slice(&self.vo_pose.to_canonical_bytes());
        out[73..129].copy_from_slice(&self.icp_pose.to_canonical_bytes());
        out[129..185].copy_from_slice(&self.fused_pose.to_canonical_bytes());
        out[185..189].copy_from_slice(&self.keypoint_count.to_le_bytes());
        out[189..193].copy_from_slice(&self.match_count.to_le_bytes());
        out[193..197].copy_from_slice(&self.vo_inlier_count.to_le_bytes());
        out[197..201].copy_from_slice(&self.icp_inlier_count.to_le_bytes());
        let rmse = if self.icp_rmse_m == 0.0 {
            0.0_f64
        } else {
            self.icp_rmse_m
        };
        out[201..209].copy_from_slice(&rmse.to_le_bytes());
        out[209..213].copy_from_slice(&self.apriltag_count.to_le_bytes());
        out
    }
}
