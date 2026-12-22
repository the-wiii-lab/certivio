use rp_domain::{
    AprilTagDetection, BoundedVec, BriefDescriptor, FeatureMatch, GrayImageBuf, Keypoint,
    MAX_APRILTAGS, MAX_KEYPOINTS, MAX_MATCHES, MAX_POINTS_3D, PinholeRadTan, Point3d,
};

use crate::error::VisionError;
use crate::pyramid::PyramidHalfLevels;

pub const VOXEL_TABLE_SIZE: usize = 16_384;
pub const VOXEL_SLOT_EMPTY: u32 = u32::MAX;
pub const MATCH_GRID_COLS: usize = 8;
pub const MATCH_GRID_ROWS: usize = 6;
pub const MATCH_GRID_CELLS: usize = MATCH_GRID_COLS * MATCH_GRID_ROWS;

#[derive(Debug, Clone)]
pub struct VoxelHashScratch {
    pub keys: Vec<i64>,
    pub point_indices: Vec<u32>,
    pub occupied_slots: Vec<u32>,
}

impl VoxelHashScratch {
    #[must_use]
    pub fn new() -> Self {
        Self {
            keys: vec![0_i64; VOXEL_TABLE_SIZE],
            point_indices: vec![VOXEL_SLOT_EMPTY; VOXEL_TABLE_SIZE],
            occupied_slots: Vec::with_capacity(MAX_POINTS_3D),
        }
    }

    pub fn clear(&mut self) {
        for &slot in &self.occupied_slots {
            self.point_indices[slot as usize] = VOXEL_SLOT_EMPTY;
        }
        self.occupied_slots.clear();
    }

    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.keys.capacity() * size_of::<i64>()
            + (self.point_indices.capacity() + self.occupied_slots.capacity()) * size_of::<u32>()
    }
}

impl Default for VoxelHashScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct GridMatchScratch {
    pub counts: [u16; MATCH_GRID_CELLS],
    pub offsets: [u16; MATCH_GRID_CELLS + 1],
    pub cursors: [u16; MATCH_GRID_CELLS],
    pub items: Vec<u16>,
}

impl GridMatchScratch {
    #[must_use]
    pub fn new() -> Self {
        Self {
            counts: [0; MATCH_GRID_CELLS],
            offsets: [0; MATCH_GRID_CELLS + 1],
            cursors: [0; MATCH_GRID_CELLS],
            items: vec![0_u16; MAX_KEYPOINTS],
        }
    }

    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.items.capacity() * size_of::<u16>()
    }
}

impl Default for GridMatchScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct VisionScratch {
    pub prev_undistorted: GrayImageBuf,
    pub undistorted: GrayImageBuf,
    pub right_rectified: GrayImageBuf,
    pub prev_pyramid: PyramidHalfLevels,
    pub curr_pyramid: PyramidHalfLevels,
    pub prev_right_pyramid: PyramidHalfLevels,
    pub curr_right_pyramid: PyramidHalfLevels,
    pub fast_scores: Vec<u16>,
    pub fast_candidates: BoundedVec<u32>,
    pub raw_keypoints: BoundedVec<Keypoint>,
    pub prev_keypoints: BoundedVec<Keypoint>,
    pub curr_keypoints: BoundedVec<Keypoint>,
    pub prev_descriptors: BoundedVec<BriefDescriptor>,
    pub curr_descriptors: BoundedVec<BriefDescriptor>,
    pub grid_match: GridMatchScratch,
    pub matches: BoundedVec<FeatureMatch>,
    pub norm_prev: BoundedVec<[f64; 2]>,
    pub norm_curr: BoundedVec<[f64; 2]>,
    pub inlier_mask: Vec<u8>,
    pub best_inlier_mask: Vec<u8>,
    pub prev_cloud: BoundedVec<Point3d>,
    pub curr_cloud: BoundedVec<Point3d>,
    pub target_normals: BoundedVec<[f64; 3]>,
    pub icp_correspondences: BoundedVec<(u32, u32, f64)>,
    pub voxel_grid: VoxelHashScratch,
    pub apriltags: BoundedVec<AprilTagDetection>,
    pub cell_counts: Vec<u16>,
    pub klt_tracked_curr: BoundedVec<Keypoint>,
    pub klt_valid_mask: Vec<u8>,
}

impl VisionScratch {
    pub fn new(intrinsics: PinholeRadTan) -> Result<Self, VisionError> {
        let w = intrinsics.width();
        let h = intrinsics.height();
        let prev_undistorted = GrayImageBuf::new(w, h)?;
        let undistorted = GrayImageBuf::new(w, h)?;
        let right_rectified = GrayImageBuf::new(w, h)?;
        let prev_pyramid = PyramidHalfLevels::new(w, h)?;
        let curr_pyramid = PyramidHalfLevels::new(w, h)?;
        let prev_right_pyramid = PyramidHalfLevels::new(w, h)?;
        let curr_right_pyramid = PyramidHalfLevels::new(w, h)?;
        Ok(Self {
            prev_undistorted,
            undistorted,
            right_rectified,
            prev_pyramid,
            curr_pyramid,
            prev_right_pyramid,
            curr_right_pyramid,
            fast_scores: vec![0_u16; w * h],
            fast_candidates: BoundedVec::with_capacity(MAX_KEYPOINTS * 16),
            raw_keypoints: BoundedVec::with_capacity(MAX_KEYPOINTS * 2),
            prev_keypoints: BoundedVec::with_capacity(MAX_KEYPOINTS),
            curr_keypoints: BoundedVec::with_capacity(MAX_KEYPOINTS),
            prev_descriptors: BoundedVec::with_capacity(MAX_KEYPOINTS),
            curr_descriptors: BoundedVec::with_capacity(MAX_KEYPOINTS),
            grid_match: GridMatchScratch::new(),
            matches: BoundedVec::with_capacity(MAX_MATCHES),
            norm_prev: BoundedVec::with_capacity(MAX_MATCHES),
            norm_curr: BoundedVec::with_capacity(MAX_MATCHES),
            inlier_mask: vec![0_u8; MAX_MATCHES],
            best_inlier_mask: vec![0_u8; MAX_MATCHES],
            prev_cloud: BoundedVec::with_capacity(MAX_POINTS_3D),
            curr_cloud: BoundedVec::with_capacity(MAX_POINTS_3D),
            target_normals: BoundedVec::with_capacity(MAX_POINTS_3D),
            icp_correspondences: BoundedVec::with_capacity(MAX_POINTS_3D),
            voxel_grid: VoxelHashScratch::new(),
            apriltags: BoundedVec::with_capacity(MAX_APRILTAGS),
            cell_counts: vec![0_u16; 64],
            klt_tracked_curr: BoundedVec::with_capacity(MAX_KEYPOINTS),
            klt_valid_mask: vec![0_u8; MAX_KEYPOINTS],
        })
    }

    pub fn swap_feature_history(&mut self) {
        std::mem::swap(&mut self.prev_keypoints, &mut self.curr_keypoints);
        std::mem::swap(&mut self.prev_descriptors, &mut self.curr_descriptors);
        std::mem::swap(&mut self.prev_undistorted, &mut self.undistorted);
        std::mem::swap(&mut self.prev_pyramid, &mut self.curr_pyramid);
    }

    pub fn swap_cloud_history(&mut self) {
        std::mem::swap(&mut self.prev_cloud, &mut self.curr_cloud);
    }

    /// Exact capacity-accounted heap footprint of all pre-allocated vision scratch buffers (bytes).
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.prev_undistorted.capacity_bytes()
            + self.undistorted.capacity_bytes()
            + self.right_rectified.capacity_bytes()
            + self.prev_pyramid.static_arena_bytes()
            + self.curr_pyramid.static_arena_bytes()
            + self.prev_right_pyramid.static_arena_bytes()
            + self.curr_right_pyramid.static_arena_bytes()
            + (self.fast_scores.capacity() + self.cell_counts.capacity()) * size_of::<u16>()
            + self.fast_candidates.capacity() * size_of::<u32>()
            + (self.raw_keypoints.capacity()
                + self.prev_keypoints.capacity()
                + self.curr_keypoints.capacity()
                + self.klt_tracked_curr.capacity())
                * size_of::<Keypoint>()
            + (self.prev_descriptors.capacity() + self.curr_descriptors.capacity())
                * size_of::<BriefDescriptor>()
            + self.grid_match.static_arena_bytes()
            + self.matches.capacity() * size_of::<FeatureMatch>()
            + (self.norm_prev.capacity() + self.norm_curr.capacity()) * size_of::<[f64; 2]>()
            + (self.inlier_mask.capacity()
                + self.best_inlier_mask.capacity()
                + self.klt_valid_mask.capacity())
                * size_of::<u8>()
            + (self.prev_cloud.capacity() + self.curr_cloud.capacity()) * size_of::<Point3d>()
            + self.target_normals.capacity() * size_of::<[f64; 3]>()
            + self.icp_correspondences.capacity() * size_of::<(u32, u32, f64)>()
            + self.voxel_grid.static_arena_bytes()
            + self.apriltags.capacity() * size_of::<AprilTagDetection>()
    }
}
