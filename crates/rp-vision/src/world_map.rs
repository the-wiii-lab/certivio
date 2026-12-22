use nalgebra::{Point3, Vector3};
use rp_domain::{BriefDescriptor, GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::features::compute_brief_at;
use crate::klt::StereoConfig;
use crate::local_ba::{KfObservation, LOCAL_BA_MAX_KFS, MAX_MAP_LANDMARKS, MapLandmark};
use crate::parallel::DeterministicPool;
pub use crate::parallel_world::replenish_stereo_landmarks;
use crate::parallel_world::{
    CandSpatialGrid, WM_VOXEL_BUCKETS, WM_VOXEL_INV_CELL, compute_brief_slice,
    select_modal_host_pg_node, wm_voxel_hash,
};
use crate::pnp::{MAX_PNP_OBS, StereoObservation, StereoPnpConfig, solve_stereo_pnp_gn};
use crate::stereo_match::stereo_disparity_zncc_lr;

pub const MAX_WORLD_MAP_LANDMARKS: usize = 12_288;
pub const MAX_REOBS_CANDIDATES: usize = 512;

#[derive(Debug, Clone, Copy)]
pub struct WorldLandmark {
    pub valid: bool,
    pub pos_world: Point3<f64>,
    pub pt_in_host_cam: Point3<f64>,
    pub host_pg_node_idx: u16,
    pub sba_lm_id: u16,
    pub view_dir: Vector3<f64>,
    pub descriptor: BriefDescriptor,
    pub created_kf_id: u64,
    pub last_obs_kf_id: u64,
    pub obs_count: u16,
}

impl Default for WorldLandmark {
    fn default() -> Self {
        Self {
            valid: false,
            pos_world: Point3::origin(),
            pt_in_host_cam: Point3::origin(),
            host_pg_node_idx: u16::MAX,
            sba_lm_id: u16::MAX,
            view_dir: Vector3::z(),
            descriptor: BriefDescriptor::default(),
            created_kf_id: 0,
            last_obs_kf_id: 0,
            obs_count: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorldMapMatch {
    pub map_idx: u16,
    pub cand_idx: u16,
    pub obs: StereoObservation,
}

#[derive(Debug, Clone, Copy)]
pub struct WorldMapAnchorResult {
    pub delta_w: Pose3,
    pub solo_wc: Pose3,
    pub host_pg_idx: Option<usize>,
    pub inliers: usize,
    pub mean_reproj_px: f64,
}

#[derive(Debug, Clone)]
pub struct WorldMap {
    pub(crate) landmarks: Vec<WorldLandmark>,
    valid_count: usize,
    pub(crate) voxel_heads: Vec<u16>,
    pub(crate) voxel_next: Vec<u16>,
    pub(crate) cand_descs: Vec<BriefDescriptor>,
    pub(crate) cand_used: Vec<u8>,
    pub(crate) cand_grid: CandSpatialGrid,
    pub(crate) hit_kps: Vec<Keypoint>,
    pub(crate) hit_hints: Vec<Option<f64>>,
    pub(crate) hit_disps: Vec<Option<f64>>,
    pub total_anchor_locks: u64,
    pub total_reobs_inliers: u64,
}

impl WorldMap {
    #[must_use]
    pub fn new() -> Self {
        Self {
            landmarks: vec![WorldLandmark::default(); MAX_WORLD_MAP_LANDMARKS],
            valid_count: 0,
            voxel_heads: vec![u16::MAX; WM_VOXEL_BUCKETS],
            voxel_next: vec![u16::MAX; MAX_WORLD_MAP_LANDMARKS],
            cand_descs: vec![BriefDescriptor::default(); MAX_REOBS_CANDIDATES],
            cand_used: vec![0_u8; MAX_REOBS_CANDIDATES],
            cand_grid: CandSpatialGrid::new(),
            hit_kps: Vec::with_capacity(MAX_PNP_OBS),
            hit_hints: Vec::with_capacity(MAX_PNP_OBS),
            hit_disps: vec![None; MAX_PNP_OBS],
            total_anchor_locks: 0,
            total_reobs_inliers: 0,
        }
    }

    pub fn reset(&mut self) {
        for lm in &mut self.landmarks {
            lm.valid = false;
        }
        self.valid_count = 0;
        self.voxel_heads.fill(u16::MAX);
        self.voxel_next.fill(u16::MAX);
        self.total_anchor_locks = 0;
        self.total_reobs_inliers = 0;
    }

    fn rebuild_voxel_hash(&mut self) {
        self.voxel_heads.fill(u16::MAX);
        for idx in 0..self.valid_count {
            if !self.landmarks[idx].valid {
                continue;
            }
            let p = self.landmarks[idx].pos_world;
            let b = wm_voxel_hash(
                (p.x * WM_VOXEL_INV_CELL).floor() as i32,
                (p.y * WM_VOXEL_INV_CELL).floor() as i32,
                (p.z * WM_VOXEL_INV_CELL).floor() as i32,
            );
            self.voxel_next[idx] = self.voxel_heads[b];
            self.voxel_heads[b] = idx as u16;
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.valid_count
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.valid_count == 0
    }

    pub fn insert_or_update(
        &mut self,
        existing_id: u16,
        pos_world: Point3<f64>,
        cam_pos_world: Point3<f64>,
        left_l0: &GrayImageBuf,
        kp: Keypoint,
        kf_id: u64,
    ) -> u16 {
        self.insert_or_update_hosted(
            existing_id,
            pos_world,
            Point3::origin(),
            u16::MAX,
            cam_pos_world,
            left_l0,
            kp,
            kf_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_or_update_hosted(
        &mut self,
        existing_id: u16,
        pos_world: Point3<f64>,
        pt_in_host_cam: Point3<f64>,
        host_pg_node_idx: u16,
        cam_pos_world: Point3<f64>,
        left_l0: &GrayImageBuf,
        kp: Keypoint,
        kf_id: u64,
    ) -> u16 {
        let w = left_l0.width();
        let h = left_l0.height();
        if kp.x < 18.0 || kp.y < 18.0 || kp.x >= (w as f32 - 18.0) || kp.y >= (h as f32 - 18.0) {
            return existing_id;
        }

        if usize::from(existing_id) < self.valid_count {
            let slot_i = usize::from(existing_id);
            let slot = &mut self.landmarks[slot_i];
            if slot.valid {
                let mut voxel_moved = false;
                if slot.obs_count < 3 {
                    let old_p = slot.pos_world;
                    let old_v = (
                        (old_p.x * WM_VOXEL_INV_CELL).floor() as i32,
                        (old_p.y * WM_VOXEL_INV_CELL).floor() as i32,
                        (old_p.z * WM_VOXEL_INV_CELL).floor() as i32,
                    );
                    let new_v = (
                        (pos_world.x * WM_VOXEL_INV_CELL).floor() as i32,
                        (pos_world.y * WM_VOXEL_INV_CELL).floor() as i32,
                        (pos_world.z * WM_VOXEL_INV_CELL).floor() as i32,
                    );
                    voxel_moved = old_v != new_v;
                    slot.pos_world = pos_world;
                    if host_pg_node_idx != u16::MAX {
                        slot.pt_in_host_cam = pt_in_host_cam;
                        slot.host_pg_node_idx = host_pg_node_idx;
                    }
                }
                slot.last_obs_kf_id = kf_id;
                slot.obs_count = slot.obs_count.saturating_add(1);
                if voxel_moved {
                    self.rebuild_voxel_hash();
                }
                return existing_id;
            }
        }

        if self.valid_count >= MAX_WORLD_MAP_LANDMARKS {
            return u16::MAX;
        }

        // Exact O(1) 3x3x3 voxel-hash spatial de-duplication (cell=0.08m > 0.06m min_sep)
        let min_sep_sq = 0.06_f64 * 0.06_f64;
        let vx0 = (pos_world.x * WM_VOXEL_INV_CELL).floor() as i32;
        let vy0 = (pos_world.y * WM_VOXEL_INV_CELL).floor() as i32;
        let vz0 = (pos_world.z * WM_VOXEL_INV_CELL).floor() as i32;
        let mut best_dup = u16::MAX;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let mut cur = self.voxel_heads[wm_voxel_hash(vx0 + dx, vy0 + dy, vz0 + dz)];
                    while cur != u16::MAX {
                        let ci = usize::from(cur);
                        if ci < self.valid_count
                            && (self.landmarks[ci].pos_world - pos_world).norm_squared()
                                < min_sep_sq
                            && cur < best_dup
                        {
                            best_dup = cur;
                        }
                        cur = self.voxel_next[ci];
                    }
                }
            }
        }
        if best_dup != u16::MAX {
            return best_dup;
        }

        let ray = cam_pos_world - pos_world;
        let ray_norm = ray.norm();
        if ray_norm < 0.25 {
            return u16::MAX;
        }
        let view_dir = ray / ray_norm;
        let desc = compute_brief_at(w, left_l0.as_slice(), kp);
        let slot_idx = self.valid_count;
        self.landmarks[slot_idx] = WorldLandmark {
            valid: true,
            pos_world,
            pt_in_host_cam,
            host_pg_node_idx,
            sba_lm_id: u16::MAX,
            view_dir,
            descriptor: desc,
            created_kf_id: kf_id,
            last_obs_kf_id: kf_id,
            obs_count: 1,
        };
        let b0 = wm_voxel_hash(vx0, vy0, vz0);
        self.voxel_next[slot_idx] = self.voxel_heads[b0];
        self.voxel_heads[b0] = slot_idx as u16;
        self.valid_count += 1;
        slot_idx as u16
    }

    /// Synchronizes all host-anchored persistent landmarks after global `PoseGraph` optimization
    /// so `WorldMap` and `PoseGraph` remain 100% geometrically coherent in O(N) zero-alloc.
    pub fn sync_from_pose_graph(&mut self, pg: &crate::pose_graph::PoseGraph) {
        for lm in &mut self.landmarks[..self.valid_count] {
            if !lm.valid || lm.host_pg_node_idx == u16::MAX {
                continue;
            }
            if let Some(host_wc) = pg.node_pose(usize::from(lm.host_pg_node_idx)) {
                let new_pt = host_wc.transform_point(lm.pt_in_host_cam);
                let ray = Point3::from(host_wc.translation()) - new_pt;
                let rn = ray.norm();
                lm.pos_world = new_pt;
                if rn > 0.25 {
                    lm.view_dir = ray / rn;
                }
            }
        }
        self.rebuild_voxel_hash();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_reobservations(
        &mut self,
        t_cw: &Pose3,
        left_l0: &GrayImageBuf,
        right_l0: &GrayImageBuf,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        current_kf_id: u64,
        out_matches: &mut [WorldMapMatch],
    ) -> usize {
        self.find_reobservations_with_pool(
            t_cw,
            left_l0,
            right_l0,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            current_kf_id,
            out_matches,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_reobservations_with_pool(
        &mut self,
        t_cw: &Pose3,
        left_l0: &GrayImageBuf,
        right_l0: &GrayImageBuf,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        current_kf_id: u64,
        out_matches: &mut [WorldMapMatch],
        pool: Option<&DeterministicPool>,
    ) -> usize {
        if self.valid_count < 20 || candidates.is_empty() || out_matches.is_empty() {
            return 0;
        }
        let w = left_l0.width();
        let h = left_l0.height();
        let cand_n = candidates.len().min(MAX_REOBS_CANDIDATES);
        let cands = &candidates[..cand_n];

        let used_brief_pool =
            pool.is_some_and(|p| p.compute_brief_batch(cands, &mut self.cand_descs[..cand_n]));
        if !used_brief_pool {
            compute_brief_slice(left_l0, cands, &mut self.cand_descs[..cand_n]);
        }
        self.cand_grid.build(cands, w, h);

        let cam_pos = Point3::from(t_cw.inverse().translation());
        let f_b = rect_intr.fx() * baseline_m;
        let max_hamming = 54_u32;
        self.cand_used[..cand_n].fill(0);
        self.hit_kps.clear();
        self.hit_hints.clear();
        let mut match_count = 0_usize;
        let max_out = out_matches.len().min(MAX_PNP_OBS);

        // Scan earliest (lowest-drift) landmarks first via O(1) spatial grid with exact `cand_used`
        for (map_idx, lm) in self.landmarks[..self.valid_count].iter().enumerate() {
            if !lm.valid || match_count >= max_out {
                continue;
            }
            if current_kf_id <= lm.last_obs_kf_id.saturating_add(4) {
                continue;
            }
            let p_c = t_cw.transform_point(lm.pos_world);
            if p_c.z < 0.45 || p_c.z > 9.5 {
                continue;
            }
            let Some((u_proj, v_proj)) = rect_intr.project_pinhole(p_c) else {
                continue;
            };
            if u_proj < 20.0
                || v_proj < 20.0
                || u_proj >= (w as f64 - 20.0)
                || v_proj >= (h as f64 - 20.0)
            {
                continue;
            }
            let ray = cam_pos - lm.pos_world;
            let rn = ray.norm();
            if rn < 0.25 || (ray.dot(&lm.view_dir) / rn) < 0.55 {
                continue;
            }
            let (best_ci, best_dist, second_dist) = self.cand_grid.match_best_unused(
                cands,
                &self.cand_descs[..cand_n],
                &self.cand_used[..cand_n],
                &lm.descriptor,
                u_proj,
                v_proj,
                76.0,
            );
            if best_ci == usize::MAX || best_dist > max_hamming {
                continue;
            }
            if second_dist != u32::MAX && (best_dist as f32) > 0.82 * (second_dist as f32) {
                continue;
            }
            self.cand_used[best_ci] = 1;
            let kp = cands[best_ci];
            self.hit_kps.push(kp);
            self.hit_hints.push(Some(f_b / p_c.z));
            out_matches[match_count] = WorldMapMatch {
                map_idx: map_idx as u16,
                cand_idx: best_ci as u16,
                obs: StereoObservation {
                    landmark_idx: map_idx as u16,
                    world_pt: lm.pos_world,
                    u_left: f64::from(kp.x),
                    v_left: f64::from(kp.y),
                    u_right: 0.0,
                    has_stereo: false,
                    weight: 4.0,
                },
            };
            match_count += 1;
        }
        if match_count == 0 {
            return 0;
        }

        let used_disp_pool = match_count >= 16
            && pool.is_some_and(|p| {
                p.compute_stereo_disparities_hinted_batch(
                    &self.hit_kps[..match_count],
                    Some(&self.hit_hints[..match_count]),
                    stereo_cfg,
                    min_zncc,
                    &mut self.hit_disps[..match_count],
                )
            });
        if !used_disp_pool {
            for i in 0..match_count {
                let kp = self.hit_kps[i];
                self.hit_disps[i] = stereo_disparity_zncc_lr(
                    left_l0,
                    right_l0,
                    kp.x,
                    kp.y,
                    self.hit_hints[i],
                    stereo_cfg,
                    min_zncc,
                );
            }
        }
        for (m, &disp_opt) in out_matches[..match_count]
            .iter_mut()
            .zip(self.hit_disps[..match_count].iter())
        {
            if let Some(disp) = disp_opt {
                m.obs.has_stereo = true;
                m.obs.u_right = m.obs.u_left - disp;
            }
        }
        match_count
    }

    #[allow(clippy::too_many_arguments)]
    pub fn anchor_pose_with_reobservations(
        &mut self,
        world_from_rect0: &mut Pose3,
        keyframes: &mut [crate::local_ba::KeyframeEntry; LOCAL_BA_MAX_KFS],
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        candidates: &[Keypoint],
        landmarks: &mut [MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        cur_kf_id: u64,
        reobs_matches: &mut [WorldMapMatch],
        reobs_obs: &mut Vec<StereoObservation>,
        reobs_mask: &mut [u8],
    ) -> Option<WorldMapAnchorResult> {
        self.anchor_pose_with_reobservations_with_pool(
            world_from_rect0,
            keyframes,
            left_l0,
            right_l0,
            candidates,
            landmarks,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pnp_cfg,
            cur_kf_id,
            reobs_matches,
            reobs_obs,
            reobs_mask,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn anchor_pose_with_reobservations_with_pool(
        &mut self,
        world_from_rect0: &mut Pose3,
        keyframes: &mut [crate::local_ba::KeyframeEntry; LOCAL_BA_MAX_KFS],
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        candidates: &[Keypoint],
        landmarks: &mut [MapLandmark],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        cur_kf_id: u64,
        reobs_matches: &mut [WorldMapMatch],
        reobs_obs: &mut Vec<StereoObservation>,
        reobs_mask: &mut [u8],
        pool: Option<&DeterministicPool>,
    ) -> Option<WorldMapAnchorResult> {
        let right_img = right_l0?;
        let reobs_n = self.find_reobservations_with_pool(
            &world_from_rect0.inverse(),
            left_l0,
            right_img,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            cur_kf_id,
            reobs_matches,
            pool,
        );
        if reobs_n < 8 {
            return None;
        }

        // Step 1: Verify tight geometric consensus strictly on persistent WorldMap landmarks
        reobs_obs.clear();
        for &m in &reobs_matches[..reobs_n] {
            reobs_obs.push(m.obs);
        }
        let mut solo_cfg = pnp_cfg;
        solo_cfg.gyro_prior_weight = 0.0;
        solo_cfg.min_inliers = 8;
        let solo_res = solve_stereo_pnp_gn(
            reobs_obs,
            world_from_rect0.inverse(),
            rect_intr,
            baseline_m,
            None,
            solo_cfg,
            reobs_mask,
        );
        if !solo_res.valid || solo_res.inlier_count < 8 || solo_res.mean_reproj_px > 2.1 {
            return None;
        }

        // Require spatial spread across the image to avoid degenerate clustered locks
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut anchor_inliers = 0_usize;
        let mut host_ids = [0_u16; 64];
        let mut host_n = 0_usize;
        for (i, &m) in reobs_matches[..reobs_n].iter().enumerate() {
            if reobs_mask[i] != 0 {
                min_u = min_u.min(m.obs.u_left);
                max_u = max_u.max(m.obs.u_left);
                min_v = min_v.min(m.obs.v_left);
                max_v = max_v.max(m.obs.v_left);
                anchor_inliers += 1;
                let h_idx = self.landmarks[usize::from(m.map_idx)].host_pg_node_idx;
                if h_idx != u16::MAX && host_n < host_ids.len() {
                    host_ids[host_n] = h_idx;
                    host_n += 1;
                }
            }
        }
        let host_pg_idx = select_modal_host_pg_node(&host_ids[..host_n]);
        if anchor_inliers < 8 || ((max_u - min_u) < 60.0 && (max_v - min_v) < 60.0) {
            return None;
        }

        let solo_wc = solo_res.t_cam_from_world.inverse();
        let corr_t = world_from_rect0.translation_error_m(&solo_wc);
        let corr_r = world_from_rect0.rotation_error_rad(&solo_wc);
        if corr_t > 0.50 || corr_r > 0.25 {
            return None;
        }

        // Step 2: Weighted joint PnP combining verified anchors + active KLT tracks
        reobs_obs.clear();
        for (i, &m) in reobs_matches[..reobs_n].iter().enumerate() {
            if reobs_mask[i] != 0 {
                reobs_obs.push(m.obs);
            }
        }
        for (lm_idx, lm) in landmarks.iter().enumerate() {
            if !lm.active || reobs_obs.len() >= MAX_PNP_OBS + 128 {
                continue;
            }
            reobs_obs.push(StereoObservation {
                landmark_idx: lm_idx as u16,
                world_pt: lm.world_pt,
                u_left: f64::from(lm.last_u),
                v_left: f64::from(lm.last_v),
                u_right: lm.last_u_right,
                has_stereo: lm.has_last_stereo,
                weight: 0.5,
            });
        }

        let joint_res = solve_stereo_pnp_gn(
            reobs_obs,
            solo_res.t_cam_from_world,
            rect_intr,
            baseline_m,
            None,
            solo_cfg,
            reobs_mask,
        );
        if !joint_res.valid {
            return None;
        }

        let anchored_wc = joint_res.t_cam_from_world.inverse();
        let final_t = world_from_rect0.translation_error_m(&anchored_wc);
        let final_r = world_from_rect0.rotation_error_rad(&anchored_wc);
        if final_t > 0.50 || final_r > 0.25 {
            return None;
        }

        // Smooth step-capped Lie-manifold correction + coherent SE(3) shift of the 10-KF window
        let old_wc = *world_from_rect0;
        let rel = old_wc.relative_to(&anchored_wc);
        let xi = rp_domain::se3_log(&rel);
        let rot_norm = (xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]).sqrt();
        let trans_norm = (xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]).sqrt();
        let mut alpha = 0.45_f64;
        if trans_norm * alpha > 0.035 {
            alpha = 0.035 / trans_norm;
        }
        if rot_norm * alpha > 0.030 {
            alpha = alpha.min(0.030 / rot_norm);
        }
        let blended_xi = [
            xi[0] * alpha,
            xi[1] * alpha,
            xi[2] * alpha,
            xi[3] * alpha,
            xi[4] * alpha,
            xi[5] * alpha,
        ];
        let new_wc = old_wc.compose(&rp_domain::se3_exp(&blended_xi));
        let delta_w = new_wc.compose(&old_wc.inverse());
        let delta_w_inv = delta_w.inverse();

        *world_from_rect0 = new_wc;
        for kf in keyframes.iter_mut() {
            if kf.valid {
                kf.t_cw = kf.t_cw.compose(&delta_w_inv);
            }
        }
        for lm in landmarks.iter_mut() {
            if !lm.is_anchored && (lm.active || lm.has_any_window_obs(keyframes)) {
                lm.world_pt = delta_w.transform_point(lm.world_pt);
            }
        }

        self.total_anchor_locks = self.total_anchor_locks.saturating_add(1);
        self.total_reobs_inliers = self
            .total_reobs_inliers
            .saturating_add(anchor_inliers as u64);

        // Adopt anchored persistent landmarks into active tracks only once close to convergence
        let adopt_for_ba = final_t <= 0.08 && final_r <= 0.06;
        let mut free_cursor = 0_usize;
        for &m in &reobs_matches[..reobs_n] {
            let p_c = joint_res.t_cam_from_world.transform_point(m.obs.world_pt);
            if p_c.z <= 0.3 {
                continue;
            }
            let Some((up, vp)) = rect_intr.project_pinhole(p_c) else {
                continue;
            };
            if (up - m.obs.u_left).powi(2) + (vp - m.obs.v_left).powi(2) > 5.5 {
                continue;
            }
            self.mark_reobserved(m.map_idx, cur_kf_id);
            if !adopt_for_ba {
                continue;
            }
            while free_cursor < MAX_MAP_LANDMARKS
                && (landmarks[free_cursor].active
                    || landmarks[free_cursor].window_obs_count(keyframes) >= 2)
            {
                free_cursor += 1;
            }
            if free_cursor < MAX_MAP_LANDMARKS {
                let kp = candidates[usize::from(m.cand_idx)];
                landmarks[free_cursor] = MapLandmark {
                    active: true,
                    world_pt: m.obs.world_pt,
                    last_u: kp.x,
                    last_v: kp.y,
                    last_response: kp.response,
                    last_u_right: m.obs.u_right,
                    has_last_stereo: m.obs.has_stereo,
                    depth_var: 1e-5,
                    track_len: 10,
                    world_map_id: m.map_idx,
                    sba_lm_id: self.landmarks[usize::from(m.map_idx)].sba_lm_id,
                    is_anchored: true,
                    kf_obs: [KfObservation::default(); LOCAL_BA_MAX_KFS],
                };
                free_cursor += 1;
            }
        }
        Some(WorldMapAnchorResult {
            delta_w,
            solo_wc,
            host_pg_idx,
            inliers: anchor_inliers,
            mean_reproj_px: solo_res.mean_reproj_px,
        })
    }

    pub fn persist_mature_landmarks(
        &mut self,
        world_from_rect0: &Pose3,
        left_l0: &GrayImageBuf,
        rect_intr: PinholeRadTan,
        kf_id: u64,
        host_pg_node_idx: Option<usize>,
        landmarks: &mut [MapLandmark],
    ) {
        let cam_pos_world = Point3::from(world_from_rect0.translation());
        let t_cw = world_from_rect0.inverse();
        let host_u16 = host_pg_node_idx.map_or(u16::MAX, |i| i as u16);
        for lm in landmarks {
            if !lm.active || lm.is_anchored || lm.track_len < 4 || !lm.has_last_stereo {
                continue;
            }
            let p_c = t_cw.transform_point(lm.world_pt);
            if p_c.z < 0.45 || p_c.z > 9.0 {
                continue;
            }
            if let Some((u_p, v_p)) = rect_intr.project_pinhole(p_c) {
                let err_sq =
                    (u_p - f64::from(lm.last_u)).powi(2) + (v_p - f64::from(lm.last_v)).powi(2);
                if err_sq <= 2.25 {
                    let kp = Keypoint {
                        x: lm.last_u,
                        y: lm.last_v,
                        response: lm.last_response,
                    };
                    let id = self.insert_or_update_hosted(
                        lm.world_map_id,
                        lm.world_pt,
                        p_c,
                        host_u16,
                        cam_pos_world,
                        left_l0,
                        kp,
                        kf_id,
                    );
                    lm.world_map_id = id;
                    if let Some(wslot) = self.landmarks.get_mut(usize::from(id)) {
                        if wslot.sba_lm_id == u16::MAX {
                            wslot.sba_lm_id = lm.sba_lm_id;
                        } else if lm.sba_lm_id == u16::MAX {
                            lm.sba_lm_id = wslot.sba_lm_id;
                        }
                    }
                }
            }
        }
    }

    pub fn mark_reobserved(&mut self, map_idx: u16, kf_id: u64) {
        if let Some(lm) = self.landmarks.get_mut(usize::from(map_idx))
            && lm.valid
        {
            lm.last_obs_kf_id = kf_id;
            lm.obs_count = lm.obs_count.saturating_add(1);
        }
    }

    #[must_use]
    pub fn get(&self, map_idx: u16) -> Option<&WorldLandmark> {
        let lm = self.landmarks.get(usize::from(map_idx))?;
        if lm.valid { Some(lm) } else { None }
    }
}

impl Default for WorldMap {
    fn default() -> Self {
        Self::new()
    }
}
