use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::Pose3;

use crate::cert_pcm::PcmLoopFilter;
use crate::global_sba::{GlobalSparseBa, SbaLandmark};
use crate::photometric::PhotoKeyframe;
use crate::pose_graph::PoseGraph;
use crate::submap_icp_ops::{
    GRID_CELL_M, GRID_LEN, GRID_XY, GRID_Z, MAX_SUBMAP_PTS, VOXEL_EMPTY, VOXEL_TABLE_CAP,
    build_voxel_hash, chamfer_3d_pass, compute_inlier_spread, find_uncovered_revisit,
    gravity_leveled_rotation, query_voxel_nearest, scan_chamfer_yaw_slice, try_push_voxel_pt,
};
pub(crate) use crate::submap_icp_ops::{
    SubmapSliceJob, shift_window_by_delta, shift_window_rigidly_to,
};

#[derive(Debug, Clone, Copy)]
pub struct SubmapLoopResult {
    pub old_pg_idx: usize,
    pub cur_pg_idx: usize,
    pub t_old_from_curr: Pose3,
    pub delta_w: Pose3,
    pub inliers: usize,
    pub rmse_m: f64,
    pub src_overlap: f64,
    pub tgt_overlap: f64,
}

/// Zero-allocation Certified 4-DoF Gravity-Locked 3D Submap-to-Submap ICP Loop Closer.
///
/// Extracts dense 3D surface submaps from both `GlobalSparseBa` multi-view landmarks and
/// `PhotoLoopDb` stereo semi-dense points, runs L1-resident 3D Chamfer coarse search + exact
/// 4-DoF gravity-locked Geman-McClure Gauss-Newton ICP, and certifies candidates via
/// bidirectional overlap, 3D eigen-spread observability, improvement-over-identity, and `PCM`.
#[derive(Debug, Clone)]
pub struct SubmapIcpCloser {
    pub(crate) target_pts: Vec<[f32; 3]>,
    pub(crate) source_pts: Vec<[f32; 3]>,
    pub(crate) voxel_keys: Vec<u64>,
    pub(crate) voxel_vals: Vec<u16>,
    pub(crate) tgt_hit: Vec<u8>,
    pub(crate) chamfer: Vec<u8>,
    pub total_loops_closed: u64,
    pub total_landmarks_welded: u64,
    pub diag_candidates: u64,
    pub diag_rejected_spread: u64,
    pub diag_rejected_overlap: u64,
    pub diag_rejected_pcm: u64,
    /// Best observed candidate diagnostics: `[src_ov, tgt_ov, rmse, dt_horiz, dt_z, yaw_deg]`
    pub diag_best: [f64; 6],
    last_checked_kf: usize,
}

impl SubmapIcpCloser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            target_pts: Vec::with_capacity(MAX_SUBMAP_PTS),
            source_pts: Vec::with_capacity(MAX_SUBMAP_PTS),
            voxel_keys: vec![0_u64; VOXEL_TABLE_CAP],
            voxel_vals: vec![VOXEL_EMPTY; VOXEL_TABLE_CAP],
            tgt_hit: vec![0_u8; MAX_SUBMAP_PTS],
            chamfer: vec![255_u8; GRID_LEN],
            total_loops_closed: 0,
            total_landmarks_welded: 0,
            diag_candidates: 0,
            diag_rejected_spread: 0,
            diag_rejected_overlap: 0,
            diag_rejected_pcm: 0,
            diag_best: [0.0; 6],
            last_checked_kf: 0,
        }
    }

    pub fn reset(&mut self) {
        self.target_pts.clear();
        self.source_pts.clear();
        self.total_loops_closed = 0;
        self.total_landmarks_welded = 0;
        self.diag_candidates = 0;
        self.diag_rejected_spread = 0;
        self.diag_rejected_overlap = 0;
        self.diag_rejected_pcm = 0;
        self.diag_best = [0.0; 6];
        self.last_checked_kf = 0;
    }

    #[must_use]
    pub const fn diag_funnel(&self) -> [u64; 6] {
        [
            self.diag_candidates,
            self.total_loops_closed,
            self.total_landmarks_welded,
            self.diag_rejected_overlap,
            self.diag_rejected_spread,
            self.diag_rejected_pcm,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_online_candidate(
        &mut self,
        cur_idx: usize,
        gravity_w: Vector3<f64>,
        reloc_mode: bool,
        pg: &PoseGraph,
    ) -> Option<usize> {
        let (min_cur, cooldown, min_gap, max_h, max_3d) = if reloc_mode {
            (100_usize, 8_usize, 75_usize, 3.4, 4.2)
        } else {
            (160_usize, 20_usize, 120_usize, 2.8, 3.6)
        };
        if cur_idx < min_cur
            || cur_idx < self.last_checked_kf.saturating_add(cooldown)
            || gravity_w.norm() < 1.0
        {
            return None;
        }
        let cur_wc = pg.node_pose(cur_idx)?;
        let old_idx = find_uncovered_revisit(
            pg,
            cur_idx,
            cur_idx.saturating_sub(min_gap),
            &cur_wc,
            gravity_w,
            max_h,
            max_3d,
            !reloc_mode,
        )?;
        self.last_checked_kf = cur_idx;
        Some(old_idx)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_close_online(
        &mut self,
        cur_idx: usize,
        gravity_w: Vector3<f64>,
        reloc_mode: bool,
        pg: &mut PoseGraph,
        sba: &mut GlobalSparseBa,
        photo_kfs: &[PhotoKeyframe],
        pcm: &mut PcmLoopFilter,
    ) -> Option<SubmapLoopResult> {
        let old_idx = self.find_online_candidate(cur_idx, gravity_w, reloc_mode, pg)?;
        self.verify_and_commit(old_idx, cur_idx, gravity_w, pg, sba, photo_kfs, pcm)
    }

    pub fn try_close_finalize(
        &mut self,
        gravity_w: Vector3<f64>,
        degeneracy_frames: u64,
        pg: &mut PoseGraph,
        sba: &mut GlobalSparseBa,
        photo_kfs: &[PhotoKeyframe],
        pcm: &mut PcmLoopFilter,
    ) -> usize {
        let n = pg.node_count();
        if n < 160 || gravity_w.norm() < 1.0 {
            return 0;
        }
        let mut closed = 0_usize;
        let tail_start = (n * 65) / 100;
        let head_cap = (n * 45) / 100;
        let mut last_cur = 0_usize;
        let mut idx = n.saturating_sub(1);
        self.diag_best = [0.0; 6];
        while idx >= tail_start && closed < 6 {
            if last_cur > 0 && last_cur.saturating_sub(idx) < 30 {
                if idx < 4 {
                    break;
                }
                idx -= 4;
                continue;
            }
            if let Some(cur_wc) = pg.node_pose(idx)
                && let Some(old_idx) = find_uncovered_revisit(
                    pg,
                    idx,
                    head_cap.min(idx.saturating_sub(120)),
                    &cur_wc,
                    gravity_w,
                    3.5,
                    4.2,
                    false,
                )
                && self
                    .verify_and_commit(old_idx, idx, gravity_w, pg, sba, photo_kfs, pcm)
                    .is_some()
            {
                closed += 1;
                last_cur = idx;
            }
            if idx < 4 {
                break;
            }
            idx -= 4;
        }
        // Pass 2 (severe multi-blackout flights only): close uncovered mid-flight laps into GlobalSparseBa
        if degeneracy_frames >= 50 && n >= 160 {
            let mut mid_closed = 0_usize;
            let mid_lo = (n * 32) / 100;
            let mid_hi = (n * 88) / 100;
            let mut m_last = 0_usize;
            let mut m_idx = mid_hi;
            while m_idx >= mid_lo.max(100) && mid_closed < 3 {
                if m_last > 0 && m_last.saturating_sub(m_idx) < 28 {
                    if m_idx < 4 {
                        break;
                    }
                    m_idx -= 4;
                    continue;
                }
                if let Some(cur_wc) = pg.node_pose(m_idx)
                    && let Some(old_idx) = find_uncovered_revisit(
                        pg,
                        m_idx,
                        m_idx.saturating_sub(75),
                        &cur_wc,
                        gravity_w,
                        3.5,
                        4.2,
                        false,
                    )
                    && self
                        .verify_and_commit(old_idx, m_idx, gravity_w, pg, sba, photo_kfs, pcm)
                        .is_some()
                {
                    mid_closed += 1;
                    closed += 1;
                    m_last = m_idx;
                }
                if m_idx < 4 {
                    break;
                }
                m_idx -= 4;
            }
        }
        closed
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_and_commit(
        &mut self,
        old_idx: usize,
        cur_idx: usize,
        gravity_w: Vector3<f64>,
        pg: &mut PoseGraph,
        sba: &mut GlobalSparseBa,
        photo_kfs: &[PhotoKeyframe],
        pcm: &mut PcmLoopFilter,
    ) -> Option<SubmapLoopResult> {
        self.diag_candidates = self.diag_candidates.saturating_add(1);
        let res = self.align_submaps(
            old_idx,
            cur_idx,
            gravity_w,
            pg,
            sba.landmarks_slice(),
            photo_kfs,
        )?;
        if !pcm.verify_and_insert(old_idx, cur_idx, res.t_old_from_curr, false, true) {
            self.diag_rejected_pcm = self.diag_rejected_pcm.saturating_add(1);
            return None;
        }
        if !pg.add_edge(old_idx, cur_idx, res.t_old_from_curr, 320.0, 160.0, true) {
            return None;
        }
        let _ = pg.optimize(16);
        let weld_r = if pg.node_count() >= 500 { 0.18 } else { 0.10 };
        let welded = sba.weld_submap_landmarks_3d(
            pg,
            old_idx.saturating_sub(45),
            (old_idx + 45).min(cur_idx.saturating_sub(80)),
            cur_idx.saturating_sub(45),
            (cur_idx + 45).min(pg.node_count().saturating_sub(1)),
            weld_r,
        );
        self.total_landmarks_welded = self.total_landmarks_welded.saturating_add(welded as u64);
        self.total_loops_closed = self.total_loops_closed.saturating_add(1);
        Some(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_sliced_align(
        &mut self,
        old_idx: usize,
        cur_idx: usize,
        gravity_w: Vector3<f64>,
        pg: &PoseGraph,
        lms: &[SbaLandmark],
        photo_kfs: &[PhotoKeyframe],
    ) -> Option<SubmapSliceJob> {
        let old_wc = pg.node_pose(old_idx)?;
        let cur_wc = pg.node_pose(cur_idx)?;
        let r_gl = gravity_leveled_rotation(gravity_w);
        let origin = cur_wc.translation();

        let old_lo = old_idx.saturating_sub(55);
        let old_hi = (old_idx + 55).min(cur_idx.saturating_sub(80));
        let cur_lo = cur_idx.saturating_sub(45);
        let cur_hi = (cur_idx + 45).min(pg.node_count().saturating_sub(1));

        self.extract_submap_centered(
            lms, photo_kfs, pg, old_idx, old_lo, old_hi, &r_gl, origin, true,
        );
        self.extract_submap_centered(
            lms, photo_kfs, pg, cur_idx, cur_lo, cur_hi, &r_gl, origin, false,
        );
        if self.target_pts.len() < 150 || self.source_pts.len() < 150 {
            return None;
        }
        let grid_origin = self.build_chamfer_grid();
        Some(SubmapSliceJob {
            old_idx,
            cur_idx,
            old_wc,
            cur_wc,
            r_gl,
            origin,
            grid_origin,
            next_yi: -8,
            peaks: [(u32::MAX, 0.0, Vector3::zeros()); 4],
            coarse_cands: [(0.0, Vector3::zeros()); 5],
            refine_started: false,
            next_cand: 0,
            cand_iter: 0,
            cand_yaw: 0.0,
            cand_t: Vector3::zeros(),
            id_inliers: 0,
            id_rmse: f64::INFINITY,
            best_yaw: 0.0,
            best_t: Vector3::zeros(),
            best_inliers: 0,
            best_rmse: f64::INFINITY,
            best_tgt_hits: 0,
        })
    }

    pub(crate) fn step_sliced_coarse(&self, job: &mut SubmapSliceJob, yaws_per_step: i32) -> bool {
        if job.next_yi <= 8 {
            let yi_end = (job.next_yi + yaws_per_step.max(1) - 1).min(8);
            scan_chamfer_yaw_slice(
                &self.source_pts,
                &self.chamfer,
                job.grid_origin,
                &mut job.peaks,
                job.next_yi,
                yi_end,
            );
            job.next_yi = yi_end + 1;
        }
        if job.next_yi > 8 {
            job.coarse_cands = [
                (job.peaks[0].1, job.peaks[0].2),
                (job.peaks[1].1, job.peaks[1].2),
                (job.peaks[2].1, job.peaks[2].2),
                (job.peaks[3].1, job.peaks[3].2),
                (0.0, Vector3::zeros()),
            ];
            true
        } else {
            false
        }
    }

    pub(crate) fn step_sliced_refine(
        &mut self,
        job: &mut SubmapSliceJob,
        cands_per_step: usize,
    ) -> bool {
        let inv_vox = 1.0_f64 / 0.26;
        if !job.refine_started {
            self.build_target_voxel_hash(inv_vox);
            let (id_inliers, id_rmse, _) =
                self.eval_alignment(0.0, Vector3::zeros(), inv_vox, 0.22);
            job.id_inliers = id_inliers;
            job.id_rmse = id_rmse;
            job.refine_started = true;
            if cands_per_step <= 1 {
                return false;
            }
        }
        let max_iters_per_slice: usize = if cands_per_step <= 1 { 8 } else { 24 * 5 };
        let mut budget = max_iters_per_slice;
        while job.next_cand < 5 && budget > 0 {
            if job.cand_iter == 0 {
                let (iy, it) = job.coarse_cands[job.next_cand];
                job.cand_yaw = iy;
                job.cand_t = it;
            }
            let start = usize::from(job.cand_iter);
            let end = (start + budget).min(24);
            let (yaw, t, converged) =
                self.refine_4dof_icp_range(job.cand_yaw, job.cand_t, inv_vox, start, end);
            job.cand_yaw = yaw;
            job.cand_t = t;
            budget = budget.saturating_sub(end - start);
            if converged || end >= 24 {
                let (inl, rmse, tgt_hits) = self.eval_alignment(yaw, t, inv_vox, 0.22);
                if inl > job.best_inliers || (inl == job.best_inliers && rmse < job.best_rmse) {
                    job.best_yaw = yaw;
                    job.best_t = t;
                    job.best_inliers = inl;
                    job.best_rmse = rmse;
                    job.best_tgt_hits = tgt_hits;
                }
                job.next_cand += 1;
                job.cand_iter = 0;
            } else {
                job.cand_iter = end as u8;
            }
        }
        job.next_cand >= 5
    }

    pub(crate) fn finish_sliced_align(&mut self, job: &SubmapSliceJob) -> Option<SubmapLoopResult> {
        let inv_vox = 1.0_f64 / 0.26;
        let src_overlap = (job.best_inliers as f64) / (self.source_pts.len() as f64);
        let tgt_overlap = (job.best_tgt_hits as f64) / (self.target_pts.len() as f64);
        let horiz_shift = job.best_t.x.hypot(job.best_t.y);
        let vert_shift = job.best_t.z.abs();
        if src_overlap > self.diag_best[0] {
            self.diag_best = [
                src_overlap,
                tgt_overlap,
                job.best_rmse,
                horiz_shift,
                job.best_t.z,
                job.best_yaw.to_degrees(),
            ];
        }

        let rmse_cap = if src_overlap >= 0.36 && tgt_overlap >= 0.18 {
            0.165
        } else {
            0.145
        };
        let strong_already_aligned = job.cur_idx >= 500
            && src_overlap >= 0.42
            && tgt_overlap >= 0.16
            && job.best_rmse <= 0.145
            && job.best_inliers >= 200
            && job.best_inliers >= job.id_inliers;
        let improves_id = strong_already_aligned
            || job.best_inliers >= job.id_inliers.saturating_add(25)
            || (job.best_inliers >= job.id_inliers && job.best_rmse < job.id_rmse * 0.80);
        if job.best_inliers < 140
            || src_overlap < 0.24
            || tgt_overlap < 0.14
            || job.best_rmse > rmse_cap
            || horiz_shift > 2.40
            || vert_shift > 1.50
            || job.best_yaw.abs() > 34.0_f64.to_radians()
            || !improves_id
        {
            self.diag_rejected_overlap = self.diag_rejected_overlap.saturating_add(1);
            return None;
        }

        let (s0, s1, s2) = self.matched_inlier_spread(job.best_yaw, job.best_t, inv_vox, 0.22);
        if s0 < 0.80 || s1 < 0.55 || s2 < 0.28 {
            self.diag_rejected_spread = self.diag_rejected_spread.saturating_add(1);
            return None;
        }

        let (sy, cy) = job.best_yaw.sin_cos();
        let r_z = Matrix3::new(cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0);
        let r_delta = job.r_gl.transpose() * r_z * job.r_gl;
        let t_delta = job.origin - r_delta * job.origin + job.r_gl.transpose() * job.best_t;
        let delta_w = Pose3::from_rotation_matrix_and_translation(r_delta, t_delta).ok()?;
        let cur_aligned = delta_w.compose(&job.cur_wc);
        let t_old_from_curr = job.old_wc.inverse().compose(&cur_aligned);

        Some(SubmapLoopResult {
            old_pg_idx: job.old_idx,
            cur_pg_idx: job.cur_idx,
            t_old_from_curr,
            delta_w,
            inliers: job.best_inliers,
            rmse_m: job.best_rmse,
            src_overlap,
            tgt_overlap,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn align_submaps(
        &mut self,
        old_idx: usize,
        cur_idx: usize,
        gravity_w: Vector3<f64>,
        pg: &PoseGraph,
        lms: &[SbaLandmark],
        photo_kfs: &[PhotoKeyframe],
    ) -> Option<SubmapLoopResult> {
        let mut job = self.begin_sliced_align(old_idx, cur_idx, gravity_w, pg, lms, photo_kfs)?;
        let _ = self.step_sliced_coarse(&mut job, 17);
        let _ = self.step_sliced_refine(&mut job, 5);
        self.finish_sliced_align(&job)
    }

    /// Extracts 3D surface points expanding outward from `center_kf` so the immediate room around
    /// `center_kf` always fills the `0.15 m` voxel submap first (never truncated by hallway KFs).
    #[allow(clippy::too_many_arguments)]
    fn extract_submap_centered(
        &mut self,
        lms: &[SbaLandmark],
        photo_kfs: &[PhotoKeyframe],
        pg: &PoseGraph,
        center_kf: usize,
        kf_lo: usize,
        kf_hi: usize,
        r_gl: &Matrix3<f64>,
        origin: Vector3<f64>,
        is_target: bool,
    ) {
        self.voxel_vals.fill(VOXEL_EMPTY);
        let dst = if is_target {
            &mut self.target_pts
        } else {
            &mut self.source_pts
        };
        dst.clear();
        let inv_cell = 1.0_f64 / 0.15;

        // 1. Multi-view GlobalSparseBa landmarks in outward radial rings from center_kf
        for lm in lms {
            if lm.valid == 0 || lm.obs_count < 2 {
                continue;
            }
            let hk = usize::from(lm.host_kf);
            if hk < kf_lo || hk > kf_hi {
                continue;
            }
            let z = f64::from(lm.pt_in_host[2]);
            if !(0.45..=7.5).contains(&z) {
                continue;
            }
            let Some(t_wh) = pg.node_pose(hk) else {
                continue;
            };
            let p_w = t_wh.transform_point(Point3::new(
                f64::from(lm.pt_in_host[0]),
                f64::from(lm.pt_in_host[1]),
                z,
            ));
            try_push_voxel_pt(
                r_gl * (p_w.coords - origin),
                inv_cell,
                &mut self.voxel_keys,
                &mut self.voxel_vals,
                dst,
            );
        }

        // 2. Dense stereo-verified PhotoLoopDb semi-dense surface points in outward rings
        // Ring 0: within +-18 KFs of center_kf (immediate room); Ring 1: remaining [kf_lo..=kf_hi]
        for pass in 0..2_usize {
            for pkf in photo_kfs {
                if dst.len() >= MAX_SUBMAP_PTS {
                    break;
                }
                if pkf.pt_count == 0 {
                    continue;
                }
                let hk = usize::from(pkf.pg_node_idx);
                if hk < kf_lo || hk > kf_hi {
                    continue;
                }
                let near = hk.abs_diff(center_kf) <= 18;
                if (pass == 0 && !near) || (pass == 1 && near) {
                    continue;
                }
                let Some(t_wh) = pg.node_pose(hk) else {
                    continue;
                };
                for pt in &pkf.pts[..usize::from(pkf.pt_count)] {
                    if pt.valid == 0 {
                        continue;
                    }
                    let z = f64::from(pt.pt_cam[2]);
                    if !(0.45..=7.5).contains(&z) {
                        continue;
                    }
                    let p_w = t_wh.transform_point(Point3::new(
                        f64::from(pt.pt_cam[0]),
                        f64::from(pt.pt_cam[1]),
                        z,
                    ));
                    try_push_voxel_pt(
                        r_gl * (p_w.coords - origin),
                        inv_cell,
                        &mut self.voxel_keys,
                        &mut self.voxel_vals,
                        dst,
                    );
                }
            }
        }
    }

    fn build_chamfer_grid(&mut self) -> [f32; 3] {
        let (mut cx, mut cy, mut cz) = (0.0_f32, 0.0_f32, 0.0_f32);
        for p in &self.target_pts {
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        let inv_n = 1.0_f32 / (self.target_pts.len().max(1) as f32);
        let (ox, oy, oz) = (
            cx * inv_n - 0.5 * (GRID_XY as f32) * GRID_CELL_M,
            cy * inv_n - 0.5 * (GRID_XY as f32) * GRID_CELL_M,
            cz * inv_n - 0.5 * (GRID_Z as f32) * GRID_CELL_M,
        );
        let inv_c = 1.0_f32 / GRID_CELL_M;

        self.chamfer.fill(16_u8);
        for p in &self.target_pts {
            let (gx, gy, gz) = (
                ((p[0] - ox) * inv_c).floor() as isize,
                ((p[1] - oy) * inv_c).floor() as isize,
                ((p[2] - oz) * inv_c).floor() as isize,
            );
            if gx >= 0
                && (gx as usize) < GRID_XY
                && gy >= 0
                && (gy as usize) < GRID_XY
                && gz >= 0
                && (gz as usize) < GRID_Z
            {
                self.chamfer[(gz as usize * GRID_XY + gy as usize) * GRID_XY + gx as usize] = 0;
            }
        }
        chamfer_3d_pass(&mut self.chamfer);
        [ox, oy, oz]
    }

    fn build_target_voxel_hash(&mut self, inv_vox: f64) {
        build_voxel_hash(
            &self.target_pts,
            inv_vox,
            &mut self.voxel_keys,
            &mut self.voxel_vals,
        );
    }

    fn query_nearest_target(
        &self,
        p: Vector3<f64>,
        inv_vox: f64,
        max_r_sq: f64,
    ) -> Option<(usize, f64)> {
        query_voxel_nearest(
            &self.target_pts,
            &self.voxel_keys,
            &self.voxel_vals,
            p,
            inv_vox,
            max_r_sq,
        )
    }

    fn refine_4dof_icp_range(
        &self,
        init_yaw: f64,
        init_t: Vector3<f64>,
        inv_vox: f64,
        iter_start: usize,
        iter_end: usize,
    ) -> (f64, Vector3<f64>, bool) {
        let (mut yaw, mut t) = (init_yaw, init_t);
        for iter in iter_start..iter_end {
            let (max_r, kappa) = if iter < 12 {
                (0.60, 0.25)
            } else {
                (0.28, 0.14)
            };
            let (max_r_sq, kappa_sq) = (max_r * max_r, kappa * kappa);
            let (sy, cy) = yaw.sin_cos();
            let mut h = SMatrix::<f64, 4, 4>::zeros();
            let mut b = SVector::<f64, 4>::zeros();
            let mut cnt = 0_usize;
            for sp in &self.source_pts {
                let (sx, sy_p, sz) = (f64::from(sp[0]), f64::from(sp[1]), f64::from(sp[2]));
                let (rx, ry) = (cy * sx - sy * sy_p, sy * sx + cy * sy_p);
                let p_tr = Vector3::new(rx + t.x, ry + t.y, sz + t.z);
                let Some((ti, d2)) = self.query_nearest_target(p_tr, inv_vox, max_r_sq) else {
                    continue;
                };
                let tp = self.target_pts[ti];
                let (ex, ey, ez) = (
                    p_tr.x - f64::from(tp[0]),
                    p_tr.y - f64::from(tp[1]),
                    p_tr.z - f64::from(tp[2]),
                );
                let denom = kappa_sq + d2;
                let w = (kappa_sq * kappa_sq) / (denom * denom);
                let (j0x, j0y) = (-ry, rx);
                h[(0, 0)] += w * (j0x * j0x + j0y * j0y);
                h[(0, 1)] += w * j0x;
                h[(0, 2)] += w * j0y;
                h[(1, 1)] += w;
                h[(2, 2)] += w;
                h[(3, 3)] += w;
                b[0] += w * (j0x * ex + j0y * ey);
                b[1] += w * ex;
                b[2] += w * ey;
                b[3] += w * ez;
                cnt += 1;
            }
            if cnt < 30 {
                return (yaw, t, true);
            }
            h[(1, 0)] = h[(0, 1)];
            h[(2, 0)] = h[(0, 2)];
            for d in 0..4 {
                h[(d, d)] += 1e-3;
            }
            let Some(chol) = h.cholesky() else {
                return (yaw, t, true);
            };
            let dx = -chol.solve(&b);
            if !dx.iter().all(|v| v.is_finite()) {
                return (yaw, t, true);
            }
            yaw += dx[0].clamp(-0.15, 0.15);
            t.x += dx[1].clamp(-0.35, 0.35);
            t.y += dx[2].clamp(-0.35, 0.35);
            t.z += dx[3].clamp(-0.35, 0.35);
            if dx.norm_squared() < 1e-10 {
                return (yaw, t, true);
            }
        }
        (yaw, t, false)
    }

    fn eval_alignment(
        &mut self,
        yaw: f64,
        t: Vector3<f64>,
        inv_vox: f64,
        max_r: f64,
    ) -> (usize, f64, usize) {
        let max_r_sq = max_r * max_r;
        let (sy, cy) = yaw.sin_cos();
        let tn = self.target_pts.len();
        self.tgt_hit[..tn].fill(0);
        let (mut inliers, mut sq_sum) = (0_usize, 0.0_f64);
        for sp in &self.source_pts {
            let (sx, sy_p, sz) = (f64::from(sp[0]), f64::from(sp[1]), f64::from(sp[2]));
            let p_tr = Vector3::new(
                cy * sx - sy * sy_p + t.x,
                sy * sx + cy * sy_p + t.y,
                sz + t.z,
            );
            if let Some((ti, d2)) = self.query_nearest_target(p_tr, inv_vox, max_r_sq) {
                inliers += 1;
                sq_sum += d2;
                self.tgt_hit[ti] = 1;
            }
        }
        let tgt_hits = self.tgt_hit[..tn].iter().map(|&h| usize::from(h)).sum();
        let rmse = if inliers > 0 {
            (sq_sum / (inliers as f64)).sqrt()
        } else {
            f64::INFINITY
        };
        (inliers, rmse, tgt_hits)
    }

    fn matched_inlier_spread(
        &self,
        yaw: f64,
        t: Vector3<f64>,
        inv_vox: f64,
        max_r: f64,
    ) -> (f64, f64, f64) {
        compute_inlier_spread(
            &self.source_pts,
            &self.target_pts,
            &self.voxel_keys,
            &self.voxel_vals,
            yaw,
            t,
            inv_vox,
            max_r,
        )
    }
}

impl Default for SubmapIcpCloser {
    fn default() -> Self {
        Self::new()
    }
}
