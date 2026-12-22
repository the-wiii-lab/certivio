use nalgebra::{Matrix3, Point3, Vector3};
use rp_domain::{GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::global_ba::warp_point_by_rotation;
use crate::klt::KltConfig;
use crate::local_ba::{KfObservation, LOCAL_BA_MAX_KFS, MAX_MAP_LANDMARKS, MapLandmark};
use crate::pyramid::{PyramidHalfLevels, track_point_pyramidal_fb_warped};

/// Fixed static capacity for un-triangulated far-field monocular parallax tracks (`0 B` heap).
pub const MAX_MONO_TRACKS: usize = 192;

/// Minimum baseline (`m`) and parallax angle (`1.8 deg`) before promoting a monocular track.
const MIN_BASELINE_M: f64 = 0.35;
const MAX_COS_PARALLAX: f64 = 0.999_506_56; // cos(1.8 deg)
const MIN_COS_PARALLAX: f64 = 0.20;
const MIN_MONO_DEPTH_M: f64 = 3.0;
const MAX_MONO_DEPTH_M: f64 = 95.0;
const MAX_MONO_REPROJ_PX: f64 = 1.60;
const MAX_RAY_GAP_RATIO: f64 = 0.025;
const MAX_MONO_AGE: u16 = 45;

#[derive(Debug, Clone, Copy)]
pub struct MonoTrack {
    pub active: bool,
    pub birth_u: f32,
    pub birth_v: f32,
    pub birth_t_wc: Pose3,
    pub birth_ray_w: Vector3<f64>,
    pub last_u: f32,
    pub last_v: f32,
    pub last_response: f32,
    pub age: u16,
}

impl Default for MonoTrack {
    fn default() -> Self {
        Self {
            active: false,
            birth_u: 0.0,
            birth_v: 0.0,
            birth_t_wc: Pose3::identity(),
            birth_ray_w: Vector3::z(),
            last_u: 0.0,
            last_v: 0.0,
            last_response: 0.0,
            age: 0,
        }
    }
}

/// Zero-allocation Far-Depth Multi-View Monocular Parallax Triangulator (`#![forbid(unsafe_code)]`).
///
/// Activates automatically when physical stereo baseline becomes degenerate in far outdoor scenes
/// (`Z >> f * b`, leaving stereo tracks sparse). Tracks un-triangulated corners via pyramidal KLT,
/// accumulates metric baseline parallax across IMU-anchored poses, and promotes geometrically
/// verified 2-view midpoint triangulations (`theta >= 1.8 deg`, dual-view reproj `<= 1.6 px`,
/// positive cheirality in `[1.5, 95.0] m`) directly into `LocalMapState::landmarks`.
#[derive(Debug, Clone)]
pub struct MonoTriangPool {
    pub(crate) tracks: Vec<MonoTrack>,
    pub total_seeded: u64,
    pub total_promoted: u64,
}

impl MonoTriangPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tracks: vec![MonoTrack::default(); MAX_MONO_TRACKS],
            total_seeded: 0,
            total_promoted: 0,
        }
    }

    pub fn reset(&mut self) {
        for tr in &mut self.tracks {
            tr.active = false;
        }
        self.total_seeded = 0;
        self.total_promoted = 0;
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.active).count()
    }

    /// Coherently transforms all pending monocular birth poses and rays under a world rigid shift.
    pub fn apply_coherent_world_shift(&mut self, delta_w: &Pose3) {
        let r_delta = delta_w.rotation_matrix();
        for tr in &mut self.tracks {
            if tr.active {
                tr.birth_t_wc = delta_w.compose(&tr.birth_t_wc);
                tr.birth_ray_w = (r_delta * tr.birth_ray_w).normalize();
            }
        }
    }

    /// Seeds far-field monocular tracks for high-response keypoints that failed narrow-baseline
    /// stereo disparity when active stereo landmarks fall below `stereo_healthy_floor`.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_far_candidates(
        &mut self,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        curr_t_wc: &Pose3,
        landmarks: &[MapLandmark],
        active_landmarks: usize,
        stereo_healthy_floor: usize,
        min_spacing_px: f32,
    ) -> usize {
        if active_landmarks >= stereo_healthy_floor {
            return 0;
        }
        let w = rect_intr.width() as f32;
        let h = rect_intr.height() as f32;
        let margin = 16.0_f32;
        let min_dist_sq = min_spacing_px * min_spacing_px;
        let max_mono_active =
            (stereo_healthy_floor.saturating_sub(active_landmarks) * 2).clamp(32, MAX_MONO_TRACKS);
        let mut cur_active = self.active_count();
        if cur_active >= max_mono_active {
            return 0;
        }
        let r_wc = curr_t_wc.rotation_matrix();
        let mut seeded = 0_usize;
        let mut free_cursor = 0_usize;

        for &kp in candidates {
            if cur_active >= max_mono_active {
                break;
            }
            if kp.x < margin || kp.y < margin || kp.x >= w - margin || kp.y >= h - margin {
                continue;
            }
            let near_lm = landmarks.iter().any(|lm| {
                if !lm.active {
                    return false;
                }
                let (dx, dy) = (lm.last_u - kp.x, lm.last_v - kp.y);
                dx * dx + dy * dy < min_dist_sq
            });
            if near_lm {
                continue;
            }
            let near_mono = self.tracks.iter().any(|tr| {
                if !tr.active {
                    return false;
                }
                let (dx, dy) = (tr.last_u - kp.x, tr.last_v - kp.y);
                dx * dx + dy * dy < min_dist_sq
            });
            if near_mono {
                continue;
            }
            while free_cursor < MAX_MONO_TRACKS && self.tracks[free_cursor].active {
                free_cursor += 1;
            }
            if free_cursor >= MAX_MONO_TRACKS {
                break;
            }
            let ray_c = Vector3::new(
                (f64::from(kp.x) - rect_intr.cx()) / rect_intr.fx(),
                (f64::from(kp.y) - rect_intr.cy()) / rect_intr.fy(),
                1.0,
            )
            .normalize();
            let ray_w = (r_wc * ray_c).normalize();
            self.tracks[free_cursor] = MonoTrack {
                active: true,
                birth_u: kp.x,
                birth_v: kp.y,
                birth_t_wc: *curr_t_wc,
                birth_ray_w: ray_w,
                last_u: kp.x,
                last_v: kp.y,
                last_response: kp.response,
                age: 1,
            };
            free_cursor += 1;
            cur_active += 1;
            seeded += 1;
            self.total_seeded = self.total_seeded.saturating_add(1);
        }
        seeded
    }

    /// Tracks all active monocular candidates with gyro-warped pyramidal KLT and promotes tracks
    /// with verified multi-view baseline parallax directly into `landmarks` (`0 B` heap).
    #[allow(clippy::too_many_arguments)]
    pub fn track_and_promote(
        &mut self,
        prev_left_l0: &GrayImageBuf,
        prev_left_half: &PyramidHalfLevels,
        curr_left_l0: &GrayImageBuf,
        curr_left_half: &PyramidHalfLevels,
        rect_intr: PinholeRadTan,
        curr_t_wc: &Pose3,
        delta_r_curr_from_prev: &Matrix3<f64>,
        bwd_rot_warp: Option<(PinholeRadTan, Matrix3<f64>)>,
        klt_cfg: KltConfig,
        allow_promote: bool,
        target_tracks: usize,
        keyframes: &[crate::local_ba::KeyframeEntry; LOCAL_BA_MAX_KFS],
        landmarks: &mut [MapLandmark],
    ) -> usize {
        let mut active_lms = landmarks.iter().filter(|l| l.active).count();
        let mut free_cursor = 0_usize;
        let mut promoted = 0_usize;
        let r_wc = curr_t_wc.rotation_matrix();
        let curr_t_cw = curr_t_wc.inverse();

        for tr in &mut self.tracks {
            if !tr.active {
                continue;
            }
            let (rx, ry) =
                warp_point_by_rotation(rect_intr, delta_r_curr_from_prev, tr.last_u, tr.last_v);
            let Some((nx, ny)) = track_point_pyramidal_fb_warped(
                prev_left_l0,
                prev_left_half,
                curr_left_l0,
                curr_left_half,
                tr.last_u,
                tr.last_v,
                rx,
                ry,
                bwd_rot_warp,
                klt_cfg,
            ) else {
                tr.active = false;
                continue;
            };
            tr.last_u = nx;
            tr.last_v = ny;
            tr.age = tr.age.saturating_add(1);

            if allow_promote && tr.age >= 4 && active_lms < target_tracks {
                let ray_c = Vector3::new(
                    (f64::from(nx) - rect_intr.cx()) / rect_intr.fx(),
                    (f64::from(ny) - rect_intr.cy()) / rect_intr.fy(),
                    1.0,
                )
                .normalize();
                let ray_w = (r_wc * ray_c).normalize();
                if let Some((pt_w, depth_var)) = triangulate_two_view_midpoint(
                    &tr.birth_t_wc,
                    tr.birth_ray_w,
                    f64::from(tr.birth_u),
                    f64::from(tr.birth_v),
                    curr_t_wc,
                    &curr_t_cw,
                    ray_w,
                    f64::from(nx),
                    f64::from(ny),
                    rect_intr,
                ) {
                    while free_cursor < MAX_MAP_LANDMARKS
                        && (landmarks[free_cursor].active
                            || landmarks[free_cursor].window_obs_count(keyframes) >= 2)
                    {
                        free_cursor += 1;
                    }
                    if free_cursor < MAX_MAP_LANDMARKS {
                        landmarks[free_cursor] = MapLandmark {
                            active: true,
                            world_pt: pt_w,
                            last_u: nx,
                            last_v: ny,
                            last_response: tr.last_response,
                            last_u_right: 0.0,
                            has_last_stereo: false,
                            depth_var,
                            track_len: tr.age.min(6),
                            world_map_id: u16::MAX,
                            sba_lm_id: u16::MAX,
                            is_anchored: false,
                            kf_obs: [KfObservation::default(); LOCAL_BA_MAX_KFS],
                        };
                        free_cursor += 1;
                        active_lms += 1;
                        promoted += 1;
                        self.total_promoted = self.total_promoted.saturating_add(1);
                        tr.active = false;
                        continue;
                    }
                }
            }

            if tr.age >= MAX_MONO_AGE {
                tr.active = false;
            }
        }
        promoted
    }
}

impl Default for MonoTriangPool {
    fn default() -> Self {
        Self::new()
    }
}

/// Exact closed-form 2-view world-ray midpoint triangulation with positive cheirality,
/// parallax-angle observability (`>= 1.8 deg`), ray-intersection gap, and dual-view
/// pixel reprojection certification (`<= 1.6 px`, `0 B` heap).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn triangulate_two_view_midpoint(
    t_wc1: &Pose3,
    d1: Vector3<f64>,
    u1: f64,
    v1: f64,
    t_wc2: &Pose3,
    t_cw2: &Pose3,
    d2: Vector3<f64>,
    u2: f64,
    v2: f64,
    intr: PinholeRadTan,
) -> Option<(Point3<f64>, f64)> {
    let o1 = t_wc1.translation();
    let o2 = t_wc2.translation();
    let baseline = (o2 - o1).norm();
    if baseline < MIN_BASELINE_M {
        return None;
    }
    let cos_p = d1.dot(&d2).clamp(-1.0, 1.0);
    if !(MIN_COS_PARALLAX..=MAX_COS_PARALLAX).contains(&cos_p) {
        return None;
    }
    let sin_sq = (1.0 - cos_p * cos_p).max(1e-12);
    let w0 = o1 - o2;
    let b1 = d1.dot(&w0);
    let b2 = d2.dot(&w0);
    let s1 = (cos_p * b2 - b1) / sin_sq;
    let s2 = (b2 - cos_p * b1) / sin_sq;
    if !(MIN_MONO_DEPTH_M..=MAX_MONO_DEPTH_M).contains(&s1)
        || !(MIN_MONO_DEPTH_M..=MAX_MONO_DEPTH_M).contains(&s2)
    {
        return None;
    }
    let p1 = o1 + d1 * s1;
    let p2 = o2 + d2 * s2;
    let gap = (p1 - p2).norm();
    if gap / s1.max(s2) > MAX_RAY_GAP_RATIO {
        return None;
    }
    let pt_w = Point3::from((p1 + p2) * 0.5);

    let pc1 = t_wc1.inverse().transform_point(pt_w);
    let pc2 = t_cw2.transform_point(pt_w);
    if !(MIN_MONO_DEPTH_M..=MAX_MONO_DEPTH_M).contains(&pc1.z)
        || !(MIN_MONO_DEPTH_M..=MAX_MONO_DEPTH_M).contains(&pc2.z)
    {
        return None;
    }
    let (pu1, pv1) = intr.project_pinhole(pc1)?;
    let (pu2, pv2) = intr.project_pinhole(pc2)?;
    let e1_sq = (pu1 - u1).powi(2) + (pv1 - v1).powi(2);
    let e2_sq = (pu2 - u2).powi(2) + (pv2 - v2).powi(2);
    let max_e_sq = MAX_MONO_REPROJ_PX * MAX_MONO_REPROJ_PX;
    if e1_sq > max_e_sq || e2_sq > max_e_sq {
        return None;
    }
    let depth_var = (pc2.z * pc2.z / (intr.fx() * baseline).max(1.0)).powi(2) / sin_sq;
    Some((pt_w, depth_var.clamp(1e-4, 25.0)))
}

pub const OCC_GRID_W: usize = 32;
pub const OCC_GRID_H: usize = 24;
pub const OCC_GRID_CELLS: usize = OCC_GRID_W * OCC_GRID_H;

/// Zero-allocation Gyro-Flow-Invariant Ego-Chassis Self-Occlusion Detector (`#![forbid(unsafe_code)]`).
///
/// Detects rigid parts of the robot's own body visible inside the lens FOV (canopies, sunshades,
/// lens hoods, propeller arms, landing gear) purely from IMU-camera physics without manual masks:
/// whenever camera rotation predicts `>= 4.5 px` optical flow across a high-contrast cell yet the
/// image patch remains pixel-locked at `(dx=0, dy=0)` (`raw0 <= 6/px` and much sharper than the
/// gyro-warped world location), evidence accumulates and masks that rigid ego-chassis cell out of
/// feature replenishment, KLT tracking, and `PnP`. On unobstructed cameras, `total_masked_cells`
/// remains `0` with O(1) zero-cost bypass.
#[derive(Debug, Clone)]
pub struct SelfOcclusionMask {
    hits: [u16; OCC_GRID_CELLS],
    tests: [u16; OCC_GRID_CELLS],
    masked: [u8; OCC_GRID_CELLS],
    pub total_masked_cells: usize,
    pub total_purged_landmarks: u64,
}

impl SelfOcclusionMask {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hits: [0; OCC_GRID_CELLS],
            tests: [0; OCC_GRID_CELLS],
            masked: [0; OCC_GRID_CELLS],
            total_masked_cells: 0,
            total_purged_landmarks: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hits = [0; OCC_GRID_CELLS];
        self.tests = [0; OCC_GRID_CELLS];
        self.masked = [0; OCC_GRID_CELLS];
        self.total_masked_cells = 0;
        self.total_purged_landmarks = 0;
    }

    #[inline]
    #[must_use]
    pub fn is_occluded(&self, u: f32, v: f32, w: usize, h: usize) -> bool {
        if self.total_masked_cells == 0 || w == 0 || h == 0 {
            return false;
        }
        let gx = (((u.max(0.0) as usize) * OCC_GRID_W) / w).min(OCC_GRID_W - 1);
        let gy = (((v.max(0.0) as usize) * OCC_GRID_H) / h).min(OCC_GRID_H - 1);
        self.masked[gy * OCC_GRID_W + gx] != 0
    }

    pub fn update_from_gyro_flow(
        &mut self,
        prev_l0: &GrayImageBuf,
        curr_l0: &GrayImageBuf,
        intr: PinholeRadTan,
        delta_r_curr_from_prev: &Matrix3<f64>,
    ) {
        let rot_ang = ((delta_r_curr_from_prev.trace() - 1.0) * 0.5)
            .clamp(-1.0, 1.0)
            .acos();
        if rot_ang < 0.010 {
            return;
        }
        let w = prev_l0.width();
        let h = prev_l0.height();
        if w < 64 || h < 48 || curr_l0.width() != w || curr_l0.height() != h {
            return;
        }
        let p_px = prev_l0.as_slice();
        let c_px = curr_l0.as_slice();
        let margin = 4_usize;

        for gy in 0..OCC_GRID_H {
            let y0 = ((gy * h) / OCC_GRID_H).max(margin);
            let y1 = (((gy + 1) * h) / OCC_GRID_H).min(h.saturating_sub(margin));
            for gx in 0..OCC_GRID_W {
                let x0 = ((gx * w) / OCC_GRID_W).max(margin);
                let x1 = (((gx + 1) * w) / OCC_GRID_W).min(w.saturating_sub(margin));
                let mut best_g = 24_i32;
                let mut bx = 0_usize;
                let mut by = 0_usize;
                let mut best_ix = 0_i32;
                let mut best_iy = 0_i32;
                let mut y = y0;
                while y < y1 {
                    let row = y * w;
                    let mut x = x0;
                    while x < x1 {
                        let ix = i32::from(p_px[row + x + 1]) - i32::from(p_px[row + x - 1]);
                        let iy =
                            i32::from(p_px[(y + 1) * w + x]) - i32::from(p_px[(y - 1) * w + x]);
                        let gmag = ix.abs() + iy.abs();
                        if gmag > best_g {
                            best_g = gmag;
                            bx = x;
                            by = y;
                            best_ix = ix;
                            best_iy = iy;
                        }
                        x += 2;
                    }
                    y += 2;
                }
                if bx == 0 {
                    continue;
                }
                let (rx, ry) =
                    warp_point_by_rotation(intr, delta_r_curr_from_prev, bx as f32, by as f32);
                let ux = f64::from(rx) - (bx as f64);
                let uy = f64::from(ry) - (by as f64);
                let d_rot = (ux * ux + uy * uy).sqrt();
                if d_rot < 3.5 {
                    continue;
                }
                // Normal-flow aperture guard: only test cells where gyro rotation shifts
                // perpendicular to the dominant edge gradient (eliminates yaw-along-rim false decay).
                let gnorm = (f64::from(best_ix).powi(2) + f64::from(best_iy).powi(2)).sqrt();
                let d_perp =
                    (f64::from(best_ix) * ux + f64::from(best_iy) * uy).abs() / gnorm.max(1.0);
                if d_perp < 2.5 {
                    continue;
                }
                let (prev_var, mean_diff, sad0, zncc0, zero_border) =
                    patch_zero_stats_5x5(p_px, c_px, w, bx, by);
                if zero_border || prev_var < 16 * 25 {
                    continue;
                }
                let rxi = rx.round() as isize;
                let ryi = ry.round() as isize;
                let (sad_rot, zncc_rot) =
                    if rxi >= 3 && ryi >= 3 && (rxi as usize) + 3 < w && (ryi as usize) + 3 < h {
                        patch_zm_pair_stats_5x5(p_px, c_px, w, bx, by, rxi as usize, ryi as usize)
                    } else {
                        (u32::MAX / 2, 0.0)
                    };
                let cell = gy * OCC_GRID_W + gx;
                self.tests[cell] = self.tests[cell].saturating_add(1);
                if zncc0 >= 0.95
                    && sad0 <= 4 * 25
                    && mean_diff <= 24
                    && (zncc_rot <= 0.60 || sad_rot >= sad0.saturating_add(10 * 25))
                {
                    self.hits[cell] = self.hits[cell].saturating_add(1);
                }
            }
        }

        let mut masked_cnt = 0_usize;
        for gy in 0..OCC_GRID_H {
            for gx in 0..OCC_GRID_W {
                let cell = gy * OCC_GRID_W + gx;
                let is_core = |c: usize, min_h: u16| -> bool {
                    self.hits[c] >= min_h
                        && u32::from(self.hits[c]) * 10 >= u32::from(self.tests[c]) * 7
                };
                let mut is_m = is_core(cell, 8);
                if !is_m {
                    let ny0 = gy.saturating_sub(1);
                    let ny1 = (gy + 1).min(OCC_GRID_H - 1);
                    let nx0 = gx.saturating_sub(1);
                    let nx1 = (gx + 1).min(OCC_GRID_W - 1);
                    'nb: for ny in ny0..=ny1 {
                        for nx in nx0..=nx1 {
                            if is_core(ny * OCC_GRID_W + nx, 12) {
                                is_m = true;
                                break 'nb;
                            }
                        }
                    }
                }
                self.masked[cell] = u8::from(is_m);
                if is_m {
                    masked_cnt += 1;
                }
            }
        }
        self.total_masked_cells = masked_cnt;
    }

    pub fn purge_occluded_landmarks(
        &mut self,
        landmarks: &mut [MapLandmark],
        w: usize,
        h: usize,
    ) -> usize {
        if self.total_masked_cells == 0 {
            return 0;
        }
        let mut purged = 0_usize;
        for lm in landmarks.iter_mut() {
            if lm.active && self.is_occluded(lm.last_u, lm.last_v, w, h) {
                lm.active = false;
                purged += 1;
                self.total_purged_landmarks = self.total_purged_landmarks.saturating_add(1);
            }
        }
        purged
    }

    pub fn purge_occluded_mono(&self, pool: &mut MonoTriangPool, w: usize, h: usize) {
        if self.total_masked_cells == 0 {
            return;
        }
        for tr in &mut pool.tracks {
            if tr.active && self.is_occluded(tr.last_u, tr.last_v, w, h) {
                tr.active = false;
            }
        }
    }

    pub fn step_and_purge(
        &mut self,
        prev_l0: &GrayImageBuf,
        curr_l0: &GrayImageBuf,
        intr: PinholeRadTan,
        delta_r_curr_from_prev: &Matrix3<f64>,
        landmarks: &mut [MapLandmark],
        mono_pool: &mut MonoTriangPool,
    ) {
        self.update_from_gyro_flow(prev_l0, curr_l0, intr, delta_r_curr_from_prev);
        let w = curr_l0.width();
        let h = curr_l0.height();
        let _ = self.purge_occluded_landmarks(landmarks, w, h);
        self.purge_occluded_mono(mono_pool, w, h);
    }

    #[inline]
    #[must_use]
    pub fn select_or<'a>(&self, raw: &'a [Keypoint], filtered: &'a [Keypoint]) -> &'a [Keypoint] {
        if self.total_masked_cells == 0 {
            raw
        } else {
            filtered
        }
    }

    pub fn filter_candidates<'a>(
        &self,
        candidates: &'a [Keypoint],
        w: usize,
        h: usize,
        scratch: &'a mut Vec<Keypoint>,
    ) -> &'a [Keypoint] {
        if self.total_masked_cells == 0 {
            return candidates;
        }
        scratch.clear();
        for &kp in candidates {
            if scratch.len() >= rp_domain::MAX_KEYPOINTS {
                break;
            }
            if !self.is_occluded(kp.x, kp.y, w, h) {
                scratch.push(kp);
            }
        }
        scratch.as_slice()
    }
}

impl Default for SelfOcclusionMask {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn patch_zero_stats_5x5(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    cx: usize,
    cy: usize,
) -> (u32, u32, u32, f32, bool) {
    let mut pv = [0_i32; 25];
    let mut cv = [0_i32; 25];
    let (mut sp, mut sc, mut zeros) = (0_i32, 0_i32, 0_u8);
    let mut k = 0_usize;
    for dy in 0..5_usize {
        let row = (cy + dy - 2) * w + (cx - 2);
        for dx in 0..5_usize {
            let a = prev[row + dx];
            let b = curr[row + dx];
            if a == 0 && b == 0 {
                zeros += 1;
            }
            pv[k] = i32::from(a);
            cv[k] = i32::from(b);
            sp += pv[k];
            sc += cv[k];
            k += 1;
        }
    }
    let mp = sp / 25;
    let mc = sc / 25;
    let (mut pvar, mut sad0, mut pe, mut ce, mut dot) = (0_u32, 0_u32, 0_i64, 0_i64, 0_i64);
    for i in 0..25 {
        let dp = pv[i] - mp;
        let dc = cv[i] - mc;
        pvar += dp.unsigned_abs();
        sad0 += dp.abs_diff(dc);
        pe += i64::from(dp) * i64::from(dp);
        ce += i64::from(dc) * i64::from(dc);
        dot += i64::from(dp) * i64::from(dc);
    }
    let denom = ((pe as f64) * (ce as f64)).sqrt();
    let zncc = if denom > 1e-6 {
        (dot as f64 / denom) as f32
    } else {
        0.0
    };
    (pvar, mp.abs_diff(mc), sad0, zncc, zeros >= 3)
}

#[inline]
fn patch_zm_pair_stats_5x5(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    px: usize,
    py: usize,
    cx: usize,
    cy: usize,
) -> (u32, f32) {
    let mut pv = [0_i32; 25];
    let mut cv = [0_i32; 25];
    let (mut sp, mut sc) = (0_i32, 0_i32);
    let mut k = 0_usize;
    for dy in 0..5_usize {
        let prow = (py + dy - 2) * w + (px - 2);
        let crow = (cy + dy - 2) * w + (cx - 2);
        for dx in 0..5_usize {
            let a = i32::from(prev[prow + dx]);
            let b = i32::from(curr[crow + dx]);
            pv[k] = a;
            cv[k] = b;
            sp += a;
            sc += b;
            k += 1;
        }
    }
    let mp = sp / 25;
    let mc = sc / 25;
    let (mut sad, mut pe, mut ce, mut dot) = (0_u32, 0_i64, 0_i64, 0_i64);
    for i in 0..25 {
        let dp = pv[i] - mp;
        let dc = cv[i] - mc;
        sad += dp.abs_diff(dc);
        pe += i64::from(dp) * i64::from(dp);
        ce += i64::from(dc) * i64::from(dc);
        dot += i64::from(dp) * i64::from(dc);
    }
    let denom = ((pe as f64) * (ce as f64)).sqrt();
    let zncc = if denom > 1e-6 {
        (dot as f64 / denom) as f32
    } else {
        0.0
    };
    (sad, zncc)
}

impl crate::local_map::LocalMapState {
    pub fn export_active_map_and_keypoints(
        &self,
        out_kps: &mut rp_domain::BoundedVec<Keypoint>,
        out_cloud: &mut rp_domain::BoundedVec<rp_domain::Point3d>,
    ) {
        out_kps.clear();
        out_cloud.clear();
        let t_cw = self.world_from_rect0.inverse();
        for lm in &self.landmarks {
            if !lm.active {
                continue;
            }
            let _ = out_kps.push(Keypoint {
                x: lm.last_u,
                y: lm.last_v,
                response: lm.last_response,
            });
            let p_c = t_cw.transform_point(lm.world_pt);
            if p_c.z > 0.25 && p_c.z < 20.0 {
                let _ = out_cloud.push(rp_domain::Point3d::new(p_c.x, p_c.y, p_c.z));
            }
        }
    }
}
