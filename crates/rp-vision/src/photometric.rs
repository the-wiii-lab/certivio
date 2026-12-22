use crate::klt::StereoConfig;
use crate::local_ba::MapLandmark;
use crate::place_db::{MAX_PLACE_KFS, PlaceKeyframe};
use crate::pyramid::PyramidHalfLevels;
use crate::stereo_match::stereo_disparity_zncc_lr;
use rp_domain::{GrayImageBuf, PinholeRadTan};

pub const MAX_PHOTO_SEMI_PTS: usize = 80;

#[derive(Debug, Clone, Copy, Default)]
pub struct PhotoSemiPt {
    pub pt_cam: [f32; 3],
    pub l2_patch: [u8; 9],
    pub l1_patch: [u8; 9],
    pub u_l0: u16,
    pub v_l0: u16,
    pub valid: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct PhotoKeyframe {
    pub kf_id: u64,
    pub pg_node_idx: u16,
    pub pt_count: u8,
    pub pts: [PhotoSemiPt; MAX_PHOTO_SEMI_PTS],
}

impl Default for PhotoKeyframe {
    fn default() -> Self {
        Self {
            kf_id: 0,
            pg_node_idx: u16::MAX,
            pt_count: 0,
            pts: [PhotoSemiPt::default(); MAX_PHOTO_SEMI_PTS],
        }
    }
}

/// Zero-allocation Direct Semi-Dense Photometric Loop Database (`5.8 MB` static arena).
/// Stores multi-scale (`L2` + `L1`) 3x3 patch banks for stereo-verified high-gradient 3D points,
/// enabling motion-blur-invariant direct loop alignment when FAST/rBRIEF fails (`V2_03`).
#[derive(Debug, Clone)]
pub struct PhotoLoopDb {
    pub(crate) keyframes: Vec<PhotoKeyframe>,
    pub total_direct_loops: u64,
    /// Diagnostic funnel: `[queries, cands_tried, valid_photo_kfs, align_passed, pending_accepted]`
    pub diag_funnel: [u64; 5],
}

impl PhotoLoopDb {
    #[must_use]
    pub fn new() -> Self {
        Self {
            keyframes: vec![PhotoKeyframe::default(); MAX_PLACE_KFS],
            total_direct_loops: 0,
            diag_funnel: [0; 5],
        }
    }

    pub fn reset(&mut self) {
        for kf in &mut self.keyframes {
            kf.pt_count = 0;
        }
        self.total_direct_loops = 0;
        self.diag_funnel = [0; 5];
    }

    #[must_use]
    pub fn keyframe(&self, place_kf_idx: usize) -> Option<&PhotoKeyframe> {
        if place_kf_idx < self.keyframes.len() && self.keyframes[place_kf_idx].pt_count >= 36 {
            Some(&self.keyframes[place_kf_idx])
        } else {
            None
        }
    }

    #[must_use]
    pub fn keyframes_slice(&self) -> &[PhotoKeyframe] {
        &self.keyframes
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_keyframe(
        &mut self,
        place_kf_idx: usize,
        place_kf: &PlaceKeyframe,
        landmarks: &[MapLandmark],
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        curr_half: &PyramidHalfLevels,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
    ) {
        if place_kf_idx >= MAX_PLACE_KFS {
            return;
        }
        let mut entry = PhotoKeyframe {
            kf_id: place_kf.kf_id,
            pg_node_idx: place_kf.pg_node_idx,
            pt_count: 0,
            pts: [PhotoSemiPt::default(); MAX_PHOTO_SEMI_PTS],
        };
        let w = left_l0.width();
        let h = left_l0.height();
        if w < 128 || h < 96 || curr_half.l2.width() < 32 || curr_half.l2.height() < 24 {
            self.keyframes[place_kf_idx] = entry;
            return;
        }
        let mut count = 0_usize;
        let mut cell_counts = [0_u8; 40];

        let feat_n = usize::from(place_kf.feat_count);
        for fi in 0..feat_n {
            if count >= MAX_PHOTO_SEMI_PTS {
                break;
            }
            let f = place_kf.feats[fi];
            if (0.45..=14.0).contains(&f.pt_cam[2]) {
                let _ = try_insert_semi_pt(
                    f.u,
                    f.v,
                    f.pt_cam,
                    14.0,
                    w,
                    h,
                    curr_half,
                    &mut cell_counts,
                    &mut entry.pts,
                    &mut count,
                );
            }
        }
        let t_cw = place_kf.t_wc.inverse();
        for lm in landmarks {
            if count >= MAX_PHOTO_SEMI_PTS {
                break;
            }
            if !lm.active || !lm.has_last_stereo {
                continue;
            }
            let pc = t_cw.transform_point(lm.world_pt);
            if (0.45..=14.0).contains(&pc.z) {
                let _ = try_insert_semi_pt(
                    lm.last_u,
                    lm.last_v,
                    [pc.x as f32, pc.y as f32, pc.z as f32],
                    14.0,
                    w,
                    h,
                    curr_half,
                    &mut cell_counts,
                    &mut entry.pts,
                    &mut count,
                );
            }
        }
        if count < 56
            && let Some(right_img) = right_l0
        {
            let f_b = rect_intr.fx() * baseline_m;
            let w1 = curr_half.l1.width();
            let h1 = curr_half.l1.height();
            let l1 = curr_half.l1.as_slice();
            let mut stereo_budget = 40_usize;
            for gy in 0..5 {
                let y0 = ((gy * (h1 - 24)) / 5 + 12).max(10);
                let y1 = (((gy + 1) * (h1 - 24)) / 5 + 12).min(h1 - 10);
                for gx in 0..8 {
                    let cell = gy * 8 + gx;
                    if cell_counts[cell] >= 2 || stereo_budget == 0 || count >= MAX_PHOTO_SEMI_PTS {
                        continue;
                    }
                    let x0 = ((gx * (w1 - 24)) / 8 + 12).max(10);
                    let x1 = (((gx + 1) * (w1 - 24)) / 8 + 12).min(w1 - 10);
                    let mut best_g = 22_i32;
                    let mut best_x = 0_usize;
                    let mut best_y = 0_usize;
                    let mut y = y0;
                    while y < y1 {
                        let row = y * w1;
                        let mut x = x0;
                        while x < x1 {
                            let gx_v =
                                (i32::from(l1[row + x + 1]) - i32::from(l1[row + x - 1])).abs();
                            let gy_v = (i32::from(l1[(y + 1) * w1 + x])
                                - i32::from(l1[(y - 1) * w1 + x]))
                            .abs();
                            if gx_v + gy_v > best_g {
                                best_g = gx_v + gy_v;
                                best_x = x;
                                best_y = y;
                            }
                            x += 2;
                        }
                        y += 2;
                    }
                    if best_x == 0 {
                        continue;
                    }
                    stereo_budget -= 1;
                    let u0 = (best_x as f32) * 2.0 + 0.5;
                    let v0 = (best_y as f32) * 2.0 + 0.5;
                    let Some(disp) = stereo_disparity_zncc_lr(
                        left_l0,
                        right_img,
                        u0,
                        v0,
                        None,
                        stereo_cfg,
                        (min_zncc - 0.08).max(0.58),
                    ) else {
                        continue;
                    };
                    let z = f_b / disp;
                    if !(0.45..=14.0).contains(&z) {
                        continue;
                    }
                    let px = (f64::from(u0) - rect_intr.cx()) * z / rect_intr.fx();
                    let py = (f64::from(v0) - rect_intr.cy()) * z / rect_intr.fy();
                    let _ = try_insert_semi_pt(
                        u0,
                        v0,
                        [px as f32, py as f32, z as f32],
                        12.0,
                        w,
                        h,
                        curr_half,
                        &mut cell_counts,
                        &mut entry.pts,
                        &mut count,
                    );
                }
            }
        }
        entry.pt_count = count as u8;
        self.keyframes[place_kf_idx] = entry;
    }
}

impl Default for PhotoLoopDb {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PendingLoopCandidate {
    pub cur_pg_idx: usize,
    pub old_pg_idx: usize,
    pub correction_delta_w: rp_domain::Pose3,
    pub valid: bool,
}

impl Default for PendingLoopCandidate {
    fn default() -> Self {
        Self {
            cur_pg_idx: 0,
            old_pg_idx: 0,
            correction_delta_w: rp_domain::Pose3::identity(),
            valid: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_direct_photo_fallback(
    photo_loop_db: &mut PhotoLoopDb,
    photo_db: &PhotometricPlaceDb,
    keyframes: &[PlaceKeyframe],
    photo_pending: &mut PendingLoopCandidate,
    total_verified_loops: &mut u64,
    cur_pg_idx: usize,
    min_gap: usize,
    cur_t_wc: rp_domain::Pose3,
    g_unit: Option<nalgebra::Vector3<f64>>,
    relocalize_mode: bool,
    left_l0: &GrayImageBuf,
    curr_half: Option<&PyramidHalfLevels>,
    rect_intr: PinholeRadTan,
) -> Option<crate::place_db::LoopDetection> {
    let (Some(gu), Some(half)) = (g_unit, curr_half) else {
        return None;
    };
    let (cand_kf_idx, old_pg_idx, old_kf_id, t_old_from_curr, implied_t_wc, res) =
        crate::photo_loop::evaluate_direct_photo_candidates(
            photo_loop_db,
            photo_db,
            keyframes,
            cur_pg_idx,
            min_gap,
            &cur_t_wc,
            gu,
            left_l0,
            half,
            rect_intr,
            relocalize_mode,
        )?;
    let correction_delta_w = implied_t_wc.compose(&cur_t_wc.inverse());
    let consistent = photo_pending.valid
        && cur_pg_idx > photo_pending.cur_pg_idx
        && cur_pg_idx <= photo_pending.cur_pg_idx.saturating_add(5)
        && old_pg_idx.abs_diff(photo_pending.old_pg_idx) <= 10
        && photo_pending
            .correction_delta_w
            .translation_error_m(&correction_delta_w)
            < 0.30
        && photo_pending
            .correction_delta_w
            .rotation_error_rad(&correction_delta_w)
            < 0.14;
    let ultra_confident = res.zncc_l1 >= 0.87
        && res.zncc_l2 >= 0.90
        && res.valid_pts >= 48
        && res.basin_drops >= 7
        && correction_delta_w.translation().norm() <= 1.8;
    *photo_pending = PendingLoopCandidate {
        cur_pg_idx,
        old_pg_idx,
        correction_delta_w,
        valid: true,
    };
    if consistent || ultra_confident {
        photo_loop_db.diag_funnel[4] += 1;
        *total_verified_loops = total_verified_loops.saturating_add(1);
        photo_loop_db.total_direct_loops = photo_loop_db.total_direct_loops.saturating_add(1);
        return Some(crate::place_db::LoopDetection {
            old_kf_idx: cand_kf_idx,
            old_pg_node_idx: old_pg_idx,
            old_kf_id,
            t_old_from_curr,
            inliers: res.valid_pts,
            mean_reproj_px: (1.0 - res.zncc_l1).max(0.0) * 5.0,
            is_photometric: true,
        });
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn try_insert_semi_pt(
    u_l0: f32,
    v_l0: f32,
    pt_cam: [f32; 3],
    min_grad_l1: f64,
    w: usize,
    h: usize,
    curr_half: &PyramidHalfLevels,
    cell_counts: &mut [u8; 40],
    out_pts: &mut [PhotoSemiPt; MAX_PHOTO_SEMI_PTS],
    count: &mut usize,
) -> bool {
    if u_l0 < 20.0 || v_l0 < 20.0 || u_l0 >= (w as f32 - 20.0) || v_l0 >= (h as f32 - 20.0) {
        return false;
    }
    let cell = (((v_l0 as usize) * 5) / h).min(4) * 8 + (((u_l0 as usize) * 8) / w).min(7);
    if cell_counts[cell] >= 2 {
        return false;
    }
    let u1 = f64::from(u_l0) * 0.5;
    let v1 = f64::from(v_l0) * 0.5;
    let Some((gx, gy)) = crate::photo_loop::sample_grad(&curr_half.l1, u1, v1) else {
        return false;
    };
    if gx.abs() + gy.abs() < min_grad_l1 {
        return false;
    }
    let Some(l2_patch) = crate::photo_loop::sample_patch_3x3(
        &curr_half.l2,
        f64::from(u_l0) * 0.25,
        f64::from(v_l0) * 0.25,
        1.0,
    ) else {
        return false;
    };
    let Some(l1_patch) = crate::photo_loop::sample_patch_3x3(&curr_half.l1, u1, v1, 2.0) else {
        return false;
    };
    cell_counts[cell] += 1;
    out_pts[*count] = PhotoSemiPt {
        pt_cam,
        l2_patch,
        l1_patch,
        u_l0: u_l0.round().clamp(0.0, f32::from(u16::MAX)) as u16,
        v_l0: v_l0.round().clamp(0.0, f32::from(u16::MAX)) as u16,
        valid: 1,
    };
    *count += 1;
    true
}

/// Photometric thumbnail grid dimensions (`24 x 16 = 384` zero-mean unit-norm `i8` cells).
/// Blur- and exposure-invariant holistic descriptor enabling loop closure & blackout
/// relocalization when FAST corners shift or blur (e.g. `EuRoC` `V2_01/02/03`, `V1_03`).
pub const PHOTO_W: usize = 24;
pub const PHOTO_H: usize = 16;
pub const PHOTO_LEN: usize = PHOTO_W * PHOTO_H;
pub const MAX_PHOTO_KFS: usize = 2048;

#[derive(Debug, Clone, Copy)]
pub struct PhotoThumbnail {
    pub pg_node_idx: u16,
    pub place_kf_idx: u16,
    pub valid: bool,
    pub norm_energy: u32,
    pub cells: [i8; PHOTO_LEN],
}

impl Default for PhotoThumbnail {
    fn default() -> Self {
        Self {
            pg_node_idx: u16::MAX,
            place_kf_idx: u16::MAX,
            valid: false,
            norm_energy: 0,
            cells: [0; PHOTO_LEN],
        }
    }
}

/// Zero-allocation holistic photometric thumbnail database for blur-invariant place recognition.
/// Uses integer Q7 normalized cross-correlation with horizontal shift invariance (`-2, 0, +2`
/// columns ~ +/- 60 px yaw tolerance), scoring 500 historical keyframes in < 20 microseconds.
#[derive(Debug, Clone)]
pub struct PhotometricPlaceDb {
    pub(crate) entries: Vec<PhotoThumbnail>,
    count: usize,
}

impl PhotometricPlaceDb {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: vec![PhotoThumbnail::default(); MAX_PHOTO_KFS],
            count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Extracts a zero-mean unit-norm `i8` `24x16` thumbnail directly from any grayscale image
    /// (typically L0 or L3) via deterministic area-box averaging (zero heap allocations).
    #[must_use]
    pub fn extract_thumbnail(img: &GrayImageBuf) -> ([i8; PHOTO_LEN], u32, bool) {
        let w = img.width();
        let h = img.height();
        let px = img.as_slice();
        let mut cells = [0_i8; PHOTO_LEN];
        if w < PHOTO_W || h < PHOTO_H {
            return (cells, 0, false);
        }

        let mut raw = [0_i32; PHOTO_LEN];
        let mut sum = 0_i64;
        // Crop outer 6% border to suppress lens vignetting & rectification black margins
        let x_pad = (w * 6) / 100;
        let y_pad = (h * 6) / 100;
        let eff_w = (w - 2 * x_pad).max(PHOTO_W);
        let eff_h = (h - 2 * y_pad).max(PHOTO_H);

        for gy in 0..PHOTO_H {
            let y0 = y_pad + (gy * eff_h) / PHOTO_H;
            let y1 = (y_pad + ((gy + 1) * eff_h) / PHOTO_H).max(y0 + 1).min(h);
            for gx in 0..PHOTO_W {
                let x0 = x_pad + (gx * eff_w) / PHOTO_W;
                let x1 = (x_pad + ((gx + 1) * eff_w) / PHOTO_W).max(x0 + 1).min(w);
                let mut acc = 0_u32;
                let mut cnt = 0_u32;
                for y in y0..y1 {
                    let row = y * w;
                    for &v in &px[row + x0..row + x1] {
                        acc += u32::from(v);
                        cnt += 1;
                    }
                }
                let val = (acc / cnt.max(1)) as i32;
                let idx = gy * PHOTO_W + gx;
                raw[idx] = val;
                sum += i64::from(val);
            }
        }

        let mean = (sum / (PHOTO_LEN as i64)) as i32;
        let mut energy_sq = 0_i64;
        for v in &mut raw {
            *v -= mean;
            energy_sq += i64::from(*v) * i64::from(*v);
        }
        if energy_sq < 6_000 {
            return (cells, 0, false);
        }

        // Quantize to unit-norm scaled i8 (std ~ 48 so dot product stays safely inside i32)
        let inv_std = 48.0_f64 / ((energy_sq as f64) / (PHOTO_LEN as f64)).sqrt();
        let mut q_energy = 0_u32;
        for (dst, &v) in cells.iter_mut().zip(raw.iter()) {
            let q = (f64::from(v) * inv_std).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
            q_energy = q_energy.saturating_add((i32::from(q) * i32::from(q)) as u32);
        }
        (cells, q_energy, q_energy >= 10_000)
    }

    pub fn insert(&mut self, place_kf_idx: usize, pg_node_idx: usize, img: &GrayImageBuf) -> bool {
        if self.count >= MAX_PHOTO_KFS {
            return false;
        }
        let (cells, norm_energy, valid) = Self::extract_thumbnail(img);
        if !valid {
            return false;
        }
        self.entries[self.count] = PhotoThumbnail {
            pg_node_idx: pg_node_idx as u16,
            place_kf_idx: place_kf_idx as u16,
            valid: true,
            norm_energy,
            cells,
        };
        self.count += 1;
        true
    }

    /// Queries top `out_place_kfs.len()` temporally-spaced historical keyframes whose shift-tolerant
    /// photometric ZNCC meets `min_zncc`, excluding any already listed in `exclude`.
    /// Returns the number of candidates written to `out_place_kfs`.
    pub fn query_top_candidates(
        &self,
        img: &GrayImageBuf,
        cur_pg_idx: usize,
        min_pg_gap: usize,
        min_zncc: f32,
        exclude: &[usize],
        out_place_kfs: &mut [usize],
    ) -> usize {
        let mut dummy_shifts = [0_i8; 8];
        let cap = out_place_kfs.len().min(8);
        self.query_top_candidates_with_shift(
            img,
            cur_pg_idx,
            min_pg_gap,
            min_zncc,
            exclude,
            &mut out_place_kfs[..cap],
            &mut dummy_shifts[..cap],
        )
    }

    /// Queries top `out_place_kfs.len()` temporally-spaced historical keyframes whose shift-tolerant
    /// photometric ZNCC meets `min_zncc`, writing both `place_kf_idx` and best column shift (`-2..=2`).
    #[allow(clippy::too_many_arguments)]
    pub fn query_top_candidates_with_shift(
        &self,
        img: &GrayImageBuf,
        cur_pg_idx: usize,
        min_pg_gap: usize,
        min_zncc: f32,
        exclude: &[usize],
        out_place_kfs: &mut [usize],
        out_shifts: &mut [i8],
    ) -> usize {
        let cap = out_place_kfs.len().min(out_shifts.len()).min(8);
        if self.count == 0 || cap == 0 {
            return 0;
        }
        let (q_cells, q_energy, valid) = Self::extract_thumbnail(img);
        if !valid {
            return 0;
        }

        let mut best_scores = [0.0_f32; 8];
        let mut best_kfs = [usize::MAX; 8];
        let mut best_pgs = [usize::MAX; 8];
        let mut best_shifts = [0_i8; 8];
        let q_energy_f = q_energy as f32;

        for e in &self.entries[..self.count] {
            if !e.valid {
                continue;
            }
            let e_pg = usize::from(e.pg_node_idx);
            if cur_pg_idx < e_pg + min_pg_gap {
                continue;
            }
            let pkf = usize::from(e.place_kf_idx);
            if exclude.contains(&pkf) {
                continue;
            }

            let (score, shift) =
                shifted_zncc_with_shift(&q_cells, q_energy_f, &e.cells, e.norm_energy as f32);
            if score < min_zncc {
                continue;
            }

            // Temporal non-max suppression: keep the peak match within any +/- 5 PG node cluster
            let mut merged = false;
            for r in 0..cap {
                if best_kfs[r] != usize::MAX && best_pgs[r].abs_diff(e_pg) <= 5 {
                    if score > best_scores[r] {
                        best_scores[r] = score;
                        best_kfs[r] = pkf;
                        best_pgs[r] = e_pg;
                        best_shifts[r] = shift;
                    }
                    merged = true;
                    break;
                }
            }
            if merged {
                continue;
            }

            // Insert in sorted descending score order
            for r in 0..cap {
                if score > best_scores[r] {
                    for s in (r + 1..cap).rev() {
                        best_scores[s] = best_scores[s - 1];
                        best_kfs[s] = best_kfs[s - 1];
                        best_pgs[s] = best_pgs[s - 1];
                        best_shifts[s] = best_shifts[s - 1];
                    }
                    best_scores[r] = score;
                    best_kfs[r] = pkf;
                    best_pgs[r] = e_pg;
                    best_shifts[r] = shift;
                    break;
                }
            }
        }

        let mut found = 0_usize;
        for r in 0..cap {
            if best_kfs[r] != usize::MAX {
                out_place_kfs[found] = best_kfs[r];
                out_shifts[found] = best_shifts[r];
                found += 1;
            }
        }
        found
    }
}

impl Default for PhotometricPlaceDb {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluates horizontal shift-tolerant ZNCC across column offsets `-2, -1, 0, +1, +2`
/// (tolerates up to +/- 10% FOV yaw mismatch between revisit passes).
#[inline]
#[must_use]
pub fn shifted_zncc(a: &[i8; PHOTO_LEN], a_energy: f32, b: &[i8; PHOTO_LEN], b_energy: f32) -> f32 {
    shifted_zncc_with_shift(a, a_energy, b, b_energy).0
}

#[inline]
#[must_use]
pub fn shifted_zncc_with_shift(
    a: &[i8; PHOTO_LEN],
    a_energy: f32,
    b: &[i8; PHOTO_LEN],
    b_energy: f32,
) -> (f32, i8) {
    let mut best_dot = i32::MIN;
    let mut best_shift = 0_isize;

    for shift in [-2_isize, -1, 0, 1, 2] {
        let mut dot = 0_i32;
        let x_start = (-shift).max(0) as usize;
        let x_end = (PHOTO_W as isize - shift).min(PHOTO_W as isize) as usize;
        for row in 0..PHOTO_H {
            let base = row * PHOTO_W;
            let a_row = &a[base + x_start..base + x_end];
            let b_start = (x_start as isize + shift) as usize;
            let b_row = &b[base + b_start..base + b_start + (x_end - x_start)];
            for (&av, &bv) in a_row.iter().zip(b_row.iter()) {
                dot += i32::from(av) * i32::from(bv);
            }
        }
        if dot > best_dot {
            best_dot = dot;
            best_shift = shift;
        }
    }

    if best_dot <= 0 {
        return (0.0, 0);
    }
    // Scale overlap fraction so shifted comparisons have identical [0, 1] ZNCC normalization
    let overlap_ratio = ((PHOTO_W - best_shift.unsigned_abs()) as f32) / (PHOTO_W as f32);
    let denom = (a_energy * b_energy).sqrt() * overlap_ratio;
    if denom < 1e-3 {
        (0.0, 0)
    } else {
        ((best_dot as f32 / denom).clamp(0.0, 1.0), best_shift as i8)
    }
}
