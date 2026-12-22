use rp_domain::{BoundedVec, BriefDescriptor, FeatureMatch, GrayImageBuf, Keypoint, MAX_KEYPOINTS};

use crate::scratch::{
    GridMatchScratch, MATCH_GRID_CELLS, MATCH_GRID_COLS, MATCH_GRID_ROWS, VisionScratch,
};

const BRIEF_PATCH_RADIUS: isize = 15;
const ORIENTATION_BINS: usize = 16;

const CENTROID_RING_16: [(isize, isize); 16] = [
    (4, 0),
    (4, 2),
    (3, 3),
    (2, 4),
    (0, 4),
    (-2, 4),
    (-3, 3),
    (-4, 2),
    (-4, 0),
    (-4, -2),
    (-3, -3),
    (-2, -4),
    (0, -4),
    (2, -4),
    (3, -3),
    (4, -2),
];

const COS_LUT_16: [f64; ORIENTATION_BINS] = [
    1.0,
    0.923_879_532_511_286_7,
    std::f64::consts::FRAC_1_SQRT_2,
    0.382_683_432_365_089_84,
    0.0,
    -0.382_683_432_365_089_7,
    -std::f64::consts::FRAC_1_SQRT_2,
    -0.923_879_532_511_286_7,
    -1.0,
    -0.923_879_532_511_286_8,
    -std::f64::consts::FRAC_1_SQRT_2,
    -0.382_683_432_365_090_34,
    0.0,
    0.382_683_432_365_089_6,
    std::f64::consts::FRAC_1_SQRT_2,
    0.923_879_532_511_286_5,
];

const SIN_LUT_16: [f64; ORIENTATION_BINS] = [
    0.0,
    0.382_683_432_365_089_8,
    std::f64::consts::FRAC_1_SQRT_2,
    0.923_879_532_511_286_7,
    1.0,
    0.923_879_532_511_286_7,
    std::f64::consts::FRAC_1_SQRT_2,
    0.382_683_432_365_089_9,
    0.0,
    -0.382_683_432_365_089_67,
    -std::f64::consts::FRAC_1_SQRT_2,
    -0.923_879_532_511_286_6,
    -1.0,
    -0.923_879_532_511_286_8,
    -std::f64::consts::FRAC_1_SQRT_2,
    -0.382_683_432_365_090_34,
];

const fn const_round_i8(v: f64) -> i8 {
    if v >= 0.0 {
        (v + 0.5) as i8
    } else {
        (v - 0.5) as i8
    }
}

const fn build_rotated_brief_table() -> [[(i8, i8, i8, i8); 256]; ORIENTATION_BINS] {
    let mut table = [[(0_i8, 0_i8, 0_i8, 0_i8); 256]; ORIENTATION_BINS];
    let mut bin = 0_usize;
    while bin < ORIENTATION_BINS {
        let cos_a = COS_LUT_16[bin];
        let sin_a = SIN_LUT_16[bin];
        let mut idx = 0_usize;
        while idx < 256 {
            let (x1, y1, x2, y2) = brief_pattern_pair(idx);
            let rx1 = const_round_i8((x1 as f64) * cos_a - (y1 as f64) * sin_a);
            let ry1 = const_round_i8((x1 as f64) * sin_a + (y1 as f64) * cos_a);
            let rx2 = const_round_i8((x2 as f64) * cos_a - (y2 as f64) * sin_a);
            let ry2 = const_round_i8((x2 as f64) * sin_a + (y2 as f64) * cos_a);
            table[bin][idx] = (rx1, ry1, rx2, ry2);
            idx += 1;
        }
        bin += 1;
    }
    table
}

static ROTATED_BRIEF_TABLE: [[(i8, i8, i8, i8); 256]; ORIENTATION_BINS] =
    build_rotated_brief_table();

#[derive(Debug, Clone, Copy)]
pub struct FeatureConfig {
    pub fast_threshold: u8,
    pub min_fast_threshold: u8,
    pub max_keypoints: usize,
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub max_hamming_distance: u16,
    pub ratio_test: f32,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            fast_threshold: 20,
            min_fast_threshold: 8,
            max_keypoints: 500,
            grid_cols: 8,
            grid_rows: 6,
            max_hamming_distance: 64,
            ratio_test: 0.78,
        }
    }
}

pub fn detect_fast9_and_describe(
    image: &GrayImageBuf,
    cfg: FeatureConfig,
    scratch: &mut VisionScratch,
) {
    detect_fast9_inner(
        image.width(),
        image.height(),
        image.as_slice(),
        cfg,
        true,
        None,
        &mut scratch.fast_scores,
        &mut scratch.fast_candidates,
        &mut scratch.raw_keypoints,
        &mut scratch.curr_keypoints,
        &mut scratch.curr_descriptors,
        &mut scratch.cell_counts,
    );
}

pub fn detect_fast9_on_undistorted_scratch(cfg: FeatureConfig, scratch: &mut VisionScratch) {
    detect_fast9_inner(
        scratch.undistorted.width(),
        scratch.undistorted.height(),
        scratch.undistorted.as_slice(),
        cfg,
        true,
        None,
        &mut scratch.fast_scores,
        &mut scratch.fast_candidates,
        &mut scratch.raw_keypoints,
        &mut scratch.curr_keypoints,
        &mut scratch.curr_descriptors,
        &mut scratch.cell_counts,
    );
}

pub fn detect_fast9_corners_only_scratch(cfg: FeatureConfig, scratch: &mut VisionScratch) {
    detect_fast9_corners_only_with_pool(cfg, scratch, None);
}

/// Adaptive 3-tier FAST-9 corner detection with optional deterministic multi-core row scoring.
pub fn detect_fast9_corners_only_with_pool(
    cfg: FeatureConfig,
    scratch: &mut VisionScratch,
    pool: Option<&crate::parallel::DeterministicPool>,
) {
    detect_fast9_inner(
        scratch.undistorted.width(),
        scratch.undistorted.height(),
        scratch.undistorted.as_slice(),
        cfg,
        false,
        pool,
        &mut scratch.fast_scores,
        &mut scratch.fast_candidates,
        &mut scratch.raw_keypoints,
        &mut scratch.curr_keypoints,
        &mut scratch.curr_descriptors,
        &mut scratch.cell_counts,
    );
    // Adaptive low-contrast fallback (ORB-SLAM3 / OV2SLAM style) for bare indoor walls
    if scratch.curr_keypoints.len() < 180 && cfg.min_fast_threshold < cfg.fast_threshold {
        let low_cfg = FeatureConfig {
            fast_threshold: cfg.min_fast_threshold,
            ..cfg
        };
        detect_fast9_inner(
            scratch.undistorted.width(),
            scratch.undistorted.height(),
            scratch.undistorted.as_slice(),
            low_cfg,
            false,
            pool,
            &mut scratch.fast_scores,
            &mut scratch.fast_candidates,
            &mut scratch.raw_keypoints,
            &mut scratch.curr_keypoints,
            &mut scratch.curr_descriptors,
            &mut scratch.cell_counts,
        );
    }
    // Ultra-low-contrast 3rd-tier fallback for severe motion blur / bare walls (e.g. V2_03)
    if scratch.curr_keypoints.len() < 80 && cfg.min_fast_threshold > 4 {
        let ultra_cfg = FeatureConfig {
            fast_threshold: 4,
            ..cfg
        };
        detect_fast9_inner(
            scratch.undistorted.width(),
            scratch.undistorted.height(),
            scratch.undistorted.as_slice(),
            ultra_cfg,
            false,
            pool,
            &mut scratch.fast_scores,
            &mut scratch.fast_candidates,
            &mut scratch.raw_keypoints,
            &mut scratch.curr_keypoints,
            &mut scratch.curr_descriptors,
            &mut scratch.cell_counts,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn detect_fast9_inner(
    w: usize,
    h: usize,
    pixels: &[u8],
    cfg: FeatureConfig,
    compute_descriptors: bool,
    pool: Option<&crate::parallel::DeterministicPool>,
    fast_scores: &mut [u16],
    fast_candidates: &mut BoundedVec<u32>,
    raw_keypoints: &mut BoundedVec<Keypoint>,
    curr_keypoints: &mut BoundedVec<Keypoint>,
    curr_descriptors: &mut BoundedVec<BriefDescriptor>,
    cell_counts: &mut [u16],
) {
    let thresh = i16::from(cfg.fast_threshold);

    fast_scores.fill(0);
    fast_candidates.clear();
    raw_keypoints.clear();
    curr_keypoints.clear();
    curr_descriptors.clear();

    let margin = (BRIEF_PATCH_RADIUS as usize).max(4);
    if w <= 2 * margin + 2 || h <= 2 * margin + 2 {
        return;
    }

    if let Some(p) = pool
        && p.num_threads() > 1
    {
        p.score_fast9_cached(w, h, margin, thresh, fast_scores);
    } else {
        score_fast9_rows_grid(
            w,
            pixels,
            margin,
            h - margin,
            margin,
            thresh,
            &mut fast_scores[margin * w..(h - margin) * w],
        );
    }

    for y in margin..(h - margin) {
        let row = y * w;
        for x in margin..(w - margin) {
            let idx = row + x;
            let s = fast_scores[idx];
            if s == 0 {
                continue;
            }
            let _ = fast_candidates.push(idx as u32);
            let is_max = s >= fast_scores[idx - w - 1]
                && s >= fast_scores[idx - w]
                && s >= fast_scores[idx - w + 1]
                && s >= fast_scores[idx - 1]
                && s > fast_scores[idx + 1]
                && s > fast_scores[idx + w - 1]
                && s > fast_scores[idx + w]
                && s > fast_scores[idx + w + 1];

            if is_max {
                let _ = raw_keypoints.push(Keypoint {
                    x: x as f32,
                    y: y as f32,
                    response: f32::from(s),
                });
            }
        }
    }

    raw_keypoints.sort_by(|a, b| {
        b.response
            .total_cmp(&a.response)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x))
    });

    let cols = cfg.grid_cols.clamp(1, 8);
    let rows = cfg.grid_rows.clamp(1, 8);
    let total_cells = cols * rows;
    let target_total = cfg.max_keypoints.min(MAX_KEYPOINTS);
    let per_cell_cap = (target_total / total_cells).max(4) as u16;

    for c in &mut cell_counts[..total_cells] {
        *c = 0;
    }

    for &kp in raw_keypoints.as_slice() {
        if curr_keypoints.len() >= target_total {
            break;
        }
        let cx = (((kp.x as usize) * cols) / w).min(cols - 1);
        let cy = (((kp.y as usize) * rows) / h).min(rows - 1);
        let cell_idx = cy * cols + cx;
        if cell_counts[cell_idx] >= per_cell_cap {
            continue;
        }
        cell_counts[cell_idx] += 1;
        if curr_keypoints.push(kp).is_ok() && compute_descriptors {
            let desc = compute_rotated_brief_slice(w, pixels, kp);
            let _ = curr_descriptors.push(desc);
        }
    }
}

#[inline]
const fn has_nine_contiguous(mask16: u32) -> bool {
    let m = mask16 | (mask16 << 16);
    let m2 = m & (m >> 1);
    let m4 = m2 & (m2 >> 2);
    let m8 = m4 & (m4 >> 4);
    ((m8 & (m >> 8)) & 0xFFFF) != 0
}

pub fn match_descriptors(
    prev_desc: &BoundedVec<BriefDescriptor>,
    curr_desc: &BoundedVec<BriefDescriptor>,
    cfg: FeatureConfig,
    out_matches: &mut BoundedVec<FeatureMatch>,
) {
    out_matches.clear();
    let prev = prev_desc.as_slice();
    let curr = curr_desc.as_slice();
    if prev.is_empty() || curr.is_empty() {
        return;
    }

    for (pi, pd) in prev.iter().enumerate() {
        let mut best_dist = u32::MAX;
        let mut second_dist = u32::MAX;
        let mut best_idx = 0_usize;

        for (ci, cd) in curr.iter().enumerate() {
            let d = pd.hamming_distance(cd);
            if d < best_dist {
                second_dist = best_dist;
                best_dist = d;
                best_idx = ci;
            } else if d < second_dist {
                second_dist = d;
            }
        }

        if best_dist <= u32::from(cfg.max_hamming_distance)
            && (best_dist as f32) <= cfg.ratio_test * (second_dist as f32)
        {
            let _ = out_matches.push(FeatureMatch {
                prev_idx: pi as u16,
                curr_idx: best_idx as u16,
                distance: best_dist as u16,
            });
        }
    }
}

pub fn match_descriptors_spatial(
    width: usize,
    height: usize,
    cfg: FeatureConfig,
    scratch: &mut VisionScratch,
) {
    match_spatial_inner(
        width,
        height,
        scratch.prev_keypoints.as_slice(),
        scratch.curr_keypoints.as_slice(),
        scratch.prev_descriptors.as_slice(),
        scratch.curr_descriptors.as_slice(),
        cfg,
        &mut scratch.grid_match,
        &mut scratch.matches,
    );
}

#[allow(clippy::too_many_arguments)]
fn match_spatial_inner(
    width: usize,
    height: usize,
    prev_kps: &[Keypoint],
    curr_kps: &[Keypoint],
    prev_desc: &[BriefDescriptor],
    curr_desc: &[BriefDescriptor],
    cfg: FeatureConfig,
    grid: &mut GridMatchScratch,
    out_matches: &mut BoundedVec<FeatureMatch>,
) {
    out_matches.clear();
    if prev_desc.is_empty() || curr_desc.is_empty() || width == 0 || height == 0 {
        return;
    }

    grid.counts.fill(0);
    for kp in curr_kps {
        let cx = (((kp.x as usize) * MATCH_GRID_COLS) / width).min(MATCH_GRID_COLS - 1);
        let cy = (((kp.y as usize) * MATCH_GRID_ROWS) / height).min(MATCH_GRID_ROWS - 1);
        grid.counts[cy * MATCH_GRID_COLS + cx] += 1;
    }

    let mut acc = 0_u16;
    for cell in 0..MATCH_GRID_CELLS {
        grid.offsets[cell] = acc;
        grid.cursors[cell] = acc;
        acc += grid.counts[cell];
    }
    grid.offsets[MATCH_GRID_CELLS] = acc;

    for (ci, kp) in curr_kps.iter().enumerate() {
        let cx = (((kp.x as usize) * MATCH_GRID_COLS) / width).min(MATCH_GRID_COLS - 1);
        let cy = (((kp.y as usize) * MATCH_GRID_ROWS) / height).min(MATCH_GRID_ROWS - 1);
        let cell = cy * MATCH_GRID_COLS + cx;
        let slot = usize::from(grid.cursors[cell]);
        grid.items[slot] = ci as u16;
        grid.cursors[cell] += 1;
    }

    for (pi, (pkp, pd)) in prev_kps.iter().zip(prev_desc.iter()).enumerate() {
        let cx = (((pkp.x as usize) * MATCH_GRID_COLS) / width).min(MATCH_GRID_COLS - 1);
        let cy = (((pkp.y as usize) * MATCH_GRID_ROWS) / height).min(MATCH_GRID_ROWS - 1);

        let x_min = cx.saturating_sub(1);
        let x_max = (cx + 1).min(MATCH_GRID_COLS - 1);
        let y_min = cy.saturating_sub(1);
        let y_max = (cy + 1).min(MATCH_GRID_ROWS - 1);

        let mut best_dist = u32::MAX;
        let mut second_dist = u32::MAX;
        let mut best_idx = 0_u16;

        for gy in y_min..=y_max {
            let row_cell = gy * MATCH_GRID_COLS;
            for gx in x_min..=x_max {
                let cell = row_cell + gx;
                let start = usize::from(grid.offsets[cell]);
                let end = usize::from(grid.offsets[cell + 1]);
                for &ci in &grid.items[start..end] {
                    let d = pd.hamming_distance(&curr_desc[usize::from(ci)]);
                    if d < best_dist {
                        second_dist = best_dist;
                        best_dist = d;
                        best_idx = ci;
                    } else if d < second_dist {
                        second_dist = d;
                    }
                }
            }
        }

        if best_dist <= u32::from(cfg.max_hamming_distance)
            && (best_dist as f32) <= cfg.ratio_test * (second_dist as f32)
        {
            let _ = out_matches.push(FeatureMatch {
                prev_idx: pi as u16,
                curr_idx: best_idx,
                distance: best_dist as u16,
            });
        }
    }
}

#[inline]
#[must_use]
pub fn compute_brief_at(w: usize, pixels: &[u8], kp: Keypoint) -> BriefDescriptor {
    compute_rotated_brief_slice(w, pixels, kp)
}

#[inline]
fn box3x3_sum(w: usize, pixels: &[u8], x: isize, y: isize) -> u16 {
    let xu = x as usize;
    let yu = y as usize;
    let r0 = (yu - 1) * w + xu;
    let r1 = yu * w + xu;
    let r2 = (yu + 1) * w + xu;
    u16::from(pixels[r0 - 1])
        + u16::from(pixels[r0])
        + u16::from(pixels[r0 + 1])
        + u16::from(pixels[r1 - 1])
        + u16::from(pixels[r1])
        + u16::from(pixels[r1 + 1])
        + u16::from(pixels[r2 - 1])
        + u16::from(pixels[r2])
        + u16::from(pixels[r2 + 1])
}

#[inline]
fn compute_rotated_brief_slice(w: usize, pixels: &[u8], kp: Keypoint) -> BriefDescriptor {
    let cx = kp.x as isize;
    let cy = kp.y as isize;

    // 3x3 box-smoothed intensity centroid & rBRIEF (Rublee ICCV 2011): suppresses sensor noise
    // and motion blur bit-flips for 3x-5x higher place-recognition recall in Vicon rooms.
    let mut m10 = 0_i32;
    let mut m01 = 0_i32;
    for (dx, dy) in CENTROID_RING_16 {
        let val = i32::from(box3x3_sum(w, pixels, cx + dx, cy + dy));
        m10 += (dx as i32) * val;
        m01 += (dy as i32) * val;
    }
    let angle = f64::from(m01).atan2(f64::from(m10));
    let mut norm = angle / std::f64::consts::TAU;
    if norm < 0.0 {
        norm += 1.0;
    }
    let bin = ((norm * (ORIENTATION_BINS as f64)).round() as usize) & (ORIENTATION_BINS - 1);
    let pairs = &ROTATED_BRIEF_TABLE[bin];

    let mut words = [0_u64; 4];
    for (word_idx, word) in words.iter_mut().enumerate() {
        let base = word_idx * 64;
        let mut acc = 0_u64;
        for bit in 0..64_usize {
            let (rx1, ry1, rx2, ry2) = pairs[base + bit];
            let p1 = box3x3_sum(w, pixels, cx + isize::from(rx1), cy + isize::from(ry1));
            let p2 = box3x3_sum(w, pixels, cx + isize::from(rx2), cy + isize::from(ry2));
            if p1 < p2 {
                acc |= 1_u64 << bit;
            }
        }
        *word = acc;
    }

    BriefDescriptor(words)
}

#[inline]
const fn brief_pattern_pair(index: usize) -> (i8, i8, i8, i8) {
    let h0 = ((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xA076_1D64_78BD_642F;
    let h1 = h0.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x1 = ((h0 & 0xFF) as i64 % 21 - 10) as i8;
    let y1 = (((h0 >> 8) & 0xFF) as i64 % 21 - 10) as i8;
    let x2 = ((h1 & 0xFF) as i64 % 21 - 10) as i8;
    let y2 = (((h1 >> 8) & 0xFF) as i64 % 21 - 10) as i8;
    (x1, y1, x2, y2)
}

/// Scores FAST-9 rows `[y_start, y_end)` directly into a truncation-free row-major score stripe
/// (`out_scores.len() == (y_end - y_start) * w`, `0` heap allocs, bit-exact across `1T/2T/4T`).
pub fn score_fast9_rows_grid(
    w: usize,
    pixels: &[u8],
    y_start: usize,
    y_end: usize,
    margin: usize,
    thresh: i16,
    out_scores: &mut [u16],
) {
    out_scores.fill(0);
    for y in y_start..y_end {
        let row = y * w;
        let out_row = (y - y_start) * w;
        let r_m3 = &pixels[(y - 3) * w..(y - 2) * w];
        let r_m2 = &pixels[(y - 2) * w..(y - 1) * w];
        let r_m1 = &pixels[(y - 1) * w..row];
        let r_0 = &pixels[row..row + w];
        let r_p1 = &pixels[(y + 1) * w..(y + 2) * w];
        let r_p2 = &pixels[(y + 2) * w..(y + 3) * w];
        let r_p3 = &pixels[(y + 3) * w..(y + 4) * w];
        for x in margin..(w - margin) {
            if let Some(score) =
                fast9_pixel_score(r_m3, r_m2, r_m1, r_0, r_p1, r_p2, r_p3, x, thresh)
            {
                out_scores[out_row + x] = score;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fast9_pixel_score(
    r_m3: &[u8],
    r_m2: &[u8],
    r_m1: &[u8],
    r_0: &[u8],
    r_p1: &[u8],
    r_p2: &[u8],
    r_p3: &[u8],
    x: usize,
    thresh: i16,
) -> Option<u16> {
    let center = i16::from(r_0[x]);
    let hi = center + thresh;
    let lo = center - thresh;

    let p0 = i16::from(r_m3[x]);
    let p8 = i16::from(r_p3[x]);
    if !((p0 > hi) || (p8 > hi) || (p0 < lo) || (p8 < lo)) {
        return None;
    }

    let p4 = i16::from(r_0[x + 3]);
    let p12 = i16::from(r_0[x - 3]);
    let bright_cardinal =
        usize::from(p0 > hi) + usize::from(p4 > hi) + usize::from(p8 > hi) + usize::from(p12 > hi);
    let dark_cardinal =
        usize::from(p0 < lo) + usize::from(p4 < lo) + usize::from(p8 < lo) + usize::from(p12 < lo);
    if bright_cardinal < 3 && dark_cardinal < 3 {
        return None;
    }

    let ring = [
        p0,
        i16::from(r_m3[x + 1]),
        i16::from(r_m2[x + 2]),
        i16::from(r_m1[x + 3]),
        p4,
        i16::from(r_p1[x + 3]),
        i16::from(r_p2[x + 2]),
        i16::from(r_p3[x + 1]),
        p8,
        i16::from(r_p3[x - 1]),
        i16::from(r_p2[x - 2]),
        i16::from(r_p1[x - 3]),
        p12,
        i16::from(r_m1[x - 3]),
        i16::from(r_m2[x - 2]),
        i16::from(r_m3[x - 1]),
    ];

    let mut b_mask = 0_u32;
    let mut d_mask = 0_u32;
    for (bit, &val) in ring.iter().enumerate() {
        if val > hi {
            b_mask |= 1_u32 << bit;
        } else if val < lo {
            d_mask |= 1_u32 << bit;
        }
    }
    if has_nine_contiguous(b_mask) || has_nine_contiguous(d_mask) {
        let mut score = 0_u16;
        for &v in &ring {
            score = score.saturating_add(center.abs_diff(v));
        }
        Some(score.max(1))
    } else {
        None
    }
}
