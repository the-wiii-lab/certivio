#[cfg(not(feature = "loom"))]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(feature = "loom"))]
use std::sync::{Condvar, Mutex};

#[cfg(feature = "loom")]
use loom::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "loom")]
use loom::sync::{Condvar, Mutex};

use nalgebra::Point3;
use rp_domain::{BriefDescriptor, GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::features::compute_brief_at;

pub const CAND_GRID_W: usize = 16;
pub const CAND_GRID_H: usize = 12;
pub const CAND_GRID_CELLS: usize = CAND_GRID_W * CAND_GRID_H;
pub const CAND_GRID_CAP: usize = 24;

/// Cache-line-aligned pure-safe spin-then-park barrier (`#![forbid(unsafe_code)]`, 0 heap allocs).
/// Synchronizes active frame bursts in ~100 ns in user space, then parks on `Condvar` (0% idle CPU).
///
/// Packs `(epoch << 1) | parked_bit` into a single atomic `gen_parked` so the spin-to-park
/// transition (`compare_exchange`) and epoch release (`swap`) share one atomic modification order,
/// provably eliminating lost wakeups under C++11/C++20 weak memory (exhaustively checked by Loom)
/// while removing `SeqCst` fences from the hot path.
#[derive(Debug)]
#[repr(align(64))]
pub struct SpinParkBarrier {
    parties: usize,
    spin_iters: usize,
    count: AtomicUsize,
    gen_parked: AtomicUsize,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

impl SpinParkBarrier {
    #[must_use]
    pub fn new(parties: usize, spin_iters: usize) -> Self {
        Self {
            parties: parties.max(1),
            spin_iters,
            count: AtomicUsize::new(0),
            gen_parked: AtomicUsize::new(0),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        }
    }

    #[inline]
    pub fn wait(&self) {
        let epoch = self.gen_parked.load(Ordering::Acquire) >> 1;
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.parties {
            self.count.store(0, Ordering::Relaxed);
            let next = epoch.wrapping_add(1) << 1;
            let prev = self.gen_parked.swap(next, Ordering::AcqRel);
            if (prev & 1) != 0 {
                let _guard = self
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.park_cv.notify_all();
            }
            return;
        }
        for _ in 0..self.spin_iters {
            if (self.gen_parked.load(Ordering::Acquire) >> 1) != epoch {
                return;
            }
            #[cfg(not(feature = "loom"))]
            std::hint::spin_loop();
            #[cfg(feature = "loom")]
            loom::thread::yield_now();
        }
        let mut guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            let cur = self.gen_parked.load(Ordering::Acquire);
            if (cur >> 1) != epoch {
                break;
            }
            if (cur & 1) == 0
                && self
                    .gen_parked
                    .compare_exchange(cur, cur | 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
            {
                continue;
            }
            guard = self
                .park_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Zero-allocation fixed 16x12 spatial grid accelerating 76 px landmark-to-candidate matching
/// with order-independent deterministic tie-breaking (`1T == 2T == 4T` bit-exact).
#[derive(Debug, Clone)]
pub struct CandSpatialGrid {
    pub(crate) counts: [u8; CAND_GRID_CELLS],
    pub(crate) indices: Vec<u16>,
    pub(crate) overflow: bool,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl CandSpatialGrid {
    #[must_use]
    pub fn new() -> Self {
        Self {
            counts: [0; CAND_GRID_CELLS],
            indices: vec![0_u16; CAND_GRID_CELLS * CAND_GRID_CAP],
            overflow: false,
            width: 1,
            height: 1,
        }
    }

    pub fn build(&mut self, cands: &[Keypoint], width: usize, height: usize) {
        self.counts.fill(0);
        self.overflow = false;
        self.width = width.max(1);
        self.height = height.max(1);
        for (ci, &kp) in cands.iter().enumerate() {
            let gx = (((kp.x.max(0.0) as usize) * CAND_GRID_W) / self.width).min(CAND_GRID_W - 1);
            let gy = (((kp.y.max(0.0) as usize) * CAND_GRID_H) / self.height).min(CAND_GRID_H - 1);
            let cell = gy * CAND_GRID_W + gx;
            let cnt = usize::from(self.counts[cell]);
            if cnt < CAND_GRID_CAP {
                self.indices[cell * CAND_GRID_CAP + cnt] = ci as u16;
                self.counts[cell] = (cnt + 1) as u8;
            } else {
                self.overflow = true;
            }
        }
    }

    /// Finds the best and second-best unused candidate inside `search_r_sq` with exact
    /// ascending-index tie-breaking (mathematically identical to linear scan over `0..cands.len()`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn match_best_unused(
        &self,
        cands: &[Keypoint],
        cand_descs: &[BriefDescriptor],
        cand_used: &[u8],
        query_desc: &BriefDescriptor,
        u_proj: f64,
        v_proj: f64,
        search_r: f64,
    ) -> (usize, u32, u32) {
        let search_r_sq = search_r * search_r;
        let mut best_dist = u32::MAX;
        let mut second_dist = u32::MAX;
        let mut best_ci = usize::MAX;

        if self.overflow {
            for (ci, &kp) in cands.iter().enumerate() {
                if cand_used[ci] != 0 {
                    continue;
                }
                let du = f64::from(kp.x) - u_proj;
                let dv = f64::from(kp.y) - v_proj;
                if du * du + dv * dv > search_r_sq {
                    continue;
                }
                let dist = query_desc.hamming_distance(&cand_descs[ci]);
                if dist < best_dist || (dist == best_dist && ci < best_ci) {
                    if best_ci != usize::MAX {
                        second_dist = best_dist;
                    }
                    best_dist = dist;
                    best_ci = ci;
                } else if dist < second_dist {
                    second_dist = dist;
                }
            }
        } else {
            let rx = ((search_r * (CAND_GRID_W as f64)) / (self.width as f64)).ceil() as isize + 1;
            let ry = ((search_r * (CAND_GRID_H as f64)) / (self.height as f64)).ceil() as isize + 1;
            let cgx =
                (((u_proj as usize) * CAND_GRID_W) / self.width).min(CAND_GRID_W - 1) as isize;
            let cgy =
                (((v_proj as usize) * CAND_GRID_H) / self.height).min(CAND_GRID_H - 1) as isize;
            let gx0 = (cgx - rx).max(0) as usize;
            let gx1 = (cgx + rx).min((CAND_GRID_W - 1) as isize) as usize;
            let gy0 = (cgy - ry).max(0) as usize;
            let gy1 = (cgy + ry).min((CAND_GRID_H - 1) as isize) as usize;
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    let cell = gy * CAND_GRID_W + gx;
                    let cnt = usize::from(self.counts[cell]);
                    let base = cell * CAND_GRID_CAP;
                    for slot_i in 0..cnt {
                        let ci = usize::from(self.indices[base + slot_i]);
                        if cand_used[ci] != 0 {
                            continue;
                        }
                        let kp = cands[ci];
                        let du = f64::from(kp.x) - u_proj;
                        let dv = f64::from(kp.y) - v_proj;
                        if du * du + dv * dv > search_r_sq {
                            continue;
                        }
                        let dist = query_desc.hamming_distance(&cand_descs[ci]);
                        if dist < best_dist || (dist == best_dist && ci < best_ci) {
                            if best_ci != usize::MAX {
                                second_dist = best_dist;
                            }
                            best_dist = dist;
                            best_ci = ci;
                        } else if dist < second_dist {
                            second_dist = dist;
                        }
                    }
                }
            }
        }
        (best_ci, best_dist, second_dist)
    }
}

impl Default for CandSpatialGrid {
    fn default() -> Self {
        Self::new()
    }
}

pub fn compute_brief_slice(img: &GrayImageBuf, kps: &[Keypoint], out: &mut [BriefDescriptor]) {
    let w = img.width();
    let h = img.height();
    let px = img.as_slice();
    let max_x = (w as f32) - 18.0;
    let max_y = (h as f32) - 18.0;
    for (kp, dst) in kps.iter().zip(out.iter_mut()) {
        *dst = if kp.x >= 18.0 && kp.y >= 18.0 && kp.x < max_x && kp.y < max_y {
            compute_brief_at(w, px, *kp)
        } else {
            BriefDescriptor::default()
        };
    }
}

pub(crate) fn run_pool_chunk_work(tid: usize, inner: &crate::parallel::PoolInner) {
    use crate::features::score_fast9_rows_grid;
    use crate::parallel::{POOL_CHUNKS, PoolTaskKind, row_range};
    use crate::parallel_vi::{assemble_visual_schur_chunk, run_klt_stereo_jobs};
    use crate::pyramid::{downsample_2x_rows, downsample_2x_stripe};
    use crate::stereo_match::stereo_disparity_zncc_lr;
    use crate::undistort::remap_rows_into;

    let Ok(sh) = inner.shared.read() else {
        return;
    };
    let task = sh.task;
    let nt = inner.num_threads;
    match task {
        PoolTaskKind::Idle | PoolTaskKind::Shutdown => {}
        PoolTaskKind::RectifyStereoPairAndL1 => {
            let dw = (sh.width / 2).max(1);
            let dh = (sh.height / 2).max(1);
            let (hy0, hy1) = row_range(dh, nt, tid);
            let y0 = 2 * hy0;
            let y1 = if tid + 1 == nt {
                sh.height
            } else {
                (2 * hy1).min(sh.height)
            };
            if let Ok(mut slot_guard) = inner.slots[tid].lock() {
                let slot = &mut *slot_guard;
                let px_len = (y1 - y0) * sh.width;
                if let Some(ref lut) = sh.left_lut {
                    remap_rows_into(lut, &sh.raw_left, y0, y1, &mut slot.stripe_pixels[..px_len]);
                }
                let l1_len = (hy1 - hy0) * dw;
                downsample_2x_stripe(
                    &slot.stripe_pixels[..px_len],
                    sh.width,
                    dw,
                    hy1 - hy0,
                    &mut slot.stripe_l1[..l1_len],
                );
                if sh.track_params.has_right
                    && let Some(ref rlut) = sh.right_lut
                {
                    remap_rows_into(
                        rlut,
                        &sh.raw_right,
                        y0,
                        y1,
                        &mut slot.stripe_right[..px_len],
                    );
                }
            }
        }
        PoolTaskKind::RectifyLeft | PoolTaskKind::RectifyStereoPair => {
            let (y0, y1) = row_range(sh.height, nt, tid);
            if let Ok(mut slot) = inner.slots[tid].lock() {
                let px_len = (y1 - y0) * sh.width;
                if let Some(ref lut) = sh.left_lut {
                    remap_rows_into(lut, &sh.raw_left, y0, y1, &mut slot.stripe_pixels[..px_len]);
                }
                if task == PoolTaskKind::RectifyStereoPair
                    && let Some(ref rlut) = sh.right_lut
                {
                    remap_rows_into(
                        rlut,
                        &sh.raw_right,
                        y0,
                        y1,
                        &mut slot.stripe_right[..px_len],
                    );
                }
            }
        }
        PoolTaskKind::DownsampleL1 => {
            let dw = (sh.width / 2).max(1);
            let dh = (sh.height / 2).max(1);
            let (y0, y1) = row_range(dh, nt, tid);
            if let Ok(mut slot) = inner.slots[tid].lock() {
                let len = (y1 - y0) * dw;
                downsample_2x_rows(&sh.curr_left_l0, dw, y0, y1, &mut slot.stripe_l1[..len]);
            }
        }
        PoolTaskKind::TrackKltStereo => {
            let right_opt = sh.track_params.has_right.then_some(&sh.curr_right_l0);
            let params = sh.track_params;
            if let Ok(mut slot) = inner.slots[tid].lock() {
                let len = slot.lm_valid_len;
                let (tr, st, br) = run_klt_stereo_jobs(
                    &sh.prev_left_l0,
                    &sh.prev_left_half,
                    &sh.curr_left_l0,
                    &sh.curr_left_half,
                    right_opt,
                    params,
                    &mut slot.klt_jobs[..len],
                );
                slot.tracked_count = tr;
                slot.stereo_count = st;
                slot.blur_rescued_count = br;
            }
        }
        PoolTaskKind::Fast9Score => {
            let active_rows = sh.height.saturating_sub(2 * sh.fast_margin);
            let (r0, r1) = row_range(active_rows, nt, tid);
            let y0 = sh.fast_margin + r0;
            let y1 = sh.fast_margin + r1;
            let px_len = (y1 - y0) * sh.width;
            if let Ok(mut slot) = inner.slots[tid].lock() {
                score_fast9_rows_grid(
                    sh.width,
                    sh.curr_left_l0.as_slice(),
                    y0,
                    y1,
                    sh.fast_margin,
                    sh.fast_thresh,
                    &mut slot.stripe_fast_scores[..px_len],
                );
            }
        }
        PoolTaskKind::StereoDispBatch => {
            let (s0, s1) = row_range(sh.disp_count, nt, tid);
            let l_img = if sh.place_use_frozen_imgs {
                &sh.place_left_l0
            } else {
                &sh.curr_left_l0
            };
            let r_img = if sh.place_use_frozen_imgs {
                &sh.place_right_l0
            } else {
                &sh.curr_right_l0
            };
            if let Ok(mut slot) = inner.slots[tid].lock() {
                for (local_i, (&kp, &hint)) in sh.disp_kps[s0..s1]
                    .iter()
                    .zip(sh.disp_hints[s0..s1].iter())
                    .enumerate()
                {
                    slot.disp_out[local_i] = stereo_disparity_zncc_lr(
                        l_img,
                        r_img,
                        kp.x,
                        kp.y,
                        hint,
                        sh.disp_stereo_cfg,
                        sh.disp_min_zncc,
                    );
                }
            }
        }
        PoolTaskKind::BriefBatch => {
            let (s0, s1) = row_range(sh.brief_count, nt, tid);
            let l_img = if sh.place_use_frozen_imgs {
                &sh.place_left_l0
            } else {
                &sh.curr_left_l0
            };
            if let Ok(mut slot) = inner.slots[tid].lock() {
                compute_brief_slice(l_img, &sh.brief_kps[s0..s1], &mut slot.brief_out[..s1 - s0]);
            }
        }
        PoolTaskKind::PlaceDbVerify => {
            let cand_n = sh.place_cand_count;
            let qn = sh.place_query_n;
            let l_img = if sh.place_use_frozen_imgs {
                &sh.place_left_l0
            } else {
                &sh.curr_left_l0
            };
            let right_opt = sh
                .place_params
                .has_right
                .then_some(if sh.place_use_frozen_imgs {
                    &sh.place_right_l0
                } else {
                    &sh.curr_right_l0
                });
            if let Ok(mut slot_guard) = inner.slots[tid].lock() {
                let slot = &mut *slot_guard;
                let mut local_i = 0_usize;
                let mut c_idx = tid;
                while c_idx < cand_n {
                    slot.place_results[local_i] = crate::parallel_place::verify_place_candidate(
                        sh.place_cand_kf_idxs[c_idx],
                        &sh.place_cands[c_idx],
                        &sh.place_query_kps[..qn],
                        &sh.place_query_descs[..qn],
                        l_img,
                        right_opt,
                        &sh.place_params,
                        &mut slot.place_obs,
                        &mut slot.place_curr_pts,
                        &mut slot.place_pnp_mask,
                    );
                    local_i += 1;
                    c_idx += nt;
                }
            }
        }
        PoolTaskKind::ViBaSchur => {
            let (c0, c1) = row_range(POOL_CHUNKS, nt, tid);
            let n_lm = sh.viba_lm_len;
            for chunk in c0..c1 {
                let (s0, s1) = row_range(n_lm, POOL_CHUNKS, chunk);
                if let Ok(mut slot_guard) = inner.slots[chunk].lock() {
                    let slot = &mut *slot_guard;
                    assemble_visual_schur_chunk(
                        &sh.viba_params,
                        &sh.viba_landmarks[s0..s1],
                        s0,
                        &mut slot.viba_s_mat,
                        &mut slot.viba_g_vec,
                        &mut slot.viba_records,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn replenish_stereo_landmarks(
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    candidates: &[Keypoint],
    rect_intr: PinholeRadTan,
    baseline_m: f64,
    stereo_cfg: crate::klt::StereoConfig,
    target_tracks: usize,
    min_track_spacing_px: f32,
    min_zncc: f32,
    t_wc: Pose3,
    kf_slot: Option<usize>,
    kf_id: u64,
    keyframes: &[crate::local_ba::KeyframeEntry; crate::local_ba::LOCAL_BA_MAX_KFS],
    landmarks: &mut [crate::local_ba::MapLandmark],
    cell_counts: &mut [u16; 48],
    disp_cache: &mut [Option<f64>],
    pool: Option<&crate::parallel::DeterministicPool>,
) -> usize {
    use crate::local_ba::{KfObservation, LOCAL_BA_MAX_KFS, MAX_MAP_LANDMARKS, MapLandmark};
    use crate::stereo_match::stereo_disparity_zncc_lr;

    let Some(right_img) = right_l0 else {
        return 0;
    };
    let (w, h, cols, rows) = (left_l0.width(), left_l0.height(), 8_usize, 6_usize);
    let target = target_tracks.min(MAX_MAP_LANDMARKS);
    let per_cell_cap = ((target / (cols * rows)) + 2) as u16;
    let min_dist_sq = min_track_spacing_px * min_track_spacing_px;
    cell_counts.fill(0);
    let mut active_count = 0_usize;
    for lm in landmarks.iter() {
        if !lm.active {
            continue;
        }
        active_count += 1;
        let cx = (((lm.last_u.max(0.0) as usize) * cols) / w).min(cols - 1);
        let cy = (((lm.last_v.max(0.0) as usize) * rows) / h).min(rows - 1);
        cell_counts[cy * cols + cx] = cell_counts[cy * cols + cx].saturating_add(1);
    }
    if active_count >= target {
        return 0;
    }
    // Pre-filter eligible candidates (cell cap + spacing vs existing tracks) before batch stereo
    // so multi-threaded mode computes ONLY needed disparities (eliminates 5-10x wasted stereo).
    let need = target - active_count;
    let batch_cap = (need * 4).clamp(24, 256).min(disp_cache.len());
    let mut elig_kps = [Keypoint {
        x: 0.0,
        y: 0.0,
        response: 0.0,
    }; 256];
    let mut elig_ci = [0_u16; 256];
    let mut elig_n = 0_usize;
    let mut batch_end_ci = candidates.len();
    for (ci, &kp) in candidates.iter().enumerate() {
        let cx = (((kp.x.max(0.0) as usize) * cols) / w).min(cols - 1);
        let cy = (((kp.y.max(0.0) as usize) * rows) / h).min(rows - 1);
        if cell_counts[cy * cols + cx] >= per_cell_cap {
            continue;
        }
        let mut too_close = false;
        for lm in landmarks.iter() {
            if !lm.active {
                continue;
            }
            let (dx, dy) = (lm.last_u - kp.x, lm.last_v - kp.y);
            if dx * dx + dy * dy < min_dist_sq {
                too_close = true;
                break;
            }
        }
        if too_close {
            continue;
        }
        elig_kps[elig_n] = kp;
        elig_ci[elig_n] = ci as u16;
        elig_n += 1;
        if elig_n >= batch_cap {
            batch_end_ci = ci + 1;
            break;
        }
    }
    if elig_n == 0 {
        return 0;
    }
    let has_batch = elig_n >= 16
        && pool.is_some_and(|p| {
            p.compute_stereo_disparities_batch(
                &elig_kps[..elig_n],
                stereo_cfg,
                min_zncc,
                &mut disp_cache[..elig_n],
            )
        });
    let f_b = rect_intr.fx() * baseline_m;
    let mut added = 0_usize;
    let mut free_cursor = 0_usize;
    let mut elig_cursor = 0_usize;
    for (ci, &kp) in candidates.iter().enumerate() {
        if active_count >= target {
            break;
        }
        let mut cached_disp: Option<Option<f64>> = None;
        if ci < batch_end_ci {
            if elig_cursor < elig_n && usize::from(elig_ci[elig_cursor]) == ci {
                if has_batch {
                    cached_disp = Some(disp_cache[elig_cursor]);
                }
                elig_cursor += 1;
            } else {
                continue;
            }
        }
        let cx = (((kp.x.max(0.0) as usize) * cols) / w).min(cols - 1);
        let cy = (((kp.y.max(0.0) as usize) * rows) / h).min(rows - 1);
        let cell = cy * cols + cx;
        if cell_counts[cell] >= per_cell_cap {
            continue;
        }
        let mut too_close = false;
        for lm in landmarks.iter() {
            if !lm.active {
                continue;
            }
            let (dx, dy) = (lm.last_u - kp.x, lm.last_v - kp.y);
            if dx * dx + dy * dy < min_dist_sq {
                too_close = true;
                break;
            }
        }
        if too_close {
            continue;
        }
        let disp_opt = cached_disp.unwrap_or_else(|| {
            stereo_disparity_zncc_lr(left_l0, right_img, kp.x, kp.y, None, stereo_cfg, min_zncc)
        });
        let Some(disp) = disp_opt else {
            continue;
        };
        let z = f_b / disp;
        if z < stereo_cfg.min_depth_m || z > stereo_cfg.max_depth_m {
            continue;
        }
        let px = (f64::from(kp.x) - rect_intr.cx()) * z / rect_intr.fx();
        let py = (f64::from(kp.y) - rect_intr.cy()) * z / rect_intr.fy();
        let world_pt = t_wc.transform_point(Point3::new(px, py, z));
        while free_cursor < MAX_MAP_LANDMARKS
            && (landmarks[free_cursor].active
                || landmarks[free_cursor].window_obs_count(keyframes) >= 2)
        {
            free_cursor += 1;
        }
        if free_cursor >= MAX_MAP_LANDMARKS {
            break;
        }
        let mut kf_obs = [KfObservation::default(); LOCAL_BA_MAX_KFS];
        if let Some(slot) = kf_slot {
            kf_obs[slot] = KfObservation {
                kf_id,
                u_left: f64::from(kp.x),
                v_left: f64::from(kp.y),
                u_right: f64::from(kp.x) - disp,
                has_stereo: true,
            };
        }
        landmarks[free_cursor] = MapLandmark {
            active: true,
            world_pt,
            last_u: kp.x,
            last_v: kp.y,
            last_response: kp.response,
            last_u_right: f64::from(kp.x) - disp,
            has_last_stereo: true,
            depth_var: (1.0 / f_b) * (1.0 / f_b) * 2.0,
            track_len: 1,
            world_map_id: u16::MAX,
            sba_lm_id: u16::MAX,
            is_anchored: false,
            kf_obs,
        };
        free_cursor += 1;
        cell_counts[cell] += 1;
        active_count += 1;
        added += 1;
    }
    added
}

pub(crate) const WM_VOXEL_BUCKETS: usize = 8192;
pub(crate) const WM_VOXEL_MASK: usize = WM_VOXEL_BUCKETS - 1;
pub(crate) const WM_VOXEL_INV_CELL: f64 = 1.0 / 0.08;

#[inline]
pub(crate) fn wm_voxel_hash(vx: i32, vy: i32, vz: i32) -> usize {
    let h = (vx as u32).wrapping_mul(73_856_093)
        ^ (vy as u32).wrapping_mul(19_349_663)
        ^ (vz as u32).wrapping_mul(83_492_791);
    (h as usize) & WM_VOXEL_MASK
}

/// Modal cluster host selection: picks the real historical host node supported by the
/// largest tight neighborhood (+/- 4 PG nodes), avoiding phantom averaged indices.
#[must_use]
pub(crate) fn select_modal_host_pg_node(host_ids: &[u16]) -> Option<usize> {
    let mut best_host = u16::MAX;
    let mut best_cluster = 0_usize;
    for &hi in host_ids {
        let mut cnt = 0_usize;
        for &hj in host_ids {
            if hj.abs_diff(hi) <= 4 {
                cnt += 1;
            }
        }
        if cnt > best_cluster || (cnt == best_cluster && hi < best_host) {
            best_cluster = cnt;
            best_host = hi;
        }
    }
    if best_cluster >= 5 && best_host != u16::MAX {
        Some(usize::from(best_host))
    } else {
        None
    }
}

/// Computes `(u_span, v_span)` across masked `StereoObservation` inliers.
#[must_use]
pub(crate) fn inlier_uv_span(obs: &[crate::pnp::StereoObservation], mask: &[u8]) -> (f64, f64) {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for (i, o) in obs.iter().enumerate() {
        if mask[i] != 0 {
            min_u = min_u.min(o.u_left);
            max_u = max_u.max(o.u_left);
            min_v = min_v.min(o.v_left);
            max_v = max_v.max(o.v_left);
        }
    }
    (max_u - min_u, max_v - min_v)
}
