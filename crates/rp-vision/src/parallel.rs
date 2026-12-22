use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use nalgebra::Point3;
use rp_domain::{BriefDescriptor, GrayImageBuf, Keypoint, MAX_KEYPOINTS};

use crate::klt::StereoConfig;
use crate::local_ba::{MAX_MAP_LANDMARKS, MapLandmark};
use crate::parallel_place::{MAX_PLACE_CANDS, PlaceCandVerified, PlaceVerifyParams};
pub use crate::parallel_vi::{KltTrackJob, TrackBatchParams, ViSchurParams, run_klt_stereo_slice};
use crate::parallel_world::SpinParkBarrier;
use crate::place_db::{MAX_PLACE_FEATS, MAX_QUERY_FEATS, PlaceKeyframe};
use crate::pnp::StereoObservation;
use crate::pyramid::PyramidHalfLevels;
use crate::undistort::{UndistortLut, remap_rows_into};
use crate::vi_ba::{VI_BA_MAX_DIM, ViLmRecord};
use crate::world_map::MAX_REOBS_CANDIDATES;

pub const POOL_CHUNKS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoolTaskKind {
    Idle,
    RectifyLeft,
    RectifyStereoPair,
    RectifyStereoPairAndL1,
    DownsampleL1,
    TrackKltStereo,
    Fast9Score,
    StereoDispBatch,
    ViBaSchur,
    BriefBatch,
    PlaceDbVerify,
    Shutdown,
}

#[derive(Debug)]
pub(crate) struct SharedReadState {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) left_lut: Option<UndistortLut>,
    pub(crate) right_lut: Option<UndistortLut>,
    pub(crate) raw_left: Vec<u8>,
    pub(crate) raw_right: Vec<u8>,
    pub(crate) prev_left_l0: GrayImageBuf,
    pub(crate) prev_left_half: PyramidHalfLevels,
    pub(crate) curr_left_l0: GrayImageBuf,
    pub(crate) curr_left_half: PyramidHalfLevels,
    pub(crate) curr_right_l0: GrayImageBuf,
    pub(crate) track_params: TrackBatchParams,
    pub(crate) fast_margin: usize,
    pub(crate) fast_thresh: i16,
    pub(crate) disp_kps: Vec<Keypoint>,
    pub(crate) disp_hints: Vec<Option<f64>>,
    pub(crate) disp_count: usize,
    pub(crate) disp_stereo_cfg: StereoConfig,
    pub(crate) disp_min_zncc: f32,
    pub(crate) viba_params: ViSchurParams,
    pub(crate) viba_landmarks: Vec<MapLandmark>,
    pub(crate) viba_lm_len: usize,
    pub(crate) brief_kps: Vec<Keypoint>,
    pub(crate) brief_count: usize,
    pub(crate) place_cands: Vec<PlaceKeyframe>,
    pub(crate) place_cand_kf_idxs: [usize; MAX_PLACE_CANDS],
    pub(crate) place_cand_count: usize,
    pub(crate) place_query_kps: Vec<Keypoint>,
    pub(crate) place_query_descs: Vec<BriefDescriptor>,
    pub(crate) place_query_n: usize,
    pub(crate) place_params: PlaceVerifyParams,
    pub(crate) place_left_l0: GrayImageBuf,
    pub(crate) place_right_l0: GrayImageBuf,
    pub(crate) place_use_frozen_imgs: bool,
    pub(crate) task: PoolTaskKind,
}

#[derive(Debug)]
pub(crate) struct WorkerSlot {
    pub(crate) stripe_pixels: Vec<u8>,
    pub(crate) stripe_right: Vec<u8>,
    pub(crate) stripe_l1: Vec<u8>,
    pub(crate) klt_jobs: Vec<KltTrackJob>,
    pub(crate) lm_valid_len: usize,
    pub(crate) tracked_count: usize,
    pub(crate) stereo_count: usize,
    pub(crate) blur_rescued_count: usize,
    pub(crate) stripe_fast_scores: Vec<u16>,
    pub(crate) disp_out: Vec<Option<f64>>,
    pub(crate) viba_s_mat: Vec<f64>,
    pub(crate) viba_g_vec: [f64; VI_BA_MAX_DIM],
    pub(crate) viba_records: Vec<ViLmRecord>,
    pub(crate) brief_out: Vec<BriefDescriptor>,
    pub(crate) place_obs: Vec<StereoObservation>,
    pub(crate) place_curr_pts: Vec<(Point3<f64>, Point3<f64>)>,
    pub(crate) place_pnp_mask: Vec<u8>,
    pub(crate) place_results: Vec<Result<PlaceCandVerified, u8>>,
}

impl WorkerSlot {
    fn new(width: usize, height: usize, num_threads: usize) -> Self {
        let nt = num_threads.max(1);
        let rows_cap = height.div_ceil(nt) + 2;
        let l1_w = (width / 2).max(1);
        let l1_h = (height / 2).max(1);
        let l1_rows_cap = l1_h.div_ceil(nt) + 2;
        let max_px_stripe = rows_cap * width;
        Self {
            stripe_pixels: vec![0_u8; max_px_stripe],
            stripe_right: vec![0_u8; max_px_stripe],
            stripe_l1: vec![0_u8; l1_rows_cap * l1_w],
            klt_jobs: vec![KltTrackJob::default(); MAX_MAP_LANDMARKS.div_ceil(nt) + 2],
            lm_valid_len: 0,
            tracked_count: 0,
            stereo_count: 0,
            blur_rescued_count: 0,
            stripe_fast_scores: vec![0_u16; max_px_stripe],
            disp_out: vec![None; MAX_KEYPOINTS],
            viba_s_mat: vec![0.0_f64; VI_BA_MAX_DIM * VI_BA_MAX_DIM],
            viba_g_vec: [0.0_f64; VI_BA_MAX_DIM],
            viba_records: Vec::with_capacity(MAX_MAP_LANDMARKS),
            brief_out: vec![BriefDescriptor::default(); MAX_REOBS_CANDIDATES],
            place_obs: Vec::with_capacity(MAX_PLACE_FEATS),
            place_curr_pts: Vec::with_capacity(MAX_PLACE_FEATS),
            place_pnp_mask: vec![0_u8; MAX_PLACE_FEATS],
            place_results: vec![Err(0); MAX_PLACE_CANDS.div_ceil(nt)],
        }
    }
}

pub(crate) struct PoolInner {
    pub(crate) num_threads: usize,
    pub(crate) shared: RwLock<SharedReadState>,
    pub(crate) slots: [Mutex<WorkerSlot>; POOL_CHUNKS],
    pub(crate) start_barrier: SpinParkBarrier,
    pub(crate) done_barrier: SpinParkBarrier,
    pub(crate) shutting_down: AtomicBool,
    pub(crate) active_task_gen: AtomicUsize,
}

/// Pure-stdlib, `#![forbid(unsafe_code)]`, strict **0 blocks / 0 bytes** (`dhat 0.3.3`)
/// deterministic multi-core worker pool.
///
/// Guarantees:
/// 1. Pre-spawns `num_threads - 1` persistent OS threads and pre-allocates all stripe, landmark,
///    FAST-9, stereo disparity, and VI-BA Schur buffers ONCE at construction (`PerceptionGraph::build`).
/// 2. Always reduces results in fixed `0 -> 1 -> 2 -> 3` chunk order (identical IEEE-754 tree
///    across 1, 2, 3, and 4 threads), guaranteeing bit-exact `SHA-256(1T) == SHA-256(4T)`.
pub struct DeterministicPool {
    num_threads: usize,
    pub(crate) inner: Option<Arc<PoolInner>>,
    pub(crate) workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for DeterministicPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeterministicPool")
            .field("num_threads", &self.num_threads)
            .field("worker_threads", &self.workers.len())
            .finish_non_exhaustive()
    }
}

impl Drop for DeterministicPool {
    fn drop(&mut self) {
        if let Some(ref inner) = self.inner {
            inner.shutting_down.store(true, Ordering::Release);
            if let Ok(mut sh) = inner.shared.write() {
                sh.task = PoolTaskKind::Shutdown;
            }
            inner.start_barrier.wait();
            for handle in self.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

impl DeterministicPool {
    #[must_use]
    pub fn new(num_threads: usize, width: usize, height: usize) -> Self {
        let clamped = num_threads.clamp(1, POOL_CHUNKS);
        if clamped <= 1 {
            return Self {
                num_threads: 1,
                inner: None,
                workers: Vec::new(),
            };
        }

        let w = width.max(16);
        let h = height.max(16);
        let empty_img = || GrayImageBuf::new(w, h).unwrap_or_else(|_| unreachable!());
        let empty_pyr = || PyramidHalfLevels::new(w, h).unwrap_or_else(|_| unreachable!());

        let shared = SharedReadState {
            width: w,
            height: h,
            left_lut: None,
            right_lut: None,
            raw_left: vec![0_u8; w * h],
            raw_right: vec![0_u8; w * h],
            prev_left_l0: empty_img(),
            prev_left_half: empty_pyr(),
            curr_left_l0: empty_img(),
            curr_left_half: empty_pyr(),
            curr_right_l0: empty_img(),
            track_params: TrackBatchParams::default(),
            fast_margin: 15,
            fast_thresh: 20,
            disp_kps: vec![
                Keypoint {
                    x: 0.0,
                    y: 0.0,
                    response: 0.0
                };
                MAX_KEYPOINTS
            ],
            disp_hints: vec![None; MAX_KEYPOINTS],
            disp_count: 0,
            disp_stereo_cfg: StereoConfig::default(),
            disp_min_zncc: 0.78,
            viba_params: ViSchurParams::default(),
            viba_landmarks: vec![MapLandmark::default(); MAX_MAP_LANDMARKS],
            viba_lm_len: 0,
            brief_kps: vec![
                Keypoint {
                    x: 0.0,
                    y: 0.0,
                    response: 0.0
                };
                MAX_REOBS_CANDIDATES
            ],
            brief_count: 0,
            place_cands: vec![PlaceKeyframe::default(); MAX_PLACE_CANDS],
            place_cand_kf_idxs: [0; MAX_PLACE_CANDS],
            place_cand_count: 0,
            place_query_kps: vec![
                Keypoint {
                    x: 0.0,
                    y: 0.0,
                    response: 0.0,
                };
                MAX_QUERY_FEATS
            ],
            place_query_descs: vec![BriefDescriptor::default(); MAX_QUERY_FEATS],
            place_query_n: 0,
            place_params: PlaceVerifyParams::default(),
            place_left_l0: empty_img(),
            place_right_l0: empty_img(),
            place_use_frozen_imgs: false,
            task: PoolTaskKind::Idle,
        };

        let inner = Arc::new(PoolInner {
            num_threads: clamped,
            shared: RwLock::new(shared),
            slots: [
                Mutex::new(WorkerSlot::new(w, h, clamped)),
                Mutex::new(WorkerSlot::new(w, h, clamped)),
                Mutex::new(WorkerSlot::new(w, h, clamped)),
                Mutex::new(WorkerSlot::new(w, h, clamped)),
            ],
            start_barrier: SpinParkBarrier::new(clamped, 512),
            done_barrier: SpinParkBarrier::new(clamped, 512),
            shutting_down: AtomicBool::new(false),
            active_task_gen: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(clamped - 1);
        for worker_id in 1..clamped {
            let shared_arc = Arc::clone(&inner);
            if let Ok(handle) = thread::Builder::new()
                .name(format!("rp-det-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_id, &shared_arc))
            {
                workers.push(handle);
            }
        }

        if workers.len() != clamped - 1 {
            inner.shutting_down.store(true, Ordering::Release);
            return Self {
                num_threads: 1,
                inner: None,
                workers: Vec::new(),
            };
        }

        if let Ok(mut sh) = inner.shared.write() {
            sh.task = PoolTaskKind::Idle;
        }
        inner.start_barrier.wait();
        inner.done_barrier.wait();

        Self {
            num_threads: clamped,
            inner: Some(inner),
            workers,
        }
    }

    #[must_use]
    pub fn auto_detect(width: usize, height: usize) -> Self {
        let avail = thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let target = if avail >= 4 { 4 } else { avail };
        Self::new(target, width, height)
    }

    #[must_use]
    pub const fn single_threaded() -> Self {
        Self {
            num_threads: 1,
            inner: None,
            workers: Vec::new(),
        }
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn set_luts(&self, left_lut: UndistortLut, right_lut: Option<UndistortLut>) {
        if let Some(ref inner) = self.inner
            && let Ok(mut sh) = inner.shared.write()
        {
            sh.left_lut = Some(left_lut);
            sh.right_lut = right_lut;
        }
    }

    pub fn ping_zero_alloc(&self) {
        if let Some(ref inner) = self.inner {
            if let Ok(mut sh) = inner.shared.write() {
                sh.task = PoolTaskKind::Idle;
            }
            inner.active_task_gen.fetch_add(1, Ordering::AcqRel);
            inner.start_barrier.wait();
            inner.done_barrier.wait();
        }
    }

    /// Fused L2-cache-hot stereo rectification + `L1` downsampling in a single barrier dispatch
    /// (cuts 2 barriers to 1 and downsamples each stripe directly from L1/L2 cache; bit-exact).
    #[allow(clippy::too_many_arguments)]
    pub fn rectify_and_pyramid_stereo_pair(
        &self,
        left_lut: &UndistortLut,
        right_lut: &UndistortLut,
        left_src: &[u8],
        right_src: Option<&[u8]>,
        left_dst: &mut GrayImageBuf,
        right_dst: &mut GrayImageBuf,
        dst_half: &mut PyramidHalfLevels,
    ) {
        let Some(ref inner) = self.inner else {
            let h = left_lut.height();
            remap_rows_into(left_lut, left_src, 0, h, left_dst.as_mut_slice());
            if let Some(rsrc) = right_src {
                remap_rows_into(right_lut, rsrc, 0, h, right_dst.as_mut_slice());
            }
            dst_half.build_from_l0(left_dst);
            return;
        };
        crate::parallel_vi::run_fused_rectify_pyramid(
            inner,
            (left_lut, right_lut),
            (left_src, right_src),
            (left_dst, right_dst),
            dst_half,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rectify_stereo_pair(
        &self,
        left_lut: &UndistortLut,
        right_lut: &UndistortLut,
        left_src: &[u8],
        right_src: Option<&[u8]>,
        left_dst: &mut GrayImageBuf,
        right_dst: &mut GrayImageBuf,
    ) {
        let Some(ref inner) = self.inner else {
            let h = left_lut.height();
            remap_rows_into(left_lut, left_src, 0, h, left_dst.as_mut_slice());
            if let Some(rsrc) = right_src {
                remap_rows_into(right_lut, rsrc, 0, h, right_dst.as_mut_slice());
            }
            return;
        };

        let w = left_lut.width();
        let h = left_lut.height();
        let has_right = right_src.is_some();
        if let Ok(mut sh) = inner.shared.write() {
            if sh.raw_left.len() != left_src.len() {
                drop(sh);
                remap_rows_into(left_lut, left_src, 0, h, left_dst.as_mut_slice());
                if let Some(rsrc) = right_src {
                    remap_rows_into(right_lut, rsrc, 0, h, right_dst.as_mut_slice());
                }
                return;
            }
            sh.raw_left.copy_from_slice(left_src);
            if let Some(rsrc) = right_src {
                sh.raw_right.copy_from_slice(rsrc);
                sh.task = PoolTaskKind::RectifyStereoPair;
            } else {
                sh.task = PoolTaskKind::RectifyLeft;
            }
        }

        inner.start_barrier.wait();
        run_chunk_work(0, inner);
        inner.done_barrier.wait();

        let l_out = left_dst.as_mut_slice();
        let r_out = right_dst.as_mut_slice();
        if let Ok(mut sh_guard) = inner.shared.write() {
            let sh = &mut *sh_guard;
            std::mem::swap(&mut sh.prev_left_l0, &mut sh.curr_left_l0);
            let sh_l = sh.curr_left_l0.as_mut_slice();
            let sh_r = sh.curr_right_l0.as_mut_slice();
            for tid in 0..inner.num_threads {
                let (y0, y1) = row_range(h, inner.num_threads, tid);
                if let Ok(slot) = inner.slots[tid].lock() {
                    let px_len = (y1 - y0) * w;
                    let src_l = &slot.stripe_pixels[..px_len];
                    l_out[y0 * w..y1 * w].copy_from_slice(src_l);
                    sh_l[y0 * w..y1 * w].copy_from_slice(src_l);
                    if has_right {
                        let src_r = &slot.stripe_right[..px_len];
                        r_out[y0 * w..y1 * w].copy_from_slice(src_r);
                        sh_r[y0 * w..y1 * w].copy_from_slice(src_r);
                    }
                }
            }
        }
    }

    pub fn build_pyramid(&self, l0: &GrayImageBuf, dst_half: &mut PyramidHalfLevels) {
        let Some(ref inner) = self.inner else {
            dst_half.build_from_l0(l0);
            return;
        };

        if let Ok(mut sh) = inner.shared.write() {
            if sh.curr_left_l0.as_slice().len() != l0.as_slice().len() {
                drop(sh);
                dst_half.build_from_l0(l0);
                return;
            }
            sh.task = PoolTaskKind::DownsampleL1;
        }

        inner.start_barrier.wait();
        run_chunk_work(0, inner);
        inner.done_barrier.wait();

        let dw = dst_half.l1.width();
        let dh = dst_half.l1.height();
        if let Ok(mut sh_guard) = inner.shared.write() {
            let sh = &mut *sh_guard;
            std::mem::swap(&mut sh.prev_left_half, &mut sh.curr_left_half);
            let l1_out = dst_half.l1.as_mut_slice();
            let sh_l1 = sh.curr_left_half.l1.as_mut_slice();
            for tid in 0..inner.num_threads {
                let (y0, y1) = row_range(dh, inner.num_threads, tid);
                if let Ok(slot) = inner.slots[tid].lock() {
                    let len = (y1 - y0) * dw;
                    let src = &slot.stripe_l1[..len];
                    l1_out[y0 * dw..y1 * dw].copy_from_slice(src);
                    sh_l1[y0 * dw..y1 * dw].copy_from_slice(src);
                }
            }
            crate::pyramid::downsample_2x(&dst_half.l1, &mut dst_half.l2);
            crate::pyramid::downsample_2x(&dst_half.l2, &mut dst_half.l3);
            sh.curr_left_half
                .l2
                .as_mut_slice()
                .copy_from_slice(dst_half.l2.as_slice());
            sh.curr_left_half
                .l3
                .as_mut_slice()
                .copy_from_slice(dst_half.l3.as_slice());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn track_klt_and_stereo(
        &self,
        prev_left_l0: &GrayImageBuf,
        prev_left_half: &PyramidHalfLevels,
        curr_left_l0: &GrayImageBuf,
        curr_left_half: &PyramidHalfLevels,
        curr_right_l0: Option<&GrayImageBuf>,
        params: TrackBatchParams,
        landmarks: &mut [MapLandmark],
    ) -> (usize, usize, usize) {
        let Some(ref inner) = self.inner else {
            return run_klt_stereo_slice(
                prev_left_l0,
                prev_left_half,
                curr_left_l0,
                curr_left_half,
                curr_right_l0,
                params,
                landmarks,
            );
        };

        let mut active_n = 0_usize;
        for lm in landmarks.iter() {
            if lm.active {
                active_n += 1;
            }
        }
        if active_n < 48 {
            return run_klt_stereo_slice(
                prev_left_l0,
                prev_left_half,
                curr_left_l0,
                curr_left_half,
                curr_right_l0,
                params,
                landmarks,
            );
        }

        let size_mismatch = inner
            .shared
            .read()
            .is_ok_and(|sh| sh.curr_left_l0.as_slice().len() != curr_left_l0.as_slice().len());
        if size_mismatch {
            return run_klt_stereo_slice(
                prev_left_l0,
                prev_left_half,
                curr_left_l0,
                curr_left_half,
                curr_right_l0,
                params,
                landmarks,
            );
        }
        crate::parallel_vi::run_balanced_klt_dispatch(inner, &params, active_n, landmarks)
    }

    /// Parallelizes FAST-9 corner scoring directly on cached `curr_left_l0` (zero image copy,
    /// truncation-free per-pixel stripe scores guaranteeing bit-exact `1T == 2T == 4T` even when
    /// 100% of pixels are corners).
    pub fn score_fast9_cached(
        &self,
        w: usize,
        h: usize,
        margin: usize,
        thresh: i16,
        fast_scores: &mut [u16],
    ) {
        let Some(ref inner) = self.inner else {
            return;
        };
        if let Ok(mut sh) = inner.shared.write() {
            if sh.width != w || sh.height != h {
                return;
            }
            sh.fast_margin = margin;
            sh.fast_thresh = thresh;
            sh.task = PoolTaskKind::Fast9Score;
        }

        inner.start_barrier.wait();
        run_chunk_work(0, inner);
        inner.done_barrier.wait();

        let active_rows = h.saturating_sub(2 * margin);
        for tid in 0..inner.num_threads {
            let (r0, r1) = row_range(active_rows, inner.num_threads, tid);
            let y0 = margin + r0;
            let y1 = margin + r1;
            let px_len = (y1 - y0) * w;
            if px_len == 0 {
                continue;
            }
            if let Ok(slot) = inner.slots[tid].lock() {
                fast_scores[y0 * w..y1 * w].copy_from_slice(&slot.stripe_fast_scores[..px_len]);
            }
        }
    }

    /// Parallelizes full-epipolar ZNCC stereo disparity matching across `kps` directly on cached
    /// `curr_left_l0` and `curr_right_l0` (`0` image copies, `0` heap allocs, bit-exact parity).
    pub fn compute_stereo_disparities_batch(
        &self,
        kps: &[Keypoint],
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        out_disps: &mut [Option<f64>],
    ) -> bool {
        self.compute_stereo_disparities_hinted_batch(kps, None, stereo_cfg, min_zncc, out_disps)
    }

    pub fn compute_stereo_disparities_hinted_batch(
        &self,
        kps: &[Keypoint],
        hints: Option<&[Option<f64>]>,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        out_disps: &mut [Option<f64>],
    ) -> bool {
        let Some(ref inner) = self.inner else {
            return false;
        };
        let n = kps.len().min(MAX_KEYPOINTS).min(out_disps.len());
        if n < 64 {
            return false;
        }
        if let Ok(mut sh) = inner.shared.write() {
            sh.place_use_frozen_imgs = false;
            sh.disp_kps[..n].copy_from_slice(&kps[..n]);
            if let Some(h_slice) = hints {
                let hn = n.min(h_slice.len());
                sh.disp_hints[..hn].copy_from_slice(&h_slice[..hn]);
                sh.disp_hints[hn..n].fill(None);
            } else {
                sh.disp_hints[..n].fill(None);
            }
            sh.disp_count = n;
            sh.disp_stereo_cfg = stereo_cfg;
            sh.disp_min_zncc = min_zncc;
            sh.task = PoolTaskKind::StereoDispBatch;
        }

        inner.start_barrier.wait();
        run_chunk_work(0, inner);
        inner.done_barrier.wait();

        let nt = inner.num_threads;
        for tid in 0..nt {
            let (s0, s1) = row_range(n, nt, tid);
            if let Ok(slot) = inner.slots[tid].lock() {
                out_disps[s0..s1].copy_from_slice(&slot.disp_out[..s1 - s0]);
            }
        }
        true
    }

    /// Parallelizes 256-bit `3x3`-smoothed rBRIEF descriptor extraction directly on cached
    /// `curr_left_l0` (`0` image copies, `0` heap allocs, bit-exact `1T==2T==4T`).
    pub fn compute_brief_batch(&self, kps: &[Keypoint], out_descs: &mut [BriefDescriptor]) -> bool {
        let Some(ref inner) = self.inner else {
            return false;
        };
        let n = kps.len().min(MAX_REOBS_CANDIDATES).min(out_descs.len());
        if n < 96 {
            return false;
        }
        if let Ok(mut sh) = inner.shared.write() {
            sh.place_use_frozen_imgs = false;
            sh.brief_kps[..n].copy_from_slice(&kps[..n]);
            sh.brief_count = n;
            sh.task = PoolTaskKind::BriefBatch;
        }
        inner.start_barrier.wait();
        run_chunk_work(0, inner);
        inner.done_barrier.wait();

        let nt = inner.num_threads;
        for tid in 0..nt {
            let (s0, s1) = row_range(n, nt, tid);
            if let Ok(slot) = inner.slots[tid].lock() {
                out_descs[s0..s1].copy_from_slice(&slot.brief_out[..s1 - s0]);
            }
        }
        true
    }

    /// Parallelizes visual Schur-complement normal-equation assembly using a fixed 4-chunk
    /// reduction tree (`chunk 0 + 1 + 2 + 3`) guaranteeing 0-ULP IEEE-754 bit-exact parity
    /// across `1, 2, 3, 4` threads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_vi_schur_fixed4(
        &self,
        params: &ViSchurParams,
        landmarks: &[MapLandmark],
        out_s_mat: &mut [f64],
        out_g_vec: &mut [f64; VI_BA_MAX_DIM],
        out_records: &mut Vec<ViLmRecord>,
        tmp_s_mat: &mut [f64],
        tmp_g_vec: &mut [f64; VI_BA_MAX_DIM],
        tmp_records: &mut Vec<ViLmRecord>,
    ) {
        let Some(ref inner) = self.inner else {
            crate::parallel_vi::assemble_vi_schur_fixed4_single(
                params,
                landmarks,
                out_s_mat,
                out_g_vec,
                out_records,
                tmp_s_mat,
                tmp_g_vec,
                tmp_records,
            );
            return;
        };

        let n_lm = landmarks.len().min(MAX_MAP_LANDMARKS);
        let dim = params.dim;
        let pose_dim = params.kf_n * 6;
        if let Ok(mut sh) = inner.shared.write() {
            sh.viba_params = *params;
            sh.viba_landmarks[..n_lm].copy_from_slice(&landmarks[..n_lm]);
            sh.viba_lm_len = n_lm;
            sh.task = PoolTaskKind::ViBaSchur;
        }

        inner.start_barrier.wait();
        run_chunk_work(0, inner);
        inner.done_barrier.wait();

        for chunk in 0..POOL_CHUNKS {
            if let Ok(slot) = inner.slots[chunk].lock() {
                for r in 0..pose_dim {
                    let dst_row = &mut out_s_mat[r * dim..r * dim + pose_dim];
                    let src_row = &slot.viba_s_mat[r * pose_dim..r * pose_dim + pose_dim];
                    for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                        *dst += src;
                    }
                }
                for (dst, &src) in out_g_vec[..pose_dim]
                    .iter_mut()
                    .zip(slot.viba_g_vec[..pose_dim].iter())
                {
                    *dst += src;
                }
                for &rec in &slot.viba_records {
                    if out_records.len() < MAX_MAP_LANDMARKS {
                        out_records.push(rec);
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) const fn row_range(total: usize, parts: usize, idx: usize) -> (usize, usize) {
    let start = (idx * total) / parts;
    let end = ((idx + 1) * total) / parts;
    (start, end)
}

fn worker_loop(worker_id: usize, inner: &Arc<PoolInner>) {
    loop {
        inner.start_barrier.wait();
        if inner.shutting_down.load(Ordering::Acquire) {
            return;
        }
        run_chunk_work(worker_id, inner);
        inner.done_barrier.wait();
    }
}

fn run_chunk_work(tid: usize, inner: &PoolInner) {
    crate::parallel_world::run_pool_chunk_work(tid, inner);
}
