use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{GrayImageBuf, PinholeRadTan, Pose3};

use crate::global_ba::warp_point_by_rotation;
use crate::klt::{KltConfig, StereoConfig};
use crate::local_ba::{
    KeyframeEntry, LOCAL_BA_MAX_KFS, LocalBaConfig, MAX_MAP_LANDMARKS, MapLandmark,
};
use crate::pyramid::{PyramidHalfLevels, track_point_pyramidal_fb_warped};
use crate::stereo_match::stereo_disparity_zncc_lr;
use crate::vi_ba::{VI_BA_MAX_DIM, ViLmRecord};

pub(crate) fn run_fused_rectify_pyramid(
    inner: &crate::parallel::PoolInner,
    luts: (
        &crate::undistort::UndistortLut,
        &crate::undistort::UndistortLut,
    ),
    srcs: (&[u8], Option<&[u8]>),
    dsts: (&mut GrayImageBuf, &mut GrayImageBuf),
    dst_half: &mut PyramidHalfLevels,
) {
    use crate::parallel::{PoolTaskKind, row_range};
    use crate::undistort::remap_rows_into;

    let (left_lut, right_lut) = luts;
    let (left_src, right_src) = srcs;
    let (left_dst, right_dst) = dsts;

    let w = left_lut.width();
    let h = left_lut.height();
    let dw = dst_half.l1.width();
    let dh = dst_half.l1.height();
    let has_right = right_src.is_some();
    if let Ok(mut sh) = inner.shared.write() {
        if sh.raw_left.len() != left_src.len() {
            drop(sh);
            remap_rows_into(left_lut, left_src, 0, h, left_dst.as_mut_slice());
            if let Some(rsrc) = right_src {
                remap_rows_into(right_lut, rsrc, 0, h, right_dst.as_mut_slice());
            }
            dst_half.build_from_l0(left_dst);
            return;
        }
        sh.raw_left.copy_from_slice(left_src);
        if let Some(rsrc) = right_src {
            sh.raw_right.copy_from_slice(rsrc);
        }
        sh.track_params.has_right = has_right;
        sh.task = PoolTaskKind::RectifyStereoPairAndL1;
    }
    inner.start_barrier.wait();
    crate::parallel_world::run_pool_chunk_work(0, inner);
    inner.done_barrier.wait();

    let l_out = left_dst.as_mut_slice();
    let r_out = right_dst.as_mut_slice();
    let l1_out = dst_half.l1.as_mut_slice();
    if let Ok(mut sh_guard) = inner.shared.write() {
        let sh = &mut *sh_guard;
        std::mem::swap(&mut sh.prev_left_l0, &mut sh.curr_left_l0);
        std::mem::swap(&mut sh.prev_left_half, &mut sh.curr_left_half);
        let sh_l = sh.curr_left_l0.as_mut_slice();
        let sh_r = sh.curr_right_l0.as_mut_slice();
        let sh_l1 = sh.curr_left_half.l1.as_mut_slice();
        let nt = inner.num_threads;
        for tid in 0..nt {
            let (hy0, hy1) = row_range(dh, nt, tid);
            let y0 = 2 * hy0;
            let y1 = if tid + 1 == nt { h } else { (2 * hy1).min(h) };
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
                let l1_len = (hy1 - hy0) * dw;
                let src_l1 = &slot.stripe_l1[..l1_len];
                l1_out[hy0 * dw..hy1 * dw].copy_from_slice(src_l1);
                sh_l1[hy0 * dw..hy1 * dw].copy_from_slice(src_l1);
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

pub(crate) fn run_balanced_klt_dispatch(
    inner: &crate::parallel::PoolInner,
    params: &TrackBatchParams,
    active_n: usize,
    landmarks: &mut [MapLandmark],
) -> (usize, usize, usize) {
    use crate::parallel::{PoolTaskKind, row_range};

    let nt = inner.num_threads;
    if let Ok(mut sh) = inner.shared.write() {
        sh.track_params = *params;
        sh.task = PoolTaskKind::TrackKltStereo;
    }
    let mut cur_tid = 0_usize;
    let mut next_bound = row_range(active_n, nt, 0).1;
    let mut active_seen = 0_usize;
    for tid in 0..nt {
        if let Ok(mut slot) = inner.slots[tid].lock() {
            slot.lm_valid_len = 0;
            slot.tracked_count = 0;
            slot.stereo_count = 0;
            slot.blur_rescued_count = 0;
        }
    }
    let mut slot_guard = inner.slots[0].lock().ok();
    for (idx, lm) in landmarks.iter().enumerate() {
        if !lm.active {
            continue;
        }
        while cur_tid + 1 < nt && active_seen >= next_bound {
            cur_tid += 1;
            next_bound = row_range(active_n, nt, cur_tid).1;
            slot_guard = inner.slots[cur_tid].lock().ok();
        }
        if let Some(ref mut slot) = slot_guard {
            let pos = slot.lm_valid_len;
            slot.klt_jobs[pos] = KltTrackJob {
                lm_idx: idx as u16,
                active: true,
                has_last_stereo: lm.has_last_stereo,
                last_u: lm.last_u,
                last_v: lm.last_v,
                track_len: lm.track_len,
                last_u_right: lm.last_u_right,
                world_pt: lm.world_pt,
            };
            slot.lm_valid_len = pos + 1;
        }
        active_seen += 1;
    }
    drop(slot_guard);

    inner.start_barrier.wait();
    crate::parallel_world::run_pool_chunk_work(0, inner);
    inner.done_barrier.wait();

    let mut total_tracked = 0_usize;
    let mut total_stereo = 0_usize;
    let mut total_blur_rescued = 0_usize;
    for tid in 0..nt {
        if let Ok(slot) = inner.slots[tid].lock() {
            for job in &slot.klt_jobs[..slot.lm_valid_len] {
                let lm = &mut landmarks[usize::from(job.lm_idx)];
                lm.active = job.active;
                lm.last_u = job.last_u;
                lm.last_v = job.last_v;
                lm.track_len = job.track_len;
                lm.has_last_stereo = job.has_last_stereo;
                lm.last_u_right = job.last_u_right;
            }
            total_tracked += slot.tracked_count;
            total_stereo += slot.stereo_count;
            total_blur_rescued += slot.blur_rescued_count;
        }
    }
    (total_tracked, total_stereo, total_blur_rescued)
}

/// Single-threaded exact 4-chunk VI-BA Schur reduction matching multi-threaded
/// `DeterministicPool::assemble_vi_schur_fixed4` bit-for-bit to 0 ULPs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_vi_schur_fixed4_single(
    params: &ViSchurParams,
    landmarks: &[MapLandmark],
    out_s_mat: &mut [f64],
    out_g_vec: &mut [f64; VI_BA_MAX_DIM],
    out_records: &mut Vec<ViLmRecord>,
    tmp_s_mat: &mut [f64],
    tmp_g_vec: &mut [f64; VI_BA_MAX_DIM],
    tmp_records: &mut Vec<ViLmRecord>,
) {
    let n_lm = landmarks.len().min(MAX_MAP_LANDMARKS);
    let dim = params.dim;
    let pose_dim = params.kf_n * 6;
    for chunk in 0..crate::parallel::POOL_CHUNKS {
        let s0 = (chunk * n_lm) / crate::parallel::POOL_CHUNKS;
        let s1 = ((chunk + 1) * n_lm) / crate::parallel::POOL_CHUNKS;
        assemble_visual_schur_chunk(
            params,
            &landmarks[s0..s1],
            s0,
            tmp_s_mat,
            tmp_g_vec,
            tmp_records,
        );
        for r in 0..pose_dim {
            let dst_row = &mut out_s_mat[r * dim..r * dim + pose_dim];
            let src_row = &tmp_s_mat[r * pose_dim..r * pose_dim + pose_dim];
            for (dst, &src) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst += src;
            }
        }
        for (dst, &src) in out_g_vec[..pose_dim]
            .iter_mut()
            .zip(tmp_g_vec[..pose_dim].iter())
        {
            *dst += src;
        }
        for &rec in tmp_records.iter() {
            if out_records.len() < MAX_MAP_LANDMARKS {
                out_records.push(rec);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TrackBatchParams {
    pub rect_intr: PinholeRadTan,
    pub baseline_m: f64,
    pub pred_t_cw: Pose3,
    pub delta_r_curr_from_prev: Matrix3<f64>,
    pub bwd_rot_warp: Option<(PinholeRadTan, Matrix3<f64>)>,
    pub eff_klt_cfg: KltConfig,
    pub stereo_cfg: StereoConfig,
    pub min_zncc: f32,
    pub use_se23_init: bool,
    pub use_gyro_init: bool,
    pub has_right: bool,
    pub lm_count: usize,
    pub blur_min_disp_px: f32,
    pub vel_cam_m_s: [f64; 3],
    pub omega_cam_rad_s: [f64; 3],
    pub dt_sec: f64,
}

impl Default for TrackBatchParams {
    fn default() -> Self {
        Self {
            rect_intr: PinholeRadTan::euroc_cam0_default(),
            baseline_m: 0.11,
            pred_t_cw: Pose3::identity(),
            delta_r_curr_from_prev: Matrix3::identity(),
            bwd_rot_warp: None,
            eff_klt_cfg: KltConfig::default(),
            stereo_cfg: StereoConfig::default(),
            min_zncc: 0.78,
            use_se23_init: false,
            use_gyro_init: false,
            has_right: false,
            lm_count: 0,
            blur_min_disp_px: f32::INFINITY,
            vel_cam_m_s: [0.0; 3],
            omega_cam_rad_s: [0.0; 3],
            dt_sec: 0.05,
        }
    }
}

/// Compact 48-byte hot-path KLT + stereo tracking descriptor (replaces copying 592-byte
/// `MapLandmark` structs including unused 12-KF observation arrays across worker slots).
#[derive(Debug, Clone, Copy, Default)]
pub struct KltTrackJob {
    pub lm_idx: u16,
    pub active: bool,
    pub has_last_stereo: bool,
    pub last_u: f32,
    pub last_v: f32,
    pub track_len: u16,
    pub last_u_right: f64,
    pub world_pt: Point3<f64>,
}

/// Shared per-landmark 4-level FB KLT + epipolar stereo step (bit-exact across 1T..4T).
#[inline]
#[allow(clippy::too_many_arguments)]
fn step_single_klt_stereo(
    prev_left_l0: &GrayImageBuf,
    prev_left_half: &PyramidHalfLevels,
    curr_left_l0: &GrayImageBuf,
    curr_left_half: &PyramidHalfLevels,
    curr_right_l0: Option<&GrayImageBuf>,
    params: &TrackBatchParams,
    f_b: f64,
    world_pt: Point3<f64>,
    last_u: &mut f32,
    last_v: &mut f32,
    track_len: &mut u16,
    has_last_stereo: &mut bool,
    last_u_right: &mut f64,
) -> (bool, bool, bool) {
    let p_pred_blur = params.pred_t_cw.transform_point(world_pt);
    let (x_init, y_init) = if params.use_se23_init {
        let (rx, ry) = warp_point_by_rotation(
            params.rect_intr,
            &params.delta_r_curr_from_prev,
            *last_u,
            *last_v,
        );
        if p_pred_blur.z > 0.25
            && let Some((pu, pv)) = params.rect_intr.project_pinhole(p_pred_blur)
            && ((pu as f32 - rx).abs() + (pv as f32 - ry).abs()) < 96.0
        {
            (pu as f32, pv as f32)
        } else {
            (rx, ry)
        }
    } else if params.use_gyro_init {
        warp_point_by_rotation(
            params.rect_intr,
            &params.delta_r_curr_from_prev,
            *last_u,
            *last_v,
        )
    } else if let Some((pu, pv)) = params.rect_intr.project_pinhole(p_pred_blur) {
        (pu as f32, pv as f32)
    } else {
        (*last_u, *last_v)
    };

    let mut blur_rescued = false;
    let tracked_opt = track_point_pyramidal_fb_warped(
        prev_left_l0,
        prev_left_half,
        curr_left_l0,
        curr_left_half,
        *last_u,
        *last_v,
        x_init,
        y_init,
        params.bwd_rot_warp,
        params.eff_klt_cfg,
    )
    .or_else(|| {
        let kin =
            (params.blur_min_disp_px.is_finite()).then_some(crate::blur_klt::BlurKinematics {
                vel_cam_m_s: params.vel_cam_m_s,
                omega_cam_rad_s: params.omega_cam_rad_s,
                dt_sec: params.dt_sec,
                depth_z_m: p_pred_blur.z,
                intr: params.rect_intr,
            });
        let res = crate::blur_klt::track_point_forward_blur_rescue(
            prev_left_l0,
            prev_left_half,
            curr_left_l0,
            curr_left_half,
            *last_u,
            *last_v,
            x_init,
            y_init,
            crate::blur_klt::BlurKltParams {
                min_trigger_disp_px: params.blur_min_disp_px,
                kinematics: kin,
                ..crate::blur_klt::BlurKltParams::default()
            },
        );
        if res.is_some() {
            blur_rescued = true;
        }
        res
    });
    let Some((nx, ny)) = tracked_opt else {
        return (false, false, false);
    };

    *last_u = nx;
    *last_v = ny;
    *track_len = track_len.saturating_add(1);

    let disp_opt = if let Some(right_l0) = curr_right_l0 {
        let disp_hint = if p_pred_blur.z >= params.stereo_cfg.min_depth_m
            && p_pred_blur.z <= params.stereo_cfg.max_depth_m
        {
            Some(f_b / p_pred_blur.z)
        } else {
            None
        };
        stereo_disparity_zncc_lr(
            curr_left_l0,
            right_l0,
            nx,
            ny,
            disp_hint,
            params.stereo_cfg,
            params.min_zncc,
        )
    } else {
        None
    };
    if let Some(disp) = disp_opt {
        *has_last_stereo = true;
        *last_u_right = f64::from(nx) - disp;
        (true, true, blur_rescued)
    } else {
        *has_last_stereo = false;
        *last_u_right = 0.0;
        (true, false, blur_rescued)
    }
}

/// Executes compact `KltTrackJob` batch on a worker thread (perfectly balanced active landmarks,
/// 12x smaller per-landmark footprint, bit-exact parity with `run_klt_stereo_slice`).
pub fn run_klt_stereo_jobs(
    prev_left_l0: &GrayImageBuf,
    prev_left_half: &PyramidHalfLevels,
    curr_left_l0: &GrayImageBuf,
    curr_left_half: &PyramidHalfLevels,
    curr_right_l0: Option<&GrayImageBuf>,
    params: TrackBatchParams,
    jobs: &mut [KltTrackJob],
) -> (usize, usize, usize) {
    let f_b = params.rect_intr.fx() * params.baseline_m;
    let mut tracked_count = 0_usize;
    let mut stereo_count = 0_usize;
    let mut blur_rescued_count = 0_usize;
    for job in jobs.iter_mut() {
        let (ok, st, br) = step_single_klt_stereo(
            prev_left_l0,
            prev_left_half,
            curr_left_l0,
            curr_left_half,
            curr_right_l0,
            &params,
            f_b,
            job.world_pt,
            &mut job.last_u,
            &mut job.last_v,
            &mut job.track_len,
            &mut job.has_last_stereo,
            &mut job.last_u_right,
        );
        job.active = ok;
        if ok {
            tracked_count += 1;
            if st {
                stereo_count += 1;
            }
            if br {
                blur_rescued_count += 1;
            }
        }
    }
    (tracked_count, stereo_count, blur_rescued_count)
}

/// Core per-landmark 4-level FB KLT + full-epipolar stereo matching kernel.
/// Invoked identically by both single-threaded and multi-core paths for bit-exact parity.
pub fn run_klt_stereo_slice(
    prev_left_l0: &GrayImageBuf,
    prev_left_half: &PyramidHalfLevels,
    curr_left_l0: &GrayImageBuf,
    curr_left_half: &PyramidHalfLevels,
    curr_right_l0: Option<&GrayImageBuf>,
    params: TrackBatchParams,
    landmarks: &mut [MapLandmark],
) -> (usize, usize, usize) {
    let f_b = params.rect_intr.fx() * params.baseline_m;
    let mut tracked_count = 0_usize;
    let mut stereo_count = 0_usize;
    let mut blur_rescued_count = 0_usize;

    for lm in landmarks.iter_mut() {
        if !lm.active {
            continue;
        }
        let (ok, st, br) = step_single_klt_stereo(
            prev_left_l0,
            prev_left_half,
            curr_left_l0,
            curr_left_half,
            curr_right_l0,
            &params,
            f_b,
            lm.world_pt,
            &mut lm.last_u,
            &mut lm.last_v,
            &mut lm.track_len,
            &mut lm.has_last_stereo,
            &mut lm.last_u_right,
        );
        if !ok {
            lm.active = false;
            continue;
        }
        tracked_count += 1;
        if st {
            stereo_count += 1;
        }
        if br {
            blur_rescued_count += 1;
        }
    }

    (tracked_count, stereo_count, blur_rescued_count)
}

/// Dispatches KLT + stereo tracking to either the deterministic multi-core pool or the
/// bit-identical single-threaded slice, recording Lie-Blur frame statistics on `epipolar_so3`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_klt_stereo(
    pool: Option<&crate::parallel::DeterministicPool>,
    prev_left_l0: &GrayImageBuf,
    prev_left_half: &PyramidHalfLevels,
    curr_left_l0: &GrayImageBuf,
    curr_left_half: &PyramidHalfLevels,
    curr_right_l0: Option<&GrayImageBuf>,
    params: &TrackBatchParams,
    landmarks: &mut [MapLandmark],
    epipolar_so3: &mut crate::epipolar_manifold::So3EpipolarTracker,
) -> (usize, usize) {
    let (tr, st, br) = if let Some(p) = pool {
        p.track_klt_and_stereo(
            prev_left_l0,
            prev_left_half,
            curr_left_l0,
            curr_left_half,
            curr_right_l0,
            *params,
            landmarks,
        )
    } else {
        run_klt_stereo_slice(
            prev_left_l0,
            prev_left_half,
            curr_left_l0,
            curr_left_half,
            curr_right_l0,
            *params,
            landmarks,
        )
    };
    epipolar_so3.record_blur_frame(params.blur_min_disp_px.is_finite(), br);
    (tr, st)
}

/// Parameters for a deterministic visual Schur-complement landmark slice.
#[derive(Debug, Clone, Copy)]
pub struct ViSchurParams {
    pub keyframes: [KeyframeEntry; LOCAL_BA_MAX_KFS],
    pub active_kf_slots: [usize; LOCAL_BA_MAX_KFS],
    pub kf_ids: [u64; LOCAL_BA_MAX_KFS],
    pub kf_n: usize,
    pub intr: PinholeRadTan,
    pub baseline_m: f64,
    pub cfg: LocalBaConfig,
    pub lambda: f64,
    pub dim: usize,
}

impl Default for ViSchurParams {
    fn default() -> Self {
        Self {
            keyframes: [KeyframeEntry::default(); LOCAL_BA_MAX_KFS],
            active_kf_slots: [0; LOCAL_BA_MAX_KFS],
            kf_ids: [0; LOCAL_BA_MAX_KFS],
            kf_n: 0,
            intr: PinholeRadTan::euroc_cam0_default(),
            baseline_m: 0.11,
            cfg: LocalBaConfig::default(),
            lambda: 1e-2,
            dim: 0,
        }
    }
}

/// Evaluates visual Schur-complement normal equations `(H_pp - H_pl H_ll^-1 H_lp)` and gradient
/// for a contiguous landmark slice `landmarks[lm_offset .. lm_offset + slice.len()]` into a
/// caller-provided pre-allocated chunk buffer (`0` heap allocations).
///
/// Running 4 fixed chunks and summing chunk `0 + 1 + 2 + 3` in order produces bit-for-bit
/// identical IEEE-754 floating-point sums across 1, 2, 3, and 4 threads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_visual_schur_chunk(
    params: &ViSchurParams,
    landmarks: &[MapLandmark],
    lm_offset: usize,
    s_mat: &mut [f64],
    g_vec: &mut [f64; VI_BA_MAX_DIM],
    records: &mut Vec<ViLmRecord>,
) {
    let kf_n = params.kf_n;
    let pose_dim = kf_n * 6;
    let active_kf_slots = &params.active_kf_slots[..kf_n];
    let kf_ids = &params.kf_ids[..kf_n];
    let keyframes = &params.keyframes;
    let fx = params.intr.fx();
    let fy = params.intr.fy();
    let cx = params.intr.cx();
    let cy = params.intr.cy();
    let baseline_m = params.baseline_m;
    let cfg = params.cfg;
    let lambda = params.lambda;

    s_mat[..pose_dim * pose_dim].fill(0.0);
    g_vec[..pose_dim].fill(0.0);
    records.clear();

    for (local_i, lm) in landmarks.iter().enumerate() {
        if !lm.active && !lm.has_any_window_obs(keyframes) {
            continue;
        }
        let lm_idx = lm_offset + local_i;
        let mut h_ll = Matrix3::<f64>::zeros();
        let mut b_l = Vector3::<f64>::zeros();
        let mut obs_count = 0_usize;
        let mut pose_ords = [0_usize; LOCAL_BA_MAX_KFS];
        let mut h_pp_list = [SMatrix::<f64, 6, 6>::zeros(); LOCAL_BA_MAX_KFS];
        let mut b_p_list = [SVector::<f64, 6>::zeros(); LOCAL_BA_MAX_KFS];
        let mut h_pl_list = [SMatrix::<f64, 6, 3>::zeros(); LOCAL_BA_MAX_KFS];

        for (ord, &slot) in active_kf_slots.iter().enumerate() {
            let obs = lm.kf_obs[slot];
            if obs.kf_id == 0 || obs.kf_id != kf_ids[ord] {
                continue;
            }
            let t_cw: Pose3 = keyframes[slot].t_cw;
            let p_c = t_cw.transform_point(lm.world_pt);
            let max_z = if obs.has_stereo {
                cfg.max_depth_m * 1.5
            } else {
                cfg.max_depth_m * 4.5
            };
            if p_c.z <= cfg.min_depth_m || p_c.z > max_z {
                continue;
            }
            let (x, y, z) = (p_c.x, p_c.y, p_c.z);
            let inv_z = 1.0 / z;
            let inv_z2 = inv_z * inv_z;
            let ru = fx * x * inv_z + cx - obs.u_left;
            let rv = fy * y * inv_z + cy - obs.v_left;
            let (err, rur) = if obs.has_stereo {
                let r = fx * (x - baseline_m) * inv_z + cx - obs.u_right;
                ((ru * ru + rv * rv + r * r).sqrt(), r)
            } else {
                ((ru * ru + rv * rv).sqrt(), 0.0)
            };
            if err > cfg.outlier_px {
                continue;
            }
            let w = if err <= cfg.huber_delta_px {
                1.0
            } else {
                cfg.huber_delta_px / err
            };
            let r_cw = t_cw.rotation_matrix();
            let jl_u = r_cw.transpose() * Vector3::new(fx * inv_z, 0.0, -fx * x * inv_z2);
            let jl_v = r_cw.transpose() * Vector3::new(0.0, fy * inv_z, -fy * y * inv_z2);
            let jp_u = SVector::<f64, 6>::from_column_slice(&[
                -fx * x * y * inv_z2,
                fx * (1.0 + x * x * inv_z2),
                -fx * y * inv_z,
                fx * inv_z,
                0.0,
                -fx * x * inv_z2,
            ]);
            let jp_v = SVector::<f64, 6>::from_column_slice(&[
                -fy * (1.0 + y * y * inv_z2),
                fy * x * y * inv_z2,
                fy * x * inv_z,
                0.0,
                fy * inv_z,
                -fy * y * inv_z2,
            ]);

            h_ll += (jl_u * jl_u.transpose() + jl_v * jl_v.transpose()) * w;
            b_l += (jl_u * ru + jl_v * rv) * w;
            let mut h_pp = (jp_u * jp_u.transpose() + jp_v * jp_v.transpose()) * w;
            let mut b_p = (jp_u * ru + jp_v * rv) * w;
            let mut h_pl = (jp_u * jl_u.transpose() + jp_v * jl_v.transpose()) * w;

            if obs.has_stereo {
                let x_r = x - baseline_m;
                let jl_ur = r_cw.transpose() * Vector3::new(fx * inv_z, 0.0, -fx * x_r * inv_z2);
                let jp_ur = SVector::<f64, 6>::from_column_slice(&[
                    -fx * x_r * y * inv_z2,
                    fx * (1.0 + x * x_r * inv_z2),
                    -fx * y * inv_z,
                    fx * inv_z,
                    0.0,
                    -fx * x_r * inv_z2,
                ]);
                h_ll += (jl_ur * jl_ur.transpose()) * w;
                b_l += (jl_ur * rur) * w;
                h_pp += (jp_ur * jp_ur.transpose()) * w;
                b_p += (jp_ur * rur) * w;
                h_pl += (jp_ur * jl_ur.transpose()) * w;
            }
            if obs_count < LOCAL_BA_MAX_KFS {
                pose_ords[obs_count] = ord;
                h_pp_list[obs_count] = h_pp;
                b_p_list[obs_count] = b_p;
                h_pl_list[obs_count] = h_pl;
                obs_count += 1;
            }
        }

        if obs_count == 0 || (!lm.is_anchored && obs_count < 2) {
            continue;
        }
        if lm.is_anchored {
            let anchor_gain = 3.0_f64;
            for k in 0..obs_count {
                let base = pose_ords[k] * 6;
                for r in 0..6 {
                    g_vec[base + r] += b_p_list[k][r] * anchor_gain;
                    for c in 0..6 {
                        s_mat[(base + r) * pose_dim + (base + c)] +=
                            h_pp_list[k][(r, c)] * anchor_gain;
                    }
                }
            }
            continue;
        }

        for d in 0..3 {
            h_ll[(d, d)] += lambda * (1.0 + h_ll[(d, d)].abs()) + 1e-4;
        }
        let Some(chol_ll) = h_ll.cholesky() else {
            continue;
        };
        let inv_hll = chol_ll.inverse();
        if !inv_hll.iter().all(|v| v.is_finite()) {
            continue;
        }

        let mut w_list = [SMatrix::<f64, 6, 3>::zeros(); LOCAL_BA_MAX_KFS];
        for k in 0..obs_count {
            let base = pose_ords[k] * 6;
            w_list[k] = h_pl_list[k] * inv_hll;
            let g_corr = b_p_list[k] - w_list[k] * b_l;
            for r in 0..6 {
                g_vec[base + r] += g_corr[r];
                for c in 0..6 {
                    s_mat[(base + r) * pose_dim + (base + c)] += h_pp_list[k][(r, c)];
                }
            }
        }
        // Symmetric upper-block Schur assembly halves 6x3x6 outer-product FMAs while staying
        // 100% bit-exact across 1T, 2T, and 4T (`chunk 0 + 1 + 2 + 3` fixed reduction).
        for a in 0..obs_count {
            let base_a = pose_ords[a] * 6;
            for b in a..obs_count {
                let base_b = pose_ords[b] * 6;
                let block = w_list[a] * h_pl_list[b].transpose();
                if a == b {
                    for r in 0..6 {
                        for c in 0..6 {
                            s_mat[(base_a + r) * pose_dim + (base_b + c)] -= block[(r, c)];
                        }
                    }
                } else {
                    for r in 0..6 {
                        for c in 0..6 {
                            let val = block[(r, c)];
                            s_mat[(base_a + r) * pose_dim + (base_b + c)] -= val;
                            s_mat[(base_b + c) * pose_dim + (base_a + r)] -= val;
                        }
                    }
                }
            }
        }
        if records.len() < records.capacity() {
            records.push(ViLmRecord {
                lm_idx,
                inv_hll,
                b_l,
                obs_count,
                pose_ords,
                h_pl: h_pl_list,
            });
        }
    }
}
