use nalgebra::{Point3, Vector3};
use rp_domain::{BriefDescriptor, GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::global_ba::ransac_gravity_2pt_or_kabsch_reproj;
use crate::klt::StereoConfig;
use crate::parallel_world::inlier_uv_span;
use crate::place_db::{MAX_PLACE_FEATS, PlaceKeyframe};
use crate::pnp::{StereoObservation, StereoPnpConfig, solve_stereo_pnp_gn};
use crate::stereo_match::stereo_disparity_zncc_lr;

pub(crate) const MAX_PLACE_CANDS: usize = 14;

/// Resumable state for `NekoSlice` time-sliced `PlaceDb` candidate verification (`0 B` heap).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlaceQueryPrep {
    pub(crate) cur_kf_id: u64,
    pub(crate) cur_pg_idx: usize,
    pub(crate) min_gap: usize,
    pub(crate) cur_t_wc: Pose3,
    pub(crate) g_unit: Option<Vector3<f64>>,
    pub(crate) relocalize_mode: bool,
    pub(crate) qn: usize,
    pub(crate) vote_next_feat: usize,
    pub(crate) voting_done: bool,
    pub(crate) active_cands: [usize; MAX_PLACE_CANDS],
    pub(crate) active_n: usize,
    pub(crate) next_cand: usize,
    pub(crate) verify_params: PlaceVerifyParams,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PlaceVerifyParams {
    pub(crate) cur_kf_id: u64,
    pub(crate) cur_t_wc: Pose3,
    pub(crate) g_unit: Option<Vector3<f64>>,
    pub(crate) cur_g_cam: Option<Vector3<f64>>,
    pub(crate) relocalize_mode: bool,
    pub(crate) has_right: bool,
    pub(crate) rect_intr: PinholeRadTan,
    pub(crate) baseline_m: f64,
    pub(crate) stereo_cfg: StereoConfig,
    pub(crate) min_zncc: f32,
    pub(crate) pnp_cfg: StereoPnpConfig,
}

impl Default for PlaceVerifyParams {
    fn default() -> Self {
        Self {
            cur_kf_id: 0,
            cur_t_wc: Pose3::identity(),
            g_unit: None,
            cur_g_cam: None,
            relocalize_mode: false,
            has_right: false,
            rect_intr: PinholeRadTan::euroc_cam0_default(),
            baseline_m: 0.11,
            stereo_cfg: StereoConfig::default(),
            min_zncc: 0.65,
            pnp_cfg: StereoPnpConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PlaceCandVerified {
    pub(crate) cand_kf_idx: usize,
    pub(crate) old_pg_idx: usize,
    pub(crate) old_kf_id: u64,
    pub(crate) t_old_from_curr: Pose3,
    pub(crate) implied_t_wc: Pose3,
    pub(crate) inliers: usize,
    pub(crate) mean_reproj_px: f64,
    pub(crate) span_u: f64,
    pub(crate) span_v: f64,
    pub(crate) obs_len: u8,
    pub(crate) obs: [StereoObservation; MAX_PLACE_FEATS],
    pub(crate) mask: [u8; MAX_PLACE_FEATS],
}

/// Pure, read-only geometric verification for a single `PlaceDb` loop candidate.
/// Runs identically on 1 thread or across `DeterministicPool` worker slots (`0` heap allocs,
/// bit-for-bit identical floating-point trajectory across `1T == 2T == 4T`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_place_candidate(
    cand_kf_idx: usize,
    old_kf: &PlaceKeyframe,
    query_kps: &[Keypoint],
    query_descs: &[BriefDescriptor],
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    params: &PlaceVerifyParams,
    match_obs: &mut Vec<StereoObservation>,
    match_curr_pts: &mut Vec<(Point3<f64>, Point3<f64>)>,
    pnp_mask: &mut [u8],
) -> Result<PlaceCandVerified, u8> {
    let qn = query_kps.len().min(query_descs.len());
    let old_n = usize::from(old_kf.feat_count);
    let f_b = params.rect_intr.fx() * params.baseline_m;
    let guided_hint = if params.cur_t_wc.translation_error_m(&old_kf.t_wc) <= 2.2 {
        Some(params.cur_t_wc.inverse().compose(&old_kf.t_wc))
    } else {
        None
    };

    let mut match_dists = [u32::MAX; MAX_PLACE_FEATS];
    let mut match_order = [0_usize; MAX_PLACE_FEATS];
    let mut raw_n = 0_usize;
    let mut raw_obs = [StereoObservation::default(); MAX_PLACE_FEATS];
    let mut raw_curr = [(Point3::origin(), Point3::origin()); MAX_PLACE_FEATS];
    let mut raw_has_3d = [false; MAX_PLACE_FEATS];

    match_obs.clear();
    match_curr_pts.clear();

    for fi in 0..old_n {
        let f_old = old_kf.feats[fi];
        let p_old = Point3::new(
            f64::from(f_old.pt_cam[0]),
            f64::from(f_old.pt_cam[1]),
            f64::from(f_old.pt_cam[2]),
        );
        let mut best_d = u32::MAX;
        let mut second_d = u32::MAX;
        let mut best_q = usize::MAX;
        for (qi, qd) in query_descs[..qn].iter().enumerate() {
            let d = f_old.desc.hamming_distance(qd);
            if d < best_d {
                second_d = best_d;
                best_d = d;
                best_q = qi;
            } else if d < second_d {
                second_d = d;
            }
        }
        let max_d = if params.relocalize_mode { 70 } else { 66 };
        let mut matched_q = if best_q != usize::MAX
            && best_d <= max_d
            && (second_d == u32::MAX || (best_d as f32) <= 0.90 * (second_d as f32))
        {
            Some((best_q, best_d))
        } else {
            None
        };
        if matched_q.is_none()
            && let Some(ref hint) = guided_hint
        {
            let p_proj = hint.transform_point(p_old);
            if p_proj.z > 0.35
                && let Some((up, vp)) = params.rect_intr.project_pinhole(p_proj)
            {
                let mut lb = u32::MAX;
                let mut ls = u32::MAX;
                let mut lq = usize::MAX;
                for (qi, (&qkp, qd)) in query_kps[..qn]
                    .iter()
                    .zip(query_descs[..qn].iter())
                    .enumerate()
                {
                    let du = f64::from(qkp.x) - up;
                    let dv = f64::from(qkp.y) - vp;
                    if du * du + dv * dv > 52.0 * 52.0 {
                        continue;
                    }
                    let d = f_old.desc.hamming_distance(qd);
                    if d < lb {
                        ls = lb;
                        lb = d;
                        lq = qi;
                    } else if d < ls {
                        ls = d;
                    }
                }
                if lq != usize::MAX
                    && lb <= 74
                    && (ls == u32::MAX || (lb as f32) <= 0.90 * (ls as f32))
                {
                    matched_q = Some((lq, lb));
                }
            }
        }
        let Some((best_q, match_d)) = matched_q else {
            continue;
        };
        let qkp = query_kps[best_q];
        let disp_opt = right_l0.and_then(|right_img| {
            stereo_disparity_zncc_lr(
                left_l0,
                right_img,
                qkp.x,
                qkp.y,
                None,
                params.stereo_cfg,
                params.min_zncc,
            )
        });
        let (has_stereo, u_right, curr_pt_opt) = if let Some(disp) = disp_opt {
            let z = f_b / disp;
            if (0.40..=16.0).contains(&z) {
                let px = (f64::from(qkp.x) - params.rect_intr.cx()) * z / params.rect_intr.fx();
                let py = (f64::from(qkp.y) - params.rect_intr.cy()) * z / params.rect_intr.fy();
                (true, f64::from(qkp.x) - disp, Some(Point3::new(px, py, z)))
            } else {
                (false, 0.0, None)
            }
        } else {
            (false, 0.0, None)
        };

        if raw_n < MAX_PLACE_FEATS {
            match_dists[raw_n] = match_d;
            match_order[raw_n] = raw_n;
            raw_obs[raw_n] = StereoObservation {
                landmark_idx: fi as u16,
                world_pt: p_old,
                u_left: f64::from(qkp.x),
                v_left: f64::from(qkp.y),
                u_right,
                has_stereo,
                weight: 1.0,
            };
            if let Some(cp) = curr_pt_opt {
                raw_curr[raw_n] = (p_old, cp);
                raw_has_3d[raw_n] = true;
            }
            raw_n += 1;
        }
    }

    if raw_n < 10 {
        return Err(1);
    }

    // PROSAC ordering: place lowest-Hamming-distance matches first (deterministic tie-break)
    match_order[..raw_n]
        .sort_unstable_by(|&a, &b| match_dists[a].cmp(&match_dists[b]).then(a.cmp(&b)));
    for &idx in &match_order[..raw_n] {
        match_obs.push(raw_obs[idx]);
        if raw_has_3d[idx] {
            match_curr_pts.push(raw_curr[idx]);
        }
    }

    let old_g_cam = params
        .g_unit
        .map(|gu| old_kf.t_wc.rotation_matrix().transpose() * gu);
    let odom_hint = if params.cur_t_wc.translation_error_m(&old_kf.t_wc) <= 3.2 {
        Some(params.cur_t_wc.inverse().compose(&old_kf.t_wc))
    } else {
        None
    };
    let Some(init_t_curr_from_old) = ransac_gravity_2pt_or_kabsch_reproj(
        match_curr_pts,
        match_obs,
        old_g_cam,
        params.cur_g_cam,
        odom_hint,
        params.rect_intr,
        params.baseline_m,
        params.cur_kf_id ^ old_kf.kf_id,
    ) else {
        return Err(2);
    };

    // ORB-SLAM3 SearchByProjection guided re-matching: project all historical 3D landmarks
    // through the RANSAC consensus pose and perform tight 12-px 1-to-1 rBRIEF matching.
    search_by_projection_rematch(
        old_kf,
        &init_t_curr_from_old,
        query_kps,
        query_descs,
        left_l0,
        right_l0,
        params,
        match_obs,
    );
    if match_obs.len() < 12 {
        return Err(3);
    }

    let min_inl = if params.relocalize_mode { 14 } else { 12 };
    let mut loop_pnp_cfg = params.pnp_cfg;
    loop_pnp_cfg.gyro_prior_weight = 0.0;
    loop_pnp_cfg.min_inliers = min_inl;
    let pnp_res = solve_stereo_pnp_gn(
        match_obs,
        init_t_curr_from_old,
        params.rect_intr,
        params.baseline_m,
        None,
        loop_pnp_cfg,
        pnp_mask,
    );
    let max_reproj = if params.relocalize_mode { 1.50 } else { 1.65 };
    if !pnp_res.valid || pnp_res.inlier_count < min_inl || pnp_res.mean_reproj_px > max_reproj {
        return Err(3);
    }

    let (span_u, span_v) = inlier_uv_span(match_obs, pnp_mask);
    if span_u < 65.0 && span_v < 65.0 {
        return Err(4);
    }

    let t_old_from_curr = pnp_res.t_cam_from_world.inverse();
    let implied_t_wc = old_kf.t_wc.compose(&t_old_from_curr);

    let min_g_dot = if params.relocalize_mode { 0.940 } else { 0.978 };
    if let (Some(gu), Some(cg)) = (params.g_unit, params.cur_g_cam) {
        let imp_g_cam = implied_t_wc.rotation_matrix().transpose() * gu;
        if imp_g_cam.dot(&cg) < min_g_dot {
            return Err(5);
        }
    }

    let (max_t, max_r) = if params.relocalize_mode {
        (10.0, 1.40)
    } else if pnp_res.inlier_count >= 18 && pnp_res.mean_reproj_px <= 1.35 {
        (8.0, 0.85)
    } else {
        (3.5, 0.70)
    };
    if params.cur_t_wc.translation_error_m(&implied_t_wc) > max_t
        || params.cur_t_wc.rotation_error_rad(&implied_t_wc) > max_r
    {
        return Err(6);
    }

    let obs_n = match_obs.len().min(MAX_PLACE_FEATS);
    let mut obs_arr = [StereoObservation::default(); MAX_PLACE_FEATS];
    let mut mask_arr = [0_u8; MAX_PLACE_FEATS];
    obs_arr[..obs_n].copy_from_slice(&match_obs[..obs_n]);
    mask_arr[..obs_n].copy_from_slice(&pnp_mask[..obs_n]);

    Ok(PlaceCandVerified {
        cand_kf_idx,
        old_pg_idx: usize::from(old_kf.pg_node_idx),
        old_kf_id: old_kf.kf_id,
        t_old_from_curr,
        implied_t_wc,
        inliers: pnp_res.inlier_count,
        mean_reproj_px: pnp_res.mean_reproj_px,
        span_u,
        span_v,
        obs_len: obs_n as u8,
        obs: obs_arr,
        mask: mask_arr,
    })
}

/// Zero-alloc `SearchByProjection` guided 1-to-1 rBRIEF re-matching around a RANSAC consensus pose.
#[allow(clippy::too_many_arguments)]
fn search_by_projection_rematch(
    old_kf: &PlaceKeyframe,
    t_curr_from_old: &Pose3,
    query_kps: &[Keypoint],
    query_descs: &[BriefDescriptor],
    left_l0: &GrayImageBuf,
    right_l0: Option<&GrayImageBuf>,
    params: &PlaceVerifyParams,
    out_obs: &mut Vec<StereoObservation>,
) {
    let qn = query_kps
        .len()
        .min(query_descs.len())
        .min(crate::place_db::MAX_QUERY_FEATS);
    let old_n = usize::from(old_kf.feat_count);
    let f_b = params.rect_intr.fx() * params.baseline_m;
    let mut used_q = [0_u8; crate::place_db::MAX_QUERY_FEATS];
    let mut proj_obs = [StereoObservation::default(); MAX_PLACE_FEATS];
    let mut proj_n = 0_usize;

    for fi in 0..old_n {
        let f_old = old_kf.feats[fi];
        let p_old = Point3::new(
            f64::from(f_old.pt_cam[0]),
            f64::from(f_old.pt_cam[1]),
            f64::from(f_old.pt_cam[2]),
        );
        let p_c = t_curr_from_old.transform_point(p_old);
        if !(0.35..=20.0).contains(&p_c.z) {
            continue;
        }
        let Some((up, vp)) = params.rect_intr.project_pinhole(p_c) else {
            continue;
        };
        let mut best_d = u32::MAX;
        let mut best_q = usize::MAX;
        for (qi, (&qkp, qd)) in query_kps[..qn]
            .iter()
            .zip(query_descs[..qn].iter())
            .enumerate()
        {
            if used_q[qi] != 0 {
                continue;
            }
            let du = f64::from(qkp.x) - up;
            let dv = f64::from(qkp.y) - vp;
            if du * du + dv * dv > 12.0 * 12.0 {
                continue;
            }
            let d = f_old.desc.hamming_distance(qd);
            if d < best_d {
                best_d = d;
                best_q = qi;
            }
        }
        if best_q == usize::MAX || best_d > 66 {
            continue;
        }
        used_q[best_q] = 1;
        let qkp = query_kps[best_q];
        let disp_hint = Some(f_b / p_c.z);
        let disp_opt = right_l0.and_then(|right_img| {
            stereo_disparity_zncc_lr(
                left_l0,
                right_img,
                qkp.x,
                qkp.y,
                disp_hint,
                params.stereo_cfg,
                params.min_zncc,
            )
        });
        let (has_stereo, u_right) = if let Some(disp) = disp_opt {
            let z = f_b / disp;
            if (0.40..=18.0).contains(&z) && z >= 0.65 * p_c.z && z <= 1.45 * p_c.z {
                (true, f64::from(qkp.x) - disp)
            } else {
                (false, 0.0)
            }
        } else {
            (false, 0.0)
        };
        if proj_n < MAX_PLACE_FEATS {
            proj_obs[proj_n] = StereoObservation {
                landmark_idx: fi as u16,
                world_pt: p_old,
                u_left: f64::from(qkp.x),
                v_left: f64::from(qkp.y),
                u_right,
                has_stereo,
                weight: 1.0,
            };
            proj_n += 1;
        }
    }

    if proj_n >= 12 {
        out_obs.clear();
        out_obs.extend_from_slice(&proj_obs[..proj_n]);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_top_place_candidates(
    keyframes: &[PlaceKeyframe],
    kf_votes: &[u32],
    photo_db: &crate::photometric::PhotometricPlaceDb,
    left_l0: &GrayImageBuf,
    cur_pg_idx: usize,
    min_gap: usize,
    cur_t_wc: Pose3,
    relocalize_mode: bool,
) -> ([usize; MAX_PLACE_CANDS], usize) {
    let kf_count = keyframes.len();
    let mut cands = [usize::MAX; 14];
    let mut top_votes = [0_u32; 6];
    for (i, &v) in kf_votes[..kf_count].iter().enumerate() {
        if v < 8 {
            continue;
        }
        for rank in 0..6 {
            if v > top_votes[rank] {
                for s in (rank + 1..6).rev() {
                    top_votes[s] = top_votes[s - 1];
                    cands[s] = cands[s - 1];
                }
                top_votes[rank] = v;
                cands[rank] = i;
                break;
            }
        }
    }
    let min_photo_zncc = if relocalize_mode { 0.62 } else { 0.68 };
    let mut photo_cands = [usize::MAX; 4];
    let photo_n = photo_db.query_top_candidates(
        left_l0,
        cur_pg_idx,
        min_gap,
        min_photo_zncc,
        &cands[..6],
        &mut photo_cands,
    );
    cands[6..6 + photo_n].copy_from_slice(&photo_cands[..photo_n]);

    let mut spat_dist = [f64::INFINITY; 4];
    let mut spat_pgs = [usize::MAX; 4];
    let max_spat = if relocalize_mode { 5.0 } else { 2.6 };
    let min_view_cos = if relocalize_mode { 0.25 } else { 0.45 };
    for (i, old) in keyframes.iter().enumerate() {
        let old_pg = usize::from(old.pg_node_idx);
        if cur_pg_idx < old_pg + min_gap || cands[..10].contains(&i) {
            continue;
        }
        let d = cur_t_wc.translation_error_m(&old.t_wc);
        if d > max_spat {
            continue;
        }
        let view_cos = cur_t_wc
            .rotation_matrix()
            .column(2)
            .dot(&old.t_wc.rotation_matrix().column(2));
        if view_cos < min_view_cos {
            continue;
        }
        let mut merged = false;
        for rank in 0..4 {
            if spat_pgs[rank] != usize::MAX && spat_pgs[rank].abs_diff(old_pg) <= 6 {
                if d < spat_dist[rank] {
                    spat_dist[rank] = d;
                    spat_pgs[rank] = old_pg;
                    cands[10 + rank] = i;
                }
                merged = true;
                break;
            }
        }
        if merged {
            continue;
        }
        for rank in 0..4 {
            if d < spat_dist[rank] {
                for s in (rank + 1..4).rev() {
                    spat_dist[s] = spat_dist[s - 1];
                    spat_pgs[s] = spat_pgs[s - 1];
                    cands[10 + s] = cands[10 + s - 1];
                }
                spat_dist[rank] = d;
                spat_pgs[rank] = old_pg;
                cands[10 + rank] = i;
                break;
            }
        }
    }

    let mut active_cands = [0_usize; MAX_PLACE_CANDS];
    let mut active_n = 0_usize;
    for cand_kf_idx in cands {
        if cand_kf_idx != usize::MAX && active_n < MAX_PLACE_CANDS {
            active_cands[active_n] = cand_kf_idx;
            active_n += 1;
        }
    }
    (active_cands, active_n)
}

impl crate::parallel::DeterministicPool {
    /// Copies a frozen `NekoSlice` keyframe image pair into pre-allocated pool buffers (`0 B` heap).
    pub(crate) fn load_frozen_place_images(
        &self,
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
    ) -> bool {
        let Some(ref inner) = self.inner else {
            return false;
        };
        if let Ok(mut sh) = inner.shared.write() {
            if sh.place_left_l0.as_slice().len() != left_l0.as_slice().len() {
                return false;
            }
            sh.place_left_l0
                .as_mut_slice()
                .copy_from_slice(left_l0.as_slice());
            if let Some(r_img) = right_l0
                && sh.place_right_l0.as_slice().len() == r_img.as_slice().len()
            {
                sh.place_right_l0
                    .as_mut_slice()
                    .copy_from_slice(r_img.as_slice());
            }
            return true;
        }
        false
    }

    pub(crate) fn compute_brief_batch_opt_frozen(
        &self,
        kps: &[Keypoint],
        use_frozen: bool,
        out_descs: &mut [BriefDescriptor],
    ) -> bool {
        if !use_frozen {
            return self.compute_brief_batch(kps, out_descs);
        }
        let Some(ref inner) = self.inner else {
            return false;
        };
        let n = kps
            .len()
            .min(crate::world_map::MAX_REOBS_CANDIDATES)
            .min(out_descs.len());
        if n < 16 {
            return false;
        }
        if let Ok(mut sh) = inner.shared.write() {
            sh.place_use_frozen_imgs = true;
            sh.brief_kps[..n].copy_from_slice(&kps[..n]);
            sh.brief_count = n;
            sh.task = crate::parallel::PoolTaskKind::BriefBatch;
        }
        inner.start_barrier.wait();
        crate::parallel_world::run_pool_chunk_work(0, inner);
        inner.done_barrier.wait();
        let nt = inner.num_threads;
        for tid in 0..nt {
            let (s0, s1) = crate::parallel::row_range(n, nt, tid);
            if let Ok(slot) = inner.slots[tid].lock() {
                out_descs[s0..s1].copy_from_slice(&slot.brief_out[..s1 - s0]);
            }
        }
        true
    }

    pub(crate) fn compute_stereo_disparities_opt_frozen(
        &self,
        kps: &[Keypoint],
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        use_frozen: bool,
        out_disps: &mut [Option<f64>],
    ) -> bool {
        if !use_frozen {
            return self.compute_stereo_disparities_batch(kps, stereo_cfg, min_zncc, out_disps);
        }
        let Some(ref inner) = self.inner else {
            return false;
        };
        let n = kps.len().min(rp_domain::MAX_KEYPOINTS).min(out_disps.len());
        if n < 8 {
            return false;
        }
        if let Ok(mut sh) = inner.shared.write() {
            sh.place_use_frozen_imgs = true;
            sh.disp_kps[..n].copy_from_slice(&kps[..n]);
            sh.disp_hints[..n].fill(None);
            sh.disp_count = n;
            sh.disp_stereo_cfg = stereo_cfg;
            sh.disp_min_zncc = min_zncc;
            sh.task = crate::parallel::PoolTaskKind::StereoDispBatch;
        }
        inner.start_barrier.wait();
        crate::parallel_world::run_pool_chunk_work(0, inner);
        inner.done_barrier.wait();
        let nt = inner.num_threads;
        for tid in 0..nt {
            let (s0, s1) = crate::parallel::row_range(n, nt, tid);
            if let Ok(slot) = inner.slots[tid].lock() {
                out_disps[s0..s1].copy_from_slice(&slot.disp_out[..s1 - s0]);
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_place_candidates_opt_frozen(
        &self,
        keyframes: &[PlaceKeyframe],
        cand_kf_idxs: &[usize],
        query_kps: &[Keypoint],
        query_descs: &[BriefDescriptor],
        params: &PlaceVerifyParams,
        use_frozen: bool,
        out_results: &mut [Result<PlaceCandVerified, u8>],
    ) -> bool {
        let Some(ref inner) = self.inner else {
            return false;
        };
        let cand_n = cand_kf_idxs
            .len()
            .min(MAX_PLACE_CANDS)
            .min(out_results.len());
        let qn = query_kps
            .len()
            .min(query_descs.len())
            .min(crate::place_db::MAX_QUERY_FEATS);
        if cand_n < 2 || qn < 18 {
            return false;
        }
        if let Ok(mut sh) = inner.shared.write() {
            sh.place_use_frozen_imgs = use_frozen;
            for (i, &kf_i) in cand_kf_idxs[..cand_n].iter().enumerate() {
                sh.place_cands[i] = keyframes[kf_i];
                sh.place_cand_kf_idxs[i] = kf_i;
            }
            sh.place_cand_count = cand_n;
            sh.place_query_kps[..qn].copy_from_slice(&query_kps[..qn]);
            sh.place_query_descs[..qn].copy_from_slice(&query_descs[..qn]);
            sh.place_query_n = qn;
            sh.place_params = *params;
            sh.task = crate::parallel::PoolTaskKind::PlaceDbVerify;
        }
        inner.start_barrier.wait();
        crate::parallel_world::run_pool_chunk_work(0, inner);
        inner.done_barrier.wait();
        let nt = inner.num_threads;
        for tid in 0..nt {
            if let Ok(slot) = inner.slots[tid].lock() {
                let mut local_i = 0_usize;
                let mut c_idx = tid;
                while c_idx < cand_n {
                    out_results[c_idx] = slot.place_results[local_i];
                    local_i += 1;
                    c_idx += nt;
                }
            }
        }
        true
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_lsh_vote_slice(
    prep: &mut PlaceQueryPrep,
    keyframes: &[PlaceKeyframe],
    query_descs: &[BriefDescriptor],
    bucket_bits: &[[u64; crate::place_db::LSH_KF_WORDS]],
    bucket_len: &[u16],
    kf_votes: &mut [u32],
    photo_db: &crate::photometric::PhotometricPlaceDb,
    left_l0: &GrayImageBuf,
    hop_budget: usize,
) -> bool {
    let kf_count = keyframes.len();
    let cur_pg_idx = prep.cur_pg_idx;
    let min_gap = prep.min_gap;
    let mut max_valid_kf = kf_count;
    while max_valid_kf > 0
        && cur_pg_idx < usize::from(keyframes[max_valid_kf - 1].pg_node_idx) + min_gap
    {
        max_valid_kf -= 1;
    }
    let full_words = max_valid_kf >> 6;
    let rem_bits = max_valid_kf & 63;
    let n_words = (max_valid_kf + 63) >> 6;
    let tail_mask = if rem_bits == 0 {
        u64::MAX
    } else {
        (1_u64 << rem_bits) - 1
    };
    let mut hops = 0_usize;
    if max_valid_kf > 0 {
        while prep.vote_next_feat < prep.qn {
            let desc = query_descs[prep.vote_next_feat];
            for tbl in 0..crate::place_db::LSH_TABLES {
                let head_idx =
                    tbl * crate::place_db::LSH_BUCKETS + crate::place_db::lsh_bucket(desc, tbl);
                let blen = usize::from(bucket_len[head_idx]);
                if blen == 0 || blen > crate::place_db::LSH_STOPWORD_MAX {
                    continue;
                }
                let idf_w = (256 / blen.max(4)).max(1) as u32;
                let words = &bucket_bits[head_idx];
                for (wi, &word) in words[..n_words].iter().enumerate() {
                    let mut w = if wi == full_words {
                        word & tail_mask
                    } else {
                        word
                    };
                    let base = wi << 6;
                    while w != 0 {
                        let idx = base + w.trailing_zeros() as usize;
                        kf_votes[idx] = kf_votes[idx].saturating_add(idf_w);
                        w &= w - 1;
                    }
                }
                hops += blen;
            }
            prep.vote_next_feat += 1;
            if hops >= hop_budget && prep.vote_next_feat < prep.qn {
                return false;
            }
        }
    } else {
        prep.vote_next_feat = prep.qn;
    }
    let (active_cands, active_n) = select_top_place_candidates(
        keyframes,
        kf_votes,
        photo_db,
        left_l0,
        cur_pg_idx,
        min_gap,
        prep.cur_t_wc,
        prep.relocalize_mode,
    );
    prep.active_cands = active_cands;
    prep.active_n = active_n;
    prep.voting_done = true;
    true
}
