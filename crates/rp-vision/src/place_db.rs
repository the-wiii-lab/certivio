use nalgebra::{Point3, Vector3};
use rp_domain::{BriefDescriptor, GrayImageBuf, Keypoint, PinholeRadTan, Pose3};

use crate::features::compute_brief_at;
use crate::klt::StereoConfig;
use crate::local_ba::MapLandmark;
use crate::parallel::DeterministicPool;
use crate::parallel_place::{
    MAX_PLACE_CANDS, PlaceCandVerified, PlaceQueryPrep, PlaceVerifyParams, verify_place_candidate,
};
use crate::photometric::{
    PendingLoopCandidate, PhotoLoopDb, PhotometricPlaceDb, run_direct_photo_fallback,
};
use crate::pnp::{StereoObservation, StereoPnpConfig};
use crate::pyramid::PyramidHalfLevels;
use crate::stereo_match::stereo_disparity_zncc_lr;

pub const MAX_PLACE_KFS: usize = 2048;
pub const MAX_PLACE_FEATS: usize = 96;
pub(crate) const LSH_TABLES: usize = 16;
pub(crate) const LSH_BUCKETS: usize = 512;
const LSH_MASK: usize = LSH_BUCKETS - 1;
pub(crate) const LSH_KF_WORDS: usize = MAX_PLACE_KFS / 64;
pub(crate) const LSH_STOPWORD_MAX: usize = 896;
pub(crate) const MAX_QUERY_FEATS: usize = 380;
pub(crate) const LSH_HOPS_PER_QUANTUM: usize = 2_000_000;
const LSH_PREP_HOPS_PER_QUANTUM: usize = 2_000_000;
const MIN_LOOP_PG_GAP: usize = 12;

#[derive(Debug, Clone, Copy)]
pub struct PlaceFeature {
    pub pt_cam: [f32; 3],
    pub u: f32,
    pub v: f32,
    pub sba_lm_id: u16,
    pub desc: BriefDescriptor,
}

impl Default for PlaceFeature {
    fn default() -> Self {
        Self {
            pt_cam: [0.0; 3],
            u: 0.0,
            v: 0.0,
            sba_lm_id: u16::MAX,
            desc: BriefDescriptor::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PlaceKeyframe {
    pub kf_id: u64,
    pub pg_node_idx: u16,
    pub t_wc: Pose3,
    pub feat_count: u8,
    pub feats: [PlaceFeature; MAX_PLACE_FEATS],
}

impl Default for PlaceKeyframe {
    fn default() -> Self {
        Self {
            kf_id: 0,
            pg_node_idx: u16::MAX,
            t_wc: Pose3::identity(),
            feat_count: 0,
            feats: [PlaceFeature::default(); MAX_PLACE_FEATS],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LoopDetection {
    pub old_kf_idx: usize,
    pub old_pg_node_idx: usize,
    pub old_kf_id: u64,
    /// Relative transform `T_old_from_curr` verified by 3-pt RANSAC + 3-res Stereo `PnP`
    /// or direct multi-scale photometric alignment (`is_photometric = true`).
    pub t_old_from_curr: Pose3,
    pub inliers: usize,
    pub mean_reproj_px: f64,
    pub is_photometric: bool,
}

/// Zero-allocation deterministic Multi-Probe Binary LSH Place Recognition database.
#[derive(Debug, Clone)]
pub struct PlaceDb {
    pub(crate) keyframes: Vec<PlaceKeyframe>,
    pub(crate) kf_count: usize,
    pub neuro_vpr: crate::neuro_place::LiveNeuroPlaceEngine,
    pub(crate) bucket_bits: Vec<[u64; LSH_KF_WORDS]>,
    pub(crate) bucket_len: Vec<u16>,
    pub(crate) kf_votes: Vec<u32>,
    pub(crate) query_kps: Vec<Keypoint>,
    pub(crate) query_descs: Vec<BriefDescriptor>,
    pub(crate) enrich_kps: Vec<Keypoint>,
    pub(crate) enrich_disps: Vec<Option<f64>>,
    pub(crate) match_obs: Vec<StereoObservation>,
    pub(crate) match_curr_pts: Vec<(Point3<f64>, Point3<f64>)>,
    pub(crate) pnp_mask: Vec<u8>,
    pub(crate) cand_results: Vec<Result<PlaceCandVerified, u8>>,
    pub(crate) photo_db: PhotometricPlaceDb,
    pub photo_loop_db: PhotoLoopDb,
    pending: [PendingLoopCandidate; 4],
    pending_head: usize,
    photo_pending: PendingLoopCandidate,
    last_brief_loop_kf_id: u64,
    pub total_verified_loops: u64,
    pub brief_diag_funnel: [u64; 8],
}

impl PlaceDb {
    #[must_use]
    pub fn new() -> Self {
        Self {
            keyframes: vec![PlaceKeyframe::default(); MAX_PLACE_KFS],
            kf_count: 0,
            neuro_vpr: crate::neuro_place::LiveNeuroPlaceEngine::new(),
            bucket_bits: vec![[0_u64; LSH_KF_WORDS]; LSH_TABLES * LSH_BUCKETS],
            bucket_len: vec![0_u16; LSH_TABLES * LSH_BUCKETS],
            kf_votes: vec![0_u32; MAX_PLACE_KFS],
            query_kps: Vec::with_capacity(MAX_QUERY_FEATS),
            query_descs: vec![BriefDescriptor::default(); MAX_QUERY_FEATS],
            enrich_kps: Vec::with_capacity(MAX_QUERY_FEATS),
            enrich_disps: vec![None; MAX_QUERY_FEATS],
            match_obs: Vec::with_capacity(MAX_PLACE_FEATS),
            match_curr_pts: Vec::with_capacity(MAX_PLACE_FEATS),
            pnp_mask: vec![0_u8; MAX_PLACE_FEATS],
            cand_results: vec![Err(0); MAX_PLACE_CANDS],
            photo_db: PhotometricPlaceDb::new(),
            photo_loop_db: PhotoLoopDb::new(),
            pending: [PendingLoopCandidate::default(); 4],
            pending_head: 0,
            photo_pending: PendingLoopCandidate::default(),
            last_brief_loop_kf_id: 0,
            total_verified_loops: 0,
            brief_diag_funnel: [0; 8],
        }
    }

    pub fn reset(&mut self) {
        self.kf_count = 0;
        self.neuro_vpr.reset();
        self.bucket_bits.fill([0_u64; LSH_KF_WORDS]);
        self.bucket_len.fill(0);
        self.kf_votes.fill(0);
        self.query_kps.clear();
        self.match_obs.clear();
        self.match_curr_pts.clear();
        self.photo_db.reset();
        self.photo_loop_db.reset();
        self.pending = [PendingLoopCandidate::default(); 4];
        self.pending_head = 0;
        self.photo_pending = PendingLoopCandidate::default();
        self.last_brief_loop_kf_id = 0;
        self.total_verified_loops = 0;
        self.brief_diag_funnel = [0; 8];
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.kf_count
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.kf_count == 0
    }

    #[must_use]
    pub fn keyframe_pose(&self, idx: usize) -> Option<Pose3> {
        (idx < self.kf_count).then(|| self.keyframes[idx].t_wc)
    }

    #[must_use]
    pub fn keyframes_slice(&self) -> &[PlaceKeyframe] {
        &self.keyframes[..self.kf_count]
    }

    #[must_use]
    pub(crate) fn lsh_tables_raw(&self) -> (&[[u64; LSH_KF_WORDS]], &[u16]) {
        (&self.bucket_bits, &self.bucket_len)
    }

    #[must_use]
    pub fn keyframe_by_pg_node(&self, pg_idx: usize) -> Option<&PlaceKeyframe> {
        self.keyframes[..self.kf_count]
            .iter()
            .find(|kf| usize::from(kf.pg_node_idx) == pg_idx)
    }
    #[must_use]
    pub fn feature_sba_info(
        &self,
        kf_idx: usize,
        feat_idx: usize,
    ) -> Option<(u16, [f32; 3], f32, f32)> {
        if kf_idx < self.kf_count && feat_idx < usize::from(self.keyframes[kf_idx].feat_count) {
            let f = self.keyframes[kf_idx].feats[feat_idx];
            Some((f.sba_lm_id, f.pt_cam, f.u, f.v))
        } else {
            None
        }
    }

    pub fn update_keyframe_pose(&mut self, idx: usize, new_t_wc: Pose3) {
        if idx < self.kf_count {
            self.keyframes[idx].t_wc = new_t_wc;
        }
    }

    pub fn sync_poses_from_pose_graph(&mut self, pg: &crate::pose_graph::PoseGraph) {
        for i in 0..self.kf_count {
            let pg_idx = usize::from(self.keyframes[i].pg_node_idx);
            if let Some(p) = pg.node_pose(pg_idx) {
                self.keyframes[i].t_wc = p;
            }
        }
    }

    /// Inserts a committed keyframe's stereo-verified 3D features into the 16-table LSH index.
    pub fn insert_keyframe(
        &mut self,
        kf_id: u64,
        pg_node_idx: usize,
        t_wc: Pose3,
        left_l0: &GrayImageBuf,
        landmarks: &[MapLandmark],
    ) -> Option<usize> {
        self.insert_keyframe_enriched(
            kf_id,
            pg_node_idx,
            t_wc,
            left_l0,
            None,
            None,
            &[],
            PinholeRadTan::euroc_cam0_default(),
            0.11,
            StereoConfig::default(),
            0.65,
            landmarks,
            None,
        )
    }

    /// Inserts active stereo landmarks and enriches sparse scenes with stereo-triangulated FAST
    /// corners up to `MAX_PLACE_FEATS` across an 8x6 spatial grid (zero heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn insert_keyframe_enriched(
        &mut self,
        kf_id: u64,
        pg_node_idx: usize,
        t_wc: Pose3,
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        curr_half: Option<&PyramidHalfLevels>,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        landmarks: &[MapLandmark],
        pool: Option<&DeterministicPool>,
    ) -> Option<usize> {
        self.insert_keyframe_enriched_opt_frozen(
            kf_id,
            pg_node_idx,
            t_wc,
            left_l0,
            right_l0,
            curr_half,
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            landmarks,
            pool,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_keyframe_enriched_opt_frozen(
        &mut self,
        kf_id: u64,
        pg_node_idx: usize,
        t_wc: Pose3,
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        curr_half: Option<&PyramidHalfLevels>,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        landmarks: &[MapLandmark],
        pool: Option<&DeterministicPool>,
        use_frozen_pool: bool,
    ) -> Option<usize> {
        if self.kf_count >= MAX_PLACE_KFS {
            return None;
        }
        let w = left_l0.width();
        let h = left_l0.height();
        let pixels = left_l0.as_slice();
        let t_cw = t_wc.inverse();

        let kf_idx = self.kf_count;
        let mut entry = PlaceKeyframe {
            kf_id,
            pg_node_idx: pg_node_idx as u16,
            t_wc,
            feat_count: 0,
            feats: [PlaceFeature::default(); MAX_PLACE_FEATS],
        };

        let mut count = 0_usize;
        let mut cell_counts = [0_u8; 48];
        for lm in landmarks {
            if count >= MAX_PLACE_FEATS {
                break;
            }
            if !lm.active || (!lm.has_last_stereo && lm.track_len < 3) {
                continue;
            }
            if lm.last_u < 18.0
                || lm.last_v < 18.0
                || lm.last_u >= (w as f32 - 18.0)
                || lm.last_v >= (h as f32 - 18.0)
            {
                continue;
            }
            let p_c = t_cw.transform_point(lm.world_pt);
            if !(0.40..=16.0).contains(&p_c.z) {
                continue;
            }
            let cell = (((lm.last_v as usize) * 6) / h).min(5) * 8
                + (((lm.last_u as usize) * 8) / w).min(7);
            if cell_counts[cell] >= 6 {
                continue;
            }
            cell_counts[cell] += 1;
            let desc = compute_brief_at(
                w,
                pixels,
                Keypoint {
                    x: lm.last_u,
                    y: lm.last_v,
                    response: lm.last_response,
                },
            );
            entry.feats[count] = PlaceFeature {
                pt_cam: [p_c.x as f32, p_c.y as f32, p_c.z as f32],
                u: lm.last_u,
                v: lm.last_v,
                sba_lm_id: lm.sba_lm_id,
                desc,
            };
            self.index_descriptor(kf_idx, desc);
            count += 1;
        }

        if count < MAX_PLACE_FEATS
            && let Some(right_img) = right_l0
        {
            let f_b = rect_intr.fx() * baseline_m;
            let batch_cap = ((MAX_PLACE_FEATS - count) * 2).clamp(16, 128);
            self.enrich_kps.clear();
            for &kp in candidates {
                if self.enrich_kps.len() >= MAX_QUERY_FEATS {
                    break;
                }
                if kp.x >= 18.0
                    && kp.y >= 18.0
                    && kp.x < (w as f32 - 18.0)
                    && kp.y < (h as f32 - 18.0)
                {
                    let cell =
                        (((kp.y as usize) * 6) / h).min(5) * 8 + (((kp.x as usize) * 8) / w).min(7);
                    if cell_counts[cell] < 6 {
                        self.enrich_kps.push(kp);
                    }
                }
            }
            let en = self.enrich_kps.len();
            let bn = en.min(batch_cap);
            let has_batch = bn >= 16
                && pool.is_some_and(|p| {
                    p.compute_stereo_disparities_opt_frozen(
                        &self.enrich_kps[..bn],
                        stereo_cfg,
                        min_zncc,
                        use_frozen_pool,
                        &mut self.enrich_disps[..bn],
                    )
                });
            for ci in 0..en {
                if count >= MAX_PLACE_FEATS {
                    break;
                }
                let kp = self.enrich_kps[ci];
                let cell =
                    (((kp.y as usize) * 6) / h).min(5) * 8 + (((kp.x as usize) * 8) / w).min(7);
                if cell_counts[cell] >= 6 {
                    continue;
                }
                let disp_opt = if has_batch && ci < bn {
                    self.enrich_disps[ci]
                } else {
                    stereo_disparity_zncc_lr(
                        left_l0, right_img, kp.x, kp.y, None, stereo_cfg, min_zncc,
                    )
                };
                let Some(disp) = disp_opt else {
                    continue;
                };
                let z = f_b / disp;
                if !(0.40..=16.0).contains(&z) {
                    continue;
                }
                let px = (f64::from(kp.x) - rect_intr.cx()) * z / rect_intr.fx();
                let py = (f64::from(kp.y) - rect_intr.cy()) * z / rect_intr.fy();
                cell_counts[cell] += 1;
                let desc = compute_brief_at(w, pixels, kp);
                entry.feats[count] = PlaceFeature {
                    pt_cam: [px as f32, py as f32, z as f32],
                    u: kp.x,
                    v: kp.y,
                    sba_lm_id: u16::MAX,
                    desc,
                };
                self.index_descriptor(kf_idx, desc);
                count += 1;
            }
        }

        if count < 12 {
            return None;
        }
        entry.feat_count = count as u8;
        self.keyframes[kf_idx] = entry;
        self.kf_count += 1;
        let _ = self.photo_db.insert(kf_idx, pg_node_idx, left_l0);
        if let Some(half) = curr_half {
            self.photo_loop_db.insert_keyframe(
                kf_idx,
                &self.keyframes[kf_idx],
                landmarks,
                left_l0,
                right_l0,
                half,
                rect_intr,
                baseline_m,
                stereo_cfg,
                min_zncc,
            );
        }
        Some(kf_idx)
    }

    #[inline]
    fn index_descriptor(&mut self, kf_idx: usize, desc: BriefDescriptor) {
        let word_idx = kf_idx >> 6;
        let bit = 1_u64 << (kf_idx & 63);
        for tbl in 0..LSH_TABLES {
            let head_idx = tbl * LSH_BUCKETS + lsh_bucket(desc, tbl);
            let slot = &mut self.bucket_bits[head_idx][word_idx];
            if (*slot & bit) == 0 {
                *slot |= bit;
                self.bucket_len[head_idx] = self.bucket_len[head_idx].saturating_add(1);
            }
        }
    }

    #[must_use]
    pub fn last_verified_obs(&self) -> (&[StereoObservation], &[u8]) {
        (&self.match_obs, &self.pnp_mask)
    }

    /// Prepares a `NekoSlice` time-sliced query (rBRIEF + LSH + photo + spatial candidate pick).
    /// Returns `Ok(prep)` with `active_n > 0`, `Err(true)` if direct photometric fallback should run
    /// (`qn < 18`), or `Err(false)` if no candidate exists.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_sliced_query(
        &mut self,
        cur_kf_id: u64,
        cur_pg_idx: usize,
        cur_t_wc: Pose3,
        gravity_w_opt: Option<Vector3<f64>>,
        relocalize_mode: bool,
        left_l0: &GrayImageBuf,
        has_right: bool,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        pool: Option<&DeterministicPool>,
        use_frozen_pool: bool,
    ) -> Result<PlaceQueryPrep, bool> {
        let min_gap = if relocalize_mode { 6 } else { MIN_LOOP_PG_GAP };
        if self.kf_count < min_gap {
            return Err(false);
        }
        let w = left_l0.width();
        let h = left_l0.height();
        let lpx = left_l0.as_slice();
        let g_unit = gravity_w_opt.and_then(|g| {
            let n = g.norm();
            if n > 1.0 { Some(g / n) } else { None }
        });
        let cur_g_cam = g_unit.map(|gu| cur_t_wc.rotation_matrix().transpose() * gu);

        self.query_kps.clear();
        for &kp in candidates {
            if self.query_kps.len() >= MAX_QUERY_FEATS {
                break;
            }
            if kp.x >= 18.0 && kp.y >= 18.0 && kp.x < (w as f32 - 18.0) && kp.y < (h as f32 - 18.0)
            {
                self.query_kps.push(kp);
            }
        }
        let qn = self.query_kps.len();
        if qn < 18 {
            return Err(true);
        }
        if !pool.is_some_and(|p| {
            p.compute_brief_batch_opt_frozen(
                &self.query_kps[..qn],
                use_frozen_pool,
                &mut self.query_descs[..qn],
            )
        }) {
            for i in 0..qn {
                self.query_descs[i] = compute_brief_at(w, lpx, self.query_kps[i]);
            }
        }

        self.kf_votes[..self.kf_count].fill(0);
        let verify_params = PlaceVerifyParams {
            cur_kf_id,
            cur_t_wc,
            g_unit,
            cur_g_cam,
            relocalize_mode,
            has_right,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pnp_cfg,
        };
        let mut prep = PlaceQueryPrep {
            cur_kf_id,
            cur_pg_idx,
            min_gap,
            cur_t_wc,
            g_unit,
            relocalize_mode,
            qn,
            vote_next_feat: 0,
            voting_done: false,
            active_cands: [0; MAX_PLACE_CANDS],
            active_n: 0,
            next_cand: 0,
            verify_params,
        };
        let done = self.step_sliced_vote(&mut prep, left_l0, LSH_PREP_HOPS_PER_QUANTUM);
        if done && prep.active_n == 0 {
            return Err(false);
        }
        Ok(prep)
    }

    /// Executes one deterministic integer-hop-budgeted LSH voting slice (`0 B` heap, bit-exact).
    pub(crate) fn step_sliced_vote(
        &mut self,
        prep: &mut PlaceQueryPrep,
        left_l0: &GrayImageBuf,
        hop_budget: usize,
    ) -> bool {
        let done = crate::parallel_place::run_lsh_vote_slice(
            prep,
            &self.keyframes[..self.kf_count],
            &self.query_descs,
            &self.bucket_bits,
            &self.bucket_len,
            &mut self.kf_votes,
            &self.photo_db,
            left_l0,
            hop_budget,
        );
        if done && prep.active_n > 0 {
            self.brief_diag_funnel[0] += 1;
            self.brief_diag_funnel[1] += prep.active_n as u64;
            self.cand_results[..prep.active_n].fill(Err(0));
        }
        done
    }

    /// Verifies `batch` candidates (`[next_cand..end)`) bit-identically across `1T == 2T == 4T`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_sliced_verify(
        &mut self,
        prep: &mut PlaceQueryPrep,
        batch: usize,
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        pool: Option<&DeterministicPool>,
        use_frozen_pool: bool,
    ) -> bool {
        let lo = prep.next_cand;
        let hi = lo.saturating_add(batch.max(1)).min(prep.active_n);
        if lo < hi {
            let used_pool = pool.is_some_and(|p| {
                p.verify_place_candidates_opt_frozen(
                    &self.keyframes,
                    &prep.active_cands[lo..hi],
                    &self.query_kps[..prep.qn],
                    &self.query_descs[..prep.qn],
                    &prep.verify_params,
                    use_frozen_pool,
                    &mut self.cand_results[lo..hi],
                )
            });
            if !used_pool {
                for slot_i in lo..hi {
                    let cand_kf_idx = prep.active_cands[slot_i];
                    let old_kf = self.keyframes[cand_kf_idx];
                    self.cand_results[slot_i] = verify_place_candidate(
                        cand_kf_idx,
                        &old_kf,
                        &self.query_kps[..prep.qn],
                        &self.query_descs[..prep.qn],
                        left_l0,
                        right_l0,
                        &prep.verify_params,
                        &mut self.match_obs,
                        &mut self.match_curr_pts,
                        &mut self.pnp_mask,
                    );
                }
            }
            prep.next_cand = hi;
        }
        prep.next_cand >= prep.active_n
    }

    /// Deterministic serial 4-slot temporal-consistency gate over verified candidates.
    /// Returns `(Some(det), false)` if accepted, `(None, true)` if photo fallback is eligible.
    pub(crate) fn finalize_sliced_brief(
        &mut self,
        prep: &PlaceQueryPrep,
    ) -> (Option<LoopDetection>, bool) {
        crate::neko_slice_ops::finalize_place_brief_gate(
            prep,
            &self.cand_results,
            &mut self.pending,
            &mut self.pending_head,
            &mut self.match_obs,
            &mut self.pnp_mask,
            &mut self.total_verified_loops,
            &mut self.brief_diag_funnel,
            &mut self.last_brief_loop_kf_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn query_and_verify_loop(
        &mut self,
        cur_kf_id: u64,
        cur_pg_idx: usize,
        cur_t_wc: Pose3,
        gravity_w_opt: Option<Vector3<f64>>,
        relocalize_mode: bool,
        left_l0: &GrayImageBuf,
        right_l0: Option<&GrayImageBuf>,
        curr_half: Option<&PyramidHalfLevels>,
        candidates: &[Keypoint],
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        stereo_cfg: StereoConfig,
        min_zncc: f32,
        pnp_cfg: StereoPnpConfig,
        pool: Option<&DeterministicPool>,
    ) -> Option<LoopDetection> {
        let min_gap = if relocalize_mode { 6 } else { MIN_LOOP_PG_GAP };
        let g_unit = gravity_w_opt.and_then(|g| {
            let n = g.norm();
            if n > 1.0 { Some(g / n) } else { None }
        });
        let mut prep = match self.begin_sliced_query(
            cur_kf_id,
            cur_pg_idx,
            cur_t_wc,
            gravity_w_opt,
            relocalize_mode,
            left_l0,
            right_l0.is_some(),
            candidates,
            rect_intr,
            baseline_m,
            stereo_cfg,
            min_zncc,
            pnp_cfg,
            pool,
            false,
        ) {
            Ok(p) => p,
            Err(true) => {
                return self.try_direct_photo_fallback(
                    cur_pg_idx,
                    min_gap,
                    cur_t_wc,
                    g_unit,
                    relocalize_mode,
                    left_l0,
                    curr_half,
                    rect_intr,
                );
            }
            Err(false) => return None,
        };
        if !prep.voting_done {
            let _ = self.step_sliced_vote(&mut prep, left_l0, usize::MAX);
        }
        if prep.active_n == 0 {
            return None;
        }
        let active_n = prep.active_n;
        let _ = self.step_sliced_verify(&mut prep, active_n, left_l0, right_l0, pool, false);
        let (det, want_photo) = self.finalize_sliced_brief(&prep);
        if det.is_some() {
            return det;
        }
        if want_photo {
            return self.try_direct_photo_fallback(
                cur_pg_idx,
                min_gap,
                cur_t_wc,
                g_unit,
                relocalize_mode,
                left_l0,
                curr_half,
                rect_intr,
            );
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_direct_photo_fallback(
        &mut self,
        cur_pg_idx: usize,
        min_gap: usize,
        cur_t_wc: Pose3,
        g_unit: Option<Vector3<f64>>,
        relocalize_mode: bool,
        left_l0: &GrayImageBuf,
        curr_half: Option<&PyramidHalfLevels>,
        rect_intr: PinholeRadTan,
    ) -> Option<LoopDetection> {
        run_direct_photo_fallback(
            &mut self.photo_loop_db,
            &self.photo_db,
            &self.keyframes[..self.kf_count],
            &mut self.photo_pending,
            &mut self.total_verified_loops,
            cur_pg_idx,
            min_gap,
            cur_t_wc,
            g_unit,
            relocalize_mode,
            left_l0,
            curr_half,
            rect_intr,
        )
    }
}

impl Default for PlaceDb {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
pub(crate) fn lsh_bucket(desc: BriefDescriptor, table: usize) -> usize {
    // 16 disjoint 9-bit slices across the 256-bit 3x3-smoothed rBRIEF descriptor (512 buckets/table)
    let word = desc.0[table >> 2];
    let shift = (table & 3) * 16;
    ((word >> shift) as usize) & LSH_MASK
}
