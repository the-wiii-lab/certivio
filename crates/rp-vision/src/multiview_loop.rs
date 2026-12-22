use nalgebra::{Point3, Vector3};
use rp_domain::{BriefDescriptor, PinholeRadTan, Pose3};

use crate::cert_pcm::PcmLoopFilter;
use crate::global_ba::{GlobalLoopBa, ransac_gravity_2pt_or_kabsch_reproj};
use crate::global_sba::GlobalSparseBa;
use crate::parallel_world::inlier_uv_span;
use crate::place_db::{
    LSH_BUCKETS, LSH_STOPWORD_MAX, LSH_TABLES, MAX_PLACE_FEATS, MAX_PLACE_KFS, PlaceDb,
    PlaceKeyframe, lsh_bucket,
};
use crate::pnp::{StereoObservation, StereoPnpConfig, solve_stereo_pnp_gn};
use crate::pose_graph::PoseGraph;

/// Maximum pooled 3D rBRIEF features in a local covisibility super-window (`old_pg - 3..=old_pg + 3`).
pub const MAX_SUPER_FEATS: usize = 384;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SuperFeature {
    pt_old_cam: Point3<f64>,
    desc: BriefDescriptor,
    sba_lm_id: u16,
}

impl Default for SuperFeature {
    fn default() -> Self {
        Self {
            pt_old_cam: Point3::origin(),
            desc: BriefDescriptor::default(),
            sba_lm_id: u16::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MultiViewLoopMatch {
    pub old_pg_idx: usize,
    pub cur_pg_idx: usize,
    pub t_old_from_curr: Pose3,
    pub inliers: usize,
    pub mean_reproj_px: f64,
    pub min_trans_info: f64,
    pub obs_count: usize,
}

/// Zero-allocation Multi-View Covisibility Super-Window Matcher (`#![forbid(unsafe_code)]`, 0 B heap).
///
/// Pools 3D rBRIEF landmarks across `[old_pg - 3 ..= old_pg + 3]` (strictly within the same
/// `atlas_map_id`) into `old_pg`'s local frame (`<= 384` landmarks, 4x denser than a single
/// 96-feature `PlaceKeyframe`), solves gravity-aligned 3D RANSAC + guided `SearchByProjection`
/// + 3-residual Huber Stereo `PnP`, and exports exact landmark IDs for `GlobalSparseBa` welding.
#[derive(Debug, Clone)]
pub struct MultiViewLoopMatcher {
    pub(crate) super_feats: Vec<SuperFeature>,
    super_len: usize,
    cur_used: [bool; MAX_PLACE_FEATS],
    pub(crate) match_pairs: Vec<(Point3<f64>, Point3<f64>)>,
    pub(crate) match_obs: Vec<StereoObservation>,
    pub(crate) match_sba_ids: Vec<u16>,
    pub(crate) pnp_mask: Vec<u8>,
    pub(crate) kf_votes: Vec<u16>,
    lsh_cands: [(usize, u16); 12],
}

impl Default for MultiViewLoopMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiViewLoopMatcher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            super_feats: vec![SuperFeature::default(); MAX_SUPER_FEATS],
            super_len: 0,
            cur_used: [false; MAX_PLACE_FEATS],
            match_pairs: Vec::with_capacity(MAX_PLACE_FEATS),
            match_obs: Vec::with_capacity(MAX_PLACE_FEATS),
            match_sba_ids: Vec::with_capacity(MAX_PLACE_FEATS),
            pnp_mask: vec![0_u8; MAX_PLACE_FEATS],
            kf_votes: vec![0_u16; MAX_PLACE_KFS],
            lsh_cands: [(0, 0); 12],
        }
    }

    fn top_lsh_matches_for_kf(
        &mut self,
        place_db: &PlaceDb,
        cur_kf_idx: usize,
        max_old_pg: usize,
    ) -> usize {
        let kfs = place_db.keyframes_slice();
        let kf_n = kfs.len();
        if cur_kf_idx >= kf_n {
            return 0;
        }
        let (bits, lens) = place_db.lsh_tables_raw();
        self.kf_votes[..kf_n].fill(0);
        let cur_kf = &kfs[cur_kf_idx];
        let fn_cnt = usize::from(cur_kf.feat_count).min(MAX_PLACE_FEATS);
        for fi in 0..fn_cnt {
            let desc = cur_kf.feats[fi].desc;
            for tbl in 0..LSH_TABLES {
                let head = tbl * LSH_BUCKETS + lsh_bucket(desc, tbl);
                if usize::from(lens[head]) > LSH_STOPWORD_MAX {
                    continue;
                }
                for (w_idx, &word_val) in bits[head].iter().enumerate() {
                    let mut w = word_val;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        let ki = (w_idx << 6) | bit;
                        if ki < kf_n {
                            self.kf_votes[ki] = self.kf_votes[ki].saturating_add(1);
                        }
                        w &= w - 1;
                    }
                }
            }
        }
        self.lsh_cands.fill((0, 0));
        let mut found = 0_usize;
        for (ki, kf) in kfs.iter().enumerate() {
            let pg_i = usize::from(kf.pg_node_idx);
            let v = self.kf_votes[ki];
            if pg_i > max_old_pg || v < 6 {
                continue;
            }
            if found < self.lsh_cands.len() {
                self.lsh_cands[found] = (ki, v);
                found += 1;
            } else {
                let mut min_pos = 0_usize;
                for s in 1..self.lsh_cands.len() {
                    if self.lsh_cands[s].1 < self.lsh_cands[min_pos].1 {
                        min_pos = s;
                    }
                }
                if v > self.lsh_cands[min_pos].1 {
                    self.lsh_cands[min_pos] = (ki, v);
                }
            }
        }
        self.lsh_cands[..found].sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        found
    }

    #[must_use]
    pub(crate) const fn lsh_cand_at(&self, slot: usize) -> usize {
        self.lsh_cands[slot].0
    }

    pub(crate) fn top_lsh_matches_for_kf_pub(
        &mut self,
        place_db: &PlaceDb,
        cur_kf_idx: usize,
        max_old_pg: usize,
    ) -> usize {
        self.top_lsh_matches_for_kf(place_db, cur_kf_idx, max_old_pg)
    }

    /// Bidirectional LSH query returning top keyframes in ANY *other* `atlas_map_id != cur_map`
    /// (both earlier and later in time), prioritizing `root_map` first (`0 B` heap).
    pub(crate) fn top_lsh_matches_other_atlas(
        &mut self,
        place_db: &PlaceDb,
        pg: &PoseGraph,
        cur_kf_idx: usize,
        cur_pg: usize,
        cur_map: u16,
        min_gap: usize,
    ) -> usize {
        let kfs = place_db.keyframes_slice();
        let kf_n = kfs.len();
        let nodes = pg.nodes_slice();
        if cur_kf_idx >= kf_n || nodes.is_empty() {
            return 0;
        }
        let root_map = nodes[0].atlas_map_id;
        let (bits, lens) = place_db.lsh_tables_raw();
        self.kf_votes[..kf_n].fill(0);
        let cur_kf = &kfs[cur_kf_idx];
        let fn_cnt = usize::from(cur_kf.feat_count).min(MAX_PLACE_FEATS);
        for fi in 0..fn_cnt {
            let desc = cur_kf.feats[fi].desc;
            for tbl in 0..LSH_TABLES {
                let head = tbl * LSH_BUCKETS + lsh_bucket(desc, tbl);
                if usize::from(lens[head]) > LSH_STOPWORD_MAX {
                    continue;
                }
                for (w_idx, &word_val) in bits[head].iter().enumerate() {
                    let mut w = word_val;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        let ki = (w_idx << 6) | bit;
                        if ki < kf_n {
                            self.kf_votes[ki] = self.kf_votes[ki].saturating_add(1);
                        }
                        w &= w - 1;
                    }
                }
            }
        }
        self.lsh_cands.fill((0, 0));
        let mut found = 0_usize;
        for (ki, kf) in kfs.iter().enumerate() {
            let pg_i = usize::from(kf.pg_node_idx);
            let v = self.kf_votes[ki];
            if pg_i >= nodes.len() || pg_i.abs_diff(cur_pg) < min_gap || v < 5 {
                continue;
            }
            let other_map = nodes[pg_i].atlas_map_id;
            if other_map == cur_map {
                continue;
            }
            let rank = if other_map == root_map {
                v.saturating_add(4)
            } else {
                v
            };
            if found < self.lsh_cands.len() {
                self.lsh_cands[found] = (ki, rank);
                found += 1;
            } else {
                let mut min_pos = 0_usize;
                for s in 1..self.lsh_cands.len() {
                    if self.lsh_cands[s].1 < self.lsh_cands[min_pos].1 {
                        min_pos = s;
                    }
                }
                if rank > self.lsh_cands[min_pos].1 {
                    self.lsh_cands[min_pos] = (ki, rank);
                }
            }
        }
        self.lsh_cands[..found].sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        found
    }

    #[must_use]
    pub fn verified_obs_and_sba(&self) -> (&[StereoObservation], &[u8], &[u16]) {
        (
            &self.match_obs,
            &self.pnp_mask[..self.match_obs.len()],
            &self.match_sba_ids,
        )
    }

    fn build_old_superwindow(
        &mut self,
        place_db: &PlaceDb,
        pg: &PoseGraph,
        old_pg: usize,
        half_win: usize,
    ) -> usize {
        self.super_len = 0;
        let nodes = pg.nodes_slice();
        if old_pg >= nodes.len() || !nodes[old_pg].valid {
            return 0;
        }
        let anchor_wc = nodes[old_pg].t_wc;
        let anchor_cw = anchor_wc.inverse();
        let anchor_map = nodes[old_pg].atlas_map_id;
        let kfs = place_db.keyframes_slice();

        // Always insert center keyframe `old_pg` first, then symmetric outward neighbors
        let offsets: [isize; 7] = [0, -1, 1, -2, 2, -3, 3];
        let hw = half_win.min(3) as isize;
        let min_sep_sq = 0.065_f64 * 0.065_f64;

        for &off in &offsets {
            if off.abs() > hw || self.super_len >= MAX_SUPER_FEATS {
                break;
            }
            let nb_i = (old_pg as isize) + off;
            if nb_i < 0 || (nb_i as usize) >= nodes.len() {
                continue;
            }
            let nb_pg = nb_i as usize;
            if !nodes[nb_pg].valid || nodes[nb_pg].atlas_map_id != anchor_map {
                continue;
            }
            let Some(kf) = kfs.iter().find(|k| usize::from(k.pg_node_idx) == nb_pg) else {
                continue;
            };
            let t_old_from_nb = anchor_cw.compose(&nodes[nb_pg].t_wc);
            let fn_cnt = usize::from(kf.feat_count).min(MAX_PLACE_FEATS);
            for fi in 0..fn_cnt {
                if self.super_len >= MAX_SUPER_FEATS {
                    break;
                }
                let f = kf.feats[fi];
                if f.pt_cam[2] <= 0.30 || f.pt_cam[2] > 22.0 {
                    continue;
                }
                let p_nb = Point3::new(
                    f64::from(f.pt_cam[0]),
                    f64::from(f.pt_cam[1]),
                    f64::from(f.pt_cam[2]),
                );
                let p_old = if off == 0 {
                    p_nb
                } else {
                    t_old_from_nb.transform_point(p_nb)
                };
                if !p_old.coords.iter().all(|v| v.is_finite()) || p_old.coords.norm() > 24.0 {
                    continue;
                }
                // Deduplicate spatially close 3D points already contributed by center/closer KFs
                if off != 0 {
                    let dup = self.super_feats[..self.super_len]
                        .iter()
                        .any(|sf| (sf.pt_old_cam - p_old).norm_squared() < min_sep_sq);
                    if dup {
                        continue;
                    }
                }
                self.super_feats[self.super_len] = SuperFeature {
                    pt_old_cam: p_old,
                    desc: f.desc,
                    sba_lm_id: f.sba_lm_id,
                };
                self.super_len += 1;
            }
        }
        self.super_len
    }

    /// Verifies `(old_pg, cur_pg)` via Multi-View Covisibility Super-Window Stereo `PnP` (`0 B` heap).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_superwindow_pair(
        &mut self,
        place_db: &PlaceDb,
        pg: &PoseGraph,
        old_pg: usize,
        cur_pg: usize,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        g_old: Option<Vector3<f64>>,
        g_cur: Option<Vector3<f64>>,
        min_inliers: usize,
        max_reproj_px: f64,
    ) -> Option<MultiViewLoopMatch> {
        let cur_kf: &PlaceKeyframe = place_db.keyframe_by_pg_node(cur_pg)?;
        let cur_n = usize::from(cur_kf.feat_count).min(MAX_PLACE_FEATS);
        if cur_n < min_inliers {
            return None;
        }
        let old_n = self.build_old_superwindow(place_db, pg, old_pg, 3);
        if old_n < min_inliers {
            return None;
        }

        let f_b = rect_intr.fx() * baseline_m;
        self.match_pairs.clear();
        self.match_obs.clear();
        self.match_sba_ids.clear();
        self.cur_used.fill(false);

        // 1. Ratio-tested rBRIEF matching from current KF (`<= 96`) into multi-view super-window (`<= 384`)
        for ci in 0..cur_n {
            let fc = cur_kf.feats[ci];
            if fc.pt_cam[2] <= 0.25 || fc.pt_cam[2] > 24.0 {
                continue;
            }
            let mut best_d = u32::MAX;
            let mut second_d = u32::MAX;
            let mut best_si = usize::MAX;
            for si in 0..old_n {
                let d = fc.desc.hamming_distance(&self.super_feats[si].desc);
                if d < best_d {
                    second_d = best_d;
                    best_d = d;
                    best_si = si;
                } else if d < second_d {
                    second_d = d;
                }
            }
            if best_si == usize::MAX || best_d > 64 || (best_d as f32) > (second_d as f32) * 0.86 {
                continue;
            }
            let p_old = self.super_feats[best_si].pt_old_cam;
            let p_cur = Point3::new(
                f64::from(fc.pt_cam[0]),
                f64::from(fc.pt_cam[1]),
                f64::from(fc.pt_cam[2]),
            );
            let disp = f_b / p_cur.z;
            self.match_pairs.push((p_old, p_cur));
            self.match_obs.push(StereoObservation {
                landmark_idx: best_si as u16,
                world_pt: p_old,
                u_left: f64::from(fc.u),
                v_left: f64::from(fc.v),
                u_right: f64::from(fc.u) - disp,
                has_stereo: true,
                weight: 1.0,
            });
        }
        if self.match_pairs.len() < 8 {
            return None;
        }

        // 2. Gravity-aligned 2-pt / Kabsch 3-pt RANSAC -> T_curr_from_old_init
        let seed = ((old_pg as u64).wrapping_mul(37)) ^ (cur_pg as u64) ^ 0x9E37_79B9_7F4A_7C15;
        let t_curr_from_old_init = ransac_gravity_2pt_or_kabsch_reproj(
            &self.match_pairs,
            &self.match_obs,
            g_old,
            g_cur,
            None,
            rect_intr,
            baseline_m,
            seed,
        )?;

        // 3. Guided SearchByProjection over ALL <= 384 super-window landmarks into current KF
        self.match_obs.clear();
        self.match_sba_ids.clear();
        self.cur_used.fill(false);
        for si in 0..old_n {
            if self.match_obs.len() >= MAX_PLACE_FEATS {
                break;
            }
            let sf = self.super_feats[si];
            let p_proj = t_curr_from_old_init.transform_point(sf.pt_old_cam);
            if p_proj.z <= 0.25 || p_proj.z > 24.0 {
                continue;
            }
            let Some((up, vp)) = rect_intr.project_pinhole(p_proj) else {
                continue;
            };
            let mut best_d = u32::MAX;
            let mut best_ci = usize::MAX;
            for ci in 0..cur_n {
                if self.cur_used[ci] {
                    continue;
                }
                let fc = cur_kf.feats[ci];
                let du = f64::from(fc.u) - up;
                let dv = f64::from(fc.v) - vp;
                if du * du + dv * dv > 20.0 * 20.0 {
                    continue;
                }
                let d = sf.desc.hamming_distance(&fc.desc);
                if d < best_d {
                    best_d = d;
                    best_ci = ci;
                }
            }
            if best_ci == usize::MAX || best_d > 76 {
                continue;
            }
            let fc = cur_kf.feats[best_ci];
            if fc.pt_cam[2] <= 0.25 || fc.pt_cam[2] > 24.0 {
                continue;
            }
            self.cur_used[best_ci] = true;
            let disp = f_b / f64::from(fc.pt_cam[2]);
            self.match_obs.push(StereoObservation {
                landmark_idx: si as u16,
                world_pt: sf.pt_old_cam,
                u_left: f64::from(fc.u),
                v_left: f64::from(fc.v),
                u_right: f64::from(fc.u) - disp,
                has_stereo: true,
                weight: 1.0,
            });
            self.match_sba_ids.push(sf.sba_lm_id);
        }
        let obs_n = self.match_obs.len();
        if obs_n < min_inliers {
            return None;
        }

        self.pnp_mask[..obs_n].fill(0);
        let pnp_cfg = StereoPnpConfig {
            max_iterations: 12,
            huber_delta_px: 2.0,
            chi2_mono_thresh: 5.991,
            chi2_stereo_thresh: 7.815,
            gyro_prior_weight: 0.0,
            min_inliers,
        };
        let res = solve_stereo_pnp_gn(
            &self.match_obs,
            t_curr_from_old_init,
            rect_intr,
            baseline_m,
            None,
            pnp_cfg,
            &mut self.pnp_mask[..obs_n],
        );
        if !res.valid || res.inlier_count < min_inliers || res.mean_reproj_px > max_reproj_px {
            return None;
        }
        let (span_u, span_v) = inlier_uv_span(&self.match_obs, &self.pnp_mask[..obs_n]);
        if span_u < 65.0 && span_v < 65.0 {
            return None;
        }
        // Strict gravity alignment check between old_cam and cur_cam via estimated rotation
        if let (Some(go), Some(gc)) = (g_old, g_cur) {
            let pred_gc = res.t_cam_from_world.rotation_matrix() * go.normalize();
            if pred_gc.dot(&gc.normalize()) < 0.965 {
                return None;
            }
        }

        Some(MultiViewLoopMatch {
            old_pg_idx: old_pg,
            cur_pg_idx: cur_pg,
            t_old_from_curr: res.t_cam_from_world.inverse(),
            inliers: res.inlier_count,
            mean_reproj_px: res.mean_reproj_px,
            min_trans_info: res.min_trans_info,
            obs_count: obs_n,
        })
    }

    /// Welds all verified inlier correspondences from the last `verify_superwindow_pair` call
    /// directly into `GlobalSparseBa` (`0 B` heap).
    pub fn record_last_match_into_sba(
        &self,
        old_pg: usize,
        cur_pg: usize,
        old_wc: &Pose3,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        sba: &mut GlobalSparseBa,
    ) -> usize {
        let mut added = 0_usize;
        let f_b = rect_intr.fx() * baseline_m;
        for (i, ob) in self.match_obs.iter().enumerate() {
            if i >= self.pnp_mask.len() || self.pnp_mask[i] == 0 {
                continue;
            }
            let sba_id = self.match_sba_ids[i];
            if sba_id != u16::MAX {
                if sba.record_observation(
                    cur_pg,
                    sba_id,
                    ob.u_left,
                    ob.v_left,
                    ob.u_right,
                    ob.has_stereo,
                ) {
                    added += 1;
                }
            } else if (0.35..=20.0).contains(&ob.world_pt.z)
                && let Some((uo, vo)) = rect_intr.project_pinhole(ob.world_pt)
            {
                let pos_w = old_wc.transform_point(ob.world_pt);
                let new_id = sba.register_landmark(old_pg, ob.world_pt, pos_w);
                if new_id != u16::MAX {
                    let uo_r = uo - f_b / ob.world_pt.z;
                    let _ = sba.record_observation(old_pg, new_id, uo, vo, uo_r, true);
                    if sba.record_observation(
                        cur_pg,
                        new_id,
                        ob.u_left,
                        ob.v_left,
                        ob.u_right,
                        ob.has_stereo,
                    ) {
                        added += 1;
                    }
                }
            }
        }
        added
    }

    /// Finalize Multi-View Cross-Atlas Relocalization & Uncovered Revisit Welding (`0 B` heap).
    ///
    /// 1. **Pass A (Unmerged Atlas Submaps):** Bridges disconnected blackout submaps via global
    ///    16-table LSH + Multi-View Super-Window `PnP` (no spatial distance limit), severing
    ///    poisoned blackout tethers on merge.
    /// 2. **Pass B (Uncovered Start-End / Long Revisits):** Closes uncovered long-span revisits
    ///    (e.g. returning to a start room at oblique angles) under strict PCM + gravity gates
    ///    and welds all verified landmarks directly into `GlobalLoopBa` & `GlobalSparseBa`.
    #[allow(clippy::too_many_arguments)]
    pub fn close_atlas_and_revisits_finalize(
        &mut self,
        place_db: &PlaceDb,
        pg: &mut PoseGraph,
        global_ba: &mut GlobalLoopBa,
        sba: &mut GlobalSparseBa,
        pcm: &mut PcmLoopFilter,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
    ) -> usize {
        let n = pg.node_count();
        let kf_n = place_db.len();
        if n < 60 || kf_n < 40 {
            return 0;
        }
        let mut closed = 0_usize;

        // Pass A: Unmerged Atlas submap bridging (bridges blackout splits even if drifted > 3.5 m!)
        let root_map = pg.nodes_slice()[0].atlas_map_id;
        let has_unmerged = pg
            .nodes_slice()
            .iter()
            .take(n)
            .any(|nd| nd.valid && nd.atlas_map_id != root_map);
        if has_unmerged {
            let mut cross_added = 0_usize;
            for kf_i in (0..kf_n).step_by(2) {
                if cross_added >= 16 {
                    break;
                }
                let cur_pg = usize::from(place_db.keyframes_slice()[kf_i].pg_node_idx);
                if cur_pg >= n || cur_pg < 20 {
                    continue;
                }
                let cur_map = pg.nodes_slice()[cur_pg].atlas_map_id;
                if cur_map == root_map {
                    continue;
                }
                let c_n = self.top_lsh_matches_for_kf(place_db, kf_i, cur_pg.saturating_sub(15));
                let g_cur = pg.nodes_slice()[cur_pg]
                    .has_gravity
                    .then_some(pg.nodes_slice()[cur_pg].gravity_cam_unit);
                for slot in 0..c_n.min(8) {
                    let old_kf_i = self.lsh_cands[slot].0;
                    let old_pg = usize::from(place_db.keyframes_slice()[old_kf_i].pg_node_idx);
                    if old_pg >= cur_pg.saturating_sub(15) {
                        continue;
                    }
                    if pg.nodes_slice()[old_pg].atlas_map_id == cur_map {
                        continue;
                    }
                    let g_old = pg.nodes_slice()[old_pg]
                        .has_gravity
                        .then_some(pg.nodes_slice()[old_pg].gravity_cam_unit);
                    let Some(m) = self.verify_superwindow_pair(
                        place_db, pg, old_pg, cur_pg, rect_intr, baseline_m, g_old, g_cur, 18, 1.25,
                    ) else {
                        continue;
                    };
                    if !pcm.verify_and_insert(old_pg, cur_pg, m.t_old_from_curr, false, true) {
                        continue;
                    }
                    let edge_idx = pg.edge_count();
                    let w_r = 480.0 + (m.inliers as f64) * 10.0;
                    let w_t = 240.0 + (m.inliers as f64) * 5.0;
                    if pg.add_edge(old_pg, cur_pg, m.t_old_from_curr, w_r, w_t, true) {
                        let (obs_sl, mask_sl, _) = self.verified_obs_and_sba();
                        global_ba.record_verified_loop(old_pg, cur_pg, edge_idx, obs_sl, mask_sl);
                        if let Some(old_wc) = pg.node_pose(old_pg) {
                            let _ = self.record_last_match_into_sba(
                                old_pg, cur_pg, &old_wc, rect_intr, baseline_m, sba,
                            );
                        }
                        cross_added += 1;
                        closed += 1;
                        break;
                    }
                }
            }
            if cross_added > 0 {
                let _ = pg.optimize(20);
            }
        }

        // Pass B: Uncovered long-span / return-room revisits (strict PCM + gravity verified!)
        let tail_lo = (kf_n * 55) / 100;
        let mut revisit_added = 0_usize;
        let mut last_cur_pg = 0_usize;
        for kf_i in (tail_lo..kf_n).step_by(4) {
            if revisit_added >= 18 {
                break;
            }
            let cur_pg = usize::from(place_db.keyframes_slice()[kf_i].pg_node_idx);
            if cur_pg < 80 || cur_pg >= n || cur_pg.saturating_sub(last_cur_pg) < 12 {
                continue;
            }
            // Skip if cur_pg already sits inside a dense existing loop neighborhood
            let already_covered = pg
                .edges_slice()
                .iter()
                .any(|e| e.is_loop && usize::from(e.to_idx).abs_diff(cur_pg) <= 18);
            if already_covered {
                continue;
            }
            let Some(cur_wc) = pg.node_pose(cur_pg) else {
                continue;
            };
            let g_cur = pg.nodes_slice()[cur_pg]
                .has_gravity
                .then_some(pg.nodes_slice()[cur_pg].gravity_cam_unit);
            let c_n = self.top_lsh_matches_for_kf(place_db, kf_i, cur_pg.saturating_sub(65));
            for slot in 0..c_n.min(6) {
                let old_kf_i = self.lsh_cands[slot].0;
                let old_pg = usize::from(place_db.keyframes_slice()[old_kf_i].pg_node_idx);
                if old_pg >= cur_pg.saturating_sub(65) {
                    continue;
                }
                let Some(old_wc) = pg.node_pose(old_pg) else {
                    continue;
                };
                if cur_wc.translation_error_m(&old_wc) > 6.0 {
                    continue;
                }
                let g_old = pg.nodes_slice()[old_pg]
                    .has_gravity
                    .then_some(pg.nodes_slice()[old_pg].gravity_cam_unit);
                let Some(m) = self.verify_superwindow_pair(
                    place_db, pg, old_pg, cur_pg, rect_intr, baseline_m, g_old, g_cur, 14, 1.45,
                ) else {
                    continue;
                };
                if !pcm.verify_and_insert(old_pg, cur_pg, m.t_old_from_curr, false, m.inliers >= 16)
                {
                    continue;
                }
                let edge_idx = pg.edge_count();
                let w_r = 450.0 + (m.inliers as f64) * 10.0;
                let w_t = 225.0 + (m.inliers as f64) * 5.0;
                if pg.add_edge(old_pg, cur_pg, m.t_old_from_curr, w_r, w_t, true) {
                    let (obs_sl, mask_sl, _) = self.verified_obs_and_sba();
                    global_ba.record_verified_loop(old_pg, cur_pg, edge_idx, obs_sl, mask_sl);
                    let _ = self.record_last_match_into_sba(
                        old_pg, cur_pg, &old_wc, rect_intr, baseline_m, sba,
                    );
                    revisit_added += 1;
                    closed += 1;
                    last_cur_pg = cur_pg;
                    break;
                }
            }
        }
        if revisit_added > 0 {
            let _ = pg.optimize(16);
        }
        closed
    }
}
