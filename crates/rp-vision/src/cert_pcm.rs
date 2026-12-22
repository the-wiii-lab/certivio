use crate::global_ba::GlobalLoopBa;
use crate::local_ba::{KeyframeEntry, LOCAL_BA_MAX_KFS, LocalBaConfig, MapLandmark};
use crate::place_db::{LoopDetection, PlaceDb};
use crate::pnp::{StereoObservation, StereoPnpConfig};
use crate::pose_graph::{MAX_PG_NODES, PoseGraph};
use crate::world_map::{WorldMap, WorldMapAnchorResult};
use nalgebra::Vector3;
use rp_domain::{Pose3, TrackingState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StereoPipelineMode {
    FrameToFrameKabsch,
    PyramidalKltPnp,
    LocalMapBa,
    LocalMapBaGyro,
    TightViSchurBa,
    CertiVioGlobalLoop,
}

/// Feature ablation bitmask on `StereoTrackerConfig` (default: all features enabled).
pub const FEAT_SO3_EPIPOLAR: u8 = 1 << 0;
pub const FEAT_LIE_BLUR: u8 = 1 << 1;
pub const FEAT_LIVE_NEURO: u8 = 1 << 2;
pub const FEAT_ALL: u8 = FEAT_SO3_EPIPOLAR | FEAT_LIE_BLUR | FEAT_LIVE_NEURO;

#[derive(Debug, Clone, Copy)]
pub struct StereoTrackerConfig {
    pub mode: StereoPipelineMode,
    pub target_tracks: usize,
    pub min_track_spacing_px: f32,
    pub min_zncc: f32,
    pub kf_min_trans_m: f64,
    pub kf_min_rot_rad: f64,
    pub kf_min_inliers: usize,
    pub kf_max_frame_gap: u32,
    pub sync_global_backend: bool,
    pub async_os_pg_bench: bool,
    pub feature_flags: u8,
    pub pnp: StereoPnpConfig,
    pub ba: LocalBaConfig,
}

impl Default for StereoTrackerConfig {
    fn default() -> Self {
        Self {
            mode: StereoPipelineMode::LocalMapBaGyro,
            target_tracks: 260,
            min_track_spacing_px: 13.0,
            min_zncc: 0.78,
            kf_min_trans_m: 0.12,
            kf_min_rot_rad: 0.10,
            kf_min_inliers: 85,
            kf_max_frame_gap: 10,
            sync_global_backend: false,
            async_os_pg_bench: false,
            feature_flags: FEAT_ALL,
            pnp: StereoPnpConfig::default(),
            ba: LocalBaConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StereoStepOutput {
    pub world_from_rect0: Pose3,
    pub tracking_state: TrackingState,
    pub active_tracks: u32,
    pub pnp_inliers: u32,
    pub stereo_triangulated: u32,
    pub mean_reproj_px: f64,
    pub need_keyframe: bool,
    pub pnp_valid: bool,
}

pub const MAX_PCM_LOOPS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservabilityStatus {
    Certified,
    WeakAxis,
    UnobservableBridge,
}

#[derive(Debug, Clone, Copy)]
pub struct PcmLoopEntry {
    pub old_pg_idx: u16,
    pub curr_pg_idx: u16,
    pub t_old_from_curr: Pose3,
    pub is_photometric: bool,
    pub active: bool,
}

impl Default for PcmLoopEntry {
    fn default() -> Self {
        Self {
            old_pg_idx: 0,
            curr_pg_idx: 0,
            t_old_from_curr: Pose3::identity(),
            is_photometric: false,
            active: false,
        }
    }
}

/// Zero-allocation Pairwise Consistent Measurement Set Maximization (PCM) loop filter
/// (Mangelson et al., ICRA 2018) using a static `256 x 256` bitset (`8 KB`) and exact
/// open-loop odometry chaining (`O(1)` per cycle check, `0` heap allocs, bit-exact).
#[derive(Debug, Clone)]
pub struct PcmLoopFilter {
    pub(crate) odom_wc: Vec<Pose3>,
    pub(crate) odom_arc_m: Vec<f64>,
    odom_count: usize,
    pub(crate) entries: Vec<PcmLoopEntry>,
    entry_count: usize,
    adj: [[u64; 4]; MAX_PCM_LOOPS],
    pub total_accepted: u64,
    pub total_rejected: u64,
}

impl PcmLoopFilter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            odom_wc: vec![Pose3::identity(); MAX_PG_NODES],
            odom_arc_m: vec![0.0; MAX_PG_NODES],
            odom_count: 0,
            entries: vec![PcmLoopEntry::default(); MAX_PCM_LOOPS],
            entry_count: 0,
            adj: [[0_u64; 4]; MAX_PCM_LOOPS],
            total_accepted: 0,
            total_rejected: 0,
        }
    }

    pub fn reset(&mut self) {
        self.odom_count = 0;
        self.entry_count = 0;
        self.adj = [[0_u64; 4]; MAX_PCM_LOOPS];
        self.total_accepted = 0;
        self.total_rejected = 0;
    }

    /// Records the immutable open-loop odometry increment when `PoseGraph` node `pg_idx` is added.
    pub fn record_odometry_node(&mut self, pg_idx: usize, rel_from_prev: Option<Pose3>) {
        self.record_odometry_node_with_extra_arc(pg_idx, rel_from_prev, 0.0);
    }

    /// Records odometry increment plus optional extra drift budget across degraded blackout gaps.
    pub fn record_odometry_node_with_extra_arc(
        &mut self,
        pg_idx: usize,
        rel_from_prev: Option<Pose3>,
        extra_arc_m: f64,
    ) {
        if pg_idx >= MAX_PG_NODES {
            return;
        }
        if pg_idx == 0 {
            self.odom_wc[0] = Pose3::identity();
            self.odom_arc_m[0] = 0.0;
        } else if let Some(rel) = rel_from_prev {
            let prev = self.odom_wc[pg_idx - 1];
            self.odom_wc[pg_idx] = prev.compose(&rel);
            self.odom_arc_m[pg_idx] =
                self.odom_arc_m[pg_idx - 1] + rel.translation().norm() + extra_arc_m.max(0.0);
        } else {
            self.odom_wc[pg_idx] = self.odom_wc[pg_idx - 1];
            self.odom_arc_m[pg_idx] = self.odom_arc_m[pg_idx - 1] + extra_arc_m.max(0.0);
        }
        if pg_idx + 1 > self.odom_count {
            self.odom_count = pg_idx + 1;
        }
    }

    /// Checks whether two loop closures `(a, b)` satisfy the arc-length-scaled SE(3) cycle bound.
    #[must_use]
    pub fn are_pairwise_consistent(&self, a: &PcmLoopEntry, b: &PcmLoopEntry) -> bool {
        let ia = usize::from(a.old_pg_idx);
        let ja = usize::from(a.curr_pg_idx);
        let ib = usize::from(b.old_pg_idx);
        let jb = usize::from(b.curr_pg_idx);
        if ia >= self.odom_count
            || ja >= self.odom_count
            || ib >= self.odom_count
            || jb >= self.odom_count
        {
            return true;
        }
        let t_odom_ja_jb = self.odom_wc[ja].inverse().compose(&self.odom_wc[jb]);
        let t_odom_ib_ia = self.odom_wc[ib].inverse().compose(&self.odom_wc[ia]);
        // Cycle: ia -> ja (loop a) -> jb (odom) -> ib (inv loop b) -> ia (odom)
        let cycle = a
            .t_old_from_curr
            .compose(&t_odom_ja_jb)
            .compose(&b.t_old_from_curr.inverse())
            .compose(&t_odom_ib_ia);
        let err_t = cycle.translation().norm();
        let err_r = cycle.rotation_error_rad(&Pose3::identity());

        let arc_m = (self.odom_arc_m[ia] - self.odom_arc_m[ib]).abs()
            + (self.odom_arc_m[ja] - self.odom_arc_m[jb]).abs();
        let tol_t = (0.30 + 0.022 * arc_m).min(12.0);
        let tol_r = (0.14 + 0.004 * arc_m).min(0.85);
        err_t <= tol_t && err_r <= tol_r
    }

    /// Direct SE(3) single-loop cycle check against the accumulated inertial-visual odometry arc.
    /// Prevents even the first adversarial neural loop proposal from violating physical drift bounds.
    #[must_use]
    pub fn is_odometry_cycle_consistent(
        &self,
        old_pg_idx: usize,
        curr_pg_idx: usize,
        t_old_from_curr: Pose3,
    ) -> bool {
        if old_pg_idx >= self.odom_count
            || curr_pg_idx >= self.odom_count
            || old_pg_idx >= curr_pg_idx
        {
            return false;
        }
        let t_odom = self.odom_wc[old_pg_idx]
            .inverse()
            .compose(&self.odom_wc[curr_pg_idx]);
        let cycle = t_odom.inverse().compose(&t_old_from_curr);
        let err_t = cycle.translation().norm();
        let err_r = cycle.rotation_error_rad(&Pose3::identity());
        let arc_m = (self.odom_arc_m[curr_pg_idx] - self.odom_arc_m[old_pg_idx]).abs();
        let tol_t = (0.35 + 0.045 * arc_m).min(12.0);
        let tol_r = (0.18 + 0.008 * arc_m).min(0.90);
        err_t <= tol_t && err_r <= tol_r
    }

    /// Verifies a proposed loop closure against existing consistent loops via static-bitset PCM.
    /// Returns `true` if consistent and inserted; `false` if quarantined as an outlier loop.
    pub fn verify_and_insert(
        &mut self,
        old_pg_idx: usize,
        curr_pg_idx: usize,
        t_old_from_curr: Pose3,
        is_photometric: bool,
        high_confidence: bool,
    ) -> bool {
        let cand = PcmLoopEntry {
            old_pg_idx: old_pg_idx as u16,
            curr_pg_idx: curr_pg_idx as u16,
            t_old_from_curr,
            is_photometric,
            active: true,
        };
        let mut active_n = 0_usize;
        let mut consistent_n = 0_usize;
        let mut mask = [0_u64; 4];

        for k in 0..self.entry_count {
            if !self.entries[k].active {
                continue;
            }
            active_n += 1;
            if self.are_pairwise_consistent(&cand, &self.entries[k]) {
                consistent_n += 1;
                mask[k >> 6] |= 1_u64 << (k & 63);
            }
        }

        let accept = if active_n == 0 {
            true
        } else if active_n == 1 {
            consistent_n >= 1 || (!is_photometric && high_confidence)
        } else if is_photometric {
            consistent_n >= (active_n.div_ceil(2)).max(1)
        } else {
            // Crisp rBRIEF/WorldMap loop must agree with at least 1/3 of active clique (or >=2 loops)
            let req = (active_n / 3).max(1);
            consistent_n >= req || (high_confidence && consistent_n >= 1)
        };

        if !accept {
            self.total_rejected = self.total_rejected.saturating_add(1);
            return false;
        }

        if self.entry_count < MAX_PCM_LOOPS {
            let idx = self.entry_count;
            self.entries[idx] = cand;
            self.adj[idx] = mask;
            for k in 0..idx {
                if (mask[k >> 6] & (1_u64 << (k & 63))) != 0 {
                    self.adj[k][idx >> 6] |= 1_u64 << (idx & 63);
                }
            }
            self.entry_count += 1;
        }
        self.total_accepted = self.total_accepted.saturating_add(1);
        true
    }

    /// Returns the size of the largest pairwise-consistent loop clique in the static bitset.
    #[must_use]
    pub fn consistent_clique_size(&self) -> usize {
        if self.entry_count == 0 {
            return 0;
        }
        let mut best = 1_usize;
        for i in 0..self.entry_count {
            if !self.entries[i].active {
                continue;
            }
            let mut deg = 1_usize;
            for w in self.adj[i] {
                deg += w.count_ones() as usize;
            }
            if deg > best {
                best = deg;
            }
        }
        best
    }
}

impl Default for PcmLoopFilter {
    fn default() -> Self {
        Self::new()
    }
}

const CRLB_HIST_BINS: usize = 256;
const CRLB_HIST_MIN_M: f64 = 5.0e-4;
const CRLB_HIST_MAX_M: f64 = 5.0;

/// Real-time Cramér-Rao Lower Bound (CRLB) & Schur Fisher Information Observability Certificate.
/// Quantifies per-frame worst-axis position uncertainty (`sigma_pos = sigma_px / sqrt(lambda_min)`),
/// maintains a zero-alloc 256-bin log-spaced quantile histogram (`p50`, `p90`), and detects
/// unobservable / degenerate axes mathematically with zero heap allocations.
#[derive(Debug, Clone, Copy)]
pub struct ObservabilityCertificate {
    pub certified_frames: u64,
    pub weak_axis_frames: u64,
    pub unobservable_frames: u64,
    pub crlb_samples: u64,
    pub crlb_sum_m: f64,
    pub crlb_max_m: f64,
    pub last_crlb_pos_m: f64,
    pub last_status: Option<ObservabilityStatus>,
    crlb_hist: [u32; CRLB_HIST_BINS],
}

impl Default for ObservabilityCertificate {
    fn default() -> Self {
        Self {
            certified_frames: 0,
            weak_axis_frames: 0,
            unobservable_frames: 0,
            crlb_samples: 0,
            crlb_sum_m: 0.0,
            crlb_max_m: 0.0,
            last_crlb_pos_m: 0.0,
            last_status: None,
            crlb_hist: [0; CRLB_HIST_BINS],
        }
    }
}

impl ObservabilityCertificate {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn hist_bin(crlb_m: f64) -> usize {
        let log_min = CRLB_HIST_MIN_M.ln();
        let log_span = CRLB_HIST_MAX_M.ln() - log_min;
        let t = ((crlb_m.clamp(CRLB_HIST_MIN_M, CRLB_HIST_MAX_M).ln() - log_min) / log_span)
            .clamp(0.0, 1.0);
        (t * ((CRLB_HIST_BINS - 1) as f64)).round() as usize
    }

    #[inline]
    fn bin_center_mm(bin: usize) -> f64 {
        let log_min = CRLB_HIST_MIN_M.ln();
        let log_span = CRLB_HIST_MAX_M.ln() - log_min;
        let t = (bin as f64) / ((CRLB_HIST_BINS - 1) as f64);
        (log_min + t * log_span).exp() * 1000.0
    }

    /// Updates certificate statistics from the visual-inertial `PnP` translational Schur Fisher
    /// minimum eigenvalue `min_trans_info` (in `px^2 / m^2`) and reprojection RMSE (`0` allocs).
    pub fn record_frame(
        &mut self,
        pnp_accepted: bool,
        degeneracy_active: bool,
        min_trans_info: f64,
        mean_reproj_px: f64,
    ) -> ObservabilityStatus {
        const SIGMA_PX: f64 = 1.5;
        let status = if pnp_accepted {
            let crlb_m = if min_trans_info > 1e-3 && min_trans_info.is_finite() {
                (SIGMA_PX / min_trans_info.sqrt()).min(CRLB_HIST_MAX_M)
            } else {
                CRLB_HIST_MAX_M
            };
            self.last_crlb_pos_m = crlb_m;
            self.crlb_samples = self.crlb_samples.saturating_add(1);
            self.crlb_sum_m += crlb_m;
            if crlb_m > self.crlb_max_m {
                self.crlb_max_m = crlb_m;
            }
            let b = Self::hist_bin(crlb_m);
            self.crlb_hist[b] = self.crlb_hist[b].saturating_add(1);
            if !degeneracy_active && crlb_m <= 0.15 && mean_reproj_px <= 2.5 {
                self.certified_frames = self.certified_frames.saturating_add(1);
                ObservabilityStatus::Certified
            } else {
                self.weak_axis_frames = self.weak_axis_frames.saturating_add(1);
                ObservabilityStatus::WeakAxis
            }
        } else {
            self.unobservable_frames = self.unobservable_frames.saturating_add(1);
            self.last_crlb_pos_m = f64::INFINITY;
            ObservabilityStatus::UnobservableBridge
        };
        self.last_status = Some(status);
        status
    }

    #[must_use]
    pub fn certified_ratio(&self) -> f64 {
        let total = self.certified_frames + self.weak_axis_frames + self.unobservable_frames;
        if total == 0 {
            0.0
        } else {
            (self.certified_frames as f64) / (total as f64)
        }
    }

    #[must_use]
    pub fn mean_crlb_pos_mm(&self) -> f64 {
        if self.crlb_samples == 0 {
            0.0
        } else {
            (self.crlb_sum_m / (self.crlb_samples as f64)) * 1000.0
        }
    }

    #[must_use]
    pub fn quantile_crlb_pos_mm(&self, q: f64) -> f64 {
        if self.crlb_samples == 0 {
            return 0.0;
        }
        let target = ((self.crlb_samples as f64) * q.clamp(0.0, 1.0)).ceil() as u64;
        let mut acc = 0_u64;
        for (bin, &cnt) in self.crlb_hist.iter().enumerate() {
            acc += u64::from(cnt);
            if acc >= target.max(1) {
                return Self::bin_center_mm(bin);
            }
        }
        CRLB_HIST_MAX_M * 1000.0
    }

    #[must_use]
    pub fn p50_crlb_pos_mm(&self) -> f64 {
        self.quantile_crlb_pos_mm(0.50)
    }

    #[must_use]
    pub fn p90_crlb_pos_mm(&self) -> f64 {
        self.quantile_crlb_pos_mm(0.90)
    }
}

/// Applies a verified `WorldMap` covisibility anchor loop through the `PcmLoopFilter`,
/// `PoseGraph`, and `GlobalLoopBa`, returning `(LoopDetection, Option<delta_w>)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_covis_anchor_loop(
    kf_id: u64,
    last_loop_kf_id: u64,
    new_node_idx: usize,
    g_opt: Option<Vector3<f64>>,
    anc: WorldMapAnchorResult,
    covis_obs: &[StereoObservation],
    world_from_rect0: &mut Pose3,
    keyframes: &mut [KeyframeEntry; LOCAL_BA_MAX_KFS],
    landmarks: &mut [MapLandmark],
    pose_graph: &mut PoseGraph,
    global_ba: &mut GlobalLoopBa,
    pcm: &mut PcmLoopFilter,
    place_db: &mut PlaceDb,
    world_map: &mut WorldMap,
    rect_intr: rp_domain::PinholeRadTan,
    baseline_m: f64,
    pnp_cfg: StereoPnpConfig,
) -> Option<(LoopDetection, Option<Pose3>, Pose3)> {
    if kf_id <= last_loop_kf_id.saturating_add(10) || anc.inliers < 10 || anc.mean_reproj_px > 1.65
    {
        return None;
    }
    let host_pg_idx = anc.host_pg_idx?;
    if new_node_idx < host_pg_idx + 12 {
        return None;
    }
    let host_wc = pose_graph.node_pose(host_pg_idx)?;
    let g_ok = g_opt.is_none_or(|g| {
        let gn = g.norm();
        if gn <= 1.0 {
            return true;
        }
        let gu = g / gn;
        let g_cur = world_from_rect0.rotation_matrix().transpose() * gu;
        let g_anc = anc.solo_wc.rotation_matrix().transpose() * gu;
        g_cur.dot(&g_anc) >= 0.978
    });
    if !g_ok {
        return None;
    }
    let t_old_from_curr = host_wc.inverse().compose(&anc.solo_wc);
    if !pcm.verify_and_insert(
        host_pg_idx,
        new_node_idx,
        t_old_from_curr,
        false,
        anc.inliers >= 14,
    ) {
        return None;
    }
    let edge_idx = pose_graph.edge_count();
    if !pose_graph.add_edge(
        host_pg_idx,
        new_node_idx,
        t_old_from_curr,
        280.0,
        140.0,
        true,
    ) {
        return None;
    }
    let n_covis = anc.inliers.min(covis_obs.len());
    global_ba.record_verified_world_loop(
        host_pg_idx,
        new_node_idx,
        edge_idx,
        &host_wc,
        &covis_obs[..n_covis],
    );
    if pose_graph.optimize(12) == 0 {
        return None;
    }
    let bundles = global_ba.bundle_count();
    if bundles > 0 && (bundles <= 6 || bundles.is_multiple_of(4)) {
        let _ = global_ba.refine_pose_graph(pose_graph, rect_intr, baseline_m, pnp_cfg, 2);
    }
    let mut shift_delta = None;
    let mut last_pg = *world_from_rect0;
    if let Some(opt_wc) = pose_graph.node_pose(new_node_idx) {
        let old_wc = *world_from_rect0;
        let shift_t = old_wc.translation_error_m(&opt_wc);
        let shift_r = old_wc.rotation_error_rad(&opt_wc);
        if shift_t > 0.03
            && shift_t <= 1.2
            && shift_r <= 0.25
            && anc.inliers >= 12
            && anc.mean_reproj_px <= 1.50
        {
            let delta_w = opt_wc.compose(&old_wc.inverse());
            let delta_w_inv = delta_w.inverse();
            *world_from_rect0 = opt_wc;
            for kf in keyframes.iter_mut() {
                if kf.valid {
                    kf.t_cw = kf.t_cw.compose(&delta_w_inv);
                }
            }
            for lm in landmarks.iter_mut() {
                if lm.active || lm.has_any_window_obs(keyframes) {
                    lm.world_pt = delta_w.transform_point(lm.world_pt);
                    lm.is_anchored = false;
                }
            }
            shift_delta = Some(delta_w);
        }
        last_pg = *world_from_rect0;
    }
    place_db.sync_poses_from_pose_graph(pose_graph);
    world_map.sync_from_pose_graph(pose_graph);
    Some((
        LoopDetection {
            old_kf_idx: host_pg_idx,
            old_pg_node_idx: host_pg_idx,
            old_kf_id: 0,
            t_old_from_curr,
            inliers: anc.inliers,
            mean_reproj_px: anc.mean_reproj_px,
            is_photometric: false,
        },
        shift_delta,
        last_pg,
    ))
}
