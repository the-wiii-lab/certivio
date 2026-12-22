use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, se3_log, skew3};

use crate::pose_graph::{PoseGraphEdge, PoseGraphNode};

#[derive(Debug, Clone, Copy)]
pub struct SbaLandmark {
    pub pos_w: Point3<f64>,
    pub pt_in_host: [f32; 3],
    pub host_kf: u16,
    pub obs_count: u16,
    pub last_kf: u16,
    pub valid: u8,
}

impl Default for SbaLandmark {
    fn default() -> Self {
        Self {
            pos_w: Point3::origin(),
            pt_in_host: [0.0; 3],
            host_kf: u16::MAX,
            obs_count: 0,
            last_kf: u16::MAX,
            valid: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SbaObs {
    pub kf_idx: u16,
    pub lm_idx: u16,
    pub u_l: f32,
    pub v_l: f32,
    pub u_r: f32,
    pub has_stereo: u8,
    pub active: u8,
}

#[inline]
pub(crate) fn row_pose_right(j_c: &Vector3<f64>, pc: &Vector3<f64>) -> SVector<f64, 6> {
    let jr = j_c.cross(pc);
    SVector::<f64, 6>::new(jr.x, jr.y, jr.z, -j_c.x, -j_c.y, -j_c.z)
}

#[inline]
pub(crate) fn add_sym3(dst: &mut [f64; 6], m: &Matrix3<f64>) {
    dst[0] += m[(0, 0)];
    dst[1] += m[(0, 1)];
    dst[2] += m[(0, 2)];
    dst[3] += m[(1, 1)];
    dst[4] += m[(1, 2)];
    dst[5] += m[(2, 2)];
}

#[inline]
pub(crate) fn invert_sym3(s: &[f64; 6]) -> [f64; 6] {
    let m = Matrix3::new(s[0], s[1], s[2], s[1], s[3], s[4], s[2], s[4], s[5]);
    if let Some(chol) = m.cholesky() {
        let inv = chol.inverse();
        if inv.iter().all(|v| v.is_finite()) {
            return [
                inv[(0, 0)],
                inv[(0, 1)],
                inv[(0, 2)],
                inv[(1, 1)],
                inv[(1, 2)],
                inv[(2, 2)],
            ];
        }
    }
    [1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-3]
}

#[inline]
pub(crate) fn mul_sym3_vec(s: &[f64; 6], v: &[f64; 3]) -> [f64; 3] {
    [
        s[0] * v[0] + s[1] * v[1] + s[2] * v[2],
        s[1] * v[0] + s[3] * v[1] + s[4] * v[2],
        s[2] * v[0] + s[4] * v[1] + s[5] * v[2],
    ]
}

#[inline]
pub(crate) fn se3_adjoint(t: &Pose3) -> SMatrix<f64, 6, 6> {
    let r: Matrix3<f64> = t.rotation_matrix();
    let tr = skew3(t.translation()) * r;
    let mut adj = SMatrix::<f64, 6, 6>::zeros();
    adj.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
    adj.fixed_view_mut::<3, 3>(3, 0).copy_from(&tr);
    adj.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
    adj
}

#[inline]
pub(crate) fn scale_rows_6(m: &SMatrix<f64, 6, 6>, w: &[f64; 6]) -> SMatrix<f64, 6, 6> {
    let mut out = *m;
    for r in 0..6 {
        let wr = w[r];
        for c in 0..6 {
            out[(r, c)] *= wr;
        }
    }
    out
}

/// Evaluates the full joint stereo Huber + SE(3) edge + 2-DoF gravity objective (`0` allocs).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn eval_sba_total_cost(
    n: usize,
    m_edges: usize,
    obs: &[SbaObs],
    lm_active: &[u8],
    lm_cand: &[Point3<f64>],
    cand_poses: &[Pose3],
    edges: &[PoseGraphEdge],
    edge_w_diag: &[[f64; 6]],
    nodes: &[PoseGraphNode],
    use_grav: bool,
    gw: Vector3<f64>,
    grav_w: f64,
    intr: PinholeRadTan,
    baseline_m: f64,
    w_px: f64,
    huber_px: f64,
    gnc_mu: Option<f64>,
) -> f64 {
    let (fx, fy, cx, cy) = (intr.fx(), intr.fy(), intr.cx(), intr.cy());
    let mut total = 0.0_f64;

    for &ob in obs {
        if ob.active == 0 {
            continue;
        }
        let li = usize::from(ob.lm_idx);
        if lm_active[li] == 0 {
            continue;
        }
        let ki = usize::from(ob.kf_idx);
        let t_i = cand_poses[ki];
        let pc = t_i.rotation_matrix().transpose() * (lm_cand[li].coords - t_i.translation());
        if !(0.30..=25.0).contains(&pc.z) {
            total += w_px * huber_px * 25.0;
            continue;
        }
        let inv_z = 1.0 / pc.z;
        let ru = fx * pc.x * inv_z + cx - f64::from(ob.u_l);
        let rv = fy * pc.y * inv_z + cy - f64::from(ob.v_l);
        let rur = if ob.has_stereo != 0 {
            fx * (pc.x - baseline_m) * inv_z + cx - f64::from(ob.u_r)
        } else {
            0.0
        };
        let err_sq = ru * ru + rv * rv + rur * rur;
        let err = err_sq.sqrt();
        let gnc_w = gnc_mu.map_or(1.0, |mu| {
            crate::cert_viba::gnc_tls_weight(err_sq, crate::cert_viba::default_gnc_cutoff_px(), mu)
        });
        if gnc_w <= 1e-6 {
            continue;
        }
        total += if err <= huber_px {
            0.5 * w_px * gnc_w * err_sq
        } else {
            w_px * gnc_w * huber_px * (err - 0.5 * huber_px)
        };
    }

    for (e, w_diag) in edges.iter().take(m_edges).zip(edge_w_diag.iter()) {
        let i = usize::from(e.from_idx);
        let j = usize::from(e.to_idx);
        let t_ij = cand_poses[i].relative_to(&cand_poses[j]);
        let err_arr = se3_log(&e.t_from_to.inverse().compose(&t_ij));
        for d in 0..6 {
            total += 0.5 * w_diag[d] * err_arr[d] * err_arr[d];
        }
    }

    if use_grav {
        for (node, pose) in nodes.iter().zip(cand_poses.iter()).take(n).skip(1) {
            if node.has_gravity {
                let err_g = pose.rotation_matrix() * node.gravity_cam_unit - gw;
                total += 0.5 * grav_w * err_g.norm_squared();
            }
        }
    }
    total
}

/// Anchors SBA landmarks to current `PoseGraph` poses and filters gross outlier observations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn init_sba_landmarks_and_filter_obs(
    n: usize,
    landmarks: &mut [SbaLandmark],
    obs: &mut [SbaObs],
    work_poses: &[Pose3],
    lm_kf_count: &mut [u16],
    lm_active: &mut [u8],
    intr: PinholeRadTan,
    baseline_m: f64,
    max_init_px: f64,
) -> (usize, usize) {
    let lm_count = landmarks.len();
    for (j, lm) in landmarks.iter_mut().enumerate() {
        let hk = usize::from(lm.host_kf);
        if lm.valid != 0 && hk < n {
            let pt_c = Point3::new(
                f64::from(lm.pt_in_host[0]),
                f64::from(lm.pt_in_host[1]),
                f64::from(lm.pt_in_host[2]),
            );
            lm.pos_w = work_poses[hk].transform_point(pt_c);
        }
        lm_kf_count[j] = 0;
        lm_active[j] = 0;
    }

    let (fx, fy, cx, cy) = (intr.fx(), intr.fy(), intr.cx(), intr.cy());
    let mut inlier_obs = 0_usize;
    for ob in obs.iter_mut() {
        let ki = usize::from(ob.kf_idx);
        let li = usize::from(ob.lm_idx);
        if ki >= n || li >= lm_count || landmarks[li].valid == 0 {
            ob.active = 0;
            continue;
        }
        let pc = work_poses[ki]
            .inverse()
            .transform_point(landmarks[li].pos_w);
        if !(0.35..=22.0).contains(&pc.z) {
            ob.active = 0;
            continue;
        }
        let inv_z = 1.0 / pc.z;
        let du = fx * pc.x * inv_z + cx - f64::from(ob.u_l);
        let dv = fy * pc.y * inv_z + cy - f64::from(ob.v_l);
        let mut ok = du * du + dv * dv <= max_init_px * max_init_px;
        if ok && ob.has_stereo != 0 {
            let dur = fx * (pc.x - baseline_m) * inv_z + cx - f64::from(ob.u_r);
            ok = dur.abs() <= max_init_px;
        }
        ob.active = u8::from(ok);
        if ok {
            lm_kf_count[li] = lm_kf_count[li].saturating_add(1);
            inlier_obs += 1;
        }
    }

    let mut active_lms = 0_usize;
    for j in 0..lm_count {
        if lm_kf_count[j] >= 2 {
            lm_active[j] = 1;
            active_lms += 1;
        }
    }
    (active_lms, inlier_obs)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_sba_place_loop_obs(
    sba: &mut crate::global_sba::GlobalSparseBa,
    place_db: &crate::place_db::PlaceDb,
    old_kf_idx: usize,
    old_pg_idx: usize,
    curr_pg_idx: usize,
    old_t_wc: &Pose3,
    intr: PinholeRadTan,
    baseline_m: f64,
    obs: &[crate::pnp::StereoObservation],
    mask: &[u8],
    live_lms: &mut [crate::local_ba::MapLandmark],
) {
    if old_pg_idx >= crate::pose_graph::MAX_PG_NODES
        || curr_pg_idx >= crate::pose_graph::MAX_PG_NODES
    {
        return;
    }
    let f_b = intr.fx() * baseline_m;
    let mut weld_pairs = [(u16::MAX, 0.0_f64, 0.0_f64); 64];
    let mut weld_n = 0_usize;
    for (i, o) in obs.iter().enumerate() {
        if i >= mask.len() || mask[i] == 0 || sba.obs_count() + 2 > crate::global_sba::MAX_SBA_OBS {
            break;
        }
        let Some((existing_id, pt_old, u_old, v_old)) =
            place_db.feature_sba_info(old_kf_idx, usize::from(o.landmark_idx))
        else {
            continue;
        };
        let lm_id = if existing_id != u16::MAX && usize::from(existing_id) < sba.landmark_count() {
            existing_id
        } else {
            let p_c = Point3::new(
                f64::from(pt_old[0]),
                f64::from(pt_old[1]),
                f64::from(pt_old[2]),
            );
            let id = sba.register_landmark(old_pg_idx, p_c, old_t_wc.transform_point(p_c));
            if id != u16::MAX {
                let u_r_old = f64::from(u_old) - f_b / p_c.z.max(0.35);
                let _ = sba.record_observation(
                    old_pg_idx,
                    id,
                    f64::from(u_old),
                    f64::from(v_old),
                    u_r_old,
                    true,
                );
            }
            id
        };
        if lm_id != u16::MAX {
            let _ = sba.record_observation(
                curr_pg_idx,
                lm_id,
                o.u_left,
                o.v_left,
                o.u_right,
                o.has_stereo,
            );
            if weld_n < weld_pairs.len() {
                weld_pairs[weld_n] = (lm_id, o.u_left, o.v_left);
                weld_n += 1;
            }
        }
    }
    if weld_n > 0 {
        let _ = sba.weld_live_landmarks(&weld_pairs[..weld_n], live_lms);
    }
}

pub(crate) fn record_sba_world_reobs(
    sba: &mut crate::global_sba::GlobalSparseBa,
    pg_node_idx: usize,
    world_map: &crate::world_map::WorldMap,
    matches: &[crate::world_map::WorldMapMatch],
    mask: &[u8],
    live_lms: &mut [crate::local_ba::MapLandmark],
) {
    if pg_node_idx >= crate::pose_graph::MAX_PG_NODES {
        return;
    }
    let mut weld_pairs = [(u16::MAX, 0.0_f64, 0.0_f64); 64];
    let mut weld_n = 0_usize;
    for (i, m) in matches.iter().enumerate() {
        if i >= mask.len() || mask[i] == 0 {
            continue;
        }
        if let Some(wlm) = world_map.get(m.map_idx)
            && wlm.sba_lm_id != u16::MAX
        {
            let _ = sba.record_observation(
                pg_node_idx,
                wlm.sba_lm_id,
                m.obs.u_left,
                m.obs.v_left,
                m.obs.u_right,
                m.obs.has_stereo,
            );
            if weld_n < weld_pairs.len() {
                weld_pairs[weld_n] = (wlm.sba_lm_id, m.obs.u_left, m.obs.v_left);
                weld_n += 1;
            }
        }
    }
    if weld_n > 0 {
        let _ = sba.weld_live_landmarks(&weld_pairs[..weld_n], live_lms);
    }
}

/// Zero-alloc 3D Landmark Welding: merges duplicate newer `SbaLandmark` tracks whose live
/// `MapLandmark` projects within `3.5 px` of a verified historical loop/re-observation,
/// rewriting past `SbaObs` onto the historical landmark ID and redirecting future KFs.
pub(crate) fn weld_sba_landmark_batch(
    landmarks: &mut [SbaLandmark],
    obs: &mut [SbaObs],
    live_lms: &mut [crate::local_ba::MapLandmark],
    pairs: &[(u16, f64, f64)],
) -> usize {
    const MAX_MERGES: usize = 48;
    let lm_count = landmarks.len();
    let mut merges = [(u16::MAX, u16::MAX); MAX_MERGES];
    let mut m_cnt = 0_usize;

    for &(keep_id, u_l, v_l) in pairs {
        let keep_i = usize::from(keep_id);
        if keep_i >= lm_count || landmarks[keep_i].valid == 0 {
            continue;
        }
        let mut best_live = usize::MAX;
        let mut best_d2 = 2.2_f64 * 2.2_f64;
        for (idx, lm) in live_lms.iter().enumerate() {
            if !lm.active {
                continue;
            }
            let du = f64::from(lm.last_u) - u_l;
            let dv = f64::from(lm.last_v) - v_l;
            let d2 = du * du + dv * dv;
            if d2 <= best_d2 {
                best_d2 = d2;
                best_live = idx;
            }
        }
        if best_live == usize::MAX {
            continue;
        }
        let dup_id = live_lms[best_live].sba_lm_id;
        live_lms[best_live].sba_lm_id = keep_id;
        if dup_id == u16::MAX || dup_id == keep_id {
            continue;
        }
        let dup_i = usize::from(dup_id);
        if dup_i >= lm_count || landmarks[dup_i].valid == 0 {
            continue;
        }
        // Strictly acyclic merge: retire newer landmark into older landmark
        let keep_host = landmarks[keep_i].host_kf;
        let dup_host = landmarks[dup_i].host_kf;
        if dup_host < keep_host || (dup_host == keep_host && dup_id < keep_id) {
            live_lms[best_live].sba_lm_id = dup_id;
            continue;
        }
        let mut conflict = false;
        for &(d0, k0) in &merges[..m_cnt] {
            if d0 == dup_id || d0 == keep_id || k0 == dup_id {
                conflict = true;
                break;
            }
        }
        if !conflict && m_cnt < MAX_MERGES {
            merges[m_cnt] = (dup_id, keep_id);
            m_cnt += 1;
        }
    }

    if m_cnt == 0 {
        return 0;
    }

    let mut welded = 0_usize;
    let mut kf_seen = [0_u8; crate::pose_graph::MAX_PG_NODES];
    for &(dup_id, keep_id) in &merges[..m_cnt] {
        let dup_i = usize::from(dup_id);
        let keep_i = usize::from(keep_id);
        kf_seen.fill(0);
        for ob in obs.iter() {
            if ob.active != 0 && ob.lm_idx == keep_id {
                let ki = usize::from(ob.kf_idx);
                if ki < kf_seen.len() {
                    kf_seen[ki] = 1;
                }
            }
        }
        let mut max_kf = landmarks[keep_i].last_kf;
        for ob in obs.iter_mut() {
            if ob.active != 0 && ob.lm_idx == dup_id {
                let ki = usize::from(ob.kf_idx);
                if ki < kf_seen.len() && kf_seen[ki] == 0 {
                    ob.lm_idx = keep_id;
                    kf_seen[ki] = 1;
                    landmarks[keep_i].obs_count = landmarks[keep_i].obs_count.saturating_add(1);
                    if max_kf == u16::MAX || ob.kf_idx > max_kf {
                        max_kf = ob.kf_idx;
                    }
                    welded += 1;
                } else {
                    ob.active = 0;
                }
            }
        }
        landmarks[keep_i].last_kf = max_kf;
        landmarks[dup_i].valid = 0;
        for lm in live_lms.iter_mut() {
            if lm.sba_lm_id == dup_id {
                lm.sba_lm_id = keep_id;
            }
        }
    }
    welded
}

/// Zero-allocation cross-submap 3D landmark welding after a 4-DoF Submap ICP loop closure.
/// Matches multi-view landmarks hosted in `[cur_lo..=cur_hi]` to nearby landmarks hosted in
/// `[old_lo..=old_hi]` within `max_dist_m` (3D world Euclidean) and redirects SBA observations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn weld_submap_landmarks_3d_ops(
    pg: &crate::pose_graph::PoseGraph,
    landmarks: &mut [SbaLandmark],
    obs: &mut [SbaObs],
    old_lo: usize,
    old_hi: usize,
    cur_lo: usize,
    cur_hi: usize,
    max_dist_m: f64,
) -> usize {
    const MAX_OLD: usize = 768;
    const MAX_MERGES: usize = 256;
    let mut old_ids = [0_u16; MAX_OLD];
    let mut old_pts = [[0.0_f32; 3]; MAX_OLD];
    let mut old_n = 0_usize;

    for (idx, lm) in landmarks.iter().enumerate() {
        if lm.valid == 0 || lm.obs_count < 2 {
            continue;
        }
        let hk = usize::from(lm.host_kf);
        if hk < old_lo || hk > old_hi {
            continue;
        }
        if let Some(t_wh) = pg.node_pose(hk) {
            let p = t_wh.transform_point(Point3::new(
                f64::from(lm.pt_in_host[0]),
                f64::from(lm.pt_in_host[1]),
                f64::from(lm.pt_in_host[2]),
            ));
            if old_n < MAX_OLD {
                old_ids[old_n] = idx as u16;
                old_pts[old_n] = [p.x as f32, p.y as f32, p.z as f32];
                old_n += 1;
            }
        }
    }
    if old_n < 16 {
        return 0;
    }

    let max_d2 = (max_dist_m * max_dist_m) as f32;
    let mut used_old = [0_u8; MAX_OLD];
    let mut merges = [(0_u16, 0_u16); MAX_MERGES];
    let mut m_cnt = 0_usize;

    for (idx, lm) in landmarks.iter().enumerate() {
        if m_cnt >= MAX_MERGES {
            break;
        }
        if lm.valid == 0 || lm.obs_count < 2 {
            continue;
        }
        let hk = usize::from(lm.host_kf);
        if hk < cur_lo || hk > cur_hi {
            continue;
        }
        let Some(t_wh) = pg.node_pose(hk) else {
            continue;
        };
        let p = t_wh.transform_point(Point3::new(
            f64::from(lm.pt_in_host[0]),
            f64::from(lm.pt_in_host[1]),
            f64::from(lm.pt_in_host[2]),
        ));
        let (px, py, pz) = (p.x as f32, p.y as f32, p.z as f32);
        let mut best_oi = usize::MAX;
        let mut best_d2 = max_d2;
        for oi in 0..old_n {
            if used_old[oi] != 0 {
                continue;
            }
            let op = old_pts[oi];
            let dx = px - op[0];
            let dy = py - op[1];
            let dz = pz - op[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_oi = oi;
            }
        }
        if best_oi != usize::MAX {
            used_old[best_oi] = 1;
            merges[m_cnt] = (idx as u16, old_ids[best_oi]);
            m_cnt += 1;
        }
    }
    if m_cnt == 0 {
        return 0;
    }

    let mut welded = 0_usize;
    let mut kf_seen = [0_u8; crate::pose_graph::MAX_PG_NODES];
    for &(dup_id, keep_id) in &merges[..m_cnt] {
        let dup_i = usize::from(dup_id);
        let keep_i = usize::from(keep_id);
        kf_seen.fill(0);
        for ob in obs.iter() {
            if ob.active != 0 && ob.lm_idx == keep_id {
                let ki = usize::from(ob.kf_idx);
                if ki < kf_seen.len() {
                    kf_seen[ki] = 1;
                }
            }
        }
        let mut max_kf = landmarks[keep_i].last_kf;
        for ob in obs.iter_mut() {
            if ob.active != 0 && ob.lm_idx == dup_id {
                let ki = usize::from(ob.kf_idx);
                if ki < kf_seen.len() && kf_seen[ki] == 0 {
                    ob.lm_idx = keep_id;
                    kf_seen[ki] = 1;
                    landmarks[keep_i].obs_count = landmarks[keep_i].obs_count.saturating_add(1);
                    if max_kf == u16::MAX || ob.kf_idx > max_kf {
                        max_kf = ob.kf_idx;
                    }
                    welded += 1;
                } else {
                    ob.active = 0;
                }
            }
        }
        landmarks[keep_i].last_kf = max_kf;
        landmarks[dup_i].valid = 0;
    }
    welded
}

pub(crate) fn record_sba_keyframe_landmarks(
    sba: &mut crate::global_sba::GlobalSparseBa,
    pg_node_idx: usize,
    t_wc: &Pose3,
    landmarks: &mut [crate::local_ba::MapLandmark],
) {
    if pg_node_idx >= crate::pose_graph::MAX_PG_NODES
        || sba.obs_count() >= crate::global_sba::MAX_SBA_OBS
    {
        return;
    }
    let t_cw = t_wc.inverse();
    let mut recorded = 0_usize;
    for lm in landmarks.iter_mut() {
        if recorded >= 64 || sba.obs_count() >= crate::global_sba::MAX_SBA_OBS {
            break;
        }
        if !lm.active || lm.sba_lm_id == u16::MAX {
            continue;
        }
        if sba.record_observation(
            pg_node_idx,
            lm.sba_lm_id,
            f64::from(lm.last_u),
            f64::from(lm.last_v),
            lm.last_u_right,
            lm.has_last_stereo,
        ) {
            recorded += 1;
        }
    }
    for lm in landmarks.iter_mut() {
        if recorded >= 64 || sba.obs_count() >= crate::global_sba::MAX_SBA_OBS {
            break;
        }
        if !lm.active || lm.sba_lm_id != u16::MAX || (!lm.has_last_stereo && lm.track_len < 3) {
            continue;
        }
        let pc = t_cw.transform_point(lm.world_pt);
        if !(0.40..=16.0).contains(&pc.z) {
            continue;
        }
        let id = sba.register_landmark(pg_node_idx, pc, lm.world_pt);
        if id != u16::MAX {
            lm.sba_lm_id = id;
            if sba.record_observation(
                pg_node_idx,
                id,
                f64::from(lm.last_u),
                f64::from(lm.last_v),
                lm.last_u_right,
                lm.has_last_stereo,
            ) {
                recorded += 1;
            }
        }
    }
}

impl crate::global_sba::GlobalSparseBa {
    /// Exact pre-allocated static heap footprint of `GlobalSparseBa` in bytes.
    #[must_use]
    pub fn static_arena_bytes(&self) -> usize {
        self.landmarks.capacity() * size_of::<SbaLandmark>()
            + self.obs.capacity() * size_of::<SbaObs>()
            + self.obs_e.capacity() * size_of::<[f32; 18]>()
            + (self.lm_v.capacity() + self.lm_v_inv.capacity()) * size_of::<[f64; 6]>()
            + (self.lm_gl.capacity() + self.lm_tmp.capacity() + self.lm_dx.capacity())
                * size_of::<[f64; 3]>()
            + self.lm_cand.capacity() * size_of::<Point3<f64>>()
            + self.lm_active.capacity() * size_of::<u8>()
            + self.lm_kf_count.capacity() * size_of::<u16>()
            + (self.u_diag.capacity()
                + self.s_diag.capacity()
                + self.s_diag_inv.capacity()
                + self.tri_sub.capacity()
                + self.tri_s_inv.capacity()
                + self.edge_j_from.capacity())
                * size_of::<SMatrix<f64, 6, 6>>()
            + (self.tri_w.capacity()
                + self.g_p.capacity()
                + self.b_schur.capacity()
                + self.pcg_x.capacity()
                + self.pcg_r.capacity()
                + self.pcg_z.capacity()
                + self.pcg_p.capacity()
                + self.pcg_ap.capacity())
                * size_of::<SVector<f64, 6>>()
            + (self.damp_p.capacity() + self.edge_w_diag.capacity()) * size_of::<[f64; 6]>()
            + (self.work_poses.capacity() + self.cand_poses.capacity()) * size_of::<Pose3>()
    }

    /// Resets cached world landmark positions strictly from `pg` host-keyframe poses and local
    /// camera-frame stereo observations `pt_in_host` (zero clean-pose leakage in basin recovery).
    pub fn reinit_world_landmarks_from_poses(&mut self, pg: &crate::pose_graph::PoseGraph) {
        let n = pg.node_count();
        let nodes = pg.nodes_slice();
        for lm in &mut self.landmarks[..self.lm_count] {
            let hk = usize::from(lm.host_kf);
            if lm.valid != 0 && hk < n {
                let ph = Point3::new(
                    f64::from(lm.pt_in_host[0]),
                    f64::from(lm.pt_in_host[1]),
                    f64::from(lm.pt_in_host[2]),
                );
                lm.pos_w = nodes[hk].t_wc.transform_point(ph);
            } else {
                lm.pos_w = Point3::origin();
            }
        }
    }
}
