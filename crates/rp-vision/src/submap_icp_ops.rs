use nalgebra::{Matrix3, Vector3};
use rp_domain::Pose3;

use crate::pose_graph::PoseGraph;

pub(crate) const MAX_SUBMAP_PTS: usize = 2048;
pub(crate) const VOXEL_TABLE_CAP: usize = 8192;
pub(crate) const VOXEL_MASK: usize = VOXEL_TABLE_CAP - 1;
pub(crate) const VOXEL_EMPTY: u16 = u16::MAX;

pub(crate) const GRID_XY: usize = 40;
pub(crate) const GRID_Z: usize = 24;
pub(crate) const GRID_LEN: usize = GRID_XY * GRID_XY * GRID_Z;
pub(crate) const GRID_CELL_M: f32 = 0.25;

pub(crate) fn try_push_voxel_pt(
    p_gl: Vector3<f64>,
    inv_cell: f64,
    voxel_keys: &mut [u64],
    voxel_vals: &mut [u16],
    dst: &mut Vec<[f32; 3]>,
) {
    if dst.len() >= MAX_SUBMAP_PTS || p_gl.norm_squared() > 100.0 {
        return;
    }
    let key = pack_voxel_key(
        (p_gl.x * inv_cell).floor() as i32,
        (p_gl.y * inv_cell).floor() as i32,
        (p_gl.z * inv_cell).floor() as i32,
    );
    let mut slot = hash_voxel(key);
    for _ in 0..8 {
        let v = voxel_vals[slot];
        if v == VOXEL_EMPTY {
            voxel_keys[slot] = key;
            voxel_vals[slot] = dst.len() as u16;
            dst.push([p_gl.x as f32, p_gl.y as f32, p_gl.z as f32]);
            return;
        }
        if voxel_keys[slot] == key {
            return;
        }
        slot = (slot + 1) & VOXEL_MASK;
    }
}

pub(crate) fn chamfer_3d_pass(chamfer: &mut [u8]) {
    let plane = GRID_XY * GRID_XY;
    for gz in 0..GRID_Z {
        for gy in 0..GRID_XY {
            let row = gz * plane + gy * GRID_XY;
            for gx in 0..GRID_XY {
                let i = row + gx;
                let mut v = chamfer[i];
                if gx > 0 {
                    v = v.min(chamfer[i - 1].saturating_add(1));
                }
                if gy > 0 {
                    v = v.min(chamfer[i - GRID_XY].saturating_add(1));
                }
                if gz > 0 {
                    v = v.min(chamfer[i - plane].saturating_add(1));
                }
                chamfer[i] = v;
            }
        }
    }
    for gz in (0..GRID_Z).rev() {
        for gy in (0..GRID_XY).rev() {
            let row = gz * plane + gy * GRID_XY;
            for gx in (0..GRID_XY).rev() {
                let i = row + gx;
                let mut v = chamfer[i];
                if gx + 1 < GRID_XY {
                    v = v.min(chamfer[i + 1].saturating_add(1));
                }
                if gy + 1 < GRID_XY {
                    v = v.min(chamfer[i + GRID_XY].saturating_add(1));
                }
                if gz + 1 < GRID_Z {
                    v = v.min(chamfer[i + plane].saturating_add(1));
                }
                chamfer[i] = v;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn find_uncovered_revisit(
    pg: &PoseGraph,
    cur_idx: usize,
    max_old: usize,
    cur_wc: &Pose3,
    gravity_w: Vector3<f64>,
    max_horiz_m: f64,
    max_3d_m: f64,
    require_large_angle: bool,
) -> Option<usize> {
    find_uncovered_revisit_with_gap(
        pg,
        cur_idx,
        max_old,
        cur_wc,
        gravity_w,
        max_horiz_m,
        max_3d_m,
        require_large_angle,
        45,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn find_uncovered_revisit_with_gap(
    pg: &PoseGraph,
    cur_idx: usize,
    max_old: usize,
    cur_wc: &Pose3,
    gravity_w: Vector3<f64>,
    max_horiz_m: f64,
    max_3d_m: f64,
    require_large_angle: bool,
    loop_excl_gap: usize,
) -> Option<usize> {
    if cur_idx < 75 {
        return None;
    }
    let g_unit = gravity_w.normalize();
    let max_old = max_old.min(cur_idx - 75);
    let edges = pg.edges_slice();
    let (mut best_old, mut best_dist) = (None, max_3d_m);
    let mut old_idx = 0_usize;
    while old_idx <= max_old {
        if let Some(old_wc) = pg.node_pose(old_idx) {
            let dp = cur_wc.translation() - old_wc.translation();
            let d3 = dp.norm();
            if d3 < best_dist {
                let dz = dp.dot(&g_unit);
                let dh = (d3 * d3 - dz * dz).max(0.0).sqrt();
                let ang_ok = !require_large_angle
                    || cur_wc.rotation_error_rad(&old_wc) >= 55.0_f64.to_radians();
                if dh <= max_horiz_m
                    && ang_ok
                    && !edges.iter().any(|e| {
                        e.is_loop
                            && usize::from(e.from_idx).abs_diff(old_idx) <= loop_excl_gap
                            && usize::from(e.to_idx).abs_diff(cur_idx) <= loop_excl_gap
                    })
                {
                    best_dist = d3;
                    best_old = Some(old_idx);
                }
            }
        }
        old_idx += 4;
    }
    best_old
}

pub(crate) fn gravity_leveled_rotation(gravity_w: Vector3<f64>) -> Matrix3<f64> {
    let z_up = (-gravity_w).normalize();
    let ref_v = if z_up.x.abs() < 0.85 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let y_axis = z_up.cross(&ref_v).normalize();
    let x_axis = y_axis.cross(&z_up).normalize();
    Matrix3::from_rows(&[x_axis.transpose(), y_axis.transpose(), z_up.transpose()])
}

pub(crate) fn insert_distinct_peak(
    peaks: &mut [(u32, f64, Vector3<f64>); 4],
    score: u32,
    yaw: f64,
    t: Vector3<f64>,
) {
    for p in peaks.iter_mut() {
        if p.0 < u32::MAX && (p.2 - t).norm() < 0.45 && (p.1 - yaw).abs() < 8.0_f64.to_radians() {
            if score < p.0 {
                *p = (score, yaw, t);
                peaks.sort_by_key(|x| x.0);
            }
            return;
        }
    }
    peaks[3] = (score, yaw, t);
    peaks.sort_by_key(|x| x.0);
}

#[inline]
pub(crate) const fn pack_voxel_key(vx: i32, vy: i32, vz: i32) -> u64 {
    let x = ((vx as i64 + 1_048_576) as u64) & 0x1F_FFFF;
    let y = ((vy as i64 + 1_048_576) as u64) & 0x1F_FFFF;
    let z = ((vz as i64 + 1_048_576) as u64) & 0x1F_FFFF;
    (x << 42) | (y << 21) | z
}

#[inline]
pub(crate) const fn hash_voxel(key: u64) -> usize {
    let mut h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h as usize) & VOXEL_MASK
}

pub(crate) fn shift_window_rigidly_to(
    world_from_rect0: &mut Pose3,
    opt_wc: Pose3,
    keyframes: &mut [crate::local_ba::KeyframeEntry; crate::local_ba::LOCAL_BA_MAX_KFS],
    landmarks: &mut [crate::local_ba::MapLandmark],
) -> Pose3 {
    let delta_w = opt_wc.compose(&world_from_rect0.inverse());
    shift_window_by_delta(&delta_w, world_from_rect0, keyframes, landmarks);
    delta_w
}

pub(crate) fn shift_window_by_delta(
    delta_w: &Pose3,
    world_from_rect0: &mut Pose3,
    keyframes: &mut [crate::local_ba::KeyframeEntry; crate::local_ba::LOCAL_BA_MAX_KFS],
    landmarks: &mut [crate::local_ba::MapLandmark],
) {
    let delta_w_inv = delta_w.inverse();
    *world_from_rect0 = delta_w.compose(world_from_rect0);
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
}

/// Resumable zero-allocation state for time-sliced `SubmapIcpCloser` execution inside `NekoSlice`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SubmapSliceJob {
    pub old_idx: usize,
    pub cur_idx: usize,
    pub old_wc: Pose3,
    pub cur_wc: Pose3,
    pub r_gl: Matrix3<f64>,
    pub origin: Vector3<f64>,
    pub grid_origin: [f32; 3],
    pub next_yi: i32,
    pub peaks: [(u32, f64, Vector3<f64>); 4],
    pub coarse_cands: [(f64, Vector3<f64>); 5],
    pub refine_started: bool,
    pub next_cand: usize,
    pub cand_iter: u8,
    pub cand_yaw: f64,
    pub cand_t: Vector3<f64>,
    pub id_inliers: usize,
    pub id_rmse: f64,
    pub best_yaw: f64,
    pub best_t: Vector3<f64>,
    pub best_inliers: usize,
    pub best_rmse: f64,
    pub best_tgt_hits: usize,
}

pub(crate) fn scan_chamfer_yaw_slice(
    source_pts: &[[f32; 3]],
    chamfer: &[u8],
    grid_origin: [f32; 3],
    peaks: &mut [(u32, f64, Vector3<f64>); 4],
    yi_start: i32,
    yi_end_incl: i32,
) {
    let (ox, oy, oz) = (grid_origin[0], grid_origin[1], grid_origin[2]);
    let inv_c = 1.0_f32 / GRID_CELL_M;
    let step = (source_pts.len() / 128).max(1);
    let mut rot_pts = [[0.0_f32; 3]; 144];
    for yi in yi_start..=yi_end_incl {
        let yaw = (f64::from(yi) * 4.0).to_radians();
        let (sy, cy_f) = (yaw.sin() as f32, yaw.cos() as f32);
        let (mut rn, mut si) = (0_usize, 0_usize);
        while si < source_pts.len() && rn < 144 {
            let p = source_pts[si];
            rot_pts[rn] = [cy_f * p[0] - sy * p[1], sy * p[0] + cy_f * p[1], p[2]];
            rn += 1;
            si += step;
        }
        for dzi in -4_i32..=4_i32 {
            let dz = (dzi as f32) * 0.30;
            for dyi in -5_i32..=5_i32 {
                let dy = (dyi as f32) * 0.36;
                for dxi in -5_i32..=5_i32 {
                    let dx = (dxi as f32) * 0.36;
                    let mut score = 0_u32;
                    for p in &rot_pts[..rn] {
                        let (gx, gy, gz) = (
                            ((p[0] + dx - ox) * inv_c) as isize,
                            ((p[1] + dy - oy) * inv_c) as isize,
                            ((p[2] + dz - oz) * inv_c) as isize,
                        );
                        if gx >= 0
                            && (gx as usize) < GRID_XY
                            && gy >= 0
                            && (gy as usize) < GRID_XY
                            && gz >= 0
                            && (gz as usize) < GRID_Z
                        {
                            let idx = (gz as usize * GRID_XY + gy as usize) * GRID_XY + gx as usize;
                            score += u32::from(chamfer[idx].min(4));
                        } else {
                            score += 5;
                        }
                    }
                    if score < peaks[3].0 {
                        insert_distinct_peak(
                            peaks,
                            score,
                            yaw,
                            Vector3::new(f64::from(dx), f64::from(dy), f64::from(dz)),
                        );
                    }
                }
            }
        }
    }
}

pub(crate) fn build_voxel_hash(
    target_pts: &[[f32; 3]],
    inv_vox: f64,
    voxel_keys: &mut [u64],
    voxel_vals: &mut [u16],
) {
    voxel_vals.fill(VOXEL_EMPTY);
    for (ti, p) in target_pts.iter().enumerate() {
        let key = pack_voxel_key(
            (f64::from(p[0]) * inv_vox).floor() as i32,
            (f64::from(p[1]) * inv_vox).floor() as i32,
            (f64::from(p[2]) * inv_vox).floor() as i32,
        );
        let mut slot = hash_voxel(key);
        for _ in 0..8 {
            if voxel_vals[slot] == VOXEL_EMPTY {
                voxel_keys[slot] = key;
                voxel_vals[slot] = ti as u16;
                break;
            }
            if voxel_keys[slot] == key {
                break;
            }
            slot = (slot + 1) & VOXEL_MASK;
        }
    }
}

pub(crate) fn query_voxel_nearest(
    target_pts: &[[f32; 3]],
    voxel_keys: &[u64],
    voxel_vals: &[u16],
    p: Vector3<f64>,
    inv_vox: f64,
    max_r_sq: f64,
) -> Option<(usize, f64)> {
    let (bx, by, bz) = (
        (p.x * inv_vox).floor() as i32,
        (p.y * inv_vox).floor() as i32,
        (p.z * inv_vox).floor() as i32,
    );
    let (mut best_ti, mut best_d2) = (usize::MAX, max_r_sq);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let key = pack_voxel_key(bx + dx, by + dy, bz + dz);
                let mut slot = hash_voxel(key);
                for _ in 0..8 {
                    let v = voxel_vals[slot];
                    if v == VOXEL_EMPTY {
                        break;
                    }
                    if voxel_keys[slot] == key {
                        let ti = usize::from(v);
                        let tp = target_pts[ti];
                        let (ex, ey, ez) = (
                            p.x - f64::from(tp[0]),
                            p.y - f64::from(tp[1]),
                            p.z - f64::from(tp[2]),
                        );
                        let d2 = ex * ex + ey * ey + ez * ez;
                        if d2 < best_d2 || (d2 <= best_d2 && ti < best_ti) {
                            best_d2 = d2;
                            best_ti = ti;
                        }
                        break;
                    }
                    slot = (slot + 1) & VOXEL_MASK;
                }
            }
        }
    }
    (best_ti != usize::MAX).then_some((best_ti, best_d2))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_inlier_spread(
    source_pts: &[[f32; 3]],
    target_pts: &[[f32; 3]],
    voxel_keys: &[u64],
    voxel_vals: &[u16],
    yaw: f64,
    t: Vector3<f64>,
    inv_vox: f64,
    max_r: f64,
) -> (f64, f64, f64) {
    let max_r_sq = max_r * max_r;
    let (sy, cy) = yaw.sin_cos();
    let (mut sum, mut sum_outer, mut cnt) =
        (Vector3::<f64>::zeros(), Matrix3::<f64>::zeros(), 0_usize);
    for sp in source_pts {
        let (sx, sy_p, sz) = (f64::from(sp[0]), f64::from(sp[1]), f64::from(sp[2]));
        let p_tr = Vector3::new(
            cy * sx - sy * sy_p + t.x,
            sy * sx + cy * sy_p + t.y,
            sz + t.z,
        );
        if query_voxel_nearest(target_pts, voxel_keys, voxel_vals, p_tr, inv_vox, max_r_sq)
            .is_some()
        {
            sum += p_tr;
            sum_outer += p_tr * p_tr.transpose();
            cnt += 1;
        }
    }
    if cnt < 10 {
        return (0.0, 0.0, 0.0);
    }
    let inv_n = 1.0 / (cnt as f64);
    let mean = sum * inv_n;
    let eig = (sum_outer * inv_n - mean * mean.transpose()).symmetric_eigenvalues();
    let mut s = [
        eig[0].max(0.0).sqrt(),
        eig[1].max(0.0).sqrt(),
        eig[2].max(0.0).sqrt(),
    ];
    s.sort_by(f64::total_cmp);
    (s[2], s[1], s[0])
}
