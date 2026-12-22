use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{MAX_ICP_ITERATIONS, Point3d, Pose3};

use crate::scratch::{VOXEL_SLOT_EMPTY, VOXEL_TABLE_SIZE, VisionScratch, VoxelHashScratch};

#[derive(Debug, Clone, Copy)]
pub struct IcpConfig {
    pub max_iterations: usize,
    pub voxel_size_m: f64,
    pub max_correspondence_dist_m: f64,
    pub geman_mcclure_kappa_m: f64,
    pub convergence_translation_m: f64,
    pub convergence_rotation_rad: f64,
    pub min_inliers: usize,
}

impl Default for IcpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 25,
            voxel_size_m: 0.35,
            max_correspondence_dist_m: 0.75,
            geman_mcclure_kappa_m: 0.25,
            convergence_translation_m: 1e-5,
            convergence_rotation_rad: 1e-5,
            min_inliers: 12,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IcpResult {
    pub delta_pose: Pose3,
    pub inlier_count: usize,
    pub rmse_m: f64,
    pub iterations: usize,
    pub converged: bool,
}

pub fn register_icp_point_to_point(
    initial_guess: Pose3,
    cfg: IcpConfig,
    scratch: &mut VisionScratch,
) -> IcpResult {
    let target_len = scratch.prev_cloud.len();
    let source_len = scratch.curr_cloud.len();
    if target_len < cfg.min_inliers || source_len < cfg.min_inliers {
        return IcpResult {
            delta_pose: initial_guess,
            inlier_count: 0,
            rmse_m: 0.0,
            iterations: 0,
            converged: false,
        };
    }

    let inv_voxel = 1.0 / cfg.voxel_size_m.max(1e-3);
    build_voxel_index(
        scratch.prev_cloud.as_slice(),
        inv_voxel,
        &mut scratch.voxel_grid,
    );

    let max_dist_sq = cfg.max_correspondence_dist_m * cfg.max_correspondence_dist_m;
    let kappa_sq = cfg.geman_mcclure_kappa_m * cfg.geman_mcclure_kappa_m;
    let max_iters = cfg.max_iterations.min(MAX_ICP_ITERATIONS);

    let mut current_pose = initial_guess;
    let mut last_inliers = 0_usize;
    let mut last_rmse = 0.0_f64;
    let mut iter_done = 0_usize;
    let mut converged = false;

    for iter in 0..max_iters {
        iter_done = iter + 1;
        scratch.icp_correspondences.clear();

        let target = scratch.prev_cloud.as_slice();
        let source = scratch.curr_cloud.as_slice();

        let mut sq_err_sum = 0.0_f64;
        for (si, &src_pt) in source.iter().enumerate() {
            let p_trans = current_pose.transform_point(Point3::new(src_pt.x, src_pt.y, src_pt.z));
            if let Some((ti, dist_sq)) = query_nearest_voxel(
                &p_trans,
                target,
                inv_voxel,
                max_dist_sq,
                &scratch.voxel_grid,
            ) {
                let denom = kappa_sq + dist_sq;
                let weight = (kappa_sq * kappa_sq) / (denom * denom);
                if scratch
                    .icp_correspondences
                    .push((si as u32, ti, weight))
                    .is_ok()
                {
                    sq_err_sum += dist_sq;
                }
            }
        }

        let inliers = scratch.icp_correspondences.len();
        last_inliers = inliers;
        if inliers < cfg.min_inliers {
            break;
        }
        last_rmse = (sq_err_sum / (inliers as f64)).sqrt();

        let Some(step_delta) = solve_weighted_kabsch(
            source,
            target,
            &current_pose,
            scratch.icp_correspondences.as_slice(),
        ) else {
            break;
        };

        current_pose = step_delta.compose(&current_pose);

        let dt = step_delta.translation().norm();
        let dr = step_delta.rotation_error_rad(&Pose3::identity());
        if dt < cfg.convergence_translation_m && dr < cfg.convergence_rotation_rad {
            converged = true;
            break;
        }
    }

    IcpResult {
        delta_pose: current_pose,
        inlier_count: last_inliers,
        rmse_m: last_rmse,
        iterations: iter_done,
        converged,
    }
}

fn solve_weighted_kabsch(
    source: &[Point3d],
    target: &[Point3d],
    current_pose: &Pose3,
    correspondences: &[(u32, u32, f64)],
) -> Option<Pose3> {
    let mut w_sum = 0.0_f64;
    let mut mean_src = Vector3::<f64>::zeros();
    let mut mean_tgt = Vector3::<f64>::zeros();

    for &(si, ti, w) in correspondences {
        let sp = source[si as usize];
        let p_src = current_pose
            .transform_point(Point3::new(sp.x, sp.y, sp.z))
            .coords;
        let tp = target[ti as usize];
        let p_tgt = Vector3::new(tp.x, tp.y, tp.z);
        mean_src += p_src * w;
        mean_tgt += p_tgt * w;
        w_sum += w;
    }

    if w_sum < 1e-12 {
        return None;
    }
    mean_src /= w_sum;
    mean_tgt /= w_sum;

    let mut cov = Matrix3::<f64>::zeros();
    for &(si, ti, w) in correspondences {
        let sp = source[si as usize];
        let p_src = current_pose
            .transform_point(Point3::new(sp.x, sp.y, sp.z))
            .coords
            - mean_src;
        let tp = target[ti as usize];
        let p_tgt = Vector3::new(tp.x, tp.y, tp.z) - mean_tgt;
        cov += (p_tgt * p_src.transpose()) * w;
    }

    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;

    let det = (u * v_t).determinant();
    let mut d = Matrix3::<f64>::identity();
    if det < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let rot = u * d * v_t;
    let trans = mean_tgt - rot * mean_src;
    Pose3::from_rotation_matrix_and_translation(rot, trans).ok()
}

#[inline]
fn pack_voxel_key(vx: i32, vy: i32, vz: i32) -> i64 {
    let x = i64::from(vx) & 0x1F_FFFF;
    let y = i64::from(vy) & 0x1F_FFFF;
    let z = i64::from(vz) & 0x1F_FFFF;
    (x << 42) | (y << 21) | z
}

#[inline]
fn hash_voxel_key(key: i64) -> usize {
    let mut h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    (h as usize) & (VOXEL_TABLE_SIZE - 1)
}

fn build_voxel_index(points: &[Point3d], inv_voxel: f64, grid: &mut VoxelHashScratch) {
    grid.clear();
    for (idx, p) in points.iter().enumerate() {
        let vx = (p.x * inv_voxel).floor() as i32;
        let vy = (p.y * inv_voxel).floor() as i32;
        let vz = (p.z * inv_voxel).floor() as i32;
        let key = pack_voxel_key(vx, vy, vz);
        let mut slot = hash_voxel_key(key);

        for _ in 0..32 {
            let cur = grid.point_indices[slot];
            if cur == VOXEL_SLOT_EMPTY {
                grid.keys[slot] = key;
                grid.point_indices[slot] = idx as u32;
                if grid.occupied_slots.len() < grid.occupied_slots.capacity() {
                    grid.occupied_slots.push(slot as u32);
                }
                break;
            }
            if grid.keys[slot] == key {
                break;
            }
            slot = (slot + 1) & (VOXEL_TABLE_SIZE - 1);
        }
    }
}

fn query_nearest_voxel(
    query: &Point3<f64>,
    target: &[Point3d],
    inv_voxel: f64,
    max_dist_sq: f64,
    grid: &VoxelHashScratch,
) -> Option<(u32, f64)> {
    let bx = (query.x * inv_voxel).floor() as i32;
    let by = (query.y * inv_voxel).floor() as i32;
    let bz = (query.z * inv_voxel).floor() as i32;

    let mut best_idx = VOXEL_SLOT_EMPTY;
    let mut best_dist_sq = max_dist_sq;

    for dx in -1_i32..=1 {
        for dy in -1_i32..=1 {
            for dz in -1_i32..=1 {
                let key = pack_voxel_key(bx + dx, by + dy, bz + dz);
                let mut slot = hash_voxel_key(key);
                for _ in 0..32 {
                    let pt_idx = grid.point_indices[slot];
                    if pt_idx == VOXEL_SLOT_EMPTY {
                        break;
                    }
                    if grid.keys[slot] == key {
                        let tp = target[pt_idx as usize];
                        let ddx = query.x - tp.x;
                        let ddy = query.y - tp.y;
                        let ddz = query.z - tp.z;
                        let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                        if d2 < best_dist_sq {
                            best_dist_sq = d2;
                            best_idx = pt_idx;
                        }
                        break;
                    }
                    slot = (slot + 1) & (VOXEL_TABLE_SIZE - 1);
                }
            }
        }
    }

    if best_idx == VOXEL_SLOT_EMPTY {
        None
    } else {
        Some((best_idx, best_dist_sq))
    }
}

pub fn register_icp_point_to_plane(
    initial_guess: Pose3,
    cfg: IcpConfig,
    scratch: &mut VisionScratch,
) -> IcpResult {
    let target_len = scratch.prev_cloud.len();
    let source_len = scratch.curr_cloud.len();
    if target_len < cfg.min_inliers || source_len < cfg.min_inliers {
        return IcpResult {
            delta_pose: initial_guess,
            inlier_count: 0,
            rmse_m: 0.0,
            iterations: 0,
            converged: false,
        };
    }

    let inv_voxel = 1.0 / cfg.voxel_size_m.max(1e-3);
    build_voxel_index(
        scratch.prev_cloud.as_slice(),
        inv_voxel,
        &mut scratch.voxel_grid,
    );
    estimate_target_normals(
        scratch.prev_cloud.as_slice(),
        inv_voxel,
        &scratch.voxel_grid,
        &mut scratch.target_normals,
    );

    let max_dist_sq = cfg.max_correspondence_dist_m * cfg.max_correspondence_dist_m;
    let kappa_sq = cfg.geman_mcclure_kappa_m * cfg.geman_mcclure_kappa_m;
    let max_iters = cfg.max_iterations.min(MAX_ICP_ITERATIONS);

    let mut current_pose = initial_guess;
    let mut last_inliers = 0_usize;
    let mut last_rmse = 0.0_f64;
    let mut iter_done = 0_usize;
    let mut converged = false;

    for iter in 0..max_iters {
        iter_done = iter + 1;
        let target = scratch.prev_cloud.as_slice();
        let source = scratch.curr_cloud.as_slice();
        let normals = scratch.target_normals.as_slice();

        let mut h_mat = SMatrix::<f64, 6, 6>::zeros();
        let mut b_vec = SVector::<f64, 6>::zeros();
        let mut inliers = 0_usize;
        let mut sq_err_sum = 0.0_f64;

        for &src_pt in source {
            let p_trans = current_pose.transform_point(Point3::new(src_pt.x, src_pt.y, src_pt.z));
            let Some((ti, dist_sq)) = query_nearest_voxel(
                &p_trans,
                target,
                inv_voxel,
                max_dist_sq,
                &scratch.voxel_grid,
            ) else {
                continue;
            };
            let n_arr = normals[ti as usize];
            let n_vec = Vector3::new(n_arr[0], n_arr[1], n_arr[2]);
            if n_vec.norm_squared() < 0.25 {
                continue;
            }
            let tp = target[ti as usize];
            let diff = p_trans.coords - Vector3::new(tp.x, tp.y, tp.z);
            let r = diff.dot(&n_vec);
            let denom = kappa_sq + r * r;
            let weight = (kappa_sq * kappa_sq) / (denom * denom);

            let cross = p_trans.coords.cross(&n_vec);
            let jac = SVector::<f64, 6>::from_column_slice(&[
                cross.x, cross.y, cross.z, n_vec.x, n_vec.y, n_vec.z,
            ]);
            h_mat += (jac * jac.transpose()) * weight;
            b_vec += jac * (weight * r);
            sq_err_sum += dist_sq;
            inliers += 1;
        }

        last_inliers = inliers;
        if inliers < cfg.min_inliers {
            break;
        }
        last_rmse = (sq_err_sum / (inliers as f64)).sqrt();

        // Levenberg-Marquardt damping for numerical stability
        for d in 0..6 {
            h_mat[(d, d)] += 1e-6;
        }
        let Some(chol) = h_mat.cholesky() else {
            break;
        };
        let xi = chol.solve(&(-b_vec));
        let step_delta = se3_exp(&xi);
        current_pose = step_delta.compose(&current_pose);

        let dt = Vector3::new(xi[3], xi[4], xi[5]).norm();
        let dr = Vector3::new(xi[0], xi[1], xi[2]).norm();
        if dt < cfg.convergence_translation_m && dr < cfg.convergence_rotation_rad {
            converged = true;
            break;
        }
    }

    IcpResult {
        delta_pose: current_pose,
        inlier_count: last_inliers,
        rmse_m: last_rmse,
        iterations: iter_done,
        converged,
    }
}

fn estimate_target_normals(
    target: &[Point3d],
    inv_voxel: f64,
    grid: &VoxelHashScratch,
    out_normals: &mut rp_domain::BoundedVec<[f64; 3]>,
) {
    out_normals.clear();
    for p in target {
        let bx = (p.x * inv_voxel).floor() as i32;
        let by = (p.y * inv_voxel).floor() as i32;
        let bz = (p.z * inv_voxel).floor() as i32;

        let mut neighbors = [Vector3::<f64>::zeros(); 27];
        let mut count = 0_usize;
        for dx in -1_i32..=1 {
            for dy in -1_i32..=1 {
                for dz in -1_i32..=1 {
                    let key = pack_voxel_key(bx + dx, by + dy, bz + dz);
                    let mut slot = hash_voxel_key(key);
                    for _ in 0..32 {
                        let pt_idx = grid.point_indices[slot];
                        if pt_idx == VOXEL_SLOT_EMPTY {
                            break;
                        }
                        if grid.keys[slot] == key {
                            let np = target[pt_idx as usize];
                            if count < 27 {
                                neighbors[count] = Vector3::new(np.x, np.y, np.z);
                                count += 1;
                            }
                            break;
                        }
                        slot = (slot + 1) & (VOXEL_TABLE_SIZE - 1);
                    }
                }
            }
        }

        if count < 4 {
            let _ = out_normals.push([0.0, 0.0, 0.0]);
            continue;
        }

        let inv_c = 1.0 / (count as f64);
        let mut mean = Vector3::<f64>::zeros();
        for n in &neighbors[..count] {
            mean += n;
        }
        mean *= inv_c;

        let mut cov = Matrix3::<f64>::zeros();
        for n in &neighbors[..count] {
            let d = n - mean;
            cov += d * d.transpose();
        }
        let eig = cov.symmetric_eigen();
        let mut order = [0_usize, 1, 2];
        order.sort_unstable_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let min_idx = order[0];
        let mid_val = eig.eigenvalues[order[1]].max(0.0);
        let min_val = eig.eigenvalues[min_idx].max(0.0);
        if mid_val < 1e-8 || (min_val / mid_val) > 0.12 {
            let _ = out_normals.push([0.0, 0.0, 0.0]);
            continue;
        }
        let mut normal = eig.eigenvectors.column(min_idx).into_owned();
        if normal.z > 0.0 {
            normal = -normal;
        }
        let _ = out_normals.push([normal.x, normal.y, normal.z]);
    }
}

fn se3_exp(xi: &SVector<f64, 6>) -> Pose3 {
    let w = Vector3::new(xi[0], xi[1], xi[2]);
    let v = Vector3::new(xi[3], xi[4], xi[5]);
    let theta = w.norm();
    let skew = Matrix3::new(0.0, -w.z, w.y, w.z, 0.0, -w.x, -w.y, w.x, 0.0);
    let rot = if theta < 1e-8 {
        Matrix3::identity() + skew
    } else {
        let a = theta.sin() / theta;
        let b = (1.0 - theta.cos()) / (theta * theta);
        Matrix3::identity() + skew * a + (skew * skew) * b
    };
    Pose3::from_rotation_matrix_and_translation(rot, v).unwrap_or_else(|_| Pose3::identity())
}
