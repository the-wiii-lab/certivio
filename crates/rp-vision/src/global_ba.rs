use nalgebra::{Matrix3, Point3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, so3_exp};

use crate::pnp::{StereoObservation, StereoPnpConfig, solve_stereo_pnp_gn};
use crate::pose_graph::PoseGraph;

pub const MAX_GLOBAL_LOOP_FACTORS: usize = 256;
pub const MAX_OBS_PER_LOOP_FACTOR: usize = 64;

#[derive(Debug, Clone, Copy, Default)]
pub struct LoopStereoObs {
    pub pt_old_cam: [f32; 3],
    pub u_left_curr: f32,
    pub v_left_curr: f32,
    pub u_right_curr: f32,
    pub has_stereo: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GlobalLoopBundle {
    pub old_pg_idx: u16,
    pub curr_pg_idx: u16,
    pub pg_edge_idx: u16,
    pub obs_count: u8,
    pub obs: [LoopStereoObs; MAX_OBS_PER_LOOP_FACTOR],
}

impl Default for GlobalLoopBundle {
    fn default() -> Self {
        Self {
            old_pg_idx: 0,
            curr_pg_idx: 0,
            pg_edge_idx: 0,
            obs_count: 0,
            obs: [LoopStereoObs::default(); MAX_OBS_PER_LOOP_FACTOR],
        }
    }
}

/// Zero-allocation Co-Visibility Global Bundle Adjustment engine.
/// Stores verified cross-loop stereo observations across historical `PoseGraph` keyframes
/// and jointly refines 3D landmarks + loop relative constraints + gravity-locked `PoseGraph`
/// inside pre-allocated static buffers (0 heap allocations).
#[derive(Debug, Clone)]
pub struct GlobalLoopBa {
    pub(crate) bundles: Vec<GlobalLoopBundle>,
    count: usize,
    pub(crate) scratch_obs: Vec<StereoObservation>,
    pub(crate) scratch_mask: Vec<u8>,
    pub total_refinements: u64,
}

impl GlobalLoopBa {
    #[must_use]
    pub fn new() -> Self {
        Self {
            bundles: vec![GlobalLoopBundle::default(); MAX_GLOBAL_LOOP_FACTORS],
            count: 0,
            scratch_obs: Vec::with_capacity(MAX_OBS_PER_LOOP_FACTOR),
            scratch_mask: vec![0_u8; MAX_OBS_PER_LOOP_FACTOR],
            total_refinements: 0,
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
        self.total_refinements = 0;
    }

    #[must_use]
    pub const fn bundle_count(&self) -> usize {
        self.count
    }

    pub fn record_verified_loop(
        &mut self,
        old_pg_idx: usize,
        curr_pg_idx: usize,
        pg_edge_idx: usize,
        obs: &[StereoObservation],
        mask: &[u8],
    ) {
        if self.count >= MAX_GLOBAL_LOOP_FACTORS {
            return;
        }
        let mut bundle = GlobalLoopBundle {
            old_pg_idx: old_pg_idx as u16,
            curr_pg_idx: curr_pg_idx as u16,
            pg_edge_idx: pg_edge_idx as u16,
            obs_count: 0,
            obs: [LoopStereoObs::default(); MAX_OBS_PER_LOOP_FACTOR],
        };
        let mut n = 0_usize;
        for (i, o) in obs.iter().enumerate() {
            if n >= MAX_OBS_PER_LOOP_FACTOR {
                break;
            }
            if i < mask.len() && mask[i] != 0 {
                bundle.obs[n] = LoopStereoObs {
                    pt_old_cam: [
                        o.world_pt.x as f32,
                        o.world_pt.y as f32,
                        o.world_pt.z as f32,
                    ],
                    u_left_curr: o.u_left as f32,
                    v_left_curr: o.v_left as f32,
                    u_right_curr: o.u_right as f32,
                    has_stereo: o.has_stereo,
                };
                n += 1;
            }
        }
        if n >= 10 {
            bundle.obs_count = n as u8;
            self.bundles[self.count] = bundle;
            self.count += 1;
        }
    }

    /// Records verified world-frame covisibility anchor observations into `GlobalLoopBa`
    /// by expressing each landmark in `host_wc`'s camera frame (`0 B` heap alloc).
    pub fn record_verified_world_loop(
        &mut self,
        old_pg_idx: usize,
        curr_pg_idx: usize,
        pg_edge_idx: usize,
        host_wc: &Pose3,
        verified_world_obs: &[StereoObservation],
    ) {
        if self.count >= MAX_GLOBAL_LOOP_FACTORS || verified_world_obs.len() < 10 {
            return;
        }
        let host_cw = host_wc.inverse();
        let mut bundle = GlobalLoopBundle {
            old_pg_idx: old_pg_idx as u16,
            curr_pg_idx: curr_pg_idx as u16,
            pg_edge_idx: pg_edge_idx as u16,
            obs_count: 0,
            obs: [LoopStereoObs::default(); MAX_OBS_PER_LOOP_FACTOR],
        };
        let mut n = 0_usize;
        for o in verified_world_obs {
            if n >= MAX_OBS_PER_LOOP_FACTOR {
                break;
            }
            let p_old = host_cw.transform_point(o.world_pt);
            if !(0.35..=20.0).contains(&p_old.z) {
                continue;
            }
            bundle.obs[n] = LoopStereoObs {
                pt_old_cam: [p_old.x as f32, p_old.y as f32, p_old.z as f32],
                u_left_curr: o.u_left as f32,
                v_left_curr: o.v_left as f32,
                u_right_curr: o.u_right as f32,
                has_stereo: o.has_stereo,
            };
            n += 1;
        }
        if n >= 10 {
            bundle.obs_count = n as u8;
            self.bundles[self.count] = bundle;
            self.count += 1;
        }
    }

    /// Runs zero-allocation alternating Co-Visibility Global BA:
    /// 1) Re-linearizes every stored loop stereo bundle from the current globally relaxed
    ///    `PoseGraph` poses via exact 3-residual Huber Stereo `PnP`, updating 3D loop landmarks;
    /// 2) Updates the corresponding `PoseGraph` loop constraints and re-solves the global
    ///    gravity-locked SE(3) graph via Block-Jacobi PCG.
    pub fn refine_pose_graph(
        &mut self,
        pg: &mut PoseGraph,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pnp_cfg: StereoPnpConfig,
        rounds: usize,
    ) -> usize {
        if self.count == 0 {
            return 0;
        }
        let mut refined_edges = 0_usize;
        let mut cfg = pnp_cfg;
        cfg.gyro_prior_weight = 0.0;
        cfg.min_inliers = 10;

        for _ in 0..rounds {
            let (_, updated) =
                self.step_refine_bundles_quantum(pg, rect_intr, baseline_m, cfg, 0, self.count);
            if updated == 0 {
                break;
            }
            refined_edges += updated;
            let _ = pg.optimize(6);
        }

        if refined_edges > 0 {
            self.total_refinements = self.total_refinements.saturating_add(1);
        }
        refined_edges
    }

    /// Time-sliced deterministic quantum for `NekoSlice`: refines bundles `[start_idx, end_idx)`
    /// (`end_idx = min(start_idx + batch, bundle_count)`) without running `pg.optimize` (`0 B` heap).
    /// Returns `(end_idx, updated_edge_count)`.
    pub fn step_refine_bundles_quantum(
        &mut self,
        pg: &mut PoseGraph,
        rect_intr: PinholeRadTan,
        baseline_m: f64,
        pnp_cfg: StereoPnpConfig,
        start_idx: usize,
        batch: usize,
    ) -> (usize, usize) {
        let end_idx = start_idx.saturating_add(batch).min(self.count);
        let mut cfg = pnp_cfg;
        cfg.gyro_prior_weight = 0.0;
        cfg.min_inliers = 10;
        let mut updated = 0_usize;
        for b_idx in start_idx..end_idx {
            let b = self.bundles[b_idx];
            let old_idx = usize::from(b.old_pg_idx);
            let curr_idx = usize::from(b.curr_pg_idx);
            let Some(t_wc_old) = pg.node_pose(old_idx) else {
                continue;
            };
            let Some(t_wc_curr) = pg.node_pose(curr_idx) else {
                continue;
            };
            let init_curr_from_old = t_wc_curr.inverse().compose(&t_wc_old);

            self.scratch_obs.clear();
            let n = usize::from(b.obs_count);
            for k in 0..n {
                let ob = b.obs[k];
                let p_old = Point3::new(
                    f64::from(ob.pt_old_cam[0]),
                    f64::from(ob.pt_old_cam[1]),
                    f64::from(ob.pt_old_cam[2]),
                );
                let refined_pt = refine_two_view_stereo_point(
                    p_old,
                    &init_curr_from_old,
                    ob,
                    rect_intr,
                    baseline_m,
                );
                self.scratch_obs.push(StereoObservation {
                    landmark_idx: k as u16,
                    world_pt: refined_pt,
                    u_left: f64::from(ob.u_left_curr),
                    v_left: f64::from(ob.v_left_curr),
                    u_right: f64::from(ob.u_right_curr),
                    has_stereo: ob.has_stereo,
                    weight: 1.0,
                });
            }

            let res = solve_stereo_pnp_gn(
                &self.scratch_obs,
                init_curr_from_old,
                rect_intr,
                baseline_m,
                None,
                cfg,
                &mut self.scratch_mask,
            );
            if res.valid && res.inlier_count >= 10 && res.mean_reproj_px <= 1.50 {
                let new_old_from_curr = res.t_cam_from_world.inverse();
                let w_r = 450.0 + (res.inlier_count as f64) * 10.0;
                let w_t = 225.0 + (res.inlier_count as f64) * 5.0;
                if pg.update_edge_measurement(
                    usize::from(b.pg_edge_idx),
                    new_old_from_curr,
                    w_r,
                    w_t,
                ) {
                    updated += 1;
                }
            }
        }
        (end_idx, updated)
    }

    pub fn mark_refinement_done(&mut self) {
        self.total_refinements = self.total_refinements.saturating_add(1);
    }
}

impl Default for GlobalLoopBa {
    fn default() -> Self {
        Self::new()
    }
}

/// 3-iteration 3x3 Gauss-Newton anisotropic two-view stereo triangulation in `old_cam` frame:
/// fuses `old_cam`'s 3-residual stereo ray with `curr_cam`'s wide-baseline stereo/mono view
/// so depth refines freely along the ray while preserving sub-millimeter lateral bearing precision.
fn refine_two_view_stereo_point(
    p_old_init: Point3<f64>,
    t_curr_from_old: &Pose3,
    ob: LoopStereoObs,
    intr: PinholeRadTan,
    baseline_m: f64,
) -> Point3<f64> {
    if p_old_init.z <= 0.35 || p_old_init.z > 20.0 {
        return p_old_init;
    }
    let fx = intr.fx();
    let fy = intr.fy();
    let cx = intr.cx();
    let cy = intr.cy();
    let inv_z0 = 1.0 / p_old_init.z;
    let u0_obs = fx * p_old_init.x * inv_z0 + cx;
    let v0_obs = fy * p_old_init.y * inv_z0 + cy;
    let ur0_obs = fx * (p_old_init.x - baseline_m) * inv_z0 + cx;

    let mut pt = p_old_init;
    let r_co = t_curr_from_old.rotation_matrix();

    for _ in 0..3 {
        if pt.z <= 0.35 || pt.z > 20.0 {
            return p_old_init;
        }
        let p_c = t_curr_from_old.transform_point(pt);
        if p_c.z <= 0.35 || p_c.z > 20.0 {
            return p_old_init;
        }
        // View 1: old_cam 3-residual stereo reprojection (3x anchored to prevent absorbing
        // pre-convergence pose drift) + soft 3D prior, fused with curr_cam wide-baseline view.
        let iz0 = 1.0 / pt.z;
        let iz02 = iz0 * iz0;
        let ru0 = fx * pt.x * iz0 + cx - u0_obs;
        let rv0 = fy * pt.y * iz0 + cy - v0_obs;
        let xr0 = pt.x - baseline_m;
        let rur0 = fx * xr0 * iz0 + cx - ur0_obs;
        let j_u0 = Vector3::new(fx * iz0, 0.0, -fx * pt.x * iz02);
        let j_v0 = Vector3::new(0.0, fy * iz0, -fy * pt.y * iz02);
        let j_ur0 = Vector3::new(fx * iz0, 0.0, -fx * xr0 * iz02);

        let old_w = 3.0_f64;
        let prior_w = 50.0_f64;
        let mut h = Matrix3::identity() * prior_w
            + (j_u0 * j_u0.transpose() + j_v0 * j_v0.transpose() + j_ur0 * j_ur0.transpose())
                * old_w;
        let mut g = (pt.coords - p_old_init.coords) * prior_w
            + (j_u0 * ru0 + j_v0 * rv0 + j_ur0 * rur0) * old_w;

        // View 2: curr_cam stereo/mono reprojection with Huber weighting
        let inv_z = 1.0 / p_c.z;
        let inv_z2 = inv_z * inv_z;
        let ru = fx * p_c.x * inv_z + cx - f64::from(ob.u_left_curr);
        let rv = fy * p_c.y * inv_z + cy - f64::from(ob.v_left_curr);
        let err = (ru * ru + rv * rv).sqrt();
        if err > 8.0 {
            return p_old_init;
        }
        let w = if err <= 2.0 { 1.0 } else { 2.0 / err };
        let j_u = r_co.transpose() * Vector3::new(fx * inv_z, 0.0, -fx * p_c.x * inv_z2);
        let j_v = r_co.transpose() * Vector3::new(0.0, fy * inv_z, -fy * p_c.y * inv_z2);
        h += (j_u * j_u.transpose() + j_v * j_v.transpose()) * w;
        g += (j_u * ru + j_v * rv) * w;

        if ob.has_stereo {
            let xr = p_c.x - baseline_m;
            let rur = fx * xr * inv_z + cx - f64::from(ob.u_right_curr);
            let j_ur = r_co.transpose() * Vector3::new(fx * inv_z, 0.0, -fx * xr * inv_z2);
            h += (j_ur * j_ur.transpose()) * w;
            g += (j_ur * rur) * w;
        }
        if let Some(chol) = h.cholesky() {
            let dp = -chol.solve(&g);
            if dp.iter().all(|v| v.is_finite()) && dp.norm() < 0.30 {
                pt = Point3::from(pt.coords + dp);
            }
        }
    }
    pt
}

/// Exact minimal rotation `R_align` mapping unit gravity `g_old -> g_curr` (`R_align * g_old = g_curr`).
#[must_use]
pub fn minimal_gravity_alignment(g_old: Vector3<f64>, g_curr: Vector3<f64>) -> Matrix3<f64> {
    let go = g_old.normalize();
    let gc = g_curr.normalize();
    let cos_a = go.dot(&gc).clamp(-1.0, 1.0);
    let axis = go.cross(&gc);
    let sin_a = axis.norm();
    if sin_a < 1e-7 {
        if cos_a >= 0.0 {
            Matrix3::identity()
        } else {
            let ref_v = if go.x.abs() < 0.8 {
                Vector3::x()
            } else {
                Vector3::y()
            };
            so3_exp(go.cross(&ref_v).normalize() * std::f64::consts::PI)
        }
    } else {
        so3_exp(axis * (sin_a.atan2(cos_a) / sin_a))
    }
}

/// Closed-form 2-Point Gravity-Aligned 4-DoF `(yaw, tx, ty, tz)` solver from 2 stereo 3D pairs.
#[must_use]
pub fn solve_2pt_gravity_se3(
    p0: (Point3<f64>, Point3<f64>),
    p1: (Point3<f64>, Point3<f64>),
    r_align: &Matrix3<f64>,
    g_curr: Vector3<f64>,
) -> Option<Pose3> {
    let u = r_align * (p1.0 - p0.0);
    let v = p1.1 - p0.1;
    let ug = u.dot(&g_curr);
    let vg = v.dot(&g_curr);
    if (ug - vg).abs() > 0.35 {
        return None;
    }
    let up = u - g_curr * ug;
    let vp = v - g_curr * vg;
    let un = up.norm();
    let vn = vp.norm();
    if un < 0.15 || vn < 0.15 || (un - vn).abs() > 0.35 {
        return None;
    }
    let yaw = g_curr.cross(&up).dot(&vp).atan2(up.dot(&vp));
    let rot = so3_exp(g_curr * yaw) * r_align;
    let t0 = p0.1.coords - rot * p0.0.coords;
    let t1 = p1.1.coords - rot * p1.0.coords;
    Pose3::from_rotation_matrix_and_translation(rot, 0.5 * (t0 + t1)).ok()
}

/// Closed-form 3-Point Gravity-Aligned Monocular `PnP` (`4-DoF`: yaw + translation) from
/// 3 monocular 2D-3D matches `(P_old, u_left, v_left)` + unit gravity alignment `r_align`.
/// Requires ZERO stereo disparity on the query frame (survives 3x `cam1` darkening & 180 deg drift).
#[must_use]
pub fn solve_3pt_gravity_mono_pnp(
    obs3: [StereoObservation; 3],
    r_align: &Matrix3<f64>,
    g_curr: Vector3<f64>,
    intr: PinholeRadTan,
) -> Option<Pose3> {
    let mut ata = SMatrix::<f64, 5, 5>::zeros();
    let mut atb = SVector::<f64, 5>::zeros();
    let mut q_pts = [Vector3::<f64>::zeros(); 3];
    let mut rays = [(0.0_f64, 0.0_f64); 3];

    for (k, o) in obs3.iter().enumerate() {
        let q = r_align * o.world_pt.coords;
        let (xn, yn) = intr.unproject_pinhole(o.u_left, o.v_left);
        q_pts[k] = q;
        rays[k] = (xn, yn);

        let q_par = g_curr * g_curr.dot(&q);
        let q_perp = q - q_par;
        let q_cross = g_curr.cross(&q_perp);

        let row_u = SVector::<f64, 5>::from_column_slice(&[
            q_perp.x - xn * q_perp.z,
            q_cross.x - xn * q_cross.z,
            1.0,
            0.0,
            -xn,
        ]);
        let rhs_u = -(q_par.x - xn * q_par.z);
        let row_v = SVector::<f64, 5>::from_column_slice(&[
            q_perp.y - yn * q_perp.z,
            q_cross.y - yn * q_cross.z,
            0.0,
            1.0,
            -yn,
        ]);
        let rhs_v = -(q_par.y - yn * q_par.z);

        ata += row_u * row_u.transpose() + row_v * row_v.transpose();
        atb += row_u * rhs_u + row_v * rhs_v;
    }

    let chol = ata.cholesky()?;
    let sol = chol.solve(&atb);
    if !sol.iter().all(|v| v.is_finite()) {
        return None;
    }
    let cs_norm = sol[0].hypot(sol[1]);
    if !(0.45..=2.2).contains(&cs_norm) {
        return None;
    }
    let yaw = sol[1].atan2(sol[0]);
    let rot = so3_exp(g_curr * yaw) * r_align;

    // Exact linear translation polish given unit-norm rotation `rot`
    let mut mtm = Matrix3::<f64>::zeros();
    let mut mtd = Vector3::<f64>::zeros();
    for (k, o) in obs3.iter().enumerate() {
        let rp = rot * o.world_pt.coords;
        let (xn, yn) = rays[k];
        let ru = Vector3::new(1.0, 0.0, -xn);
        let rv = Vector3::new(0.0, 1.0, -yn);
        let du = xn * rp.z - rp.x;
        let dv = yn * rp.z - rp.y;
        mtm += ru * ru.transpose() + rv * rv.transpose();
        mtd += ru * du + rv * dv;
    }
    let t_chol = mtm.cholesky()?;
    let t = t_chol.solve(&mtd);
    if !t.iter().all(|v| v.is_finite()) {
        return None;
    }
    for o in &obs3 {
        if (rot * o.world_pt.coords + t).z <= 0.25 {
            return None;
        }
    }
    Pose3::from_rotation_matrix_and_translation(rot, t).ok()
}

fn count_reproj_inliers(
    pose: &Pose3,
    obs: &[StereoObservation],
    intr: PinholeRadTan,
    baseline_m: f64,
) -> usize {
    let (fx, fy, cx, cy) = (intr.fx(), intr.fy(), intr.cx(), intr.cy());
    let mut inl = 0_usize;
    for o in obs {
        let pc = pose.transform_point(o.world_pt);
        if pc.z <= 0.30 || pc.z > 22.0 {
            continue;
        }
        let inv_z = 1.0 / pc.z;
        let du = fx * pc.x * inv_z + cx - o.u_left;
        let dv = fy * pc.y * inv_z + cy - o.v_left;
        if du * du + dv * dv > 12.25 {
            continue;
        }
        if o.has_stereo {
            let dur = fx * (pc.x - baseline_m) * inv_z + cx - o.u_right;
            if dur.abs() > 4.5 {
                continue;
            }
        }
        inl += 1;
    }
    inl
}

/// Deterministic 2-pt gravity-aligned + 3-pt Kabsch RANSAC scored in 2D stereo pixel space.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn ransac_gravity_2pt_or_kabsch_reproj(
    pairs: &[(Point3<f64>, Point3<f64>)],
    obs: &[StereoObservation],
    old_g_cam: Option<Vector3<f64>>,
    cur_g_cam: Option<Vector3<f64>>,
    odom_hint: Option<Pose3>,
    intr: PinholeRadTan,
    baseline_m: f64,
    seed: u64,
) -> Option<Pose3> {
    let mut best_inliers = 0_usize;
    let mut best_pose = Pose3::identity();
    if let Some(hint) = odom_hint {
        best_inliers = count_reproj_inliers(&hint, obs, intr, baseline_m);
        best_pose = hint;
    }

    let n = pairs.len();
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    if n >= 4
        && let (Some(go), Some(gc)) = (old_g_cam, cur_g_cam)
    {
        let r_align = minimal_gravity_alignment(go, gc);
        let gc_u = gc.normalize();
        let top_n = n.min(20);
        for iter in 0..112 {
            let pool_n = if iter < 56 { top_n } else { n };
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i0 = ((state >> 32) as usize) % pool_n;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i1 = ((state >> 32) as usize) % pool_n;
            if i0 == i1 {
                continue;
            }
            let Some(cand) = solve_2pt_gravity_se3(pairs[i0], pairs[i1], &r_align, gc_u) else {
                continue;
            };
            let inl = count_reproj_inliers(&cand, obs, intr, baseline_m);
            if inl > best_inliers {
                best_inliers = inl;
                best_pose = cand;
            }
        }
    }
    if n >= 6 && best_inliers < 16 {
        let top_n = n.min(22);
        for iter in 0..96 {
            let pool_n = if iter < 48 { top_n } else { n };
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i0 = ((state >> 32) as usize) % pool_n;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i1 = ((state >> 32) as usize) % pool_n;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i2 = ((state >> 32) as usize) % pool_n;
            if i0 == i1 || i1 == i2 || i0 == i2 {
                continue;
            }
            let Some(cand) = kabsch_3pt([pairs[i0], pairs[i1], pairs[i2]]) else {
                continue;
            };
            let inl = count_reproj_inliers(&cand, obs, intr, baseline_m);
            if inl > best_inliers {
                best_inliers = inl;
                best_pose = cand;
            }
        }
    }
    // 3-Point Gravity-Aligned Monocular RANSAC directly on 2D-3D observations:
    // recovers loops across arbitrary blackout drift even with ZERO stereo on the query frame!
    let obs_n = obs.len();
    if obs_n >= 10
        && best_inliers < 16
        && let (Some(go), Some(gc)) = (old_g_cam, cur_g_cam)
    {
        let r_align = minimal_gravity_alignment(go, gc);
        let gc_u = gc.normalize();
        let top_obs = obs_n.min(24);
        for iter in 0..112 {
            let pool_n = if iter < 56 { top_obs } else { obs_n };
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i0 = ((state >> 32) as usize) % pool_n;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i1 = ((state >> 32) as usize) % pool_n;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let i2 = ((state >> 32) as usize) % pool_n;
            if i0 == i1 || i1 == i2 || i0 == i2 {
                continue;
            }
            let Some(cand) =
                solve_3pt_gravity_mono_pnp([obs[i0], obs[i1], obs[i2]], &r_align, gc_u, intr)
            else {
                continue;
            };
            let inl = count_reproj_inliers(&cand, obs, intr, baseline_m);
            if inl > best_inliers {
                best_inliers = inl;
                best_pose = cand;
            }
        }
    }
    if best_inliers >= 7 {
        Some(best_pose)
    } else {
        None
    }
}

fn kabsch_3pt(tri: [(Point3<f64>, Point3<f64>); 3]) -> Option<Pose3> {
    let mean_src = (tri[0].0.coords + tri[1].0.coords + tri[2].0.coords) / 3.0;
    let mean_dst = (tri[0].1.coords + tri[1].1.coords + tri[2].1.coords) / 3.0;
    let mut cov = Matrix3::<f64>::zeros();
    for (s, d) in tri {
        cov += (d.coords - mean_dst) * (s.coords - mean_src).transpose();
    }
    let svd = cov.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let mut d_mat = Matrix3::<f64>::identity();
    if (u * v_t).determinant() < 0.0 {
        d_mat[(2, 2)] = -1.0;
    }
    let rot = u * d_mat * v_t;
    Pose3::from_rotation_matrix_and_translation(rot, mean_dst - rot * mean_src).ok()
}

/// 1-point RANSAC for camera translation `t_cw` given crisp 200 Hz gyro rotation `r_cw`.
/// With known `R_cw`, every stereo observation `(p_w, p_c_obs)` directly proposes `t_cw = p_c_obs - R_cw * p_w`!
#[must_use]
pub fn ransac_1pt_stereo_given_rot(
    obs: &[StereoObservation],
    r_cw: &Matrix3<f64>,
    intr: PinholeRadTan,
    baseline_m: f64,
) -> Option<Pose3> {
    let f_b = intr.fx() * baseline_m;
    let mut best_inliers = 0_usize;
    let mut best_t = Vector3::<f64>::zeros();
    let mut proposals = 0_usize;

    for o in obs {
        if !o.has_stereo || proposals >= 48 {
            continue;
        }
        let disp = o.u_left - o.u_right;
        if disp < 1.2 {
            continue;
        }
        let z = f_b / disp;
        if !(0.35..=20.0).contains(&z) {
            continue;
        }
        let p_c_obs = Vector3::new(
            (o.u_left - intr.cx()) * z / intr.fx(),
            (o.v_left - intr.cy()) * z / intr.fy(),
            z,
        );
        let t_cand = p_c_obs - r_cw * o.world_pt.coords;
        proposals += 1;

        let mut inliers = 0_usize;
        for q in obs {
            let pc = r_cw * q.world_pt.coords + t_cand;
            if pc.z <= 0.25 {
                continue;
            }
            let inv_z = 1.0 / pc.z;
            let du = intr.fx() * pc.x * inv_z + intr.cx() - q.u_left;
            let dv = intr.fy() * pc.y * inv_z + intr.cy() - q.v_left;
            if du * du + dv * dv <= 16.0 {
                inliers += 1;
            }
        }
        if inliers > best_inliers {
            best_inliers = inliers;
            best_t = t_cand;
        }
    }

    if best_inliers >= 6 {
        Pose3::from_rotation_matrix_and_translation(*r_cw, best_t).ok()
    } else {
        None
    }
}

#[must_use]
pub fn warp_point_by_rotation(
    intr: PinholeRadTan,
    delta_r_curr_from_prev: &Matrix3<f64>,
    u_prev: f32,
    v_prev: f32,
) -> (f32, f32) {
    let (xn, yn) = intr.unproject_pinhole(f64::from(u_prev), f64::from(v_prev));
    let ray_curr = delta_r_curr_from_prev * Vector3::new(xn, yn, 1.0);
    if ray_curr.z <= 1e-4 {
        return (u_prev, v_prev);
    }
    let u_c = intr.fx() * (ray_curr.x / ray_curr.z) + intr.cx();
    let v_c = intr.fy() * (ray_curr.y / ray_curr.z) + intr.cy();
    (u_c as f32, v_c as f32)
}
