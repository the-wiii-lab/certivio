use nalgebra::{Point3, SMatrix, SVector, Vector3};
use rp_domain::{PinholeRadTan, Pose3, se3_log, skew3};

use crate::global_sba_ops::{
    add_sym3, eval_sba_total_cost, init_sba_landmarks_and_filter_obs, invert_sym3, mul_sym3_vec,
    row_pose_right, scale_rows_6, se3_adjoint,
};
use crate::global_sba_pcg::{
    backsubstitute_sba_step, build_sba_thomas_precond, clone_local_odometry_sba,
    refine_pg_gravity_unit, solve_sba_implicit_schur_pcg,
};
use crate::local_ba::MapLandmark;
use crate::place_db::PlaceDb;
use crate::pnp::StereoObservation;
use crate::pose_graph::{MAX_PG_EDGES, MAX_PG_NODES, PoseGraph};

pub const MAX_SBA_LMS: usize = 24_576;
pub const MAX_SBA_OBS: usize = 196_608;

const SBA_W_PX: f64 = 1.0 / 2.25;
const SBA_HUBER_PX: f64 = 2.0;
const SBA_ODOM_SCALE: f64 = 1.0;
const SBA_LOOP_SCALE: f64 = 2.5;
const SBA_GRAV_WEIGHT: f64 = 12_000.0;
const SBA_LM_PRIOR_W: f64 = 1.0e-3;

pub use crate::global_sba_ops::{SbaLandmark, SbaObs};

/// Zero-alloc Global Co-Visibility Sparse BA (`<= 2048` KFs, `<= 24,576` landmarks, GNC-TLS + Schur-PCG).
#[derive(Debug, Clone)]
pub struct GlobalSparseBa {
    pub(crate) landmarks: Vec<SbaLandmark>,
    pub(crate) lm_count: usize,
    pub(crate) obs: Vec<SbaObs>,
    pub(crate) obs_count: usize,
    pub(crate) obs_e: Vec<[f32; 18]>,
    pub(crate) lm_v: Vec<[f64; 6]>,
    pub(crate) lm_v_inv: Vec<[f64; 6]>,
    pub(crate) lm_gl: Vec<[f64; 3]>,
    pub(crate) lm_tmp: Vec<[f64; 3]>,
    pub(crate) lm_dx: Vec<[f64; 3]>,
    pub(crate) lm_cand: Vec<Point3<f64>>,
    pub(crate) lm_active: Vec<u8>,
    pub(crate) lm_kf_count: Vec<u16>,
    pub(crate) u_diag: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) s_diag: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) s_diag_inv: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) tri_sub: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) tri_s_inv: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) tri_w: Vec<SVector<f64, 6>>,
    pub(crate) damp_p: Vec<[f64; 6]>,
    pub(crate) g_p: Vec<SVector<f64, 6>>,
    pub(crate) b_schur: Vec<SVector<f64, 6>>,
    pub(crate) pcg_x: Vec<SVector<f64, 6>>,
    pub(crate) pcg_r: Vec<SVector<f64, 6>>,
    pub(crate) pcg_z: Vec<SVector<f64, 6>>,
    pub(crate) pcg_p: Vec<SVector<f64, 6>>,
    pub(crate) pcg_ap: Vec<SVector<f64, 6>>,
    pub(crate) work_poses: Vec<Pose3>,
    pub(crate) cand_poses: Vec<Pose3>,
    pub(crate) edge_j_from: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) edge_w_diag: Vec<[f64; 6]>,
    pub total_solves: u64,
    pub last_active_landmarks: usize,
    pub last_active_obs: usize,
    pub last_gnc_inliers: usize,
    pub last_gnc_outliers: usize,
}

impl GlobalSparseBa {
    #[must_use]
    pub fn new() -> Self {
        Self {
            landmarks: vec![SbaLandmark::default(); MAX_SBA_LMS],
            lm_count: 0,
            obs: vec![SbaObs::default(); MAX_SBA_OBS],
            obs_count: 0,
            obs_e: vec![[0.0_f32; 18]; MAX_SBA_OBS],
            lm_v: vec![[0.0; 6]; MAX_SBA_LMS],
            lm_v_inv: vec![[0.0; 6]; MAX_SBA_LMS],
            lm_gl: vec![[0.0; 3]; MAX_SBA_LMS],
            lm_tmp: vec![[0.0; 3]; MAX_SBA_LMS],
            lm_dx: vec![[0.0; 3]; MAX_SBA_LMS],
            lm_cand: vec![Point3::origin(); MAX_SBA_LMS],
            lm_active: vec![0_u8; MAX_SBA_LMS],
            lm_kf_count: vec![0_u16; MAX_SBA_LMS],
            u_diag: vec![SMatrix::zeros(); MAX_PG_NODES],
            s_diag: vec![SMatrix::zeros(); MAX_PG_NODES],
            s_diag_inv: vec![SMatrix::identity(); MAX_PG_NODES],
            tri_sub: vec![SMatrix::zeros(); MAX_PG_NODES],
            tri_s_inv: vec![SMatrix::identity(); MAX_PG_NODES],
            tri_w: vec![SVector::zeros(); MAX_PG_NODES],
            damp_p: vec![[0.0; 6]; MAX_PG_NODES],
            g_p: vec![SVector::zeros(); MAX_PG_NODES],
            b_schur: vec![SVector::zeros(); MAX_PG_NODES],
            pcg_x: vec![SVector::zeros(); MAX_PG_NODES],
            pcg_r: vec![SVector::zeros(); MAX_PG_NODES],
            pcg_z: vec![SVector::zeros(); MAX_PG_NODES],
            pcg_p: vec![SVector::zeros(); MAX_PG_NODES],
            pcg_ap: vec![SVector::zeros(); MAX_PG_NODES],
            work_poses: vec![Pose3::identity(); MAX_PG_NODES],
            cand_poses: vec![Pose3::identity(); MAX_PG_NODES],
            edge_j_from: vec![SMatrix::zeros(); MAX_PG_EDGES],
            edge_w_diag: vec![[0.0; 6]; MAX_PG_EDGES],
            total_solves: 0,
            last_active_landmarks: 0,
            last_active_obs: 0,
            last_gnc_inliers: 0,
            last_gnc_outliers: 0,
        }
    }

    pub fn reset(&mut self) {
        (self.lm_count, self.obs_count, self.total_solves) = (0, 0, 0);
        (
            self.last_active_landmarks,
            self.last_active_obs,
            self.last_gnc_inliers,
            self.last_gnc_outliers,
        ) = (0, 0, 0, 0);
    }

    #[must_use]
    pub const fn landmark_count(&self) -> usize {
        self.lm_count
    }
    #[must_use]
    pub const fn obs_count(&self) -> usize {
        self.obs_count
    }

    #[must_use]
    pub fn landmarks_slice(&self) -> &[SbaLandmark] {
        &self.landmarks[..self.lm_count]
    }

    /// Clones ONLY local-tracking observations (`0 <= kf_idx - host_kf <= max_span`), stripping
    /// 100% of handcrafted loop-closure observations for leak-free neural VPR SBA audits.
    #[must_use]
    pub fn clone_local_odometry_only(&self, max_span: usize) -> Self {
        clone_local_odometry_sba(
            &self.landmarks[..self.lm_count],
            &self.obs[..self.obs_count],
            max_span,
        )
    }

    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn schur_cert_slices(
        &self,
    ) -> (&[SbaLandmark], &[SbaObs], &[[f32; 18]], &[u8], &[[f64; 6]]) {
        (
            &self.landmarks[..self.lm_count],
            &self.obs[..self.obs_count],
            &self.obs_e[..self.obs_count],
            &self.lm_active[..self.lm_count],
            &self.lm_v_inv[..self.lm_count],
        )
    }

    pub fn weld_submap_landmarks_3d(
        &mut self,
        pg: &PoseGraph,
        old_lo: usize,
        old_hi: usize,
        cur_lo: usize,
        cur_hi: usize,
        max_dist_m: f64,
    ) -> usize {
        crate::global_sba_ops::weld_submap_landmarks_3d_ops(
            pg,
            &mut self.landmarks[..self.lm_count],
            &mut self.obs[..self.obs_count],
            old_lo,
            old_hi,
            cur_lo,
            cur_hi,
            max_dist_m,
        )
    }

    pub fn register_landmark(
        &mut self,
        host_kf: usize,
        pt_cam: Point3<f64>,
        pos_w: Point3<f64>,
    ) -> u16 {
        if self.lm_count >= MAX_SBA_LMS
            || host_kf >= MAX_PG_NODES
            || !(0.35..=20.0).contains(&pt_cam.z)
        {
            return u16::MAX;
        }
        let id = self.lm_count;
        self.landmarks[id] = SbaLandmark {
            pos_w,
            pt_in_host: [pt_cam.x as f32, pt_cam.y as f32, pt_cam.z as f32],
            host_kf: host_kf as u16,
            obs_count: 0,
            last_kf: u16::MAX,
            valid: 1,
        };
        self.lm_count += 1;
        id as u16
    }

    pub fn record_observation(
        &mut self,
        kf_idx: usize,
        lm_id: u16,
        u_l: f64,
        v_l: f64,
        u_r: f64,
        has_stereo: bool,
    ) -> bool {
        let li = usize::from(lm_id);
        if self.obs_count >= MAX_SBA_OBS || kf_idx >= MAX_PG_NODES || li >= self.lm_count {
            return false;
        }
        let kf_u16 = kf_idx as u16;
        let lm_valid = self.landmarks[li].valid;
        let last_kf = self.landmarks[li].last_kf;
        if lm_valid == 0 || last_kf == kf_u16 {
            return false;
        }
        // Maintain invariant `last_kf == max active kf_idx` so sequential inserts stay O(1)
        // while out-of-order loop inserts (`kf_u16 < last_kf`) reject duplicate `(kf, lm)` pairs.
        if last_kf != u16::MAX && kf_u16 < last_kf {
            if self.obs[..self.obs_count]
                .iter()
                .any(|ob| ob.active != 0 && ob.lm_idx == lm_id && ob.kf_idx == kf_u16)
            {
                return false;
            }
        } else {
            self.landmarks[li].last_kf = kf_u16;
        }
        self.landmarks[li].obs_count = self.landmarks[li].obs_count.saturating_add(1);
        self.obs[self.obs_count] = SbaObs {
            kf_idx: kf_u16,
            lm_idx: lm_id,
            u_l: u_l as f32,
            v_l: v_l as f32,
            u_r: u_r as f32,
            has_stereo: u8::from(has_stereo),
            active: 1,
        };
        self.obs_count += 1;
        true
    }

    pub fn record_keyframe_landmarks(
        &mut self,
        pg_node_idx: usize,
        t_wc: &Pose3,
        landmarks: &mut [MapLandmark],
    ) {
        crate::global_sba_ops::record_sba_keyframe_landmarks(self, pg_node_idx, t_wc, landmarks);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_place_loop_obs(
        &mut self,
        place_db: &PlaceDb,
        old_kf_idx: usize,
        old_pg_idx: usize,
        curr_pg_idx: usize,
        old_t_wc: &Pose3,
        intr: PinholeRadTan,
        baseline_m: f64,
        obs: &[StereoObservation],
        mask: &[u8],
        live_lms: &mut [MapLandmark],
    ) {
        crate::global_sba_ops::record_sba_place_loop_obs(
            self,
            place_db,
            old_kf_idx,
            old_pg_idx,
            curr_pg_idx,
            old_t_wc,
            intr,
            baseline_m,
            obs,
            mask,
            live_lms,
        );
    }

    pub(crate) fn weld_live_landmarks(
        &mut self,
        pairs: &[(u16, f64, f64)],
        live_lms: &mut [MapLandmark],
    ) -> usize {
        crate::global_sba_ops::weld_sba_landmark_batch(
            &mut self.landmarks[..self.lm_count],
            &mut self.obs[..self.obs_count],
            live_lms,
            pairs,
        )
    }

    /// Records all verified `WorldMap` re-observations directly using each landmark's true `sba_lm_id`.
    pub fn record_world_reobs(
        &mut self,
        pg_node_idx: usize,
        world_map: &crate::world_map::WorldMap,
        matches: &[crate::world_map::WorldMapMatch],
        mask: &[u8],
        live_lms: &mut [MapLandmark],
    ) {
        crate::global_sba_ops::record_sba_world_reobs(
            self,
            pg_node_idx,
            world_map,
            matches,
            mask,
            live_lms,
        );
    }

    pub fn optimize_pose_graph(
        &mut self,
        pg: &mut PoseGraph,
        intr: PinholeRadTan,
        baseline_m: f64,
        max_lm_iters: usize,
    ) -> usize {
        let n = pg.node_count();
        let r1 = self.optimize_pose_graph_round(
            pg,
            intr,
            baseline_m,
            max_lm_iters,
            16.0,
            (n / 4).clamp(64, 220),
            None,
        );
        refine_pg_gravity_unit(pg);
        let r2 = self.optimize_pose_graph_round(
            pg,
            intr,
            baseline_m,
            max_lm_iters.min(8),
            9.0,
            (n / 3).clamp(80, 260),
            Some(1.8),
        );
        r1 + r2
    }

    #[allow(clippy::too_many_arguments)]
    fn optimize_pose_graph_round(
        &mut self,
        pg: &mut PoseGraph,
        intr: PinholeRadTan,
        baseline_m: f64,
        max_lm_iters: usize,
        init_outlier_px: f64,
        pcg_iters: usize,
        gnc_mu: Option<f64>,
    ) -> usize {
        let n = pg.node_count();
        let m_edges = pg.edge_count();
        if n < 4 || self.lm_count < 8 || self.obs_count < 24 {
            return 0;
        }
        for i in 0..n {
            if let Some(p) = pg.node_pose(i) {
                self.work_poses[i] = p;
            }
        }
        let (active_lms, inlier_obs) = init_sba_landmarks_and_filter_obs(
            n,
            &mut self.landmarks[..self.lm_count],
            &mut self.obs[..self.obs_count],
            &self.work_poses[..n],
            &mut self.lm_kf_count[..self.lm_count],
            &mut self.lm_active[..self.lm_count],
            intr,
            baseline_m,
            init_outlier_px,
        );
        if active_lms < 8 || inlier_obs < 24 {
            return 0;
        }
        self.last_active_landmarks = active_lms;
        self.last_active_obs = inlier_obs;

        let (fx, fy, cx, cy) = (intr.fx(), intr.fy(), intr.cx(), intr.cy());
        let mut lambda = 1e-2_f64;
        let mut accepted = 0_usize;

        for _ in 0..max_lm_iters {
            for i in 0..n {
                self.u_diag[i] = SMatrix::zeros();
                self.g_p[i] = SVector::zeros();
            }
            for j in 0..self.lm_count {
                if self.lm_active[j] != 0 {
                    self.lm_v[j] = [
                        SBA_LM_PRIOR_W,
                        0.0,
                        0.0,
                        SBA_LM_PRIOR_W,
                        0.0,
                        SBA_LM_PRIOR_W,
                    ];
                    self.lm_gl[j] = [0.0; 3];
                }
            }

            let mut cost_before = 0.0_f64;
            let (mut gnc_inl, mut gnc_out) = (0_usize, 0_usize);

            // 1. Linearize all active multi-view stereo observations (with optional GNC-TLS)
            for k in 0..self.obs_count {
                let ob = self.obs[k];
                if ob.active == 0 {
                    continue;
                }
                let li = usize::from(ob.lm_idx);
                if self.lm_active[li] == 0 {
                    continue;
                }
                let ki = usize::from(ob.kf_idx);
                let t_i = self.work_poses[ki];
                let r_i = t_i.rotation_matrix();
                let pc = r_i.transpose() * (self.landmarks[li].pos_w.coords - t_i.translation());
                if !(0.30..=25.0).contains(&pc.z) {
                    self.obs_e[k] = [0.0; 18];
                    continue;
                }
                let inv_z = 1.0 / pc.z;
                let inv_z2 = inv_z * inv_z;
                let ru = fx * pc.x * inv_z + cx - f64::from(ob.u_l);
                let rv = fy * pc.y * inv_z + cy - f64::from(ob.v_l);
                let has_st = ob.has_stereo != 0;
                let xr = pc.x - baseline_m;
                let rur = if has_st {
                    fx * xr * inv_z + cx - f64::from(ob.u_r)
                } else {
                    0.0
                };
                let err_sq = ru * ru + rv * rv + rur * rur;
                let err = err_sq.sqrt();
                let gnc_w = gnc_mu.map_or(1.0, |mu| {
                    let w = crate::cert_viba::gnc_tls_weight(
                        err_sq,
                        crate::cert_viba::default_gnc_cutoff_px(),
                        mu,
                    );
                    if w > 0.05 {
                        gnc_inl += 1;
                    } else {
                        gnc_out += 1;
                    }
                    w
                });
                if gnc_w <= 1e-6 {
                    self.obs_e[k] = [0.0; 18];
                    continue;
                }
                let huber_s = if err <= SBA_HUBER_PX {
                    cost_before += 0.5 * SBA_W_PX * gnc_w * err_sq;
                    SBA_W_PX * gnc_w
                } else {
                    cost_before += SBA_W_PX * gnc_w * SBA_HUBER_PX * (err - 0.5 * SBA_HUBER_PX);
                    SBA_W_PX * gnc_w * (SBA_HUBER_PX / err)
                };

                let ju_c = Vector3::new(fx * inv_z, 0.0, -fx * pc.x * inv_z2);
                let jv_c = Vector3::new(0.0, fy * inv_z, -fy * pc.y * inv_z2);
                let jp_u = row_pose_right(&ju_c, &pc);
                let jp_v = row_pose_right(&jv_c, &pc);
                let jl_u = r_i * ju_c;
                let jl_v = r_i * jv_c;

                let mut e_mat = (jp_u * jl_u.transpose() + jp_v * jl_v.transpose()) * huber_s;
                let mut v_add = (jl_u * jl_u.transpose() + jl_v * jl_v.transpose()) * huber_s;
                let mut gl_add = (jl_u * ru + jl_v * rv) * huber_s;

                if ki > 0 {
                    self.u_diag[ki] +=
                        (jp_u * jp_u.transpose() + jp_v * jp_v.transpose()) * huber_s;
                    self.g_p[ki] += (jp_u * ru + jp_v * rv) * huber_s;
                }
                if has_st {
                    let jur_c = Vector3::new(fx * inv_z, 0.0, -fx * xr * inv_z2);
                    let jp_ur = row_pose_right(&jur_c, &pc);
                    let jl_ur = r_i * jur_c;
                    e_mat += (jp_ur * jl_ur.transpose()) * huber_s;
                    v_add += (jl_ur * jl_ur.transpose()) * huber_s;
                    gl_add += jl_ur * (rur * huber_s);
                    if ki > 0 {
                        self.u_diag[ki] += (jp_ur * jp_ur.transpose()) * huber_s;
                        self.g_p[ki] += jp_ur * (rur * huber_s);
                    }
                }

                if ki > 0 {
                    let mut arr = [0.0_f32; 18];
                    for r in 0..6 {
                        for c in 0..3 {
                            arr[r * 3 + c] = e_mat[(r, c)] as f32;
                        }
                    }
                    self.obs_e[k] = arr;
                } else {
                    self.obs_e[k] = [0.0; 18];
                }
                add_sym3(&mut self.lm_v[li], &v_add);
                self.lm_gl[li][0] += gl_add.x;
                self.lm_gl[li][1] += gl_add.y;
                self.lm_gl[li][2] += gl_add.z;
            }

            if gnc_mu.is_some() {
                self.last_gnc_inliers = gnc_inl;
                self.last_gnc_outliers = gnc_out;
            }
            // 2. PoseGraph odometry + loop backbone edges
            let edges = pg.edges_slice();
            for (e_idx, &e) in edges.iter().enumerate().take(m_edges) {
                let i = usize::from(e.from_idx);
                let j = usize::from(e.to_idx);
                let t_ij = self.work_poses[i].relative_to(&self.work_poses[j]);
                let err_arr = se3_log(&e.t_from_to.inverse().compose(&t_ij));
                let err_v = SVector::<f64, 6>::from_column_slice(&err_arr);
                let huber_s = if e.is_loop {
                    let nt = (err_arr[3] * err_arr[3]
                        + err_arr[4] * err_arr[4]
                        + err_arr[5] * err_arr[5])
                        .sqrt();
                    if nt <= 0.25 { 1.0 } else { 0.25 / nt }
                } else {
                    1.0
                };
                let scale = if e.is_loop {
                    SBA_LOOP_SCALE
                } else {
                    SBA_ODOM_SCALE
                };
                let wr = e.rot_weight * scale * huber_s;
                let wt = e.trans_weight * scale * huber_s;
                let w_diag = [wr, wr, wr, wt, wt, wt];
                self.edge_w_diag[e_idx] = w_diag;

                let mut w_err = SVector::<f64, 6>::zeros();
                for d in 0..6 {
                    w_err[d] = w_diag[d] * err_v[d];
                    cost_before += 0.5 * err_v[d] * w_err[d];
                }
                let j_i = -se3_adjoint(&t_ij.inverse());
                self.edge_j_from[e_idx] = j_i;

                if i > 0 {
                    let w_ji = scale_rows_6(&j_i, &w_diag);
                    self.u_diag[i] += j_i.transpose() * w_ji;
                    self.g_p[i] += j_i.transpose() * w_err;
                }
                if j > 0 {
                    for (d, &wd) in w_diag.iter().enumerate() {
                        self.u_diag[j][(d, d)] += wd;
                    }
                    self.g_p[j] += w_err;
                }
            }

            // 3. 2-DoF IMU gravity direction prior
            let nodes = pg.nodes_slice();
            let gw = pg.gravity_world_unit;
            let use_grav = pg.gravity_weight > 0.0;
            if use_grav {
                for (i, node) in nodes.iter().enumerate().take(n).skip(1) {
                    if !node.has_gravity {
                        continue;
                    }
                    let gc = node.gravity_cam_unit;
                    let r_i = self.work_poses[i].rotation_matrix();
                    let err_g = r_i * gc - gw;
                    cost_before += 0.5 * SBA_GRAV_WEIGHT * err_g.norm_squared();
                    let jg = -r_i * skew3(gc);
                    let h_gg = (jg.transpose() * jg) * SBA_GRAV_WEIGHT;
                    let g_gg = (jg.transpose() * err_g) * SBA_GRAV_WEIGHT;
                    for r in 0..3 {
                        self.g_p[i][r] += g_gg[r];
                        for c in 0..3 {
                            self.u_diag[i][(r, c)] += h_gg[(r, c)];
                        }
                    }
                }
            }

            // 4. Invert damped 3x3 landmark Hessians & build Schur diagonal preconditioner
            let lm_damp = (lambda * 0.5).max(1e-4);
            for j in 0..self.lm_count {
                if self.lm_active[j] != 0 {
                    let mut v = self.lm_v[j];
                    v[0] += lm_damp * (1.0 + v[0].abs());
                    v[3] += lm_damp * (1.0 + v[3].abs());
                    v[5] += lm_damp * (1.0 + v[5].abs());
                    self.lm_v_inv[j] = invert_sym3(&v);
                    self.lm_tmp[j] = mul_sym3_vec(&self.lm_v_inv[j], &self.lm_gl[j]);
                }
            }
            for i in 0..n {
                self.s_diag[i] = self.u_diag[i];
                self.b_schur[i] = -self.g_p[i];
            }
            for (&ob, e_arr) in self.obs[..self.obs_count]
                .iter()
                .zip(self.obs_e[..self.obs_count].iter())
            {
                if ob.active == 0 {
                    continue;
                }
                let ki = usize::from(ob.kf_idx);
                let li = usize::from(ob.lm_idx);
                if ki == 0 || self.lm_active[li] == 0 {
                    continue;
                }
                let vgl = self.lm_tmp[li];
                for r in 0..6 {
                    self.b_schur[ki][r] += f64::from(e_arr[r * 3]) * vgl[0]
                        + f64::from(e_arr[r * 3 + 1]) * vgl[1]
                        + f64::from(e_arr[r * 3 + 2]) * vgl[2];
                }
                let vi = &self.lm_v_inv[li];
                let mut ev = [[0.0_f64; 3]; 6];
                for (r, ev_r) in ev.iter_mut().enumerate() {
                    let e0 = f64::from(e_arr[r * 3]);
                    let e1 = f64::from(e_arr[r * 3 + 1]);
                    let e2 = f64::from(e_arr[r * 3 + 2]);
                    ev_r[0] = e0 * vi[0] + e1 * vi[1] + e2 * vi[2];
                    ev_r[1] = e0 * vi[1] + e1 * vi[3] + e2 * vi[4];
                    ev_r[2] = e0 * vi[2] + e1 * vi[4] + e2 * vi[5];
                }
                for (r, ev_r) in ev.iter().enumerate() {
                    for c in r..6 {
                        let d = ev_r[0] * f64::from(e_arr[c * 3])
                            + ev_r[1] * f64::from(e_arr[c * 3 + 1])
                            + ev_r[2] * f64::from(e_arr[c * 3 + 2]);
                        self.s_diag[ki][(r, c)] -= d;
                        if r != c {
                            self.s_diag[ki][(c, r)] -= d;
                        }
                    }
                }
            }

            self.s_diag_inv[0] = SMatrix::zeros();
            for i in 1..n {
                for d in 0..6 {
                    let damp = lambda * (1.0 + self.u_diag[i][(d, d)].abs()) + 1e-3;
                    self.damp_p[i][d] = damp;
                    self.s_diag[i][(d, d)] += damp;
                }
                self.s_diag_inv[i] = self.s_diag[i]
                    .cholesky()
                    .map(|c| c.inverse())
                    .filter(|inv| inv.iter().all(|v| v.is_finite()))
                    .unwrap_or_else(|| SMatrix::identity() * 1e-3);
            }

            // 5. Block-Tridiagonal Thomas-Preconditioned Implicit Schur-PCG + landmark back-sub
            build_sba_thomas_precond(
                n,
                m_edges,
                &self.s_diag[..n],
                &self.s_diag_inv[..n],
                edges,
                &self.edge_j_from[..m_edges],
                &self.edge_w_diag[..m_edges],
                &mut self.tri_sub[..n],
                &mut self.tri_s_inv[..n],
            );
            solve_sba_implicit_schur_pcg(
                n,
                self.lm_count,
                m_edges,
                &self.obs[..self.obs_count],
                &self.obs_e[..self.obs_count],
                &self.lm_active[..self.lm_count],
                &self.lm_v_inv[..self.lm_count],
                &mut self.lm_tmp[..self.lm_count],
                &mut self.lm_dx[..self.lm_count],
                &self.u_diag[..n],
                &self.tri_sub[..n],
                &self.tri_s_inv[..n],
                &mut self.tri_w[..n],
                &self.damp_p[..n],
                &self.b_schur[..n],
                edges,
                &self.edge_j_from[..m_edges],
                &self.edge_w_diag[..m_edges],
                &mut self.pcg_x[..n],
                &mut self.pcg_r[..n],
                &mut self.pcg_z[..n],
                &mut self.pcg_p[..n],
                &mut self.pcg_ap[..n],
                pcg_iters,
            );

            let (step_sq, max_trans_step) = backsubstitute_sba_step(
                n,
                &self.obs[..self.obs_count],
                &self.obs_e[..self.obs_count],
                &self.landmarks[..self.lm_count],
                &self.lm_active[..self.lm_count],
                &self.lm_gl[..self.lm_count],
                &self.lm_v_inv[..self.lm_count],
                &self.pcg_x[..n],
                &self.work_poses[..n],
                &mut self.lm_tmp[..self.lm_count],
                &mut self.lm_cand[..self.lm_count],
                &mut self.cand_poses[..n],
            );
            if !step_sq.is_finite() || max_trans_step > 2.0 {
                lambda = (lambda * 10.0).min(1e6);
                continue;
            }

            let cost_after = eval_sba_total_cost(
                n,
                m_edges,
                &self.obs[..self.obs_count],
                &self.lm_active[..self.lm_count],
                &self.lm_cand[..self.lm_count],
                &self.cand_poses[..n],
                edges,
                &self.edge_w_diag[..m_edges],
                nodes,
                use_grav,
                gw,
                SBA_GRAV_WEIGHT,
                intr,
                baseline_m,
                SBA_W_PX,
                SBA_HUBER_PX,
                gnc_mu,
            );
            if cost_after < cost_before {
                self.work_poses[1..n].copy_from_slice(&self.cand_poses[1..n]);
                for j in 0..self.lm_count {
                    if self.lm_active[j] != 0 {
                        self.landmarks[j].pos_w = self.lm_cand[j];
                    }
                }
                accepted += 1;
                lambda = (lambda * 0.35).max(1e-5);
                if step_sq < 1e-8 {
                    break;
                }
            } else {
                lambda = (lambda * 5.0).min(1e6);
            }
        }

        if accepted > 0 {
            for i in 1..n {
                pg.set_node_pose(i, self.work_poses[i]);
            }
            self.total_solves = self.total_solves.saturating_add(1);
        }
        accepted
    }

    #[must_use]
    pub fn raw_landmarks_and_obs(&self) -> (&[SbaLandmark], &[SbaObs]) {
        (
            &self.landmarks[..self.lm_count],
            &self.obs[..self.obs_count],
        )
    }
}
impl Default for GlobalSparseBa {
    fn default() -> Self {
        Self::new()
    }
}
