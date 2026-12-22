use nalgebra::{SMatrix, SVector, Vector3};
use rp_domain::{Pose3, TimestampNs, se3_exp, se3_log, skew3};

use crate::global_sba_ops::{scale_rows_6, se3_adjoint};

pub const MAX_PG_NODES: usize = 2048;
pub const MAX_PG_EDGES: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub struct PoseGraphNode {
    pub kf_id: u64,
    pub timestamp: TimestampNs,
    pub t_wc: Pose3,
    /// Unit gravity vector measured in camera frame (`R_cw * g_world_unit`).
    pub gravity_cam_unit: Vector3<f64>,
    pub has_gravity: bool,
    pub atlas_map_id: u16,
    pub valid: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct PoseGraphEdge {
    pub from_idx: u16,
    pub to_idx: u16,
    pub t_from_to: Pose3,
    pub rot_weight: f64,
    pub trans_weight: f64,
    pub is_loop: bool,
    pub is_atlas_tether: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PgStepPhase {
    Assemble,
    Pcg,
}

/// Snapshot-isolated linear single-use resumable state for `NekoSlice` MVCC pose-graph solves.
/// Non-`Copy`, non-`Clone`, non-`Default`: bound to `(graph_id, base_rev, snapshot_gen)` (closes A28-M02).
#[derive(Debug)]
pub struct PgSliceState {
    pub(crate) graph_id: u64,
    pub(crate) base_rev: u64,
    pub(crate) snapshot_gen: u64,
    pub(crate) n_snap: usize,
    pub(crate) m_snap: usize,
    pub(crate) snap_end_pose: Pose3,
    pub(crate) gn_done: usize,
    pub(crate) gn_max: usize,
    pub(crate) accepted: usize,
    pub(crate) lambda: f64,
    pub(crate) converged: bool,
    pub(crate) phase: PgStepPhase,
    pub(crate) pcg_done: usize,
    pub(crate) pcg_max: usize,
    pub(crate) rz_old: f64,
    pub(crate) rz_tol: f64,
    pub(crate) cost_before: f64,
}

use crate::pose_graph_ops::{CompactPgJob, next_pose_graph_id};

/// Zero-allocation global SE(3) Lie-manifold Pose-Graph Optimizer using Block-Tridiagonal PCG.
#[derive(Debug)]
pub struct PoseGraph {
    pub(crate) graph_id: u64,
    pub(crate) graph_rev: u64,
    pub(crate) nodes: Vec<PoseGraphNode>,
    pub(crate) node_count: usize,
    pub(crate) edges: Vec<PoseGraphEdge>,
    pub(crate) edge_count: usize,
    // Pre-allocated PCG linear-system buffers (zero heap allocations during optimization)
    pub(crate) edge_j_from: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) edge_w_diag: Vec<[f64; 6]>,
    pub(crate) diag_blocks: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) tri_sub: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) tri_s_inv: Vec<SMatrix<f64, 6, 6>>,
    pub(crate) tri_w: Vec<SVector<f64, 6>>,
    pub(crate) damp_diag: Vec<[f64; 6]>,
    pub(crate) grad: Vec<SVector<f64, 6>>,
    pub(crate) x_vec: Vec<SVector<f64, 6>>,
    pub(crate) r_vec: Vec<SVector<f64, 6>>,
    pub(crate) z_vec: Vec<SVector<f64, 6>>,
    pub(crate) p_vec: Vec<SVector<f64, 6>>,
    pub(crate) ap_vec: Vec<SVector<f64, 6>>,
    pub(crate) slice_poses: Vec<Pose3>,
    pub(crate) cand_poses: Vec<Pose3>,
    pub(crate) gravity_world_unit: Vector3<f64>,
    pub(crate) gravity_weight: f64,
    pub total_optimizations: u64,
    pub active_atlas_map: u16,
    pub atlas_splits: u32,
    pub atlas_merges: u32,
    pub current_frame_idx: usize,
    pub job_recorder: Option<Vec<CompactPgJob>>,
    pub(crate) next_slice_gen: u64,
    pub(crate) active_slice_gen: u64,
}

impl PoseGraph {
    #[must_use]
    pub fn new() -> Self {
        Self {
            graph_id: next_pose_graph_id(),
            graph_rev: 0,
            nodes: vec![PoseGraphNode::default(); MAX_PG_NODES],
            node_count: 0,
            edges: vec![PoseGraphEdge::default(); MAX_PG_EDGES],
            edge_count: 0,
            edge_j_from: vec![SMatrix::zeros(); MAX_PG_EDGES],
            edge_w_diag: vec![[0.0; 6]; MAX_PG_EDGES],
            diag_blocks: vec![SMatrix::zeros(); MAX_PG_NODES],
            tri_sub: vec![SMatrix::zeros(); MAX_PG_NODES],
            tri_s_inv: vec![SMatrix::identity(); MAX_PG_NODES],
            tri_w: vec![SVector::zeros(); MAX_PG_NODES],
            damp_diag: vec![[0.0; 6]; MAX_PG_NODES],
            grad: vec![SVector::zeros(); MAX_PG_NODES],
            x_vec: vec![SVector::zeros(); MAX_PG_NODES],
            r_vec: vec![SVector::zeros(); MAX_PG_NODES],
            z_vec: vec![SVector::zeros(); MAX_PG_NODES],
            p_vec: vec![SVector::zeros(); MAX_PG_NODES],
            ap_vec: vec![SVector::zeros(); MAX_PG_NODES],
            slice_poses: vec![Pose3::identity(); MAX_PG_NODES],
            cand_poses: vec![Pose3::identity(); MAX_PG_NODES],
            gravity_world_unit: Vector3::new(0.0, 0.0, -1.0),
            gravity_weight: 300.0,
            total_optimizations: 0,
            active_atlas_map: 0,
            atlas_splits: 0,
            atlas_merges: 0,
            current_frame_idx: 0,
            job_recorder: None,
            next_slice_gen: 0,
            active_slice_gen: 0,
        }
    }

    pub fn reset(&mut self) {
        self.node_count = 0;
        self.edge_count = 0;
        self.gravity_world_unit = Vector3::new(0.0, 0.0, -1.0);
        self.total_optimizations = 0;
        self.active_atlas_map = 0;
        self.atlas_splits = 0;
        self.atlas_merges = 0;
        self.bump_graph_rev();
    }

    pub fn set_gravity_world(&mut self, gravity_w: Vector3<f64>) {
        let n = gravity_w.norm();
        if n.is_finite() && n > 1.0 {
            self.set_gravity_unit(gravity_w / n);
        }
    }

    pub fn refresh_gravity_world(&mut self, gravity_w: Vector3<f64>) {
        let n = gravity_w.norm();
        if !n.is_finite() || n <= 1.0 {
            return;
        }
        let g_unit = gravity_w / n;
        self.gravity_world_unit = g_unit;
        for node in &mut self.nodes[..self.node_count] {
            if node.valid {
                node.gravity_cam_unit = node.t_wc.rotation_matrix().transpose() * g_unit;
                node.has_gravity = true;
            }
        }
        self.bump_graph_rev();
    }

    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    #[must_use]
    pub const fn edge_count(&self) -> usize {
        self.edge_count
    }

    #[must_use]
    pub fn node_pose(&self, idx: usize) -> Option<Pose3> {
        if idx < self.node_count && self.nodes[idx].valid {
            Some(self.nodes[idx].t_wc)
        } else {
            None
        }
    }

    #[must_use]
    pub fn nodes_slice(&self) -> &[PoseGraphNode] {
        &self.nodes[..self.node_count]
    }

    #[must_use]
    pub fn edges_slice(&self) -> &[PoseGraphEdge] {
        &self.edges[..self.edge_count]
    }

    #[must_use]
    pub fn edge_weights_slice(&self) -> &[[f64; 6]] {
        &self.edge_w_diag[..self.edge_count]
    }

    pub fn add_node(&mut self, kf_id: u64, t_wc: Pose3) -> Option<usize> {
        self.add_node_with_gravity(kf_id, TimestampNs::new(0), t_wc, None)
    }

    pub fn add_node_with_gravity(
        &mut self,
        kf_id: u64,
        timestamp: TimestampNs,
        t_wc: Pose3,
        gravity_w_opt: Option<Vector3<f64>>,
    ) -> Option<usize> {
        let rel_odom = if self.node_count > 0 {
            Some(self.nodes[self.node_count - 1].t_wc.relative_to(&t_wc))
        } else {
            None
        };
        self.add_node_with_atlas_map(
            kf_id,
            timestamp,
            t_wc,
            rel_odom,
            gravity_w_opt,
            1.0,
            self.active_atlas_map,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_node_with_atlas_map(
        &mut self,
        kf_id: u64,
        timestamp: TimestampNs,
        t_wc: Pose3,
        rel_odom: Option<Pose3>,
        gravity_w_opt: Option<Vector3<f64>>,
        odom_scale: f64,
        atlas_map_id: u16,
        is_atlas_tether: bool,
    ) -> Option<usize> {
        if self.node_count >= MAX_PG_NODES {
            return None;
        }
        let idx = self.node_count;
        let (has_gravity, gravity_cam_unit) = if let Some(gw) = gravity_w_opt
            && gw.norm() > 1.0
        {
            let g_unit = gw.normalize();
            (true, t_wc.rotation_matrix().transpose() * g_unit)
        } else {
            (false, Vector3::new(0.0, 0.0, -1.0))
        };
        let init_pose = if idx > 0
            && let Some(rel) = rel_odom
        {
            self.nodes[idx - 1].t_wc.compose(&rel)
        } else {
            t_wc
        };
        self.nodes[idx] = PoseGraphNode {
            kf_id,
            timestamp,
            t_wc: init_pose,
            gravity_cam_unit,
            has_gravity,
            atlas_map_id,
            valid: true,
        };
        self.node_count += 1;
        if idx > 0 {
            let rel = rel_odom.unwrap_or_else(|| self.nodes[idx - 1].t_wc.relative_to(&init_pose));
            let min_s = if is_atlas_tether { 0.002 } else { 0.04 };
            let s = odom_scale.clamp(min_s, 1.0);
            let e_idx = self.edge_count;
            if self.add_edge(idx - 1, idx, rel, 400.0 * s, 200.0 * s, false) && is_atlas_tether {
                self.edges[e_idx].is_atlas_tether = true;
            }
        }
        Some(idx)
    }

    /// Unifies two `NekoAtlas` submaps bridged by a verified cross-map loop edge and severs all
    /// poisoned blackout tether springs now internal to the merged submap (`0` heap allocs).
    pub fn merge_atlas_maps_for_edge(&mut self, from_idx: usize, to_idx: usize) -> bool {
        if from_idx >= self.node_count || to_idx >= self.node_count {
            return false;
        }
        let ma = self.nodes[from_idx].atlas_map_id;
        let mb = self.nodes[to_idx].atlas_map_id;
        if ma == mb {
            return false;
        }
        let target = ma.min(mb);
        let old = ma.max(mb);
        for node in &mut self.nodes[..self.node_count] {
            if node.atlas_map_id == old {
                node.atlas_map_id = target;
            }
        }
        if self.active_atlas_map == old {
            self.active_atlas_map = target;
        }
        for e in &mut self.edges[..self.edge_count] {
            if e.is_atlas_tether
                && self.nodes[usize::from(e.from_idx)].atlas_map_id
                    == self.nodes[usize::from(e.to_idx)].atlas_map_id
            {
                e.rot_weight = 0.0;
                e.trans_weight = 0.0;
                e.is_atlas_tether = false;
            }
        }
        self.bump_graph_rev();
        self.atlas_merges = self.atlas_merges.saturating_add(1);
        true
    }

    pub fn set_node_pose(&mut self, idx: usize, t_wc: Pose3) {
        if idx < self.node_count && self.nodes[idx].valid {
            self.nodes[idx].t_wc = t_wc;
            self.bump_graph_rev();
        }
    }

    pub fn add_edge(
        &mut self,
        from_idx: usize,
        to_idx: usize,
        t_from_to: Pose3,
        rot_weight: f64,
        trans_weight: f64,
        is_loop: bool,
    ) -> bool {
        if self.edge_count >= MAX_PG_EDGES
            || from_idx >= self.node_count
            || to_idx >= self.node_count
            || from_idx == to_idx
        {
            return false;
        }
        self.edges[self.edge_count] = PoseGraphEdge {
            from_idx: from_idx as u16,
            to_idx: to_idx as u16,
            t_from_to,
            rot_weight,
            trans_weight,
            is_loop,
            is_atlas_tether: false,
        };
        self.edge_count += 1;
        if is_loop {
            let _ = self.merge_atlas_maps_for_edge(from_idx, to_idx);
        }
        true
    }

    pub fn update_edge_measurement(
        &mut self,
        edge_idx: usize,
        t_from_to: Pose3,
        rot_weight: f64,
        trans_weight: f64,
    ) -> bool {
        if edge_idx >= self.edge_count {
            return false;
        }
        self.edges[edge_idx].t_from_to = t_from_to;
        self.edges[edge_idx].rot_weight = rot_weight;
        self.edges[edge_idx].trans_weight = trans_weight;
        self.bump_graph_rev();
        true
    }

    /// Freezes a snapshot `[0..n_snap, 0..m_snap]` into the MVCC shadow buffer `slice_poses`
    /// so subsequent keyframes append safely at `>= n_snap` with zero torn reads or double-shifts.
    #[must_use]
    pub fn begin_sliced_optimize(&mut self, max_gn_iters: usize) -> Option<PgSliceState> {
        let n = self.node_count;
        let m = self.edge_count;
        if n < 3 || m < 2 || max_gn_iters == 0 {
            return None;
        }
        if self.graph_id == 0 {
            return None;
        }
        let next_gen = self.next_slice_gen.checked_add(1)?;
        for i in 0..n {
            self.slice_poses[i] = self.nodes[i].t_wc;
        }
        self.next_slice_gen = next_gen;
        self.active_slice_gen = next_gen;
        Some(PgSliceState {
            graph_id: self.graph_id,
            base_rev: self.graph_rev,
            snapshot_gen: self.active_slice_gen,
            n_snap: n,
            m_snap: m,
            snap_end_pose: self.nodes[n - 1].t_wc,
            gn_done: 0,
            gn_max: max_gn_iters,
            accepted: 0,
            lambda: 1e-3,
            converged: false,
            phase: PgStepPhase::Assemble,
            pcg_done: 0,
            pcg_max: 0,
            rz_old: 0.0,
            rz_tol: 0.0,
            cost_before: 0.0,
        })
    }

    pub fn step_sliced_optimize(&mut self, st: &mut PgSliceState) -> bool {
        let n = st.n_snap;
        let m = st.m_snap;
        if st.graph_id != self.graph_id
            || st.base_rev != self.graph_rev
            || st.snapshot_gen == 0
            || st.snapshot_gen != self.active_slice_gen
            || st.converged
            || (st.phase == PgStepPhase::Assemble && st.gn_done >= st.gn_max)
            || n < 3
            || m < 2
        {
            return true;
        }
        if st.phase == PgStepPhase::Assemble {
            st.gn_done += 1;
            st.pcg_max = if n > 1000 { 24 } else { 40 };
            st.pcg_done = 0;
            st.cost_before = self.assemble_and_factor_tridiag(n, m, st.lambda);
            let (rz_old, rz_tol) = self.init_pcg(n);
            st.rz_old = rz_old;
            st.rz_tol = rz_tol;
            st.phase = PgStepPhase::Pcg;
            if n > 500 && rz_old >= 1e-14 {
                return false;
            }
        }
        let pcg_chunk = (10_000 / n.max(1)).clamp(6, 16);
        let pcg_finished = self.step_pcg_chunk(n, m, st, pcg_chunk);
        if !pcg_finished {
            return false;
        }
        self.finish_lm_trial_step(n, m, st)
    }

    fn assemble_and_factor_tridiag(&mut self, n: usize, m: usize, lambda: f64) -> f64 {
        for i in 0..n {
            self.diag_blocks[i] = SMatrix::zeros();
            self.tri_sub[i] = SMatrix::zeros();
            self.grad[i] = SVector::zeros();
        }
        let mut cost_before = 0.0_f64;
        for e_idx in 0..m {
            let e = self.edges[e_idx];
            let i = usize::from(e.from_idx);
            let j = usize::from(e.to_idx);
            let t_i = self.slice_poses[i];
            let t_j = self.slice_poses[j];
            let t_ij = t_i.relative_to(&t_j);
            let err_pose = e.t_from_to.inverse().compose(&t_ij);
            let err_arr = se3_log(&err_pose);
            let err_v = SVector::<f64, 6>::from_column_slice(&err_arr);

            let huber_scale = if e.is_loop {
                let norm_t =
                    (err_arr[3] * err_arr[3] + err_arr[4] * err_arr[4] + err_arr[5] * err_arr[5])
                        .sqrt();
                if norm_t <= 0.25 { 1.0 } else { 0.25 / norm_t }
            } else {
                1.0
            };
            let wr = e.rot_weight * huber_scale;
            let wt = e.trans_weight * huber_scale;
            let w_diag = [wr, wr, wr, wt, wt, wt];
            self.edge_w_diag[e_idx] = w_diag;

            let mut w_err = SVector::<f64, 6>::zeros();
            for k in 0..6 {
                w_err[k] = w_diag[k] * err_v[k];
                cost_before += 0.5 * err_v[k] * w_err[k];
            }
            let j_i = -se3_adjoint(&t_ij.inverse());
            self.edge_j_from[e_idx] = j_i;

            if i > 0 {
                let w_ji = scale_rows_6(&j_i, &w_diag);
                self.diag_blocks[i] += j_i.transpose() * w_ji;
                self.grad[i] += j_i.transpose() * w_err;
                if j == i + 1 {
                    self.tri_sub[j] += w_ji;
                } else if i == j + 1 && j > 0 {
                    self.tri_sub[i] += w_ji.transpose();
                }
            }
            if j > 0 {
                for (k, &wd) in w_diag.iter().enumerate() {
                    self.diag_blocks[j][(k, k)] += wd;
                }
                self.grad[j] += w_err;
            }
        }
        if self.gravity_weight > 0.0 {
            let gw = self.gravity_world_unit;
            let wg = self.gravity_weight;
            for i in 1..n {
                if !self.nodes[i].has_gravity {
                    continue;
                }
                let gc = self.nodes[i].gravity_cam_unit;
                let r_i = self.slice_poses[i].rotation_matrix();
                let err_g = r_i * gc - gw;
                cost_before += 0.5 * wg * err_g.norm_squared();
                let jg = -r_i * skew3(gc);
                let h_gg = (jg.transpose() * jg) * wg;
                let g_gg = (jg.transpose() * err_g) * wg;
                for r in 0..3 {
                    self.grad[i][r] += g_gg[r];
                    for c in 0..3 {
                        self.diag_blocks[i][(r, c)] += h_gg[(r, c)];
                    }
                }
            }
        }
        // Exact 6x6 Block-Tridiagonal Cholesky/Thomas preconditioner (skip unused diag_inv unless fallback)
        self.tri_s_inv[0] = SMatrix::zeros();
        for i in 1..n {
            for k in 0..6 {
                let d_val = self.diag_blocks[i][(k, k)];
                let damp = lambda * (1.0 + d_val.abs()) + 1e-5;
                self.damp_diag[i][k] = damp;
                self.diag_blocks[i][(k, k)] += damp;
            }
            let s_i = if i == 1 {
                self.diag_blocks[1]
            } else {
                let l_i = self.tri_sub[i];
                self.diag_blocks[i] - l_i * self.tri_s_inv[i - 1] * l_i.transpose()
            };
            if let Some(chol) = s_i.cholesky() {
                let inv = chol.inverse();
                if inv.iter().all(|v| v.is_finite()) {
                    self.tri_s_inv[i] = inv;
                    continue;
                }
            }
            self.tri_sub[i] = SMatrix::zeros();
            self.tri_s_inv[i] = self.diag_blocks[i]
                .cholesky()
                .map(|c| c.inverse())
                .filter(|inv| inv.iter().all(|v| v.is_finite()))
                .unwrap_or_else(|| SMatrix::identity() * 1e-3);
        }
        cost_before
    }

    fn finish_lm_trial_step(&mut self, n: usize, m: usize, st: &mut PgSliceState) -> bool {
        let mut step_sq = 0.0_f64;
        self.cand_poses[0] = self.slice_poses[0];
        for i in 1..n {
            let x = self.x_vec[i];
            step_sq += x.norm_squared();
            let xi = [x[0], x[1], x[2], x[3], x[4], x[5]];
            self.cand_poses[i] = self.slice_poses[i].compose(&se3_exp(&xi));
        }
        if step_sq.is_finite() {
            let cost_after = self.eval_cost_for(&self.cand_poses[..n], m);
            if cost_after < st.cost_before {
                self.slice_poses[1..n].copy_from_slice(&self.cand_poses[1..n]);
                st.accepted += 1;
                st.lambda = (st.lambda * 0.35).max(1e-5);
                let rel_drop = (st.cost_before - cost_after) / st.cost_before.max(1.0);
                if step_sq < 1e-10 || (st.accepted >= 2 && rel_drop <= 2e-4) {
                    st.converged = true;
                }
            } else {
                st.lambda = (st.lambda * 5.0).min(1e5);
            }
        } else {
            st.lambda = (st.lambda * 10.0).min(1e5);
        }
        st.phase = PgStepPhase::Assemble;
        let done = st.converged || st.gn_done >= st.gn_max;
        if done && st.accepted > 0 {
            self.total_optimizations = self.total_optimizations.saturating_add(1);
        }
        done
    }

    /// Atomically commits `slice_poses[1..n_snap]` into `nodes` and rigidly propagates the
    /// exact closure delta `T_opt(n_snap-1) * T_snap(n_snap-1)^-1` onto appended tail nodes.
    /// Consumes `st` by value and enforces `(graph_id, base_rev, snapshot_gen)` isolation (closes A28-M02).
    #[allow(clippy::needless_pass_by_value)]
    pub fn commit_sliced_tail(&mut self, st: PgSliceState) -> Option<Pose3> {
        if st.graph_id != self.graph_id
            || st.base_rev != self.graph_rev
            || st.n_snap == 0
            || st.n_snap > self.node_count
            || st.snapshot_gen == 0
            || st.snapshot_gen != self.active_slice_gen
        {
            return None;
        }
        self.active_slice_gen = 0;
        for i in 1..st.n_snap {
            self.nodes[i].t_wc = self.slice_poses[i];
        }
        let opt_end = self.slice_poses[st.n_snap - 1];
        let delta_tail = opt_end.compose(&st.snap_end_pose.inverse());
        for k in st.n_snap..self.node_count {
            if self.nodes[k].valid {
                self.nodes[k].t_wc = delta_tail.compose(&self.nodes[k].t_wc);
            }
        }
        Some(delta_tail)
    }

    /// Runs Levenberg-Marquardt + Block-Tridiagonal PCG over the global SE(3) pose graph.
    /// Node 0 stays fixed as global gauge anchor. Returns number of accepted GN iterations.
    pub fn optimize(&mut self, max_gn_iters: usize) -> usize {
        if self.job_recorder.is_some()
            && self.node_count >= 3
            && self.edge_count >= 2
            && max_gn_iters > 0
        {
            let job = self.capture_compact_job(self.current_frame_idx, max_gn_iters);
            if let Some(ref mut rec) = self.job_recorder {
                rec.push(job);
            }
        }
        let Some(mut st) = self.begin_sliced_optimize(max_gn_iters) else {
            return 0;
        };
        while !self.step_sliced_optimize(&mut st) {}
        let accepted = st.accepted;
        if accepted > 0 {
            let _ = self.commit_sliced_tail(st);
        } else {
            self.clear_external_slice_gen_if_active(st.graph_id, st.base_rev, st.snapshot_gen);
        }
        accepted
    }

    fn apply_block_tridiag_precond(&mut self, n: usize) {
        self.tri_w[0] = SVector::zeros();
        self.z_vec[0] = SVector::zeros();
        for i in 1..n {
            let y_i = if i == 1 {
                self.r_vec[1]
            } else {
                self.r_vec[i] - self.tri_sub[i] * self.tri_w[i - 1]
            };
            self.tri_w[i] = self.tri_s_inv[i] * y_i;
        }
        let mut i = n.saturating_sub(1);
        while i >= 1 {
            self.z_vec[i] = if i + 1 == n {
                self.tri_w[i]
            } else {
                self.tri_w[i]
                    - self.tri_s_inv[i] * (self.tri_sub[i + 1].transpose() * self.z_vec[i + 1])
            };
            i -= 1;
        }
    }

    fn init_pcg(&mut self, n: usize) -> (f64, f64) {
        for i in 0..n {
            self.x_vec[i] = SVector::zeros();
            self.r_vec[i] = if i == 0 {
                SVector::zeros()
            } else {
                -self.grad[i]
            };
        }
        self.apply_block_tridiag_precond(n);
        let mut rz_old = 0.0_f64;
        self.p_vec[0] = SVector::zeros();
        for i in 1..n {
            self.p_vec[i] = self.z_vec[i];
            rz_old += self.r_vec[i].dot(&self.z_vec[i]);
        }
        let rz_tol = (rz_old * 1e-10).max(1e-14);
        (rz_old, rz_tol)
    }

    fn step_pcg_chunk(
        &mut self,
        n: usize,
        m: usize,
        st: &mut PgSliceState,
        max_chunk: usize,
    ) -> bool {
        if st.rz_old < 1e-14 || !st.rz_old.is_finite() || st.pcg_done >= st.pcg_max {
            return true;
        }
        let limit = (st.pcg_done + max_chunk).min(st.pcg_max);
        while st.pcg_done < limit {
            st.pcg_done += 1;
            for i in 0..n {
                self.ap_vec[i] = SVector::zeros();
            }
            for e_idx in 0..m {
                let e = self.edges[e_idx];
                let i = usize::from(e.from_idx);
                let j = usize::from(e.to_idx);
                let j_i = &self.edge_j_from[e_idx];
                let w = &self.edge_w_diag[e_idx];
                let mut ep = SVector::<f64, 6>::zeros();
                if i > 0 {
                    ep += j_i * self.p_vec[i];
                }
                if j > 0 {
                    ep += self.p_vec[j];
                }
                let mut wep = SVector::<f64, 6>::zeros();
                for k in 0..6 {
                    wep[k] = w[k] * ep[k];
                }
                if i > 0 {
                    self.ap_vec[i] += j_i.transpose() * wep;
                }
                if j > 0 {
                    self.ap_vec[j] += wep;
                }
            }
            for i in 1..n {
                if self.gravity_weight > 0.0 && self.nodes[i].has_gravity {
                    let gc = self.nodes[i].gravity_cam_unit;
                    let p_rot = Vector3::new(self.p_vec[i][0], self.p_vec[i][1], self.p_vec[i][2]);
                    let h_p = (p_rot - gc * gc.dot(&p_rot)) * self.gravity_weight;
                    for r in 0..3 {
                        self.ap_vec[i][r] += h_p[r];
                    }
                }
                for k in 0..6 {
                    self.ap_vec[i][k] += self.damp_diag[i][k] * self.p_vec[i][k];
                }
            }
            let mut pap = 0.0_f64;
            for i in 1..n {
                pap += self.p_vec[i].dot(&self.ap_vec[i]);
            }
            if pap <= 1e-16 || !pap.is_finite() {
                return true;
            }
            let alpha = st.rz_old / pap;
            for i in 1..n {
                self.x_vec[i] += self.p_vec[i] * alpha;
                self.r_vec[i] -= self.ap_vec[i] * alpha;
            }
            self.apply_block_tridiag_precond(n);
            let mut rz_new = 0.0_f64;
            for i in 1..n {
                rz_new += self.r_vec[i].dot(&self.z_vec[i]);
            }
            if rz_new < st.rz_tol || !rz_new.is_finite() {
                st.rz_old = rz_new;
                return true;
            }
            let beta = rz_new / st.rz_old;
            for i in 1..n {
                self.p_vec[i] = self.z_vec[i] + self.p_vec[i] * beta;
            }
            st.rz_old = rz_new;
        }
        st.pcg_done >= st.pcg_max
    }
}

impl Default for PoseGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "pose_graph_v32_tests.rs"]
mod v32_tests;
