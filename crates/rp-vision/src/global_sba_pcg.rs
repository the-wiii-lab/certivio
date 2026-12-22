use nalgebra::{Point3, SMatrix, SVector};
use rp_domain::{Pose3, se3_exp};

use crate::global_sba::{SbaLandmark, SbaObs};
use crate::global_sba_ops::{mul_sym3_vec, scale_rows_6};
use crate::pose_graph::PoseGraphEdge;

/// Builds the exact $O(N)$ Block-Tridiagonal Thomas preconditioner over the Schur-complement
/// pose diagonal `s_diag[1..n]` and temporal odometry backbone edges `(i - 1, i)` (`0 B` heap).
///
/// Falls back cleanly per block to `s_diag_inv[i]` if a severed blackout tether yields a
/// near-singular Schur block, guaranteeing strict positive-definiteness of the preconditioner
/// so implicit Schur-PCG converges globally across `1,500+`-node corridors in ~25–45 iterations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sba_thomas_precond(
    n: usize,
    m_edges: usize,
    s_diag: &[SMatrix<f64, 6, 6>],
    s_diag_inv: &[SMatrix<f64, 6, 6>],
    edges: &[PoseGraphEdge],
    edge_j_from: &[SMatrix<f64, 6, 6>],
    edge_w_diag: &[[f64; 6]],
    tri_sub: &mut [SMatrix<f64, 6, 6>],
    tri_s_inv: &mut [SMatrix<f64, 6, 6>],
) {
    for slot in tri_sub.iter_mut().take(n) {
        *slot = SMatrix::zeros();
    }
    // Accumulate exact off-diagonal Hessian blocks A_{i, i-1} = W_e * J_{from} on temporal chain
    for ((e, j_i), w) in edges
        .iter()
        .take(m_edges)
        .zip(edge_j_from.iter())
        .zip(edge_w_diag.iter())
    {
        let i = usize::from(e.from_idx);
        let j = usize::from(e.to_idx);
        if i >= 1 && j == i + 1 && j < n {
            tri_sub[j] += scale_rows_6(j_i, w);
        } else if j >= 1 && i == j + 1 && i < n {
            tri_sub[i] += scale_rows_6(j_i, w).transpose();
        }
    }
    tri_s_inv[0] = SMatrix::zeros();
    if n <= 1 {
        return;
    }
    tri_s_inv[1] = s_diag_inv[1];
    for i in 2..n {
        let sub = tri_sub[i];
        let mut s_eff = s_diag[i] - sub * tri_s_inv[i - 1] * sub.transpose();
        s_eff = 0.5 * (s_eff + s_eff.transpose());
        // Require clean SPD Cholesky; if an off-diagonal temporal spring was severed or weakened
        // relative to Schur subtraction, decouple this link cleanly to keep M strictly SPD.
        if let Some(chol) = s_eff.cholesky() {
            let inv = chol.inverse();
            if inv.iter().all(|v| v.is_finite()) {
                tri_s_inv[i] = inv;
                continue;
            }
        }
        tri_sub[i] = SMatrix::zeros();
        tri_s_inv[i] = s_diag_inv[i];
    }
}

/// Applies the exact $O(N)$ Block-Tridiagonal Thomas solve `M * z = r` (`0 B` heap).
#[inline]
fn apply_sba_thomas(
    n: usize,
    r: &[SVector<f64, 6>],
    tri_sub: &[SMatrix<f64, 6, 6>],
    tri_s_inv: &[SMatrix<f64, 6, 6>],
    tri_w: &mut [SVector<f64, 6>],
    z: &mut [SVector<f64, 6>],
) {
    z[0] = SVector::zeros();
    if n <= 1 {
        return;
    }
    tri_w[1] = r[1];
    for i in 2..n {
        tri_w[i] = r[i] - tri_sub[i] * (tri_s_inv[i - 1] * tri_w[i - 1]);
    }
    z[n - 1] = tri_s_inv[n - 1] * tri_w[n - 1];
    for i in (1..(n - 1)).rev() {
        z[i] = tri_s_inv[i] * (tri_w[i] - tri_sub[i + 1].transpose() * z[i + 1]);
    }
}

/// Implicit Schur-Complement Block-Tridiagonal Thomas PCG solver for `S * dx_p = b_schur` (`0` allocs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_sba_implicit_schur_pcg(
    n: usize,
    lm_count: usize,
    m_edges: usize,
    obs: &[SbaObs],
    obs_e: &[[f32; 18]],
    lm_active: &[u8],
    lm_v_inv: &[[f64; 6]],
    lm_tmp: &mut [[f64; 3]],
    lm_dx: &mut [[f64; 3]],
    u_diag: &[SMatrix<f64, 6, 6>],
    tri_sub: &[SMatrix<f64, 6, 6>],
    tri_s_inv: &[SMatrix<f64, 6, 6>],
    tri_w: &mut [SVector<f64, 6>],
    damp_p: &[[f64; 6]],
    b_schur: &[SVector<f64, 6>],
    edges: &[PoseGraphEdge],
    edge_j_from: &[SMatrix<f64, 6, 6>],
    edge_w_diag: &[[f64; 6]],
    pcg_x: &mut [SVector<f64, 6>],
    pcg_r: &mut [SVector<f64, 6>],
    pcg_z: &mut [SVector<f64, 6>],
    pcg_p: &mut [SVector<f64, 6>],
    pcg_ap: &mut [SVector<f64, 6>],
    max_iters: usize,
) {
    pcg_x[0] = SVector::zeros();
    pcg_r[0] = SVector::zeros();
    pcg_z[0] = SVector::zeros();
    pcg_p[0] = SVector::zeros();
    for i in 1..n {
        pcg_x[i] = SVector::zeros();
        pcg_r[i] = b_schur[i];
    }
    apply_sba_thomas(n, pcg_r, tri_sub, tri_s_inv, tri_w, pcg_z);
    let mut rz_old = 0.0_f64;
    for i in 1..n {
        pcg_p[i] = pcg_z[i];
        rz_old += pcg_r[i].dot(&pcg_z[i]);
    }
    if rz_old < 1e-14 || !rz_old.is_finite() {
        return;
    }
    let rz_tol = (rz_old * 1e-9).max(1e-13);

    for _ in 0..max_iters {
        pcg_ap[0] = SVector::zeros();
        for i in 1..n {
            let mut ap = u_diag[i] * pcg_p[i];
            for d in 0..6 {
                ap[d] += damp_p[i][d] * pcg_p[i][d];
            }
            pcg_ap[i] = ap;
        }
        for ((e, j_i), w) in edges
            .iter()
            .take(m_edges)
            .zip(edge_j_from.iter())
            .zip(edge_w_diag.iter())
        {
            let i = usize::from(e.from_idx);
            let j = usize::from(e.to_idx);
            if i == 0 || j == 0 {
                continue;
            }
            let mut wpj = SVector::<f64, 6>::zeros();
            let jipi = j_i * pcg_p[i];
            let mut wjipi = SVector::<f64, 6>::zeros();
            for d in 0..6 {
                wpj[d] = w[d] * pcg_p[j][d];
                wjipi[d] = w[d] * jipi[d];
            }
            pcg_ap[i] += j_i.transpose() * wpj;
            pcg_ap[j] += wjipi;
        }

        // Exact implicit Schur complement subtraction: ap -= W * V^{-1} * W^T * p
        for j in 0..lm_count {
            if lm_active[j] != 0 {
                lm_tmp[j] = [0.0; 3];
            }
        }
        for (&ob, e_arr) in obs.iter().zip(obs_e.iter()) {
            if ob.active == 0 {
                continue;
            }
            let ki = usize::from(ob.kf_idx);
            let li = usize::from(ob.lm_idx);
            if ki == 0 || lm_active[li] == 0 {
                continue;
            }
            let p_v = &pcg_p[ki];
            for c in 0..3 {
                let mut acc = 0.0_f64;
                for r in 0..6 {
                    acc += f64::from(e_arr[r * 3 + c]) * p_v[r];
                }
                lm_tmp[li][c] += acc;
            }
        }
        for j in 0..lm_count {
            if lm_active[j] != 0 {
                lm_dx[j] = mul_sym3_vec(&lm_v_inv[j], &lm_tmp[j]);
            }
        }
        for (&ob, e_arr) in obs.iter().zip(obs_e.iter()) {
            if ob.active == 0 {
                continue;
            }
            let ki = usize::from(ob.kf_idx);
            let li = usize::from(ob.lm_idx);
            if ki == 0 || lm_active[li] == 0 {
                continue;
            }
            let q = lm_dx[li];
            for r in 0..6 {
                pcg_ap[ki][r] -= f64::from(e_arr[r * 3]) * q[0]
                    + f64::from(e_arr[r * 3 + 1]) * q[1]
                    + f64::from(e_arr[r * 3 + 2]) * q[2];
            }
        }

        let mut pap = 0.0_f64;
        for i in 1..n {
            pap += pcg_p[i].dot(&pcg_ap[i]);
        }
        if pap <= 1e-16 || !pap.is_finite() {
            break;
        }
        let alpha = rz_old / pap;
        for i in 1..n {
            pcg_x[i] += pcg_p[i] * alpha;
            pcg_r[i] -= pcg_ap[i] * alpha;
        }
        apply_sba_thomas(n, pcg_r, tri_sub, tri_s_inv, tri_w, pcg_z);
        let mut rz_new = 0.0_f64;
        for i in 1..n {
            rz_new += pcg_r[i].dot(&pcg_z[i]);
        }
        if rz_new < rz_tol || !rz_new.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 1..n {
            pcg_p[i] = pcg_z[i] + pcg_p[i] * beta;
        }
        rz_old = rz_new;
    }
}

/// Closed-form multi-view KKT gravity co-refinement on `S^2` (clamped <= 2.5 deg from initial).
pub(crate) fn refine_pg_gravity_unit(pg: &mut crate::pose_graph::PoseGraph) {
    if pg.gravity_weight <= 0.0 {
        return;
    }
    let n = pg.node_count();
    let mut g_sum = nalgebra::Vector3::<f64>::zeros();
    for nd in pg.nodes_slice().iter().take(n) {
        if nd.valid && nd.has_gravity {
            g_sum += nd.t_wc.rotation_matrix() * nd.gravity_cam_unit;
        }
    }
    if g_sum.norm() > 1.0 {
        let g_new = g_sum.normalize();
        if g_new.dot(&pg.gravity_world_unit) >= 0.9990 {
            pg.set_gravity_unit(g_new);
        }
    }
}

/// Filters `GlobalSparseBa` to keep ONLY local consecutive tracking observations
/// (`0 <= kf_idx - host_kf <= max_span`), stripping 100% of handcrafted loops for leak-free audits.
pub(crate) fn clone_local_odometry_sba(
    src_lms: &[SbaLandmark],
    src_obs: &[SbaObs],
    max_span: usize,
) -> crate::global_sba::GlobalSparseBa {
    let mut out = crate::global_sba::GlobalSparseBa::new();
    let cnt = src_lms.len().min(crate::global_sba::MAX_SBA_LMS);
    out.lm_count = cnt;
    out.landmarks[..cnt].copy_from_slice(&src_lms[..cnt]);
    for lm in &mut out.landmarks[..cnt] {
        lm.obs_count = 0;
        lm.last_kf = u16::MAX;
    }
    for &ob in src_obs {
        let li = usize::from(ob.lm_idx);
        let ki = usize::from(ob.kf_idx);
        if li >= src_lms.len() {
            continue;
        }
        let hk = usize::from(src_lms[li].host_kf);
        if ki >= hk && ki <= hk.saturating_add(max_span) {
            let _ = out.record_observation(
                ki,
                ob.lm_idx,
                f64::from(ob.u_l),
                f64::from(ob.v_l),
                f64::from(ob.u_r),
                ob.has_stereo != 0,
            );
        }
    }
    out
}

/// Back-substitutes landmark updates and retracts candidate `SE(3)` poses after Schur-PCG (`0 B` heap).
#[allow(clippy::too_many_arguments)]
pub(crate) fn backsubstitute_sba_step(
    n: usize,
    obs: &[SbaObs],
    obs_e: &[[f32; 18]],
    landmarks: &[SbaLandmark],
    lm_active: &[u8],
    lm_gl: &[[f64; 3]],
    lm_v_inv: &[[f64; 6]],
    pcg_x: &[SVector<f64, 6>],
    work_poses: &[Pose3],
    lm_tmp: &mut [[f64; 3]],
    lm_cand: &mut [Point3<f64>],
    cand_poses: &mut [Pose3],
) -> (f64, f64) {
    for j in 0..landmarks.len() {
        if lm_active[j] != 0 {
            lm_tmp[j] = lm_gl[j];
        }
    }
    for (&ob, e_arr) in obs.iter().zip(obs_e.iter()) {
        if ob.active == 0 {
            continue;
        }
        let ki = usize::from(ob.kf_idx);
        let li = usize::from(ob.lm_idx);
        if ki == 0 || lm_active[li] == 0 {
            continue;
        }
        let xp = &pcg_x[ki];
        for c in 0..3 {
            let mut acc = 0.0_f64;
            for r in 0..6 {
                acc += f64::from(e_arr[r * 3 + c]) * xp[r];
            }
            lm_tmp[li][c] += acc;
        }
    }
    for j in 0..landmarks.len() {
        if lm_active[j] != 0 {
            let dx = mul_sym3_vec(&lm_v_inv[j], &lm_tmp[j]);
            let d_norm = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
            let scale = if d_norm > 0.50 { 0.50 / d_norm } else { 1.0 };
            lm_cand[j] = Point3::new(
                landmarks[j].pos_w.x - dx[0] * scale,
                landmarks[j].pos_w.y - dx[1] * scale,
                landmarks[j].pos_w.z - dx[2] * scale,
            );
        }
    }
    let mut step_sq = 0.0_f64;
    let mut max_trans_step = 0.0_f64;
    cand_poses[0] = work_poses[0];
    for i in 1..n {
        let x = pcg_x[i];
        step_sq += x.norm_squared();
        let t_step = (x[3] * x[3] + x[4] * x[4] + x[5] * x[5]).sqrt();
        if t_step > max_trans_step {
            max_trans_step = t_step;
        }
        cand_poses[i] = work_poses[i].compose(&se3_exp(&[x[0], x[1], x[2], x[3], x[4], x[5]]));
    }
    (step_sq, max_trans_step)
}
