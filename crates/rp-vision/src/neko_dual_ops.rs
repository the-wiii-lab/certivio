use nalgebra::Matrix3;

use crate::pose_graph::PoseGraph;
use crate::submap_icp_ops::gravity_leveled_rotation;

pub(crate) const MAX_LANCZOS_K: usize = 24;

#[inline]
pub(crate) fn c_add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
pub(crate) fn c_sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(crate) fn c_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
pub(crate) fn c_conj(a: [f64; 2]) -> [f64; 2] {
    [a[0], -a[1]]
}

#[inline]
pub(crate) fn c_scale(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

#[inline]
pub(crate) fn c_norm_sq(a: [f64; 2]) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

#[inline]
pub(crate) fn c_imag_conj_mul(u: [f64; 2], g: [f64; 2]) -> f64 {
    u[0] * g[1] - u[1] * g[0]
}

pub(crate) fn inner_c(a: &[[f64; 2]], b: &[[f64; 2]]) -> [f64; 2] {
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for i in 0..a.len() {
        re += a[i][0] * b[i][0] + a[i][1] * b[i][1];
        im += a[i][0] * b[i][1] - a[i][1] * b[i][0];
    }
    [re, im]
}

pub(crate) fn inner_re(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let mut re = 0.0_f64;
    for i in 0..a.len() {
        re += a[i][0] * b[i][0] + a[i][1] * b[i][1];
    }
    re
}

pub(crate) fn vec_norm(a: &[[f64; 2]]) -> f64 {
    let mut s = 0.0_f64;
    for x in a {
        s += c_norm_sq(*x);
    }
    s.sqrt()
}

pub(crate) fn scale_vec(a: &mut [[f64; 2]], s: f64) {
    for x in a {
        x[0] *= s;
        x[1] *= s;
    }
}

pub(crate) fn project_orth_u(u: &[[f64; 2]], v: &mut [[f64; 2]]) {
    let inv_n = 1.0 / (u.len().max(1) as f64);
    let dot = c_scale(inner_c(u, v), inv_n);
    for i in 0..u.len() {
        let p = c_mul(dot, u[i]);
        v[i] = c_sub(v[i], p);
    }
}

/// Builds exact scalar tridiagonal Thomas factorization for translation Laplacian `L_tau` (`p_0 = 0`).
pub(crate) fn build_l_tau_thomas(
    n: usize,
    e_from: &[u16],
    e_to: &[u16],
    e_tau: &[f64],
    tau_diag: &mut [f64],
    tau_sub: &mut [f64],
    tau_s_inv: &mut [f64],
) {
    tau_diag[..n].fill(0.0);
    tau_sub[..n].fill(0.0);
    tau_s_inv[..n].fill(0.0);
    for e in 0..e_tau.len() {
        let i = usize::from(e_from[e]);
        let j = usize::from(e_to[e]);
        let t = e_tau[e];
        if j == i + 1 {
            tau_diag[i] += t;
            tau_diag[j] += t;
            if i > 0 {
                tau_sub[j] -= t;
            }
        } else if i == j + 1 {
            tau_diag[i] += t;
            tau_diag[j] += t;
            if j > 0 {
                tau_sub[i] -= t;
            }
        }
    }
    for i in 1..n {
        let d = tau_diag[i] + 1e-7;
        let s = if i == 1 {
            d
        } else {
            let l = tau_sub[i];
            d - l * l * tau_s_inv[i - 1]
        };
        if s > 1e-12 {
            tau_s_inv[i] = 1.0 / s;
        } else {
            tau_sub[i] = 0.0;
            tau_s_inv[i] = 1.0 / d.max(1e-12);
        }
    }
}

pub(crate) fn apply_l_tau_thomas(
    n: usize,
    tau_sub: &[f64],
    tau_s_inv: &[f64],
    r_in: &[[f64; 2]],
    w_buf: &mut [[f64; 2]],
    z_out: &mut [[f64; 2]],
) {
    w_buf[0] = [0.0, 0.0];
    z_out[0] = [0.0, 0.0];
    for i in 1..n {
        let r = r_in[i];
        let y = if i == 1 {
            r
        } else {
            let l = tau_sub[i];
            let pw = w_buf[i - 1];
            [r[0] - l * pw[0], r[1] - l * pw[1]]
        };
        let inv = tau_s_inv[i];
        w_buf[i] = [y[0] * inv, y[1] * inv];
    }
    let mut i = n.saturating_sub(1);
    while i >= 1 {
        let w = w_buf[i];
        z_out[i] = if i + 1 == n {
            w
        } else {
            let l_next = tau_sub[i + 1];
            let inv = tau_s_inv[i];
            let zn = z_out[i + 1];
            [w[0] - inv * l_next * zn[0], w[1] - inv * l_next * zn[1]]
        };
        i -= 1;
    }
}

/// Exact cyclic Jacobi eigensolver for a tiny `k x k` (`k <= 24`) symmetric tridiagonal matrix.
pub(crate) fn jacobi_tridiag_extreme(
    alpha: &[f64],
    beta: &[f64],
    pick_max: bool,
) -> (f64, [f64; MAX_LANCZOS_K]) {
    let k = alpha.len();
    let mut a = [[0.0_f64; MAX_LANCZOS_K]; MAX_LANCZOS_K];
    let mut v = [[0.0_f64; MAX_LANCZOS_K]; MAX_LANCZOS_K];
    for i in 0..k {
        a[i][i] = alpha[i];
        v[i][i] = 1.0;
        if i + 1 < k {
            a[i][i + 1] = beta[i];
            a[i + 1][i] = beta[i];
        }
    }
    for _ in 0..16 {
        let mut max_off = 0.0_f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p][q];
                max_off = max_off.max(apq.abs());
                if apq.abs() < 1e-14 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p][p];
                let aqq = a[q][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..k {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
    }
    let mut best_idx = 0_usize;
    let mut best_val = a[0][0];
    for (i, row) in a.iter().enumerate().take(k).skip(1) {
        if (pick_max && row[i] > best_val) || (!pick_max && row[i] < best_val) {
            best_val = row[i];
            best_idx = i;
        }
    }
    let mut vec = [0.0_f64; MAX_LANCZOS_K];
    for r in 0..k {
        vec[r] = v[r][best_idx];
    }
    (best_val, vec)
}

/// Solves `L_tau * lt_x = lt_rhs` (`p_0 = 0`) for complex vectors via scalar Thomas-PCG.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_l_tau_pcg(
    n: usize,
    e_from: &[u16],
    e_to: &[u16],
    e_tau: &[f64],
    tau_sub: &[f64],
    tau_s_inv: &[f64],
    lt_rhs: &[[f64; 2]],
    tau_w: &mut [[f64; 2]],
    lt_x: &mut [[f64; 2]],
    lt_r: &mut [[f64; 2]],
    lt_z: &mut [[f64; 2]],
    lt_p: &mut [[f64; 2]],
    lt_ap: &mut [[f64; 2]],
) {
    for i in 0..n {
        lt_x[i] = [0.0, 0.0];
        lt_r[i] = if i == 0 { [0.0, 0.0] } else { lt_rhs[i] };
    }
    apply_l_tau_thomas(n, tau_sub, tau_s_inv, lt_r, tau_w, lt_z);
    let mut rz_old = 0.0_f64;
    lt_p[0] = [0.0, 0.0];
    for i in 1..n {
        lt_p[i] = lt_z[i];
        rz_old += lt_r[i][0] * lt_z[i][0] + lt_r[i][1] * lt_z[i][1];
    }
    if rz_old < 1e-24 {
        return;
    }
    let tol = (rz_old * 1e-18).max(1e-24);
    for _ in 0..256 {
        for ap in lt_ap.iter_mut().take(n) {
            *ap = [0.0, 0.0];
        }
        for e in 0..e_tau.len() {
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            let t = e_tau[e];
            let dr = t * (lt_p[i][0] - lt_p[j][0]);
            let di = t * (lt_p[i][1] - lt_p[j][1]);
            if i > 0 {
                lt_ap[i][0] += dr;
                lt_ap[i][1] += di;
            }
            if j > 0 {
                lt_ap[j][0] -= dr;
                lt_ap[j][1] -= di;
            }
        }
        let mut pap = 0.0_f64;
        for i in 1..n {
            pap += lt_p[i][0] * lt_ap[i][0] + lt_p[i][1] * lt_ap[i][1];
        }
        if pap <= 1e-28 || !pap.is_finite() {
            break;
        }
        let alpha = rz_old / pap;
        for i in 1..n {
            lt_x[i][0] += alpha * lt_p[i][0];
            lt_x[i][1] += alpha * lt_p[i][1];
            lt_r[i][0] -= alpha * lt_ap[i][0];
            lt_r[i][1] -= alpha * lt_ap[i][1];
        }
        apply_l_tau_thomas(n, tau_sub, tau_s_inv, lt_r, tau_w, lt_z);
        let mut rz_new = 0.0_f64;
        for i in 1..n {
            rz_new += lt_r[i][0] * lt_z[i][0] + lt_r[i][1] * lt_z[i][1];
        }
        if rz_new < tol || !rz_new.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 1..n {
            lt_p[i][0] = lt_z[i][0] + beta * lt_p[i][0];
            lt_p[i][1] = lt_z[i][1] + beta * lt_p[i][1];
        }
        rz_old = rz_new;
    }
}

/// Evaluates `grad_u = Q * v = (L_kappa + D_tau) * v - B^H * (L_tau^+ * B * v)` and returns `v^H Q v`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_q_operator(
    n: usize,
    v: &[[f64; 2]],
    e_from: &[u16],
    e_to: &[u16],
    e_u: &[[f64; 2]],
    e_dp: &[[f64; 2]],
    e_kappa: &[f64],
    e_tau: &[f64],
    tau_sub: &[f64],
    tau_s_inv: &[f64],
    lt_rhs: &mut [[f64; 2]],
    tau_w: &mut [[f64; 2]],
    lt_x: &mut [[f64; 2]],
    lt_r: &mut [[f64; 2]],
    lt_z: &mut [[f64; 2]],
    lt_p: &mut [[f64; 2]],
    lt_ap: &mut [[f64; 2]],
    grad_u: &mut [[f64; 2]],
) -> f64 {
    for x in &mut lt_rhs[..n] {
        *x = [0.0, 0.0];
    }
    for e in 0..e_tau.len() {
        let i = usize::from(e_from[e]);
        let j = usize::from(e_to[e]);
        let dvi = c_scale(c_mul(e_dp[e], v[i]), e_tau[e]);
        if i > 0 {
            lt_rhs[i] = c_add(lt_rhs[i], dvi);
        }
        if j > 0 {
            lt_rhs[j] = c_sub(lt_rhs[j], dvi);
        }
    }
    solve_l_tau_pcg(
        n, e_from, e_to, e_tau, tau_sub, tau_s_inv, lt_rhs, tau_w, lt_x, lt_r, lt_z, lt_p, lt_ap,
    );
    for g in &mut grad_u[..n] {
        *g = [0.0, 0.0];
    }
    for e in 0..e_tau.len() {
        let i = usize::from(e_from[e]);
        let j = usize::from(e_to[e]);
        let k = e_kappa[e];
        let t = e_tau[e];
        let vi = v[i];
        let vj = v[j];
        let uij = e_u[e];
        let dp = e_dp[e];
        grad_u[i] = c_add(grad_u[i], c_scale(c_sub(vi, c_mul(c_conj(uij), vj)), k));
        grad_u[j] = c_add(grad_u[j], c_scale(c_sub(vj, c_mul(uij, vi)), k));
        let dp2 = t * c_norm_sq(dp);
        grad_u[i][0] += dp2 * vi[0];
        grad_u[i][1] += dp2 * vi[1];
        let bh_w = c_scale(c_mul(c_conj(dp), c_sub(lt_x[i], lt_x[j])), t);
        grad_u[i] = c_sub(grad_u[i], bh_w);
    }
    let mut qval = 0.0_f64;
    for i in 0..n {
        qval += v[i][0] * grad_u[i][0] + v[i][1] * grad_u[i][1];
    }
    qval
}

/// Builds 1D real tridiagonal Laplacian Thomas factorization of `L_kappa` (`z_0 = 0` yaw gauge)
/// to precondition Riemannian CG on long 1,600+ KF corridors (`O(N^2) -> O(1)` condition number).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_kappa_thomas_real(
    n: usize,
    mu: f64,
    e_from: &[u16],
    e_to: &[u16],
    e_kappa: &[f64],
    diag: &mut [f64],
    sub: &mut [f64],
    s_inv: &mut [f64],
) {
    diag[..n].fill(mu.max(1e-4));
    sub[..n].fill(0.0);
    s_inv[..n].fill(0.0);
    for e in 0..e_kappa.len() {
        let i = usize::from(e_from[e]);
        let j = usize::from(e_to[e]);
        let k = e_kappa[e];
        if j == i + 1 {
            diag[i] += k;
            diag[j] += k;
            if i > 0 {
                sub[j] -= k;
            }
        } else if i == j + 1 {
            diag[i] += k;
            diag[j] += k;
            if j > 0 {
                sub[i] -= k;
            }
        }
    }
    for i in 1..n {
        let d = diag[i];
        let s = if i == 1 {
            d
        } else {
            let l = sub[i];
            d - l * l * s_inv[i - 1]
        };
        if s > 1e-10 {
            s_inv[i] = 1.0 / s;
        } else {
            sub[i] = 0.0;
            s_inv[i] = 1.0 / d.max(1e-10);
        }
    }
}

pub(crate) fn apply_kappa_thomas_real(
    n: usize,
    sub: &[f64],
    s_inv: &[f64],
    g_in: &[f64],
    w_buf: &mut [f64],
    z_out: &mut [f64],
) {
    w_buf[0] = 0.0;
    z_out[0] = 0.0;
    for i in 1..n {
        let y = if i == 1 {
            g_in[1]
        } else {
            g_in[i] - sub[i] * w_buf[i - 1]
        };
        w_buf[i] = y * s_inv[i];
    }
    let mut i = n.saturating_sub(1);
    while i >= 1 {
        z_out[i] = if i + 1 == n {
            w_buf[i]
        } else {
            w_buf[i] - s_inv[i] * sub[i + 1] * z_out[i + 1]
        };
        i -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_pose_graph_with_covis_4dof(
    pg: &PoseGraph,
    covis: &[crate::cert_viba::CovisSchurEdge],
    r_tilts: &mut [Matrix3<f64>],
    u_hat: &mut [[f64; 2]],
    e_from: &mut [u16],
    e_to: &mut [u16],
    e_u: &mut [[f64; 2]],
    e_dp: &mut [[f64; 2]],
    e_kappa: &mut [f64],
    e_tau: &mut [f64],
) -> (usize, f64) {
    let nodes = pg.nodes_slice();
    let edges = pg.edges_slice();
    let weights = pg.edge_weights_slice();
    let n = nodes.len();
    let m = edges.len();
    let c_n = covis.len().min(e_from.len().saturating_sub(m));
    let r_level = gravity_leveled_rotation(pg.gravity_world_unit);

    for i in 0..n {
        let r_i = nodes[i].t_wc.rotation_matrix();
        let g_c = if nodes[i].has_gravity {
            nodes[i].gravity_cam_unit
        } else {
            r_i.transpose() * pg.gravity_world_unit
        };
        let r_tilt = gravity_leveled_rotation(g_c);
        r_tilts[i] = r_tilt;
        let r_yaw = (r_level * r_i) * r_tilt.transpose();
        let c = r_yaw[(0, 0)] + r_yaw[(1, 1)];
        let s = r_yaw[(1, 0)] - r_yaw[(0, 1)];
        let norm = c.hypot(s);
        u_hat[i] = if norm > 1e-12 {
            [c / norm, s / norm]
        } else {
            [1.0, 0.0]
        };
    }

    let mut max_w = 1.0_f64;
    for e_idx in 0..m {
        let e = edges[e_idx];
        let (wr, wt) = if e.rot_weight <= 0.0 && e.trans_weight <= 0.0 {
            (0.0, 0.0)
        } else if e_idx < weights.len() && weights[e_idx][0] > 0.0 {
            (weights[e_idx][0], weights[e_idx][3])
        } else {
            (e.rot_weight, e.trans_weight)
        };
        max_w = max_w.max(wr).max(wt);
    }
    for ce in &covis[..c_n] {
        max_w = max_w.max(ce.rot_weight).max(ce.trans_weight);
    }
    let inv_w = 1.0 / max_w;
    for e_idx in 0..m {
        let e = edges[e_idx];
        let i = usize::from(e.from_idx);
        let j = usize::from(e.to_idx);
        let (wr, wt) = if e.rot_weight <= 0.0 && e.trans_weight <= 0.0 {
            (0.0, 0.0)
        } else if e_idx < weights.len() && weights[e_idx][0] > 0.0 {
            (weights[e_idx][0], weights[e_idx][3])
        } else {
            (e.rot_weight, e.trans_weight)
        };
        let r_rel = r_tilts[i] * e.t_from_to.rotation_matrix() * r_tilts[j].transpose();
        let c = r_rel[(0, 0)] + r_rel[(1, 1)];
        let s = r_rel[(1, 0)] - r_rel[(0, 1)];
        let norm = c.hypot(s);
        let u_ij = if norm > 1e-12 {
            [c / norm, s / norm]
        } else {
            [1.0, 0.0]
        };
        let d_ij = r_tilts[i] * e.t_from_to.translation();
        e_from[e_idx] = e.from_idx;
        e_to[e_idx] = e.to_idx;
        e_u[e_idx] = u_ij;
        e_dp[e_idx] = [d_ij.x, d_ij.y];
        e_kappa[e_idx] = wr * inv_w;
        e_tau[e_idx] = wt * inv_w;
    }
    let mut out_m = m;
    for ce in &covis[..c_n] {
        let i = usize::from(ce.from_idx);
        let j = usize::from(ce.to_idx);
        if i >= n || j >= n || i == j {
            continue;
        }
        let t_rel = nodes[i].t_wc.relative_to(&nodes[j].t_wc);
        let r_rel = r_tilts[i] * t_rel.rotation_matrix() * r_tilts[j].transpose();
        let c = r_rel[(0, 0)] + r_rel[(1, 1)];
        let s = r_rel[(1, 0)] - r_rel[(0, 1)];
        let norm = c.hypot(s);
        let u_ij = if norm > 1e-12 {
            [c / norm, s / norm]
        } else {
            [1.0, 0.0]
        };
        let d_ij = r_tilts[i] * t_rel.translation();
        e_from[out_m] = ce.from_idx;
        e_to[out_m] = ce.to_idx;
        e_u[out_m] = u_ij;
        e_dp[out_m] = [d_ij.x, d_ij.y];
        e_kappa[out_m] = ce.rot_weight * inv_w;
        e_tau[out_m] = ce.trans_weight * inv_w;
        out_m += 1;
    }
    (out_m, max_w)
}
