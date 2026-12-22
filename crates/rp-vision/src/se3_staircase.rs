use nalgebra::{Matrix3, Matrix4, SMatrix, Vector3, Vector4};

use crate::pose_graph::MAX_PG_NODES;

/// Exact `Stiefel(3, 4)` polar retraction: `X -> (X X^T)^{-1/2} X` so `X X^T = I_3` (`0 B` heap).
#[inline]
pub(crate) fn retract_stiefel_3x4(x: SMatrix<f64, 3, 4>) -> SMatrix<f64, 3, 4> {
    let g = x * x.transpose();
    let g_sym = 0.5 * (g + g.transpose());
    let eig = g_sym.symmetric_eigen();
    let mut inv_sqrt = Matrix3::<f64>::zeros();
    for k in 0..3 {
        let v = eig.eigenvalues[k].max(1e-12);
        let u = eig.eigenvectors.column(k);
        inv_sqrt += (u * u.transpose()) / v.sqrt();
    }
    inv_sqrt * x
}

/// Exact nearest `SO(3)` projection via 3x3 SVD (`det(R) = +1`, `0 B` heap).
#[inline]
pub(crate) fn project_so3(m: Matrix3<f64>) -> Matrix3<f64> {
    let svd = m.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Matrix3::identity();
    };
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        let mut d = Matrix3::identity();
        d[(2, 2)] = -1.0;
        r = u * d * v_t;
    }
    r
}

/// Pre-allocated Rank-4 Riemannian Staircase workspace (`Stiefel(3, 4)^n`, `0 B` runtime heap).
///
/// Escapes genuine second-order spurious local minima on `SO(3)^n` (such as 2*pi twisted 3D rings
/// where EVERY rank-3 Hessian eigenvalue is >= 0!) by lifting along the exact sparse `L D L^T`
/// negative-curvature witness `L^T v = e_k` into the 4th spatial dimension, descending on
/// `Stiefel(3, 4)^n`, and rounding back to `SO(3)^n` via exact SE-Sync 4x4 spectral rounding.
#[derive(Debug, Clone)]
pub(crate) struct Se3StaircaseScratch {
    x: Vec<SMatrix<f64, 3, 4>>,
    x_try: Vec<SMatrix<f64, 3, 4>>,
    grad: Vec<SMatrix<f64, 3, 4>>,
    t4: Vec<Vector4<f64>>,
    rhs4: Vec<Vector4<f64>>,
    r4: Vec<Vector4<f64>>,
    z4: Vec<Vector4<f64>>,
    p4: Vec<Vector4<f64>>,
    ap4: Vec<Vector4<f64>>,
    w4: Vec<Vector4<f64>>,
}

impl Se3StaircaseScratch {
    #[must_use]
    pub(crate) fn static_arena_bytes(&self) -> usize {
        (self.x.capacity() + self.x_try.capacity() + self.grad.capacity())
            * size_of::<SMatrix<f64, 3, 4>>()
            + (self.t4.capacity()
                + self.rhs4.capacity()
                + self.r4.capacity()
                + self.z4.capacity()
                + self.p4.capacity()
                + self.ap4.capacity()
                + self.w4.capacity())
                * size_of::<Vector4<f64>>()
    }

    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            x: vec![SMatrix::zeros(); MAX_PG_NODES],
            x_try: vec![SMatrix::zeros(); MAX_PG_NODES],
            grad: vec![SMatrix::zeros(); MAX_PG_NODES],
            t4: vec![Vector4::zeros(); MAX_PG_NODES],
            rhs4: vec![Vector4::zeros(); MAX_PG_NODES],
            r4: vec![Vector4::zeros(); MAX_PG_NODES],
            z4: vec![Vector4::zeros(); MAX_PG_NODES],
            p4: vec![Vector4::zeros(); MAX_PG_NODES],
            ap4: vec![Vector4::zeros(); MAX_PG_NODES],
            w4: vec![Vector4::zeros(); MAX_PG_NODES],
        }
    }

    fn apply_tau_thomas4(&mut self, n: usize, tau_sub: &[f64], tau_s_inv: &[f64]) {
        self.w4[0] = Vector4::zeros();
        for i in 1..n {
            let mut rhs = self.r4[i];
            if i > 1 {
                rhs -= self.w4[i - 1] * (tau_sub[i] * tau_s_inv[i - 1]);
            }
            self.w4[i] = rhs;
        }
        self.z4[0] = Vector4::zeros();
        self.z4[n - 1] = self.w4[n - 1] * tau_s_inv[n - 1];
        for i in (1..(n - 1)).rev() {
            let v = self.w4[i] - self.z4[i + 1] * tau_sub[i + 1];
            self.z4[i] = v * tau_s_inv[i];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_t4(
        &mut self,
        n: usize,
        m: usize,
        use_try: bool,
        e_from: &[u16],
        e_to: &[u16],
        e_trans: &[Vector3<f64>],
        e_tau: &[f64],
        tau_sub: &[f64],
        tau_s_inv: &[f64],
    ) {
        let xs = if use_try { &self.x_try } else { &self.x };
        for i in 0..n {
            self.rhs4[i] = Vector4::zeros();
        }
        for e in 0..m {
            let t = e_tau[e];
            if t <= 0.0 {
                continue;
            }
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            let xt = (xs[i].transpose() * e_trans[e]) * t;
            self.rhs4[i] -= xt;
            self.rhs4[j] += xt;
        }
        self.t4[0] = Vector4::zeros();
        self.r4[0] = Vector4::zeros();
        for i in 1..n {
            self.t4[i] = Vector4::zeros();
            self.r4[i] = self.rhs4[i];
        }
        self.apply_tau_thomas4(n, tau_sub, tau_s_inv);
        let mut rz_old = 0.0_f64;
        self.p4[0] = Vector4::zeros();
        for i in 1..n {
            self.p4[i] = self.z4[i];
            rz_old += self.r4[i].dot(&self.z4[i]);
        }
        if rz_old <= 1e-26 || !rz_old.is_finite() {
            return;
        }
        let tol = (rz_old * 1e-18).max(1e-26);
        for _ in 0..64 {
            for i in 0..n {
                self.ap4[i] = Vector4::zeros();
            }
            for e in 0..m {
                let t = e_tau[e];
                if t <= 0.0 {
                    continue;
                }
                let i = usize::from(e_from[e]);
                let j = usize::from(e_to[e]);
                let diff = (self.p4[i] - self.p4[j]) * t;
                if i > 0 {
                    self.ap4[i] += diff;
                }
                if j > 0 {
                    self.ap4[j] -= diff;
                }
            }
            let mut pap = 0.0_f64;
            for i in 1..n {
                pap += self.p4[i].dot(&self.ap4[i]);
            }
            if pap <= 1e-28 || !pap.is_finite() {
                break;
            }
            let alpha = rz_old / pap;
            for i in 1..n {
                self.t4[i] += self.p4[i] * alpha;
                self.r4[i] -= self.ap4[i] * alpha;
            }
            self.apply_tau_thomas4(n, tau_sub, tau_s_inv);
            let mut rz_new = 0.0_f64;
            for i in 1..n {
                rz_new += self.r4[i].dot(&self.z4[i]);
            }
            if rz_new <= tol || !rz_new.is_finite() {
                break;
            }
            let beta = rz_new / rz_old;
            for i in 1..n {
                self.p4[i] = self.z4[i] + self.p4[i] * beta;
            }
            rz_old = rz_new;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_rank4(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        use_try: bool,
        e_from: &[u16],
        e_to: &[u16],
        e_rot: &[Matrix3<f64>],
        e_trans: &[Vector3<f64>],
        e_kappa: &[f64],
        e_tau: &[f64],
        g_cam: &[Vector3<f64>],
        g_gamma: &[f64],
        tau_sub: &[f64],
        tau_s_inv: &[f64],
    ) -> (f64, f64) {
        self.solve_t4(
            n, m, use_try, e_from, e_to, e_trans, e_tau, tau_sub, tau_s_inv,
        );
        let xs = if use_try { &self.x_try } else { &self.x };
        for i in 0..n {
            self.grad[i] = SMatrix::zeros();
        }
        let mut cost = 0.0_f64;
        for e in 0..m {
            let i = usize::from(e_from[e]);
            let j = usize::from(e_to[e]);
            let k = e_kappa[e];
            let t = e_tau[e];
            if k > 0.0 {
                let d = xs[j] - e_rot[e].transpose() * xs[i];
                cost += k * d.norm_squared();
                self.grad[i] += (xs[i] - e_rot[e] * xs[j]) * (2.0 * k);
                self.grad[j] += (xs[j] - e_rot[e].transpose() * xs[i]) * (2.0 * k);
            }
            if t > 0.0 {
                let tv = e_trans[e];
                let res = self.t4[j] - self.t4[i] - xs[i].transpose() * tv;
                cost += t * res.norm_squared();
                self.grad[i] -= (tv * res.transpose()) * (2.0 * t);
            }
        }
        if has_gravity {
            let mut g_sum = Vector4::<f64>::zeros();
            for i in 0..n {
                let gam = g_gamma[i];
                if gam > 0.0 {
                    g_sum += (xs[i].transpose() * g_cam[i]) * gam;
                }
            }
            if g_sum.norm() > 1e-12 {
                let yg = g_sum.normalize();
                for i in 0..n {
                    let gam = g_gamma[i];
                    if gam > 0.0 {
                        let res = xs[i].transpose() * g_cam[i] - yg;
                        cost += gam * res.norm_squared();
                        self.grad[i] += (g_cam[i] * res.transpose()) * (2.0 * gam);
                    }
                }
            }
        }
        let mut g_sq = 0.0_f64;
        for (i, xi) in xs.iter().enumerate().take(n) {
            let e_i = self.grad[i];
            let a = e_i * xi.transpose();
            let sym_a = 0.5 * (a + a.transpose());
            let rg = e_i - sym_a * xi;
            self.grad[i] = rg;
            g_sq += rg.norm_squared();
        }
        (cost, g_sq)
    }

    /// Executes one full Rank-4 Riemannian Staircase lift + descent + SE-Sync SVD rounding back
    /// to `SO(3)^n` (`0 B` runtime heap). Returns `true` if strictly lower 6-DoF cost found.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lift_descend_and_round(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        cur_cost: f64,
        r_hat: &mut [Matrix3<f64>],
        esc_r: &[Vector3<f64>],
        e_from: &[u16],
        e_to: &[u16],
        e_rot: &[Matrix3<f64>],
        e_trans: &[Vector3<f64>],
        e_kappa: &[f64],
        e_tau: &[f64],
        g_cam: &[Vector3<f64>],
        g_gamma: &[f64],
        tau_sub: &[f64],
        tau_s_inv: &[f64],
    ) -> bool {
        let max_v = esc_r[..n]
            .iter()
            .map(nalgebra::Matrix::norm)
            .fold(0.0_f64, f64::max);
        if max_v <= 1e-14 || !max_v.is_finite() {
            return false;
        }
        // 1. Lift Y_i = R_i^T into Stiefel(3, 4) along exact LDL^T negative-curvature witness
        let scale = 0.35 / max_v;
        for i in 0..n {
            let yi = r_hat[i].transpose();
            let vi = esc_r[i] * scale;
            let mut raw = SMatrix::<f64, 3, 4>::zeros();
            raw.fixed_view_mut::<3, 3>(0, 0).copy_from(&yi);
            raw.set_column(3, &vi);
            self.x[i] = retract_stiefel_3x4(raw);
        }

        // 2. Riemannian gradient descent on Stiefel(3, 4)^n with Armijo backtracking
        let (mut cost, mut g_sq) = self.eval_rank4(
            n,
            m,
            has_gravity,
            false,
            e_from,
            e_to,
            e_rot,
            e_trans,
            e_kappa,
            e_tau,
            g_cam,
            g_gamma,
            tau_sub,
            tau_s_inv,
        );
        let mut step = 0.25_f64;
        for _ in 0..90 {
            if g_sq <= 1e-12 {
                break;
            }
            let g_max = self.grad[..n]
                .iter()
                .map(nalgebra::Matrix::norm)
                .fold(0.0_f64, f64::max);
            let mut alpha = (step).min(0.6 / g_max.max(1e-6));
            let mut ok = false;
            for _ in 0..10 {
                for i in 0..n {
                    self.x_try[i] = retract_stiefel_3x4(self.x[i] - self.grad[i] * alpha);
                }
                let (c_try, g_try) = self.eval_rank4(
                    n,
                    m,
                    has_gravity,
                    true,
                    e_from,
                    e_to,
                    e_rot,
                    e_trans,
                    e_kappa,
                    e_tau,
                    g_cam,
                    g_gamma,
                    tau_sub,
                    tau_s_inv,
                );
                if c_try <= cost - 1e-4 * alpha * g_sq {
                    self.x[..n].copy_from_slice(&self.x_try[..n]);
                    cost = c_try;
                    g_sq = g_try;
                    step = (alpha * 1.4).min(1.5);
                    ok = true;
                    break;
                }
                alpha *= 0.4;
            }
            if !ok {
                break;
            }
        }
        if cost >= cur_cost - 1e-6 {
            return false;
        }

        // 3. Exact SE-Sync spectral rounding: Stiefel(3, 4)^n -> SO(3)^n
        let mut scatter = Matrix4::<f64>::zeros();
        for i in 0..n {
            scatter += self.x[i].transpose() * self.x[i];
        }
        let eig = (0.5 * (scatter + scatter.transpose())).symmetric_eigen();
        let mut order = [0_usize, 1, 2, 3];
        order.sort_by(|&a, &b| {
            eig.eigenvalues[b]
                .partial_cmp(&eig.eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut u3 = SMatrix::<f64, 4, 3>::zeros();
        for (c, &ord) in order.iter().enumerate().take(3) {
            u3.set_column(c, &eig.eigenvectors.column(ord));
        }
        // Align global gauge so R_0 matches original R_0
        let r0_orig = r_hat[0];
        let mut r_tmp = [Matrix3::<f64>::identity(); 1];
        r_tmp[0] = project_so3((self.x[0] * u3).transpose());
        let g_align = r0_orig * r_tmp[0].transpose();
        for (i, r_out) in r_hat.iter_mut().enumerate().take(n) {
            let ri = project_so3((self.x[i] * u3).transpose());
            *r_out = g_align * ri;
        }
        true
    }
}

/// Refines a raw `L^T v = e_k` negative-curvature witness into a smooth grounded eigenmode
/// (`v[0] = 0`) via 16 Rayleigh-quotient descent steps and returns its 3D plane-normal axis.
#[allow(clippy::too_many_arguments)]
pub(crate) fn smooth_witness_and_twist_axis(
    n: usize,
    m: usize,
    r_hat: &[Matrix3<f64>],
    lambda: &[Matrix3<f64>],
    e_from: &[u16],
    e_to: &[u16],
    e_rot: &[Matrix3<f64>],
    e_kappa: &[f64],
    esc_r: &mut [Vector3<f64>],
    esc_sv: &mut [Vector3<f64>],
) -> Option<Vector3<f64>> {
    esc_r[0] = Vector3::zeros();
    let mut norm_sq: f64 = esc_r[1..n].iter().map(nalgebra::Matrix::norm_squared).sum();
    if norm_sq <= 1e-24 || !norm_sq.is_finite() {
        return None;
    }
    let inv_n = 1.0 / norm_sq.sqrt();
    for v in &mut esc_r[1..n] {
        *v *= inv_n;
    }
    for _ in 0..16 {
        for i in 0..n {
            esc_sv[i] = -(lambda[i] * esc_r[i]);
        }
        for e in 0..m {
            let k = e_kappa[e];
            if k > 0.0 {
                let i = usize::from(e_from[e]);
                let j = usize::from(e_to[e]);
                let (vi, vj) = (esc_r[i], esc_r[j]);
                esc_sv[i] += (vi - e_rot[e] * vj) * k;
                esc_sv[j] += (vj - e_rot[e].transpose() * vi) * k;
            }
        }
        esc_sv[0] = Vector3::zeros();
        let mut rq = 0.0_f64;
        for i in 1..n {
            rq += esc_r[i].dot(&esc_sv[i]);
        }
        let mut max_g = 0.0_f64;
        for i in 1..n {
            max_g = max_g.max((esc_sv[i] - esc_r[i] * rq).norm());
        }
        if max_g <= 1e-12 {
            break;
        }
        let step = (0.25 / max_g.max(1.0)).min(0.25);
        norm_sq = 0.0;
        for i in 1..n {
            let g = esc_sv[i] - esc_r[i] * rq;
            esc_r[i] -= g * step;
            norm_sq += esc_r[i].norm_squared();
        }
        if norm_sq <= 1e-24 {
            break;
        }
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut esc_r[1..n] {
            *v *= inv;
        }
    }
    let mut cov = Matrix3::<f64>::zeros();
    for i in 1..n {
        let p = r_hat[i] * esc_r[i];
        cov += p * p.transpose();
    }
    let eig = (0.5 * (cov + cov.transpose())).symmetric_eigen();
    let mut min_col = 0_usize;
    if eig.eigenvalues[1] < eig.eigenvalues[min_col] {
        min_col = 1;
    }
    if eig.eigenvalues[2] < eig.eigenvalues[min_col] {
        min_col = 2;
    }
    Some(eig.eigenvectors.column(min_col).into_owned().normalize())
}

/// Builds the $O(n)$ Tridiagonal Thomas LU preconditioners for `L_{tau,red}` and the 2-channel
/// `(yaw, tilt)` world-tangent rotation chain (`0 B` heap).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_se3_thomas_preconds(
    n: usize,
    m: usize,
    has_gravity: bool,
    e_from: &[u16],
    e_to: &[u16],
    e_kappa: &[f64],
    e_tau: &[f64],
    g_gamma: &[f64],
    tau_diag: &mut [f64],
    tau_sub: &mut [f64],
    tau_s_inv: &mut [f64],
    k_diag_yaw: &mut [f64],
    k_diag_tilt: &mut [f64],
    k_sub: &mut [f64],
    k_sinv_yaw: &mut [f64],
    k_sinv_tilt: &mut [f64],
) {
    tau_diag[..n].fill(0.0);
    tau_sub[..n].fill(0.0);
    k_diag_yaw[..n].fill(0.0);
    k_diag_tilt[..n].fill(0.0);
    k_sub[..n].fill(0.0);
    for e in 0..m {
        let i = usize::from(e_from[e]);
        let j = usize::from(e_to[e]);
        let t = e_tau[e];
        let k2 = 2.0 * e_kappa[e];
        tau_diag[i] += t;
        tau_diag[j] += t;
        k_diag_yaw[i] += k2;
        k_diag_yaw[j] += k2;
        k_diag_tilt[i] += k2;
        k_diag_tilt[j] += k2;
        if i + 1 == j {
            tau_sub[j] -= t;
            k_sub[j] -= k2;
        } else if j + 1 == i {
            tau_sub[i] -= t;
            k_sub[i] -= k2;
        }
    }
    if has_gravity {
        for i in 0..n {
            k_diag_tilt[i] += 2.0 * g_gamma[i];
        }
    }
    for i in 1..n {
        let mut d = tau_diag[i].max(1e-9);
        if i > 1 {
            d = (d - tau_sub[i] * tau_sub[i] * tau_s_inv[i - 1]).max(1e-9);
        }
        tau_s_inv[i] = 1.0 / d;
        let mut dy = (k_diag_yaw[i] + 1e-4).max(1e-6);
        let mut dt = (k_diag_tilt[i] + 1e-4).max(1e-6);
        if i > 1 {
            let s2 = k_sub[i] * k_sub[i];
            dy = (dy - s2 * k_sinv_yaw[i - 1]).max(1e-6);
            dt = (dt - s2 * k_sinv_tilt[i - 1]).max(1e-6);
        }
        k_sinv_yaw[i] = 1.0 / dy;
        k_sinv_tilt[i] = 1.0 / dt;
    }
}

pub(crate) fn apply_se3_tau_thomas(
    n: usize,
    lt_r: &[Vector3<f64>],
    tau_sub: &[f64],
    tau_s_inv: &[f64],
    tau_w: &mut [Vector3<f64>],
    lt_z: &mut [Vector3<f64>],
) {
    if n < 2 { return; }
    tau_w[0] = Vector3::zeros();
    for i in 1..n {
        let mut rhs = lt_r[i];
        if i > 1 {
            rhs -= tau_w[i - 1] * (tau_sub[i] * tau_s_inv[i - 1]);
        }
        tau_w[i] = rhs;
    }
    lt_z[0] = Vector3::zeros();
    lt_z[n - 1] = tau_w[n - 1] * tau_s_inv[n - 1];
    for i in (1..(n - 1)).rev() {
        let v = tau_w[i] - lt_z[i + 1] * tau_sub[i + 1];
        lt_z[i] = v * tau_s_inv[i];
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_se3_rot_thomas(
    n: usize,
    gw: Vector3<f64>,
    g_omg: &[Vector3<f64>],
    k_sub: &[f64],
    k_sinv_yaw: &[f64],
    k_sinv_tilt: &[f64],
    k_w_tmp: &mut [Vector3<f64>],
    z_omg: &mut [Vector3<f64>],
) {
    if n < 2 { return; }
    z_omg[0] = Vector3::zeros();
    k_w_tmp[0] = Vector3::zeros();
    for i in 1..n {
        let g = g_omg[i];
        let gy = g.dot(&gw);
        let gt = g - gw * gy;
        if i > 1 {
            let py = k_w_tmp[i - 1].dot(&gw);
            let pt = k_w_tmp[i - 1] - gw * py;
            let ny = gy - py * (k_sub[i] * k_sinv_yaw[i - 1]);
            let nt = gt - pt * (k_sub[i] * k_sinv_tilt[i - 1]);
            k_w_tmp[i] = nt + gw * ny;
        } else {
            k_w_tmp[i] = g;
        }
    }
    let last = n - 1;
    let ly = k_w_tmp[last].dot(&gw);
    let lt = k_w_tmp[last] - gw * ly;
    z_omg[last] = lt * k_sinv_tilt[last] + gw * (ly * k_sinv_yaw[last]);
    for i in (1..last).rev() {
        let wy = k_w_tmp[i].dot(&gw);
        let wt = k_w_tmp[i] - gw * wy;
        let ny = z_omg[i + 1].dot(&gw);
        let nt = z_omg[i + 1] - gw * ny;
        let zy = (wy - ny * k_sub[i + 1]) * k_sinv_yaw[i];
        let zt = (wt - nt * k_sub[i + 1]) * k_sinv_tilt[i];
        z_omg[i] = zt + gw * zy;
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn load_synthetic_se3_graph(
    init_rots: &[Matrix3<f64>],
    edges: &[(usize, usize, Matrix3<f64>, Vector3<f64>, f64, f64)],
    gravity: Option<(Vector3<f64>, &[(Vector3<f64>, f64)])>,
    r_hat: &mut [Matrix3<f64>],
    g_cam: &mut [Vector3<f64>],
    g_gamma: &mut [f64],
    y_grav: &mut Vector3<f64>,
    e_from: &mut [u16],
    e_to: &mut [u16],
    e_rot: &mut [Matrix3<f64>],
    e_trans: &mut [Vector3<f64>],
    e_kappa: &mut [f64],
    e_tau: &mut [f64],
) -> Option<(usize, usize, bool, f64)> {
    use crate::fp_verify::{
        compute_polar_feasibility_with_radii, exact_pow2_weight_scale, is_valid_mat3,
        is_valid_nonneg_weight, is_valid_vec3,
    };
    let (n, m) = (init_rots.len(), edges.len());
    if n < 3 || n > r_hat.len() || m < 2 || m > e_from.len()
        || init_rots.iter().any(|r| !is_valid_mat3(r))
    {
        return None;
    }
    let mut max_w = 1.0_f64;
    for &(i, j, rot, trans, k, t) in edges {
        if i >= n || j >= n || i == j || !is_valid_nonneg_weight(k) || !is_valid_nonneg_weight(t)
            || !is_valid_mat3(&rot) || !is_valid_vec3(&trans)
        {
            return None;
        }
        max_w = max_w.max(k).max(t);
    }
    let has_gravity = if let Some((gw, g_list)) = gravity {
        if g_list.len() != n || !is_valid_vec3(&gw) || gw.norm() <= 1e-9
            || g_list.iter().any(|&(gc, gam)| !is_valid_nonneg_weight(gam) || !gc.iter().all(|v| v.is_finite()))
        {
            return None;
        }
        for &(_, gam) in g_list { max_w = max_w.max(gam); }
        *y_grav = gw.normalize();
        true
    } else {
        false
    };
    compute_polar_feasibility_with_radii(init_rots, n, has_gravity, *y_grav, None)?;
    let w_scale = exact_pow2_weight_scale(max_w);
    if !crate::fp_verify::is_valid_scale(w_scale) {
        return None;
    }
    let inv_w = 1.0 / w_scale;
    r_hat[..n].copy_from_slice(init_rots);
    g_gamma[..n].fill(0.0);
    if let Some((_, g_list)) = gravity {
        for (i, &(gc, gam)) in g_list.iter().enumerate() {
            let gn = gc.norm();
            g_cam[i] = if gn > 1e-9 { gc / gn } else { Vector3::new(0.0, 0.0, -1.0) };
            let sg = gam * inv_w;
            if (gam > 0.0 && sg <= 0.0) || !is_valid_nonneg_weight(sg) { return None; }
            g_gamma[i] = sg;
        }
    }
    for (e, &(i, j, rot, trans, k, t)) in edges.iter().enumerate() {
        let (sk, st) = (k * inv_w, t * inv_w);
        if (k > 0.0 && sk <= 0.0) || (t > 0.0 && st <= 0.0)
            || !is_valid_nonneg_weight(sk) || !is_valid_nonneg_weight(st)
        {
            return None;
        }
        (e_from[e], e_to[e], e_rot[e], e_trans[e], e_kappa[e], e_tau[e]) =
            (i as u16, j as u16, rot, trans, sk, st);
    }
    Some((n, m, has_gravity, w_scale))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_pose_graph_se3(
    pg: &crate::pose_graph::PoseGraph,
    r_hat: &mut [Matrix3<f64>],
    g_cam: &mut [Vector3<f64>],
    g_gamma: &mut [f64],
    y_grav: &mut Vector3<f64>,
    e_from: &mut [u16],
    e_to: &mut [u16],
    e_rot: &mut [Matrix3<f64>],
    e_trans: &mut [Vector3<f64>],
    e_kappa: &mut [f64],
    e_tau: &mut [f64],
) -> Option<(usize, usize, bool, f64)> {
    use crate::fp_verify::{compute_polar_feasibility_with_radii, is_valid_nonneg_weight};
    let (n, m_raw) = (pg.node_count(), pg.edge_count());
    if n < 2 || n > r_hat.len() || m_raw == 0 || m_raw > e_from.len() {
        return None;
    }
    let (nodes, edges) = (pg.nodes_slice(), pg.edges_slice());
    let gw_raw = pg.gravity_world_unit;
    *y_grav = if gw_raw.norm() > 0.5 { gw_raw.normalize() } else { Vector3::new(0.0, 0.0, -1.0) };
    let mut max_w = 1.0_f64;
    for e in edges.iter().take(m_raw) {
        let (i, j) = (usize::from(e.from_idx), usize::from(e.to_idx));
        if i >= n || j >= n || i == j || (e.rot_weight <= 0.0 && e.trans_weight <= 0.0) { continue; }
        if !e.rot_weight.is_finite() || !e.trans_weight.is_finite() || e.rot_weight < 0.0 || e.trans_weight < 0.0 {
            return None;
        }
        let k_eff = 0.5 * e.rot_weight;
        if (e.rot_weight > 0.0 && (!is_valid_nonneg_weight(e.rot_weight) || k_eff <= 0.0 || !is_valid_nonneg_weight(k_eff)))
            || (e.trans_weight > 0.0 && !is_valid_nonneg_weight(e.trans_weight))
        {
            return None;
        }
        if k_eff > 0.0 { max_w = max_w.max(k_eff); }
        if e.trans_weight > 0.0 { max_w = max_w.max(e.trans_weight); }
    }
    let use_grav = pg.gravity_weight.is_finite() && pg.gravity_weight > 0.0 && nodes.iter().take(n).any(|nd| nd.has_gravity);
    if use_grav {
        if !is_valid_nonneg_weight(pg.gravity_weight) { return None; }
        max_w = max_w.max(pg.gravity_weight);
    }
    let w_scale = crate::fp_verify::exact_pow2_weight_scale(max_w);
    if !crate::fp_verify::is_valid_scale(w_scale) {
        return None;
    }
    let inv_w = 1.0 / w_scale;
    for (i, nd) in nodes.iter().enumerate().take(n) {
        r_hat[i] = nd.t_wc.rotation_matrix();
        if use_grav && nd.has_gravity && nd.gravity_cam_unit.norm() > 0.5 {
            g_cam[i] = nd.gravity_cam_unit.normalize();
            let gs = pg.gravity_weight * inv_w;
            if gs <= 0.0 || !is_valid_nonneg_weight(gs) { return None; }
            g_gamma[i] = gs;
        } else {
            g_cam[i] = Vector3::new(0.0, 0.0, -1.0);
            g_gamma[i] = 0.0;
        }
    }
    compute_polar_feasibility_with_radii(r_hat, n, use_grav, *y_grav, None)?;
    let mut m = 0_usize;
    for e in edges.iter().take(m_raw) {
        let (i, j) = (usize::from(e.from_idx), usize::from(e.to_idx));
        if i >= n || j >= n || i == j || (e.rot_weight <= 0.0 && e.trans_weight <= 0.0) { continue; }
        let (ks, ts) = ((0.5 * e.rot_weight * inv_w).max(0.0), (e.trans_weight * inv_w).max(0.0));
        if (e.rot_weight > 0.0 && (ks <= 0.0 || !is_valid_nonneg_weight(ks)))
            || (e.trans_weight > 0.0 && (ts <= 0.0 || !is_valid_nonneg_weight(ts)))
        {
            return None;
        }
        (e_from[m], e_to[m], e_rot[m], e_trans[m], e_kappa[m], e_tau[m]) =
            (e.from_idx, e.to_idx, e.t_from_to.rotation_matrix(), e.t_from_to.translation(), ks, ts);
        m += 1;
    }
    if m == 0 { return None; }
    Some((n, m, use_grav, w_scale))
}
