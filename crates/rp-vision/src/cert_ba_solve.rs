use nalgebra::{Matrix3, Vector3};
use rp_domain::so3_exp;

use crate::cert_ba_se3::CertBaSe3Certifier;
use crate::fp_verify::{
    Iv, add_down, add_up, div_up, is_valid_mat3, is_valid_nonneg_weight, is_valid_scale,
    is_valid_vec3, mul_up, sqrt_down, sqrt_up, sub_down,
};
use crate::se3_staircase::{
    apply_se3_rot_thomas, build_se3_thomas_preconds, smooth_witness_and_twist_axis,
};

impl CertBaSe3Certifier {
    pub(crate) fn build_ba_thomas_preconds(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
    ) {
        build_se3_thomas_preconds(
            n,
            m,
            has_gravity,
            &self.e_from,
            &self.e_to,
            &self.e_kappa,
            &self.e_tau,
            &self.g_gamma,
            &mut self.tau_diag,
            &mut self.tau_sub,
            &mut self.tau_s_inv,
            &mut self.k_diag_yaw,
            &mut self.k_diag_tilt,
            &mut self.k_sub,
            &mut self.k_sinv_yaw,
            &mut self.k_sinv_tilt,
        );
        // Augment tridiagonal Thomas preconditioners with exact BA landmark Schur weights.
        for bp in &self.schur.pairs[..pair_n] {
            let i = usize::from(bp.i);
            let k = usize::from(bp.k);
            if i >= n || k >= n {
                continue;
            }
            self.tau_diag[i] += bp.c_ik;
            self.tau_diag[k] += bp.c_ik;
            let hi = (2.0 / 3.0) * bp.h_ii.trace().max(0.0);
            let hk = (2.0 / 3.0) * bp.h_kk.trace().max(0.0);
            self.k_diag_yaw[i] += hi;
            self.k_diag_tilt[i] += hi;
            self.k_diag_yaw[k] += hk;
            self.k_diag_tilt[k] += hk;
            let sk = (2.0 / 3.0) * bp.s_ik.trace().max(0.0);
            if i + 1 == k {
                self.tau_sub[k] -= bp.c_ik;
                self.k_sub[k] -= sk;
            } else if k + 1 == i {
                self.tau_sub[i] -= bp.c_ik;
                self.k_sub[i] -= sk;
            }
        }
        for i in 1..n {
            let mut d = self.tau_diag[i].max(1e-9);
            if i > 1 {
                d = (d - self.tau_sub[i] * self.tau_sub[i] * self.tau_s_inv[i - 1]).max(1e-9);
            }
            self.tau_s_inv[i] = 1.0 / d;
            let mut dy = (self.k_diag_yaw[i] + 1e-4).max(1e-6);
            let mut dt = (self.k_diag_tilt[i] + 1e-4).max(1e-6);
            if i > 1 {
                let ks2 = self.k_sub[i] * self.k_sub[i];
                dy = (dy - ks2 * self.k_sinv_yaw[i - 1]).max(1e-6);
                dt = (dt - ks2 * self.k_sinv_tilt[i - 1]).max(1e-6);
            }
            self.k_sinv_yaw[i] = 1.0 / dy;
            self.k_sinv_tilt[i] = 1.0 / dt;
        }
    }

    pub(crate) fn polish_rcg_ba(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        max_iters: u32,
    ) -> (f64, f64, u32) {
        self.build_ba_thomas_preconds(n, m, pair_n, has_gravity);
        let (mut cost, mut kkt) =
            self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, true, false);
        let mut iters = 0_u32;
        if kkt <= 1.0e-7 {
            return (cost, kkt, 0);
        }
        apply_se3_rot_thomas(
            n,
            self.y_grav,
            &self.g_omg,
            &self.k_sub,
            &self.k_sinv_yaw,
            &self.k_sinv_tilt,
            &mut self.k_w_tmp,
            &mut self.z_omg,
        );
        let mut gz_old = 0.0_f64;
        self.d_omg[0] = Vector3::zeros();
        for i in 1..n {
            self.d_omg[i] = -self.z_omg[i];
            self.prev_g[i] = self.g_omg[i];
            gz_old += self.g_omg[i].dot(&self.z_omg[i]);
        }
        let mut alpha_init = 0.5_f64;
        let mut tight_pcg = false;
        for iter in 0..max_iters {
            iters = iter + 1;
            let mut dir_deriv = 0.0_f64;
            let mut d_max = 0.0_f64;
            for i in 1..n {
                dir_deriv += self.g_omg[i].dot(&self.d_omg[i]);
                d_max = d_max.max(self.d_omg[i].norm());
            }
            if dir_deriv >= 0.0 || d_max < 1e-14 {
                dir_deriv = 0.0;
                d_max = 0.0;
                for i in 1..n {
                    self.d_omg[i] = -self.z_omg[i];
                    dir_deriv += self.g_omg[i].dot(&self.d_omg[i]);
                    d_max = d_max.max(self.d_omg[i].norm());
                }
                if dir_deriv >= 0.0 || d_max < 1e-14 {
                    break;
                }
            }
            let mut step = alpha_init.min(0.35 / d_max.max(1e-12));
            let mut accepted = false;
            self.r_trial[0] = self.r_hat[0];
            for _ in 0..14 {
                for i in 1..n {
                    self.r_trial[i] = so3_exp(self.d_omg[i] * step) * self.r_hat[i];
                }
                let (c_try, _) = self.eval_grad_and_multipliers_ba(
                    n,
                    m,
                    pair_n,
                    has_gravity,
                    true,
                    true,
                    tight_pcg,
                );
                if c_try.is_finite() && c_try <= cost + 1e-4 * step * dir_deriv {
                    self.r_hat[1..n].copy_from_slice(&self.r_trial[1..n]);
                    cost = c_try;
                    accepted = true;
                    alpha_init = (step * 1.4).clamp(1e-4, 1.5);
                    break;
                }
                step *= 0.4;
            }
            if !accepted {
                if !tight_pcg {
                    tight_pcg = true;
                    let (c_t, k_t) = self.eval_grad_and_multipliers_ba(
                        n,
                        m,
                        pair_n,
                        has_gravity,
                        false,
                        true,
                        true,
                    );
                    cost = c_t;
                    kkt = k_t;
                    apply_se3_rot_thomas(
                        n,
                        self.y_grav,
                        &self.g_omg,
                        &self.k_sub,
                        &self.k_sinv_yaw,
                        &self.k_sinv_tilt,
                        &mut self.k_w_tmp,
                        &mut self.z_omg,
                    );
                    gz_old = 0.0;
                    for i in 1..n {
                        self.d_omg[i] = -self.z_omg[i];
                        self.prev_g[i] = self.g_omg[i];
                        gz_old += self.g_omg[i].dot(&self.z_omg[i]);
                    }
                    alpha_init = 0.5;
                    continue;
                }
                break;
            }
            let (c_new, k_new) = self.eval_grad_and_multipliers_ba(
                n,
                m,
                pair_n,
                has_gravity,
                false,
                true,
                tight_pcg,
            );
            cost = c_new;
            kkt = k_new;
            if kkt <= 1.0e-6 {
                break;
            }
            apply_se3_rot_thomas(
                n,
                self.y_grav,
                &self.g_omg,
                &self.k_sub,
                &self.k_sinv_yaw,
                &self.k_sinv_tilt,
                &mut self.k_w_tmp,
                &mut self.z_omg,
            );
            let mut gz_new = 0.0_f64;
            let mut pr_num = 0.0_f64;
            for i in 1..n {
                gz_new += self.g_omg[i].dot(&self.z_omg[i]);
                pr_num += (self.g_omg[i] - self.prev_g[i]).dot(&self.z_omg[i]);
                self.prev_g[i] = self.g_omg[i];
            }
            let beta = if (iter + 1) % 30 == 0 || gz_old <= 1e-24 {
                0.0
            } else {
                (pr_num / gz_old).clamp(0.0, 2.0)
            };
            for i in 1..n {
                self.d_omg[i] = -self.z_omg[i] + self.d_omg[i] * beta;
            }
            gz_old = gz_new;
        }
        (cost, kkt, iters)
    }

    /// Escapes a spurious local minimum / saddle point using the exact sparse Cholesky
    /// negative-curvature witness `L^T v = e_k` (`0 B` heap): tries smoothed tangent steps
    /// on `SO(3)^n` first, then Rank-4 `Stiefel(3, 4)^n` Riemannian staircase lift-and-round.
    pub(crate) fn attempt_saddle_escape_ba(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        cur_cost: f64,
    ) -> Option<f64> {
        let twist_axis = smooth_witness_and_twist_axis(
            n,
            m,
            &self.r_hat,
            &self.lambda,
            &self.e_from,
            &self.e_to,
            &self.e_rot,
            &self.e_kappa,
            &mut self.esc_r,
            &mut self.esc_sv,
        )?;
        let axes = [twist_axis, Vector3::x(), Vector3::y(), Vector3::z()];
        let mut best_cost = cur_cost;
        let mut found = false;
        self.r_best[..n].copy_from_slice(&self.r_hat[..n]);
        self.k_w_tmp[..n].copy_from_slice(&self.t_hat[..n]);
        let saved_yg = self.y_grav;
        self.r_trial[0] = self.r_hat[0];
        for axis in axes {
            for body_mode in [false, true] {
                let mut max_n = 0.0_f64;
                for i in 1..n {
                    let w = if body_mode {
                        self.r_hat[i] * self.esc_r[i].cross(&axis)
                    } else {
                        (self.r_hat[i] * self.esc_r[i]).cross(&axis)
                    };
                    self.d_omg[i] = w;
                    max_n = max_n.max(w.norm());
                }
                if max_n <= 1e-12 {
                    continue;
                }
                for &sign in &[1.0_f64, -1.0_f64] {
                    for &rad in &[1.4_f64, 0.7, 0.3, 0.1, 0.02] {
                        let scale = sign * rad / max_n;
                        for i in 1..n {
                            self.r_trial[i] = so3_exp(self.d_omg[i] * scale) * self.r_hat[i];
                        }
                        let (c_try, _) = self.eval_grad_and_multipliers_ba(
                            n,
                            m,
                            pair_n,
                            has_gravity,
                            true,
                            true,
                            false,
                        );
                        if c_try.is_finite() && c_try + 1e-7 < best_cost {
                            best_cost = c_try;
                            self.r_best[..n].copy_from_slice(&self.r_trial[..n]);
                            found = true;
                        }
                    }
                }
            }
        }
        if found {
            self.r_hat[..n].copy_from_slice(&self.r_best[..n]);
            let (c_sync, _) =
                self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, true, true);
            return Some(c_sync);
        }
        self.r_best[..n].copy_from_slice(&self.r_hat[..n]);
        if self.staircase.lift_descend_and_round(
            n,
            m,
            has_gravity,
            cur_cost,
            &mut self.r_hat[..n],
            &self.esc_r[..n],
            &self.e_from,
            &self.e_to,
            &self.e_rot,
            &self.e_trans,
            &self.e_kappa,
            &self.e_tau,
            &self.g_cam,
            &self.g_gamma,
            &self.tau_sub,
            &self.tau_s_inv,
        ) {
            let (c_rounded, _) =
                self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, true, true);
            if c_rounded.is_finite() && c_rounded + 1e-6 < cur_cost {
                return Some(c_rounded);
            }
        }
        self.r_hat[..n].copy_from_slice(&self.r_best[..n]);
        self.t_hat[..n].copy_from_slice(&self.k_w_tmp[..n]);
        self.y_grav = saved_yg;
        // Recompute gradients/multipliers ONLY without mutating restored `t_hat` (0.000 mm zero-escape parity):
        let _ = self.eval_grad_and_multipliers_ba(n, m, pair_n, has_gravity, false, false, false);
        self.y_grav = saved_yg;
        None
    }

    /// Runtime checked-H1 normal-range & index validation on candidate poses, edges, BA pairs,
    #[must_use]
    #[allow(clippy::float_cmp)]
    pub(crate) fn runtime_h1_inputs_valid(
        &self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        w_scale: f64,
        p0_w: Vector3<f64>,
    ) -> bool {
        if n < 2 || !is_valid_scale(w_scale) || !is_valid_vec3(&p0_w) {
            return false;
        }
        if self.t_hat[0] != Vector3::zeros() {
            return false;
        }
        for i in 0..n {
            if !is_valid_mat3(&self.r_hat[i]) || !is_valid_vec3(&self.t_hat[i]) {
                return false;
            }
        }
        if has_gravity {
            if !is_valid_vec3(&self.y_grav) {
                return false;
            }
            for i in 0..n {
                if !is_valid_nonneg_weight(self.g_gamma[i]) || !is_valid_vec3(&self.g_cam[i]) {
                    return false;
                }
            }
        }
        for e in 0..m {
            let (i, j) = (usize::from(self.e_from[e]), usize::from(self.e_to[e]));
            if i >= n
                || j >= n
                || i == j
                || !is_valid_nonneg_weight(self.e_kappa[e])
                || !is_valid_nonneg_weight(self.e_tau[e])
                || !is_valid_vec3(&self.e_trans[e])
                || !is_valid_mat3(&self.e_rot[e])
            {
                return false;
            }
        }
        for bp in &self.schur.pairs[..pair_n] {
            let (i, k) = (usize::from(bp.i), usize::from(bp.k));
            if i >= n
                || k >= n
                || i == k
                || bp.c_ik <= 0.0
                || !is_valid_nonneg_weight(bp.c_ik)
                || !is_valid_vec3(&bp.p_i)
                || !is_valid_vec3(&bp.q_k)
                || !is_valid_mat3(&bp.s_ik)
                || !is_valid_mat3(&bp.h_ii)
                || !is_valid_mat3(&bp.h_kk)
                || bp.h_ii[(0, 1)] != bp.h_ii[(1, 0)]
                || bp.h_ii[(0, 2)] != bp.h_ii[(2, 0)]
                || bp.h_ii[(1, 2)] != bp.h_ii[(2, 1)]
                || bp.h_kk[(0, 1)] != bp.h_kk[(1, 0)]
                || bp.h_kk[(0, 2)] != bp.h_kk[(2, 0)]
                || bp.h_kk[(1, 2)] != bp.h_kk[(2, 1)]
            {
                return false;
            }
        }
        true
    }

    /// Accumulates outward-rounded gradient intervals into dead scratch buffers
    /// (`r_trial`/`r_best` for `grad_y`, `lt_r`/`lt_z` for `grad_t`) either at raw `Z_hat`
    /// (`use_polar_balls=false`) or over Lemma 1 feasible-point balls (`use_polar_balls=true`).
    #[allow(clippy::needless_range_loop)]
    fn accum_ba_grad_iv(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        use_polar_balls: bool,
        eta_g_ub: f64,
    ) -> ([Iv; 3], Iv) {
        for i in 0..n {
            self.r_trial[i] = Matrix3::zeros();
            self.r_best[i] = Matrix3::zeros();
            self.lt_r[i] = Vector3::zeros();
            self.lt_z[i] = Vector3::zeros();
        }
        let add_m = |lo: &mut Matrix3<f64>, hi: &mut Matrix3<f64>, r: usize, c: usize, v: Iv| {
            lo[(r, c)] = add_down(lo[(r, c)], v.lo);
            hi[(r, c)] = add_up(hi[(r, c)], v.hi);
        };
        let add_v = |lo: &mut Vector3<f64>, hi: &mut Vector3<f64>, a: usize, v: Iv| {
            lo[a] = add_down(lo[a], v.lo);
            hi[a] = add_up(hi[a], v.hi);
        };
        let r_iv = |r: &Matrix3<f64>, rad: f64, a: usize, c: usize| {
            if use_polar_balls {
                Iv::ball(r[(a, c)], rad)
            } else {
                Iv::point(r[(a, c)])
            }
        };
        for e in 0..m {
            let (i, j) = (usize::from(self.e_from[e]), usize::from(self.e_to[e]));
            if i >= n || j >= n || i == j {
                continue;
            }
            let (ri, rj, rm) = (self.r_hat[i], self.r_hat[j], self.e_rot[e]);
            let (di, dj) = (self.r_dist_ub[i], self.r_dist_ub[j]);
            if self.e_kappa[e] > 0.0 {
                let ki = Iv::point(self.e_kappa[e]);
                let mut rrt = [[Iv::point(0.0); 3]; 3];
                for (r, rrt_row) in rrt.iter_mut().enumerate() {
                    for (c, rrt_cell) in rrt_row.iter_mut().enumerate() {
                        let mut s = Iv::point(0.0);
                        for l in 0..3 {
                            s = s.add(Iv::point(rm[(r, l)]).mul(Iv::point(rm[(c, l)])));
                        }
                        *rrt_cell = s;
                    }
                }
                for (r, rrt_row) in rrt.iter().enumerate() {
                    for c in 0..3 {
                        let (mut si, mut sj) = (Iv::point(0.0), Iv::point(0.0));
                        for l in 0..3 {
                            si = si.add(rrt_row[l].mul(r_iv(&ri, di, c, l)));
                            si = si.sub(Iv::point(rm[(r, l)]).mul(r_iv(&rj, dj, c, l)));
                            sj = sj.add(Iv::point(rm[(l, r)]).mul(r_iv(&ri, di, c, l)));
                        }
                        add_m(&mut self.r_trial[i], &mut self.r_best[i], r, c, ki.mul(si));
                        add_m(
                            &mut self.r_trial[j],
                            &mut self.r_best[j],
                            r,
                            c,
                            ki.mul(r_iv(&rj, dj, c, r).sub(sj)),
                        );
                    }
                }
            }
            if self.e_tau[e] > 0.0 {
                let ti = Iv::point(self.e_tau[e]);
                let tv = self.e_trans[e];
                let (t_i, t_j) = (self.t_hat[i], self.t_hat[j]);
                for a in 0..3 {
                    let mut rt = Iv::point(0.0);
                    for l in 0..3 {
                        rt = rt.add(r_iv(&ri, di, a, l).mul(Iv::point(tv[l])));
                    }
                    let tr = ti.mul(Iv::point(t_j[a]).sub(Iv::point(t_i[a])).sub(rt));
                    let neg_tr = Iv { lo: -tr.hi, hi: -tr.lo };
                    add_v(&mut self.lt_r[i], &mut self.lt_z[i], a, neg_tr);
                    add_v(&mut self.lt_r[j], &mut self.lt_z[j], a, tr);
                    for r in 0..3 {
                        add_m(
                            &mut self.r_trial[i],
                            &mut self.r_best[i],
                            r,
                            a,
                            Iv::point(tv[r]).mul(neg_tr),
                        );
                    }
                }
            }
        }
        for bp in &self.schur.pairs[..pair_n] {
            let (i, k) = (usize::from(bp.i), usize::from(bp.k));
            if i >= n || k >= n || i == k || bp.c_ik <= 0.0 {
                continue;
            }
            let (ri, rk) = (self.r_hat[i], self.r_hat[k]);
            let (di, dk) = (self.r_dist_ub[i], self.r_dist_ub[k]);
            let ci = Iv::point(bp.c_ik);
            let mut dt = [Iv::point(0.0); 3];
            for a in 0..3 {
                dt[a] = Iv::point(self.t_hat[k][a]).sub(Iv::point(self.t_hat[i][a]));
                let (mut rkq, mut rip) = (Iv::point(0.0), Iv::point(0.0));
                for l in 0..3 {
                    rkq = rkq.add(r_iv(&rk, dk, a, l).mul(Iv::point(bp.q_k[l])));
                    rip = rip.add(r_iv(&ri, di, a, l).mul(Iv::point(bp.p_i[l])));
                }
                let gt = ci.mul(dt[a]).add(rkq.sub(rip));
                let neg_gt = Iv { lo: -gt.hi, hi: -gt.lo };
                add_v(&mut self.lt_r[i], &mut self.lt_z[i], a, neg_gt);
                add_v(&mut self.lt_r[k], &mut self.lt_z[k], a, gt);
            }
            for r in 0..3 {
                for c in 0..3 {
                    let mut si = Iv::point(-bp.p_i[r]).mul(dt[c]);
                    let mut sk = Iv::point(bp.q_k[r]).mul(dt[c]);
                    for l in 0..3 {
                        si = si.add(Iv::point(bp.h_ii[(r, l)]).mul(r_iv(&ri, di, c, l)));
                        si = si.sub(Iv::point(bp.s_ik[(r, l)]).mul(r_iv(&rk, dk, c, l)));
                        sk = sk.add(Iv::point(bp.h_kk[(r, l)]).mul(r_iv(&rk, dk, c, l)));
                        sk = sk.sub(Iv::point(bp.s_ik[(l, r)]).mul(r_iv(&ri, di, c, l)));
                    }
                    add_m(&mut self.r_trial[i], &mut self.r_best[i], r, c, si);
                    add_m(&mut self.r_trial[k], &mut self.r_best[k], r, c, sk);
                }
            }
        }
        let mut g_sum = [Iv::point(0.0); 3];
        let mut sum_gam = Iv::point(0.0);
        if has_gravity {
            let yg_iv = [
                if use_polar_balls { Iv::ball(self.y_grav[0], eta_g_ub) } else { Iv::point(self.y_grav[0]) },
                if use_polar_balls { Iv::ball(self.y_grav[1], eta_g_ub) } else { Iv::point(self.y_grav[1]) },
                if use_polar_balls { Iv::ball(self.y_grav[2], eta_g_ub) } else { Iv::point(self.y_grav[2]) },
            ];
            for i in 0..n {
                let gam = self.g_gamma[i];
                if gam <= 0.0 {
                    continue;
                }
                let (gi, ri, di, gc) = (Iv::point(gam), self.r_hat[i], self.r_dist_ub[i], self.g_cam[i]);
                sum_gam = sum_gam.add(gi);
                let mut diff = [Iv::point(0.0); 3];
                for a in 0..3 {
                    let mut rg = Iv::point(0.0);
                    for l in 0..3 {
                        rg = rg.add(r_iv(&ri, di, a, l).mul(Iv::point(gc[l])));
                    }
                    g_sum[a] = g_sum[a].add(gi.mul(rg));
                    diff[a] = rg.sub(yg_iv[a]);
                }
                for r in 0..3 {
                    for (c, &dc) in diff.iter().enumerate() {
                        add_m(&mut self.r_trial[i], &mut self.r_best[i], r, c, gi.mul(Iv::point(gc[r]).mul(dc)));
                    }
                }
            }
        }
        (g_sum, sum_gam)
    }

    pub(crate) fn compute_verified_free_grad_frob_up(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
    ) -> f64 {
        let (g_sum, sum_gam) = self.accum_ba_grad_iv(n, m, pair_n, has_gravity, false, 0.0);
        let mut fg_sq = Iv::point(0.0);
        for i in 1..n {
            for a in 0..3 {
                let ga = Iv { lo: self.lt_r[i][a], hi: self.lt_z[i][a] };
                fg_sq = fg_sq.add(ga.sq());
            }
            let (ri, lam) = (self.r_hat[i], self.lambda[i]);
            for r in 0..3 {
                for c in 0..3 {
                    let mut lr = Iv::point(0.0);
                    for l in 0..3 {
                        lr = lr.add(Iv::point(lam[(r, l)]).mul(Iv::point(ri[(c, l)])));
                    }
                    let gy = Iv { lo: self.r_trial[i][(r, c)], hi: self.r_best[i][(r, c)] };
                    fg_sq = fg_sq.add(gy.sub(lr).sq());
                }
            }
        }
        if has_gravity {
            let coef = sum_gam.sub(Iv::point(self.lambda_g));
            for (a, &gs) in g_sum.iter().enumerate() {
                fg_sq = fg_sq.add(coef.mul(Iv::point(self.y_grav[a])).sub(gs).sq());
            }
        }
        sqrt_up(fg_sq.hi.max(0.0))
    }

    /// Rigorous outward-rounded interval enclosure `[kkt_lb, kkt_ub]` of the complete 6-DoF KKT
    /// RMS stationarity residual at the polar-projected feasible point `Z^feas` over Lemma 1 balls
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_verified_kkt_interval(
        &mut self,
        n: usize,
        m: usize,
        pair_n: usize,
        has_gravity: bool,
        delta_feas: f64,
        eta_g_ub: f64,
        schur_asm_err: f64,
        z_feas_sq_ub: f64,
    ) -> (f64, f64) {
        if !delta_feas.is_finite()
            || !eta_g_ub.is_finite()
            || !schur_asm_err.is_finite()
            || !z_feas_sq_ub.is_finite()
        {
            return (0.0, f64::INFINITY);
        }
        let (g_sum, _) = self.accum_ba_grad_iv(n, m, pair_n, has_gravity, true, eta_g_ub);
        let mut kkt_sq = Iv::point(0.0);
        if has_gravity {
            let yg_iv = [
                Iv::ball(self.y_grav[0], eta_g_ub),
                Iv::ball(self.y_grav[1], eta_g_ub),
                Iv::ball(self.y_grav[2], eta_g_ub),
            ];
            let mut dot_yg = Iv::point(0.0);
            for (a, &gs) in g_sum.iter().enumerate() {
                dot_yg = dot_yg.add(yg_iv[a].mul(gs));
            }
            let mut gtan_sq = Iv::point(0.0);
            for (a, &gs) in g_sum.iter().enumerate() {
                let ta = gs.sub(yg_iv[a].mul(dot_yg));
                gtan_sq = gtan_sq.add(ta.sq());
            }
            kkt_sq = kkt_sq.add(Iv::point(4.0).mul(gtan_sq));
        }
        for i in 0..n {
            let (ri, di) = (self.r_hat[i], self.r_dist_ub[i]);
            let mut a_mat = [[Iv::point(0.0); 3]; 3];
            for (r, a_row) in a_mat.iter_mut().enumerate() {
                for (c, a_cell) in a_row.iter_mut().enumerate() {
                    let mut s = Iv::point(0.0);
                    for l in 0..3 {
                        let g_rl = Iv { lo: self.r_trial[i][(r, l)], hi: self.r_best[i][(r, l)] };
                        s = s.add(g_rl.mul(Iv::ball(ri[(l, c)], di)));
                    }
                    *a_cell = s;
                }
            }
            let s01 = a_mat[0][1].sub(a_mat[1][0]).mul(Iv::point(0.5));
            let s02 = a_mat[0][2].sub(a_mat[2][0]).mul(Iv::point(0.5));
            let s12 = a_mat[1][2].sub(a_mat[2][1]).mul(Iv::point(0.5));
            let s2 = s01.sq().add(s02.sq()).add(s12.sq());
            kkt_sq = kkt_sq.add(Iv::point(8.0).mul(s2));
            if i > 0 {
                let mut gt2 = Iv::point(0.0);
                for a in 0..3 {
                    let ga = Iv { lo: self.lt_r[i][a], hi: self.lt_z[i][a] };
                    gt2 = gt2.add(ga.sq());
                }
                kkt_sq = kkt_sq.add(Iv::point(4.0).mul(gt2));
            }
        }
        let dof = (6.0 * (n as f64) - 3.0 + if has_gravity { 2.0 } else { 0.0 }).max(3.0);
        let lo_q = if kkt_sq.lo <= 0.0 {
            0.0
        } else {
            (kkt_sq.lo / dof).next_down().max(0.0)
        };
        let hi_q = div_up(kkt_sq.hi.max(0.0), dof);
        let (mut lo, mut hi) = (sqrt_down(lo_q), sqrt_up(hi_q));
        if schur_asm_err > 0.0 {
            let pad = div_up(mul_up(2.0, mul_up(schur_asm_err, sqrt_up(z_feas_sq_ub))), sqrt_down(dof));
            lo = sub_down(lo, pad).max(0.0);
            hi = add_up(hi, pad);
        }
        (lo, hi)
    }
}
