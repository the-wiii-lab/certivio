use super::{CertSe3Certificate, CertSe3Certifier, DualProofKind, SE3_CERT_SHIFTS};
use crate::fp_verify::{
    ABS_ZERO_GAP_PER_WEIGHT, ABS_ZERO_PRIMAL_PER_WEIGHT, REL_GATE_5PCT_MAX, div_up, mul_down,
    sub_down, total_graph_weight_lb,
};

impl CertSe3Certifier {
    fn feasible_bounds(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        w_scale: f64,
    ) -> Option<(f64, f64, f64)> {
        use crate::fp_verify::{
            add_up, compute_polar_feasibility_with_radii, eval_primal_interval_enclosure, mul_up,
        };
        let (delta, eta) = compute_polar_feasibility_with_radii(
            &self.r_hat,
            n,
            has_gravity,
            self.y_grav,
            Some(&mut self.radii),
        )?;
        let mut z_sq = (3 * n + usize::from(has_gravity)) as f64;
        for t in &self.t_hat[1..n] {
            for &x in t.iter() {
                z_sq = add_up(z_sq, mul_up(x, x));
            }
        }
        let gap = crate::cert_ba_export::shifted_gap(
            &mut self.ldlt,
            n,
            has_gravity,
            &self.r_hat,
            &self.t_hat,
            self.y_grav,
            delta,
            z_sq,
            &mut self.x_col,
            &mut self.h_col,
        );
        let iv = eval_primal_interval_enclosure(
            n,
            m,
            has_gravity,
            w_scale,
            &self.e_from,
            &self.e_to,
            &self.e_rot,
            &self.e_trans,
            &self.e_kappa,
            &self.e_tau,
            &[],
            &self.g_cam,
            &self.g_gamma,
            &self.r_hat,
            &self.t_hat,
            self.y_grav,
            &self.radii,
            eta,
            0.0,
            z_sq,
        )?;
        let gap = mul_up(gap, w_scale);
        if !gap.is_finite()
            || gap < 0.0
            || !iv.lo.is_finite()
            || !iv.hi.is_finite()
            || iv.hi < iv.lo.max(0.0)
        {
            return None;
        }
        Some((iv.lo.max(0.0), iv.hi, gap.min(iv.hi)))
    }

    pub(super) fn certify_loaded_se3(
        &mut self,
        n: usize,
        m: usize,
        has_gravity: bool,
        w_scale: f64,
        allow_escapes: u32,
    ) -> CertSe3Certificate {
        let mut total_rcg = 0_u32;
        let mut escapes = 0_u32;
        let (mut primal, mut kkt, it0) = self.polish_rcg(n, m, has_gravity, 240);
        total_rcg = total_rcg.saturating_add(it0);

        let mut proof;
        let mut grounded_ok = false;
        let mut feasible = None;

        loop {
            proof = DualProofKind::UncertifiedOverflow;
            for &eps in &SE3_CERT_SHIFTS {
                let res = self.ldlt.factor_se3_augmented(
                    n,
                    m,
                    has_gravity,
                    &self.e_from,
                    &self.e_to,
                    &self.e_rot,
                    &self.e_trans,
                    &self.e_kappa,
                    &self.e_tau,
                    &self.g_cam,
                    &self.g_gamma,
                    &self.lambda,
                    self.lambda_g,
                    eps,
                    true,
                    Some(&mut self.esc_r[..n]),
                );
                proof = res;
                if matches!(
                    res,
                    DualProofKind::ExactSparseLdlt { .. } | DualProofKind::Uncertified { .. }
                ) {
                    break;
                }
            }

            if matches!(proof, DualProofKind::ExactSparseLdlt { .. }) {
                feasible = self.feasible_bounds(n, m, has_gravity, w_scale);
                let g_res = self.ldlt.factor_se3_augmented(
                    n,
                    m,
                    has_gravity,
                    &self.e_from,
                    &self.e_to,
                    &self.e_rot,
                    &self.e_trans,
                    &self.e_kappa,
                    &self.e_tau,
                    &self.g_cam,
                    &self.g_gamma,
                    &self.lambda,
                    self.lambda_g,
                    0.0,
                    false,
                    None,
                );
                grounded_ok = matches!(g_res, DualProofKind::ExactSparseLdlt { .. });
                if let DualProofKind::ExactSparseLdlt {
                    grounded_zero_shift_ok,
                    ..
                } = &mut proof
                {
                    *grounded_zero_shift_ok = grounded_ok;
                }
                break;
            }

            if escapes < allow_escapes
                && matches!(proof, DualProofKind::IndefiniteWitness { .. })
                && self
                    .attempt_saddle_escape(n, m, has_gravity, primal)
                    .is_some()
            {
                escapes = escapes.saturating_add(1);
                let (p_new, k_new, it_e) = self.polish_rcg(n, m, has_gravity, 120);
                primal = p_new;
                kkt = k_new;
                total_rcg = total_rcg.saturating_add(it_e);
                continue;
            }
            break;
        }

        let (ldlt_dim, ldlt_pivots, ldlt_nnz, ldlt_min_p, shift_eps) = match proof {
            DualProofKind::ExactSparseLdlt {
                dim,
                pivots_verified,
                nnz_l,
                min_pivot,
                shift_eps,
                ..
            } => (dim, pivots_verified, nnz_l, min_pivot, shift_eps),
            DualProofKind::IndefiniteWitness {
                dim,
                neg_pivot_val,
                shift_eps,
                ..
            } => (dim, 0, 0, neg_pivot_val, shift_eps),
            _ => (0, 0, 0, 0.0, 0.0),
        };

        let (lo, hi, gap_bound) = feasible.unwrap_or((0.0, f64::INFINITY, f64::INFINITY));
        let primal_orig = primal * w_scale;
        let rel_gap = if lo > 0.0 {
            div_up(gap_bound, lo)
        } else {
            f64::INFINITY
        };
        let weight = total_graph_weight_lb(
            n,
            m,
            has_gravity,
            w_scale,
            &self.e_kappa,
            &self.e_tau,
            &[],
            &self.g_gamma,
        );
        let zero = weight > 0.0
            && hi <= mul_down(ABS_ZERO_PRIMAL_PER_WEIGHT, weight)
            && gap_bound <= mul_down(ABS_ZERO_GAP_PER_WEIGHT, weight);
        let certified = proof.is_exact_certified()
            && kkt.is_finite()
            && kkt <= 1.0e-3
            && primal_orig.is_finite()
            && feasible.is_some()
            && (rel_gap <= REL_GATE_5PCT_MAX || zero);
        let dual_lb = if feasible.is_some() {
            sub_down(lo, gap_bound).max(0.0)
        } else {
            0.0
        };

        self.last_cert = CertSe3Certificate {
            certified_global_optimal: certified,
            proof,
            has_gravity_anchor: has_gravity,
            node_count: n,
            edge_count: m,
            primal_cost: primal_orig,
            feasible_cost_lo: lo,
            feasible_cost_hi: hi,
            dual_lower_bound: dual_lb,
            duality_gap_bound: gap_bound,
            relative_gap: rel_gap,
            kkt_residual: kkt,
            ldlt_dim,
            ldlt_pivots_verified: ldlt_pivots,
            ldlt_nnz_l: ldlt_nnz,
            ldlt_min_pivot: ldlt_min_p,
            ldlt_shift_eps: shift_eps,
            grounded_zero_shift_ok: grounded_ok,
            rcg_iters: total_rcg,
            saddle_escapes: escapes,
        };
        self.last_cert
    }
}
