//! Rigorous IEEE-754 binary64 directed-rounding helpers, polar-factor feasibility defect bounds,
//! and Rump (2006) / Higham (2002) Theorem 1 error-budget calculators (`0 B` runtime heap).
//!
//! Uses Rust stdlib `f64::next_up` / `f64::next_down` to guarantee conservative outward rounding
//! on every scalar arithmetic operation without platform-specific FPU rounding-mode switches.

use nalgebra::{Matrix3, Vector3};

/// IEEE-754 binary64 unit roundoff `u = 2^-53 = 0.5 * f64::EPSILON`.
pub const UNIT_ROUNDOFF: f64 = 0.5 * f64::EPSILON;
/// Smallest positive IEEE-754 binary64 subnormal `eta = 2^-1074` (exact multiplication underflow floor).
pub const ETA_SUBNORMAL: f64 = f64::from_bits(1);
/// Checked normal-range minimum nonzero weight (`>= 1e-40` guarantees zero subnormal products).
pub const MIN_NORMAL_WEIGHT: f64 = 1.0e-40;
/// Checked normal-range maximum weight (`<= 1e40` guarantees zero overflow).
pub const MAX_NORMAL_WEIGHT: f64 = 1.0e40;
/// Checked normal-range minimum nonzero coordinate/multiplier magnitude (`>= 1e-40`).
/// Combined with `MIN_NORMAL_WEIGHT = 1e-40`, every nonzero triple product `w * a * b` satisfies
/// `|w * a * b| in [1e-120, 1e120] subset [2^-1022, 2^1023]`, ruling out subnormal underflow and overflow.
pub const MIN_NORMAL_COORD: f64 = 1.0e-40;
/// Checked normal-range maximum coordinate/multiplier magnitude (`<= 1e40`).
pub const MAX_NORMAL_COORD: f64 = 1.0e40;
/// Checked runtime Cholesky factor magnitude floor/ceiling (`[1e-150, 1e150]` guarantees
/// `l_ki^2 in [1e-300, 1e300]`, ruling out gradual underflow and overflow in sparse Cholesky `L L^T`).
pub const MIN_NORMAL_CHOL_FACTOR: f64 = 1.0e-150;
pub const MAX_NORMAL_CHOL_FACTOR: f64 = 1.0e150;

/// Returns the smallest exact power of two `2^p >= max(1.0, max_w)` so dividing and rescaling
/// normal-range weights by `w_scale` is bit-exact with zero mantissa rounding error in IEEE-754 binary64.
#[inline]
#[must_use]
pub fn exact_pow2_weight_scale(max_w: f64) -> f64 {
    if !max_w.is_finite() || max_w <= 1.0 {
        return 1.0;
    }
    let bits = max_w.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let frac = bits & ((1_u64 << 52) - 1);
    if frac == 0 {
        max_w
    } else {
        f64::from_bits((((exp + 1) + 1023) as u64) << 52)
    }
}
/// Scale-invariant absolute zero-residual optimality gate thresholds (per unit total graph weight)
/// exclusively for exact noiseless zero-cost problems (`CertGateKind::AbsoluteZeroResidual`) where
/// relative gap is mathematically undefined; NEVER conflated with `CertGateKind::Relative5Pct`.
pub const ABS_ZERO_GAP_PER_WEIGHT: f64 = 1.0e-12;
pub const ABS_ZERO_PRIMAL_PER_WEIGHT: f64 = 1.0e-11;
/// Largest IEEE-754 binary64 value strictly <= exact decimal 5/100 (`0.05_f64.next_down()`),
pub const REL_GATE_5PCT_MAX: f64 = 0.049_999_999_999_999_996;

/// Downward-rounded total graph weight `W_total >= w_scale * (sum kappa + sum tau + sum c_ik + sum gamma)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn total_graph_weight_lb(
    n: usize,
    m: usize,
    has_gravity: bool,
    w_scale: f64,
    e_kappa: &[f64],
    e_tau: &[f64],
    ba_pairs: &[crate::se3_ldlt::BaPairFactor],
    g_gamma: &[f64],
) -> f64 {
    let mut sum_w = 0.0_f64;
    for e in 0..m {
        if e_kappa[e] > 0.0 {
            sum_w = add_down(sum_w, e_kappa[e]);
        }
        if e_tau[e] > 0.0 {
            sum_w = add_down(sum_w, e_tau[e]);
        }
    }
    for bp in ba_pairs {
        if bp.c_ik > 0.0 {
            sum_w = add_down(sum_w, bp.c_ik);
        }
    }
    if has_gravity {
        for &gam in g_gamma.iter().take(n) {
            if gam > 0.0 {
                sum_w = add_down(sum_w, gam);
            }
        }
    }
    mul_down(sum_w, w_scale).max(0.0)
}

/// Checked normal-range predicate for a nonnegative problem weight (`0.0` or in `[1e-40, 1e40]`).
#[inline]
#[must_use]
pub fn is_valid_nonneg_weight(w: f64) -> bool {
    w.is_finite() && (w == 0.0 || (MIN_NORMAL_WEIGHT..=MAX_NORMAL_WEIGHT).contains(&w))
}

/// Checked normal-range predicate for the problem normalization scale `w_scale = 2^p in [1.0, 1e40]`.
#[inline]
#[must_use]
pub fn is_valid_scale(s: f64) -> bool {
    s.is_finite()
        && (1.0..=MAX_NORMAL_WEIGHT).contains(&s)
        && (s.to_bits() & ((1_u64 << 52) - 1)) == 0
}

/// Checked normal-range predicate for coordinates, matrix entries, and multipliers
#[inline]
#[must_use]
pub fn is_valid_coord(x: f64) -> bool {
    x.is_finite() && (x == 0.0 || (MIN_NORMAL_COORD..=MAX_NORMAL_COORD).contains(&x.abs()))
}

/// Checked normal-range predicate for a 3-vector.
#[inline]
#[must_use]
pub fn is_valid_vec3(v: &Vector3<f64>) -> bool {
    is_valid_coord(v.x) && is_valid_coord(v.y) && is_valid_coord(v.z)
}

/// Checked normal-range predicate for a 3x3 matrix.
#[inline]
#[must_use]
pub fn is_valid_mat3(m: &Matrix3<f64>) -> bool {
    m.iter().all(|&v| is_valid_coord(v))
}

/// Strictly conservative upper bound on `a + b` in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn add_up(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_up()
    }
}

/// Strictly conservative lower bound on `a + b` in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn add_down(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_down()
    }
}

/// Strictly conservative upper bound on `a - b` in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn sub_up(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a
    } else if a == 0.0 {
        -b
    } else {
        (a - b).next_up()
    }
}

/// Strictly conservative lower bound on `a - b` in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn sub_down(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a
    } else if a == 0.0 {
        -b
    } else {
        (a - b).next_down()
    }
}

/// Strictly conservative upper bound on `a * b` in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn mul_up(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

/// Strictly conservative lower bound on `a * b` in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn mul_down(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_down()
    }
}

/// Strictly conservative upper bound on `a / b` (`b != 0`) in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn div_up(a: f64, b: f64) -> f64 {
    if a == 0.0 && b != 0.0 && b.is_finite() {
        0.0
    } else {
        (a / b).next_up()
    }
}

/// Strictly conservative upper bound on `sqrt(a)` (`a >= 0`) in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn sqrt_up(a: f64) -> f64 {
    if a == 0.0 {
        0.0
    } else if a < 0.0 {
        f64::NAN
    } else {
        a.sqrt().next_up()
    }
}

/// Strictly conservative lower bound on `sqrt(a)` (`a >= 0`) in exact real arithmetic `R`.
#[inline]
#[must_use]
pub fn sqrt_down(a: f64) -> f64 {
    if a <= 0.0 {
        0.0
    } else {
        a.sqrt().next_down().max(0.0)
    }
}

/// Directed-rounding upper bound on Higham (2002) `gamma_k = k * u / (1 - k * u)`.
#[inline]
#[must_use]
pub fn gamma_up(k: usize) -> f64 {
    let ku = mul_up(k as f64, UNIT_ROUNDOFF);
    if !ku.is_finite() || ku >= 1.0 {
        return f64::INFINITY;
    }
    div_up(ku, sub_down(1.0, ku))
}

/// Outwardly-rounded real interval `[lo, hi]` for rigorous directed-rounding checks (`0 B` heap).
#[derive(Debug, Clone, Copy, Default)]
pub struct Iv {
    pub lo: f64,
    pub hi: f64,
}

impl Iv {
    #[inline]
    #[must_use]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    #[must_use]
    pub fn ball(center: f64, rad: f64) -> Self {
        let r = rad.abs();
        Self {
            lo: sub_down(center, r),
            hi: add_up(center, r),
        }
    }

    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            lo: add_down(self.lo, rhs.lo),
            hi: add_up(self.hi, rhs.hi),
        }
    }

    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            lo: sub_down(self.lo, rhs.hi),
            hi: sub_up(self.hi, rhs.lo),
        }
    }

    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        let p1 = mul_down(self.lo, rhs.lo);
        let p2 = mul_down(self.lo, rhs.hi);
        let p3 = mul_down(self.hi, rhs.lo);
        let p4 = mul_down(self.hi, rhs.hi);
        let q1 = mul_up(self.lo, rhs.lo);
        let q2 = mul_up(self.lo, rhs.hi);
        let q3 = mul_up(self.hi, rhs.lo);
        let q4 = mul_up(self.hi, rhs.hi);
        Self {
            lo: p1.min(p2).min(p3).min(p4),
            hi: q1.max(q2).max(q3).max(q4),
        }
    }

    #[inline]
    #[must_use]
    pub fn sq(self) -> Self {
        if self.lo <= 0.0 && self.hi >= 0.0 {
            Self {
                lo: 0.0,
                hi: mul_up(self.lo, self.lo).max(mul_up(self.hi, self.hi)),
            }
        } else {
            Self {
                lo: mul_down(self.lo, self.lo).min(mul_down(self.hi, self.hi)),
                hi: mul_up(self.lo, self.lo).max(mul_up(self.hi, self.hi)),
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn abs_ub(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

/// Interval lower bound on `det(R)` for a 3x3 matrix `R`.
#[inline]
fn det3_lower_bound(r: &Matrix3<f64>) -> f64 {
    let a = |i: usize, j: usize| Iv::point(r[(i, j)]);
    let c0 = a(0, 0).mul(a(1, 1).mul(a(2, 2)).sub(a(1, 2).mul(a(2, 1))));
    let c1 = a(0, 1).mul(a(1, 0).mul(a(2, 2)).sub(a(1, 2).mul(a(2, 0))));
    let c2 = a(0, 2).mul(a(1, 0).mul(a(2, 1)).sub(a(1, 1).mul(a(2, 0))));
    c0.sub(c1).add(c2).lo
}

/// Rigorous directed-rounding upper bound on the exact polar-factor manifold feasibility defect
/// `delta_feas >= ||Z^feas - X_hat||_F`, optionally filling per-node rotation radii `r_dist_out`
/// and returning `(delta_feas, eta_g_ub)` so interval enclosures of `R_i^feas` and `y_g^feas`
/// can be formed with `0 B` runtime heap.
#[must_use]
pub fn compute_polar_feasibility_with_radii(
    r_hat: &[Matrix3<f64>],
    n: usize,
    has_gravity: bool,
    y_grav: Vector3<f64>,
    mut r_dist_out: Option<&mut [f64]>,
) -> Option<(f64, f64)> {
    if n > r_hat.len() {
        return None;
    }
    if let Some(ref out) = r_dist_out
        && out.len() < n
    {
        return None;
    }
    let mut sum_sq_ub = 0.0_f64;
    for (idx, rot) in r_hat.iter().enumerate().take(n) {
        if !is_valid_mat3(rot) {
            return None;
        }
        if det3_lower_bound(rot) <= 0.5 {
            return None;
        }
        let mut e_sq_ub = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                let mut dot = Iv::point(0.0);
                for k in 0..3 {
                    dot = dot.add(Iv::point(rot[(k, a)]).mul(Iv::point(rot[(k, b)])));
                }
                if a == b {
                    dot = dot.sub(Iv::point(1.0));
                }
                let ab = dot.abs_ub();
                e_sq_ub = add_up(e_sq_ub, mul_up(ab, ab));
            }
        }
        let eta_ub = sqrt_up(e_sq_ub);
        if !eta_ub.is_finite() || eta_ub >= 0.5 {
            return None;
        }
        // ||R_i - R_i^feas||_F <= eta_i / (1 + sqrt(1 - eta_i))
        let denom_lb = add_down(1.0, sqrt_down(sub_down(1.0, eta_ub)));
        if denom_lb <= 0.0 {
            return None;
        }
        let dist_ub = div_up(eta_ub, denom_lb);
        if let Some(ref mut out) = r_dist_out {
            out[idx] = dist_ub;
        }
        sum_sq_ub = add_up(sum_sq_ub, mul_up(dist_ub, dist_ub));
    }
    let mut eta_g_ub = 0.0_f64;
    if has_gravity {
        if !is_valid_vec3(&y_grav) {
            return None;
        }
        let n2 = Iv::point(y_grav.x)
            .mul(Iv::point(y_grav.x))
            .add(Iv::point(y_grav.y).mul(Iv::point(y_grav.y)))
            .add(Iv::point(y_grav.z).mul(Iv::point(y_grav.z)));
        if !n2.lo.is_finite() || !n2.hi.is_finite() || n2.lo <= 0.5 {
            return None;
        }
        let n_lo = sqrt_down(n2.lo);
        let n_hi = sqrt_up(n2.hi);
        let d_hi = if n_hi >= 1.0 {
            sub_up(n_hi, 1.0)
        } else {
            sub_up(1.0, n_hi)
        };
        let d_lo = if n_lo >= 1.0 {
            sub_up(n_lo, 1.0)
        } else {
            sub_up(1.0, n_lo)
        };
        eta_g_ub = d_hi.max(d_lo);
        sum_sq_ub = add_up(sum_sq_ub, mul_up(eta_g_ub, eta_g_ub));
    }
    let delta_feas = sqrt_up(sum_sq_ub);
    delta_feas.is_finite().then_some((delta_feas, eta_g_ub))
}

/// Rigorous directed-rounding upper bound on the exact polar-factor manifold feasibility defect
/// `delta_feas >= ||Z^feas - X_hat||_F`, where `R_i^feas = R_i (R_i^T R_i)^{-1/2} in SO(3)` and
/// `y_g^feas = y_g / ||y_g||_2 in S^2`.
#[must_use]
pub fn compute_polar_feasibility_defect(
    r_hat: &[Matrix3<f64>],
    n: usize,
    has_gravity: bool,
    y_grav: Vector3<f64>,
) -> Option<f64> {
    compute_polar_feasibility_with_radii(r_hat, n, has_gravity, y_grav, None).map(|(df, _)| df)
}

/// Directed-rounding Rump (2006) Theorem 2.3 Cholesky shift `alpha_rump` for dimension `dim`,
/// upward-rounded diagonal absolute trace `trace_abs_ub`, and maximum diagonal `max_diag`.
#[must_use]
pub fn rump_cholesky_alpha_up(dim: usize, trace_abs_ub: f64, max_diag: f64) -> f64 {
    let g = gamma_up(2 * dim + 2);
    if !g.is_finite() || g >= 1.0 {
        return f64::INFINITY;
    }
    let ratio = div_up(g, sub_down(1.0, g));
    let base = add_up(
        mul_up(ratio, trace_abs_ub),
        mul_up(mul_up(4.0, UNIT_ROUNDOFF), max_diag),
    );
    add_up(base, mul_up(2.0 * (dim as f64), ETA_SUBNORMAL))
}

/// Inputs for the directed-rounding Theorem 1A anisotropic and scalar-`mu` optimality gap bounds.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnisoGapInputs {
    pub r_max: usize,
    pub mu_lb: f64,
    pub delta_asm: f64,
    pub delta_feas: f64,
    pub b_frob_ub: f64,
    pub z_feas_frob_ub: f64,
    pub h_frob_ub: f64,
    pub h_abs_mv_frob_ub: f64,
    pub u_frob_ub: f64,
    pub r_frob_ub: f64,
    pub r_sub_err_ub: f64,
    pub bf_abs_u_frob_ub: f64,
    pub ht_plus_rt_up: f64,
}

/// Outputs of the directed-rounding Theorem 1A gap calculation (all normalized by `w_scale`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AnisoGapBounds {
    pub delta_h: f64,
    pub delta_r: f64,
    pub gap_aniso_norm: f64,
    pub gap_iso_norm: f64,
}

/// Computes the exact directed-rounding Theorem 1A anisotropic gap upper bound `gap_aniso_norm`
/// and isotropic scalar-`mu` upper bound `gap_iso_norm` from direct matvec residuals.
#[must_use]
pub fn compute_anisotropic_gap_bounds_up(inp: &AnisoGapInputs) -> AnisoGapBounds {
    if !inp.mu_lb.is_finite() || inp.mu_lb <= 0.0 || !inp.delta_feas.is_finite() {
        return AnisoGapBounds {
            delta_h: f64::INFINITY,
            delta_r: f64::INFINITY,
            gap_aniso_norm: f64::INFINITY,
            gap_iso_norm: f64::INFINITY,
        };
    }
    let gr = gamma_up(inp.r_max + 4);
    // ||H_hat - H_exact||_F <= gamma_{r_max+4} |||B||X_hat|||_F + delta_asm ||Z^feas||_F + ||B||_F delta_feas
    let delta_h = add_up(
        add_up(
            mul_up(gr, inp.h_abs_mv_frob_ub),
            mul_up(inp.delta_asm, inp.z_feas_frob_ub),
        ),
        mul_up(inp.b_frob_ub, inp.delta_feas),
    );
    // ||R_hat - R_exact||_F <= delta_H + delta_asm ||U||_F + gamma_{r_max+4} |||B_f||U|||_F + delta_rsub
    let delta_r = add_up(
        add_up(delta_h, mul_up(inp.delta_asm, inp.u_frob_ub)),
        add_up(mul_up(gr, inp.bf_abs_u_frob_ub), inp.r_sub_err_ub),
    );
    let r_tot = add_up(inp.r_frob_ub, delta_r);
    let quad_r = div_up(mul_up(r_tot, r_tot), inp.mu_lb);
    let dot_err = mul_up(add_up(delta_h, delta_r), inp.u_frob_ub);
    let gap_aniso_norm = add_up(add_up(inp.ht_plus_rt_up.max(0.0), quad_r), dot_err);

    let h_tot = add_up(inp.h_frob_ub, delta_h);
    let gap_iso_norm = div_up(mul_up(h_tot, h_tot), inp.mu_lb);

    AnisoGapBounds {
        delta_h,
        delta_r,
        gap_aniso_norm,
        gap_iso_norm,
    }
}

/// Inputs for the airtight Theorem 1B shifted quadratic gap upper bound
/// `g_norm(Z^feas) - g_norm(Z*) <= tr((Z^feas)^T M_eps^exact Z^feas)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ShiftedQuadGapInputs {
    pub r_max: usize,
    pub delta_asm: f64,
    pub delta_feas: f64,
    pub m_frob_ub: f64,
    pub z_feas_sq_ub: f64,
    pub tr_xh_mx_up: f64,
    pub w_frob_ub: f64,
    pub abs_mx_frob_ub: f64,
    pub abs_x_abs_mx_dot_up: f64,
}

/// Computes the outward-rounded Theorem 1B shifted optimality gap upper bound
/// `gap_shift_norm >= tr((Z^feas)^T M_eps^exact Z^feas) >= g_norm(Z^feas) - g_norm(Z*)`
/// whenever `M_eps^exact >= 0`. Immune to `Q - Lambda` cancellation and `C_rot` mismatch.
#[must_use]
pub fn compute_shifted_quad_gap_bound_up(inp: &ShiftedQuadGapInputs) -> f64 {
    if !inp.delta_feas.is_finite()
        || !inp.delta_asm.is_finite()
        || !inp.m_frob_ub.is_finite()
        || !inp.z_feas_sq_ub.is_finite()
        || !inp.tr_xh_mx_up.is_finite()
    {
        return f64::INFINITY;
    }
    let gr = gamma_up(inp.r_max + 4);
    let tr_err = mul_up(gr, inp.abs_x_abs_mx_dot_up);
    let tr_ub = add_up(inp.tr_xh_mx_up, tr_err);
    let mx_frob_ub = add_up(inp.w_frob_ub, mul_up(gr, inp.abs_mx_frob_ub));
    let lin_feas = mul_up(mul_up(2.0, mx_frob_ub), inp.delta_feas);
    let quad_feas = mul_up(inp.m_frob_ub, mul_up(inp.delta_feas, inp.delta_feas));
    let asm_term = mul_up(inp.delta_asm, inp.z_feas_sq_ub);
    add_up(add_up(tr_ub.max(0.0), lin_feas), add_up(quad_feas, asm_term))
}

/// Outward-rounded interval enclosure `[P_lo, P_hi]` of exact feasible primal cost `g(Z^feas)`
/// (`0 B` heap), incorporating Lemma 1 polar intervals `R_i^feas in [R_hat_i +- r_dist_i]`,
/// `y_g^feas in [y_g_hat +- eta_g_ub]`, and Stage-A Schur assembly perturbation `+- delta_schur ||Z^feas||_F^2`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[must_use]
pub fn eval_primal_interval_enclosure(
    n: usize,
    m: usize,
    has_gravity: bool,
    w_scale: f64,
    e_from: &[u16],
    e_to: &[u16],
    e_rot: &[Matrix3<f64>],
    e_trans: &[Vector3<f64>],
    e_kappa: &[f64],
    e_tau: &[f64],
    ba_pairs: &[crate::se3_ldlt::BaPairFactor],
    g_cam: &[Vector3<f64>],
    g_gamma: &[f64],
    r_hat: &[Matrix3<f64>],
    t_hat: &[Vector3<f64>],
    y_grav: Vector3<f64>,
    r_dist_ub: &[f64],
    eta_g_ub: f64,
    schur_asm_err: f64,
    z_feas_sq_ub: f64,
) -> Option<Iv> {
    if !is_valid_scale(w_scale) || r_dist_ub.len() < n {
        return None;
    }
    let r_iv = |idx: usize, a: usize, b: usize| Iv::ball(r_hat[idx][(a, b)], r_dist_ub[idx]);
    let mut norm_cost = Iv::point(0.0);

    for e in 0..m {
        let (i, j) = (usize::from(e_from[e]), usize::from(e_to[e]));
        if i >= n || j >= n || i == j {
            continue;
        }
        let kap = e_kappa[e];
        if kap > 0.0 {
            let mut d2 = Iv::point(0.0);
            for a in 0..3 {
                for b in 0..3 {
                    let mut prod = Iv::point(0.0);
                    for k in 0..3 {
                        prod = prod.add(r_iv(i, a, k).mul(Iv::point(e_rot[e][(k, b)])));
                    }
                    let diff = r_iv(j, a, b).sub(prod);
                    d2 = d2.add(diff.sq());
                }
            }
            norm_cost = norm_cost.add(Iv::point(kap).mul(d2));
        }
        let tau = e_tau[e];
        if tau > 0.0 {
            let tv = e_trans[e];
            let mut r2 = Iv::point(0.0);
            for a in 0..3 {
                let mut rt = Iv::point(0.0);
                for k in 0..3 {
                    rt = rt.add(r_iv(i, a, k).mul(Iv::point(tv[k])));
                }
                let res = Iv::point(t_hat[j][a]).sub(Iv::point(t_hat[i][a])).sub(rt);
                r2 = r2.add(res.sq());
            }
            norm_cost = norm_cost.add(Iv::point(tau).mul(r2));
        }
    }

    for bp in ba_pairs {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        if i >= n || k >= n || i == k || bp.c_ik <= 0.0 {
            continue;
        }
        let dt = [
            Iv::point(t_hat[k].x).sub(Iv::point(t_hat[i].x)),
            Iv::point(t_hat[k].y).sub(Iv::point(t_hat[i].y)),
            Iv::point(t_hat[k].z).sub(Iv::point(t_hat[i].z)),
        ];
        let dt2 = dt[0].sq().add(dt[1].sq()).add(dt[2].sq());
        let mut pair_term = Iv::point(bp.c_ik).mul(dt2);
        let mut cross_t = Iv::point(0.0);
        for a in 0..3 {
            let mut rk_q = Iv::point(0.0);
            let mut ri_p = Iv::point(0.0);
            for c in 0..3 {
                rk_q = rk_q.add(r_iv(k, a, c).mul(Iv::point(bp.q_k[c])));
                ri_p = ri_p.add(r_iv(i, a, c).mul(Iv::point(bp.p_i[c])));
            }
            cross_t = cross_t.add(dt[a].mul(rk_q.sub(ri_p)));
        }
        pair_term = pair_term.add(Iv::point(2.0).mul(cross_t));
        // For exact feasible R_i^feas, R_k^feas in SO(3): (R^feas)^T R^feas = I_3 identically,
        // so tr((R_i^feas)^T R_i^feas H_ii) = tr(H_ii) and tr((R_k^feas)^T R_k^feas H_kk) = tr(H_kk).
        let tr_h = Iv::point(bp.h_ii[(0, 0)])
            .add(Iv::point(bp.h_ii[(1, 1)]))
            .add(Iv::point(bp.h_ii[(2, 2)]))
            .add(Iv::point(bp.h_kk[(0, 0)]))
            .add(Iv::point(bp.h_kk[(1, 1)]))
            .add(Iv::point(bp.h_kk[(2, 2)]));
        pair_term = pair_term.add(tr_h);
        // -2 tr((R_i^feas)^T R_k^feas S_ik^T) = -2 sum_{a,b,c} R_i(a,b) R_k(a,c) S_ik(b,c)
        let mut cross_r = Iv::point(0.0);
        for b in 0..3 {
            for c in 0..3 {
                let mut dot = Iv::point(0.0);
                for a in 0..3 {
                    dot = dot.add(r_iv(i, a, b).mul(r_iv(k, a, c)));
                }
                cross_r = cross_r.add(dot.mul(Iv::point(bp.s_ik[(b, c)])));
            }
        }
        pair_term = pair_term.sub(Iv::point(2.0).mul(cross_r));
        norm_cost = norm_cost.add(pair_term);
    }

    if has_gravity {
        let yg = [
            Iv::ball(y_grav.x, eta_g_ub),
            Iv::ball(y_grav.y, eta_g_ub),
            Iv::ball(y_grav.z, eta_g_ub),
        ];
        for i in 0..n {
            let gam = g_gamma[i];
            if gam > 0.0 {
                let gc = g_cam[i];
                let mut g2 = Iv::point(0.0);
                for a in 0..3 {
                    let mut rg = Iv::point(0.0);
                    for c in 0..3 {
                        rg = rg.add(r_iv(i, a, c).mul(Iv::point(gc[c])));
                    }
                    g2 = g2.add(rg.sub(yg[a]).sq());
                }
                norm_cost = norm_cost.add(Iv::point(gam).mul(g2));
            }
        }
    }

    if schur_asm_err > 0.0 && z_feas_sq_ub.is_finite() {
        let schur_pad = mul_up(schur_asm_err, z_feas_sq_ub);
        norm_cost = Iv {
            lo: sub_down(norm_cost.lo, schur_pad),
            hi: add_up(norm_cost.hi, schur_pad),
        };
    }
    let scaled = Iv::point(w_scale).mul(norm_cost);
    if !scaled.lo.is_finite() || !scaled.hi.is_finite() {
        return None;
    }
    if ba_pairs.is_empty() && schur_asm_err == 0.0 {
        if scaled.hi < 0.0 {
            return None;
        }
        Some(Iv {
            lo: scaled.lo.max(0.0),
            hi: scaled.hi.max(0.0),
        })
    } else {
        Some(scaled)
    }
}
