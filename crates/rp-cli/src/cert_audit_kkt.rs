//! Standalone directed-rounding interval enclosures for:
//!  1) complete feasible-point 6-DoF Riemannian KKT stationarity `[kkt_lb, kkt_ub]` over Lemma 1
//!
//! All checks execute under `#![forbid(unsafe_code)]`.

use std::collections::HashSet;
use std::fmt;

use nalgebra::{Matrix3, Vector3};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use crate::cert_audit::{WireCertBaBundle, arr_to_mat3, arr_to_vec3};
use crate::cert_audit_asm::IndepPolarEncl;
use crate::cert_audit_ldlt::{IndIv, dn_div, dn_sqrt, dn_sub, up_add, up_div, up_mul, up_sqrt};

#[inline]
fn iv_pt(x: f64) -> IndIv {
    IndIv(x, x)
}

#[inline]
fn iv_neg(v: IndIv) -> IndIv {
    IndIv(-v.1, -v.0)
}

#[derive(Clone, Copy)]
enum JsonExpect {
    RootObject,
    ObjectOnly,
    ObjectArray,
    Any,
}

struct StrictJsonSeed(JsonExpect);

impl<'de> DeserializeSeed<'de> for StrictJsonSeed {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictJsonVisitor(self.0))
    }
}

struct StrictJsonVisitor(JsonExpect);

impl<'de> Visitor<'de> for StrictJsonVisitor {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            JsonExpect::RootObject | JsonExpect::ObjectOnly => {
                f.write_str("a JSON object with unique keys")
            }
            JsonExpect::ObjectArray => f.write_str("a JSON array of objects with unique keys"),
            JsonExpect::Any => f.write_str("any valid JSON value with unique object keys"),
        }
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        match self.0 {
            JsonExpect::Any => Ok(()),
            _ => Err(E::custom("expected JSON object/array, got boolean")),
        }
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        match self.0 {
            JsonExpect::Any => Ok(()),
            _ => Err(E::custom("expected JSON object/array, got integer")),
        }
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        match self.0 {
            JsonExpect::Any => Ok(()),
            _ => Err(E::custom("expected JSON object/array, got unsigned integer")),
        }
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        match self.0 {
            JsonExpect::Any => Ok(()),
            _ => Err(E::custom("expected JSON object/array, got float")),
        }
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        match self.0 {
            JsonExpect::Any => Ok(()),
            _ => Err(E::custom("expected JSON object/array, got string")),
        }
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        match self.0 {
            JsonExpect::Any => Ok(()),
            _ => Err(E::custom("expected JSON object/array, got null")),
        }
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        match self.0 {
            JsonExpect::RootObject | JsonExpect::ObjectOnly => {
                return Err(de::Error::custom(
                    "positional JSON array rejected where object is required",
                ));
            }
            JsonExpect::ObjectArray => {
                while seq.next_element_seed(StrictJsonSeed(JsonExpect::ObjectOnly))?.is_some() {}
            }
            JsonExpect::Any => {
                while seq.next_element_seed(StrictJsonSeed(JsonExpect::Any))?.is_some() {}
            }
        }
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        if matches!(self.0, JsonExpect::ObjectArray) {
            return Err(de::Error::custom("expected JSON array of objects, got object"));
        }
        let mut seen: HashSet<String> = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(de::Error::custom(format!("duplicate JSON object key '{key}'")));
            }
            let child_expect = if matches!(self.0, JsonExpect::RootObject)
                && (key == "edges" || key == "ba_pairs")
            {
                JsonExpect::ObjectArray
            } else {
                JsonExpect::Any
            };
            map.next_value_seed(StrictJsonSeed(child_expect))?;
        }
        Ok(())
    }
}

/// Parses a certificate bundle JSON strictly: rejects positional arrays for the root bundle,
/// edges, or BA pairs, rejects duplicate keys (known OR unknown) at any depth, rejects unknown
pub(crate) fn parse_strict_wire_bundle_json(raw: &str) -> Result<WireCertBaBundle, String> {
    let mut de = serde_json::Deserializer::from_str(raw);
    StrictJsonSeed(JsonExpect::RootObject)
        .deserialize(&mut de)
        .map_err(|e| format!("strict wire JSON guard rejected input: {e}"))?;
    de.end()
        .map_err(|e| format!("trailing bytes after JSON object: {e}"))?;
    serde_json::from_str::<WireCertBaBundle>(raw)
        .map_err(|e| format!("wire bundle typed deserialization failed: {e}"))
}

#[inline]
fn single_rot_polar_radius(r: &Matrix3<f64>) -> Option<f64> {
    use crate::cert_audit_ldlt::{dn_add, ind_valid_coord};
    if !r.iter().all(|&v| ind_valid_coord(v)) {
        return None;
    }
    let iv = |i: usize, j: usize| IndIv(r[(i, j)], r[(i, j)]);
    let det_lo = iv(0, 0)
        .mul(iv(1, 1).mul(iv(2, 2)).sub(iv(1, 2).mul(iv(2, 1))))
        .sub(iv(0, 1).mul(iv(1, 0).mul(iv(2, 2)).sub(iv(1, 2).mul(iv(2, 0)))))
        .add(iv(0, 2).mul(iv(1, 0).mul(iv(2, 1)).sub(iv(1, 1).mul(iv(2, 0)))))
        .0;
    if det_lo <= 0.5 {
        return None;
    }
    let mut e2 = 0.0_f64;
    for a in 0..3 {
        for c in 0..3 {
            let mut d = iv_pt(0.0);
            for k in 0..3 {
                d = d.add(iv(k, a).mul(iv(k, c)));
            }
            if a == c {
                d = d.sub(iv_pt(1.0));
            }
            let ab = d.0.abs().max(d.1.abs());
            e2 = up_add(e2, up_mul(ab, ab));
        }
    }
    let eta = up_sqrt(e2);
    if !eta.is_finite() || eta >= 0.5 {
        return None;
    }
    let denom = dn_add(1.0, dn_sqrt(dn_sub(1.0, eta)));
    let dist = up_div(eta, denom);
    dist.is_finite().then_some(dist)
}

#[allow(clippy::type_complexity, clippy::needless_range_loop)]
fn accum_indep_grad_iv(
    b: &WireCertBaBundle,
    r_hat: &[Matrix3<f64>],
    r_rad: Option<&[f64]>,
    eta_g_ub: f64,
) -> (Vec<[[IndIv; 3]; 3]>, Vec<[IndIv; 3]>, [IndIv; 3], IndIv) {
    let n = b.n;
    let mut grad_y = vec![[[iv_pt(0.0); 3]; 3]; n];
    let mut grad_t = vec![[iv_pt(0.0); 3]; n];
    let r_iv = |idx: usize, a: usize, c: usize| match r_rad {
        Some(rads) => IndIv::ball(r_hat[idx][(a, c)], rads[idx]),
        None => iv_pt(r_hat[idx][(a, c)]),
    };

    for e in &b.edges {
        let (i, j) = (usize::from(e.i), usize::from(e.j));
        if i >= n || j >= n || i == j {
            continue;
        }
        if e.kappa > 0.0 {
            let ki = iv_pt(e.kappa);
            let rm = e.rot;
            let mut rrt = [[iv_pt(0.0); 3]; 3];
            for (r, rrt_row) in rrt.iter_mut().enumerate() {
                for (c, rrt_cell) in rrt_row.iter_mut().enumerate() {
                    let mut s = iv_pt(0.0);
                    for l in 0..3 {
                        s = s.add(iv_pt(rm[r][l]).mul(iv_pt(rm[c][l])));
                    }
                    *rrt_cell = s;
                }
            }
            for (r, rrt_row) in rrt.iter().enumerate() {
                for c in 0..3 {
                    let (mut si, mut sj) = (iv_pt(0.0), iv_pt(0.0));
                    for l in 0..3 {
                        si = si.add(rrt_row[l].mul(r_iv(i, c, l)));
                        si = si.sub(iv_pt(rm[r][l]).mul(r_iv(j, c, l)));
                        sj = sj.add(iv_pt(rm[l][r]).mul(r_iv(i, c, l)));
                    }
                    grad_y[i][r][c] = grad_y[i][r][c].add(ki.mul(si));
                    grad_y[j][r][c] = grad_y[j][r][c].add(ki.mul(r_iv(j, c, r).sub(sj)));
                }
            }
        }
        if e.tau > 0.0 {
            let ti = iv_pt(e.tau);
            let tv = e.trans;
            let (t_i, t_j) = (b.t_hat[i], b.t_hat[j]);
            for a in 0..3 {
                let mut rt = iv_pt(0.0);
                for l in 0..3 {
                    rt = rt.add(r_iv(i, a, l).mul(iv_pt(tv[l])));
                }
                let res = iv_pt(t_j[a]).sub(iv_pt(t_i[a])).sub(rt);
                let tr = ti.mul(res);
                let neg_tr = iv_neg(tr);
                grad_t[i][a] = grad_t[i][a].add(neg_tr);
                grad_t[j][a] = grad_t[j][a].add(tr);
                for r in 0..3 {
                    grad_y[i][r][a] = grad_y[i][r][a].add(iv_pt(tv[r]).mul(neg_tr));
                }
            }
        }
    }

    for bp in &b.ba_pairs {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        if i >= n || k >= n || i == k || bp.c_ik <= 0.0 {
            continue;
        }
        let ci = iv_pt(bp.c_ik);
        let mut dt = [iv_pt(0.0); 3];
        for a in 0..3 {
            dt[a] = iv_pt(b.t_hat[k][a]).sub(iv_pt(b.t_hat[i][a]));
            let (mut rkq, mut rip) = (iv_pt(0.0), iv_pt(0.0));
            for l in 0..3 {
                rkq = rkq.add(r_iv(k, a, l).mul(iv_pt(bp.q_k[l])));
                rip = rip.add(r_iv(i, a, l).mul(iv_pt(bp.p_i[l])));
            }
            let gt = ci.mul(dt[a]).add(rkq.sub(rip));
            grad_t[i][a] = grad_t[i][a].add(iv_neg(gt));
            grad_t[k][a] = grad_t[k][a].add(gt);
        }
        for r in 0..3 {
            for c in 0..3 {
                let mut si = iv_pt(-bp.p_i[r]).mul(dt[c]);
                let mut sk = iv_pt(bp.q_k[r]).mul(dt[c]);
                for l in 0..3 {
                    si = si.add(iv_pt(bp.h_ii[r][l]).mul(r_iv(i, c, l)));
                    si = si.sub(iv_pt(bp.s_ik[r][l]).mul(r_iv(k, c, l)));
                    sk = sk.add(iv_pt(bp.h_kk[r][l]).mul(r_iv(k, c, l)));
                    sk = sk.sub(iv_pt(bp.s_ik[l][r]).mul(r_iv(i, c, l)));
                }
                grad_y[i][r][c] = grad_y[i][r][c].add(si);
                grad_y[k][r][c] = grad_y[k][r][c].add(sk);
            }
        }
    }

    let mut g_sum = [iv_pt(0.0); 3];
    let mut sum_gam = iv_pt(0.0);
    if b.has_gravity {
        let yg_iv = [
            if r_rad.is_some() { IndIv::ball(b.y_grav[0], eta_g_ub) } else { iv_pt(b.y_grav[0]) },
            if r_rad.is_some() { IndIv::ball(b.y_grav[1], eta_g_ub) } else { iv_pt(b.y_grav[1]) },
            if r_rad.is_some() { IndIv::ball(b.y_grav[2], eta_g_ub) } else { iv_pt(b.y_grav[2]) },
        ];
        for i in 0..n {
            let gam = b.g_gamma[i];
            if gam <= 0.0 {
                continue;
            }
            let (gi, gc) = (iv_pt(gam), b.g_cam[i]);
            sum_gam = sum_gam.add(gi);
            let mut diff = [iv_pt(0.0); 3];
            for a in 0..3 {
                let mut rg = iv_pt(0.0);
                for l in 0..3 {
                    rg = rg.add(r_iv(i, a, l).mul(iv_pt(gc[l])));
                }
                g_sum[a] = g_sum[a].add(gi.mul(rg));
                diff[a] = rg.sub(yg_iv[a]);
            }
            for r in 0..3 {
                for (c, &dc) in diff.iter().enumerate() {
                    grad_y[i][r][c] = grad_y[i][r][c].add(gi.mul(iv_pt(gc[r]).mul(dc)));
                }
            }
        }
    }
    (grad_y, grad_t, g_sum, sum_gam)
}

/// Rigorous outward-rounded interval enclosure `[fg_lo, fg_hi]` of `||(M Z_hat)_free||_F`
#[allow(clippy::needless_range_loop, clippy::float_cmp)]
pub(crate) fn compute_independent_free_grad_frob_interval(b: &WireCertBaBundle) -> (f64, f64) {
    let n = b.n;
    let r_hat: Vec<Matrix3<f64>> = b.r_hat.iter().copied().map(arr_to_mat3).collect();
    let (grad_y, grad_t, g_sum, sum_gam) = accum_indep_grad_iv(b, &r_hat, None, 0.0);
    let mut fg_sq = iv_pt(0.0);
    for i in 1..n {
        for a in 0..3 {
            fg_sq = fg_sq.add(grad_t[i][a].sq());
        }
        let ri = r_hat[i];
        let lam = b.lambda_r[i];
        for r in 0..3 {
            for c in 0..3 {
                let mut lr = iv_pt(0.0);
                for l in 0..3 {
                    let lam_sym = if lam[r][l] == lam[l][r] {
                        iv_pt(lam[r][l])
                    } else {
                        iv_pt(lam[r][l]).add(iv_pt(lam[l][r])).mul(iv_pt(0.5))
                    };
                    lr = lr.add(lam_sym.mul(iv_pt(ri[(c, l)])));
                }
                fg_sq = fg_sq.add(grad_y[i][r][c].sub(lr).sq());
            }
        }
    }
    if b.has_gravity {
        let coef = sum_gam.sub(iv_pt(b.lambda_g));
        for (a, &gs) in g_sum.iter().enumerate() {
            fg_sq = fg_sq.add(coef.mul(iv_pt(b.y_grav[a])).sub(gs).sq());
        }
    }
    (dn_sqrt(fg_sq.0.max(0.0)), up_sqrt(fg_sq.1.max(0.0)))
}

/// Computes a rigorous outward-rounded real interval `[kkt_lb, kkt_ub]` enclosing the exact
/// feasible-point 6-DoF stationarity RMS `KKT_6D(Z^feas)` over Lemma 1 polar/gravity balls
/// plus Stage-A Schur gradient allowance `2 * delta_schur * ||Z^feas||_F / sqrt(dof)`
#[allow(clippy::needless_range_loop)]
pub(crate) fn compute_independent_kkt_interval(
    b: &WireCertBaBundle,
    polar: Option<&IndepPolarEncl>,
    schur_err: f64,
    z_feas_sq_ub: f64,
    r_override: Option<(usize, Matrix3<f64>)>,
) -> (f64, f64) {
    let Some(pol) = polar else {
        return (0.0, f64::INFINITY);
    };
    if !pol.delta_feas.is_finite()
        || !pol.eta_g_ub.is_finite()
        || !schur_err.is_finite()
        || !z_feas_sq_ub.is_finite()
        || pol.r_dist_ub.len() < b.n
    {
        return (0.0, f64::INFINITY);
    }
    let n = b.n;
    let mut r_hat: Vec<Matrix3<f64>> = b.r_hat.iter().copied().map(arr_to_mat3).collect();
    let mut r_rads: Vec<f64> = pol.r_dist_ub[..n].to_vec();
    if let Some((idx, r_bad)) = r_override
        && idx < n
    {
        r_hat[idx] = r_bad;
        let Some(d_bad) = single_rot_polar_radius(&r_bad) else {
            return (0.0, f64::INFINITY);
        };
        r_rads[idx] = d_bad;
    }
    let (grad_y, grad_t, g_sum, _) = accum_indep_grad_iv(b, &r_hat, Some(&r_rads), pol.eta_g_ub);

    let mut kkt_sq = iv_pt(0.0);
    if b.has_gravity {
        let yg_iv = [
            IndIv::ball(b.y_grav[0], pol.eta_g_ub),
            IndIv::ball(b.y_grav[1], pol.eta_g_ub),
            IndIv::ball(b.y_grav[2], pol.eta_g_ub),
        ];
        let mut dot_yg = iv_pt(0.0);
        for (a, &gs) in g_sum.iter().enumerate() {
            dot_yg = dot_yg.add(yg_iv[a].mul(gs));
        }
        let mut gtan_sq = iv_pt(0.0);
        for (a, &gs) in g_sum.iter().enumerate() {
            let ta = gs.sub(yg_iv[a].mul(dot_yg));
            gtan_sq = gtan_sq.add(ta.sq());
        }
        kkt_sq = kkt_sq.add(iv_pt(4.0).mul(gtan_sq));
    }

    for i in 0..n {
        let (ri, di) = (r_hat[i], r_rads[i]);
        let mut a_mat = [[iv_pt(0.0); 3]; 3];
        for (r, a_row) in a_mat.iter_mut().enumerate() {
            for (c, a_cell) in a_row.iter_mut().enumerate() {
                let mut s = iv_pt(0.0);
                for l in 0..3 {
                    s = s.add(grad_y[i][r][l].mul(IndIv::ball(ri[(l, c)], di)));
                }
                *a_cell = s;
            }
        }
        let s01 = a_mat[0][1].sub(a_mat[1][0]).mul(iv_pt(0.5));
        let s02 = a_mat[0][2].sub(a_mat[2][0]).mul(iv_pt(0.5));
        let s12 = a_mat[1][2].sub(a_mat[2][1]).mul(iv_pt(0.5));
        let s2 = s01.sq().add(s02.sq()).add(s12.sq());
        kkt_sq = kkt_sq.add(iv_pt(8.0).mul(s2));
        if i > 0 {
            let gt2 = grad_t[i][0]
                .sq()
                .add(grad_t[i][1].sq())
                .add(grad_t[i][2].sq());
            kkt_sq = kkt_sq.add(iv_pt(4.0).mul(gt2));
        }
    }

    let dof = ((6 * n).saturating_sub(3) + if b.has_gravity { 2 } else { 0 }).max(1) as f64;
    let mut lo = dn_sqrt(dn_div(kkt_sq.0.max(0.0), dof).max(0.0));
    let mut hi = up_sqrt(up_div(kkt_sq.1.max(0.0), dof));
    if schur_err > 0.0 {
        let pad = up_div(
            up_mul(2.0, up_mul(schur_err, up_sqrt(z_feas_sq_ub))),
            dn_sqrt(dof),
        );
        lo = dn_sub(lo, pad).max(0.0);
        hi = up_add(hi, pad);
    }
    (lo, hi)
}

pub(crate) struct IndepPrimalKkt {
    pub primal_orig: f64,
    pub kkt_lb: f64,
    pub kkt_ub: f64,
    pub kkt_frob: f64,
    pub free_grad_frob_ub: f64,
}

pub(crate) fn compute_independent_primal_and_kkt(
    b: &WireCertBaBundle,
    polar: Option<&IndepPolarEncl>,
    schur_err: f64,
    z_feas_sq_ub: f64,
    r_override: Option<(usize, Matrix3<f64>)>,
) -> IndepPrimalKkt {
    let n = b.n;
    let mut r_hat: Vec<Matrix3<f64>> = b.r_hat.iter().copied().map(arr_to_mat3).collect();
    if let Some((idx, r_bad)) = r_override
        && idx < n
    {
        r_hat[idx] = r_bad;
    }
    let t_hat: Vec<Vector3<f64>> = b.t_hat.iter().copied().map(arr_to_vec3).collect();
    let y_g = arr_to_vec3(b.y_grav);

    let mut cost = 0.0_f64;
    let mut grad_y = vec![Matrix3::<f64>::zeros(); n];
    let mut grad_t = vec![Vector3::<f64>::zeros(); n];
    for e in &b.edges {
        let (i, j) = (usize::from(e.i), usize::from(e.j));
        let r_ij = arr_to_mat3(e.rot);
        let t_ij = arr_to_vec3(e.trans);
        if e.kappa > 0.0 {
            let diff = r_hat[j] - r_hat[i] * r_ij;
            cost += e.kappa * diff.norm_squared();
            let rrt = r_ij * r_ij.transpose();
            grad_y[i] += (rrt * r_hat[i].transpose() - r_ij * r_hat[j].transpose()) * e.kappa;
            grad_y[j] += (r_hat[j].transpose() - r_ij.transpose() * r_hat[i].transpose()) * e.kappa;
        }
        if e.tau > 0.0 {
            let res = t_hat[j] - t_hat[i] - r_hat[i] * t_ij;
            cost += e.tau * res.norm_squared();
            grad_y[i] -= (t_ij * res.transpose()) * e.tau;
            grad_t[i] -= res * e.tau;
            grad_t[j] += res * e.tau;
        }
    }
    for bp in &b.ba_pairs {
        let (i, k) = (usize::from(bp.i), usize::from(bp.k));
        let (p_i, q_k) = (arr_to_vec3(bp.p_i), arr_to_vec3(bp.q_k));
        let (s_ik, h_ii, h_kk) = (
            arr_to_mat3(bp.s_ik),
            arr_to_mat3(bp.h_ii),
            arr_to_mat3(bp.h_kk),
        );
        let dt = t_hat[k] - t_hat[i];
        cost += bp.c_ik * dt.norm_squared()
            + 2.0 * dt.dot(&(r_hat[k] * q_k - r_hat[i] * p_i))
            + (r_hat[i].transpose() * r_hat[i] * h_ii).trace()
            + (r_hat[k].transpose() * r_hat[k] * h_kk).trace()
            - 2.0 * (r_hat[i].transpose() * r_hat[k] * s_ik.transpose()).trace();
        grad_y[i] +=
            h_ii * r_hat[i].transpose() - s_ik * r_hat[k].transpose() - p_i * dt.transpose();
        grad_y[k] += h_kk * r_hat[k].transpose() - s_ik.transpose() * r_hat[i].transpose()
            + q_k * dt.transpose();
        let gt = dt * bp.c_ik + (r_hat[k] * q_k - r_hat[i] * p_i);
        grad_t[i] -= gt;
        grad_t[k] += gt;
    }
    let mut g_sum = Vector3::<f64>::zeros();
    let mut sum_gamma = 0.0_f64;
    if b.has_gravity {
        for i in 0..n {
            let gam = b.g_gamma[i];
            if gam > 0.0 {
                let gi = arr_to_vec3(b.g_cam[i]);
                let rg = r_hat[i] * gi;
                cost += gam * (rg - y_g).norm_squared();
                grad_y[i] += (gi * (rg - y_g).transpose()) * gam;
                g_sum += rg * gam;
                sum_gamma += gam;
            }
        }
    }
    let mut kkt_frob_sq = 0.0_f64;
    for i in 0..n {
        let lam = arr_to_mat3(b.lambda_r[i]);
        let lam_sym = 0.5 * (lam + lam.transpose());
        let y_resid = grad_y[i] - lam_sym * r_hat[i].transpose();
        kkt_frob_sq += y_resid.norm_squared();
        if i > 0 {
            kkt_frob_sq += grad_t[i].norm_squared();
        }
    }
    if b.has_gravity {
        let g_resid = (sum_gamma - b.lambda_g) * y_g - g_sum;
        kkt_frob_sq += g_resid.norm_squared();
    }
    let primal_orig = cost * b.w_scale;
    let (kkt_lb, kkt_ub) = compute_independent_kkt_interval(b, polar, schur_err, z_feas_sq_ub, r_override);
    let (_, free_grad_frob_ub) = compute_independent_free_grad_frob_interval(b);
    IndepPrimalKkt {
        primal_orig,
        kkt_lb,
        kkt_ub,
        kkt_frob: kkt_frob_sq.sqrt(),
        free_grad_frob_ub,
    }
}
