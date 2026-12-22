//! Dedicated B3 (PCM/Arc) & B4 (4+6-DoF `L D L^T` Spectral vs. Residual Ablated) penetration
//! stress audit + Classical 16x9-bit LSH/rBRIEF vs. `NeuroPlaceNet` place-recognition comparison.
//!
//! Natural perceptual-aliasing loops on held-out flights are 100% intercepted by B1+B2, leaving
//! B3 and B4 with zero natural FP exposure. This module evaluates BOTH gross (`1.15-1.65 m`,
//! `16-24 deg`) and subtle (`0.40-0.65 m`, `6-10 deg`) forged loops injected on the clean
//! closed-loop flight pose graph (`pg_closed`), strictly separating:
//! - `B4-Spectral-Only`: pure 4+6-DoF `L D L^T` certificate pruning (zero residual threshold)
//! - `B4-Residual-Only`: pure edge-residual threshold pruning (zero `L D L^T`)
//! - `B4-Combined`: joint 4+6-DoF `L D L^T` + edge-residual pruning.

use std::time::Instant;

use nalgebra::Vector3;
use rp_domain::{FrameId, Pose3, StampedPose, so3_exp};
use rp_eval::{associate_by_timestamp, evaluate_trajectory};
use rp_vision::{CertSe3Certifier, NekoDualCertifier, PcmLoopFilter, PlaceKeyframe, PoseGraph};
use serde::Serialize;

#[derive(Debug, Clone, Copy, Default, Serialize)]
#[allow(clippy::struct_field_names)]
pub struct ClassicalLshComparison {
    pub lsh_proposals_emitted: usize,
    pub lsh_true_revisits: usize,
    pub lsh_hallucinations: usize,
    pub lsh_grey_zone: usize,
    pub lsh_raw_precision_pct: f64,
    pub lsh_mean_query_us: f64,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct B3B4StressSummary {
    pub b3_forged_injected: usize,
    pub b3_blocked_pcm_arc: usize,
    pub b3_block_rate_pct: f64,
    pub b4_forged_injected: usize,
    pub b4_blocked_spectral_only: usize,
    pub b4_spectral_only_rate_pct: f64,
    pub b4_blocked_residual_only: usize,
    pub b4_residual_only_rate_pct: f64,
    pub b4_blocked_ldlt: usize,
    pub b4_accepted_forged: usize,
    pub b4_block_rate_pct: f64,
    pub pre_attack_ate_m: f64,
    pub b4_unguarded_attack_ate_m: f64,
    pub b4_spectral_only_post_ate_m: f64,
    pub b4_residual_only_post_ate_m: f64,
    pub b4_guarded_post_ate_m: f64,
    pub subtle_forged_injected: usize,
    pub subtle_blocked_spectral_only: usize,
    pub subtle_blocked_residual_only: usize,
    pub subtle_blocked_combined: usize,
    pub subtle_unguarded_ate_m: f64,
    pub subtle_combined_post_ate_m: f64,
}

#[derive(Debug, Clone, Copy)]
enum B4Mode {
    SpectralOnly,
    ResidualOnly,
    Combined,
}

fn eval_pg_ate(pg: &PoseGraph, t_b_r0: Pose3, gt_all: &[StampedPose]) -> f64 {
    let nodes = pg.nodes_slice();
    let t_r0_b = t_b_r0.inverse();
    let mut est = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        est.push(StampedPose {
            timestamp: node.timestamp,
            frame_id: FrameId::new(i as u64),
            pose: t_b_r0.compose(&node.t_wc).compose(&t_r0_b),
        });
    }
    let assoc = associate_by_timestamp(&est, gt_all, 35_000_000);
    evaluate_trajectory(&assoc, 1).map_or(0.0, |r| r.ate_se3.rmse_m)
}

fn forge_biased_loop(p_old: Pose3, p_cur: Pose3, k: usize, subtle: bool) -> Pose3 {
    let true_rel = p_old.inverse().compose(&p_cur);
    let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    let (yaw_deg, shift_m, lat_m, vert_m, tilt) = if subtle {
        (
            6.5 + 1.2 * ((k % 4) as f64),
            0.42 + 0.08 * ((k % 3) as f64),
            0.18,
            0.06,
            0.015,
        )
    } else {
        (
            16.0 + 2.5 * ((k % 4) as f64),
            1.15 + 0.25 * ((k % 3) as f64),
            0.55,
            0.18,
            0.04,
        )
    };
    let r_bias = so3_exp(Vector3::new(
        tilt * sign,
        -0.75 * tilt * sign,
        sign * yaw_deg.to_radians(),
    ));
    let t_bias = Vector3::new(shift_m * sign, lat_m * (-sign), vert_m * sign);
    let bias = Pose3::from_rotation_matrix_and_translation(r_bias, t_bias)
        .unwrap_or_else(|_| Pose3::identity());
    true_rel.compose(&bias)
}

fn run_b4_mode(
    pg_base: &PoseGraph,
    forged_edges: &[(usize, usize, Pose3)],
    mode: B4Mode,
    dual: &mut NekoDualCertifier,
    se3: &mut CertSe3Certifier,
    t_b_r0: Pose3,
    gt_all: &[StampedPose],
) -> (usize, usize, f64) {
    let mut active_forged: Vec<(usize, usize, Pose3)> = forged_edges.to_vec();
    let mut blocked = 0_usize;
    let mut pg_guarded;
    loop {
        pg_guarded = pg_base.clone();
        for &(old_pg, cur_pg, t_forged) in &active_forged {
            let _ = pg_guarded.add_edge(old_pg, cur_pg, t_forged, 260.0, 140.0, true);
        }
        if !active_forged.is_empty() {
            let _ = pg_guarded.optimize(64);
        }
        if active_forged.is_empty() {
            break;
        }
        let mut worst = None;
        let mut worst_score = 0.0_f64;
        for (idx, &(old_pg, cur_pg, t_forged)) in active_forged.iter().enumerate() {
            if let (Some(po), Some(pc)) =
                (pg_guarded.node_pose(old_pg), pg_guarded.node_pose(cur_pg))
            {
                let est_rel = po.inverse().compose(&pc);
                let res = est_rel.inverse().compose(&t_forged);
                let et = res.translation().norm();
                let er = res.rotation_error_rad(&Pose3::identity());
                let score = et + 2.0 * er;
                if score > worst_score {
                    worst_score = score;
                    worst = Some((idx, et, er));
                }
            }
        }
        let res_trigger = worst.is_some_and(|(_, et, er)| et > 0.35 || er > 0.085);
        let need_prune = match mode {
            B4Mode::ResidualOnly => res_trigger,
            B4Mode::SpectralOnly => {
                !dual
                    .certify_pose_graph(&pg_guarded)
                    .certified_global_optimal
                    || !se3.certify_pose_graph(&pg_guarded).certified_global_optimal
            }
            B4Mode::Combined => {
                res_trigger
                    || !dual
                        .certify_pose_graph(&pg_guarded)
                        .certified_global_optimal
                    || !se3.certify_pose_graph(&pg_guarded).certified_global_optimal
            }
        };
        if !need_prune {
            break;
        }
        if let Some((wi, _, _)) = worst {
            active_forged.remove(wi);
            blocked += 1;
        } else {
            break;
        }
    }
    let post_ate = eval_pg_ate(&pg_guarded, t_b_r0, gt_all);
    (blocked, active_forged.len(), post_ate)
}

/// Benchmarks classical 16x9-bit IDF-weighted LSH/rBRIEF top-1 proposals on the exact same
/// keyframe stream and GT thresholds (`<=2.5 m` TP, `>3.0 m` hallucination, `min_gap=25`).
#[must_use]
pub fn evaluate_classical_lsh_baseline(
    kfs: &[PlaceKeyframe],
    kf_gt: &[Option<Pose3>],
    pg_ref: &PoseGraph,
) -> ClassicalLshComparison {
    const TABLES: usize = 16;
    const BUCKETS: usize = 512;
    const MASK: usize = BUCKETS - 1;
    let mut inverted: Vec<Vec<u16>> = vec![Vec::new(); TABLES * BUCKETS];
    let mut votes = vec![0_u32; kfs.len().max(1)];
    let mut emitted = 0_usize;
    let mut tp = 0_usize;
    let mut hal = 0_usize;
    let mut grey = 0_usize;
    let mut query_ns = 0_u128;
    let mut query_calls = 0_usize;

    for (idx, kf) in kfs.iter().enumerate() {
        let cur_pg = usize::from(kf.pg_node_idx);
        let fc = usize::from(kf.feat_count).min(kf.feats.len());
        if idx >= 25 && fc > 0 {
            let t0 = Instant::now();
            votes[..idx].fill(0);
            for f in &kf.feats[..fc] {
                let words = f.desc.0;
                for t in 0..TABLES {
                    let word = words[t >> 2];
                    let shift = (t & 3) * 16;
                    let b = (((word >> shift) as usize) & MASK) + t * BUCKETS;
                    let bucket = &inverted[b];
                    if bucket.len() > 256 {
                        continue;
                    }
                    let w_idf = (256_u32 / ((bucket.len() as u32) + 1)).clamp(1, 32);
                    for &old_idx in bucket {
                        votes[usize::from(old_idx)] += w_idf;
                    }
                }
            }
            let mut best_old = usize::MAX;
            let mut best_v = 0_u32;
            for (oi, &v) in votes[..idx].iter().enumerate() {
                let old_pg = usize::from(kfs[oi].pg_node_idx);
                if cur_pg < old_pg + 25 {
                    continue;
                }
                if v > best_v {
                    best_v = v;
                    best_old = oi;
                }
            }
            query_ns += t0.elapsed().as_nanos();
            query_calls += 1;
            if best_old != usize::MAX && best_v >= 120 {
                emitted += 1;
                let old_pg = usize::from(kfs[best_old].pg_node_idx);
                let dist = if let (Some(g1), Some(g2)) = (
                    kf_gt.get(old_pg).copied().flatten(),
                    kf_gt.get(cur_pg).copied().flatten(),
                ) {
                    g1.translation_error_m(&g2)
                } else {
                    let p1 = pg_ref.node_pose(old_pg).unwrap_or_else(Pose3::identity);
                    let p2 = pg_ref.node_pose(cur_pg).unwrap_or_else(Pose3::identity);
                    p1.translation_error_m(&p2)
                };
                if dist <= 2.5 {
                    tp += 1;
                } else if dist > 3.0 {
                    hal += 1;
                } else {
                    grey += 1;
                }
            }
        }
        for f in &kf.feats[..fc] {
            let words = f.desc.0;
            for t in 0..TABLES {
                let word = words[t >> 2];
                let shift = (t & 3) * 16;
                let b = (((word >> shift) as usize) & MASK) + t * BUCKETS;
                inverted[b].push(idx as u16);
            }
        }
    }
    let raw_prec = if tp + hal > 0 {
        100.0 * (tp as f64) / ((tp + hal) as f64)
    } else {
        0.0
    };
    ClassicalLshComparison {
        lsh_proposals_emitted: emitted,
        lsh_true_revisits: tp,
        lsh_hallucinations: hal,
        lsh_grey_zone: grey,
        lsh_raw_precision_pct: raw_prec,
        lsh_mean_query_us: (query_ns as f64) / 1000.0 / (query_calls.max(1) as f64),
    }
}

/// Runs isolated B3 (bypassing B1+B2) and ablated B4 (`SpectralOnly` vs. `ResidualOnly` vs.
/// `Combined`) penetration stress tests on the clean closed-loop flight pose graph (`pg_closed`).
#[must_use]
pub fn run_b3_b4_penetration_stress(
    pg_closed: &PoseGraph,
    pcm_base: &PcmLoopFilter,
    odom_poses: &[Pose3],
    t_b_r0: Pose3,
    gt_all: &[StampedPose],
) -> B3B4StressSummary {
    let n = odom_poses.len().min(pg_closed.node_count());
    let pre_attack_ate_m = eval_pg_ate(pg_closed, t_b_r0, gt_all);
    if n < 60 {
        return B3B4StressSummary {
            pre_attack_ate_m,
            b4_unguarded_attack_ate_m: pre_attack_ate_m,
            b4_spectral_only_post_ate_m: pre_attack_ate_m,
            b4_residual_only_post_ate_m: pre_attack_ate_m,
            b4_guarded_post_ate_m: pre_attack_ate_m,
            subtle_unguarded_ate_m: pre_attack_ate_m,
            subtle_combined_post_ate_m: pre_attack_ate_m,
            ..B3B4StressSummary::default()
        };
    }

    let mut gross_pairs: Vec<(usize, usize, Pose3)> = Vec::new();
    let mut subtle_pairs: Vec<(usize, usize, Pose3)> = Vec::new();
    let step = (n / 14).max(5);
    let mut cur = 45_usize;
    let mut k_idx = 0_usize;
    while cur < n && gross_pairs.len() < 12 {
        let mut best_old = None;
        for old in (0..=(cur - 40)).step_by(3) {
            let arc_est = ((cur - old) as f64) * 0.25;
            let reach_lim = (1.5 + 0.065 * arc_est).min(10.0);
            if odom_poses[old].translation_error_m(&odom_poses[cur]) <= reach_lim {
                best_old = Some(old);
                break;
            }
        }
        if let Some(old) = best_old {
            let p_old = pg_closed.node_pose(old).unwrap_or(odom_poses[old]);
            let p_cur = pg_closed.node_pose(cur).unwrap_or(odom_poses[cur]);
            gross_pairs.push((old, cur, forge_biased_loop(p_old, p_cur, k_idx, false)));
            subtle_pairs.push((old, cur, forge_biased_loop(p_old, p_cur, k_idx, true)));
            k_idx += 1;
        }
        cur += step;
    }

    // Stage 1: Isolate B3 (PCM odometry-cycle + pairwise consistency max-clique).
    let mut pcm_test = pcm_base.clone();
    let b3_injected = gross_pairs.len();
    let mut b3_blocked = 0_usize;
    for &(old_pg, cur_pg, t_forged) in &gross_pairs {
        let ok = pcm_test.is_odometry_cycle_consistent(old_pg, cur_pg, t_forged)
            && pcm_test.verify_and_insert(old_pg, cur_pg, t_forged, false, false);
        if !ok {
            b3_blocked += 1;
        }
    }

    // Stage 2: Isolate B4 on clean closed-loop pose graph (Gross + Subtle, 3 ablated modes).
    let gross_sub: Vec<(usize, usize, Pose3)> = gross_pairs.into_iter().take(6).collect();
    let subtle_sub: Vec<(usize, usize, Pose3)> = subtle_pairs.into_iter().take(6).collect();
    let b4_injected = gross_sub.len();
    let subtle_injected = subtle_sub.len();

    let eval_unguarded = |edges: &[(usize, usize, Pose3)]| -> f64 {
        let mut pg_u = pg_closed.clone();
        for &(o, c, tf) in edges {
            let _ = pg_u.add_edge(o, c, tf, 260.0, 140.0, true);
        }
        if !edges.is_empty() {
            let _ = pg_u.optimize(64);
        }
        eval_pg_ate(&pg_u, t_b_r0, gt_all)
    };
    let b4_unguarded_attack_ate_m = eval_unguarded(&gross_sub);
    let subtle_unguarded_ate_m = eval_unguarded(&subtle_sub);

    let mut dual = NekoDualCertifier::new();
    let mut se3 = CertSe3Certifier::new();
    let (g_spec_blk, _, g_spec_ate) = run_b4_mode(
        pg_closed,
        &gross_sub,
        B4Mode::SpectralOnly,
        &mut dual,
        &mut se3,
        t_b_r0,
        gt_all,
    );
    let (g_res_blk, _, g_res_ate) = run_b4_mode(
        pg_closed,
        &gross_sub,
        B4Mode::ResidualOnly,
        &mut dual,
        &mut se3,
        t_b_r0,
        gt_all,
    );
    let (g_comb_blk, g_comb_acc, g_comb_ate) = run_b4_mode(
        pg_closed,
        &gross_sub,
        B4Mode::Combined,
        &mut dual,
        &mut se3,
        t_b_r0,
        gt_all,
    );

    let (s_spec_blk, _, _) = run_b4_mode(
        pg_closed,
        &subtle_sub,
        B4Mode::SpectralOnly,
        &mut dual,
        &mut se3,
        t_b_r0,
        gt_all,
    );
    let (s_res_blk, _, _) = run_b4_mode(
        pg_closed,
        &subtle_sub,
        B4Mode::ResidualOnly,
        &mut dual,
        &mut se3,
        t_b_r0,
        gt_all,
    );
    let (s_comb_blk, _, s_comb_ate) = run_b4_mode(
        pg_closed,
        &subtle_sub,
        B4Mode::Combined,
        &mut dual,
        &mut se3,
        t_b_r0,
        gt_all,
    );

    let pct = |num: usize, den: usize| -> f64 {
        if den > 0 {
            100.0 * (num as f64) / (den as f64)
        } else {
            100.0
        }
    };

    B3B4StressSummary {
        b3_forged_injected: b3_injected,
        b3_blocked_pcm_arc: b3_blocked,
        b3_block_rate_pct: pct(b3_blocked, b3_injected),
        b4_forged_injected: b4_injected,
        b4_blocked_spectral_only: g_spec_blk,
        b4_spectral_only_rate_pct: pct(g_spec_blk, b4_injected),
        b4_blocked_residual_only: g_res_blk,
        b4_residual_only_rate_pct: pct(g_res_blk, b4_injected),
        b4_blocked_ldlt: g_comb_blk,
        b4_accepted_forged: g_comb_acc,
        b4_block_rate_pct: pct(g_comb_blk, b4_injected),
        pre_attack_ate_m,
        b4_unguarded_attack_ate_m,
        b4_spectral_only_post_ate_m: g_spec_ate,
        b4_residual_only_post_ate_m: g_res_ate,
        b4_guarded_post_ate_m: g_comb_ate,
        subtle_forged_injected: subtle_injected,
        subtle_blocked_spectral_only: s_spec_blk,
        subtle_blocked_residual_only: s_res_blk,
        subtle_blocked_combined: s_comb_blk,
        subtle_unguarded_ate_m,
        subtle_combined_post_ate_m: s_comb_ate,
    }
}
