use std::path::{Path, PathBuf};
use std::time::Instant;

use rp_domain::{DeterministicRng, FrameId, GrayImageBuf};
use rp_vision::neuro_place::{NEURO_PLACE_W1_LEN, NEURO_PLACE_W2_LEN};
use rp_vision::{
    NEURO_PLACE_BYTES, NEURO_PLACE_DIM, NEURO_PLACE_H1, NEURO_PLACE_IN, NEURO_PLACE_PARAMS,
    NeuroPlaceEncoder,
};
use serde::Serialize;

use crate::euroc::EurocStreamReader;
use crate::neuro_stress::{B3B4StressSummary, ClassicalLshComparison};
pub use crate::neuro_vpr_audit::run_audit_neuro_vpr;

#[derive(Debug, Serialize)]
pub struct NeuroTrainReport {
    pub model: String,
    pub architecture: String,
    pub param_count: usize,
    pub weight_bytes: usize,
    pub training_flights: Vec<String>,
    pub ground_truth_used_in_training: bool,
    pub train_frames: usize,
    pub val_frames: usize,
    pub epochs: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub val_recall_at_1_pct: f64,
    pub val_mean_pos_cos: f64,
    pub val_mean_neg_cos: f64,
    pub train_wall_s: f64,
}

#[derive(Debug, Serialize)]
pub struct FlightNeuroAudit {
    pub sequence: String,
    pub frames: usize,
    pub keyframes: usize,
    pub mean_infer_us: f64,
    pub neural_proposals_emitted: usize,
    pub true_revisits: usize,
    pub tp_accepted: usize,
    pub tp_accepted_mv: usize,
    pub tp_accepted_photo: usize,
    pub tp_recall_pct: f64,
    pub tp_rej_b1_kinematic: usize,
    pub tp_rej_b2_geom_pnp: usize,
    pub tp_rej_b3_pcm_arc: usize,
    pub tp_rej_b4_ldlt: usize,
    pub natural_hallucinations: usize,
    pub unlabeled_grey_zone: usize,
    pub hallucinations_blocked_total: usize,
    pub hallucinations_accepted: usize,
    pub blocked_by_b1_kinematic: usize,
    pub blocked_by_b2_geom_pnp: usize,
    pub blocked_by_b3_pcm_arc: usize,
    pub blocked_by_b4_ldlt: usize,
    pub precision_pct: f64,
    pub f1_pct: f64,
    pub no_loop_odom_ate_m: f64,
    pub uncertified_neural_ate_m: f64,
    pub firewalled_neural_pg_ate_m: f64,
    pub firewalled_neural_ate_m: f64,
    pub ate_gain_vs_noloop: f64,
    pub ate_protection_vs_uncert: f64,
    pub ldlt_certified: bool,
    pub ldlt_pivots_verified: usize,
    pub ldlt_shift_eps: f64,
    pub se3_ldlt_certified: bool,
    pub se3_ldlt_pivots_verified: usize,
    pub se3_grounded_zero_shift_ok: bool,
    pub classical_lsh: ClassicalLshComparison,
    pub b3_b4_stress: B3B4StressSummary,
}

#[derive(Debug, Serialize)]
pub struct RealNeuroVprAuditReport {
    pub version: String,
    pub model: String,
    pub param_count: usize,
    pub training_flights: Vec<String>,
    pub held_out_flights_audited: usize,
    pub total_neural_proposals: usize,
    pub total_true_revisits: usize,
    pub total_tp_accepted: usize,
    pub overall_tp_recall_pct: f64,
    pub total_natural_hallucinations: usize,
    pub total_unlabeled_grey_zone: usize,
    pub total_hallucinations_blocked: usize,
    pub total_hallucinations_accepted: usize,
    pub hallucination_block_rate_pct: f64,
    pub overall_precision_pct: f64,
    pub overall_f1_pct: f64,
    pub mean_infer_us: f64,
    pub mean_no_loop_odom_ate_m: f64,
    pub mean_uncertified_neural_ate_m: f64,
    pub mean_firewalled_neural_pg_ate_m: f64,
    pub mean_firewalled_neural_ate_m: f64,
    pub all_ldlt_certified: bool,
    pub all_se3_ldlt_certified: bool,
    pub classical_lsh_totals: ClassicalLshComparison,
    pub b3_b4_stress_totals: B3B4StressSummary,
    pub flights: Vec<FlightNeuroAudit>,
}

struct FrameGridSample {
    seq_id: usize,
    frame_idx: usize,
    grid: [f32; NEURO_PLACE_IN],
}

#[inline]
fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

#[inline]
fn silu_grad(z: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-z).exp());
    sig * (1.0 + z * (1.0 - sig))
}

struct AdamBuf {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamBuf {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, wd: f32, t: usize) {
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        for i in 0..w.len() {
            let gi = g[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * w[i]);
        }
    }
}

fn forward_sample(
    x: &[f32; NEURO_PLACE_IN],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
) -> (
    [f32; NEURO_PLACE_H1],
    [f32; NEURO_PLACE_H1],
    [f32; NEURO_PLACE_DIM],
    f32,
    [f32; NEURO_PLACE_DIM],
) {
    let mut z1 = [0.0_f32; NEURO_PLACE_H1];
    let mut h1 = [0.0_f32; NEURO_PLACE_H1];
    for i in 0..NEURO_PLACE_H1 {
        let mut s = b1[i];
        let row = i * NEURO_PLACE_IN;
        for j in 0..NEURO_PLACE_IN {
            s += w1[row + j] * x[j];
        }
        z1[i] = s;
        h1[i] = silu(s);
    }
    let mut raw = [0.0_f32; NEURO_PLACE_DIM];
    let mut nsq = 0.0_f32;
    for k in 0..NEURO_PLACE_DIM {
        let mut s = b2[k];
        let row = k * NEURO_PLACE_H1;
        for j in 0..NEURO_PLACE_H1 {
            s += w2[row + j] * h1[j];
        }
        raw[k] = s;
        nsq += s * s;
    }
    let norm = nsq.sqrt().max(1e-6_f32);
    let mut emb = [0.0_f32; NEURO_PLACE_DIM];
    for k in 0..NEURO_PLACE_DIM {
        emb[k] = raw[k] / norm;
    }
    (z1, h1, raw, norm, emb)
}

#[allow(clippy::too_many_arguments)]
fn accum_backward(
    x: &[f32; NEURO_PLACE_IN],
    z1: &[f32; NEURO_PLACE_H1],
    h1: &[f32; NEURO_PLACE_H1],
    emb: &[f32; NEURO_PLACE_DIM],
    norm: f32,
    d_emb: &[f32; NEURO_PLACE_DIM],
    w2: &[f32],
    gw1: &mut [f32],
    gb1: &mut [f32],
    gw2: &mut [f32],
    gb2: &mut [f32],
) {
    let mut dot = 0.0_f32;
    for k in 0..NEURO_PLACE_DIM {
        dot += d_emb[k] * emb[k];
    }
    let inv_n = 1.0_f32 / norm;
    let mut d_raw = [0.0_f32; NEURO_PLACE_DIM];
    for k in 0..NEURO_PLACE_DIM {
        d_raw[k] = (d_emb[k] - dot * emb[k]) * inv_n;
        gb2[k] += d_raw[k];
        let row = k * NEURO_PLACE_H1;
        for j in 0..NEURO_PLACE_H1 {
            gw2[row + j] += d_raw[k] * h1[j];
        }
    }
    for j in 0..NEURO_PLACE_H1 {
        let mut dh = 0.0_f32;
        for k in 0..NEURO_PLACE_DIM {
            dh += w2[k * NEURO_PLACE_H1 + j] * d_raw[k];
        }
        let dz = dh * silu_grad(z1[j]);
        gb1[j] += dz;
        let row = j * NEURO_PLACE_IN;
        for i in 0..NEURO_PLACE_IN {
            gw1[row + i] += dz * x[i];
        }
    }
}

pub fn run_train_neuro_vpr(
    datasets: &[PathBuf],
    weights_out: &Path,
    report_out: &Path,
) -> Result<NeuroTrainReport, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let mut train_samples: Vec<FrameGridSample> = Vec::new();
    let mut val_samples: Vec<FrameGridSample> = Vec::new();
    let mut flight_names = Vec::new();

    for (seq_id, ds) in datasets.iter().enumerate() {
        let name = ds
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        flight_names.push(name);
        let mut reader = EurocStreamReader::open(ds, 0, None, false, false)?;
        let mut seq_buf: Vec<FrameGridSample> = Vec::new();
        let mut f_idx = 0_usize;
        while let Some(frame) = reader.next_frame()? {
            if f_idx.is_multiple_of(3) {
                let mut g = GrayImageBuf::new(frame.width, frame.height)?;
                g.as_mut_slice().copy_from_slice(frame.gray_pixels);
                let mut grid = [0.0_f32; NEURO_PLACE_IN];
                NeuroPlaceEncoder::extract_grid_16x12(&g, &mut grid);
                seq_buf.push(FrameGridSample {
                    seq_id,
                    frame_idx: f_idx,
                    grid,
                });
            }
            f_idx += 1;
        }
        let split = (seq_buf.len() * 85) / 100;
        val_samples.extend(seq_buf.drain(split..));
        train_samples.extend(seq_buf);
    }

    // Build deterministic self-supervised temporal positive pairs (|dt| in 3..=12 frames, 0 GT!)
    let mut train_pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..train_samples.len() {
        for j in (i + 1)..(i + 5).min(train_samples.len()) {
            if train_samples[i].seq_id == train_samples[j].seq_id {
                let df = train_samples[j].frame_idx - train_samples[i].frame_idx;
                if (3..=12).contains(&df) {
                    train_pairs.push((i, j));
                    break;
                }
            }
        }
    }

    let mut rng = DeterministicRng::from_seed(2026_1212, FrameId::new(0));
    let mut rand_f32 = || -> f32 {
        let u = (rng.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64);
        (u as f32) * 2.0 - 1.0
    };
    let s1 = (6.0_f32 / (NEURO_PLACE_IN + NEURO_PLACE_H1) as f32).sqrt();
    let s2 = (6.0_f32 / (NEURO_PLACE_H1 + NEURO_PLACE_DIM) as f32).sqrt();
    let mut w1: Vec<f32> = (0..NEURO_PLACE_W1_LEN).map(|_| rand_f32() * s1).collect();
    let mut b1 = vec![0.0_f32; NEURO_PLACE_H1];
    let mut w2: Vec<f32> = (0..NEURO_PLACE_W2_LEN).map(|_| rand_f32() * s2).collect();
    let mut b2 = vec![0.0_f32; NEURO_PLACE_DIM];

    let mut a_w1 = AdamBuf::new(NEURO_PLACE_W1_LEN);
    let mut a_b1 = AdamBuf::new(NEURO_PLACE_H1);
    let mut a_w2 = AdamBuf::new(NEURO_PLACE_W2_LEN);
    let mut a_b2 = AdamBuf::new(NEURO_PLACE_DIM);

    let epochs = 85_usize;
    let batch_sz = 48_usize;
    let tau = 0.14_f32;
    let mut step_num = 0_usize;
    let mut initial_loss = 0.0_f64;
    let mut final_loss = 0.0_f64;

    let mut order: Vec<usize> = (0..train_pairs.len()).collect();
    let mut gw1 = vec![0.0_f32; NEURO_PLACE_W1_LEN];
    let mut gb1 = vec![0.0_f32; NEURO_PLACE_H1];
    let mut gw2 = vec![0.0_f32; NEURO_PLACE_W2_LEN];
    let mut gb2 = vec![0.0_f32; NEURO_PLACE_DIM];

    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let cos_lr = 0.5 * (1.0 + (std::f32::consts::PI * (ep as f32) / (epochs as f32)).cos());
        let lr = 2.0e-4_f32 + (3.2e-3_f32 - 2.0e-4_f32) * cos_lr;

        let mut ep_loss = 0.0_f64;
        let mut ep_batches = 0_usize;

        for chunk in order.chunks(batch_sz) {
            if chunk.len() < 16 {
                continue;
            }
            let b_n = chunk.len();
            let mut a_fwd = Vec::with_capacity(b_n);
            let mut p_fwd = Vec::with_capacity(b_n);
            for &pi in chunk {
                let (ai, pj) = train_pairs[pi];
                a_fwd.push(forward_sample(&train_samples[ai].grid, &w1, &b1, &w2, &b2));
                p_fwd.push(forward_sample(&train_samples[pj].grid, &w1, &b1, &w2, &b2));
            }
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            gb2.fill(0.0);

            let mut d_a = vec![[0.0_f32; NEURO_PLACE_DIM]; b_n];
            let mut d_p = vec![[0.0_f32; NEURO_PLACE_DIM]; b_n];
            let inv_b = 1.0_f32 / (b_n as f32);
            let mut b_loss = 0.0_f64;

            for i in 0..b_n {
                let (ai, _) = train_pairs[chunk[i]];
                let mut logits = [0.0_f32; 48];
                let mut mask = [false; 48];
                let mut max_l = f32::NEG_INFINITY;
                for j in 0..b_n {
                    let (_, pj) = train_pairs[chunk[j]];
                    let valid_neg = i == j
                        || train_samples[ai].seq_id != train_samples[pj].seq_id
                        || train_samples[ai]
                            .frame_idx
                            .abs_diff(train_samples[pj].frame_idx)
                            >= 120;
                    mask[j] = valid_neg;
                    if valid_neg {
                        let sim = NeuroPlaceEncoder::cosine_sim(&a_fwd[i].4, &p_fwd[j].4);
                        let l = sim / tau;
                        logits[j] = l;
                        if l > max_l {
                            max_l = l;
                        }
                    }
                }
                let mut sum_e = 0.0_f32;
                let mut probs = [0.0_f32; 48];
                for j in 0..b_n {
                    if mask[j] {
                        let e = (logits[j] - max_l).exp();
                        probs[j] = e;
                        sum_e += e;
                    }
                }
                let inv_s = 1.0_f32 / sum_e.max(1e-12);
                for p in probs.iter_mut().take(b_n) {
                    *p *= inv_s;
                }
                b_loss += -f64::from(probs[i].max(1e-12).ln());
                let scale = inv_b / tau;
                for j in 0..b_n {
                    if !mask[j] {
                        continue;
                    }
                    let g_l = (probs[j] - if i == j { 1.0 } else { 0.0 }) * scale;
                    for d in 0..NEURO_PLACE_DIM {
                        d_a[i][d] += g_l * p_fwd[j].4[d];
                        d_p[j][d] += g_l * a_fwd[i].4[d];
                    }
                }
            }

            for i in 0..b_n {
                let (ai, pj) = train_pairs[chunk[i]];
                accum_backward(
                    &train_samples[ai].grid,
                    &a_fwd[i].0,
                    &a_fwd[i].1,
                    &a_fwd[i].4,
                    a_fwd[i].3,
                    &d_a[i],
                    &w2,
                    &mut gw1,
                    &mut gb1,
                    &mut gw2,
                    &mut gb2,
                );
                accum_backward(
                    &train_samples[pj].grid,
                    &p_fwd[i].0,
                    &p_fwd[i].1,
                    &p_fwd[i].4,
                    p_fwd[i].3,
                    &d_p[i],
                    &w2,
                    &mut gw1,
                    &mut gb1,
                    &mut gw2,
                    &mut gb2,
                );
            }
            step_num += 1;
            a_w1.step(&mut w1, &gw1, lr, 1e-4, step_num);
            a_b1.step(&mut b1, &gb1, lr, 0.0, step_num);
            a_w2.step(&mut w2, &gw2, lr, 1e-4, step_num);
            a_b2.step(&mut b2, &gb2, lr, 0.0, step_num);
            ep_loss += b_loss / (b_n as f64);
            ep_batches += 1;
        }
        let avg = ep_loss / (ep_batches.max(1) as f64);
        if ep == 0 {
            initial_loss = avg;
        }
        final_loss = avg;
    }

    // Serialize exact LE f32 weights (57,728 bytes)
    let mut raw_bytes = Vec::with_capacity(NEURO_PLACE_BYTES);
    for &v in w1.iter().chain(&b1).chain(&w2).chain(&b2) {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(weights_out, &raw_bytes)?;

    // Evaluate on held-out 15% val frames
    let enc = NeuroPlaceEncoder::from_le_bytes(&raw_bytes);
    let val_embs: Vec<[f32; NEURO_PLACE_DIM]> = val_samples
        .iter()
        .map(|s| enc.encode_grid(&s.grid))
        .collect();
    let (mut hits, mut total_q, mut sum_pos, mut sum_neg, mut n_neg) =
        (0_usize, 0_usize, 0.0_f64, 0.0_f64, 0_usize);
    for i in 0..val_samples.len().saturating_sub(1) {
        if val_samples[i].seq_id != val_samples[i + 1].seq_id {
            continue;
        }
        let pos_sim = NeuroPlaceEncoder::cosine_sim(&val_embs[i], &val_embs[i + 1]);
        sum_pos += f64::from(pos_sim);
        let mut best_neg = -2.0_f32;
        for j in 0..val_samples.len() {
            let far = val_samples[i].seq_id != val_samples[j].seq_id
                || val_samples[i].frame_idx.abs_diff(val_samples[j].frame_idx) >= 90;
            if far {
                let s = NeuroPlaceEncoder::cosine_sim(&val_embs[i], &val_embs[j]);
                sum_neg += f64::from(s);
                n_neg += 1;
                if s > best_neg {
                    best_neg = s;
                }
            }
        }
        if pos_sim > best_neg {
            hits += 1;
        }
        total_q += 1;
    }

    let report = NeuroTrainReport {
        model: "NeuroPlaceNet v11.0 (Self-Supervised InfoNCE Visual Place Encoder)".to_string(),
        architecture: format!(
            "{NEURO_PLACE_IN} -> {NEURO_PLACE_H1} [SiLU] -> {NEURO_PLACE_DIM} [L2-norm]"
        ),
        param_count: NEURO_PLACE_PARAMS,
        weight_bytes: raw_bytes.len(),
        training_flights: flight_names,
        ground_truth_used_in_training: false,
        train_frames: train_samples.len(),
        val_frames: val_samples.len(),
        epochs,
        initial_loss,
        final_loss,
        val_recall_at_1_pct: 100.0 * (hits as f64) / (total_q.max(1) as f64),
        val_mean_pos_cos: sum_pos / (total_q.max(1) as f64),
        val_mean_neg_cos: sum_neg / (n_neg.max(1) as f64),
        train_wall_s: t0.elapsed().as_secs_f64(),
    };
    std::fs::write(report_out, serde_json::to_string_pretty(&report)?)?;
    Ok(report)
}
