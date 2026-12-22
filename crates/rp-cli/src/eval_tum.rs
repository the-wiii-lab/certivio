use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use rp_domain::{FrameId, Pose3, StampedPose, TimestampNs};
use rp_eval::{TrajectoryReport, associate_by_timestamp, evaluate_trajectory};
use serde::Serialize;

use crate::euroc::EurocStreamReader;

#[derive(Debug, Serialize)]
pub struct ExternalEvalSummary {
    pub est_file: String,
    pub est_poses: usize,
    pub matched_poses: usize,
    pub report: TrajectoryReport,
}

/// Evaluates an external TUM-format trajectory (`ts tx ty tz qx qy qz qw`, seconds or ns)
/// against a real `EuRoC` / TUM-VI / UZH-FPV dataset ground truth using the exact same `rp-eval`
/// Umeyama SE(3)/Sim(3) ATE + RPE evaluator used for `CertiVIO`.
pub fn run_eval_tum(
    est_path: &Path,
    dataset_dir: &Path,
) -> Result<ExternalEvalSummary, Box<dyn std::error::Error>> {
    let reader = EurocStreamReader::open(dataset_dir, 0, None, false, false)?;
    let gt = reader.ground_truth().to_vec();

    let f = File::open(est_path)?;
    let br = BufReader::new(f);
    let mut est: Vec<StampedPose> = Vec::new();
    for (idx, line_res) in br.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 8 {
            continue;
        }
        let ts_ns = if let Ok(raw_u64) = cols[0].parse::<u64>()
            && raw_u64 > 100_000_000_000_000
        {
            raw_u64
        } else {
            let Ok(ts_raw) = cols[0].parse::<f64>() else {
                continue;
            };
            if ts_raw > 1.0e14 {
                ts_raw.round() as u64
            } else {
                (ts_raw * 1.0e9).round() as u64
            }
        };
        let (Ok(tx), Ok(ty), Ok(tz), Ok(qx), Ok(qy), Ok(qz), Ok(qw)) = (
            cols[1].parse::<f64>(),
            cols[2].parse::<f64>(),
            cols[3].parse::<f64>(),
            cols[4].parse::<f64>(),
            cols[5].parse::<f64>(),
            cols[6].parse::<f64>(),
            cols[7].parse::<f64>(),
        ) else {
            continue;
        };
        let q = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz));
        let pose = Pose3::from_rotation_matrix_and_translation(
            *q.to_rotation_matrix().matrix(),
            Vector3::new(tx, ty, tz),
        )?;
        est.push(StampedPose {
            timestamp: TimestampNs::new(ts_ns),
            frame_id: FrameId::new(idx as u64),
            pose,
        });
    }
    est.sort_by_key(|p| p.timestamp.raw());
    let pairs = associate_by_timestamp(&est, &gt, 35_000_000);
    let report = evaluate_trajectory(&pairs, 1)?;
    Ok(ExternalEvalSummary {
        est_file: est_path.display().to_string(),
        est_poses: est.len(),
        matched_poses: pairs.len(),
        report,
    })
}
