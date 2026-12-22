use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rp_domain::{AprilTagDetection, FrameTelemetry, Keypoint, PinholeRadTan, Point3d, Pose3};
use rp_eval::{AlignedTrajectories, TrajectoryReport};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VizError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("rerun sink error: {0}")]
    Rerun(String),
    #[error("rerun-sdk feature is not enabled; rebuild with --features rerun-sdk")]
    RerunDisabled,
}

pub trait TelemetrySink {
    #[allow(clippy::too_many_arguments)]
    fn log_frame(
        &mut self,
        intrinsics: PinholeRadTan,
        undistorted_pixels: &[u8],
        keypoints: &[Keypoint],
        point_cloud: &[Point3d],
        apriltags: &[AprilTagDetection],
        telemetry: &FrameTelemetry,
        gt_pose: Option<Pose3>,
    ) -> Result<(), VizError>;

    fn log_summary(&mut self, report: &TrajectoryReport) -> Result<(), VizError>;

    fn log_aligned_overview(
        &mut self,
        _aligned: &AlignedTrajectories,
        _mode_label: &str,
        _compute_hz: f64,
        _report: &TrajectoryReport,
    ) -> Result<(), VizError> {
        Ok(())
    }

    fn flush(&mut self) -> Result<(), VizError>;
}

#[derive(Debug)]
pub struct JsonlSink {
    writer: BufWriter<File>,
}

#[derive(Serialize)]
struct JsonlFrame<'a> {
    telemetry: &'a FrameTelemetry,
    apriltag_ids: Vec<u16>,
    gt_translation: Option<[f64; 3]>,
}

impl JsonlSink {
    pub fn create(path: &Path) -> Result<Self, VizError> {
        let file = File::create(path)?;
        Ok(Self {
            writer: BufWriter::new(file),
        })
    }
}

impl TelemetrySink for JsonlSink {
    fn log_frame(
        &mut self,
        _intrinsics: PinholeRadTan,
        _undistorted_pixels: &[u8],
        _keypoints: &[Keypoint],
        _point_cloud: &[Point3d],
        apriltags: &[AprilTagDetection],
        telemetry: &FrameTelemetry,
        gt_pose: Option<Pose3>,
    ) -> Result<(), VizError> {
        let row = JsonlFrame {
            telemetry,
            apriltag_ids: apriltags.iter().map(|t| t.id.raw()).collect(),
            gt_translation: gt_pose.map(|p| {
                let t = p.translation();
                [t.x, t.y, t.z]
            }),
        };
        serde_json::to_writer(&mut self.writer, &row)?;
        self.writer.write_all(b"\n")?;
        Ok(())
    }

    fn log_summary(&mut self, report: &TrajectoryReport) -> Result<(), VizError> {
        serde_json::to_writer(&mut self.writer, report)?;
        self.writer.write_all(b"\n")?;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), VizError> {
        self.writer.flush()?;
        Ok(())
    }
}

#[cfg(feature = "rerun-sdk")]
mod rerun_adapter {
    use std::path::Path;

    use rerun::blueprint::{
        Blueprint, BlueprintActivation, BlueprintPanel, Horizontal, SelectionPanel, Spatial2DView,
        Spatial3DView, TextDocumentView, TimePanel, TimeSeriesView, Vertical,
        components::PanelState,
    };
    use rp_domain::{AprilTagDetection, FrameTelemetry, Keypoint, PinholeRadTan, Point3d, Pose3};
    use rp_eval::{AlignedTrajectories, TrajectoryReport};

    use crate::{TelemetrySink, VizError};

    const MAX_STATIC_MAP_PTS: usize = 6000;

    pub struct RerunSink {
        rec: rerun::RecordingStream,
        est_trail: Vec<[f32; 3]>,
        gt_trail: Vec<[f32; 3]>,
        accumulated_map: Vec<[f32; 3]>,
        gt_origin: Option<Pose3>,
        pinhole_logged: bool,
        blueprint_sent: bool,
    }

    impl std::fmt::Debug for RerunSink {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("RerunSink")
                .field("est_trail_len", &self.est_trail.len())
                .field("gt_trail_len", &self.gt_trail.len())
                .field("accumulated_map_len", &self.accumulated_map.len())
                .finish_non_exhaustive()
        }
    }

    impl RerunSink {
        pub fn save_rrd(path: &Path) -> Result<Self, VizError> {
            let rec = rerun::RecordingStreamBuilder::new("robopercept_rs")
                .save(path)
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            let mut sink = Self {
                rec,
                est_trail: Vec::with_capacity(4096),
                gt_trail: Vec::with_capacity(4096),
                accumulated_map: Vec::with_capacity(MAX_STATIC_MAP_PTS),
                gt_origin: None,
                pinhole_logged: false,
                blueprint_sent: false,
            };
            sink.send_research_blueprint()?;
            Ok(sink)
        }

        pub fn connect_grpc() -> Result<Self, VizError> {
            let rec = rerun::RecordingStreamBuilder::new("robopercept_rs")
                .connect_grpc()
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            let mut sink = Self {
                rec,
                est_trail: Vec::with_capacity(4096),
                gt_trail: Vec::with_capacity(4096),
                accumulated_map: Vec::with_capacity(MAX_STATIC_MAP_PTS),
                gt_origin: None,
                pinhole_logged: false,
                blueprint_sent: false,
            };
            sink.send_research_blueprint()?;
            Ok(sink)
        }

        fn send_research_blueprint(&mut self) -> Result<(), VizError> {
            if self.blueprint_sent {
                return Ok(());
            }
            let view_3d = Spatial3DView::new("3D World: Trajectory & Sparse Map")
                .with_origin("world")
                .with_contents(["+ world/**"]);
            let view_2d = Spatial2DView::new("Rectified Camera: Tracks & AprilTags")
                .with_origin("world/camera")
                .with_contents(["+ world/camera/**"]);
            let view_ts = TimeSeriesView::new("Live Tracking Inliers & ATE (m)")
                .with_origin("metrics/live")
                .with_contents(["+ metrics/live/**"]);
            let view_doc = TextDocumentView::new("ICRA/IROS Evaluation Summary")
                .with_origin("report")
                .with_contents(["+ report/**"]);

            let right_col = Vertical::new([view_2d.into(), view_ts.into(), view_doc.into()])
                .with_row_shares([0.44, 0.28, 0.28]);
            let root = Horizontal::new([view_3d.into(), right_col.into()])
                .with_column_shares([0.60, 0.40]);

            let bp = Blueprint::new(root)
                .with_auto_layout(false)
                .with_auto_views(false)
                .with_blueprint_panel(BlueprintPanel::from_state(PanelState::Collapsed))
                .with_selection_panel(SelectionPanel::from_state(PanelState::Collapsed))
                .with_time_panel(TimePanel::new().with_state(PanelState::Collapsed));

            bp.send(
                &self.rec,
                BlueprintActivation {
                    make_active: true,
                    make_default: true,
                },
            )
            .map_err(|e| VizError::Rerun(e.to_string()))?;
            self.blueprint_sent = true;
            Ok(())
        }
    }

    impl TelemetrySink for RerunSink {
        fn log_frame(
            &mut self,
            intrinsics: PinholeRadTan,
            undistorted_pixels: &[u8],
            keypoints: &[Keypoint],
            point_cloud: &[Point3d],
            apriltags: &[AprilTagDetection],
            telemetry: &FrameTelemetry,
            gt_pose: Option<Pose3>,
        ) -> Result<(), VizError> {
            let fid = telemetry.frame_id.raw();
            self.rec.set_time_sequence("frame_id", fid as i64);

            if !self.pinhole_logged {
                self.rec
                    .log_static(
                        "world/camera",
                        &rerun::Pinhole::from_focal_length_and_resolution(
                            [intrinsics.fx() as f32, intrinsics.fy() as f32],
                            [intrinsics.width() as f32, intrinsics.height() as f32],
                        ),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
                self.pinhole_logged = true;
            }

            let t = telemetry.fused_pose.translation();
            let q = telemetry.fused_pose.quaternion_wxyz();
            self.rec
                .log(
                    "world/camera",
                    &rerun::Transform3D::from_translation_rotation(
                        [t.x as f32, t.y as f32, t.z as f32],
                        rerun::Quaternion::from_xyzw([
                            q[1] as f32,
                            q[2] as f32,
                            q[3] as f32,
                            q[0] as f32,
                        ]),
                    ),
                )
                .map_err(|e| VizError::Rerun(e.to_string()))?;

            self.est_trail.push([t.x as f32, t.y as f32, t.z as f32]);
            if fid <= 30 || fid.is_multiple_of(5) {
                self.rec
                    .log(
                        "world/live/estimated",
                        &rerun::LineStrips3D::new([self.est_trail.as_slice()])
                            .with_colors([[16_u8, 220, 145]])
                            .with_radii([0.018_f32]),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
            }

            if let Some(gt) = gt_pose {
                let origin = *self.gt_origin.get_or_insert(gt);
                let rel_gt = origin.relative_to(&gt);
                let g = rel_gt.translation();
                self.gt_trail.push([g.x as f32, g.y as f32, g.z as f32]);
                if fid <= 30 || fid.is_multiple_of(5) {
                    self.rec
                        .log(
                            "world/live/ground_truth",
                            &rerun::LineStrips3D::new([self.gt_trail.as_slice()])
                                .with_colors([[255_u8, 130, 45]])
                                .with_radii([0.015_f32]),
                        )
                        .map_err(|e| VizError::Rerun(e.to_string()))?;
                }
            }

            // Log full imagery on early frames + every 15th frame to keep 2,900-frame RRD compact
            let log_media = fid <= 20 || fid.is_multiple_of(15) || !apriltags.is_empty();
            if log_media && !undistorted_pixels.is_empty() {
                let img = rerun::Image::from_l8(
                    undistorted_pixels.to_vec(),
                    [intrinsics.width() as u32, intrinsics.height() as u32],
                );
                self.rec
                    .log("world/camera/image", &img)
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
            }

            if log_media && !keypoints.is_empty() {
                let pts2d: Vec<[f32; 2]> = keypoints.iter().map(|k| [k.x, k.y]).collect();
                self.rec
                    .log(
                        "world/camera/keypoints",
                        &rerun::Points2D::new(pts2d)
                            .with_colors([[40_u8, 235, 185]])
                            .with_radii([2.4_f32]),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
            }

            if !apriltags.is_empty() {
                let mut quads = Vec::with_capacity(apriltags.len());
                let mut centers = Vec::with_capacity(apriltags.len());
                let mut labels = Vec::with_capacity(apriltags.len());
                for tag in apriltags {
                    quads.push(vec![
                        [tag.corners_px[0][0] as f32, tag.corners_px[0][1] as f32],
                        [tag.corners_px[1][0] as f32, tag.corners_px[1][1] as f32],
                        [tag.corners_px[2][0] as f32, tag.corners_px[2][1] as f32],
                        [tag.corners_px[3][0] as f32, tag.corners_px[3][1] as f32],
                        [tag.corners_px[0][0] as f32, tag.corners_px[0][1] as f32],
                    ]);
                    centers.push([tag.center_px[0] as f32, tag.center_px[1] as f32]);
                    labels.push(format!("Tag36h11#{}", tag.id.raw()));
                }
                self.rec
                    .log(
                        "world/camera/apriltags_quads",
                        &rerun::LineStrips2D::new(quads)
                            .with_colors([[255_u8, 220, 0]])
                            .with_radii([2.8_f32]),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
                self.rec
                    .log(
                        "world/camera/apriltags_ids",
                        &rerun::Points2D::new(centers)
                            .with_labels(labels)
                            .with_colors([[255_u8, 80, 80]])
                            .with_radii([4.5_f32]),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
            }

            if !point_cloud.is_empty() {
                if log_media {
                    let pts3d: Vec<[f32; 3]> = point_cloud
                        .iter()
                        .map(|&p| {
                            let w = telemetry.fused_pose.transform_point3d(p);
                            [w.x as f32, w.y as f32, w.z as f32]
                        })
                        .collect();
                    self.rec
                        .log(
                            "world/point_cloud",
                            &rerun::Points3D::new(pts3d)
                                .with_colors([[110_u8, 180, 255]])
                                .with_radii([0.025_f32]),
                        )
                        .map_err(|e| VizError::Rerun(e.to_string()))?;
                }
                if fid.is_multiple_of(20) && self.accumulated_map.len() < MAX_STATIC_MAP_PTS {
                    for &p in point_cloud.iter().step_by(4) {
                        if self.accumulated_map.len() >= MAX_STATIC_MAP_PTS {
                            break;
                        }
                        let w = telemetry.fused_pose.transform_point3d(p);
                        if w.x.abs() < 15.0 && w.y.abs() < 15.0 && w.z.abs() < 15.0 {
                            self.accumulated_map
                                .push([w.x as f32, w.y as f32, w.z as f32]);
                        }
                    }
                }
            }

            self.rec
                .log(
                    "metrics/live/vo_inliers",
                    &rerun::Scalars::single(f64::from(telemetry.vo_inlier_count)),
                )
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            self.rec
                .log(
                    "metrics/live/tracked_features",
                    &rerun::Scalars::single(f64::from(telemetry.match_count)),
                )
                .map_err(|e| VizError::Rerun(e.to_string()))?;

            Ok(())
        }

        fn log_summary(&mut self, report: &TrajectoryReport) -> Result<(), VizError> {
            let drift5 = report.drift_5m.map_or_else(
                || "N/A".into(),
                |d| format!("{:.2}% ({:.3} m)", d.trans_err_pct, d.trans_rmse_m),
            );
            let drift10 = report.drift_10m.map_or_else(
                || "N/A".into(),
                |d| format!("{:.2}% ({:.3} m)", d.trans_err_pct, d.trans_rmse_m),
            );
            let rpe1s = report.rpe_1s.map_or_else(
                || "N/A".into(),
                |r| format!("{:.3} m / {:.2} deg", r.trans_rmse_m, r.rot_rmse_deg),
            );
            let md = format!(
                "### Trajectory Evaluation (Zhang & Scaramuzza IROS 2018)\n\
                | Metric | Value |\n|---|---|\n\
                | Matched Poses / Path | `{}` / `{:.2} m` |\n\
                | **ATE SE(3) RMSE** | **`{:.4} m`** (median `{:.4} m`) |\n\
                | ATE Sim(3) RMSE / Scale | `{:.4} m` / `{:.4}` |\n\
                | RPE 1-frame (0.05s) | `{:.4} m` / `{:.3} deg` |\n\
                | RPE 20-frame (1.0s) | `{rpe1s}` |\n\
                | Relative Drift (5m / 10m) | `{drift5}` / `{drift10}` |\n",
                report.ate_se3.matched_poses,
                report.path_length_m,
                report.ate_se3.rmse_m,
                report.ate_se3.median_m,
                report.ate_sim3.rmse_m,
                report.ate_sim3.scale,
                report.rpe.trans_rmse_m,
                report.rpe.rot_rmse_deg,
            );
            self.rec
                .log_static("report/summary", &rerun::TextDocument::from_markdown(md))
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            Ok(())
        }

        fn log_aligned_overview(
            &mut self,
            aligned: &AlignedTrajectories,
            mode_label: &str,
            compute_hz: f64,
            report: &TrajectoryReport,
        ) -> Result<(), VizError> {
            let est_pts: Vec<[f32; 3]> = aligned
                .est_aligned_m
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect();
            let gt_pts: Vec<[f32; 3]> = aligned
                .gt_positions_m
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect();

            // Clear unaligned live trails & live point cloud so the 3D view renders only the
            // SE(3)-aligned Vicon Room overview (GT + Est + transformed sparse map) without duplicates.
            self.rec
                .log_static("world/live", &rerun::Clear::recursive())
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            self.rec
                .log_static("world/point_cloud", &rerun::Clear::recursive())
                .map_err(|e| VizError::Rerun(e.to_string()))?;

            self.rec
                .log_static(
                    "world/overview/gt_full",
                    &rerun::LineStrips3D::new([gt_pts.as_slice()])
                        .with_colors([[255_u8, 140, 45]])
                        .with_radii([0.022_f32]),
                )
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            self.rec
                .log_static(
                    "world/overview/est_full_aligned",
                    &rerun::LineStrips3D::new([est_pts.as_slice()])
                        .with_colors([[16_u8, 225, 145]])
                        .with_radii([0.026_f32]),
                )
                .map_err(|e| VizError::Rerun(e.to_string()))?;

            if !self.accumulated_map.is_empty() {
                let r = aligned.alignment.rotation;
                let t = aligned.alignment.translation;
                let s = aligned.alignment.scale;
                let aligned_map: Vec<[f32; 3]> = self
                    .accumulated_map
                    .iter()
                    .map(|p| {
                        let px = f64::from(p[0]);
                        let py = f64::from(p[1]);
                        let pz = f64::from(p[2]);
                        let ax = s * (r[0][0] * px + r[0][1] * py + r[0][2] * pz) + t[0];
                        let ay = s * (r[1][0] * px + r[1][1] * py + r[1][2] * pz) + t[1];
                        let az = s * (r[2][0] * px + r[2][1] * py + r[2][2] * pz) + t[2];
                        [ax as f32, ay as f32, az as f32]
                    })
                    .collect();
                self.rec
                    .log_static(
                        "world/overview/sparse_map",
                        &rerun::Points3D::new(aligned_map)
                            .with_colors([[95_u8, 175, 255]])
                            .with_radii([0.018_f32]),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
            }

            for (idx, &ate) in aligned.per_frame_ate_m.iter().enumerate() {
                self.rec.set_time_sequence("frame_id", idx as i64);
                self.rec
                    .log(
                        "metrics/live/instant_ate_cm",
                        &rerun::Scalars::single(ate * 100.0),
                    )
                    .map_err(|e| VizError::Rerun(e.to_string()))?;
            }

            let drift5 = report
                .drift_5m
                .map_or_else(|| "N/A".into(), |d| format!("{:.2}%", d.trans_err_pct));
            let drift10 = report
                .drift_10m
                .map_or_else(|| "N/A".into(), |d| format!("{:.2}%", d.trans_err_pct));
            let md = format!(
                "## RoboPercept-RS ({mode_label})\n\
                - **Pure Compute Rate**: `{compute_hz:.1} Hz` (`0` heap allocs via `dhat`)\n\
                - **Path / Poses**: `{:.2} m` / `{}` matched frames\n\
                - **ATE SE(3) RMSE**: **`{:.4} m`** (median `{:.4} m`, max `{:.4} m`)\n\
                - **Sim(3) Scale**: `{:.4}` | **ATE Sim(3) RMSE**: `{:.4} m`\n\
                - **RPE 1f (0.05s)**: `{:.4} m` / `{:.3} deg`\n\
                - **Drift (5m / 10m)**: `{drift5}` / `{drift10}`\n\
                - **Legend (3D)**: Green = RoboPercept-RS Aligned, Orange = ETH Vicon GT\n",
                report.path_length_m,
                report.ate_se3.matched_poses,
                report.ate_se3.rmse_m,
                report.ate_se3.median_m,
                report.ate_se3.max_m,
                report.ate_sim3.scale,
                report.ate_sim3.rmse_m,
                report.rpe.trans_rmse_m,
                report.rpe.rot_rmse_deg,
            );
            self.rec
                .log_static("report/summary", &rerun::TextDocument::from_markdown(md))
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            Ok(())
        }

        fn flush(&mut self) -> Result<(), VizError> {
            self.rec
                .flush_blocking()
                .map_err(|e| VizError::Rerun(e.to_string()))?;
            Ok(())
        }
    }
}

#[cfg(feature = "rerun-sdk")]
pub use rerun_adapter::RerunSink;

#[cfg(not(feature = "rerun-sdk"))]
#[derive(Debug)]
pub struct RerunSink;

#[cfg(not(feature = "rerun-sdk"))]
impl RerunSink {
    pub fn save_rrd(_path: &Path) -> Result<Self, VizError> {
        Err(VizError::RerunDisabled)
    }

    pub fn connect_grpc() -> Result<Self, VizError> {
        Err(VizError::RerunDisabled)
    }
}

#[cfg(not(feature = "rerun-sdk"))]
impl TelemetrySink for RerunSink {
    fn log_frame(
        &mut self,
        _intrinsics: PinholeRadTan,
        _undistorted_pixels: &[u8],
        _keypoints: &[Keypoint],
        _point_cloud: &[Point3d],
        _apriltags: &[AprilTagDetection],
        _telemetry: &FrameTelemetry,
        _gt_pose: Option<Pose3>,
    ) -> Result<(), VizError> {
        Err(VizError::RerunDisabled)
    }

    fn log_summary(&mut self, _report: &TrajectoryReport) -> Result<(), VizError> {
        Err(VizError::RerunDisabled)
    }

    fn flush(&mut self) -> Result<(), VizError> {
        Err(VizError::RerunDisabled)
    }
}
