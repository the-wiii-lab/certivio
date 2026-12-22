use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use rp_domain::{
    FrameId, ImuSample, PinholeRadTan, Point3d, Pose3, StampedPose, StereoCalibration, TimestampNs,
};
use thiserror::Error;

pub use crate::euroc_calib::generate_synthetic_euroc;
use crate::euroc_calib::{parse_kalibr_camchain_yaml, parse_sensor_yaml};

#[derive(Debug, Error)]
pub enum DatasetError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Csv(#[from] csv::Error),
    #[error(transparent)]
    Domain(#[from] rp_domain::DomainError),
    #[error("PNG codec error: {0}")]
    Png(String),
    #[error("invalid EuRoC dataset structure: {0}")]
    InvalidFormat(String),
}

#[derive(Debug, Clone)]
pub struct LoadedEurocFrame {
    pub timestamp: TimestampNs,
    pub frame_id: FrameId,
    pub width: usize,
    pub height: usize,
    pub gray_pixels: Vec<u8>,
    pub point_cloud: Vec<Point3d>,
    pub imu_samples: Vec<ImuSample>,
}

#[derive(Debug, Clone)]
pub struct LoadedEurocDataset {
    pub intrinsics: PinholeRadTan,
    pub frames: Vec<LoadedEurocFrame>,
}

#[derive(Debug, Clone, Copy)]
pub struct StreamedEurocFrame<'a> {
    pub timestamp: TimestampNs,
    pub frame_id: FrameId,
    pub width: usize,
    pub height: usize,
    pub gray_pixels: &'a [u8],
    pub right_gray_pixels: Option<&'a [u8]>,
    pub point_cloud: &'a [Point3d],
    pub imu_samples: &'a [ImuSample],
    pub gt_pose: Option<Pose3>,
}

#[derive(Debug)]
struct DecodedFrameBuf {
    width: usize,
    height: usize,
    left_buf: Vec<u8>,
    right_buf: Vec<u8>,
    has_right: bool,
    cloud_buf: Vec<Point3d>,
}

#[derive(Debug)]
struct PrefetchState {
    receivers: Vec<Receiver<Result<DecodedFrameBuf, DatasetError>>>,
    recyclers: Vec<SyncSender<DecodedFrameBuf>>,
    handles: Vec<JoinHandle<()>>,
    next_slot: usize,
}

#[derive(Debug)]
pub struct EurocStreamReader {
    intrinsics: PinholeRadTan,
    stereo_calib: Option<StereoCalibration>,
    cam0_data_dir: PathBuf,
    cam1_data_dir: PathBuf,
    lidar_dir: PathBuf,
    timeline: Vec<(u64, Option<String>, Option<String>)>,
    imu_records: Vec<ImuSample>,
    ground_truth: Vec<StampedPose>,
    cursor: usize,
    end_idx: usize,
    emitted_count: u64,
    prev_ts: Option<u64>,
    left_buf: Vec<u8>,
    right_buf: Vec<u8>,
    decode_scratch: Vec<u8>,
    cloud_buf: Vec<Point3d>,
    prefetch: Option<PrefetchState>,
}

impl Drop for EurocStreamReader {
    fn drop(&mut self) {
        if let Some(pf) = self.prefetch.take() {
            drop(pf.receivers);
            drop(pf.recyclers);
            for h in pf.handles {
                let _ = h.join();
            }
        }
    }
}

impl EurocStreamReader {
    pub fn open(
        mav0_dir: &Path,
        start_frame: usize,
        max_frames: Option<usize>,
        load_stereo: bool,
        load_imu: bool,
    ) -> Result<Self, DatasetError> {
        Self::open_with_bridge(mav0_dir, start_frame, max_frames, load_stereo, load_imu, true)
    }

    pub fn open_with_bridge(
        mav0_dir: &Path,
        start_frame: usize,
        max_frames: Option<usize>,
        load_stereo: bool,
        load_imu: bool,
        enable_cam1_bridge: bool,
    ) -> Result<Self, DatasetError> {
        let cam0_yaml = mav0_dir.join("cam0").join("sensor.yaml");
        let cam1_yaml = mav0_dir.join("cam1").join("sensor.yaml");
        let cam1_csv_path = mav0_dir.join("cam1").join("data.csv");

        let kalibr_yaml = mav0_dir
            .parent()
            .map(|p| p.join("dso").join("camchain.yaml"))
            .filter(|p| p.exists())
            .or_else(|| {
                let p = mav0_dir.join("camchain.yaml");
                p.exists().then_some(p)
            });

        let (intrinsics, stereo_calib, timeshift_cam_imu_sec) = if cam0_yaml.exists() {
            let (cam0_intr, t_bs_0) = parse_sensor_yaml(&cam0_yaml)?;
            let sc = if load_stereo && cam1_yaml.exists() && cam1_csv_path.exists() {
                let (cam1_intr, t_bs_1) = parse_sensor_yaml(&cam1_yaml)?;
                Some(StereoCalibration {
                    cam1_intrinsics: cam1_intr,
                    t_body_from_cam0: t_bs_0,
                    t_body_from_cam1: t_bs_1,
                })
            } else {
                None
            };
            (cam0_intr, sc, 0.0)
        } else if let Some(ref kpath) = kalibr_yaml {
            let (c0, t_bs_0, c1_opt, timeshift_s) = parse_kalibr_camchain_yaml(kpath)?;
            let sc = if load_stereo
                && cam1_csv_path.exists()
                && let Some((c1, t_bs_1)) = c1_opt
            {
                Some(StereoCalibration {
                    cam1_intrinsics: c1,
                    t_body_from_cam0: t_bs_0,
                    t_body_from_cam1: t_bs_1,
                })
            } else {
                None
            };
            (c0, sc, timeshift_s)
        } else {
            (PinholeRadTan::euroc_cam0_default(), None, 0.0)
        };

        let gt_euroc = mav0_dir
            .join("state_groundtruth_estimate0")
            .join("data.csv");
        let gt_mocap = mav0_dir.join("mocap0").join("data.csv");
        let ground_truth = if gt_euroc.exists() {
            load_gt_csv(&gt_euroc)?
        } else if gt_mocap.exists() {
            load_gt_csv(&gt_mocap)?
        } else {
            Vec::new()
        };

        let imu_path = mav0_dir.join("imu0").join("data.csv");
        let _ = timeshift_cam_imu_sec;
        let imu_records = if load_imu && imu_path.exists() {
            load_imu_csv(&imu_path)?
        } else {
            Vec::new()
        };

        let cam_csv_path = mav0_dir.join("cam0").join("data.csv");
        if !cam_csv_path.exists() {
            return Err(DatasetError::InvalidFormat(format!(
                "missing {}",
                cam_csv_path.display()
            )));
        }

        let cam1_records = if stereo_calib.is_some() {
            load_cam_csv(&cam1_csv_path)?
        } else {
            Vec::new()
        };
        let cam0_records = load_cam_csv(&cam_csv_path)?;

        let mut timeline: Vec<(u64, Option<String>, Option<String>)> =
            Vec::with_capacity(cam0_records.len() + cam1_records.len());
        for (ts0, f0) in &cam0_records {
            let r_opt = if stereo_calib.is_some() {
                find_nearest_cam1(&cam1_records, *ts0, 10_000_000).map(ToString::to_string)
            } else {
                None
            };
            timeline.push((*ts0, Some(f0.clone()), r_opt));
        }
        // Fault-tolerant stereo bridge: include cam1-only frames strictly inside [first_cam0, last_cam0]
        // when cam0 drops a frame (> 20 ms from any cam0 timestamp, e.g. EuRoC V2_03 hardware drops).
        if enable_cam1_bridge
            && stereo_calib.is_some()
            && let (Some(&(first_ts, _)), Some(&(last_ts, _))) =
                (cam0_records.first(), cam0_records.last())
        {
            for (ts1, f1) in &cam1_records {
                if *ts1 > first_ts
                    && *ts1 < last_ts
                    && find_nearest_cam1(&cam0_records, *ts1, 20_000_000).is_none()
                {
                    timeline.push((*ts1, None, Some(f1.clone())));
                }
            }
            timeline.sort_by_key(|r| r.0);
        }

        let start = start_frame.min(timeline.len());
        let end_idx = max_frames.map_or(timeline.len(), |m| {
            start.saturating_add(m).min(timeline.len())
        });

        let expected_pixels = intrinsics.width() * intrinsics.height();
        Ok(Self {
            intrinsics,
            stereo_calib,
            cam0_data_dir: mav0_dir.join("cam0").join("data"),
            cam1_data_dir: mav0_dir.join("cam1").join("data"),
            lidar_dir: mav0_dir.join("lidar0"),
            timeline,
            imu_records,
            ground_truth,
            cursor: start,
            end_idx,
            emitted_count: 0,
            prev_ts: None,
            left_buf: Vec::with_capacity(expected_pixels),
            right_buf: Vec::with_capacity(expected_pixels),
            decode_scratch: Vec::with_capacity(expected_pixels * 4),
            cloud_buf: Vec::with_capacity(rp_domain::MAX_POINTS_3D),
            prefetch: None,
        })
    }

    /// Enables bounded, strictly ordered multi-core PNG prefetch decoding when `worker_threads > 1`.
    /// Frames are emitted in identical sequential order with byte-exact pixel buffers (`SHA-256`
    /// parity with single-threaded decode), overlapping PNG I/O with `PerceptionGraph` compute.
    pub fn enable_prefetch(&mut self, worker_threads: usize) {
        type PrefetchJob = (Option<PathBuf>, Option<PathBuf>, PathBuf);
        if worker_threads <= 1 || self.prefetch.is_some() || self.remaining_frames() < 4 {
            return;
        }
        // Keep at most 1 async PNG prefetch worker so 4-thread compute pools never oversubscribe
        // a 4-physical-core CPU with 2 contending zlib decode threads.
        let n_workers = 1_usize;
        let expected_pixels = self.intrinsics.width() * self.intrinsics.height();
        let use_stereo = self.stereo_calib.is_some();

        let mut per_worker_jobs: Vec<Vec<PrefetchJob>> =
            (0..n_workers).map(|_| Vec::new()).collect();
        for (offset, idx) in (self.cursor..self.end_idx).enumerate() {
            let (ts_raw, ref left_opt, ref right_opt) = self.timeline[idx];
            let left_path = left_opt.as_ref().map(|f| self.cam0_data_dir.join(f));
            let right_path = right_opt.as_ref().map(|f| self.cam1_data_dir.join(f));
            let cloud_path = self.lidar_dir.join(format!("{ts_raw}.bin"));
            per_worker_jobs[offset % n_workers].push((left_path, right_path, cloud_path));
        }

        let mut receivers = Vec::with_capacity(n_workers);
        let mut recyclers = Vec::with_capacity(n_workers);
        let mut handles = Vec::with_capacity(n_workers);

        for jobs in per_worker_jobs {
            let (out_tx, out_rx) = sync_channel::<Result<DecodedFrameBuf, DatasetError>>(2);
            let (rec_tx, rec_rx) = sync_channel::<DecodedFrameBuf>(4);
            for _ in 0..3 {
                let _ = rec_tx.send(DecodedFrameBuf {
                    width: 0,
                    height: 0,
                    left_buf: Vec::with_capacity(expected_pixels),
                    right_buf: Vec::with_capacity(if use_stereo { expected_pixels } else { 0 }),
                    has_right: false,
                    cloud_buf: Vec::new(),
                });
            }
            let scratch_cap = expected_pixels * 4;
            let handle = thread::spawn(move || {
                let mut scratch = Vec::with_capacity(scratch_cap);
                for (left_path, right_path, cloud_path) in jobs {
                    let Ok(mut slot) = rec_rx.recv() else {
                        break;
                    };
                    let decoded = (|| -> Result<(), DatasetError> {
                        if let Some(ref l_path) = left_path {
                            let (w, h) =
                                read_gray_png_into(l_path, &mut scratch, &mut slot.left_buf)?;
                            slot.width = w;
                            slot.height = h;
                            slot.has_right = if let Some(ref r_path) = right_path {
                                read_gray_png_into(r_path, &mut scratch, &mut slot.right_buf)
                                    .is_ok()
                            } else {
                                false
                            };
                        } else if let Some(ref r_path) = right_path {
                            slot.left_buf.clear();
                            let (w, h) =
                                read_gray_png_into(r_path, &mut scratch, &mut slot.right_buf)?;
                            slot.width = w;
                            slot.height = h;
                            slot.has_right = true;
                        }
                        slot.cloud_buf.clear();
                        if cloud_path.exists() {
                            read_point_cloud_bin_into(&cloud_path, &mut slot.cloud_buf)?;
                        }
                        Ok(())
                    })();
                    let msg = match decoded {
                        Ok(()) => Ok(slot),
                        Err(e) => Err(e),
                    };
                    if out_tx.send(msg).is_err() {
                        break;
                    }
                }
            });
            receivers.push(out_rx);
            recyclers.push(rec_tx);
            handles.push(handle);
        }

        self.prefetch = Some(PrefetchState {
            receivers,
            recyclers,
            handles,
            next_slot: 0,
        });
    }

    #[must_use]
    pub const fn intrinsics(&self) -> PinholeRadTan {
        self.intrinsics
    }

    #[must_use]
    pub const fn stereo_calib(&self) -> Option<StereoCalibration> {
        self.stereo_calib
    }

    #[must_use]
    pub fn ground_truth(&self) -> &[StampedPose] {
        &self.ground_truth
    }

    /// Advances cursor to the first frame at or after `timeline[0] + offset_s` (matching `OpenVINS` `bag_start`).
    pub fn advance_time_offset_s(&mut self, offset_s: f64) {
        if offset_s <= 0.0 || self.timeline.is_empty() || self.prefetch.is_some() {
            return;
        }
        let offset_ns = (offset_s * 1_000_000_000.0).round() as u64;
        let target_ts = self.timeline[0].0.saturating_add(offset_ns);
        let idx = self.timeline.partition_point(|r| r.0 < target_ts);
        self.cursor = self.cursor.max(idx).min(self.end_idx);
    }

    #[must_use]
    pub const fn remaining_frames(&self) -> usize {
        self.end_idx.saturating_sub(self.cursor)
    }

    pub fn next_frame(&mut self) -> Result<Option<StreamedEurocFrame<'_>>, DatasetError> {
        if self.cursor >= self.end_idx {
            return Ok(None);
        }
        let ts_raw = self.timeline[self.cursor].0;

        let (w, h, has_right) = if let Some(ref mut pf) = self.prefetch {
            let slot_idx = pf.next_slot;
            pf.next_slot = (slot_idx + 1) % pf.receivers.len();
            let mut job = pf.receivers[slot_idx].recv().map_err(|_| {
                DatasetError::InvalidFormat("prefetch worker terminated early".to_string())
            })??;
            let w = job.width;
            let h = job.height;
            let has_right = job.has_right;
            std::mem::swap(&mut self.left_buf, &mut job.left_buf);
            std::mem::swap(&mut self.right_buf, &mut job.right_buf);
            std::mem::swap(&mut self.cloud_buf, &mut job.cloud_buf);
            let _ = pf.recyclers[slot_idx].try_send(job);
            (w, h, has_right)
        } else {
            let (_, ref left_opt, ref right_opt) = self.timeline[self.cursor];
            let (w, h, has_right) = if let Some(l_name) = left_opt {
                let left_path = self.cam0_data_dir.join(l_name);
                let (w, h) =
                    read_gray_png_into(&left_path, &mut self.decode_scratch, &mut self.left_buf)?;
                let has_right = if let Some(r_name) = right_opt {
                    let r_path = self.cam1_data_dir.join(r_name);
                    read_gray_png_into(&r_path, &mut self.decode_scratch, &mut self.right_buf)
                        .is_ok()
                } else {
                    false
                };
                (w, h, has_right)
            } else if let Some(r_name) = right_opt {
                self.left_buf.clear();
                let r_path = self.cam1_data_dir.join(r_name);
                let (w, h) =
                    read_gray_png_into(&r_path, &mut self.decode_scratch, &mut self.right_buf)?;
                (w, h, true)
            } else {
                return Err(DatasetError::InvalidFormat(
                    "timeline entry missing both cam0 and cam1".to_string(),
                ));
            };

            self.cloud_buf.clear();
            let cloud_path = self.lidar_dir.join(format!("{ts_raw}.bin"));
            if cloud_path.exists() {
                read_point_cloud_bin_into(&cloud_path, &mut self.cloud_buf)?;
            }
            (w, h, has_right)
        };

        // Synchronized IMU slice covering [prev_ts, ts_raw] (including nearest boundary samples)
        let imu_slice = if self.imu_records.is_empty() {
            &[][..]
        } else if let Some(prev) = self.prev_ts {
            let lo = self
                .imu_records
                .partition_point(|s| s.timestamp.raw() < prev)
                .saturating_sub(1);
            let hi = (self
                .imu_records
                .partition_point(|s| s.timestamp.raw() <= ts_raw)
                + 1)
            .min(self.imu_records.len());
            if lo < hi {
                &self.imu_records[lo..hi]
            } else {
                &[][..]
            }
        } else {
            // Frame 0: supply stationary pre-roll IMU samples up to ts_raw (capped at 200)
            let hi = self
                .imu_records
                .partition_point(|s| s.timestamp.raw() <= ts_raw);
            let lo = hi.saturating_sub(200);
            if lo < hi {
                &self.imu_records[lo..hi]
            } else {
                &[][..]
            }
        };

        let timestamp = TimestampNs::new(ts_raw);
        let gt_pose = find_nearest_gt(&self.ground_truth, timestamp, 25_000_000);
        let frame_id = FrameId::new(self.emitted_count);

        self.prev_ts = Some(ts_raw);
        self.cursor += 1;
        self.emitted_count = self.emitted_count.saturating_add(1);

        Ok(Some(StreamedEurocFrame {
            timestamp,
            frame_id,
            width: w,
            height: h,
            gray_pixels: &self.left_buf,
            right_gray_pixels: if has_right {
                Some(&self.right_buf)
            } else {
                None
            },
            point_cloud: &self.cloud_buf,
            imu_samples: imu_slice,
            gt_pose,
        }))
    }
}

pub fn load_euroc_dataset(
    mav0_dir: &Path,
    start_frame: usize,
    max_frames: Option<usize>,
    load_stereo: bool,
) -> Result<LoadedEurocDataset, DatasetError> {
    let mut stream = EurocStreamReader::open(mav0_dir, start_frame, max_frames, load_stereo, true)?;
    let intrinsics = stream.intrinsics();
    let mut frames = Vec::with_capacity(stream.remaining_frames());

    while let Some(f) = stream.next_frame()? {
        frames.push(LoadedEurocFrame {
            timestamp: f.timestamp,
            frame_id: f.frame_id,
            width: f.width,
            height: f.height,
            gray_pixels: f.gray_pixels.to_vec(),
            point_cloud: f.point_cloud.to_vec(),
            imu_samples: f.imu_samples.to_vec(),
        });
    }

    Ok(LoadedEurocDataset { intrinsics, frames })
}

fn load_cam_csv(path: &Path) -> Result<Vec<(u64, String)>, DatasetError> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .comment(Some(b'#'))
        .trim(csv::Trim::All)
        .from_path(path)?;

    let mut rows = Vec::new();
    for record in rdr.records() {
        let rec = record?;
        if rec.len() < 2 {
            continue;
        }
        let Ok(ts_raw) = rec[0].parse::<u64>() else {
            continue;
        };
        rows.push((ts_raw, rec[1].to_string()));
    }
    Ok(rows)
}

fn load_imu_csv(path: &Path) -> Result<Vec<ImuSample>, DatasetError> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .comment(Some(b'#'))
        .trim(csv::Trim::All)
        .from_path(path)?;

    let mut rows = Vec::new();
    for record in rdr.records() {
        let rec = record?;
        if rec.len() < 7 {
            continue;
        }
        let Ok(ts) = rec[0].parse::<u64>() else {
            continue;
        };
        let (Ok(wx), Ok(wy), Ok(wz), Ok(ax), Ok(ay), Ok(az)) = (
            rec[1].parse::<f64>(),
            rec[2].parse::<f64>(),
            rec[3].parse::<f64>(),
            rec[4].parse::<f64>(),
            rec[5].parse::<f64>(),
            rec[6].parse::<f64>(),
        ) else {
            continue;
        };
        rows.push(ImuSample {
            timestamp: TimestampNs::new(ts),
            gyro_rad_s: [wx, wy, wz],
            accel_m_s2: [ax, ay, az],
        });
    }
    Ok(rows)
}

fn find_nearest_cam1(records: &[(u64, String)], ts: u64, max_diff_ns: u64) -> Option<&str> {
    if records.is_empty() {
        return None;
    }
    let idx = records.partition_point(|(t, _)| *t < ts);
    let mut best: Option<(u64, &str)> = None;
    for cand in [idx.saturating_sub(1), idx] {
        if let Some((t, name)) = records.get(cand) {
            let diff = t.abs_diff(ts);
            if diff <= max_diff_ns && best.is_none_or(|(b, _)| diff < b) {
                best = Some((diff, name.as_str()));
            }
        }
    }
    best.map(|(_, s)| s)
}

fn load_gt_csv(path: &Path) -> Result<Vec<StampedPose>, DatasetError> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .comment(Some(b'#'))
        .trim(csv::Trim::All)
        .from_path(path)?;

    let mut poses = Vec::new();
    for (idx, record) in rdr.records().enumerate() {
        let rec = record?;
        if rec.len() < 8 {
            continue;
        }
        let (Ok(ts), Ok(px), Ok(py), Ok(pz), Ok(qw), Ok(qx), Ok(qy), Ok(qz)) = (
            rec[0].parse::<u64>(),
            rec[1].parse::<f64>(),
            rec[2].parse::<f64>(),
            rec[3].parse::<f64>(),
            rec[4].parse::<f64>(),
            rec[5].parse::<f64>(),
            rec[6].parse::<f64>(),
            rec[7].parse::<f64>(),
        ) else {
            continue;
        };

        if let Ok(pose) = Pose3::from_translation_quaternion([px, py, pz], [qw, qx, qy, qz]) {
            poses.push(StampedPose {
                timestamp: TimestampNs::new(ts),
                frame_id: FrameId::new(idx as u64),
                pose,
            });
        }
    }
    Ok(poses)
}

fn find_nearest_gt(gt: &[StampedPose], ts: TimestampNs, max_diff_ns: u64) -> Option<Pose3> {
    if gt.is_empty() {
        return None;
    }
    let idx = gt.partition_point(|p| p.timestamp.raw() < ts.raw());
    let mut best: Option<(u64, Pose3)> = None;
    for cand in [idx.saturating_sub(1), idx] {
        if let Some(sp) = gt.get(cand) {
            let diff = sp.timestamp.raw().abs_diff(ts.raw());
            if diff <= max_diff_ns && best.is_none_or(|(b, _)| diff < b) {
                best = Some((diff, sp.pose));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn read_gray_png_into(
    path: &Path,
    decode_scratch: &mut Vec<u8>,
    out_gray: &mut Vec<u8>,
) -> Result<(usize, usize), DatasetError> {
    let file = File::open(path)?;
    let decoder = png::Decoder::new(BufReader::new(file));
    let mut reader = decoder
        .read_info()
        .map_err(|e| DatasetError::Png(e.to_string()))?;
    let needed = reader.output_buffer_size().unwrap_or(0);
    decode_scratch.resize(needed, 0);
    let info = reader
        .next_frame(decode_scratch)
        .map_err(|e| DatasetError::Png(e.to_string()))?;
    let bytes = &decode_scratch[..info.buffer_size()];
    let w = info.width as usize;
    let h = info.height as usize;

    out_gray.clear();
    match (info.color_type, info.bit_depth) {
        (png::ColorType::Grayscale, png::BitDepth::Eight) => {
            out_gray.extend_from_slice(bytes);
        }
        (png::ColorType::Grayscale, png::BitDepth::Sixteen) => {
            out_gray.reserve(w * h);
            for c in bytes.chunks_exact(2) {
                out_gray.push(c[0]);
            }
        }
        (png::ColorType::Rgb, _) => {
            out_gray.reserve(w * h);
            for c in bytes.chunks_exact(3) {
                out_gray.push(
                    ((u16::from(c[0]) * 77 + u16::from(c[1]) * 150 + u16::from(c[2]) * 29) >> 8)
                        as u8,
                );
            }
        }
        (png::ColorType::Rgba, _) => {
            out_gray.reserve(w * h);
            for c in bytes.chunks_exact(4) {
                out_gray.push(
                    ((u16::from(c[0]) * 77 + u16::from(c[1]) * 150 + u16::from(c[2]) * 29) >> 8)
                        as u8,
                );
            }
        }
        other => {
            return Err(DatasetError::InvalidFormat(format!(
                "unsupported PNG format: {other:?}"
            )));
        }
    }
    Ok((w, h))
}

fn read_point_cloud_bin_into(path: &Path, out: &mut Vec<Point3d>) -> Result<(), DatasetError> {
    let mut r = BufReader::new(File::open(path)?);
    let mut count_buf = [0_u8; 4];
    r.read_exact(&mut count_buf)?;
    let count = (u32::from_le_bytes(count_buf) as usize).min(rp_domain::MAX_POINTS_3D);
    out.clear();
    let mut pt_buf = [0_u8; 24];
    for _ in 0..count {
        r.read_exact(&mut pt_buf)?;
        let mut bx = [0_u8; 8];
        let mut by = [0_u8; 8];
        let mut bz = [0_u8; 8];
        bx.copy_from_slice(&pt_buf[0..8]);
        by.copy_from_slice(&pt_buf[8..16]);
        bz.copy_from_slice(&pt_buf[16..24]);
        out.push(Point3d::new(
            f64::from_le_bytes(bx),
            f64::from_le_bytes(by),
            f64::from_le_bytes(bz),
        ));
    }
    Ok(())
}
