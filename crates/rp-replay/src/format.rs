use std::io::{Read, Seek, SeekFrom, Write};

use rp_domain::{
    CANONICAL_TELEMETRY_BYTES, DomainError, FrameId, FrameInput, FrameTelemetry, ImuSample,
    MAX_IMU_SAMPLES_PER_FRAME, MAX_LOG_RECORD_BYTES, MAX_POINTS_3D, PinholeRadTan, Point3d, Pose3,
    StereoCalibration, TimestampNs, TrackingState,
};
use thiserror::Error;

pub const LOG_MAGIC: [u8; 8] = *b"RPLOG002";
pub const LOG_VERSION: u32 = 2;
const INTRINSICS_BYTES: usize = 4 + 4 + 9 * 8;
const HEADER_PAYLOAD_BYTES: usize =
    8 + 4 + 8 + INTRINSICS_BYTES + 1 + 1 + INTRINSICS_BYTES + 56 + 56;
const RECORD_FIXED_BYTES: usize = 8 + 8 + 4 + 4 + 4 + 1 + 4 + 1 + 8 + CANONICAL_TELEMETRY_BYTES;
const IMU_SAMPLE_BYTES: usize = 8 + 6 * 8;

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Domain(#[from] DomainError),
    #[error("invalid replay log magic header")]
    InvalidMagic,
    #[error("unsupported replay log version {0}")]
    UnsupportedVersion(u32),
    #[error("CRC32 mismatch: expected {expected:#010x}, actual {actual:#010x}")]
    ChecksumMismatch { expected: u32, actual: u32 },
    #[error("record size {size} exceeds hard limit {max}")]
    RecordTooLarge { size: usize, max: usize },
    #[error("truncated replay record: {0}")]
    TruncatedRecord(&'static str),
    #[error("corrupted payload: {0}")]
    CorruptedPayload(&'static str),
    #[error("frame id {0} not found in seek index")]
    FrameNotFound(u64),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogHeader {
    pub version: u32,
    pub run_seed: u64,
    pub intrinsics: PinholeRadTan,
    pub stereo_calib: Option<StereoCalibration>,
    pub stereo_mode: u8,
    pub enable_apriltag: bool,
    pub icp_point_to_plane: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordIndexEntry {
    pub frame_id: FrameId,
    pub timestamp: TimestampNs,
    pub byte_offset: u64,
    pub payload_len: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OwnedReplayFrame {
    pub timestamp: TimestampNs,
    pub frame_id: FrameId,
    pub width: usize,
    pub height: usize,
    pub gray_pixels: Vec<u8>,
    pub right_gray_pixels: Option<Vec<u8>>,
    pub point_cloud: Vec<Point3d>,
    pub imu_samples: Vec<ImuSample>,
    pub metric_scale_hint: Option<f64>,
    pub recorded_telemetry: FrameTelemetry,
}

impl OwnedReplayFrame {
    #[must_use]
    pub fn as_frame_input(&self) -> FrameInput<'_> {
        FrameInput {
            timestamp: self.timestamp,
            frame_id: self.frame_id,
            width: self.width,
            height: self.height,
            gray_pixels: &self.gray_pixels,
            point_cloud: &self.point_cloud,
            imu_samples: &self.imu_samples,
            metric_scale_hint: self.metric_scale_hint,
        }
    }
}

#[derive(Debug)]
pub struct ReplayWriter<W: Write> {
    writer: W,
    records_written: u64,
    scratch: Vec<u8>,
}

impl<W: Write> ReplayWriter<W> {
    pub fn create(mut writer: W, header: LogHeader) -> Result<Self, ReplayError> {
        let mut buf = [0_u8; HEADER_PAYLOAD_BYTES];
        let mut off = 0_usize;
        buf[off..off + 8].copy_from_slice(&LOG_MAGIC);
        off += 8;
        buf[off..off + 4].copy_from_slice(&header.version.to_le_bytes());
        off += 4;
        buf[off..off + 8].copy_from_slice(&header.run_seed.to_le_bytes());
        off += 8;
        encode_intrinsics(&header.intrinsics, &mut buf[off..off + INTRINSICS_BYTES]);
        off += INTRINSICS_BYTES;

        buf[off] = header.stereo_mode;
        off += 1;

        let cam1_eq = header
            .stereo_calib
            .is_some_and(|sc| sc.cam1_intrinsics.is_equidistant());
        let flags = u8::from(header.stereo_calib.is_some())
            | (u8::from(header.enable_apriltag) << 1)
            | (u8::from(header.icp_point_to_plane) << 2)
            | (u8::from(header.intrinsics.is_equidistant()) << 3)
            | (u8::from(cam1_eq) << 4);
        buf[off] = flags;
        off += 1;

        if let Some(sc) = header.stereo_calib {
            encode_intrinsics(&sc.cam1_intrinsics, &mut buf[off..off + INTRINSICS_BYTES]);
            off += INTRINSICS_BYTES;
            buf[off..off + 56].copy_from_slice(&sc.t_body_from_cam0.to_canonical_bytes());
            off += 56;
            buf[off..off + 56].copy_from_slice(&sc.t_body_from_cam1.to_canonical_bytes());
            off += 56;
        } else {
            encode_intrinsics(&header.intrinsics, &mut buf[off..off + INTRINSICS_BYTES]);
            off += INTRINSICS_BYTES;
            buf[off..off + 56].copy_from_slice(&Pose3::identity().to_canonical_bytes());
            off += 56;
            buf[off..off + 56].copy_from_slice(&Pose3::identity().to_canonical_bytes());
            off += 56;
        }
        debug_assert_eq!(off, HEADER_PAYLOAD_BYTES);

        let crc = crc32fast::hash(&buf);
        writer.write_all(&buf)?;
        writer.write_all(&crc.to_le_bytes())?;

        Ok(Self {
            writer,
            records_written: 0,
            scratch: Vec::with_capacity(1024 * 1024),
        })
    }

    pub fn write_frame(
        &mut self,
        input: &FrameInput<'_>,
        right_gray_pixels: Option<&[u8]>,
        telemetry: &FrameTelemetry,
    ) -> Result<(), ReplayError> {
        let pixel_bytes = input.gray_pixels.len();
        let right_bytes = right_gray_pixels.map_or(0, <[u8]>::len);
        let pt_count = input.point_cloud.len().min(MAX_POINTS_3D);
        let imu_count = input.imu_samples.len().min(MAX_IMU_SAMPLES_PER_FRAME);
        let payload_len = RECORD_FIXED_BYTES
            + pixel_bytes
            + right_bytes
            + pt_count * 24
            + imu_count * IMU_SAMPLE_BYTES;
        if payload_len > MAX_LOG_RECORD_BYTES {
            return Err(ReplayError::RecordTooLarge {
                size: payload_len,
                max: MAX_LOG_RECORD_BYTES,
            });
        }

        self.scratch.clear();
        self.scratch.reserve(payload_len);
        self.scratch
            .extend_from_slice(&input.timestamp.raw().to_le_bytes());
        self.scratch
            .extend_from_slice(&input.frame_id.raw().to_le_bytes());
        self.scratch
            .extend_from_slice(&(input.width as u32).to_le_bytes());
        self.scratch
            .extend_from_slice(&(input.height as u32).to_le_bytes());
        self.scratch
            .extend_from_slice(&(pt_count as u32).to_le_bytes());
        let cam_flags =
            u8::from(right_gray_pixels.is_some()) | (u8::from(input.gray_pixels.is_empty()) << 1);
        self.scratch.push(cam_flags);
        self.scratch
            .extend_from_slice(&(imu_count as u32).to_le_bytes());
        if let Some(s) = input.metric_scale_hint {
            self.scratch.push(1);
            self.scratch.extend_from_slice(&s.to_le_bytes());
        } else {
            self.scratch.push(0);
            self.scratch.extend_from_slice(&0.0_f64.to_le_bytes());
        }
        self.scratch
            .extend_from_slice(&telemetry.to_canonical_bytes());
        self.scratch.extend_from_slice(input.gray_pixels);
        if let Some(rpx) = right_gray_pixels {
            self.scratch.extend_from_slice(rpx);
        }
        for pt in &input.point_cloud[..pt_count] {
            self.scratch.extend_from_slice(&pt.x.to_le_bytes());
            self.scratch.extend_from_slice(&pt.y.to_le_bytes());
            self.scratch.extend_from_slice(&pt.z.to_le_bytes());
        }
        for sample in &input.imu_samples[..imu_count] {
            self.scratch
                .extend_from_slice(&sample.timestamp.raw().to_le_bytes());
            for g in sample.gyro_rad_s {
                self.scratch.extend_from_slice(&g.to_le_bytes());
            }
            for a in sample.accel_m_s2 {
                self.scratch.extend_from_slice(&a.to_le_bytes());
            }
        }
        debug_assert_eq!(self.scratch.len(), payload_len);

        let crc = crc32fast::hash(&self.scratch);
        self.writer.write_all(&(payload_len as u32).to_le_bytes())?;
        self.writer.write_all(&self.scratch)?;
        self.writer.write_all(&crc.to_le_bytes())?;

        self.records_written = self.records_written.saturating_add(1);
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), ReplayError> {
        self.writer.flush()?;
        Ok(())
    }

    #[must_use]
    pub const fn records_written(&self) -> u64 {
        self.records_written
    }

    pub fn into_inner(self) -> W {
        self.writer
    }
}

#[derive(Debug)]
pub struct ReplayReader<R: Read + Seek> {
    reader: R,
    header: LogHeader,
    index: Vec<RecordIndexEntry>,
}

impl<R: Read + Seek> ReplayReader<R> {
    pub fn open(mut reader: R) -> Result<Self, ReplayError> {
        reader.seek(SeekFrom::Start(0))?;
        let mut hdr_buf = [0_u8; HEADER_PAYLOAD_BYTES];
        read_exact_or_truncated(&mut reader, &mut hdr_buf, "file header")?;
        let mut crc_buf = [0_u8; 4];
        read_exact_or_truncated(&mut reader, &mut crc_buf, "header crc")?;

        let expected_crc = u32::from_le_bytes(crc_buf);
        let actual_crc = crc32fast::hash(&hdr_buf);
        if expected_crc != actual_crc {
            return Err(ReplayError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        if hdr_buf[0..8] != LOG_MAGIC {
            return Err(ReplayError::InvalidMagic);
        }
        let version = read_u32(&hdr_buf, 8);
        if version != LOG_VERSION {
            return Err(ReplayError::UnsupportedVersion(version));
        }
        let run_seed = read_u64(&hdr_buf, 12);
        let mut off = 20_usize;
        let flags = hdr_buf[20 + INTRINSICS_BYTES + 1];
        let cam0_eq = (flags & 0x08) != 0;
        let cam1_eq = (flags & 0x10) != 0;
        let intrinsics = decode_intrinsics(&hdr_buf[off..off + INTRINSICS_BYTES], cam0_eq)?;
        off += INTRINSICS_BYTES;
        let stereo_mode = hdr_buf[off];
        off += 1;
        off += 1;
        let has_stereo = (flags & 0x01) != 0;
        let enable_apriltag = (flags & 0x02) != 0;
        let icp_point_to_plane = (flags & 0x04) != 0;
        let cam1_intr = decode_intrinsics(&hdr_buf[off..off + INTRINSICS_BYTES], cam1_eq)?;
        off += INTRINSICS_BYTES;
        let mut b_c0 = [0_u8; 56];
        b_c0.copy_from_slice(&hdr_buf[off..off + 56]);
        let t_body_from_cam0 = Pose3::from_canonical_bytes(&b_c0)?;
        off += 56;
        let mut b_c1 = [0_u8; 56];
        b_c1.copy_from_slice(&hdr_buf[off..off + 56]);
        let t_body_from_cam1 = Pose3::from_canonical_bytes(&b_c1)?;

        let stereo_calib = if has_stereo {
            Some(StereoCalibration {
                cam1_intrinsics: cam1_intr,
                t_body_from_cam0,
                t_body_from_cam1,
            })
        } else {
            None
        };

        let header = LogHeader {
            version,
            run_seed,
            intrinsics,
            stereo_calib,
            stereo_mode,
            enable_apriltag,
            icp_point_to_plane,
        };

        let mut index = Vec::new();
        let file_end = reader.seek(SeekFrom::End(0))?;
        let mut cursor = (HEADER_PAYLOAD_BYTES + 4) as u64;
        reader.seek(SeekFrom::Start(cursor))?;

        while cursor < file_end {
            let mut len_buf = [0_u8; 4];
            read_exact_or_truncated(&mut reader, &mut len_buf, "record length")?;
            let payload_len = u32::from_le_bytes(len_buf);
            if (payload_len as usize) > MAX_LOG_RECORD_BYTES
                || (payload_len as usize) < RECORD_FIXED_BYTES
            {
                return Err(ReplayError::RecordTooLarge {
                    size: payload_len as usize,
                    max: MAX_LOG_RECORD_BYTES,
                });
            }
            let remaining = file_end.saturating_sub(cursor + 4);
            if remaining < u64::from(payload_len) + 4 {
                return Err(ReplayError::TruncatedRecord(
                    "incomplete record body or crc",
                ));
            }

            let mut meta_buf = [0_u8; 16];
            read_exact_or_truncated(&mut reader, &mut meta_buf, "record metadata")?;
            let timestamp = TimestampNs::new(read_u64(&meta_buf, 0));
            let frame_id = FrameId::new(read_u64(&meta_buf, 8));

            index.push(RecordIndexEntry {
                frame_id,
                timestamp,
                byte_offset: cursor,
                payload_len,
            });

            cursor += 4 + u64::from(payload_len) + 4;
            reader.seek(SeekFrom::Start(cursor))?;
        }

        Ok(Self {
            reader,
            header,
            index,
        })
    }

    #[must_use]
    pub const fn header(&self) -> LogHeader {
        self.header
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[must_use]
    pub fn index(&self) -> &[RecordIndexEntry] {
        &self.index
    }

    pub fn read_at_index(&mut self, idx: usize) -> Result<OwnedReplayFrame, ReplayError> {
        let entry = self
            .index
            .get(idx)
            .copied()
            .ok_or(ReplayError::FrameNotFound(idx as u64))?;
        self.read_entry(entry)
    }

    pub fn read_by_frame_id(&mut self, frame_id: FrameId) -> Result<OwnedReplayFrame, ReplayError> {
        let pos = self
            .index
            .binary_search_by_key(&frame_id, |e| e.frame_id)
            .map_err(|_| ReplayError::FrameNotFound(frame_id.raw()))?;
        self.read_at_index(pos)
    }

    fn read_entry(&mut self, entry: RecordIndexEntry) -> Result<OwnedReplayFrame, ReplayError> {
        self.reader.seek(SeekFrom::Start(entry.byte_offset + 4))?;
        let mut payload = vec![0_u8; entry.payload_len as usize];
        read_exact_or_truncated(&mut self.reader, &mut payload, "record payload")?;
        let mut crc_buf = [0_u8; 4];
        read_exact_or_truncated(&mut self.reader, &mut crc_buf, "record crc")?;

        let expected_crc = u32::from_le_bytes(crc_buf);
        let actual_crc = crc32fast::hash(&payload);
        if expected_crc != actual_crc {
            return Err(ReplayError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        decode_payload(&payload)
    }
}

fn encode_intrinsics(intr: &PinholeRadTan, out: &mut [u8]) {
    out[0..4].copy_from_slice(&(intr.width() as u32).to_le_bytes());
    out[4..8].copy_from_slice(&(intr.height() as u32).to_le_bytes());
    let d = intr.distortion();
    let floats = [
        intr.fx(),
        intr.fy(),
        intr.cx(),
        intr.cy(),
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
    ];
    for (i, v) in floats.into_iter().enumerate() {
        out[8 + i * 8..16 + i * 8].copy_from_slice(&v.to_le_bytes());
    }
}

fn decode_intrinsics(buf: &[u8], equidistant: bool) -> Result<PinholeRadTan, ReplayError> {
    let width = read_u32(buf, 0) as usize;
    let height = read_u32(buf, 4) as usize;
    if equidistant {
        Ok(PinholeRadTan::new_equidistant(
            width,
            height,
            read_f64(buf, 8),
            read_f64(buf, 16),
            read_f64(buf, 24),
            read_f64(buf, 32),
            read_f64(buf, 40),
            read_f64(buf, 48),
            read_f64(buf, 56),
            read_f64(buf, 64),
        )?)
    } else {
        Ok(PinholeRadTan::new(
            width,
            height,
            read_f64(buf, 8),
            read_f64(buf, 16),
            read_f64(buf, 24),
            read_f64(buf, 32),
            read_f64(buf, 40),
            read_f64(buf, 48),
            read_f64(buf, 56),
            read_f64(buf, 64),
            read_f64(buf, 72),
        )?)
    }
}

fn decode_payload(payload: &[u8]) -> Result<OwnedReplayFrame, ReplayError> {
    if payload.len() < RECORD_FIXED_BYTES {
        return Err(ReplayError::TruncatedRecord("payload shorter than header"));
    }

    let timestamp = TimestampNs::new(read_u64(payload, 0));
    let frame_id = FrameId::new(read_u64(payload, 8));
    let width = read_u32(payload, 16) as usize;
    let height = read_u32(payload, 20) as usize;
    let pt_count = read_u32(payload, 24) as usize;
    let has_right = (payload[28] & 1) != 0;
    let left_missing = (payload[28] & 2) != 0;
    let imu_count = read_u32(payload, 29) as usize;
    let has_scale = payload[33];
    let scale_val = read_f64(payload, 34);
    let metric_scale_hint = if has_scale == 1 {
        Some(scale_val)
    } else {
        None
    };

    let recorded_telemetry = decode_telemetry(&payload[42..RECORD_FIXED_BYTES])?;

    let frame_bytes = width
        .checked_mul(height)
        .ok_or(ReplayError::CorruptedPayload("pixel dimensions overflow"))?;
    let pixel_bytes = if left_missing { 0 } else { frame_bytes };
    let right_bytes = if has_right { frame_bytes } else { 0 };
    let point_bytes = pt_count
        .checked_mul(24)
        .ok_or(ReplayError::CorruptedPayload("point count overflow"))?;
    let imu_bytes = imu_count
        .checked_mul(IMU_SAMPLE_BYTES)
        .ok_or(ReplayError::CorruptedPayload("imu count overflow"))?;
    let expected_total = RECORD_FIXED_BYTES
        .checked_add(pixel_bytes)
        .and_then(|v| v.checked_add(right_bytes))
        .and_then(|v| v.checked_add(point_bytes))
        .and_then(|v| v.checked_add(imu_bytes))
        .ok_or(ReplayError::CorruptedPayload("record length overflow"))?;

    if payload.len() != expected_total {
        return Err(ReplayError::CorruptedPayload("record size mismatch"));
    }

    let mut off = RECORD_FIXED_BYTES;
    let gray_pixels = payload[off..off + pixel_bytes].to_vec();
    off += pixel_bytes;

    let right_gray_pixels = if has_right {
        let r = payload[off..off + right_bytes].to_vec();
        off += right_bytes;
        Some(r)
    } else {
        None
    };

    let mut point_cloud = Vec::with_capacity(pt_count);
    for _ in 0..pt_count {
        point_cloud.push(Point3d::new(
            read_f64(payload, off),
            read_f64(payload, off + 8),
            read_f64(payload, off + 16),
        ));
        off += 24;
    }

    let mut imu_samples = Vec::with_capacity(imu_count);
    for _ in 0..imu_count {
        imu_samples.push(ImuSample {
            timestamp: TimestampNs::new(read_u64(payload, off)),
            gyro_rad_s: [
                read_f64(payload, off + 8),
                read_f64(payload, off + 16),
                read_f64(payload, off + 24),
            ],
            accel_m_s2: [
                read_f64(payload, off + 32),
                read_f64(payload, off + 40),
                read_f64(payload, off + 48),
            ],
        });
        off += IMU_SAMPLE_BYTES;
    }

    Ok(OwnedReplayFrame {
        timestamp,
        frame_id,
        width,
        height,
        gray_pixels,
        right_gray_pixels,
        point_cloud,
        imu_samples,
        metric_scale_hint,
        recorded_telemetry,
    })
}

fn decode_telemetry(bytes: &[u8]) -> Result<FrameTelemetry, ReplayError> {
    if bytes.len() != CANONICAL_TELEMETRY_BYTES {
        return Err(ReplayError::CorruptedPayload(
            "invalid telemetry byte length",
        ));
    }
    let timestamp = TimestampNs::new(read_u64(bytes, 0));
    let frame_id = FrameId::new(read_u64(bytes, 8));
    let tracking_state = TrackingState::from_u8(bytes[16])
        .ok_or(ReplayError::CorruptedPayload("invalid tracking state"))?;

    let mut b_vo = [0_u8; 56];
    b_vo.copy_from_slice(&bytes[17..73]);
    let vo_pose = Pose3::from_canonical_bytes(&b_vo)?;

    let mut b_icp = [0_u8; 56];
    b_icp.copy_from_slice(&bytes[73..129]);
    let icp_pose = Pose3::from_canonical_bytes(&b_icp)?;

    let mut b_fused = [0_u8; 56];
    b_fused.copy_from_slice(&bytes[129..185]);
    let fused_pose = Pose3::from_canonical_bytes(&b_fused)?;

    Ok(FrameTelemetry {
        timestamp,
        frame_id,
        tracking_state,
        vo_pose,
        icp_pose,
        fused_pose,
        keypoint_count: read_u32(bytes, 185),
        match_count: read_u32(bytes, 189),
        vo_inlier_count: read_u32(bytes, 193),
        icp_inlier_count: read_u32(bytes, 197),
        icp_rmse_m: read_f64(bytes, 201),
        apriltag_count: read_u32(bytes, 209),
    })
}

fn read_exact_or_truncated<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    what: &'static str,
) -> Result<(), ReplayError> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
            Err(ReplayError::TruncatedRecord(what))
        }
        Err(err) => Err(ReplayError::Io(err)),
    }
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    let mut b = [0_u8; 4];
    b.copy_from_slice(&buf[off..off + 4]);
    u32::from_le_bytes(b)
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> u64 {
    let mut b = [0_u8; 8];
    b.copy_from_slice(&buf[off..off + 8]);
    u64::from_le_bytes(b)
}

#[inline]
fn read_f64(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(read_u64(buf, off).to_le_bytes())
}
