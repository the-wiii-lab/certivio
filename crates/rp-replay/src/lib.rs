pub mod format;
pub mod hash;
pub mod mcap_export;

pub use format::{
    LOG_MAGIC, LOG_VERSION, LogHeader, OwnedReplayFrame, RecordIndexEntry, ReplayError,
    ReplayReader, ReplayWriter,
};
pub use hash::TrajectoryHasher;
pub use mcap_export::export_rplog_to_mcap;

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use proptest::prelude::*;
    use rp_domain::{
        FrameId, FrameInput, FrameTelemetry, ImuSample, PinholeRadTan, Point3d, Pose3,
        StereoCalibration, TimestampNs, TrackingState,
    };

    use super::*;

    fn sample_telemetry(ts: u64, fid: u64) -> FrameTelemetry {
        FrameTelemetry {
            timestamp: TimestampNs::new(ts),
            frame_id: FrameId::new(fid),
            tracking_state: TrackingState::Tracking,
            vo_pose: Pose3::identity(),
            icp_pose: Pose3::identity(),
            fused_pose: Pose3::identity(),
            keypoint_count: 120,
            match_count: 95,
            vo_inlier_count: 80,
            icp_inlier_count: 250,
            icp_rmse_m: 0.004,
            apriltag_count: 0,
        }
    }

    #[test]
    fn replay_roundtrip_seek_and_crc_corruption_detection() {
        let intrinsics =
            PinholeRadTan::new(32, 24, 30.0, 30.0, 16.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .ok()
                .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
        let header = LogHeader {
            version: LOG_VERSION,
            run_seed: 1337,
            intrinsics,
            stereo_calib: Some(StereoCalibration {
                cam1_intrinsics: intrinsics,
                t_body_from_cam0: Pose3::identity(),
                t_body_from_cam1: Pose3::identity(),
            }),
            stereo_mode: 4,
            enable_apriltag: true,
            icp_point_to_plane: false,
        };

        let mut raw = Vec::new();
        let writer_res = ReplayWriter::create(Cursor::new(&mut raw), header);
        assert!(writer_res.is_ok());
        if let Ok(mut writer) = writer_res {
            for i in 0..5_u64 {
                let pixels = vec![(i * 17) as u8; 32 * 24];
                let right_px = vec![(i * 19) as u8; 32 * 24];
                let pts = vec![Point3d::new(i as f64, 1.0, 2.0); 4];
                let imus = vec![ImuSample {
                    timestamp: TimestampNs::new(1_000_000 + i * 50_000_000),
                    gyro_rad_s: [0.01, -0.02, 0.03],
                    accel_m_s2: [0.0, 0.0, 9.81],
                }];
                let input = FrameInput {
                    timestamp: TimestampNs::new(1_000_000 + i * 50_000_000),
                    frame_id: FrameId::new(i),
                    width: 32,
                    height: 24,
                    gray_pixels: &pixels,
                    point_cloud: &pts,
                    imu_samples: &imus,
                    metric_scale_hint: Some(0.1),
                };
                let tel = sample_telemetry(1_000_000 + i * 50_000_000, i);
                assert!(writer.write_frame(&input, Some(&right_px), &tel).is_ok());
            }
            assert!(writer.flush().is_ok());
        }

        let reader_res = ReplayReader::open(Cursor::new(&raw));
        assert!(reader_res.is_ok());
        if let Ok(mut reader) = reader_res {
            assert_eq!(reader.len(), 5);
            assert!(reader.header().stereo_calib.is_some());
            assert!(!reader.header().intrinsics.is_equidistant());
            assert_eq!(reader.header().stereo_mode, 4);
            assert!(reader.header().enable_apriltag);
            assert!(!reader.header().icp_point_to_plane);
            let f3 = reader.read_by_frame_id(FrameId::new(3)).ok();
            assert!(f3.is_some());
            if let Some(frame) = f3 {
                assert_eq!(frame.frame_id, FrameId::new(3));
                assert_eq!(frame.gray_pixels[0], 51);
                assert_eq!(frame.right_gray_pixels.as_ref().map(|v| v[0]), Some(57));
                assert_eq!(frame.point_cloud.len(), 4);
                assert_eq!(frame.imu_samples.len(), 1);
            }
        }

        // Flip 1 bit inside the final frame payload and verify CRC catches it.
        let mut corrupted = raw.clone();
        let flip_pos = corrupted.len() - 10;
        corrupted[flip_pos] ^= 0x01;
        let reader_corrupt = ReplayReader::open(Cursor::new(&corrupted));
        if let Ok(mut reader) = reader_corrupt {
            let res = reader.read_at_index(4);
            assert!(matches!(res, Err(ReplayError::ChecksumMismatch { .. })));
        }

        // Truncate the stream and verify clean typed error.
        let truncated = &raw[..raw.len() - 5];
        let res_trunc = ReplayReader::open(Cursor::new(truncated));
        assert!(matches!(res_trunc, Err(ReplayError::TruncatedRecord(_))));

        // Verify valid MCAP archive export and message stream readability.
        let mut reader_mcap = ReplayReader::open(Cursor::new(&raw))
            .ok()
            .unwrap_or_else(|| unreachable!());
        let mut mcap_bytes = Vec::new();
        let exported = export_rplog_to_mcap(&mut reader_mcap, Cursor::new(&mut mcap_bytes));
        assert!(exported.is_ok());
        assert_eq!(exported.unwrap_or(0), 10);
        let stream = mcap::MessageStream::new(&mcap_bytes);
        assert!(stream.is_ok());
        if let Ok(iter) = stream {
            let decoded_count = iter.filter_map(Result::ok).count();
            assert_eq!(decoded_count, 10);
        }
    }

    proptest! {
        #[test]
        fn proptest_replay_arbitrary_pixels_roundtrip(
            seed in any::<u64>(),
            pixels in proptest::collection::vec(any::<u8>(), 64),
        ) {
            let intrinsics = PinholeRadTan::new(8, 8, 10.0, 10.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .ok()
                .unwrap_or_else(PinholeRadTan::euroc_cam0_default);
            let mut raw = Vec::new();
            let header = LogHeader {
                version: LOG_VERSION,
                run_seed: seed,
                intrinsics,
                stereo_calib: None,
                stereo_mode: 0,
                enable_apriltag: false,
                icp_point_to_plane: false,
            };
            let writer_res = ReplayWriter::create(Cursor::new(&mut raw), header);
            prop_assert!(writer_res.is_ok());
            if let Ok(mut writer) = writer_res {
                let input = FrameInput {
                    timestamp: TimestampNs::new(42),
                    frame_id: FrameId::new(7),
                    width: 8,
                    height: 8,
                    gray_pixels: &pixels,
                    point_cloud: &[],
                    imu_samples: &[],
                    metric_scale_hint: None,
                };
                let tel = sample_telemetry(42, 7);
                prop_assert!(writer.write_frame(&input, None, &tel).is_ok());
                prop_assert!(writer.flush().is_ok());
            }
            let reader_res = ReplayReader::open(Cursor::new(&raw));
            prop_assert!(reader_res.is_ok());
            if let Ok(mut reader) = reader_res {
                let decoded = reader.read_at_index(0).ok();
                prop_assert!(decoded.is_some());
                if let Some(frame) = decoded {
                    prop_assert_eq!(frame.gray_pixels, pixels);
                    prop_assert_eq!(frame.frame_id, FrameId::new(7));
                }
            }
        }
    }
}
