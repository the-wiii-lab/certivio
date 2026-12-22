pub mod clock;
pub mod graph;
mod stereo_runtime;

pub use clock::{ClockMode, RobotClock};
pub use graph::{GraphConfig, GraphLifecycle, IcpMode, PerceptionGraph, RuntimeError, TaskNodeSpec};
pub use rp_domain::StereoCalibration;
pub use rp_vision::StereoPipelineMode;
pub use stereo_runtime::{STATIC_DAG_EDGES, STATIC_DAG_NODES, static_dag_dot};

#[cfg(test)]
mod tests {
    use rp_domain::{FrameId, FrameInput, PinholeRadTan, TimestampNs};

    use super::*;

    #[test]
    fn graph_lifecycle_transitions_and_clock_monotonicity_are_enforced() {
        let mut cfg = GraphConfig::euroc_default(ClockMode::Replay);
        cfg.intrinsics =
            PinholeRadTan::new(64, 48, 50.0, 50.0, 32.0, 24.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                .ok()
                .unwrap_or_else(PinholeRadTan::euroc_cam0_default);

        let mut graph = PerceptionGraph::build(cfg)
            .ok()
            .unwrap_or_else(|| unreachable!());
        assert_eq!(graph.lifecycle(), GraphLifecycle::Configured);

        let gray = vec![80_u8; 64 * 48];
        let input0 = FrameInput {
            timestamp: TimestampNs::new(100_000_000),
            frame_id: FrameId::new(0),
            width: 64,
            height: 48,
            gray_pixels: &gray,
            point_cloud: &[],
            imu_samples: &[],
            metric_scale_hint: None,
        };
        assert!(matches!(
            graph.tick(&input0),
            Err(RuntimeError::InvalidLifecycle { .. })
        ));

        assert!(graph.start().is_ok());
        assert_eq!(graph.lifecycle(), GraphLifecycle::Running);
        assert!(matches!(
            graph.start(),
            Err(RuntimeError::InvalidLifecycle { .. })
        ));
        assert!(graph.tick(&input0).is_ok());

        let non_mono = FrameInput {
            timestamp: TimestampNs::new(90_000_000),
            frame_id: FrameId::new(1),
            width: 64,
            height: 48,
            gray_pixels: &gray,
            point_cloud: &[],
            imu_samples: &[],
            metric_scale_hint: None,
        };
        assert!(matches!(
            graph.tick(&non_mono),
            Err(RuntimeError::Domain(_))
        ));

        assert!(graph.drain().is_ok());
        assert_eq!(graph.lifecycle(), GraphLifecycle::Drained);
        assert!(matches!(
            graph.drain(),
            Err(RuntimeError::InvalidLifecycle { .. })
        ));

        graph.reset();
        assert_eq!(graph.lifecycle(), GraphLifecycle::Configured);

        let dot = static_dag_dot();
        assert!(dot.contains("stereo_pnp_ba"));
        assert!(dot.contains("imu_preint"));
    }
}
