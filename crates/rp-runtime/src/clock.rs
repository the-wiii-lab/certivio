use rp_domain::{DomainError, TimestampNs};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockMode {
    Live,
    Replay,
}

#[derive(Debug, Clone)]
pub struct RobotClock {
    mode: ClockMode,
    last_timestamp: Option<TimestampNs>,
    ticks: u64,
}

impl RobotClock {
    #[must_use]
    pub const fn new(mode: ClockMode) -> Self {
        Self {
            mode,
            last_timestamp: None,
            ticks: 0,
        }
    }

    pub fn advance(&mut self, next: TimestampNs) -> Result<u64, DomainError> {
        let dt_ns = if let Some(prev) = self.last_timestamp {
            next.checked_delta_ns(prev)?
        } else {
            0
        };
        self.last_timestamp = Some(next);
        self.ticks = self.ticks.saturating_add(1);
        Ok(dt_ns)
    }

    pub fn reset(&mut self) {
        self.last_timestamp = None;
        self.ticks = 0;
    }

    #[must_use]
    pub const fn mode(&self) -> ClockMode {
        self.mode
    }

    #[must_use]
    pub const fn last_timestamp(&self) -> Option<TimestampNs> {
        self.last_timestamp
    }

    #[must_use]
    pub const fn ticks(&self) -> u64 {
        self.ticks
    }
}
