use rp_domain::FrameTelemetry;
use sha2::{Digest, Sha256};

#[derive(Debug, Default, Clone)]
pub struct TrajectoryHasher {
    hasher: Sha256,
    frame_count: u64,
}

impl TrajectoryHasher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            frame_count: 0,
        }
    }

    pub fn update(&mut self, telemetry: &FrameTelemetry) {
        self.hasher.update(telemetry.to_canonical_bytes());
        self.frame_count = self.frame_count.saturating_add(1);
    }

    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    #[must_use]
    pub fn finalize_hex(self) -> String {
        let digest = self.hasher.finalize();
        let mut out = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }
}
