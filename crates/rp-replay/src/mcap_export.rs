use std::collections::BTreeMap;
use std::io::{Read, Seek, Write};

use mcap::Writer;
use mcap::records::MessageHeader;

use crate::format::{ReplayError, ReplayReader};

pub fn export_rplog_to_mcap<R: Read + Seek, W: Write + Seek>(
    reader: &mut ReplayReader<R>,
    writer: W,
) -> Result<u64, ReplayError> {
    let mut mcap_writer = Writer::new(writer)
        .map_err(|_| ReplayError::CorruptedPayload("MCAP writer init failed"))?;

    let telemetry_schema_id = mcap_writer
        .add_schema(
            "robopercept.FrameTelemetry",
            "jsonschema",
            br#"{"type":"object","title":"FrameTelemetry","properties":{"timestamp":{"type":"integer"},"frame_id":{"type":"integer"}}}"#,
        )
        .map_err(|_| ReplayError::CorruptedPayload("failed to add MCAP telemetry schema"))?;

    let metadata = BTreeMap::new();
    let telemetry_channel_id = mcap_writer
        .add_channel(
            telemetry_schema_id,
            "/robopercept/telemetry",
            "json",
            &metadata,
        )
        .map_err(|_| ReplayError::CorruptedPayload("failed to add MCAP telemetry channel"))?;

    let image_schema_id = mcap_writer
        .add_schema("robopercept.GrayImageRaw", "raw", b"u8-gray-row-major")
        .map_err(|_| ReplayError::CorruptedPayload("failed to add MCAP image schema"))?;

    let image_channel_id = mcap_writer
        .add_channel(image_schema_id, "/cam0/image_raw", "raw", &metadata)
        .map_err(|_| ReplayError::CorruptedPayload("failed to add MCAP image channel"))?;

    let mut message_count = 0_u64;
    for idx in 0..reader.len() {
        let frame = reader.read_at_index(idx)?;
        let ts = frame.timestamp.raw();
        let seq = frame.frame_id.raw() as u32;

        let json_bytes = serde_json::to_vec(&frame.recorded_telemetry)
            .map_err(|_| ReplayError::CorruptedPayload("failed to serialize telemetry JSON"))?;
        mcap_writer
            .write_to_known_channel(
                &MessageHeader {
                    channel_id: telemetry_channel_id,
                    sequence: seq,
                    log_time: ts,
                    publish_time: ts,
                },
                &json_bytes,
            )
            .map_err(|_| ReplayError::CorruptedPayload("failed to write MCAP telemetry"))?;
        message_count += 1;

        mcap_writer
            .write_to_known_channel(
                &MessageHeader {
                    channel_id: image_channel_id,
                    sequence: seq,
                    log_time: ts,
                    publish_time: ts,
                },
                &frame.gray_pixels,
            )
            .map_err(|_| ReplayError::CorruptedPayload("failed to write MCAP image"))?;
        message_count += 1;
    }

    mcap_writer
        .finish()
        .map_err(|_| ReplayError::CorruptedPayload("failed to finalize MCAP archive"))?;
    Ok(message_count)
}
