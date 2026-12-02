use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt, SeekFrom},
};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentRange {
    pub start_sample: u64,
    pub end_sample: u64,
}

/// Hard upper bound for every generated audio segment. Boundaries are
/// represented as source frame indices, so this never accumulates timestamp
/// rounding error.
pub const MAX_SEGMENT_SECONDS: u64 = 5;

pub fn max_segment_frames(sample_rate: u32) -> Result<u64, String> {
    if sample_rate == 0 {
        return Err("sample rate must be greater than zero".into());
    }
    u64::from(sample_rate)
        .checked_mul(MAX_SEGMENT_SECONDS)
        .ok_or_else(|| "maximum segment frame count overflow".into())
}

pub fn segment_id(job_id: Uuid, index: usize) -> String {
    format!("{}-segment-{index:06}", job_id.simple())
}

/// Compatibility helper for callers that have a decoded beat-grid document.
pub fn ranges_from_beat_grid(grid: &Value, frames: u64, max_frames: u64) -> Vec<SegmentRange> {
    let boundaries = grid
        .pointer("/analysis/downbeats")
        .and_then(Value::as_array)
        .map(|downbeats| {
            downbeats
                .iter()
                .filter_map(|beat| beat.get("samplePosition").and_then(Value::as_u64))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    ranges_from_boundaries(&boundaries, frames, max_frames)
}

/// Split a source-frame timeline at explicit boundaries and at a duration cap.
/// An empty boundary list produces fixed maximum-size transfer segments.
pub fn ranges_from_boundaries(
    source_boundaries: &[u64],
    frames: u64,
    max_frames: u64,
) -> Vec<SegmentRange> {
    if frames == 0 || max_frames == 0 {
        return Vec::new();
    }
    let mut boundaries = vec![0, frames];
    boundaries.extend(
        source_boundaries
            .iter()
            .copied()
            .filter(|sample| *sample > 0 && *sample < frames),
    );
    boundaries.sort_unstable();
    boundaries.dedup();
    let source_ranges = boundaries
        .windows(2)
        .filter_map(|pair| {
            (pair[0] < pair[1]).then_some(SegmentRange {
                start_sample: pair[0],
                end_sample: pair[1],
            })
        })
        .collect::<Vec<_>>();

    // Preserve each supplied source boundary and subdivide longer ranges so
    // no transfer segment exceeds the hard duration cap.
    let mut bounded = Vec::new();
    for range in source_ranges {
        let mut start = range.start_sample;
        while start < range.end_sample {
            let end = start.saturating_add(max_frames).min(range.end_sample);
            bounded.push(SegmentRange {
                start_sample: start,
                end_sample: end,
            });
            start = end;
        }
    }
    bounded
}

/// Write a frame-aligned PCM/float WAV range without decoding or re-encoding
/// samples. The returned SHA-256 covers the complete output WAV bytes.
pub async fn write_wav_segment(
    source: &Path,
    destination: &Path,
    range: SegmentRange,
    expected_rate: u32,
    expected_channels: u16,
) -> Result<(u64, String), String> {
    if range.start_sample >= range.end_sample {
        return Err("segment range is empty".into());
    }
    if range.end_sample - range.start_sample > max_segment_frames(expected_rate)? {
        return Err("segment exceeds the 5-second duration limit".into());
    }
    let mut input = fs::File::open(source)
        .await
        .map_err(|e| format!("open source WAV: {e}"))?;
    let length = input
        .metadata()
        .await
        .map_err(|e| format!("stat source WAV: {e}"))?
        .len();
    let header_len = usize::try_from(length.min(65_536)).unwrap_or(65_536);
    let mut header = vec![0; header_len];
    input
        .read_exact(&mut header)
        .await
        .map_err(|e| format!("read WAV header: {e}"))?;
    let info = parse_wav(&header, length)?;
    if info.sample_rate != expected_rate || info.channels != expected_channels {
        return Err("source WAV does not match project sample metadata".into());
    }
    if range.end_sample > info.frames {
        return Err("segment boundary exceeds source WAV frames".into());
    }
    let data_len = range
        .end_sample
        .checked_sub(range.start_sample)
        .and_then(|frames| frames.checked_mul(u64::from(info.block_align)))
        .ok_or("segment byte length overflow")?;
    let padding = data_len & 1;
    let riff_size = 36_u64
        .checked_add(data_len)
        .and_then(|size| size.checked_add(padding))
        .ok_or("segment WAV size overflow")?;
    if data_len > u32::MAX as u64 || riff_size > u32::MAX as u64 {
        return Err("segment exceeds RIFF/WAV size limit".into());
    }
    let parent = destination
        .parent()
        .ok_or("segment destination has no parent directory")?;
    fs::create_dir_all(parent)
        .await
        .map_err(|e| format!("create segment directory: {e}"))?;
    let temp = parent.join(format!(".{}.tmp", Uuid::new_v4()));
    let result = async {
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .await
            .map_err(|e| format!("create segment temp file: {e}"))?;
        let wav_header = make_wav_header(info, data_len, riff_size);
        let mut digest = Sha256::new();
        output
            .write_all(&wav_header)
            .await
            .map_err(|e| format!("write segment header: {e}"))?;
        digest.update(&wav_header);
        let sample_offset = range
            .start_sample
            .checked_mul(u64::from(info.block_align))
            .ok_or("segment source offset overflow")?;
        let byte_offset = info
            .data_offset
            .checked_add(sample_offset)
            .ok_or("segment source offset overflow")?;
        input
            .seek(SeekFrom::Start(byte_offset))
            .await
            .map_err(|e| format!("seek source WAV: {e}"))?;
        let mut remaining = data_len;
        let mut buffer = vec![0; 1024 * 1024];
        while remaining > 0 {
            let take = remaining.min(buffer.len() as u64) as usize;
            input
                .read_exact(&mut buffer[..take])
                .await
                .map_err(|e| format!("read source segment audio: {e}"))?;
            output
                .write_all(&buffer[..take])
                .await
                .map_err(|e| format!("write segment audio: {e}"))?;
            digest.update(&buffer[..take]);
            remaining -= take as u64;
        }
        if padding != 0 {
            output
                .write_all(&[0])
                .await
                .map_err(|e| format!("write WAV data padding: {e}"))?;
            digest.update([0]);
        }
        output
            .flush()
            .await
            .map_err(|e| format!("flush segment WAV: {e}"))?;
        output
            .sync_all()
            .await
            .map_err(|e| format!("sync segment WAV: {e}"))?;
        drop(output);
        fs::rename(&temp, destination)
            .await
            .map_err(|e| format!("publish segment WAV: {e}"))?;
        Ok::<_, String>((
            wav_header.len() as u64 + data_len + padding,
            format!("{:x}", digest.finalize()),
        ))
    }
    .await;
    if result.is_err() {
        let _ = fs::remove_file(&temp).await;
    }
    result
}

#[derive(Clone, Copy)]
struct WavInfo {
    format: u16,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits: u16,
    frames: u64,
    data_offset: u64,
}

fn parse_wav(bytes: &[u8], file_len: u64) -> Result<WavInfo, String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid RIFF/WAVE source".into());
    }
    let mut offset = 12_usize;
    let mut format = None;
    let mut channels = None;
    let mut rate = None;
    let mut align = None;
    let mut bits = None;
    let mut data = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .map_err(|_| "invalid WAV chunk size")?,
        ) as usize;
        let body = offset + 8;
        let end = body.checked_add(size).ok_or("WAV chunk offset overflow")?;
        if id == b"data" {
            data = Some((body as u64, size as u64));
            break;
        }
        if end > bytes.len() {
            return Err("WAV header chunk is incomplete or exceeds the header limit".into());
        }
        match id {
            b"fmt " if size >= 16 => {
                format = Some(u16::from_le_bytes(
                    bytes[body..body + 2].try_into().unwrap(),
                ));
                channels = Some(u16::from_le_bytes(
                    bytes[body + 2..body + 4].try_into().unwrap(),
                ));
                rate = Some(u32::from_le_bytes(
                    bytes[body + 4..body + 8].try_into().unwrap(),
                ));
                align = Some(u16::from_le_bytes(
                    bytes[body + 12..body + 14].try_into().unwrap(),
                ));
                bits = Some(u16::from_le_bytes(
                    bytes[body + 14..body + 16].try_into().unwrap(),
                ));
            }
            _ => {}
        }
        offset = end + (size & 1);
    }
    let format = format.ok_or("WAV fmt chunk is missing")?;
    let channels = channels.ok_or("WAV channel count is missing")?;
    let sample_rate = rate.ok_or("WAV sample rate is missing")?;
    let block_align = align.ok_or("WAV block alignment is missing")?;
    let bits = bits.ok_or("WAV sample width is missing")?;
    let (data_offset, data_len) = data.ok_or("WAV data chunk is missing")?;
    if !matches!(format, 1 | 3)
        || channels == 0
        || !matches!(bits, 8 | 16 | 24 | 32)
        || u32::from(block_align) != u32::from(channels) * u32::from(bits) / 8
        || data_offset + data_len > file_len
        || data_len % u64::from(block_align) != 0
    {
        return Err("unsupported or malformed PCM WAV layout".into());
    }
    Ok(WavInfo {
        format,
        channels,
        sample_rate,
        block_align,
        bits,
        frames: data_len / u64::from(block_align),
        data_offset,
    })
}

fn make_wav_header(info: WavInfo, data_len: u64, riff_len: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_len as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&info.format.to_le_bytes());
    out.extend_from_slice(&info.channels.to_le_bytes());
    out.extend_from_slice(&info.sample_rate.to_le_bytes());
    let byte_rate = info.sample_rate.saturating_mul(u32::from(info.block_align));
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&info.block_align.to_le_bytes());
    out.extend_from_slice(&info.bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use serde_json::json;

    #[test]
    fn uses_detected_frame_downbeats_and_exact_final_frame() {
        let grid = json!({"analysis":{"downbeats":[{"samplePosition":100},{"samplePosition":200},{"samplePosition":900}]}});
        assert_eq!(
            ranges_from_beat_grid(&grid, 250, 100),
            vec![
                SegmentRange {
                    start_sample: 0,
                    end_sample: 100
                },
                SegmentRange {
                    start_sample: 100,
                    end_sample: 200
                },
                SegmentRange {
                    start_sample: 200,
                    end_sample: 250
                }
            ]
        );
        assert_eq!(
            ranges_from_beat_grid(&json!({"analysis":{"downbeats":[]}}), 25, 100),
            vec![SegmentRange {
                start_sample: 0,
                end_sample: 25
            }]
        );
    }

    #[test]
    fn caps_segments_at_five_seconds_using_integer_frames_and_preserves_tail() {
        for sample_rate in [22_050, 44_100, 48_000] {
            let max_frames = max_segment_frames(sample_rate).unwrap();
            let frames = max_frames * 2 + 17;
            let ranges =
                ranges_from_beat_grid(&json!({"analysis":{"downbeats":[]}}), frames, max_frames);
            assert_eq!(
                ranges
                    .iter()
                    .map(|range| range.end_sample - range.start_sample)
                    .collect::<Vec<_>>(),
                vec![max_frames, max_frames, 17],
                "incorrect frame partition at {sample_rate} Hz"
            );
            assert_eq!(ranges.first().unwrap().start_sample, 0);
            assert_eq!(ranges.last().unwrap().end_sample, frames);
            for pair in ranges.windows(2) {
                assert_eq!(pair[0].end_sample, pair[1].start_sample);
            }
            for range in &ranges {
                let count = range.end_sample - range.start_sample;
                assert!(count <= max_frames);
                assert!(count as f64 / f64::from(sample_rate) <= 5.0);
            }
        }
    }

    #[test]
    fn long_downbeat_intervals_are_subdivided_without_moving_beat_samples() {
        let sample_rate = 48_000;
        let max_frames = max_segment_frames(sample_rate).unwrap();
        let frames = max_frames * 2 + 123;
        let downbeat = max_frames + 19;
        let grid = json!({"analysis":{"downbeats":[{"timeSeconds":downbeat as f64 / sample_rate as f64,"samplePosition":downbeat}]}});
        let ranges = ranges_from_beat_grid(&grid, frames, max_frames);

        assert_eq!(
            ranges
                .iter()
                .map(|range| range.end_sample - range.start_sample)
                .collect::<Vec<_>>(),
            vec![max_frames, 19, max_frames, 104]
        );
        let (segment_index, segment) = ranges
            .iter()
            .enumerate()
            .find(|(_, range)| range.start_sample <= downbeat && downbeat < range.end_sample)
            .unwrap();
        let local_frame = downbeat - segment.start_sample;
        assert_eq!(segment.start_sample + local_frame, downbeat);
        assert_eq!(segment_index, 2);
        assert_eq!(
            downbeat,
            (downbeat as f64 / sample_rate as f64 * sample_rate as f64).round() as u64
        );
    }

    #[tokio::test]
    async fn copies_stereo_pcm_ranges_without_changing_sample_bytes() {
        let dir = std::env::temp_dir().join(format!("dubpad-segment-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).await.unwrap();
        let source = dir.join("source.wav");
        let target = dir.join("slice.wav");
        let spec = WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::create(&source, spec).unwrap();
        for value in 0_i16..20 {
            writer.write_sample(value).unwrap();
        }
        writer.finalize().unwrap();
        let (size, _) = write_wav_segment(
            &source,
            &target,
            SegmentRange {
                start_sample: 2,
                end_sample: 7,
            },
            48_000,
            2,
        )
        .await
        .unwrap();
        let reader = hound::WavReader::open(&target).unwrap();
        assert_eq!(size, std::fs::metadata(&target).unwrap().len());
        assert_eq!(reader.duration(), 5);
        assert_eq!(
            reader
                .into_samples::<i16>()
                .map(Result::unwrap)
                .collect::<Vec<_>>(),
            (4_i16..14).collect::<Vec<_>>()
        );
        fs::remove_dir_all(dir).await.unwrap();
    }

    #[tokio::test]
    async fn downbeat_segments_reconstruct_all_stems_without_sample_changes() {
        let dir = std::env::temp_dir().join(format!("dubpad-downbeat-rebuild-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).await.unwrap();
        let stems = ["drums", "bass", "other", "vocals"];
        let frames = 257_u64;
        let grid = json!({"analysis":{"downbeats":[
            {"samplePosition":192}, {"samplePosition":64},
            {"samplePosition":128}, {"samplePosition":128}
        ]}});
        let ranges = ranges_from_beat_grid(&grid, frames, 100);
        assert_eq!(
            ranges,
            vec![
                SegmentRange {
                    start_sample: 0,
                    end_sample: 64
                },
                SegmentRange {
                    start_sample: 64,
                    end_sample: 128
                },
                SegmentRange {
                    start_sample: 128,
                    end_sample: 192
                },
                SegmentRange {
                    start_sample: 192,
                    end_sample: 257
                },
            ]
        );

        let spec = WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut originals: std::collections::HashMap<&str, Vec<i16>> =
            std::collections::HashMap::new();
        let mut reconstructed: std::collections::HashMap<&str, Vec<i16>> = stems
            .iter()
            .map(|stem| (*stem, Vec::with_capacity(frames as usize * 2)))
            .collect();
        for (stem_index, stem) in stems.iter().enumerate() {
            let source = dir.join(format!("{stem}.wav"));
            let mut writer = WavWriter::create(&source, spec).unwrap();
            let mut samples = Vec::with_capacity(frames as usize * 2);
            for frame in 0..frames as i16 {
                let left = stem_index as i16 * 5_000 + frame * 7;
                let right = -left;
                writer.write_sample(left).unwrap();
                writer.write_sample(right).unwrap();
                samples.extend([left, right]);
            }
            writer.finalize().unwrap();
            originals.insert(stem, samples);
        }

        for (index, range) in ranges.iter().copied().enumerate() {
            for stem in stems {
                let source = dir.join(format!("{stem}.wav"));
                let target = dir.join(format!("segment-{index}-{stem}.wav"));
                write_wav_segment(&source, &target, range, 48_000, 2)
                    .await
                    .unwrap();

                let mut reader = hound::WavReader::open(target).unwrap();
                assert_eq!(
                    reader.duration(),
                    (range.end_sample - range.start_sample) as u32
                );
                let samples = reader
                    .samples::<i16>()
                    .map(Result::unwrap)
                    .collect::<Vec<_>>();
                reconstructed.get_mut(stem).unwrap().extend(samples);
            }
        }

        for stem in stems {
            let source = dir.join(format!("{stem}.wav"));
            let mut reader = hound::WavReader::open(source).unwrap();
            let original = reader
                .samples::<i16>()
                .map(Result::unwrap)
                .collect::<Vec<_>>();
            assert_eq!(
                originals[stem], original,
                "{stem} test fixture is malformed"
            );
            assert_eq!(
                reconstructed[stem], original,
                "{stem} changed across boundaries"
            );
            assert_eq!(reconstructed[stem].len(), frames as usize * 2);
        }

        fs::remove_dir_all(dir).await.unwrap();
    }
}
