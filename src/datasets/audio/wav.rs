use super::invalid;
use crate::{Result, Tensor};
use std::{fs, path::Path};

/// Samples are normalized F32 in channel-first order, shaped `[channels, frames]`.
#[derive(Debug)]
pub struct Waveform {
    pub samples: Tensor,
    pub sample_rate: u32,
}

fn u16le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}
fn u32le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Read a RIFF/WAVE file containing unsigned PCM8, signed PCM16/24/32 or IEEE F32.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Waveform> {
    let bytes = fs::read(path)?;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid("expected a RIFF/WAVE file"));
    }
    let riff_size = u32le(&bytes[4..8]) as usize;
    let mut chunks = bytes
        .get(8..)
        .and_then(|s| s.get(..riff_size))
        .and_then(|s| s.get(4..))
        .ok_or_else(|| invalid("invalid RIFF size"))?;
    let mut format = None;
    let mut data = None;
    while !chunks.is_empty() {
        let header = chunks
            .get(..8)
            .ok_or_else(|| invalid("truncated WAV chunk header"))?;
        let size = u32le(&header[4..]) as usize;
        let body = chunks[8..]
            .get(..size)
            .ok_or_else(|| invalid("truncated WAV chunk"))?;
        let field = match &header[..4] {
            b"fmt " => Some(&mut format),
            b"data" => Some(&mut data),
            _ => None,
        };
        if let Some(field) = field
            && field.replace(body).is_some()
        {
            return Err(invalid("duplicate WAV format or data chunk"));
        }
        let tail = &chunks[8 + size..];
        // Some writers omit the pad byte for an odd-length final data chunk.
        chunks = if size % 2 == 1 && !tail.is_empty() {
            &tail[1..]
        } else {
            tail
        };
    }
    let format = format
        .filter(|f| f.len() >= 16)
        .ok_or_else(|| invalid("missing WAV format"))?;
    let data = data.ok_or_else(|| invalid("missing WAV data"))?;
    let encoding = u16le(format);
    let channels = usize::from(u16le(&format[2..]));
    let sample_rate = u32le(&format[4..]);
    let bits = u16le(&format[14..]);
    if !matches!((encoding, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
        return Err(invalid(format!(
            "unsupported WAV encoding {encoding} with {bits} bits"
        )));
    }
    let width = usize::from(bits / 8);
    let frame_size = width * channels;
    if sample_rate == 0
        || frame_size == 0
        || usize::from(u16le(&format[12..])) != frame_size
        || !data.len().is_multiple_of(frame_size)
    {
        return Err(invalid(
            "inconsistent WAV sample rate, block alignment or data length",
        ));
    }
    let frames = data.len() / frame_size;
    let mut values = Vec::new();
    values
        .try_reserve_exact(data.len() / width)
        .map_err(|_| invalid("waveform too large"))?;
    for channel in 0..channels {
        for frame in data.chunks_exact(frame_size) {
            let value = &frame[channel * width..];
            let sample = match (encoding, bits) {
                (1, 8) => (f32::from(value[0]) - 128.) / 128.,
                (1, 16) => f32::from(i16::from_le_bytes([value[0], value[1]])) / 32768.,
                (1, 24) => {
                    (i32::from_le_bytes([0, value[0], value[1], value[2]]) as f32) / 2147483648.
                }
                (1, 32) => (u32le(value) as i32 as f32) / 2147483648.,
                _ => f32::from_bits(u32le(value)),
            };
            values.push(sample.to_bits());
        }
    }
    Ok(Waveform {
        samples: Tensor::from_f32_bits(values, [channels, frames])?,
        sample_rate,
    })
}
