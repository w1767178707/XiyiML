use super::{Records, Split, invalid};
use crate::data::Sample;
use crate::{Result, Tensor};
use std::fs::File;
use std::io::{Read, Seek};
use std::ops::Range;
use std::path::Path;

/// A view of the selected time steps of every MovingMNIST sequence.
#[derive(Debug)]
pub struct MovingMnist {
    records: Records,
    sequences: usize,
    frames: Range<usize>,
}

impl MovingMnist {
    pub fn len(&self) -> usize {
        self.sequences
    }

    pub fn is_empty(&self) -> bool {
        self.sequences == 0
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Original U8 frames in chronological order, each 64×64 pixels.
    pub fn frames_u8(&self, index: usize) -> Result<Vec<u8>> {
        if index >= self.sequences {
            return Err(invalid("sequence index out of range"));
        }
        let mut data = vec![0; self.frames.len() * 4096];
        for (frame, chunk) in self
            .frames
            .clone()
            .zip(data.as_chunks_mut::<4096>().0.iter_mut())
        {
            self.records.read(frame * self.sequences + index, chunk)?;
        }
        Ok(data)
    }

    /// Normalized F32 video with shape `[time, 1, 64, 64]`.
    pub fn get(&self, index: usize) -> Result<Tensor> {
        let data = self
            .frames_u8(index)?
            .into_iter()
            .map(|b| f32::from(b) / 255.)
            .collect();
        Tensor::from_f32_values(data, vec![self.frames.len(), 1, 64, 64])
    }

    /// Split this view's frames into inputs and future-frame regression targets.
    pub fn forecast(&self, index: usize, context_frames: usize) -> Result<Sample> {
        if context_frames == 0 || context_frames >= self.frames.len() {
            return Err(invalid("forecast requires both context and target frames"));
        }
        let video = self.get(index)?;
        Ok(Sample {
            input: video.narrow(0, 0, context_frames)?,
            target: video.narrow(0, context_frames, self.frames.len() - context_frames)?,
        })
    }
}

/// Read an extracted mnist_test_seq.npy. Train selects frames before split_frame and
/// Test selects the rest, across the same sequences. None returns all 20 frames.
pub fn moving_mnist(
    path: impl AsRef<Path>,
    split: Option<Split>,
    split_frame: usize,
) -> Result<MovingMnist> {
    if !(1..20).contains(&split_frame) {
        return Err(invalid("MovingMNIST split frame must be in 1..20"));
    }
    let mut file = File::open(path)?;
    let mut preamble = [0; 8];
    file.read_exact(&mut preamble)?;
    if &preamble[..6] != b"\x93NUMPY" || preamble[7] != 0 {
        return Err(invalid("invalid NPY signature or version"));
    }
    let mut len = [0; 4];
    match preamble[6] {
        1 => file.read_exact(&mut len[..2])?,
        2 | 3 => file.read_exact(&mut len)?,
        _ => return Err(invalid("unsupported NPY version")),
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > 65536 {
        return Err(invalid("NPY header exceeds 64 KiB"));
    }
    let mut header = vec![0; len];
    file.read_exact(&mut header)?;
    let header =
        std::str::from_utf8(&header).map_err(|_| invalid("invalid NPY header encoding"))?;
    let sequences = parse_shape(header)?;
    let offset = file.stream_position()?;
    let records = Records::new(file, offset, 4096)?;
    if sequences.checked_mul(20) != Some(records.count) {
        return Err(invalid("MovingMNIST shape disagrees with file length"));
    }
    let frames = match split {
        None => 0..20,
        Some(Split::Train) => 0..split_frame,
        Some(Split::Test) => split_frame..20,
    };
    Ok(MovingMnist {
        records,
        sequences,
        frames,
    })
}

fn parse_shape(header: &str) -> Result<usize> {
    let dict = header
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| invalid("expected NPY header dictionary"))?;
    let (prefix, dims) = dict
        .split_once('(')
        .ok_or_else(|| invalid("missing NPY shape"))?;
    let (dims, suffix) = dims
        .split_once(')')
        .ok_or_else(|| invalid("unterminated NPY shape"))?;
    let dims: Vec<usize> = dims
        .trim()
        .trim_end_matches(',')
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| invalid("invalid NPY dimension"))?;
    let [20, sequences, 64, 64] = dims.as_slice() else {
        return Err(invalid("expected NPY shape [20, sequences, 64, 64]"));
    };
    let fields = format!("{prefix}(){suffix}");
    let mut seen = [false; 3];
    for field in fields.trim().trim_end_matches(',').split(',') {
        let (key, value) = field
            .split_once(':')
            .ok_or_else(|| invalid("invalid NPY header field"))?;
        let i = match (key.trim(), value.trim()) {
            ("'descr'" | "\"descr\"", "'|u1'" | "\"|u1\"") => 0,
            ("'fortran_order'" | "\"fortran_order\"", "False") => 1,
            ("'shape'" | "\"shape\"", "()") => 2,
            _ => return Err(invalid("expected C-order uint8 NPY data")),
        };
        if seen[i] {
            return Err(invalid("duplicate NPY header field"));
        }
        seen[i] = true;
    }
    if !seen.into_iter().all(|b| b) || *sequences == 0 {
        return Err(invalid("missing NPY metadata or empty dataset"));
    }
    Ok(*sequences)
}
