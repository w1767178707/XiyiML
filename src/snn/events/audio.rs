//! SHD and SSC recordings. HDF5 spike times are expressed in seconds.
use super::{DType, Error, Path, Result, Tensor, pad_sequence_collate};
use crate::random::Rng;
use std::{
    fs::File,
    io::{Cursor, Read, Seek},
    sync::Mutex,
};
mod hdf5;
fn bad() -> Error {
    Error::Format("invalid auditory samples, bins or unsupported HDF5 layout".into())
}
pub const AUDITORY_UNITS: usize = 700;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditoryFormat {
    SpikingHeidelbergDigits,
    SpikingSpeechCommands,
}
impl AuditoryFormat {
    pub fn classes(self) -> usize {
        match self {
            Self::SpikingHeidelbergDigits => 20,
            Self::SpikingSpeechCommands => 35,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditoryBinning {
    Time(usize),
    Count(usize),
    DurationMs(u32),
}
#[derive(Debug, Clone)]
pub struct AuditorySample {
    times: Vec<f64>,
    units: Vec<usize>,
    f32_times: bool,
}
impl AuditorySample {
    pub fn new(times: Vec<f64>, units: Vec<usize>) -> Result<Self> {
        if times.len() != units.len()
            || times.iter().any(|&x| x < 0. || !x.is_finite())
            || times.windows(2).any(|x| x[0] > x[1])
            || units.iter().any(|&i| i >= AUDITORY_UNITS)
        {
            return Err(bad());
        }
        Ok(Self {
            times,
            units,
            f32_times: false,
        })
    }
    pub fn times(&self) -> &[f64] {
        &self.times
    }
    pub fn units(&self) -> &[usize] {
        &self.units
    }
    fn bins(&self, binning: AuditoryBinning, mut emit: impl FnMut(usize, usize)) -> Result<usize> {
        let first = self.times.first().copied().unwrap_or(0.);
        let last = self.times.last().copied().unwrap_or(first);
        let cast = |x: f64| {
            if self.f32_times {
                f64::from(x as f32)
            } else {
                x
            }
        };
        let elapsed = |t: f64| cast(cast(t * 1000.) - cast(first * 1000.));
        let n = match binning {
            AuditoryBinning::Time(n) | AuditoryBinning::Count(n) => n,
            AuditoryBinning::DurationMs(0) => return Err(bad()),
            AuditoryBinning::DurationMs(ms) => {
                let frames = cast(elapsed(last) / f64::from(ms));
                if !frames.is_finite() {
                    return Err(bad());
                }
                (frames.ceil() as usize).max(1)
            }
        };
        if n == 0 || n > (128 << 20) / 8 / AUDITORY_UNITS {
            return Err(bad());
        }
        let mut bin = 0;
        let step = cast(cast(last - first) / n as f64);
        let count = self.units.len() / n;
        for (i, (&time, &unit)) in self.times.iter().zip(&self.units).enumerate() {
            bin = match binning {
                AuditoryBinning::Time(_) => {
                    while bin + 1 < n && time >= cast(cast(step * (bin + 1) as f64) + first) {
                        bin += 1;
                    }
                    bin
                }
                AuditoryBinning::Count(_) => i.checked_div(count).unwrap_or(n - 1).min(n - 1),
                AuditoryBinning::DurationMs(ms) => {
                    ((elapsed(time) / f64::from(ms)) as usize).min(n - 1)
                }
            };
            emit(i, bin * AUDITORY_UNITS + unit);
        }
        Ok(n)
    }
    pub fn frames(&self, binning: AuditoryBinning, dtype: DType) -> Result<Tensor> {
        if !dtype.is_floating() {
            return Err(bad());
        }
        let mut counts = Vec::new();
        let n = self.bins(binning, |_, j| {
            if j >= counts.len() {
                counts.resize((j / AUDITORY_UNITS + 1) * AUDITORY_UNITS, 0.);
            }
            counts[j] += 1.;
        })?;
        counts.resize(n * AUDITORY_UNITS, 0.);
        if !dtype.can_represent_finite(self.units.len() as f64)
            && counts.iter().any(|&x| !dtype.can_represent_finite(x))
        {
            return Err(bad());
        }
        Tensor::new_with_dtype(counts, [n, AUDITORY_UNITS], dtype)
    }
    pub fn weighted_frames(&self, binning: AuditoryBinning, weights: &Tensor) -> Result<Tensor> {
        if !weights.dtype().is_floating() || weights.shape() != [self.units.len()] {
            return Err(bad());
        }
        let mut indices = Vec::with_capacity(self.units.len());
        let n = self.bins(binning, |_, j| indices.push(j as i64))?;
        let idx = Tensor::from_i64(indices, weights.shape())?;
        Tensor::full(&[n * AUDITORY_UNITS], 0., weights.dtype())?
            .scatter_add(0, &idx, weights)?
            .reshape(&[n, AUDITORY_UNITS])
    }
}
/// The file remains open for lazy, bounded reads. Only labels and heap offsets are indexed.
#[derive(Debug)]
pub struct AuditoryDataset<S = File> {
    file: Mutex<S>,
    index: Vec<(hdf5::Record, hdf5::Record, i64)>,
    format: AuditoryFormat,
}
impl AuditoryDataset<File> {
    pub fn open(path: impl AsRef<Path>, format: AuditoryFormat) -> Result<Self> {
        Self::from_reader(File::open(path)?, format)
    }
    pub fn from_bytes(
        bytes: Vec<u8>,
        format: AuditoryFormat,
    ) -> Result<AuditoryDataset<Cursor<Vec<u8>>>> {
        AuditoryDataset::from_reader(Cursor::new(bytes), format)
    }
}
impl<S: Read + Seek> AuditoryDataset<S> {
    pub fn from_reader(mut file: S, format: AuditoryFormat) -> Result<Self> {
        let index = hdf5::index(&mut file, format.classes())?;
        Ok(Self {
            file: Mutex::new(file),
            index,
            format,
        })
    }
    pub fn format(&self) -> AuditoryFormat {
        self.format
    }
    pub fn len(&self) -> usize {
        self.index.len()
    }
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
    pub fn label(&self, i: usize) -> Result<i64> {
        self.index.get(i).map(|e| e.2).ok_or_else(bad)
    }
    pub fn get(&self, i: usize) -> Result<(AuditorySample, i64)> {
        let &(ts, us, label) = self.index.get(i).ok_or_else(bad)?;
        let mut f = self.file.lock().map_err(|_| bad())?;
        let times = ts.read(&mut *f)?;
        let units = us.read(&mut *f)?;
        drop(f);
        let times = decode_times(&times, ts.width)?;
        let units = units
            .chunks_exact(us.width)
            .map(|e| {
                let mut b = [0u8; 8];
                b[..us.width].copy_from_slice(e);
                usize::try_from(u64::from_le_bytes(b)).map_err(|_| bad())
            })
            .collect::<Result<_>>()?;
        let mut sample = AuditorySample::new(times, units)?;
        sample.f32_times = ts.width <= 4;
        Ok((sample, label))
    }
    /// Returns padded frames, labels and lengths. Frame dimensions are `[batch,time,700]`.
    pub fn batches(
        &self,
        size: usize,
        binning: AuditoryBinning,
        dtype: DType,
        shuffle_seed: Option<u64>,
    ) -> Result<impl ExactSizeIterator<Item = Result<(Tensor, Tensor, Tensor)>> + '_> {
        if size == 0
            || !dtype.is_floating()
            || matches!(
                binning,
                AuditoryBinning::Count(0)
                    | AuditoryBinning::Time(0)
                    | AuditoryBinning::DurationMs(0)
            )
        {
            return Err(bad());
        }
        let mut indices = (0..self.len()).collect::<Vec<_>>();
        if let Some(seed) = shuffle_seed {
            Rng::new(seed).shuffle(&mut indices);
        }
        Ok((0..indices.len().div_ceil(size)).map(move |i| {
            let batch = indices[i * size..]
                .iter()
                .take(size)
                .map(|&j| {
                    let (sample, label) = self.get(j)?;
                    Ok((sample.frames(binning, dtype)?, label))
                })
                .collect::<Result<Vec<_>>>()?;
            pad_sequence_collate(&batch)
        }))
    }
}

fn decode_times(bytes: &[u8], width: usize) -> Result<Vec<f64>> {
    match width {
        2 => {
            let bits = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect();
            Ok(Tensor::from_f16_bits(bits, [bytes.len() / 2])?.data())
        }
        4 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f64::from(f32::from_le_bytes(x)))
            .collect()),
        8 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect()),
        _ => Err(bad()),
    }
}

#[test]
fn half_precision_auditory_timestamps() -> Result<()> {
    assert_eq!(decode_times(&[0, 0, 0, 56, 0, 60], 2)?, [0., 0.5, 1.]);
    Ok(())
}
