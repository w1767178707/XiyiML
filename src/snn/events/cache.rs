//! Deterministic local frame caches. A manifest written last marks completion.
use super::*;
use crate::random::Rng;
use std::{
    fs,
    io::{Read, Seek, Write},
    path::PathBuf,
};

#[derive(Debug, Clone)]
pub struct FrameSample {
    pub path: PathBuf,
    pub label: i64,
}
#[derive(Debug, Clone)]
pub struct FrameDataset {
    samples: Vec<FrameSample>,
}
impl FrameDataset {
    fn create(
        path: &Path,
        count: usize,
        compressed: bool,
        mut frames: impl FnMut(usize) -> Result<(Tensor, i64)>,
    ) -> Result<Self> {
        if count == 0 {
            return Err(invalid());
        }
        fs::create_dir(path)?;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let (x, label) = frames(i)?;
            samples.push(Self::write_sample(path, i, x, label, compressed)?);
        }
        Self::finish(path, samples)
    }
    fn write_sample(
        path: &Path,
        i: usize,
        x: Tensor,
        label: i64,
        compressed: bool,
    ) -> Result<FrameSample> {
        let target = path.join(format!("{i}.npz"));
        let encoded = encode_npz_frames(&x, compressed)?;
        fs::File::create_new(&target)?.write_all(&encoded)?;
        Ok(FrameSample {
            path: target,
            label,
        })
    }
    fn finish(path: &Path, samples: Vec<FrameSample>) -> Result<Self> {
        let mut manifest = String::new();
        for s in &samples {
            manifest.push_str(&format!("{}\n", s.label));
        }
        fs::File::create_new(path.join("labels.tmp"))?.write_all(manifest.as_bytes())?;
        fs::rename(path.join("labels.tmp"), path.join("labels.txt"))?;
        Ok(Self { samples })
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut samples = Vec::new();
        for (i, line) in fs::read_to_string(path.join("labels.txt"))?
            .lines()
            .enumerate()
        {
            let label = line.parse::<i64>().map_err(|_| invalid())?;
            let file = path.join(format!("{i}.npz"));
            if label < 0 || !file.is_file() {
                return Err(invalid());
            }
            samples.push(FrameSample { path: file, label });
        }
        if samples.is_empty() {
            return Err(invalid());
        }
        Ok(Self { samples })
    }
    pub fn samples(&self) -> &[FrameSample] {
        &self.samples
    }
    pub fn get(&self, i: usize, dtype: DType) -> Result<(Tensor, i64)> {
        let sample = self.samples.get(i).ok_or_else(invalid)?;
        Ok((
            decode_npz_frames(&npz::read(&sample.path)?, dtype)?,
            sample.label,
        ))
    }
    pub fn padded_batches(
        &self,
        size: usize,
        dtype: DType,
        seed: Option<u64>,
    ) -> Result<impl ExactSizeIterator<Item = Result<(Tensor, Tensor, Tensor)>> + '_> {
        if size == 0 || !dtype.is_floating() {
            return Err(invalid());
        }
        let mut order = (0..self.samples.len()).collect::<Vec<_>>();
        if let Some(seed) = seed {
            Rng::new(seed).shuffle(&mut order);
        }
        Ok((0..order.len().div_ceil(size)).map(move |i| {
            let batch = order[i * size..]
                .iter()
                .take(size)
                .map(|&j| self.get(j, dtype))
                .collect::<Result<Vec<_>>>()?;
            pad_sequence_collate(&batch)
        }))
    }
}
impl EventDataset {
    /// Write into a new directory and preserve the source sample order.
    pub fn cache_frames(
        &self,
        path: impl AsRef<Path>,
        binning: Binning,
        dtype: DType,
        compressed: bool,
    ) -> Result<FrameDataset> {
        self.cache_frames_parallel(path, binning, dtype, compressed, 1)
    }

    /// Each worker keeps a single recording, reusing it across adjacent annotations.
    pub fn cache_frames_parallel(
        &self,
        path: impl AsRef<Path>,
        binning: Binning,
        dtype: DType,
        compressed: bool,
        workers: usize,
    ) -> Result<FrameDataset> {
        let path = path.as_ref();
        let samples = self.convert(path, workers, |i, stream, sample| {
            let x = stream.bins(binning, sample.window.clone())?.counts(dtype)?;
            FrameDataset::write_sample(path, i, x, sample.label, compressed)
        })?;
        FrameDataset::finish(path, samples)
    }

    /// Custom integration receives only events inside the selected annotation.
    pub fn cache_frames_with(
        &self,
        path: impl AsRef<Path>,
        compressed: bool,
        mut f: impl FnMut(&EventStream, i64) -> Result<Tensor>,
    ) -> Result<FrameDataset> {
        FrameDataset::create(path.as_ref(), self.len(), compressed, |i| {
            let (stream, label) = self.get(i)?;
            Ok((f(&stream, label)?, label))
        })
    }
    fn convert<T: Send>(
        &self,
        path: &Path,
        workers: usize,
        f: impl Fn(usize, &EventStream, &EventSample) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if self.is_empty() || workers == 0 {
            return Err(invalid());
        }
        fs::create_dir(path)?;
        let run = |start: usize, group: &[EventSample]| -> Result<Vec<T>> {
            let mut last: Option<(&PathBuf, EventStream)> = None;
            let mut out = Vec::with_capacity(group.len());
            for (offset, s) in group.iter().enumerate() {
                if last.as_ref().is_none_or(|(p, _)| **p != s.path) {
                    last = Some((&s.path, EventStream::load(&s.path, self.format)?));
                }
                out.push(f(start + offset, &last.as_ref().ok_or_else(invalid)?.1, s)?)
            }
            Ok(out)
        };
        let workers = workers
            .min(std::thread::available_parallelism().map_or(1, usize::from))
            .min(self.len());
        if workers == 1 {
            return run(0, self.samples());
        }
        let chunk = self.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let jobs = self
                .samples()
                .chunks(chunk)
                .enumerate()
                .map(|(i, g)| {
                    std::thread::Builder::new().spawn_scoped(scope, move || run(i * chunk, g))
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            let mut out = Vec::with_capacity(self.len());
            for job in jobs {
                out.extend(job.join().map_err(|_| {
                    Error::InvalidArgument("event preprocessing worker panicked".into())
                })??);
            }
            Ok(out)
        })
    }

    /// Convert raw recordings to portable t/x/y/p NPZ data. Timing bounds survive conversion.
    pub fn cache_events(
        &self,
        path: impl AsRef<Path>,
        compressed: bool,
        workers: usize,
    ) -> Result<Self> {
        let path = path.as_ref();
        let samples = self.convert(path, workers, |i, stream, sample| {
            let subset;
            let events = if let Some(r) = &sample.window {
                subset = stream.window(r.start, r.end)?;
                &subset
            } else {
                stream
            };
            let file = path.join(format!("{i}.npz"));
            let encoded = events.to_npz(compressed)?;
            fs::File::create_new(&file)?.write_all(&encoded)?;
            Ok((
                events.dimensions(),
                EventSample {
                    path: file,
                    label: sample.label,
                    window: sample.window.clone(),
                },
            ))
        })?;
        let (width, height) = samples[0].0;
        let mut manifest = format!("{width}\t{height}\n");
        let samples = samples
            .into_iter()
            .map(|(_, s)| {
                manifest.push_str(&s.label.to_string());
                if let Some(range) = &s.window {
                    manifest.push_str(&format!("\t{}\t{}", range.start, range.end));
                }
                manifest.push('\n');
                s
            })
            .collect();
        fs::File::create_new(path.join("events.tmp"))?.write_all(manifest.as_bytes())?;
        fs::rename(path.join("events.tmp"), path.join("events.tsv"))?;
        Self::new(EventFormat::Npz { width, height }, samples)
    }

    pub fn open_cache(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path.join("events.tsv"))?;
        let mut lines = text.lines();
        let (w, h) = lines
            .next()
            .and_then(|s| s.split_once('\t'))
            .ok_or_else(invalid)?;
        let width = w.parse().map_err(|_| invalid())?;
        let height = h.parse().map_err(|_| invalid())?;
        EventStream::new(width, height, vec![])?;
        let mut samples = Vec::new();
        for (i, row) in lines.enumerate() {
            let mut fields = row.split('\t');
            let label = fields
                .next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(invalid)?;
            let window = match (fields.next(), fields.next(), fields.next()) {
                (None, None, None) => None,
                (Some(a), Some(b), None) => {
                    Some(a.parse().map_err(|_| invalid())?..b.parse().map_err(|_| invalid())?)
                }
                _ => return Err(invalid()),
            };
            let file = path.join(format!("{i}.npz"));
            if !fs::symlink_metadata(&file)?.is_file() {
                return Err(invalid());
            }
            samples.push(EventSample {
                path: file,
                label,
                window,
            })
        }
        Self::new(EventFormat::Npz { width, height }, samples)
    }
}
impl<S: Read + Seek> AuditoryDataset<S> {
    pub fn cache_frames(
        &self,
        path: impl AsRef<Path>,
        binning: AuditoryBinning,
        dtype: DType,
        compressed: bool,
    ) -> Result<FrameDataset> {
        self.cache_frames_with(path, compressed, |sample, _| sample.frames(binning, dtype))
    }
    pub fn cache_frames_with(
        &self,
        path: impl AsRef<Path>,
        compressed: bool,
        mut f: impl FnMut(&AuditorySample, i64) -> Result<Tensor>,
    ) -> Result<FrameDataset> {
        FrameDataset::create(path.as_ref(), self.len(), compressed, |i| {
            let (sample, label) = self.get(i)?;
            Ok((f(&sample, label)?, label))
        })
    }
}
