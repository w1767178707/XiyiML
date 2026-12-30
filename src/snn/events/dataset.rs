use super::*;
use crate::random::Rng;
use std::{fs, ops::Range, path::PathBuf};

#[derive(Debug, Clone)]
pub struct EventSample {
    pub path: PathBuf,
    pub label: i64,
    pub window: Option<Range<u64>>,
}

#[derive(Debug, Clone)]
pub struct EventDataset {
    pub(super) format: EventFormat,
    samples: Vec<EventSample>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventSplit {
    Train,
    Validation,
    Test,
}

pub(super) fn child_name(name: &str) -> Result<&str> {
    if name.is_empty()
        || name.starts_with('.')
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
    {
        return Err(invalid());
    }
    Ok(name)
}
const BULLYING: [&str; 10] = [
    "handshake",
    "slapping",
    "punching",
    "walking",
    "fingerguess",
    "strangling",
    "greeting",
    "pushing",
    "hairgrabs",
    "kicking",
];
fn collect_category(
    dir: &Path,
    label: i64,
    depth: usize,
    out: &mut Vec<EventSample>,
) -> Result<()> {
    if depth > 16 {
        return Err(invalid());
    }
    for path in files(dir, false)? {
        if path
            .extension()
            .and_then(|x| x.to_str())
            .is_some_and(|x| x.eq_ignore_ascii_case("npy") || x.eq_ignore_ascii_case("npz"))
        {
            out.push(EventSample {
                path,
                label,
                window: None,
            });
        }
    }
    for sub in files(dir, true)? {
        collect_category(&sub, label, depth + 1, out)?;
    }
    Ok(())
}
pub(super) fn files(path: &Path, dirs: bool) -> Result<Vec<PathBuf>> {
    entries(path, dirs, false)
}
fn entries(path: &Path, dirs: bool, allow_links: bool) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let selected = if dirs {
            ty.is_dir()
        } else {
            ty.is_file() || (allow_links && ty.is_symlink() && entry.path().is_file())
        };
        if selected && !entry.file_name().to_string_lossy().starts_with('.') {
            out.push(entry.path());
        }
    }
    out.sort();
    Ok(out)
}
impl EventDataset {
    /// Resolve HARDVS split manifests without copying recordings.
    pub fn hardvs(root: impl AsRef<Path>, split: EventSplit) -> Result<Self> {
        let root = root.as_ref().canonicalize()?;
        let name = match split {
            EventSplit::Train => "train",
            EventSplit::Test => "test",
            EventSplit::Validation => "val",
        };
        let mut samples = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let manifest = fs::read_to_string(root.join(format!("{name}_label.txt")))?;
        for line in manifest.lines().filter(|line| !line.trim().is_empty()) {
            let (category, stem) = line
                .split_whitespace()
                .next()
                .and_then(|s| s.split_once('/'))
                .ok_or_else(invalid)?;
            let id = category.strip_prefix("action_").ok_or_else(invalid)?;
            if id.len() != 3 || !id.bytes().all(|v| v.is_ascii_digit()) {
                return Err(invalid());
            }
            let id = id.parse::<i64>().map_err(|_| invalid())?;
            let stem = child_name(stem)?;
            let file = if stem.ends_with(".npz") {
                stem.to_owned()
            } else {
                format!("{stem}.npz")
            };
            let path = root.join(category).join(file).canonicalize()?;
            if !(1..=300).contains(&id)
                || !path.starts_with(&root)
                || !path.is_file()
                || !seen.insert(path.clone())
            {
                return Err(invalid());
            }
            samples.push(EventSample {
                path,
                label: id - 1,
                window: None,
            });
        }
        Self::new(EventFormat::Hardvs, samples)
    }
    /// Open a SpikingJelly `train|test/<label>` tree without resplitting. For
    /// raw category trees keep the deterministic, sorted every-fifth-file split.
    pub fn bullying10k(root: impl AsRef<Path>, split: EventSplit) -> Result<Self> {
        let root = root.as_ref();
        let name = match split {
            EventSplit::Train => "train",
            EventSplit::Test => "test",
            EventSplit::Validation => return Err(invalid()),
        };
        let dirs = files(root, true)?;
        if let Some(split_dir) = dirs.iter().find(|dir| dir.ends_with(name)) {
            for class in files(split_dir, true)? {
                if !matches!(
                    class
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(str::as_bytes),
                    Some([b'0'..=b'9'])
                ) {
                    return Err(invalid());
                }
            }
            return Self::from_folders(split_dir, EventFormat::Bullying10k);
        }
        let mut all = Vec::new();
        for dir in dirs {
            let name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(invalid)?;
            let label = BULLYING
                .iter()
                .position(|&v| v == name)
                .ok_or_else(invalid)?;
            collect_category(&dir, label as i64, 0, &mut all)?;
        }
        let samples = all
            .into_iter()
            .enumerate()
            .filter_map(|(i, sample)| {
                ((i % 5 == 0) == (split == EventSplit::Test)).then_some(sample)
            })
            .collect();
        Self::new(EventFormat::Bullying10k, samples)
    }
    pub fn new(format: EventFormat, samples: Vec<EventSample>) -> Result<Self> {
        if samples.is_empty()
            || samples
                .iter()
                .any(|s| s.label < 0 || s.window.as_ref().is_some_and(Range::is_empty))
        {
            return Err(invalid());
        }
        Ok(Self { format, samples })
    }
    /// Read split/class/file. Numeric folders keep their class IDs. Named
    /// folders receive lexicographic indices, including empty class folders.
    pub fn from_folders(root: impl AsRef<Path>, format: EventFormat) -> Result<Self> {
        Self::from_folders_with_links(root, format, false)
    }
    /// Opt into file symlinks only for trusted dataset directories.
    pub fn from_folders_with_links(
        root: impl AsRef<Path>,
        format: EventFormat,
        allow_links: bool,
    ) -> Result<Self> {
        let folders = files(root.as_ref(), true)?;
        let names = folders
            .iter()
            .map(|p| p.file_name().and_then(|n| n.to_str()).ok_or_else(invalid))
            .collect::<Result<Vec<_>>>()?;
        let numeric = names.iter().all(|n| n.bytes().all(|c| c.is_ascii_digit()));
        let mut samples = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (i, dir) in folders.iter().enumerate() {
            let label = if numeric {
                names[i].parse().map_err(|_| invalid())?
            } else {
                i as i64
            };
            if !seen.insert(label) {
                return Err(invalid());
            }
            for path in entries(dir, false, allow_links)? {
                let ext = path.extension().and_then(|n| n.to_str()).unwrap_or("");
                let expected: &[&str] = match format {
                    EventFormat::NMnist | EventFormat::NCaltech101 | EventFormat::Atis { .. } => {
                        &["bin"]
                    }
                    EventFormat::NavGesture => &["dat", "aedat"],
                    EventFormat::AslDvs => &["npz", "npy", "mat"],
                    EventFormat::Npz { .. }
                    | EventFormat::Hardvs
                    | EventFormat::Bullying10k
                    | EventFormat::DvsLip => &["npz", "npy"],
                    EventFormat::EsImageNet => &["npz"],
                    _ => &["aedat"],
                };
                if expected.iter().any(|s| ext.eq_ignore_ascii_case(s)) {
                    samples.push(EventSample {
                        path,
                        label,
                        window: None,
                    });
                }
            }
        }
        Self::new(format, samples)
    }
    /// Extracted NAV Gesture Walk/Sit directories use subject/recording_label_*.dat.
    pub fn nav_gesture(root: impl AsRef<Path>) -> Result<Self> {
        let mut samples = Vec::new();
        for subject in files(root.as_ref(), true)? {
            for path in files(&subject, false)? {
                if !path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("dat") || ext.eq_ignore_ascii_case("aedat")
                    })
                {
                    continue;
                }
                let class = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.split('_').nth(1))
                    .ok_or_else(invalid)?;
                let label = ["do", "ho", "le", "ri", "se", "up"]
                    .iter()
                    .position(|&s| s == class)
                    .ok_or_else(invalid)? as i64;
                samples.push(EventSample {
                    path,
                    label,
                    window: None,
                });
            }
        }
        samples.sort_by_key(|s| s.label);
        Self::new(EventFormat::NavGesture, samples)
    }
    /// DVS128 Gesture CSV rows contain one-based labels and microsecond bounds.
    pub fn gesture_recording(path: impl AsRef<Path>, csv: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(csv)?;
        let mut samples = Vec::new();
        for (i, row) in text
            .trim_start_matches('\u{feff}')
            .lines()
            .filter(|s| !s.trim().is_empty())
            .enumerate()
        {
            let mut fields = row.split(',').map(str::trim);
            let (Some(class), Some(start), Some(end), None) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                return Err(invalid());
            };
            if i == 0
                && class.eq_ignore_ascii_case("class")
                && start.eq_ignore_ascii_case("startTime_usec")
                && end.eq_ignore_ascii_case("endTime_usec")
            {
                continue;
            }
            let label = class.parse::<i64>().map_err(|_| invalid())?;
            if !(1..=11).contains(&label) {
                return Err(invalid());
            }
            let parse = |s: &str| s.parse::<u64>().map_err(|_| invalid());
            samples.push(EventSample {
                path: path.as_ref().to_owned(),
                label: label - 1,
                window: Some(parse(start)?..parse(end)?),
            });
        }
        Self::new(EventFormat::Dvs128Gesture, samples)
    }
    /// Load an official trials_to_train.txt or trials_to_test.txt manifest.
    pub fn gesture_split(manifest: impl AsRef<Path>) -> Result<Self> {
        let manifest = manifest.as_ref();
        let root = manifest.parent().ok_or_else(invalid)?;
        let mut samples = Vec::new();
        for name in fs::read_to_string(manifest)?
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let path = Path::new(name);
            if path.file_name().and_then(|s| s.to_str()) != Some(name)
                || path.extension().and_then(|s| s.to_str()) != Some("aedat")
            {
                return Err(invalid());
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or_else(invalid)?;
            samples.extend(
                Self::gesture_recording(root.join(name), root.join(format!("{stem}_labels.csv")))?
                    .samples,
            );
        }
        Self::new(EventFormat::Dvs128Gesture, samples)
    }
    pub fn samples(&self) -> &[EventSample] {
        &self.samples
    }
    /// Stratified split without opening recordings. Either subset may be empty.
    pub fn split_to_train_test_set(
        &self,
        train_ratio: f64,
        num_classes: usize,
        seed: Option<u64>,
    ) -> Result<(Self, Self)> {
        let labels = self.samples.iter().map(|s| s.label).collect::<Vec<_>>();
        let (train, test) =
            super::split_to_train_test_set(train_ratio, &labels, num_classes, seed)?;
        let subset = |indices: Vec<usize>| Self {
            format: self.format,
            samples: indices
                .into_iter()
                .map(|i| self.samples[i].clone())
                .collect(),
        };
        Ok((subset(train), subset(test)))
    }
    /// Variable-length [batch, time, polarity, height, width] batches,
    /// Int64 labels and lengths. Recordings are zero-padded on the right.
    pub fn padded_batches(
        &self,
        size: usize,
        binning: Binning,
        dtype: DType,
        shuffle_seed: Option<u64>,
    ) -> Result<PaddedEventBatches<'_>> {
        self.batches(size, binning, dtype, shuffle_seed)
            .map(PaddedEventBatches)
    }
    /// Lazy [batch, time, polarity, height, width] batches and Int64 targets.
    /// The last (possibly short) batch is retained.
    pub fn batches(
        &self,
        size: usize,
        binning: Binning,
        dtype: DType,
        shuffle_seed: Option<u64>,
    ) -> Result<EventBatches<'_>> {
        if size == 0
            || !dtype.is_floating()
            || matches!(
                binning,
                Binning::Time(0)
                    | Binning::SpikingJellyTime(0)
                    | Binning::Count(0)
                    | Binning::Duration(0)
                    | Binning::SpikingJellyDuration(0)
            )
            || matches!(
                self.format,
                EventFormat::Atis { width: 0, .. } | EventFormat::Atis { height: 0, .. }
            )
        {
            return Err(invalid());
        }
        let mut order = (0..self.samples.len()).collect::<Vec<_>>();
        if let Some(seed) = shuffle_seed {
            Rng::new(seed).shuffle(&mut order);
        }
        Ok(EventBatches {
            dataset: self,
            size,
            binning,
            dtype,
            order,
            next: 0,
            cache: None,
        })
    }
}

#[derive(Debug)]
pub struct EventBatches<'a> {
    dataset: &'a EventDataset,
    size: usize,
    binning: Binning,
    dtype: DType,
    order: Vec<usize>,
    next: usize,
    cache: Option<(&'a Path, EventStream)>,
}
impl EventBatches<'_> {
    fn sample_bins(&mut self, index: usize) -> Result<FrameBins<'_>> {
        let sample = &self.dataset.samples[index];
        if self.cache.as_ref().is_none_or(|(p, _)| *p != sample.path) {
            self.cache = None;
            self.cache = Some((
                &sample.path,
                EventStream::load(&sample.path, self.dataset.format)?,
            ));
        }
        self.cache
            .as_ref()
            .ok_or_else(invalid)?
            .1
            .bins(self.binning, sample.window.clone())
    }
    fn advance(&mut self) -> Option<Range<usize>> {
        let first = self.next;
        if first == self.order.len() {
            return None;
        }
        self.next = first.saturating_add(self.size).min(self.order.len());
        Some(first..self.next)
    }
    fn load(&mut self, range: Range<usize>) -> Result<(Tensor, Tensor)> {
        if self.dtype == DType::F32 {
            self.load_counts::<f32>(range)
        } else {
            self.load_counts::<f64>(range)
        }
    }
    fn load_counts<T: FrameValue>(&mut self, range: Range<usize>) -> Result<(Tensor, Tensor)> {
        let n = range.len();
        let mut shape = [0; 4];
        let mut labels = Vec::with_capacity(n);
        let mut data = Vec::new();
        let dtype = self.dtype;
        for (i, j) in range.enumerate() {
            let index = self.order[j];
            labels.push(self.dataset.samples[index].label);
            let bins = self.sample_bins(index)?;
            let len: usize = bins.shape.iter().product();
            if i == 0 {
                shape = bins.shape;
                data = zeros(len.checked_mul(n).ok_or_else(invalid)?)?;
            } else if shape != bins.shape {
                return Err(Error::InvalidShape(
                    "event batch has different lengths, use padded_batches or fixed frame counts"
                        .into(),
                ));
            }
            T::accumulate(&bins, &mut data[i * len..(i + 1) * len], dtype)?;
        }
        let [t, c, h, w] = shape;
        Ok((
            T::tensor(data, [n, t, c, h, w], self.dtype)?,
            Tensor::from_i64(labels, [n])?,
        ))
    }
}
impl Iterator for EventBatches<'_> {
    type Item = Result<(Tensor, Tensor)>;
    fn next(&mut self) -> Option<Self::Item> {
        let range = self.advance()?;
        Some(self.load(range))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = (self.order.len() - self.next).div_ceil(self.size);
        (n, Some(n))
    }
}
impl ExactSizeIterator for EventBatches<'_> {}
impl std::iter::FusedIterator for EventBatches<'_> {}

#[derive(Debug)]
pub struct PaddedEventBatches<'a>(EventBatches<'a>);
impl PaddedEventBatches<'_> {
    fn load(&mut self, range: Range<usize>) -> Result<(Tensor, Tensor, Tensor)> {
        if self.0.dtype == DType::F32 {
            self.load_counts::<f32>(range)
        } else {
            self.load_counts::<f64>(range)
        }
    }
    fn load_counts<T: FrameValue>(
        &mut self,
        range: Range<usize>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let n = range.len();
        let dtype = self.0.dtype;
        let mut labels = Vec::with_capacity(n);
        let mut lengths = Vec::with_capacity(n);
        let mut data = Vec::new();
        let mut shape = [0; 4];
        let grow = |v: &mut Vec<T>, extra: usize| -> Result<()> {
            v.try_reserve(extra).map_err(|_| invalid())?;
            v.resize(v.len() + extra, T::default());
            Ok(())
        };
        for j in range {
            let index = self.0.order[j];
            labels.push(self.0.dataset.samples[index].label);
            let bins = self.0.sample_bins(index)?;
            let len = bins.shape.iter().product::<usize>();
            if bins.shape[0] > shape[0] {
                shape = bins.shape;
            }
            lengths.push(bins.shape[0] as i64);
            let at = data.len();
            grow(&mut data, len)?;
            T::accumulate(&bins, &mut data[at..], dtype)?;
        }
        // Move packed samples backwards once so overlapping source regions remain valid.
        let [t, c, h, w] = shape;
        let frame = c * h * w;
        let stride = t * frame;
        let mut end = data.len();
        let extra = n
            .checked_mul(stride)
            .and_then(|size| size.checked_sub(end))
            .ok_or_else(invalid)?;
        if extra != 0 {
            grow(&mut data, extra)?;
            for (i, &count) in lengths.iter().enumerate().rev() {
                let len = count as usize * frame;
                let at = i * stride;
                if end - len != at {
                    data.copy_within(end - len..end, at);
                }
                data[at + len..at + stride].fill(T::default());
                end -= len;
            }
        }
        Ok((
            T::tensor(data, [n, t, c, h, w], dtype)?,
            Tensor::from_i64(labels, [n])?,
            Tensor::from_i64(lengths, [n])?,
        ))
    }
}
impl Iterator for PaddedEventBatches<'_> {
    type Item = Result<(Tensor, Tensor, Tensor)>;
    fn next(&mut self) -> Option<Self::Item> {
        let range = self.0.advance()?;
        Some(self.load(range))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
impl ExactSizeIterator for PaddedEventBatches<'_> {}
impl std::iter::FusedIterator for PaddedEventBatches<'_> {}
