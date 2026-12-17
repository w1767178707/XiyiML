//! Sparse polarity events in microseconds and time-major frame integration.
use crate::{DType, Error, Result, Tensor};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub time: u64,
    pub x: usize,
    pub y: usize,
    pub positive: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventFormat {
    NMnist,
    NCaltech101,
    /// Raw 40-bit ATIS. Unlike N-MNIST, row 240 is a coordinate.
    Atis {
        width: usize,
        height: usize,
    },
    /// NAV Gesture Walk/Sit TD data with a zero time origin and inverted y axis.
    NavGesture,
    /// NumPy t/x/y/p arrays, or a packed structured NPY recording.
    Npz {
        width: usize,
        height: usize,
    },
    /// ES-ImageNet pos/neg arrays with `[y,x,t]` columns.
    EsImageNet,
    /// Raw MATLAB v5 or preprocessed ASL-DVS coordinates.
    AslDvs,
    Hardvs,
    Bullying10k,
    DvsLip,
    Cifar10Dvs,
    Dvs128Gesture,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binning {
    /// Equal-duration bins covering the first to last timestamp inclusive.
    Time(usize),
    /// Integer (last - first) / steps, with all remainder in the last frame.
    SpikingJellyTime(usize),
    /// Equal event count, putting any remainder into the last bin.
    Count(usize),
    /// Fixed half-open intervals starting at the first timestamp.
    Duration(u64),
    /// Ceil of (last - first) / duration, including the final boundary in the last frame.
    /// Empty or zero-span recordings use one frame.
    SpikingJellyDuration(u64),
}

#[derive(Debug, Clone)]
pub struct EventStream {
    width: usize,
    height: usize,
    events: Vec<Event>,
}

fn invalid() -> Error {
    Error::InvalidArgument("invalid event stream, dimensions, packet length or binning".into())
}
fn header(mut bytes: &[u8]) -> Result<&[u8]> {
    while bytes.first() == Some(&b'#') {
        let end = bytes.iter().position(|&x| x == b'\n').ok_or_else(invalid)?;
        let final_line = bytes[..end].starts_with(b"#!END-HEADER");
        bytes = &bytes[end + 1..];
        if final_line {
            break;
        }
    }
    Ok(bytes)
}

impl EventStream {
    /// Events must be in nondecreasing timestamp order. Duplicates are retained.
    pub fn new(width: usize, height: usize, events: Vec<Event>) -> Result<Self> {
        if width == 0
            || height == 0
            || width
                .checked_mul(height)
                .and_then(|n| n.checked_mul(2))
                .is_none()
            || events.iter().any(|e| e.x >= width || e.y >= height)
            || events.windows(2).any(|p| p[0].time > p[1].time)
        {
            return Err(invalid());
        }
        Ok(Self {
            width,
            height,
            events,
        })
    }
    pub fn events(&self) -> &[Event] {
        &self.events
    }
    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }
    pub fn load(path: impl AsRef<Path>, format: EventFormat) -> Result<Self> {
        if matches!(
            format,
            EventFormat::Npz { .. }
                | EventFormat::EsImageNet
                | EventFormat::AslDvs
                | EventFormat::Hardvs
                | EventFormat::Bullying10k
                | EventFormat::DvsLip
        ) {
            return Self::parse(&npz::read(path)?, format);
        }
        Self::parse(&std::fs::read(path)?, format)
    }
    pub fn parse(bytes: &[u8], format: EventFormat) -> Result<Self> {
        let mut events = Vec::new();
        let (width, height) = match format {
            EventFormat::AslDvs if bytes.starts_with(b"MATLAB") => return mat::parse(bytes),
            EventFormat::Hardvs
            | EventFormat::Bullying10k
            | EventFormat::Npz { .. }
            | EventFormat::EsImageNet
            | EventFormat::AslDvs
            | EventFormat::DvsLip => return npz::stream(bytes, format),
            EventFormat::NMnist | EventFormat::NCaltech101 | EventFormat::Atis { .. } => {
                if !bytes.len().is_multiple_of(5) {
                    return Err(invalid());
                }
                events
                    .try_reserve_exact(bytes.len() / 5)
                    .map_err(|_| invalid())?;
                let mut offset = 0u64;
                for chunk in bytes.as_chunks::<5>().0 {
                    if format == EventFormat::NMnist && chunk[1] == 240 {
                        offset = offset.checked_add(8192).ok_or_else(invalid)?;
                        continue;
                    }
                    let raw = u32::from_be_bytes([0, chunk[2] & 127, chunk[3], chunk[4]]);
                    events.push(Event {
                        time: offset.checked_add(raw as u64).ok_or_else(invalid)?,
                        x: chunk[0] as usize,
                        y: chunk[1] as usize,
                        positive: chunk[2] & 128 != 0,
                    });
                }
                match format {
                    EventFormat::NCaltech101 => (240, 180),
                    EventFormat::Atis { width, height } => (width, height),
                    _ => (34, 34),
                }
            }
            EventFormat::NavGesture => {
                let mut data = bytes;
                if data.first() == Some(&b'%') {
                    while data.first() == Some(&b'%') {
                        let n = data.iter().position(|&v| v == b'\n').ok_or_else(invalid)?;
                        data = &data[n + 1..];
                    }
                    if data.get(1) != Some(&8) {
                        return Err(invalid());
                    }
                    data = &data[2..];
                }
                if !data.len().is_multiple_of(8) {
                    return Err(invalid());
                }
                events
                    .try_reserve_exact(data.len() / 8)
                    .map_err(|_| invalid())?;
                let mut start = None;
                let mut previous = 0;
                for bytes in data.as_chunks::<8>().0 {
                    let raw = u64::from_le_bytes(*bytes);
                    let time = raw & 0xffff_ffff;
                    if time < previous {
                        continue;
                    }
                    previous = time;
                    events.push(Event {
                        time: time - *start.get_or_insert(time),
                        x: ((raw >> 32) & 511) as usize,
                        y: 239usize
                            .checked_sub(((raw >> 41) & 255) as usize)
                            .ok_or_else(invalid)?,
                        positive: raw & (1 << 49) != 0,
                    });
                }
                (304, 240)
            }
            EventFormat::Cifar10Dvs => {
                let data = header(bytes)?;
                if !data.len().is_multiple_of(8) {
                    return Err(invalid());
                }
                let mut offset = 0u64;
                let mut previous = 0u32;
                for chunk in data.as_chunks::<8>().0 {
                    let addr = u32::from_be_bytes(chunk[..4].try_into().unwrap());
                    if addr >> 31 != 0 {
                        continue;
                    }
                    let raw = u32::from_be_bytes(chunk[4..].try_into().unwrap());
                    if previous.saturating_sub(raw) > i32::MAX as u32 {
                        offset = offset.checked_add(1 << 32).ok_or_else(invalid)?;
                    }
                    previous = raw;
                    events.push(Event {
                        time: offset + raw as u64,
                        x: 127 - ((addr >> 8) & 127) as usize,
                        y: 127 - ((addr >> 1) & 127) as usize,
                        positive: addr & 1 == 0,
                    });
                }
                (128, 128)
            }
            EventFormat::Dvs128Gesture => {
                let mut data = header(bytes)?;
                let read = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
                while !data.is_empty() {
                    let (head, tail) = data.split_at_checked(28).ok_or_else(invalid)?;
                    let packet = u16::from_le_bytes([head[0], head[1]]);
                    let (stride, offset) = (read(head, 4) as usize, read(head, 8) as usize);
                    let epoch = (read(head, 12) as u64) << 31;
                    let (capacity, num, valid) = (
                        read(head, 16) as usize,
                        read(head, 20) as usize,
                        read(head, 24) as usize,
                    );
                    if stride == 0 || num > capacity || valid > num {
                        return Err(invalid());
                    }
                    let bytes = capacity.checked_mul(stride).ok_or_else(invalid)?;
                    let (payload, next) = tail.split_at_checked(bytes).ok_or_else(invalid)?;
                    data = next;
                    if packet != 1 {
                        continue;
                    }
                    if stride < 8 || offset < 4 || offset > stride - 4 {
                        return Err(invalid());
                    }
                    let first = events.len();
                    for frame in payload.chunks_exact(stride).take(num) {
                        let address = read(frame, 0);
                        if address & 1 == 0 {
                            continue;
                        }
                        let time = read(frame, offset);
                        if time > i32::MAX as u32 {
                            return Err(invalid());
                        }
                        events.push(Event {
                            time: epoch + time as u64,
                            x: ((address >> 17) & 0x7fff) as usize,
                            y: ((address >> 2) & 0x7fff) as usize,
                            positive: address & 2 != 0,
                        });
                    }
                    if events.len() - first != valid {
                        return Err(invalid());
                    }
                }
                (128, 128)
            }
        };
        Self::new(width, height, events)
    }

    /// Preserve timestamps and include all events at start, none at end.
    pub fn window(&self, start: u64, end: u64) -> Result<Self> {
        if start >= end {
            return Err(invalid());
        }
        let a = self.events.partition_point(|e| e.time < start);
        let b = self.events.partition_point(|e| e.time < end);
        Self::new(self.width, self.height, self.events[a..b].to_vec())
    }
    fn bins(&self, binning: Binning, range: Option<std::ops::Range<u64>>) -> Result<FrameBins<'_>> {
        let (first, events, bounds) = if let Some(r) = range {
            if r.is_empty() {
                return Err(invalid());
            }
            let first = self.events.partition_point(|e| e.time < r.start);
            let end = self.events.partition_point(|e| e.time < r.end);
            let bounds = (!matches!(
                binning,
                Binning::SpikingJellyTime(_) | Binning::SpikingJellyDuration(_)
            ))
            .then_some((r.start, u128::from(r.end - r.start)));
            (first, &self.events[first..end], bounds)
        } else {
            (0, &self.events[..], None)
        };
        let (start, duration) = bounds.unwrap_or_else(|| {
            let start = events.first().map_or(0, |e| e.time);
            (
                start,
                events.last().map_or(1, |e| u128::from(e.time - start) + 1),
            )
        });
        let steps = match binning {
            Binning::Time(k) | Binning::SpikingJellyTime(k) | Binning::Count(k) if k > 0 => k,
            Binning::Duration(us) if us > 0 => {
                usize::try_from(duration.div_ceil(u128::from(us))).map_err(|_| invalid())?
            }
            Binning::SpikingJellyDuration(us) if us > 0 => {
                usize::try_from((duration - 1).div_ceil(u128::from(us)).max(1))
                    .map_err(|_| invalid())?
            }
            _ => return Err(invalid()),
        };
        steps
            .checked_mul(2 * self.width * self.height)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(invalid)?;
        Ok(FrameBins {
            shape: [steps, 2, self.height, self.width],
            start,
            duration,
            binning,
            first,
            events,
        })
    }
    /// Returns [time, polarity, height, width]. Channel 0 is negative.
    pub fn frames(&self, binning: Binning, dtype: DType) -> Result<Tensor> {
        self.bins(binning, None)?.counts(dtype)
    }
    /// Half-open event index ranges, retaining empty frames.
    pub fn segments(&self, binning: Binning) -> Result<Vec<std::ops::Range<usize>>> {
        let bins = self.bins(binning, None)?;
        let mut ranges = Vec::new();
        let count = bins.shape[0];
        ranges.try_reserve_exact(count).map_err(|_| invalid())?;
        ranges.extend(bins.ranges());
        Ok(ranges)
    }
    /// Integrate an index range into one [polarity, height, width] frame.
    pub fn segment_frame(&self, range: std::ops::Range<usize>, dtype: DType) -> Result<Tensor> {
        let mut bins = self.bins(Binning::Count(1), None)?;
        bins.events = self.events.get(range).ok_or_else(invalid)?;
        bins.counts(dtype)?.squeeze(Some(0))
    }
    /// Filter [start, end). Time and Duration preserve the full interval.
    /// SpikingJellyTime and SpikingJellyDuration use the first and last selected events.
    pub fn frames_in(
        &self,
        range: std::ops::Range<u64>,
        binning: Binning,
        dtype: DType,
    ) -> Result<Tensor> {
        self.bins(binning, Some(range))?.counts(dtype)
    }
    /// Accumulate learned event amplitudes, retaining the gradient of every collision.
    pub fn weighted_frames(&self, binning: Binning, weights: &Tensor) -> Result<Tensor> {
        self.weighted(self.bins(binning, None)?, weights)
    }
    /// Weights are indexed by the original stream. Excluded events receive zero gradient.
    pub fn weighted_frames_in(
        &self,
        range: std::ops::Range<u64>,
        binning: Binning,
        weights: &Tensor,
    ) -> Result<Tensor> {
        self.weighted(self.bins(binning, Some(range))?, weights)
    }
    fn weighted(&self, bins: FrameBins<'_>, weights: &Tensor) -> Result<Tensor> {
        let dtype = weights.dtype();
        if weights.shape() != [self.events.len()] || !dtype.is_floating() {
            return Err(invalid());
        }
        let w = if bins.events.len() == self.events.len() {
            weights.clone()
        } else {
            weights.narrow(0, bins.first, bins.events.len())?
        };
        let shape = bins.shape;
        let len = shape.iter().product();
        let record = crate::is_grad_enabled() && w.requires_grad();
        let mut map = if record {
            Vec::with_capacity(bins.events.len())
        } else {
            Vec::new()
        };
        enum Values {
            F32(Vec<f32>),
            F64(Vec<f64>),
        }
        let output = if dtype == DType::F32 {
            let values = w.cpu_read(
                |weights| {
                    let mut result = Vec::new();
                    result.try_reserve_exact(len).map_err(|_| invalid())?;
                    let stride = len / shape[0];
                    let mut sums = zeros::<f64>(stride)?;
                    for (t, range) in bins.ranges().enumerate() {
                        sums.fill(0.);
                        for (index, &value) in bins.pixels(range.clone()).zip(&weights[range]) {
                            sums[index] += f64::from(value);
                            if record {
                                map.push(t * stride + index);
                            }
                        }
                        result.extend(sums.iter().map(|&x| x as f32));
                    }
                    Ok::<_, Error>(result)
                },
                |_| unreachable!("validated F32 weights"),
            )??;
            if values.iter().any(|x| !x.is_finite()) {
                return Err(invalid());
            }
            if !record {
                return Tensor::from_f32_values(values, shape.to_vec());
            }
            Values::F32(values)
        } else {
            let mut data = zeros::<f64>(len)?;
            let mut accumulate = |weights: &[f64]| {
                let stride = len / shape[0];
                for (t, range) in bins.ranges().enumerate() {
                    for (index, &value) in bins.pixels(range.clone()).zip(&weights[range]) {
                        let index = t * stride + index;
                        data[index] += value;
                        if record {
                            map.push(index);
                        }
                    }
                }
            };
            if dtype == DType::F64 {
                w.cpu_read(|_| unreachable!("validated F64 weights"), accumulate)?;
            } else {
                accumulate(&w.data());
            }
            if data
                .iter()
                .any(|&v| !super::storage_scalar(v, dtype).is_finite())
            {
                return Err(invalid());
            }
            if !record {
                return Tensor::new_with_dtype(data, shape, dtype);
            }
            Values::F64(data)
        };
        let graph = std::rc::Rc::new(map);
        let numeric = graph.clone();
        let backward = move |g: &[f64]| Ok(vec![numeric.iter().map(|&i| g[i]).collect()]);
        let replay = move |g: &Tensor| Ok(vec![g.reshape(&[g.numel()])?.index_select(0, &graph)?]);
        match output {
            Values::F32(v) => {
                Tensor::operation_f32_with_graph(v, shape.to_vec(), vec![w], backward, replay)
            }
            Values::F64(v) => {
                Tensor::operation_with_graph(v, shape.to_vec(), vec![w], backward, replay)
            }
        }
    }
    /// Exponentially decayed last event, inclusive at 'at', in microseconds.
    pub fn time_surface(&self, at: u64, tau: f64, dtype: DType) -> Result<Tensor> {
        if !tau.is_finite() || tau <= 0. || !dtype.is_floating() {
            return Err(invalid());
        }
        let shape = [2, self.height, self.width];
        if dtype == DType::F32 {
            Tensor::from_f32_values(self.surface(at, tau)?, shape.to_vec())
        } else {
            Tensor::new_with_dtype(self.surface(at, tau)?, shape, dtype)
        }
    }
    fn surface<T: super::charge::Lane + Default>(&self, at: u64, tau: f64) -> Result<Vec<T>> {
        let plane = self.height * self.width;
        let mut data = zeros::<T>(2 * plane)?;
        let end = self.events.partition_point(|e| e.time <= at);
        for e in self.events[..end].iter().rev() {
            let pixel = &mut data[usize::from(e.positive) * plane + e.y * self.width + e.x];
            if *pixel == T::default() {
                *pixel = T::from_f64((-((at - e.time) as f64) / tau).exp());
            }
        }
        Ok(data)
    }
}

fn zeros<T: Copy + Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| invalid())?;
    v.resize(n, T::default());
    Ok(v)
}
struct FrameBins<'a> {
    shape: [usize; 4],
    start: u64,
    duration: u128,
    binning: Binning,
    first: usize,
    events: &'a [Event],
}
impl FrameBins<'_> {
    fn ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let count = self.shape[0];
        let steps = count as u128;
        let per_step = self.events.len() / count;
        let mut left = 0;
        (1..=count).map(move |i| {
            let right = if i == count {
                self.events.len()
            } else if let Binning::Count(_) = self.binning {
                i * per_step
            } else {
                let offset = match self.binning {
                    Binning::Time(_) => (self.duration * i as u128).div_ceil(steps),
                    Binning::SpikingJellyTime(_) => (self.duration - 1) / steps * i as u128,
                    Binning::Duration(us) | Binning::SpikingJellyDuration(us) => {
                        u128::from(us) * i as u128
                    }
                    Binning::Count(_) => unreachable!(),
                };
                let boundary = u128::from(self.start) + offset;
                left + self.events[left..].partition_point(|e| u128::from(e.time) < boundary)
            };
            let range = left..right;
            left = right;
            range
        })
    }
    fn pixels(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        let [_, _, height, width] = self.shape;
        let plane = height * width;
        self.events[range]
            .iter()
            .map(move |e| usize::from(e.positive) * plane + e.y * width + e.x)
    }
    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        let [_, _, height, width] = self.shape;
        let stride = height * width * 2;
        self.ranges()
            .enumerate()
            .flat_map(move |(t, range)| self.pixels(range).map(move |pixel| t * stride + pixel))
    }
    fn counts(&self, dtype: DType) -> Result<Tensor> {
        if !dtype.is_floating() {
            return Err(invalid());
        }
        let len = self.shape.iter().product();
        if dtype == DType::F32 {
            let mut data = zeros::<f32>(len)?;
            f32::accumulate(self, &mut data, dtype)?;
            Tensor::from_f32_values(data, self.shape.to_vec())
        } else {
            let mut data = zeros::<f64>(len)?;
            f64::accumulate(self, &mut data, dtype)?;
            Tensor::new_with_dtype(data, self.shape, dtype)
        }
    }
}

trait FrameValue: Copy + Default {
    fn accumulate(bins: &FrameBins<'_>, data: &mut [Self], dtype: DType) -> Result<()>;
    fn tensor(data: Vec<Self>, shape: [usize; 5], dtype: DType) -> Result<Tensor>;
}
impl FrameValue for f32 {
    fn accumulate(bins: &FrameBins<'_>, data: &mut [Self], dtype: DType) -> Result<()> {
        // Every integer through 2^24 is exactly representable in a float.
        if bins.events.len() <= 1 << 24 {
            bins.indices().for_each(|i| data[i] += 1.);
        } else {
            let mut exact = zeros::<f64>(data.len())?;
            f64::accumulate(bins, &mut exact, dtype)?;
            for (dst, v) in data.iter_mut().zip(exact) {
                *dst = v as f32;
            }
        }
        Ok(())
    }
    fn tensor(data: Vec<Self>, shape: [usize; 5], _: DType) -> Result<Tensor> {
        Tensor::from_f32_values(data, shape.to_vec())
    }
}
impl FrameValue for f64 {
    fn accumulate(bins: &FrameBins<'_>, data: &mut [Self], dtype: DType) -> Result<()> {
        bins.indices().for_each(|i| data[i] += 1.);
        if matches!(dtype, DType::F16 | DType::BF16)
            && data.iter().any(|&x| super::storage_scalar(x, dtype) != x)
            || dtype == DType::F32 && data.iter().any(|&x| f64::from(x as f32) != x)
        {
            return Err(invalid());
        }
        Ok(())
    }
    fn tensor(data: Vec<Self>, shape: [usize; 5], dtype: DType) -> Result<Tensor> {
        Tensor::new_with_dtype(data, shape, dtype)
    }
}

mod audio;
mod mat;
pub use audio::{AUDITORY_UNITS, AuditoryBinning, AuditoryDataset, AuditoryFormat, AuditorySample};
mod cache;
mod dataset;
mod folders;
mod render;
pub use folders::{
    SubsetMode, create_same_directory_structure, create_sub_dataset, integrate_events_file,
};
pub use render::{play_frames, save_as_pic, save_gif};
pub mod resources;
mod splits;
pub use cache::{FrameDataset, FrameSample};
pub use splits::CIFAR10_DVS_CLASSES;
pub mod npz;
pub use npz::{decode_npz_frames, encode_npz_frames, load_npz_frames, save_npz_frames};
mod tools;
pub use dataset::{EventBatches, EventDataset, EventSample, EventSplit, PaddedEventBatches};
pub use tools::{
    RandomTemporalDelete, pad_sequence_collate, padded_sequence_mask, random_temporal_delete,
    split_to_train_test_set,
};
