use super::*;
mod compact;
mod fused;
mod scatter;
mod training;
pub use compact::{GpuSpikeLinear16, PackedLinearGrad16};
pub use fused::SpikeLinearVjp;
pub use scatter::GpuSpikeEvents;
pub use training::PackedLinearGrad;
use xiyiml::snn::{
    events::{Binning, EventStream},
    spike_ops::{PackedSpikes, SpikeLinear},
};

struct Bins {
    origin: u64,
    span: u128,
    steps: usize,
    mode: Binning,
    count: usize,
}
impl Bins {
    fn new(stream: &EventStream, mode: Binning) -> Result<Self> {
        let events = stream.events();
        let origin = events.first().map_or(0, |e| e.time);
        let span = events.last().map_or(0, |e| u128::from(e.time - origin));
        let steps = match mode {
            Binning::Time(n) | Binning::Count(n) | Binning::SpikingJellyTime(n) => n as u128,
            Binning::Duration(us) if us > 0 => (span + 1).div_ceil(u128::from(us)),
            Binning::SpikingJellyDuration(us) if us > 0 => span.div_ceil(u128::from(us)).max(1),
            _ => 0,
        };
        if steps == 0 || steps > u32::MAX as u128 {
            return Err(invalid("empty or oversized GPU event timeline"));
        }
        Ok(Self {
            origin,
            span,
            mode,
            steps: steps as usize,
            count: events.len(),
        })
    }

    // Invert the CPU half-open ranges without allocating empty segments.
    fn frame(&self, time: u64, i: usize) -> usize {
        let offset = u128::from(time - self.origin);
        let steps = self.steps as u128;
        let t = match self.mode {
            Binning::Time(_) => offset * steps / (self.span + 1),
            Binning::SpikingJellyTime(_) => {
                offset.checked_div(self.span / steps).unwrap_or(steps - 1)
            }
            Binning::Count(_) => i
                .checked_div(self.count / self.steps)
                .unwrap_or(self.steps - 1) as u128,
            Binning::Duration(us) | Binning::SpikingJellyDuration(us) => offset / u128::from(us),
        };
        t.min(steps - 1) as usize
    }
}

impl Gpu {
    /// Bin timestamps exactly on the host and send a single u32 per event.
    /// The GPU accumulates collisions into F32 [time, polarity, height, width].
    pub fn upload_events(&self, stream: &EventStream, mode: Binning) -> Result<GpuTensor> {
        let batch = self.upload_event_batch(&[stream], mode)?;
        batch.reshape(&batch.shape()[1..])
    }

    /// Stack streams of the same resolution and frame count as `[B,T,2,H,W]`.
    pub fn upload_event_batch(&self, streams: &[&EventStream], mode: Binning) -> Result<GpuTensor> {
        let first = streams
            .first()
            .ok_or_else(|| invalid("empty GPU event batch"))?;
        let (w, h) = first.dimensions();
        let steps = Bins::new(first, mode)?.steps;
        let shape = [streams.len(), steps, 2, h, w];
        self.bytes(&shape)?;
        let mut n = 0usize;
        let mut plans = Vec::with_capacity(streams.len());
        for stream in streams {
            let plan = Bins::new(stream, mode)?;
            if stream.dimensions() != (w, h) || plan.steps != steps {
                return Err(invalid(
                    "GPU event batch has mismatched sensor dimensions or frame counts",
                ));
            }
            n = n
                .checked_add(plan.count)
                .ok_or_else(|| invalid("event count overflow"))?;
            plans.push(plan);
        }
        if n == 0 {
            return self.allocate(&shape);
        }
        self.bytes(&[n])?;
        let mut indices = Vec::with_capacity(n);
        for (b, (stream, plan)) in streams.iter().zip(plans).enumerate() {
            for (i, e) in stream.events().iter().enumerate() {
                let frame = b * steps + plan.frame(e.time, i);
                let channel = frame * 2 + usize::from(e.positive);
                indices.push(((channel * h + e.y) * w + e.x) as u32);
            }
        }
        let data = self.init(&indices, Usage::STORAGE);
        let out = self.allocate(&shape)?;
        let args = [n as u32, out.numel() as u32, 0, 0, 0, 0, 0, 0];
        let add = self.prepare(&self.0.events[0], &args, &[&out.buffer, &data], grid_128(n))?;
        let cast = self.prepare(
            &self.0.events[1],
            &args,
            &[&out.buffer],
            grid_128(out.numel()),
        )?;
        self.record(|e| {
            e.compute([&add, &cast]);
            Ok(out)
        })
    }

    /// Upload LSB-first bits without expanding them on the host. Padding rounds to four bytes.
    pub fn upload_spikes(&self, packed: &PackedSpikes) -> Result<GpuPackedSpikes> {
        self.bytes(packed.shape())?;
        let (words, tail) = packed.bytes().as_chunks::<4>();
        let mut data = Vec::with_capacity(packed.bytes().len().div_ceil(4));
        let mut count = 0usize;
        data.extend(words.iter().map(|&bytes| {
            let word = u32::from_le_bytes(bytes);
            count += word.count_ones() as usize;
            word
        }));
        if !tail.is_empty() {
            let mut last = [0u8; 4];
            last[..tail.len()].copy_from_slice(tail);
            let word = u32::from_le_bytes(last);
            count += word.count_ones() as usize;
            data.push(word);
        }
        Ok(GpuPackedSpikes {
            gpu: self.clone(),
            buffer: self.init(&data, Usage::STORAGE).into(),
            shape: packed.shape().to_vec(),
            frame: 0,
            known_count: Some(count),
        })
    }

    /// Snapshot SpikeLinear parameters and trainable flags for packed execution.
    pub fn spike_linear(&self, layer: &SpikeLinear) -> Result<GpuSpikeLinear> {
        let w = &layer.0.weight;
        let b = layer.0.bias.as_ref();
        if w.ndim() != 2 || b.is_some_and(|b| b.shape() != [w.shape()[0]]) {
            return Err(invalid("invalid SpikeLinear parameters"));
        }
        Ok(GpuSpikeLinear {
            train_weight: w.requires_grad(),
            train_bias: b.is_some_and(Tensor::requires_grad),
            weight: self.upload(w)?.transpose(0, 1)?,
            bias: b.map(|x| self.upload(x)).transpose()?,
        })
    }
}

// The cache key must describe logical shapes, not just byte lengths.
// References held by the cache never include a GPU context.
pub(super) fn projection_inputs<'a>(
    input: (&'a storage::Storage, &'a [usize]),
    weight: &'a GpuTensor,
    bias: Option<&'a GpuTensor>,
    seed: Option<&'a GpuTensor>,
) -> impl ExactSizeIterator<Item = (&'a storage::Storage, &'a [usize])> + Clone {
    let binding = |t: &'a GpuTensor| (&t.buffer, t.shape());
    let w = binding(weight);
    [
        input,
        w,
        seed.or(bias).map_or(w, binding),
        bias.map_or(w, binding),
    ]
    .into_iter()
    .take(2 + usize::from(seed.is_some()) + usize::from(bias.is_some()))
}

#[derive(Debug, Clone)]
pub struct GpuPackedSpikes {
    pub(super) gpu: Gpu,
    pub(super) buffer: storage::Storage,
    shape: Vec<usize>,
    pub(super) frame: u32,
    known_count: Option<usize>,
}

impl GpuPackedSpikes {
    pub(super) fn from_frames(words: GpuTensor, shape: &[usize]) -> Self {
        let width = shape[1..].iter().product::<usize>();
        Self {
            gpu: words.gpu,
            buffer: words.buffer,
            shape: shape.to_vec(),
            known_count: None,
            frame: if width.is_multiple_of(32) {
                0
            } else {
                width as u32
            },
        }
    }

    /// Number of set bits if it is already known. Uploaded rasters are
    /// immutable. Device-produced rasters can change at each replay and
    /// return None without a synchronization or download.
    pub fn known_count(&self) -> Option<usize> {
        self.known_count
    }

    pub fn storage_bytes(&self) -> u64 {
        self.buffer.size()
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Treat [time, batch, ...] as independent [time * batch, ...] frames.
    /// Preserve the device word padding between original time steps.
    pub fn flatten_time_batch(&self) -> Result<Self> {
        if self.shape.len() < 3 {
            return Err(invalid("packed spikes need time, batch and feature axes"));
        }
        let mut view = self.clone();
        view.shape.remove(0);
        view.shape[0] = self.shape[0]
            .checked_mul(self.shape[1])
            .ok_or_else(|| invalid("packed batch overflow"))?;
        Ok(view)
    }

    /// Expand the bitstream into a resident F32 tensor.
    pub fn unpack(&self) -> Result<GpuTensor> {
        let gpu = &self.gpu;
        let y = gpu.allocate(&self.shape)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.events[2],
                &[y.numel() as u32, 0, 0, 0, self.frame, 0, 0, 0],
                &[&self.buffer, &y.buffer],
                grid_128(y.numel()),
            )?;
            Ok(y)
        })
    }

    /// Sum only the weight columns selected by each row's set bits.
    pub fn linear(&self, weight: &GpuTensor, bias: Option<&GpuTensor>) -> Result<GpuTensor> {
        self.project(weight, bias, false)
    }

    fn project(
        &self,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        transposed: bool,
    ) -> Result<GpuTensor> {
        let gpu = &self.gpu;
        gpu.check(weight)?;
        if let Some(b) = bias {
            gpu.check(b)?;
        }
        let [a, b] = weight.matrix()?;
        let (out, width) = if transposed { (b, a) } else { (a, b) };
        if self.shape.last() != Some(&width) || bias.is_some_and(|b| b.shape() != [out]) {
            return Err(invalid("packed spike input or bias width mismatch"));
        }
        gpu.0.projections.run_bindings(
            gpu,
            projection_inputs((&self.buffer, self.shape()), weight, bias, None),
            &[self.frame, transposed as u32],
            || {
                let mut shape = self.shape.clone();
                *shape.last_mut().unwrap() = out;
                let y = gpu.allocate(&shape)?;
                // Four independent word streams share one 32-column output tile.
                let wide = transposed
                    && width >= 256
                    && width.is_multiple_of(32)
                    && out.is_multiple_of(32)
                    && self.frame == 0
                    && y.numel() <= u32::MAX as usize / 4;
                // At most one spike per two 128-bit packs on average. No readback
                // to make this choice for device scans with changing firing rates.
                let sparse = transposed
                    && width.is_multiple_of(128)
                    && self.frame == 0
                    && self
                        .known_count
                        .is_some_and(|n| n <= self.shape.iter().product::<usize>() / 256);
                let (kernel, lanes) = if sparse {
                    (6, 1)
                } else if wide {
                    (5, 4)
                } else {
                    (3, 1)
                };
                gpu.record(|e| {
                    gpu.dispatch(
                        e,
                        &gpu.0.events[kernel],
                        &[
                            y.numel() as u32,
                            width as u32,
                            out as u32,
                            bias.is_some() as u32,
                            self.frame,
                            transposed as u32,
                            0,
                            0,
                        ],
                        &[
                            &self.buffer,
                            &y.buffer,
                            &weight.buffer,
                            bias.map_or(&gpu.0.dummy, |b| &b.buffer),
                        ],
                        grid_128(y.numel() * lanes),
                    )?;
                    Ok(y)
                })
            },
        )
    }
}

#[derive(Debug, Clone)]
pub struct GpuSpikeLinear {
    train_weight: bool,
    train_bias: bool,
    weight: GpuTensor,
    bias: Option<GpuTensor>,
}
impl GpuSpikeLinear {
    pub fn forward(&self, x: &GpuPackedSpikes) -> Result<GpuTensor> {
        x.project(&self.weight, self.bias.as_ref(), true)
    }

    /// Run a time-major neuron scan and projection with a single submission.
    pub fn forward_neuron(
        &self,
        neuron: &GpuNeuron,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.weight.gpu.check(input)?;
        self.weight.gpu.segment(|| {
            let (spikes, voltage) = neuron.packed_forward(input, initial)?;
            Ok((self.forward(&spikes)?, voltage))
        })
    }

    /// Single-dispatch alternative to [Self::forward_neuron]. No global
    /// spike raster is produced. Each row is owned by one workgroup.
    /// Supply a matching [M,K] initial state for a single [M,K] batch.
    pub fn forward_neuron_fused(
        &self,
        neuron: &GpuNeuron,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let (seq, single) = fused::sequence_input(input, initial)?;
        let (y, v) =
            neuron.project_fused(&seq, initial, &self.weight, self.bias.as_ref(), false)?;
        Ok((fused::restore(y, single)?, v))
    }
    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        let spikes = self.weight.gpu.upload_spikes(&PackedSpikes::pack(x)?)?;
        self.weight.gpu.compute_host(|| self.forward(&spikes))
    }
}
