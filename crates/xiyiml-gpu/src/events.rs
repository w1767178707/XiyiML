use super::*;
mod training;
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
        data.extend(words.iter().copied().map(u32::from_le_bytes));
        if !tail.is_empty() {
            let mut last = [0u8; 4];
            last[..tail.len()].copy_from_slice(tail);
            data.push(u32::from_le_bytes(last));
        }
        Ok(GpuPackedSpikes {
            gpu: self.clone(),
            buffer: self.init(&data, Usage::STORAGE),
            shape: packed.shape().to_vec(),
            frame: 0,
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

#[derive(Debug, Clone)]
pub struct GpuPackedSpikes {
    gpu: Gpu,
    buffer: Buffer,
    shape: Vec<usize>,
    frame: u32,
}

impl GpuPackedSpikes {
    pub(super) fn from_frames(words: GpuTensor, shape: &[usize]) -> Self {
        let width = shape[1..].iter().product::<usize>();
        Self {
            gpu: words.gpu,
            buffer: (*words.buffer).clone(),
            shape: shape.to_vec(),
            frame: if width.is_multiple_of(32) {
                0
            } else {
                width as u32
            },
        }
    }

    pub fn storage_bytes(&self) -> u64 {
        self.buffer.size()
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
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
        let mut shape = self.shape.clone();
        if shape.last() != Some(&width) || bias.is_some_and(|b| b.shape() != [out]) {
            return Err(invalid("packed spike input or bias width mismatch"));
        }
        *shape.last_mut().unwrap() = out;
        let y = gpu.allocate(&shape)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.events[3],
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
                grid_128(y.numel()),
            )?;
            Ok(y)
        })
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
    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        let spikes = self.weight.gpu.upload_spikes(&PackedSpikes::pack(x)?)?;
        self.weight.gpu.compute_host(|| self.forward(&spikes))
    }
}
