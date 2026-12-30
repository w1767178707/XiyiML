use super::*;
use xiyiml::{
    DType,
    snn::{
        EifConfig, Neuron, NeuronConfig, NeuronDynamics, QifConfig, Reset, Surrogate,
        spike_ops::PackedSpikes,
    },
};

mod native16;
mod voltage8;
pub(crate) use native16::NativeScan;
pub use native16::{GpuNeuron16, SpikeVjp16};
pub use voltage8::GpuVoltage8;
mod derivative;
mod precision;
pub use precision::SpikePrecision;

type Params = [u32; 24];

impl GpuTensor {
    pub(super) fn as_single_frame(&self) -> Result<Self> {
        let mut shape = vec![1];
        shape.extend_from_slice(self.shape());
        self.reshape(&shape)
    }
}

#[derive(Clone, Copy)]
enum Output {
    Dense,
    Rate,
    Trace,
    RateTrace,
    Packed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Capture {
    None,
    Final,
    Trace,
}

/// Add the terminal VJP only to the last state in the chunk. Never modify a
/// user seed or a recurrent adjoint in place, including for a length-one scan.
pub(crate) fn state_seed<V: crate::recurrent::RecurrentOps>(
    gpu: &Gpu,
    trace: Option<&V>,
    end: Option<&V>,
) -> Result<(Option<V>, Capture)> {
    let Some(history) = trace else {
        return Ok((end.cloned(), Capture::Final));
    };
    history.check(gpu)?;
    if history.token_info().is_some() || history.shape().first().is_none_or(|&n| n == 0) {
        return Err(invalid(
            "trajectory gradients require floating time-major tensors",
        ));
    }
    let combined = if let Some(end) = end {
        end.check(gpu)?;
        if end.token_info().is_some() || end.shape() != &history.shape()[1..] {
            return Err(invalid("terminal gradient must match one trajectory frame"));
        }
        let last = history.shape()[0] - 1;
        let tail = history.narrow(0, last, 1)?;
        let sum = tail.add(&end.view(tail.shape())?)?;
        if last == 0 {
            sum
        } else {
            history.narrow(0, 0, last)?.concat(&sum, 0)?
        }
    } else {
        history.clone()
    };
    Ok((Some(combined), Capture::Trace))
}

impl Output {
    fn layer(rate: bool, trace: bool) -> Self {
        match (rate, trace) {
            (false, false) => Self::Dense,
            (true, false) => Self::Rate,
            (false, true) => Self::Trace,
            (true, true) => Self::RateTrace,
        }
    }
    fn rate(self) -> bool {
        matches!(self, Self::Rate | Self::RateTrace)
    }
    fn trace(self) -> bool {
        matches!(self, Self::Trace | Self::RateTrace)
    }
}

fn trace_shape(frame: &[usize], steps: u32) -> Vec<usize> {
    let mut shape = frame.to_vec();
    shape.insert(0, steps as usize);
    shape
}

#[derive(Clone, Copy)]
struct LayerBackward {
    mode: xiyiml::nn::StepMode,
    update: Option<f32>,
    keep_initial_grad: bool,
}

enum Reverse {
    Standalone(Output),
    Layer(Output, LayerBackward),
    // Private pre-reset charge tape. Consumed in reverse as dX is written.
    Projected(GpuTensor),
}

#[derive(Clone, Copy, Debug)]
pub enum Dynamics {
    If,
    Lif { tau: f64, decay_input: bool },
}

/// A device snapshot of neuron parameters. Streaming state is passed explicitly.
#[derive(Clone, Debug)]
pub struct GpuNeuron {
    gpu: Gpu,
    params: Params,
    weight: Option<GpuTensor>,
    config: NeuronConfig,
    precision: SpikePrecision,
    pub(crate) derivatives: crate::accelerate::SpikeDerivatives,
}

#[derive(Debug)]
pub struct SpikeVjp<V = GpuTensor> {
    pub spikes: GpuTensor,
    /// Post-reset voltage. This is a single frame except for
    /// [GpuNeuron::trajectory_vjp], which returns the full time-major trace.
    pub voltage: V,
    pub grad_input: GpuTensor,
    pub grad_initial: GpuTensor,
    /// Scalar gradient of log input gain or decay logit for parametric cells.
    pub grad_w: Option<GpuTensor>,
}

impl Gpu {
    fn neuron(&self, dynamics: Dynamics, config: NeuronConfig) -> Result<GpuNeuron> {
        match dynamics {
            Dynamics::If => GpuNeuron::integrate_and_fire(self, config),
            Dynamics::Lif { tau, decay_input } => GpuNeuron::lif(self, tau, decay_input, config),
        }
    }

    /// Run forward and backward in a single dispatch.
    pub fn spikes_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dynamics: Dynamics,
        config: NeuronConfig,
        grad_spikes: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeVjp> {
        self.neuron(dynamics, config)?
            .spikes_vjp(input, initial, grad_spikes, grad_final)
    }

    /// Dense time-major inference returning spikes and the final membrane voltage.
    pub fn spikes(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dynamics: Dynamics,
        config: NeuronConfig,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.neuron(dynamics, config)?
            .multi_step_with_state(input, initial)
    }

    /// Mean firing rate and final voltage without allocating a dense spike raster.
    pub fn spike_rate(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dynamics: Dynamics,
        config: NeuronConfig,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.neuron(dynamics, config)?.spike_rate(input, initial)
    }

    /// Bit-packed CPU spikes and the last frame of voltage in one readback.
    pub fn packed_spikes(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        dynamics: Dynamics,
        config: NeuronConfig,
    ) -> Result<(PackedSpikes, Tensor)> {
        self.neuron(dynamics, config)?.packed_spikes(input, initial)
    }
}

pub(super) fn finite(value: f64) -> Result<f32> {
    let x = value as f32;
    if !x.is_finite() || (value != 0. && x == 0.) {
        return Err(invalid("spiking parameter outside F32 range"));
    }
    Ok(x)
}

fn scan_dimensions(
    p: &mut Params,
    shape: &[usize],
    layer: Option<xiyiml::nn::StepMode>,
) -> Result<Vec<usize>> {
    use xiyiml::nn::StepMode;
    let mut frame = shape.to_vec();
    if layer != Some(StepMode::Single) && (frame.is_empty() || (layer.is_some() && frame.len() < 2))
    {
        return Err(Error::InvalidShape(
            "missing spiking time or batch axis".into(),
        ));
    }
    let axis = match layer {
        Some(StepMode::BatchFirst) => 1,
        Some(StepMode::TimeLast) => frame.len() - 1,
        None | Some(StepMode::TimeMajor) => 0,
        Some(StepMode::Single) => {
            p[0] = 1;
            p[1] = frame.iter().product::<usize>() as u32;
            p[19] = p[1];
            return Ok(frame);
        }
    };
    let steps = frame.remove(axis);
    p[0] = steps as u32;
    p[1] = frame.iter().product::<usize>() as u32;
    p[19] = frame[axis..].iter().product::<usize>() as u32;
    Ok(frame)
}

impl GpuNeuron {
    pub fn integrate_and_fire(gpu: &Gpu, config: NeuronConfig) -> Result<Self> {
        Self::from_cpu(gpu, &Neuron::integrate_and_fire(config)?)
    }
    pub fn lif(gpu: &Gpu, tau: f64, decay_input: bool, config: NeuronConfig) -> Result<Self> {
        Self::from_cpu(gpu, &Neuron::lif(tau, decay_input, config)?)
    }
    pub fn qif(gpu: &Gpu, config: QifConfig) -> Result<Self> {
        Self::from_cpu(gpu, &Neuron::qif(config)?)
    }
    pub fn eif(gpu: &Gpu, config: EifConfig) -> Result<Self> {
        Self::from_cpu(gpu, &Neuron::eif(config)?)
    }
    pub fn parametric_if(gpu: &Gpu, gain: f64, config: NeuronConfig) -> Result<Self> {
        Self::from_cpu(gpu, &Neuron::parametric_if(gain, config, DType::F32)?)
    }
    pub fn parametric_lif(
        gpu: &Gpu,
        tau: f64,
        decay_input: bool,
        config: NeuronConfig,
    ) -> Result<Self> {
        Self::from_cpu(
            gpu,
            &Neuron::parametric_lif(tau, decay_input, config, DType::F32)?,
        )
    }

    /// Copy the dynamics and any F32 scalar weight. The CPU streaming state is not imported.
    pub fn from_cpu(gpu: &Gpu, cell: &Neuron) -> Result<Self> {
        let config = cell.config();
        let rest = match config.reset {
            Reset::Soft => 0.,
            Reset::Hard(v) => finite(v)?,
        };
        let mut p: Params = [0; 24];
        p[3] = matches!(config.reset, Reset::Hard(_)) as u32;
        p[4] = finite(config.threshold)?.to_bits();
        p[5] = rest.to_bits();
        p[11] = config.detach_reset as u32;
        let mut weight = None;
        let (mode, factor) = match *cell.dynamics() {
            NeuronDynamics::Integrate => (0, 1.),
            NeuronDynamics::Leaky { tau, decay_input } => {
                let time = finite(tau)?;
                if decay_input { (1, time) } else { (3, time) }
            }
            NeuronDynamics::Quadratic {
                tau,
                v_rest,
                v_c,
                a0,
            } => {
                p[15] = finite(v_rest)?.to_bits();
                p[16] = finite(v_c)?.to_bits();
                p[17] = finite(a0)?.to_bits();
                (4, finite(tau)?)
            }
            NeuronDynamics::Exponential {
                tau,
                v_rest,
                theta_rh,
                delta_t,
            } => {
                p[15] = finite(v_rest)?.to_bits();
                p[16] = finite(theta_rh)?.to_bits();
                p[17] = finite(delta_t)?.to_bits();
                (5, finite(tau)?)
            }
            NeuronDynamics::ParametricIf { ref w } => {
                check_weight(w)?;
                let gain = finite(w.item()?.exp())?;
                if gain == 0. {
                    return Err(invalid("IF gain underflow"));
                }
                p[20] = (w.item()? as f32).to_bits();
                weight = Some(gpu.upload(w)?);
                (6, gain)
            }
            NeuronDynamics::Parametric { ref w, decay_input } => {
                check_weight(w)?;
                p[20] = (w.item()? as f32).to_bits();
                weight = Some(gpu.upload(w)?);
                let decay = xiyiml::no_grad(|| w.sigmoid())?.item()? as f32;
                (if decay_input { 7 } else { 9 }, decay)
            }
        };
        p[2] = mode;
        p[6] = factor.to_bits();
        Ok(Self {
            gpu: gpu.clone(),
            params: p,
            weight,
            config,
            precision: SpikePrecision::default(),
            derivatives: Default::default(),
        })
    }

    pub fn w(&self) -> Option<&GpuTensor> {
        self.weight.as_ref()
    }

    /// Apply one SGD update to the scalar neuron parameter, retaining old snapshots.
    pub fn step(&mut self, grad_w: &GpuTensor, lr: f32) -> Result<()> {
        let w = self.w().ok_or_else(|| invalid("neuron has no parameter"))?;
        self.gpu.check(grad_w)?;
        if !grad_w.shape().is_empty() || !lr.is_finite() || lr <= 0. {
            return Err(invalid(
                "expected a scalar weight gradient and positive finite learning rate",
            ));
        }
        let next = self.gpu.allocate(&[])?;
        self.gpu.record(|enc| {
            enc.copy_buffer_to_buffer(&w.buffer, 0, &next.buffer, 0, 4);
            self.gpu.dispatch(
                enc,
                &self.gpu.0.spike_weight,
                &[0, lr.to_bits()],
                &[&grad_w.buffer, &next.buffer],
                [1, 1],
            )
        })?;
        self.weight = Some(next);
        self.params[18] = 1;
        Ok(())
    }

    /// One frame with an explicit voltage/state seed and no time dimension.
    pub fn single_step_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_spikes: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeVjp> {
        let mut result = self.spikes_vjp(
            &input.as_single_frame()?,
            initial,
            &grad_spikes.as_single_frame()?,
            grad_final,
        )?;
        result.spikes = result.spikes.reshape(grad_spikes.shape())?;
        result.grad_input = result.grad_input.reshape(input.shape())?;
        Ok(result)
    }

    pub fn single_step_with_state(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let (s, v) = self.multi_step_with_state(&input.as_single_frame()?, initial)?;
        Ok((s.reshape(input.shape())?, v))
    }

    pub fn multi_step_with_state(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.scan(input, initial, Output::Dense)
    }

    pub fn spike_rate(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.scan(input, initial, Output::Rate)
    }
    /// Keep time-major spikes and final voltage on device. Each frame is word-aligned.
    pub fn packed_forward(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuPackedSpikes, GpuTensor)> {
        if input.shape().len() < 2 {
            return Err(invalid("packed projection requires [time, ..., features]"));
        }
        let (words, voltage) = self.scan(input, initial, Output::Packed)?;
        Ok((GpuPackedSpikes::from_frames(words, input.shape()), voltage))
    }

    /// Return a CPU bitstream and last voltage with one submission and one readback.
    /// Each block of 32 steps is packed on the GPU without allocating a dense spike raster.
    pub fn packed_spikes(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(PackedSpikes, Tensor)> {
        let (op, words, voltage) = self.prepare_scan(input, initial, Output::Packed, None, true)?;
        let split = words.buffer.size();
        let bytes = split + voltage.buffer.size();
        if bytes > self.gpu.0.device.limits().max_buffer_size {
            return Err(invalid(
                "packed result exceeds the GPU staging buffer limit",
            ));
        }
        self.gpu.readback(
            bytes,
            |enc, staging| {
                op.encode(enc);
                enc.copy_buffer_to_buffer(&words.buffer, 0, staging, 0, split);
                enc.copy_buffer_to_buffer(
                    &voltage.buffer,
                    0,
                    staging,
                    split,
                    voltage.buffer.size(),
                );
            },
            |raw| {
                let (bits, state) = raw.split_at(split as usize);
                let width = voltage.buffer.size() as usize / 4;
                let bytes = compact(bits, width, input.shape()[0]);
                Ok((
                    PackedSpikes::from_bytes(bytes, input.shape().to_vec(), DType::F32)?,
                    readback::tensor(state, voltage.shape())?,
                ))
            },
        )
    }

    fn scan(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        output: Output,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let (op, spikes, voltage) = self.prepare_scan(input, initial, output, None, true)?;
        self.gpu.record(|enc| {
            op.encode(enc);
            Ok((spikes, voltage))
        })
    }

    pub(super) fn layer_forward(
        &self,
        input: &GpuTensor,
        mode: xiyiml::nn::StepMode,
        rate: bool,
    ) -> Result<GpuTensor> {
        self.layer_scan(input, None, mode, rate, Capture::None)
            .map(|(y, _)| y)
    }

    pub(super) fn layer_scan(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        mode: xiyiml::nn::StepMode,
        rate: bool,
        capture: Capture,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let output = Output::layer(rate, capture == Capture::Trace);
        let (op, spikes, state) =
            self.prepare_scan(input, initial, output, Some(mode), capture != Capture::None)?;
        self.gpu.record(|enc| {
            op.encode(enc);
            Ok((spikes, state))
        })
    }

    fn scan_params(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        layer: Option<xiyiml::nn::StepMode>,
    ) -> Result<(Params, Vec<usize>)> {
        self.gpu.check(input)?;
        if input.tokens.is_some() || initial.is_some_and(|v| v.tokens.is_some()) {
            return Err(invalid("spike scans require floating input and state"));
        }
        let mut p = self.params;
        let frame = scan_dimensions(&mut p, input.shape(), layer)?;
        if let Some(v) = initial {
            self.gpu.check(v)?;
            if v.shape() != frame {
                return Err(Error::InvalidShape(
                    "initial state must match one frame".into(),
                ));
            }
        }
        // Graph optimizers update this buffer in place, including on cached replays.
        if layer.is_some() && self.weight.is_some() {
            p[18] = 2;
        }
        p[7] = initial.is_some() as u32;
        Ok((p, frame))
    }

    fn prepare(
        &self,
        pipeline: &ComputePipeline,
        p: &Params,
        buffers: &[&Buffer],
        grid: [u32; 2],
    ) -> Result<ScanDispatch> {
        // Preserve the exact F32 coefficient of an imported CPU model until the first device update.
        let Some(w) = self.w().filter(|_| p[18] != 0) else {
            return Ok(ScanDispatch {
                op: self.gpu.prepare(pipeline, p, buffers, grid)?,
                weight: None,
            });
        };
        // Stateless graph calls reuse the initial-state binding for the live scalar.
        if p[7] == 0 {
            let mut args = buffers.to_vec();
            args[1] = &w.buffer;
            return Ok(ScanDispatch {
                op: self.gpu.prepare(pipeline, p, &args, grid)?,
                weight: None,
            });
        }
        let uniform = self.gpu.init(p, Usage::UNIFORM | Usage::COPY_DST);
        let op = self.gpu.bind(pipeline, &uniform, buffers, grid)?;
        Ok(ScanDispatch {
            op,
            weight: Some(((*w.buffer).clone(), uniform)),
        })
    }

    /// Forward and BPTT. Use grad_initial as the terminal seed for the previous chunk.
    pub fn spikes_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_spikes: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeVjp> {
        self.backward(
            input,
            initial,
            grad_spikes,
            grad_final,
            Reverse::Standalone(Output::Dense),
        )
    }

    /// Differentiate a time-mean firing rate with a single-frame seed. Retains the full spike raster.
    pub fn spike_rate_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_rate: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeVjp> {
        self.backward(
            input,
            initial,
            grad_rate,
            grad_final,
            Reverse::Standalone(Output::Rate),
        )
    }

    pub(super) fn layer_vjp(
        &self,
        input: &GpuTensor,
        seed: &GpuTensor,
        mode: xiyiml::nn::StepMode,
        rate: bool,
        sgd: Option<f32>,
    ) -> Result<(GpuTensor, Option<GpuTensor>)> {
        let output = if rate { Output::Rate } else { Output::Dense };
        let layer = LayerBackward {
            mode,
            update: sgd,
            keep_initial_grad: false,
        };
        let grad = self.backward(input, None, seed, None, Reverse::Layer(output, layer))?;
        Ok((grad.grad_input, grad.grad_w))
    }

    /// Device-only layer pullback that keeps the voltage adjoint but does not
    /// allocate a redundant spike raster or a second copy of the final frame.
    pub(super) fn streaming_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        seed: &GpuTensor,
        terminal: (Option<&GpuTensor>, Capture),
        mode: xiyiml::nn::StepMode,
        rate: bool,
    ) -> Result<(GpuTensor, GpuTensor, Option<GpuTensor>)> {
        let (terminal, capture) = terminal;
        let output = Output::layer(rate, capture == Capture::Trace);
        let layer = LayerBackward {
            mode,
            update: None,
            keep_initial_grad: true,
        };
        let grad = self.backward(
            input,
            initial,
            seed,
            terminal,
            Reverse::Layer(output, layer),
        )?;
        Ok((grad.grad_input, grad.grad_initial, grad.grad_w))
    }

    pub(crate) fn projected_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        seed: &GpuTensor,
        terminal: Option<&GpuTensor>,
        charge: GpuTensor,
    ) -> Result<SpikeVjp> {
        self.backward(input, initial, seed, terminal, Reverse::Projected(charge))
    }

    fn backward(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        seed: &GpuTensor,
        grad_final: Option<&GpuTensor>,
        source: Reverse,
    ) -> Result<SpikeVjp> {
        let (output, layer, charge) = match source {
            Reverse::Standalone(output) => (output, None, None),
            Reverse::Layer(output, layer) => (output, Some(layer), None),
            Reverse::Projected(h) => (Output::Dense, None, Some(h)),
        };
        let projected = charge.is_some();
        let rate = output.rate();
        let trace = output.trace();
        let gpu = &self.gpu;
        let retain = layer.is_none();
        let update = layer.and_then(|l| l.update);
        let stream = layer.is_some_and(|l| l.keep_initial_grad);
        let (mut p, frame) = self.scan_params(input, initial, layer.map(|l| l.mode))?;
        let frame = frame.as_slice();
        gpu.check(seed)?;
        let trajectory;
        let voltage_shape = if trace {
            trajectory = trace_shape(frame, p[0]);
            &trajectory[..]
        } else {
            frame
        };
        if seed.tokens.is_some() || seed.shape() != if rate { frame } else { input.shape() } {
            return Err(Error::InvalidShape(
                "gradient must match spike or rate shape".into(),
            ));
        }
        if let Some(v) = grad_final {
            gpu.check(v)?;
            if v.tokens.is_some() || v.shape() != voltage_shape {
                return Err(Error::InvalidShape(
                    "voltage gradient must match the requested final frame or trajectory".into(),
                ));
            }
        }
        set_surrogate(&mut p, self.config.surrogate)?;
        p[8] = rate as u32
            | ((!retain as u32) << 1)
            | ((stream as u32) << 2)
            | ((projected as u32) << 3);
        p[12] = grad_final.is_some() as u32;
        p[22] = trace as u32;
        let dispatch = || {
            let width = p[1];
            // Layers only consume dx and dw. Unused writable bindings need one word each.
            let saved = |shape: &[usize]| gpu.allocate(if retain { shape } else { &[] });
            let result = SpikeVjp {
                spikes: saved(if projected { &[] } else { input.shape() })?,
                voltage: saved(voltage_shape)?,
                grad_input: match charge {
                    Some(h) => h,
                    None => gpu.allocate(input.shape())?,
                },
                grad_initial: gpu.allocate(if retain || stream { frame } else { &[] })?,
                grad_w: self
                    .weight
                    .as_ref()
                    .filter(|_| update.is_none())
                    .map(|_| gpu.allocate(&[]))
                    .transpose()?,
            };
            let scratch = self
                .weight
                .as_ref()
                .map(|_| gpu.allocate(&[2, width as usize]))
                .transpose()?;
            let groups = width.div_ceil(128);
            // Specialize IF and input-decaying LIF with sigmoid gradients.
            let kernel = if p[9] == 0 && p[0] <= 32 {
                p[2].min(2)
            } else {
                2
            };
            let pipeline = if projected || trace || p[21] != 0 {
                &self.precision_kernels()?[1]
            } else if kernel < 2 && p[0] == 32 {
                &gpu.0.bptt32[kernel as usize]
            } else {
                &gpu.0.bptt[kernel as usize]
            };
            let op = self.prepare(
                pipeline,
                &p,
                &[
                    &input.buffer,
                    initial.map_or(&gpu.0.dummy, |v| &v.buffer),
                    &result.spikes.buffer,
                    &result.voltage.buffer,
                    &seed.buffer,
                    grad_final.map_or(&gpu.0.dummy, |v| &v.buffer),
                    &result.grad_input.buffer,
                    &scratch.as_ref().unwrap_or(&result.grad_initial).buffer,
                ],
                [groups.min(65535), groups.div_ceil(65535)],
            )?;
            gpu.record(|enc| {
                op.encode(enc);
                if let (Some(tmp), Some(dw)) = (&scratch, result.grad_w.as_ref().or(self.w())) {
                    if retain || stream {
                        enc.copy_buffer_to_buffer(
                            &tmp.buffer,
                            0,
                            &result.grad_initial.buffer,
                            0,
                            result.grad_initial.buffer.size(),
                        );
                    }
                    gpu.dispatch(
                        enc,
                        &gpu.0.spike_weight,
                        &[width, update.unwrap_or(0.).to_bits()],
                        &[&tmp.buffer, &dw.buffer],
                        [1, 1],
                    )?;
                }
                Ok(result)
            })
        };
        // Fixed cells need no parameter binding. Reuse all four outputs
        // as a unit, so holding even one gradient keeps its siblings live.
        // The scan parameters include the surrogate, layout and seed kind.
        if !retain
            || projected
            || self.weight.is_some()
            || initial.is_some()
            || grad_final.is_some()
        {
            return dispatch();
        }
        let [spikes, voltage, grad_input, grad_initial] = gpu.0.projections.run_group(
            gpu,
            [input, seed].into_iter().map(|v| (&v.buffer, v.shape())),
            &p,
            || {
                let r = dispatch()?;
                Ok([
                    Some(r.spikes),
                    Some(r.voltage),
                    Some(r.grad_input),
                    Some(r.grad_initial),
                ])
            },
        )?;
        Ok(SpikeVjp {
            spikes: spikes.unwrap(),
            voltage: voltage.unwrap(),
            grad_input: grad_input.unwrap(),
            grad_initial: grad_initial.unwrap(),
            grad_w: None,
        })
    }

    fn prepare_scan(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        output: Output,
        layer: Option<xiyiml::nn::StepMode>,
        keep_final: bool,
    ) -> Result<(ScanDispatch, GpuTensor, GpuTensor)> {
        let (mut p, frame) = self.scan_params(input, initial, layer)?;
        let frame = frame.as_slice();
        p[8] = (output.rate() as u32) | ((!keep_final as u32) << 1);
        let [steps, width, ..] = p;
        let packed = matches!(output, Output::Packed);
        let trace = output.trace();
        p[22] = trace as u32;
        let fired = match output {
            Output::Dense | Output::Trace => self.gpu.allocate(input.shape())?,
            Output::Rate | Output::RateTrace => self.gpu.allocate(frame)?,
            Output::Packed => self
                .gpu
                .allocate(&[steps as usize, width.div_ceil(32) as usize])?,
        };
        let trajectory;
        let voltage = self.gpu.allocate(if !keep_final {
            &[]
        } else if trace {
            trajectory = trace_shape(frame, steps);
            &trajectory[..]
        } else {
            frame
        })?;
        let groups = width.div_ceil(128);
        let op = self.prepare(
            if trace || p[21] != 0 {
                &self.precision_kernels()?[if packed { 2 } else { 0 }]
            } else if packed {
                &self.gpu.0.packed
            } else {
                &self.gpu.0.spikes[p[2].min(2) as usize]
            },
            &p,
            &[
                &input.buffer,
                initial.map_or(&self.gpu.0.dummy, |v| &v.buffer),
                &fired.buffer,
                &voltage.buffer,
            ],
            [groups.min(65535), groups.div_ceil(65535)],
        )?;
        Ok((op, fired, voltage))
    }
}

struct ScanDispatch {
    op: Dispatch,
    weight: Option<(Buffer, Buffer)>,
}

impl ScanDispatch {
    fn encode(&self, enc: &mut CommandEncoder) {
        if let Some((w, uniform)) = &self.weight {
            enc.copy_buffer_to_buffer(w, 0, uniform, uniform.size() - 4, 4);
        }
        self.op.encode(enc);
    }
}

fn check_weight(w: &Tensor) -> Result<()> {
    if w.dtype() != DType::F32 || w.ndim() != 0 || !w.item()?.is_finite() {
        return Err(invalid("GPU neurons require a finite F32 scalar weight"));
    }
    Ok(())
}

pub(super) fn surrogate_parts(s: Surrogate) -> Result<(u32, f64, f64, u32)> {
    use Surrogate::*;
    let mut harmonics = 0;
    let (kind, a, b) = match s {
        Sigmoid { alpha } => (0, alpha, 0.),
        ATan { alpha } => (1, alpha, 0.),
        DeterministicPass => (2, 1., 0.),
        SuperSpike { alpha } => (3, alpha, 0.),
        Rect { alpha } => (4, alpha, 0.),
        DSpike { alpha } => {
            let k = 0.5 * alpha;
            (5, alpha, if alpha < 1e-8 { 1. } else { k / k.tanh() })
        }
        PiecewiseQuadratic { alpha } => (6, alpha, 0.),
        PiecewiseExp { alpha } => (7, alpha, 0.),
        SoftSign { alpha } => (8, alpha, 0.),
        NonzeroSignLogAbs { alpha } => (9, alpha, 0.),
        Erf { alpha } => (10, alpha, 0.),
        PiecewiseLeakyRelu { width, leak } => (11, width, leak),
        NormalizedPiecewiseLeakyRelu { width, leak } => (18, width, leak),
        SquarewaveFourier { terms, period } => {
            harmonics = u32::try_from(terms)
                .map_err(|_| invalid("Fourier terms exceed GPU index range"))?;
            (12, std::f64::consts::TAU / period, 4. / period)
        }
        S2nn { alpha, beta } => (13, alpha, beta),
        QPseudoSpike { alpha } => (14, alpha, 2. / (alpha - 1.)),
        LeakyKRelu { leak, k } => (15, leak, k),
        FakeNumericalGradient { alpha } => (16, alpha, 0.),
        LogTailedRelu { alpha } => (17, alpha, 0.),
    };
    Ok((kind, a, b, harmonics))
}

pub(super) fn set_surrogate(p: &mut [u32], s: Surrogate) -> Result<()> {
    let (kind, a, b, terms) = surrogate_parts(s)?;
    p[14] = terms;
    p[9] = kind;
    p[10] = finite(a)?.to_bits();
    p[13] = finite(b)?.to_bits();
    Ok(())
}

// The CPU format has no padding between frames.
fn compact(raw: &[u8], width: usize, steps: usize) -> Vec<u8> {
    if width.is_multiple_of(32) {
        return raw.to_vec();
    }
    let mut bytes = Vec::with_capacity((width * steps).div_ceil(8));
    let mut carry = 0u64;
    let mut shift = 0;
    for frame in raw.chunks_exact(width.div_ceil(32) * 4) {
        let mut left = width;
        for word in frame.as_chunks::<4>().0 {
            carry |= u64::from(u32::from_le_bytes(*word)) << shift;
            shift += left.min(32);
            left = left.saturating_sub(32);
            while shift >= 8 {
                bytes.push(carry as u8);
                carry >>= 8;
                shift -= 8;
            }
        }
    }
    if shift != 0 {
        bytes.push(carry as u8);
    }
    bytes
}
