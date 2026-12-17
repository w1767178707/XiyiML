use super::*;
use xiyiml::{
    DType,
    snn::{
        EifConfig, Neuron, NeuronConfig, NeuronDynamics, QifConfig, Reset, Surrogate,
        spike_ops::PackedSpikes,
    },
};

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
    Packed,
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
}

#[derive(Debug)]
pub struct SpikeVjp {
    pub spikes: GpuTensor,
    pub voltage: GpuTensor,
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
                if decay_input {
                    (1, time)
                } else if rest == 0. {
                    (2, (1. - 1. / tau) as f32)
                } else {
                    (3, time)
                }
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
                (
                    if decay_input {
                        7
                    } else if rest == 0. {
                        8
                    } else {
                        9
                    },
                    decay,
                )
            }
        };
        p[2] = mode;
        p[6] = factor.to_bits();
        Ok(Self {
            gpu: gpu.clone(),
            params: p,
            weight,
            config,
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
        let (op, words, voltage) = self.prepare_scan(input, initial, Output::Packed, None)?;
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
        let (op, spikes, voltage) = self.prepare_scan(input, initial, output, None)?;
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
        let output = if rate { Output::Rate } else { Output::Dense };
        let (op, spikes, _) = self.prepare_scan(input, None, output, Some(mode))?;
        self.gpu.record(|enc| {
            op.encode(enc);
            Ok(spikes)
        })
    }

    fn scan_params(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        layer: Option<xiyiml::nn::StepMode>,
    ) -> Result<(Params, Vec<usize>)> {
        use xiyiml::nn::StepMode;
        self.gpu.check(input)?;
        let mut frame = input.shape.clone();
        if frame.is_empty() || (layer.is_some() && frame.len() < 2) {
            return Err(Error::InvalidShape(
                "missing spiking time or batch axis".into(),
            ));
        }
        let axis = match layer {
            Some(StepMode::BatchFirst) => 1,
            Some(StepMode::TimeLast) => frame.len() - 1,
            None | Some(StepMode::TimeMajor) => 0,
            Some(StepMode::Single) => {
                return Err(invalid("single step needs explicit neuron state"));
            }
        };
        let steps = frame.remove(axis);
        if let Some(v) = initial {
            self.gpu.check(v)?;
            if v.shape() != frame {
                return Err(Error::InvalidShape(
                    "initial state must match one frame".into(),
                ));
            }
        }
        let mut p = self.params;
        // Graph optimizers update this buffer in place, including on cached replays.
        if layer.is_some() && self.weight.is_some() {
            p[18] = 2;
        }
        p[0] = steps as u32;
        p[1] = frame.iter().product::<usize>() as u32;
        p[7] = initial.is_some() as u32;
        p[19] = frame[axis..].iter().product::<usize>() as u32;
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
        self.backward(input, initial, grad_spikes, grad_final, false, None)
    }

    /// Differentiate a time-mean firing rate with a single-frame seed. Retains the full spike raster.
    pub fn spike_rate_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_rate: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeVjp> {
        self.backward(input, initial, grad_rate, grad_final, true, None)
    }

    pub(super) fn layer_vjp(
        &self,
        input: &GpuTensor,
        seed: &GpuTensor,
        mode: xiyiml::nn::StepMode,
        rate: bool,
        sgd: Option<f32>,
    ) -> Result<(GpuTensor, Option<GpuTensor>)> {
        let grad = self.backward(input, None, seed, None, rate, Some((mode, sgd)))?;
        Ok((grad.grad_input, grad.grad_w))
    }

    fn backward(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        seed: &GpuTensor,
        grad_final: Option<&GpuTensor>,
        rate: bool,
        layer: Option<(xiyiml::nn::StepMode, Option<f32>)>,
    ) -> Result<SpikeVjp> {
        let gpu = &self.gpu;
        let retain = layer.is_none();
        let update = layer.and_then(|(_, lr)| lr);
        let (mut p, frame) = self.scan_params(input, initial, layer.map(|(mode, _)| mode))?;
        let frame = frame.as_slice();
        gpu.check(seed)?;
        if seed.shape() != if rate { frame } else { input.shape() } {
            return Err(Error::InvalidShape(
                "gradient must match spike or rate shape".into(),
            ));
        }
        if let Some(v) = grad_final {
            gpu.check(v)?;
            if v.shape() != frame {
                return Err(Error::InvalidShape(
                    "terminal gradient must match one frame".into(),
                ));
            }
        }
        set_surrogate(&mut p, self.config.surrogate)?;
        p[8] = rate as u32 | ((!retain as u32) << 1);
        p[12] = grad_final.is_some() as u32;
        let width = p[1];
        // Layers only consume dx and dw. Unused writable bindings need one word each.
        let saved = |shape: &[usize]| gpu.allocate(if retain { shape } else { &[] });
        let result = SpikeVjp {
            spikes: saved(input.shape())?,
            voltage: saved(frame)?,
            grad_input: gpu.allocate(input.shape())?,
            grad_initial: saved(frame)?,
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
        let pipeline = if kernel < 2 && p[0] == 32 {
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
                if retain {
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
    }

    fn prepare_scan(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        output: Output,
        layer: Option<xiyiml::nn::StepMode>,
    ) -> Result<(ScanDispatch, GpuTensor, GpuTensor)> {
        let (mut p, frame) = self.scan_params(input, initial, layer)?;
        let frame = frame.as_slice();
        p[8] = (matches!(output, Output::Rate) as u32) | ((layer.is_some() as u32) << 1);
        let [steps, width, ..] = p;
        let packed = matches!(output, Output::Packed);
        let fired = match output {
            Output::Dense => self.gpu.allocate(input.shape())?,
            Output::Rate => self.gpu.allocate(frame)?,
            Output::Packed => self
                .gpu
                .allocate(&[steps as usize, width.div_ceil(32) as usize])?,
        };
        let voltage = self
            .gpu
            .allocate(if layer.is_some() { &[] } else { frame })?;
        let groups = width.div_ceil(128);
        let op = self.prepare(
            if packed {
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

pub(super) fn set_surrogate(p: &mut [u32], s: Surrogate) -> Result<()> {
    use Surrogate::*;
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
        SquarewaveFourier { terms, period } => {
            p[14] = u32::try_from(terms)
                .map_err(|_| invalid("Fourier terms exceed GPU index range"))?;
            (12, std::f64::consts::TAU / period, 4. / period)
        }
        S2nn { alpha, beta } => (13, alpha, beta),
        QPseudoSpike { alpha } => (14, alpha, 2. / (alpha - 1.)),
        LeakyKRelu { leak, k } => (15, leak, k),
        FakeNumericalGradient { alpha } => (16, alpha, 0.),
        LogTailedRelu { alpha } => (17, alpha, 0.),
    };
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
