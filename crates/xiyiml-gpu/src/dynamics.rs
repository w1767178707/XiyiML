use super::*;
use std::{any::Any, sync::OnceLock};
use xiyiml::{
    nn::{Module, StepMode},
    snn::{
        AdExConfig, ConductanceConfig, HhConfig, HhReadout, HindmarshRoseConfig, IfbConfig,
        IzhikevichConfig, Model, MorrisLecarConfig, MorrisLecarFullConfig, PifConfig, Solver,
        SpikingLayer, StatefulNeuron, WangBuzsakiConfig,
    },
};

#[derive(Debug)]
struct Kernels {
    model: u32,
    // Three readout modes with either full or checkpointed history.
    forward: [OnceLock<ComputePipeline>; 6],
    backward: [OnceLock<ComputePipeline>; 6],
    unused: OnceLock<Buffer>,
}

/// GPU snapshot of a continuous-time cell. State tensors are stacked on axis 0
/// in CPU state_names() order. Storage uses FP32, including PIF timers.
/// Izhikevich cells integrate, reset and propagate adjoints in FP64 on capable
/// adapters to limit long-trace drift. Other cells and adapters use FP32.
/// Invalid device values propagate NaN without triggering a host readback.
#[derive(Debug, Clone)]
pub struct GpuStatefulNeuron {
    gpu: Gpu,
    params: [u32; 32],
    channels: usize,
    checkpoint: bool,
    names: Vec<&'static str>,
    kernels: Arc<Kernels>,
}

/// The sequence (or rate), terminal state (or trajectory) and seeded derivatives.
#[derive(Debug)]
pub struct StatefulVjp {
    pub spikes: GpuTensor,
    pub state: GpuTensor,
    pub grad_input: GpuTensor,
    pub grad_initial: GpuTensor,
}

struct Seeds<'a> {
    spikes: &'a GpuTensor,
    state: Option<&'a GpuTensor>,
}

fn config(model: &dyn Any) -> Result<(u32, bool, [f64; 12])> {
    let mut values = [0.; 12];
    let mut put = |id, soft, params: &[f64]| {
        values[..params.len()].copy_from_slice(params);
        Ok((id, soft, values))
    };
    if let Some(m) = model.downcast_ref::<AdExConfig>() {
        if !(m.threshold as f32 > m.v_t as f32
            && ((m.threshold - m.v_t) as f32 / m.delta_t as f32)
                .exp()
                .is_finite())
        {
            return Err(invalid("AdEx cutoff must be representable in FP32"));
        }
        return put(
            0,
            m.soft_reset,
            &[
                m.capacitance,
                m.g_leak,
                m.e_leak,
                m.v_t,
                m.delta_t,
                m.tau_w,
                m.a,
                m.b,
                m.v_reset,
            ],
        );
    }
    if let Some(m) = model.downcast_ref::<IzhikevichConfig>() {
        return put(
            1,
            m.soft_reset,
            &[1., m.a, m.b, m.c, m.d, f64::from(m.recovery_after_voltage)],
        );
    }
    if let Some(m) = model.downcast_ref::<IfbConfig>() {
        return put(
            2,
            m.soft_reset,
            &[
                m.capacitance,
                m.g_leak,
                m.e_leak,
                m.g_t,
                m.e_t,
                m.v_h,
                m.tau_recovery,
                m.tau_inactivation,
                m.v_reset,
            ],
        );
    }
    if let Some(m) = model.downcast_ref::<ConductanceConfig>() {
        return put(
            3,
            m.soft_reset,
            &[
                m.capacitance,
                m.g_leak,
                m.e_leak,
                m.e_exc,
                m.e_inh,
                m.tau_exc,
                m.tau_inh,
                0.,
                m.v_reset,
            ],
        );
    }
    if let Some(m) = model.downcast_ref::<PifConfig>() {
        return put(
            4,
            m.soft_reset,
            &[
                m.capacitance,
                m.bias,
                m.refractory,
                0.,
                0.,
                0.,
                0.,
                0.,
                m.reset_voltage,
            ],
        );
    }
    if let Some(m) = model.downcast_ref::<HhConfig>() {
        return put(
            5,
            false,
            &[
                m.capacitance,
                m.g_na,
                m.g_k,
                m.g_leak,
                m.e_na,
                m.e_k,
                m.e_leak,
                m.rate_scale,
            ],
        );
    }
    if let Some(m) = model.downcast_ref::<WangBuzsakiConfig>() {
        return put(
            6,
            false,
            &[
                m.capacitance,
                m.g_na,
                m.g_k,
                m.g_leak,
                m.e_na,
                m.e_k,
                m.e_leak,
                m.phi,
            ],
        );
    }
    if let Some(m) = model.downcast_ref::<HindmarshRoseConfig>() {
        return put(7, false, &[1., m.a, m.b, m.c, m.d, m.r, m.s, m.x_rest]);
    }
    let (kind, m) = if let Some(m) = model.downcast_ref::<MorrisLecarConfig>() {
        (8, m)
    } else if let Some(m) = model.downcast_ref::<MorrisLecarFullConfig>() {
        (9, &m.membrane)
    } else {
        return Err(invalid("unsupported continuous-time GPU neuron"));
    };
    put(
        kind,
        false,
        &[
            m.capacitance,
            m.g_ca,
            m.g_k,
            m.g_leak,
            m.e_ca,
            m.e_k,
            m.e_leak,
            m.v1,
            m.v2,
            m.v3,
            m.v4,
            m.phi,
        ],
    )
}

fn fp(value: f64) -> Result<u32> {
    let cast = value as f32;
    if cast.is_finite() && (cast != 0. || value == 0.) {
        Ok(cast.to_bits())
    } else {
        Err(invalid("neuron parameter outside FP32 range"))
    }
}

impl GpuStatefulNeuron {
    /// Import coefficients, solver, substeps and surrogate settings, leaving the CPU stream untouched.
    pub fn from_cpu<M: Model<N>, const N: usize>(
        gpu: &Gpu,
        cell: &StatefulNeuron<M, N>,
    ) -> Result<Self> {
        let mut params = [0; 32];
        let m = cell.model();
        let (model, soft, constants) = config(m)?;
        let mut surrogate = [0; 20];
        spikes::set_surrogate(&mut surrogate, cell.surrogate())?;
        params[2] =
            u32::try_from(cell.substeps()).map_err(|_| invalid("too many solver substeps"))?;
        params[3] = match cell.solver() {
            Solver::Euler => 0,
            Solver::Midpoint => 1,
            Solver::Rk4 => 2,
        };
        params[8] = fp(m.dt() / cell.substeps() as f64)?;
        params[9..15].copy_from_slice(&surrogate[9..15]);
        params[11] = cell.detach_reset() as u32;
        params[12] = fp(m.threshold())?;
        params[15] = soft as u32;
        for (dst, value) in params[16..].iter_mut().zip(m.initial()) {
            *dst = fp(value)?;
        }
        if let Some(full) = (m as &dyn Any).downcast_ref::<MorrisLecarFullConfig>() {
            params[19] = fp(full.lambda_m)?;
        }
        for (dst, value) in params[20..].iter_mut().zip(constants) {
            *dst = fp(value)?;
        }
        if model == 1 && gpu.supports_f64() {
            // Only two state components are used. Keep the low part of the
            // ATan coefficient in initial.z for the wide surrogate slope.
            if let xiyiml::snn::Surrogate::ATan { alpha } = cell.surrogate() {
                params[18] = ((alpha - f64::from(alpha as f32)) as f32).to_bits();
            }
            // The Izhikevich cell has six unused uniform slots. Keep the low
            // parts of dt, a, b, c, d and threshold for the wide integrator.
            let values = [
                m.dt() / cell.substeps() as f64,
                constants[1],
                constants[2],
                constants[3],
                constants[4],
                m.threshold(),
            ];
            for (dst, value) in params[26..].iter_mut().zip(values) {
                *dst = ((value - f64::from(value as f32)) as f32).to_bits();
            }
        }
        if M::RESET
            && f32::from_bits(params[if model == 1 { 23 } else { 28 }])
                >= f32::from_bits(params[12])
        {
            return Err(invalid("reset voltage must remain below threshold in FP32"));
        }
        Ok(Self {
            gpu: gpu.clone(),
            params,
            channels: M::CHANNELS,
            checkpoint: false,
            names: cell.state_names().to_vec(),
            kernels: Arc::new(Kernels {
                model,
                forward: Default::default(),
                backward: Default::default(),
                unused: OnceLock::new(),
            }),
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Store one HH state per eight solver substeps, replaying the intervening
    /// steps locally during BPTT. Gradients propagate across block boundaries.
    /// HH also selects this mode automatically if a full tape exceeds the
    /// device's storage binding limit. Explicit trace outputs are unchanged.
    pub fn with_hh_checkpointing(mut self) -> Result<Self> {
        if self.kernels.model != 5 {
            return Err(invalid("substep checkpointing requires an HH cell"));
        }
        self.checkpoint = true;
        Ok(self)
    }

    pub fn state_names(&self) -> &[&'static str] {
        &self.names
    }

    pub(super) fn layer(gpu: &Gpu, any: &dyn Any) -> Result<Option<(Self, StepMode, bool)>> {
        macro_rules! cells {
            ($($config:ty => $states:literal),*) => {
                $(if let Some(layer) = any.downcast_ref::<SpikingLayer<StatefulNeuron<$config,$states>>>() {
                    let mode = layer.step_mode().unwrap_or(StepMode::BatchFirst);
                    if mode == StepMode::Single { return Ok(None); }
                    return Ok(Some((Self::from_cpu(gpu,layer.cell())?, mode, layer.is_rate())));
                })*
            };
        }
        cells!(
            AdExConfig => 2, IzhikevichConfig => 2, IfbConfig => 2, ConductanceConfig => 3,
            PifConfig => 2, HhConfig => 4, WangBuzsakiConfig => 3, HindmarshRoseConfig => 3,
            MorrisLecarConfig => 2, MorrisLecarFullConfig => 3
        );
        Ok(None)
    }

    // An unused writable binding cannot alias the read-only GPU dummy.
    fn unused(&self) -> &Buffer {
        self.kernels.unused.get_or_init(|| {
            self.gpu.0.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: Usage::STORAGE,
                mapped_at_creation: false,
            })
        })
    }

    fn pipeline(&self, reverse: bool, mode: usize) -> Result<&ComputePipeline> {
        let (entry, cache) = if reverse {
            ("reverse_scan", &self.kernels.backward[mode])
        } else {
            ("scan", &self.kernels.forward[mode])
        };
        if let Some(pipeline) = cache.get() {
            return Ok(pipeline);
        }
        let device = &self.gpu.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        macro_rules! shader {
            ($precision:literal) => {
                concat!(
                    $precision,
                    include_str!("hh_real.wgsl"),
                    "\n",
                    include_str!("hh_rates.wgsl"),
                    "\n",
                    include_str!("dynamics.wgsl"),
                    "\n",
                    include_str!("dynamics/izhikevich.wgsl"),
                    "\n",
                    include_str!("surrogate.wgsl")
                )
            };
        }
        let source = if self.kernels.model == 1 && self.gpu.supports_f64() {
            shader!("enable wgpu_f64;\nalias IzhReal = f64;\n")
        } else {
            shader!("alias IzhReal = f32;\n")
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[
                    ("model", self.kernels.model as f64),
                    ("solver", self.params[3] as f64),
                    ("hh_mode", (mode % 3) as f64),
                    ("hh_checkpoint", (mode / 3) as f64),
                ],
                ..Default::default()
            },
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(backend(error));
        }
        Ok(cache.get_or_init(|| pipeline))
    }

    /// Time-major current [time, ...]. Conductance cells accept [time, ..., 3].
    /// The last axis then supplies applied current, excitatory and inhibitory jumps.
    pub fn multi_step_with_state(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.forward(input, initial, false, false)
    }

    /// Return spikes and the trajectory [states, time, ...] of all post-step states.
    pub fn multi_step_trace(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.forward(input, initial, false, true)
    }

    /// One frame with an explicit voltage/state seed and no time dimension.
    pub fn single_step_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_spikes: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<StatefulVjp> {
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
        let (y, state) = self.multi_step_with_state(&input.as_single_frame()?, initial)?;
        Ok((y.reshape(&y.shape()[1..])?, state))
    }

    pub fn spike_rate(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.forward(input, initial, true, false)
    }

    pub fn spikes_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_spikes: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<StatefulVjp> {
        self.scan(
            input,
            initial,
            false,
            false,
            Seeds {
                spikes: grad_spikes,
                state: grad_final,
            },
        )
    }

    pub fn spike_rate_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_rate: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<StatefulVjp> {
        self.scan(
            input,
            initial,
            true,
            false,
            Seeds {
                spikes: grad_rate,
                state: grad_final,
            },
        )
    }

    /// Differentiate both spikes and post-step trajectories. Supply state seeds
    /// in the same order as the stacked output of multi_step_trace.
    pub fn trajectory_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_spikes: &GpuTensor,
        grad_trajectory: &GpuTensor,
    ) -> Result<StatefulVjp> {
        self.scan(
            input,
            initial,
            false,
            true,
            Seeds {
                spikes: grad_spikes,
                state: Some(grad_trajectory),
            },
        )
    }

    fn forward(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        rate: bool,
        trace: bool,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let (output, state, _) = self.run(
            input,
            initial,
            Scan {
                rate,
                trace,
                ..Scan::default()
            },
        )?;
        Ok((output, state))
    }

    fn scan(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        rate: bool,
        trace: bool,
        seeds: Seeds<'_>,
    ) -> Result<StatefulVjp> {
        self.gpu.segment(|| {
            let pass = self.training(
                input,
                initial,
                Scan {
                    rate,
                    trace,
                    ..Scan::default()
                },
            )?;
            let (grad_input, grad_initial, _) = pass.backward(seeds.spikes, seeds.state)?;
            Ok(StatefulVjp {
                spikes: pass.output,
                state: pass.state,
                grad_input,
                grad_initial,
            })
        })
    }

    /// Record one time-major HH sequence. Shared [Na, K, leak] log gains multiply
    /// the configured conductances by exp(log_gains). The initial and terminal
    /// state shapes are [4, ...]. No host transfer is needed to build a loss.
    pub fn hh_training(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        log_gains: &GpuTensor,
        readout: HhReadout,
    ) -> Result<GpuHhPass> {
        self.training(
            input,
            initial,
            Scan {
                gains: Some(log_gains),
                voltage: readout == HhReadout::Voltage,
                ..Scan::default()
            },
        )
        .map(GpuHhPass)
    }

    /// As in `hh_training`, with all four post-step trajectories [4, time, ...].
    pub fn hh_trace_training(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        log_gains: &GpuTensor,
        readout: HhReadout,
    ) -> Result<GpuHhPass> {
        self.training(
            input,
            initial,
            Scan {
                gains: Some(log_gains),
                voltage: readout == HhReadout::Voltage,
                trace: true,
                ..Scan::default()
            },
        )
        .map(GpuHhPass)
    }

    pub(crate) fn training(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        options: Scan<'_>,
    ) -> Result<Pass> {
        let (output, state, tape) = self.run(
            input,
            initial,
            Scan {
                record: true,
                ..options
            },
        )?;
        Ok(Pass {
            cell: self.clone(),
            input: input.clone(),
            output,
            state,
            gains: options.gains.cloned(),
            tape: tape.ok_or_else(|| invalid("missing neuron history"))?,
        })
    }

    pub(crate) fn layer_forward(&self, input: &GpuTensor, options: Scan<'_>) -> Result<GpuTensor> {
        self.run(input, None, options).map(|(y, _, _)| y)
    }

    fn run(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        options: Scan<'_>,
    ) -> Result<(GpuTensor, GpuTensor, Option<Tape>)> {
        let Scan {
            rate,
            trace,
            voltage,
            gains,
            record,
        } = options;
        let gpu = &self.gpu;
        gpu.check(input)?;
        if let Some(g) = gains {
            if self.kernels.model != 5 {
                return Err(invalid("log conductance gains require an HH cell"));
            }
            check(gpu, g, &[3])?;
        }
        let mut shape = input.shape();
        if self.channels == 3 {
            let Some((&3, rest)) = shape.split_last() else {
                return Err(Error::InvalidShape(
                    "conductance cell requires three input channels".into(),
                ));
            };
            shape = rest;
        }
        let Some((&steps, frame)) = shape.split_first() else {
            return Err(Error::InvalidShape("missing neuron time axis".into()));
        };
        let width: usize = frame.iter().product();
        let spikes_shape = if rate { frame } else { shape };
        let mut state_shape = vec![self.names.len()];
        state_shape.extend_from_slice(frame);
        if let Some(state) = initial {
            check(gpu, state, &state_shape)?;
        }
        let mut output_shape = state_shape.clone();
        if trace {
            output_shape.insert(1, steps);
        }
        let mut p = self.params;
        p[0] = steps as u32;
        p[1] = width as u32;
        p[4] = initial.is_some() as u32;
        p[6] = rate as u32;
        p[7] = (record as u32) * 2 + trace as u32;
        let mut mode = if gains.is_some() {
            1 + usize::from(voltage)
        } else {
            0
        };
        let groups = p[1].div_ceil(128);
        let grid = [groups.min(65535), groups.div_ceil(65535)];
        let output = gpu.allocate(spikes_shape)?;
        let state = gpu.allocate(&output_shape)?;
        let tape = record
            .then(|| -> Result<Tape> {
                let substeps = p[0]
                    .checked_mul(p[2])
                    .ok_or_else(|| invalid("neuron substep count exceeds GPU indexing"))?;
                let mut rows = substeps as usize;
                if self.kernels.model == 5
                    && (self.checkpoint || gpu.bytes(&[rows, width, 4]).is_err())
                {
                    rows = rows.div_ceil(8);
                    mode += 3;
                }
                let history = gpu.allocate(&[rows, width, self.names.len()])?;
                Ok(Tape {
                    history,
                    p,
                    grid,
                    state_shape,
                    mode,
                })
            })
            .transpose()?;
        let op = gpu.bind(
            self.pipeline(false, mode)?,
            &gpu.uniform(&p),
            &[
                &input.buffer,
                initial.map_or(&gpu.0.dummy, |x| &x.buffer),
                &output.buffer,
                &state.buffer,
                tape.as_ref()
                    .map_or_else(|| self.unused(), |t| &*t.history.buffer),
                gains.map_or(&gpu.0.dummy, |g| &g.buffer),
            ],
            grid,
        )?;
        gpu.record(|enc| {
            op.encode(enc);
            Ok((output, state, tape))
        })
    }
}

fn check(gpu: &Gpu, x: &GpuTensor, expected: &[usize]) -> Result<()> {
    gpu.check(x)?;
    if x.shape() != expected || x.tokens.is_some() {
        return Err(Error::InvalidShape(format!(
            "neuron expected continuous {expected:?}, got {:?}",
            x.shape()
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Scan<'a> {
    pub(crate) rate: bool,
    pub(crate) voltage: bool,
    pub(crate) gains: Option<&'a GpuTensor>,
    pub(crate) trace: bool,
    pub(crate) record: bool,
}

#[derive(Clone, Debug)]
struct Tape {
    mode: usize,
    history: GpuTensor,
    p: [u32; 32],
    grid: [u32; 2],
    state_shape: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct Pass {
    cell: GpuStatefulNeuron,
    input: GpuTensor,
    pub(crate) output: GpuTensor,
    state: GpuTensor,
    gains: Option<GpuTensor>,
    tape: Tape,
}

impl Pass {
    pub(crate) fn backward(
        &self,
        grad_output: &GpuTensor,
        grad_state: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor, Option<GpuTensor>)> {
        let gpu = &self.cell.gpu;
        check(gpu, grad_output, self.output.shape())?;
        if let Some(g) = grad_state {
            check(gpu, g, self.state.shape())?;
        }
        let mut p = self.tape.p;
        p[5] = grad_state.is_some() as u32;
        let dx = gpu.allocate(self.input.shape())?;
        let ds = gpu.allocate(&self.tape.state_shape)?;
        let dg = self
            .gains
            .as_ref()
            .map(|_| gpu.allocate(&[3, p[1] as usize]))
            .transpose()?;
        let reverse = gpu.bind(
            self.cell.pipeline(true, self.tape.mode)?,
            &gpu.uniform(&p),
            &[
                &self.input.buffer,
                &grad_output.buffer,
                &dx.buffer,
                &ds.buffer,
                &self.tape.history.buffer,
                self.gains.as_ref().map_or(&gpu.0.dummy, |g| &g.buffer),
                grad_state.map_or(&gpu.0.dummy, |x| &x.buffer),
                dg.as_ref()
                    .map_or_else(|| self.cell.unused(), |g| &*g.buffer),
            ],
            self.tape.grid,
        )?;
        gpu.segment(|| {
            gpu.record(|enc| {
                reverse.encode(enc);
                Ok(())
            })?;
            let grad = dg.map(|g| g.sum_dim(1, false)).transpose()?;
            Ok((dx, ds, grad))
        })
    }
}

/// A reusable, device-resident HH forward pass. The state history is released
/// when this handle is dropped.
#[derive(Debug)]
pub struct GpuHhPass(Pass);

/// Gradients of currents, stacked initial states and three shared channel gains.
#[derive(Debug)]
pub struct GpuHhGradients {
    pub grad_input: GpuTensor,
    pub grad_initial: GpuTensor,
    pub grad_log_gains: GpuTensor,
}

impl GpuHhPass {
    /// Bytes used by the saved state history, excluding inputs and user outputs.
    pub fn history_bytes(&self) -> u64 {
        self.0.tape.history.buffer.size()
    }

    pub fn output(&self) -> &GpuTensor {
        &self.0.output
    }

    pub fn state(&self) -> &GpuTensor {
        &self.0.state
    }

    /// Seed the chosen readout and optionally the terminal state (or trajectory).
    pub fn backward(
        &self,
        grad_output: &GpuTensor,
        grad_state: Option<&GpuTensor>,
    ) -> Result<GpuHhGradients> {
        let (grad_input, grad_initial, gains) = self.0.backward(grad_output, grad_state)?;
        Ok(GpuHhGradients {
            grad_input,
            grad_initial,
            grad_log_gains: gains.ok_or_else(|| invalid("missing HH conductance gradient"))?,
        })
    }
}
