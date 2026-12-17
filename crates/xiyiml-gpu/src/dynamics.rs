use super::*;
use std::{any::Any, sync::OnceLock};
use xiyiml::{
    nn::{Module, StepMode},
    snn::{
        AdExConfig, ConductanceConfig, HhConfig, HindmarshRoseConfig, IfbConfig, IzhikevichConfig,
        Model, MorrisLecarConfig, MorrisLecarFullConfig, PifConfig, Solver, SpikingLayer,
        StatefulNeuron, WangBuzsakiConfig,
    },
};

#[derive(Debug)]
struct Kernels {
    model: u32,
    forward: OnceLock<ComputePipeline>,
    backward: OnceLock<ComputePipeline>,
}

/// GPU snapshot of a continuous-time cell. State tensors are stacked on axis 0
/// in CPU state_names() order. Integration and BPTT use FP32, including PIF timers.
/// Invalid device values propagate NaN without triggering a host readback.
#[derive(Debug, Clone)]
pub struct GpuStatefulNeuron {
    gpu: Gpu,
    params: [u32; 32],
    channels: usize,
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
            names: cell.state_names().to_vec(),
            kernels: Arc::new(Kernels {
                model,
                forward: OnceLock::new(),
                backward: OnceLock::new(),
            }),
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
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

    fn pipeline(&self, reverse: bool) -> Result<&ComputePipeline> {
        let (entry, cache) = if reverse {
            ("reverse_scan", &self.kernels.backward)
        } else {
            ("scan", &self.kernels.forward)
        };
        if let Some(pipeline) = cache.get() {
            return Ok(pipeline);
        }
        let device = &self.gpu.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("dynamics.wgsl"),
                    "\n",
                    include_str!("surrogate.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("model", self.kernels.model as f64)],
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
            Some(Seeds {
                spikes: grad_spikes,
                state: grad_final,
            }),
        )?
        .into_vjp()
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
            Some(Seeds {
                spikes: grad_rate,
                state: grad_final,
            }),
        )?
        .into_vjp()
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
            Some(Seeds {
                spikes: grad_spikes,
                state: Some(grad_trajectory),
            }),
        )?
        .into_vjp()
    }

    fn forward(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        rate: bool,
        trace: bool,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let output = self.scan(input, initial, rate, trace, None)?;
        Ok((output.spikes, output.state))
    }

    fn scan(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        rate: bool,
        trace: bool,
        seeds: Option<Seeds<'_>>,
    ) -> Result<Output> {
        let gpu = &self.gpu;
        gpu.check(input)?;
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
        let check = |x: &GpuTensor, expected: &[usize]| -> Result<()> {
            gpu.check(x)?;
            if x.shape() != expected {
                return Err(Error::InvalidShape(format!(
                    "neuron expected {expected:?}, got {:?}",
                    x.shape()
                )));
            }
            Ok(())
        };
        if let Some(state) = initial {
            check(state, &state_shape)?;
        }
        let mut output_shape = state_shape.clone();
        if trace {
            output_shape.insert(1, steps);
        }
        if let Some(dy) = &seeds {
            check(dy.spikes, spikes_shape)?;
            if let Some(ds) = dy.state {
                check(ds, &output_shape)?;
            }
        }
        let mut p = self.params;
        p[0] = steps as u32;
        p[1] = width as u32;
        p[4] = initial.is_some() as u32;
        p[5] = seeds.as_ref().is_some_and(|s| s.state.is_some()) as u32;
        p[6] = rate as u32;
        p[7] = (seeds.is_some() as u32) * 2 + trace as u32;
        let groups = p[1].div_ceil(128);
        let grid = [groups.min(65535), groups.div_ceil(65535)];
        let spikes = gpu.allocate(spikes_shape)?;
        let state = gpu.allocate(&output_shape)?;
        let tape = if seeds.is_some() {
            gpu.allocate(&[steps, width, p[2] as usize, self.names.len()])?
        } else {
            gpu.allocate(&[1])?
        };
        let uniform = gpu.init(&p, Usage::UNIFORM);
        let op = gpu.bind(
            self.pipeline(false)?,
            &uniform,
            &[
                &input.buffer,
                initial.map_or(&gpu.0.dummy, |x| &x.buffer),
                &spikes.buffer,
                &state.buffer,
                &tape.buffer,
            ],
            grid,
        )?;
        let mut grad = None;
        let backward = if let Some(dy) = seeds {
            let dx = gpu.allocate(input.shape())?;
            let ds = gpu.allocate(&state_shape)?;
            let reverse = gpu.bind(
                self.pipeline(true)?,
                &uniform,
                &[
                    &input.buffer,
                    &dy.spikes.buffer,
                    &dx.buffer,
                    &ds.buffer,
                    &tape.buffer,
                    dy.state.map_or(&gpu.0.dummy, |x| &x.buffer),
                ],
                grid,
            )?;
            grad = Some((dx, ds));
            Some(reverse)
        } else {
            None
        };
        gpu.record(|enc| {
            op.encode(enc);
            if let Some(backward) = backward {
                backward.encode(enc);
            }
            Ok(Output {
                spikes,
                state,
                grad,
            })
        })
    }
}

struct Output {
    spikes: GpuTensor,
    state: GpuTensor,
    grad: Option<(GpuTensor, GpuTensor)>,
}

impl Output {
    fn into_vjp(self) -> Result<StatefulVjp> {
        let (grad_input, grad_initial) =
            self.grad.ok_or_else(|| invalid("missing neuron seeds"))?;
        Ok(StatefulVjp {
            spikes: self.spikes,
            state: self.state,
            grad_input,
            grad_initial,
        })
    }
}
