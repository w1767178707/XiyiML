use super::spikes::finite;
use super::*;
use std::sync::OnceLock;
use xiyiml::{
    DType,
    snn::{Srm, SrmState},
};

/// Device-side sampled spike response with three independent trainable kernels.
#[derive(Clone, Debug)]
pub struct GpuSrm {
    gpu: Gpu,
    kernels: [GpuTensor; 3],
    params: [u32; 20],
    pipelines: Arc<[OnceLock<ComputePipeline>; 3]>,
}

/// Packed histories are newest first. Age is an integer even when inputs are FP32.
#[derive(Clone, Debug)]
pub struct GpuSrmState {
    data: GpuTensor,
    inputs: usize,
    spikes: usize,
    max_age: u32,
}

#[derive(Clone, Debug)]
pub struct GpuSrmGradState(GpuSrmState);

#[derive(Debug)]
pub struct SrmVjp {
    pub spikes: GpuTensor,
    pub state: GpuSrmState,
    pub grad_input: GpuTensor,
    pub grad_initial: GpuSrmGradState,
    pub grad_kernels: [GpuTensor; 3],
}

impl GpuSrmState {
    fn frame(&self) -> &[usize] {
        &self.data.shape[1..]
    }

    /// One readback for both histories, integer age and terminal voltage.
    pub fn to_cpu(&self) -> Result<SrmState> {
        let frame = self.frame();
        let len = frame.iter().product::<usize>();
        let x = self.inputs * len;
        let y = x + self.spikes * len;
        let shape = |n| {
            std::iter::once(n)
                .chain(frame.iter().copied())
                .collect::<Vec<_>>()
        };
        self.data.gpu.readback(
            self.data.buffer.size(),
            |enc, dst| {
                enc.copy_buffer_to_buffer(&self.data.buffer, 0, dst, 0, self.data.buffer.size());
            },
            |bytes| {
                let values = bytemuck::try_cast_slice::<u8, f32>(bytes).map_err(backend)?;
                Ok(SrmState {
                    inputs: Tensor::from_f32_values(values[..x].to_vec(), shape(self.inputs))?,
                    spikes: Tensor::from_f32_values(values[x..y].to_vec(), shape(self.spikes))?,
                    age: Tensor::from_i64(
                        values[y..y + len]
                            .iter()
                            .map(|v| v.to_bits() as i64)
                            .collect(),
                        frame.to_vec(),
                    )?,
                    voltage: Tensor::from_f32_values(values[y + len..].to_vec(), frame.to_vec())?,
                })
            },
        )
    }
}

impl GpuSrmGradState {
    /// Gradients for input history and feedback history. Age and previous voltage have no derivative.
    pub fn to_cpu(&self) -> Result<(Tensor, Tensor)> {
        let state = self.0.to_cpu()?;
        Ok((state.inputs, state.spikes))
    }
}

impl GpuSrm {
    pub fn from_cpu(gpu: &Gpu, cell: &Srm) -> Result<Self> {
        let k = cell.parameters();
        if k.iter()
            .any(|x| x.dtype() != DType::F32 || x.data().iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("GPU SRM requires finite F32 kernel tensors"));
        }
        let kernels = [gpu.upload(&k[0])?, gpu.upload(&k[1])?, gpu.upload(&k[2])?];
        let mut p = [0; 20];
        p[2] = kernels[0].shape[0] as u32;
        p[3] = kernels[0].shape[1] as u32;
        p[4] = kernels[1].numel() as u32;
        p[5] = kernels[2].numel() as u32;
        p[6] = u32::try_from(cell.absolute_refractory())
            .map_err(|_| invalid("GPU refractory period exceeds u32"))?;
        p[11] = cell.detach_reset() as u32;
        spikes::set_surrogate(&mut p, cell.surrogate())?;
        p[15] = finite(cell.resting())?.to_bits();
        p[16] = finite(cell.threshold())?.to_bits();
        Ok(Self {
            gpu: gpu.clone(),
            kernels,
            params: p,
            pipelines: Arc::new(Default::default()),
        })
    }

    pub fn kernels(&self) -> &[GpuTensor; 3] {
        &self.kernels
    }

    fn layout(&self, frame: &[usize]) -> Result<GpuSrmState> {
        let inputs = self.params[3] as usize - 1;
        let spikes = self.params[4].max(self.params[5]) as usize;
        let max_age = self.params[6].max(self.params[2] - 1);
        let shape = std::iter::once(inputs + spikes + 2)
            .chain(frame.iter().copied())
            .collect::<Vec<_>>();
        Ok(GpuSrmState {
            data: self.gpu.allocate(&shape)?,
            inputs,
            spikes,
            max_age,
        })
    }

    pub fn upload_state(&self, state: &SrmState) -> Result<GpuSrmState> {
        let frame = state.voltage.shape();
        let mut dst = self.layout(&frame)?;
        let shape = |n| {
            std::iter::once(n)
                .chain(frame.iter().copied())
                .collect::<Vec<_>>()
        };
        if state.inputs.shape() != shape(dst.inputs)
            || state.spikes.shape() != shape(dst.spikes)
            || state.age.shape() != frame
            || state.age.dtype() != DType::I64
            || [&state.voltage, &state.inputs, &state.spikes]
                .iter()
                .any(|x| x.dtype() != DType::F32 || x.data().iter().any(|v| !v.is_finite()))
            || state.spikes.data().iter().any(|&s| s != 0. && s != 1.)
        {
            return Err(invalid("invalid SRM initial state"));
        }
        let mut words = state.inputs.data_f32_bits()?;
        words.extend(state.spikes.data_f32_bits()?);
        for age in state.age.data_i64()? {
            if !(0..=i64::from(dst.max_age)).contains(&age) {
                return Err(invalid("invalid SRM age"));
            }
            words.push(age as u32);
        }
        words.extend(state.voltage.data_f32_bits()?);
        dst.data.buffer = self
            .gpu
            .init(&words, Usage::STORAGE | Usage::COPY_SRC)
            .into();
        Ok(dst)
    }

    /// Construct a seed for terminal history and/or terminal voltage, entirely on the device.
    pub fn state_seed(
        &self,
        state: &GpuSrmState,
        inputs: Option<&GpuTensor>,
        spikes: Option<&GpuTensor>,
        voltage: Option<&GpuTensor>,
    ) -> Result<GpuSrmGradState> {
        let frame = state.frame();
        let width = frame.iter().product::<usize>() as u64 * 4;
        let out = self.layout(frame)?;
        self.check(state, &out)?;
        self.gpu.record(|e| {
            for (offset, n, x) in [
                (0, Some(out.inputs), inputs),
                (out.inputs, Some(out.spikes), spikes),
                (out.inputs + out.spikes + 1, None, voltage),
            ] {
                if let Some(x) = x {
                    self.gpu.check(x)?;
                    if !n
                        .into_iter()
                        .chain(frame.iter().copied())
                        .eq(x.shape.iter().copied())
                    {
                        return Err(invalid("SRM state seed shape mismatch"));
                    }
                    e.copy_buffer_to_buffer(
                        &x.buffer,
                        0,
                        &out.data.buffer,
                        offset as u64 * width,
                        x.buffer.size(),
                    );
                }
            }
            Ok(GpuSrmGradState(out))
        })
    }

    fn check(&self, state: &GpuSrmState, out: &GpuSrmState) -> Result<()> {
        self.gpu.check(&state.data)?;
        if state.inputs != out.inputs
            || state.spikes != out.spikes
            || state.max_age != out.max_age
            || state.frame() != out.frame()
        {
            return Err(invalid("incompatible SRM history"));
        }
        Ok(())
    }

    fn pipeline(&self, stage: usize) -> Result<&ComputePipeline> {
        let cache = &self.pipelines[stage];
        if let Some(v) = cache.get() {
            return Ok(v);
        }
        let source = [
            concat!(
                include_str!("srm/params.wgsl"),
                "\n",
                include_str!("surrogate.wgsl"),
                "\n",
                include_str!("srm/forward.wgsl")
            ),
            concat!(
                include_str!("srm/params.wgsl"),
                "\n",
                include_str!("srm/reverse.wgsl")
            ),
            concat!(
                include_str!("srm/params.wgsl"),
                "\n",
                include_str!("srm/kernels.wgsl")
            ),
        ][stage];
        let device = &self.gpu.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SRM"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SRM"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(backend(error));
        }
        Ok(cache.get_or_init(|| pipeline))
    }

    pub fn multi_step_with_state(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
    ) -> Result<(GpuTensor, GpuSrmState)> {
        let (out, state, _, _) = self.scan(x, initial, false, false)?;
        Ok((out, state))
    }

    pub fn single_step_with_state(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
    ) -> Result<(GpuTensor, GpuSrmState)> {
        let shape = std::iter::once(1)
            .chain(x.shape.iter().copied())
            .collect::<Vec<_>>();
        let (s, end) = self.multi_step_with_state(&x.reshape(&shape)?, initial)?;
        Ok((s.reshape(x.shape())?, end))
    }

    pub fn spike_rate(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
    ) -> Result<(GpuTensor, GpuSrmState)> {
        let (out, state, _, _) = self.scan(x, initial, true, false)?;
        Ok((out, state))
    }

    fn scan(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
        rate: bool,
        track: bool,
    ) -> Result<(GpuTensor, GpuSrmState, Option<GpuTensor>, [u32; 20])> {
        let gpu = &self.gpu;
        gpu.check(x)?;
        if x.tokens.is_some() {
            return Err(invalid("SRM requires floating input"));
        }
        let (&steps, frame) = x
            .shape
            .split_first()
            .ok_or_else(|| invalid("SRM requires time-major input"))?;
        let state = self.layout(frame)?;
        if let Some(s) = initial {
            self.check(s, &state)?;
        }
        let width = (x.numel() / steps) as u32;
        let mut p = self.params;
        p[0] = steps as u32;
        p[1] = width;
        p[7] = initial.is_some() as u32;
        p[8] = rate as u32;
        p[17] = track as u32;
        let out = gpu.allocate(if rate && !track { frame } else { x.shape() })?;
        let trace = track.then(|| gpu.allocate(&[x.numel(), 2])).transpose()?;
        let aux = match &trace {
            Some(t) => t.clone(),
            None => gpu.allocate(&[2])?,
        };
        let [a, b, c] = &self.kernels;
        let pipeline = self.pipeline(0)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                pipeline,
                &p,
                &[
                    &x.buffer,
                    initial.map_or(&gpu.0.dummy, |s| &s.data.buffer),
                    &a.buffer,
                    &b.buffer,
                    &c.buffer,
                    &out.buffer,
                    &state.data.buffer,
                    &aux.buffer,
                ],
                grid(width.div_ceil(128)),
            )
        })?;
        Ok((out, state, trace, p))
    }

    pub fn spikes_vjp(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
        seed: &GpuTensor,
        terminal: Option<&GpuSrmGradState>,
    ) -> Result<SrmVjp> {
        self.reverse(x, initial, seed, terminal, false)
    }

    pub fn spike_rate_vjp(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
        seed: &GpuTensor,
        terminal: Option<&GpuSrmGradState>,
    ) -> Result<SrmVjp> {
        self.reverse(x, initial, seed, terminal, true)
    }

    fn reverse(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuSrmState>,
        seed: &GpuTensor,
        terminal: Option<&GpuSrmGradState>,
        rate: bool,
    ) -> Result<SrmVjp> {
        let gpu = &self.gpu;
        gpu.check(seed)?;
        if (if rate {
            x.shape.get(1..)
        } else {
            Some(x.shape())
        }) != Some(seed.shape())
        {
            return Err(invalid("SRM output gradient shape mismatch"));
        }
        gpu.segment(|| {
            let (spikes, state, trace, mut p) = self.scan(x, initial, rate, true)?;
            let events = trace.unwrap();
            if let Some(t) = terminal {
                self.check(&t.0, &state)?;
            }
            p[12] = terminal.is_some() as u32;
            let end = terminal.map_or(&gpu.0.dummy, |s| &s.0.data.buffer);
            let prior = initial.map_or(&gpu.0.dummy, |s| &s.data.buffer);
            let grad_input = gpu.allocate(x.shape())?;
            let grad_initial = GpuSrmGradState(self.layout(state.frame())?);
            let [a, b, c] = &self.kernels;
            let grad_kernels = [
                gpu.allocate(a.shape())?,
                gpu.allocate(b.shape())?,
                gpu.allocate(c.shape())?,
            ];
            let [da, db, dc] = &grad_kernels;
            let reverse = self.pipeline(1)?;
            let kernel = self.pipeline(2)?;
            gpu.record(|e| {
                gpu.dispatch(
                    e,
                    reverse,
                    &p,
                    &[
                        &a.buffer,
                        &b.buffer,
                        &c.buffer,
                        &seed.buffer,
                        end,
                        &events.buffer,
                        &grad_input.buffer,
                        &grad_initial.0.data.buffer,
                    ],
                    grid(p[1].div_ceil(128)),
                )?;
                gpu.dispatch(
                    e,
                    kernel,
                    &p,
                    &[
                        &x.buffer,
                        prior,
                        &spikes.buffer,
                        &events.buffer,
                        end,
                        &da.buffer,
                        &db.buffer,
                        &dc.buffer,
                    ],
                    grid((a.numel() + b.numel() + c.numel()) as u32),
                )
            })?;
            Ok(SrmVjp {
                spikes,
                state,
                grad_input,
                grad_initial,
                grad_kernels,
            })
        })
    }
}

fn grid(n: u32) -> [u32; 2] {
    [n.min(65535), n.div_ceil(65535)]
}
