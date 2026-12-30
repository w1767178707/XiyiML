//! Compile a portable scalar recurrence once per model binding. One GPU lane
//! owns one independent trajectory, including its reverse-time adjoints.
use super::*;
use crate::spikes::Capture;
use xiyiml::snn::flex::{FlexExpression, FlexProgram, PortableFlex};
mod cells;
pub(in crate::accelerate) mod directional;
pub(in crate::accelerate) mod double;
mod shader;
use crate::recurrent::RecurrentOps;

// Layout and derivative rules are shared. These are the only scan-specific
// tensor operations beyond the common recurrent tensor interface.
pub(in crate::accelerate) trait Lane: RecurrentOps {
    fn expand_seed(&self, shape: &[usize], axis: usize) -> Result<Self>;
    fn mean_time(&self, axis: usize) -> Result<Self>;
    fn fold(&self, shape: &[usize]) -> Result<Self>;
}

macro_rules! lane {
    ($ty:ty, $float:ty) => {
        impl Lane for $ty {
            fn expand_seed(&self, shape: &[usize], axis: usize) -> Result<Self> {
                self.unsqueeze(axis as isize)?
                    .broadcast_to(shape)?
                    .scale(1. / shape[axis] as $float)
            }
            fn mean_time(&self, axis: usize) -> Result<Self> {
                self.mean_dim(axis as isize, false)
            }
            fn fold(&self, shape: &[usize]) -> Result<Self> {
                self.fold_to(shape)
            }
        }
    };
}
lane!(GpuTensor, f32);
lane!(crate::GpuTensor64, f64);

// Only interior/trailing singleton axes require per-axis indexing. Ordinary
// scalar and contiguous suffix parameters keep their direct lane mapping.
fn strided_parameter(shape: &[usize]) -> bool {
    shape.iter().skip_while(|&&d| d == 1).any(|&d| d == 1)
}

#[derive(Debug, Clone)]
pub(in crate::accelerate) struct Recurrence<V = GpuTensor> {
    kernels: [wgpu::ComputePipeline; 2],
    program: Arc<FlexProgram>,
    directional: directional::SpikeDerivatives<V>,
    pub(in crate::accelerate) mode: StepMode,
    pub(in crate::accelerate) rate: bool,
    channel_axis: Option<isize>,
    clif_training: Option<bool>,
    inputs: usize,
    outputs: usize,
    pub(in crate::accelerate) states: usize,
    // Some entries are persistent buffers. None denotes a live parameter.
    statics: Vec<Option<V>>,
    pack: bool,
    // Each output must be frame-sized even if it depends solely on constants.
    result_shapes: Vec<Option<Vec<usize>>>,
}

pub(in crate::accelerate) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Registered>> {
    Ok(bind::<GpuTensor>(gpu, any)?.map(|(op, params)| Registered {
        op: Arc::new(op),
        params,
    }))
}

fn bind<V: Lane>(gpu: &Gpu, any: &dyn Any) -> Result<Option<(Recurrence<V>, Vec<V>)>> {
    let builtin = cells::lower(any)?;
    let channel_axis = builtin.as_ref().and_then(|v| v.3);
    let (cell, mode, rate) = if let Some((cell, mode, rate, _, _)) = &builtin {
        (cell, *mode, *rate)
    } else if let Some(l) = any.downcast_ref::<SpikingLayer<PortableFlex>>() {
        (l.cell(), l.step_mode(), l.is_rate())
    } else if let Some(c) = any.downcast_ref::<PortableFlex>() {
        (c, c.step_mode(), false)
    } else {
        return Ok(None);
    };
    let program = cell.program();
    let mut buffers = cell.named_buffers().into_iter().map(|(_, t)| t);
    let mut parameters = cell.parameters().into_iter();
    let mut params = Vec::new();
    let mut statics = Vec::new();
    let mut shapes = Vec::new();
    for &train in &program.trainable {
        let t = if train {
            parameters.next()
        } else {
            buffers.next()
        }
        .ok_or_else(|| invalid("FlexSn static tensor count mismatch"))?;
        shapes.push(t.shape());
        let value = V::upload(gpu, &t)?;
        statics.push(if train {
            params.push(value);
            None
        } else {
            Some(value)
        });
    }
    let mut op = Recurrence::compile(
        gpu,
        Arc::new(program.clone()),
        shapes,
        statics,
        mode.unwrap_or(StepMode::BatchFirst),
        rate,
        false,
    )?;
    op.channel_axis = channel_axis;
    op.clif_training = builtin.as_ref().and_then(|v| v.4);
    Ok(Some((op, params)))
}

impl<V: Lane> Recurrence<V> {
    pub(in crate::accelerate) fn compile(
        gpu: &Gpu,
        program: Arc<FlexProgram>,
        shapes: Vec<Vec<usize>>,
        statics: Vec<Option<V>>,
        mode: StepMode,
        rate: bool,
        dual: bool,
    ) -> Result<Self> {
        // Use one gradient binding for all parameters. If the remaining statics
        // still exceed the adapter limit, pack them with device-local copies.
        let limit = gpu.0.device.limits().max_storage_buffers_per_shader_stage as usize;
        let fixed = 3
            + usize::from(program.trainable.iter().any(|&x| x))
            + 3 * usize::from(!program.initial.is_empty());
        let pack = fixed + statics.len() > limit;
        if fixed + usize::from(!statics.is_empty()) > limit {
            return Err(invalid("GPU storage binding limit is too low for FlexSn"));
        }
        let source = shader::compile(
            &program,
            &shapes,
            mode == StepMode::TimeLast,
            pack,
            dual,
            V::DOUBLE,
        )?;
        let kernels = gpu
            .cached_program(
                &std::sync::OnceLock::new(),
                ["flex_forward", "flex_backward"],
                &[],
                &source,
            )?
            .clone();
        let width = if dual { 2 } else { 1 };
        Ok(Self {
            kernels,
            mode,
            rate,
            channel_axis: None,
            clif_training: None,
            inputs: width * program.inputs,
            outputs: width * program.outputs.len(),
            states: width * program.initial.len(),
            statics,
            pack,
            result_shapes: result_shapes(&program, shapes[..program.trainable.len()].to_vec())?,
            program,
            directional: Default::default(),
        })
    }
}

// None means a full frame. Track constant-only subexpressions so that direct
// outputs and replacement states cannot accidentally broadcast on GPU.
fn result_shapes(
    program: &FlexProgram,
    shapes: Vec<Vec<usize>>,
) -> Result<Vec<Option<Vec<usize>>>> {
    use FlexExpression::*;
    fn broadcast(a: &Option<Vec<usize>>, b: &Option<Vec<usize>>) -> Result<Option<Vec<usize>>> {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };
        let mut out = vec![1; a.len().max(b.len())];
        for src in [a, b] {
            for (dst, &v) in out.iter_mut().rev().zip(src.iter().rev()) {
                if *dst != 1 && v != 1 && *dst != v {
                    return Err(invalid("incompatible FlexSn static shapes"));
                }
                *dst = (*dst).max(v);
            }
        }
        Ok(Some(out))
    }
    let mut slots = vec![None; program.inputs + program.initial.len()];
    slots.extend(shapes.into_iter().map(Some));
    for &op in &program.ops {
        let shape = match op {
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Minimum(a, b) | Maximum(a, b) => {
                broadcast(&slots[a], &slots[b])?
            }
            WherePositive(mask, a, b) => {
                broadcast(&slots[mask], &broadcast(&slots[a], &slots[b])?)?
            }
            CustomSpike(a, b) => {
                if slots[a] != slots[b] {
                    return Err(invalid("custom spike primitive must preserve shape"));
                }
                slots[a].clone()
            }
            Scale(a, _)
            | DivideScalar(a, _)
            | MultiLevel(a, ..)
            | Offset(a, _)
            | Relu(a)
            | Tanh(a)
            | Sigmoid(a)
            | Exp(a)
            | Abs(a)
            | Ln(a)
            | Sqrt(a)
            | Atan(a)
            | Sin(a)
            | Cos(a)
            | Softplus(a)
            | Clamp(a, _, _)
            | Detach(a)
            | Spike(a, _) => slots[a].clone(),
        };
        slots.push(shape);
    }
    Ok(program
        .outputs
        .iter()
        .chain(&program.next)
        .map(|&i| slots[i].clone())
        .collect())
}

pub(in crate::accelerate) struct Scan<V = GpuTensor> {
    pub(in crate::accelerate) value: V,
    pub(in crate::accelerate) gradients: Vec<V>,
    pub(in crate::accelerate) state: Option<V>,
}

impl<V: Lane> Recurrence<V> {
    pub(in crate::accelerate) fn frame_bytes(&self, input: &V) -> u64 {
        input.buffer().size() / self.inputs as u64
    }

    pub(in crate::accelerate) fn run(
        &self,
        x: &V,
        params: &[V],
        dy: Option<&V>,
        initial: Option<&V>,
        terminal: Option<&V>,
        capture: Capture,
    ) -> Result<Scan<V>> {
        let gpu = x.gpu();
        let mut seq = x.shape().to_vec();
        let single = self.mode == StepMode::Single;
        if single {
            seq.insert(0, 1);
        }
        let last = self.mode == StepMode::TimeLast;
        if x.token_info().is_some()
            || seq.len() < 2 + usize::from(self.inputs > 1)
            || (self.inputs > 1 && seq.remove(seq.len() - 1 - usize::from(last)) != self.inputs)
        {
            return Err(invalid(
                "GPU FlexSn expects floating sequences with time, batch and optional final channels",
            ));
        }
        let axis = if last {
            seq.len() - 1
        } else {
            usize::from(self.mode == StepMode::BatchFirst)
        };
        let mut frame = seq.clone();
        let steps = frame.remove(axis);
        let width = frame.iter().product::<usize>();
        let stride = seq[axis + 1..].iter().product::<usize>();
        if self.outputs > 1 {
            seq.insert(seq.len() - usize::from(last), self.outputs);
        }
        let out_axis = if last { seq.len() - 1 } else { axis };
        if self.result_shapes.iter().flatten().any(|s| *s != frame) {
            return Err(invalid(
                "FlexSn outputs and states must preserve the frame shape",
            ));
        }
        if single {
            seq.remove(0);
        }
        let mut channel_stride = 1;
        let mut train = params.iter();
        let mut values = Vec::new();
        for s in &self.statics {
            let t = s
                .as_ref()
                .or_else(|| train.next())
                .ok_or_else(|| invalid("missing FlexSn parameter"))?;
            let shape = t.shape();
            if let Some(axis) = self.channel_axis
                && !shape.is_empty()
            {
                let axis = if axis < 0 {
                    axis + frame.len() as isize
                } else {
                    axis
                } as usize;
                if frame.get(axis) != Some(&t.numel()) {
                    return Err(invalid(
                        "activation-aware channel count differs from input frame",
                    ));
                }
                channel_stride = frame[axis + 1..].iter().product();
            } else if shape.len() > frame.len()
                || shape
                    .iter()
                    .rev()
                    .zip(frame.iter().rev())
                    .any(|(&w, &f)| w != 1 && w != f)
            {
                return Err(invalid(
                    "GPU FlexSn parameters must broadcast to a single input frame",
                ));
            }
            values.push(t);
        }

        let mut cfg = [0u32; 16];
        cfg[..4].copy_from_slice(&[
            steps as u32,
            width as u32,
            stride as u32,
            channel_stride as u32,
        ]);
        // WGSL aligns vec4 arrays to 16 bytes. Tail strides are independent
        // of the time axis, including for interleaved batch/time layouts.
        let mut tail = 1u32;
        for (out, &n) in cfg[8..].iter_mut().zip(frame.iter().rev()) {
            *out = tail;
            tail *= n as u32;
        }

        let backward = dy.is_some();
        let dst = V::allocate(gpu, if backward { x.shape() } else { &seq })?;
        let mut args: Vec<&wgpu::Buffer> = vec![x.buffer(), dst.buffer()];
        let packed;
        if self.pack {
            let length = values.iter().map(|v| v.numel()).sum::<usize>();
            packed = V::allocate(gpu, &[length])?;
            gpu.record(|enc| {
                let mut offset = 0;
                for t in values {
                    enc.copy_buffer_to_buffer(
                        t.buffer(),
                        0,
                        packed.buffer(),
                        offset,
                        t.buffer().size(),
                    );
                    offset += t.buffer().size();
                }
                Ok(())
            })?;
            args.push(packed.buffer());
        } else {
            for t in values {
                args.push(t.buffer());
            }
        }
        // One planar tensor per call site, [state, ..frame]. On the
        // reverse pass each lane reads its terminal seed before overwriting
        // the same location with the initial adjoint. Never mutate user seeds.
        let mut state = None;
        let mut flags = 0;
        if self.states > 0 {
            let mut shape = frame.clone();
            shape.insert(0, self.states);
            let retain_state = capture != Capture::None;
            for (seed, v) in [(false, initial), (true, terminal)] {
                if seed && capture == Capture::Trace {
                    shape.insert(0, steps);
                }
                let Some(v) = v else { continue };
                v.check(gpu)?;
                if v.token_info().is_some() || v.shape() != shape {
                    return Err(invalid(
                        "FlexSn needs [states, ..frame] for a boundary or [T, states, ..frame] for a trajectory",
                    ));
                }
            }
            flags = u32::from(initial.is_some())
                | (u32::from(retain_state) << 1)
                | (u32::from(terminal.is_some()) << 2)
                | (u32::from(capture == Capture::Trace) << 3);
            args.push(initial.unwrap_or(x).buffer());
            args.push(if retain_state {
                let v = state.insert(V::allocate(gpu, &shape)?);
                if let Some(seed) = terminal {
                    gpu.record(|enc| {
                        enc.copy_buffer_to_buffer(
                            seed.buffer(),
                            0,
                            v.buffer(),
                            0,
                            seed.buffer().size(),
                        );
                        Ok(())
                    })?;
                }
                v.buffer()
            } else {
                &gpu.0.dummy
            });
        }
        let mut partials = None;
        let history;
        let expanded;
        if let Some(dy) = dy {
            dy.check(gpu)?;
            let seed = if self.rate && !single {
                if dy.shape() != [&seq[..out_axis], &seq[out_axis + 1..]].concat() {
                    return Err(invalid("FlexSn rate gradient must match the readout"));
                }
                expanded = dy.expand_seed(&seq, out_axis)?;
                &expanded
            } else {
                dy
            };
            if seed.shape() != seq || seed.token_info().is_some() {
                return Err(invalid("FlexSn gradient shape or dtype mismatch"));
            }
            args.push(seed.buffer());
            if self.states > 0 {
                history = V::allocate(gpu, &[steps, width, self.states])?;
                args.push(history.buffer());
            }
            if !params.is_empty() {
                let partial = partials.insert(V::allocate(gpu, &[params.len(), width])?);
                args.push(partial.buffer());
            }
        }
        let groups = (width as u32).div_ceil(128);
        cfg[4] = flags | (u32::from(self.clif_training == Some(false)) << 4);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &self.kernels[usize::from(backward)],
                &cfg,
                &args,
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        let gradients = partials
            .into_iter()
            .flat_map(|g| {
                params
                    .iter()
                    .enumerate()
                    .map(move |(j, w)| (g.narrow(0, j, 1), w))
            })
            .map(|(g, w)| {
                let g = g?;
                if strided_parameter(w.shape()) {
                    return g.view(&frame)?.fold(w.shape());
                }
                let g = if channel_stride > 1 && w.numel() > 1 {
                    g.view(&[width / channel_stride, channel_stride])?
                        .sum_dim(1, false)?
                } else {
                    g
                };
                let width = g.numel();
                if width == w.numel() {
                    g.view(w.shape())
                } else {
                    g.view(&[width / w.numel(), w.numel()])?
                        .sum_dim(0, false)?
                        .view(w.shape())
                }
            })
            .collect::<Result<_>>()?;
        let y = if self.rate && !single && !backward {
            dst.mean_time(out_axis)?
        } else {
            dst
        };
        // The reverse scan reads a private copy of the seed from last to
        // first, then reuses its first frame for the initial state gradient.
        if backward
            && capture == Capture::Trace
            && let Some(trace) = &state
        {
            state = Some(trace.narrow(0, 0, 1)?.view(&trace.shape()[1..])?);
        }
        Ok(Scan {
            value: y,
            gradients,
            state,
        })
    }
}
impl GpuOperator for Recurrence {
    fn forward(&self, x: &GpuTensor, params: &[GpuTensor]) -> Result<GpuTensor> {
        Ok(self.run(x, params, None, None, None, Capture::None)?.value)
    }
    fn jvp(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        params: &[GpuTensor],
        dx: &GpuTensor,
        dw: &[GpuTensor],
    ) -> Result<GpuTensor> {
        let op = self.directional(params, dw, &x.gpu)?;
        Ok(op.apply([x, dx], None, None, None, Capture::None)?.value[1].clone())
    }
    fn hessian_vector_product(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        dy: &GpuTensor,
        params: &[GpuTensor],
        dx: &GpuTensor,
        dw: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let op = self.directional(params, dw, &x.gpu)?;
        let zero = x.gpu.allocate(dy.shape())?;
        let pass = op.apply([x, dx], None, Some([dy, &zero]), None, Capture::None)?;
        Ok((pass.value[1].clone(), pass.products))
    }
    fn backward(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        dy: &GpuTensor,
        params: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let scan = self.run(x, params, Some(dy), None, None, Capture::None)?;
        Ok((scan.value, scan.gradients))
    }
}

impl Registered {
    pub(in crate::accelerate) fn flex_mode(&mut self, training: bool) {
        if let Some(cell) = self.recurrence()
            && cell.clif_training == Some(!training)
        {
            let mut cell = cell.clone();
            cell.clif_training = Some(training);
            cell.directional = Default::default();
            self.op = Arc::new(cell);
        }
    }
}
