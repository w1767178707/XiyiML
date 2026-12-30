//! Half-storage graph execution. We retain only 16-bit weights, activations
//! and gradients on device. A non-native node materializes F32 operands just
//! for that node and reuses the existing Vulkan operation and pullback.
use super::*;
use GpuTensor16 as V;
use packed16::Update16;
mod legacy;
mod spatial;
mod spike;
mod streams;
mod transform;
use spatial::Spatial;
pub use spike::{SpikeStream16, SpikeTape16, SpikeTapeGradients16};
use xiyiml::{
    DType,
    amp::{GradScaler, StepOutcome},
};

#[derive(Debug)]
pub struct GraphGradients16 {
    pub outputs: Vec<V>,
    pub inputs: Vec<Option<V>>,
    pub parameters: Vec<Option<V>>,
}

/// An independent low-precision snapshot of a dense or feed-forward graph.
/// There are no persistent F32 shadow weights. Small updates can round away.
#[derive(Debug)]
pub struct Accelerated16 {
    gpu: Gpu,
    dtype: DType,
    mode: packed16::ArithmeticMode,
    params: Vec<Tensor>,
    names: Vec<(String, usize)>,
    weights: Vec<V>,
    host_buffers: Vec<Tensor>,
    pub(crate) running: Vec<GpuTensor>,
    // Present only for multi-rank SyncBatchNorm. The legacy infallible
    // switch reports an unsupported training request at execution time.
    sync_training: Option<bool>,
    // Only an explicit v1 frame replay or its continuation can enable this.
    pub(crate) frame_v1: bool,
    streams: streams::Streams,
    steps: Vec<Node>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    states: Vec<usize>,
    state_count: usize,
}

#[derive(Debug)]
struct Tape16 {
    values: Vec<V>,
    fractional: std::collections::BTreeMap<usize, GpuFractionalPool16>,
    charges: std::collections::BTreeMap<usize, V>,
}

#[derive(Debug)]
struct Node {
    edges: Vec<usize>,
    params: std::ops::Range<usize>,
    action: Action,
}

#[derive(Debug)]
enum Action {
    Input(usize),
    Alias,
    Detach,
    Weight,
    Linear(bool),
    Spikes(Box<crate::spikes::NativeScan>),
    Spatial(Box<Spatial>),
    Pool(Box<pooling::PoolOp<'static>>),
    Fractional(pooling::FractionalSpec, usize),
    Map(packed16::Map16),
    Relu,
    Expression(Vec<(u32, f32, f32)>),
    Flatten(usize),
    Reshape(Vec<isize>),
    Reduce(isize, bool, bool),
    Normalize(isize, u32),
    Softmax2d,
    Bridge(Box<Bridge>),
}

#[derive(Debug)]
struct Bridge {
    route: Routing,
    layer: Option<FloatLayer>,
}

#[derive(Clone, Copy)]
struct History<'a> {
    host: &'a [Tensor],
    device: &'a [GpuTensor],
    frame_v1: bool,
}

// Store metadata only. Never retain the source's F32 parameters.
#[derive(Debug)]
enum FloatLayer {
    Pure(Box<Kernel<'static>>),
    FrameNorm(Box<batch_norm::BatchNorm>, std::ops::Range<usize>),
    Conv(
        nn::ConvNdConfig,
        Option<(Vec<isize>, nn::PaddingMode)>,
        bool,
    ),
    PRelu,
    Bilinear,
}

impl FloatLayer {
    fn new(layer: &Kernel<'_>, offset: usize) -> Result<Self> {
        let op = match layer {
            Kernel::BatchNorm(norm) if norm.framewise => {
                // Never capture device history here. A finite-checked step
                // writes a private candidate and a restore replaces buffers.
                let mut metadata = norm.clone();
                metadata.params.clear();
                metadata.running.clear();
                return Ok(Self::FrameNorm(
                    metadata,
                    offset..offset + norm.running.len(),
                ));
            }
            Kernel::Conv(c, relu) => {
                let cfg = spatial::config(&c.layer);
                return Ok(Self::Conv(cfg, c.padding.clone(), *relu));
            }
            Kernel::PRelu(_) => return Ok(Self::PRelu),
            Kernel::Bilinear(..) => return Ok(Self::Bilinear),
            Kernel::Glu(axis) => Kernel::Glu(*axis),
            Kernel::Resample(op) => Kernel::Resample(op.clone()),
            Kernel::Rearrange(op) => Kernel::Rearrange(op.clone()),
            Kernel::LocalNorm(op) => Kernel::LocalNorm(*op),
            _ => {
                return Err(invalid(
                    "unsupported layer in a packed graph, use F32 mixed_precision_step_as for this model",
                ));
            }
        };
        Ok(Self::Pure(Box::new(op)))
    }

    fn instantiate(&self, w: &[V], history: History<'_>) -> Result<Kernel<'static>> {
        let mut values = w.iter().map(V::to_f32);
        let mut take = || values.next().transpose();
        Ok(match self {
            Self::Pure(op) => (**op).clone(),
            Self::FrameNorm(metadata, slots) => {
                let mut norm = metadata.clone();
                // v1 trained with frame statistics but never committed them
                // to the checkpointed slots. Evaluation still reads the slots.
                if history.frame_v1 && norm.mode == 1 {
                    norm.mode = 0;
                }
                norm.params = w.iter().map(V::to_f32).collect::<Result<_>>()?;
                norm.running = slots
                    .clone()
                    .map(|i| (history.host[i].clone(), history.device[i].clone()))
                    .collect();
                Kernel::BatchNorm(norm)
            }
            Self::Conv(cfg, pad, relu) => Kernel::Conv(
                Box::new(configured_conv::Convolution {
                    layer: GpuConv2d::from_tensors(cfg, take()?.unwrap(), take()?)?,
                    padding: pad.clone(),
                }),
                *relu,
            ),
            Self::PRelu => Kernel::PRelu(take()?.unwrap()),
            Self::Bilinear => Kernel::Bilinear(take()?.unwrap(), take()?),
        })
    }
}

impl Bridge {
    fn new(step: &Step, layers: &[Kernel<'_>], count: usize, buffers: &[usize]) -> Result<Self> {
        // Remap the original sources to a local one-operation graph. Reuse
        // its VJP rules including broadcast reduction and repeated operands.
        let mut route = Routing::default();
        for i in 1..count {
            route.extra_inputs.push(i);
            route.steps.push(Step {
                a: 0,
                b: None,
                op: Op::Input(i),
            });
        }
        let mut layer = None;
        let op = match &step.op {
            Op::Layer(i) => {
                layer = Some(FloatLayer::new(&layers[*i], buffers[*i])?);
                route.reused.push(false);
                Op::Layer(0)
            }
            Op::Function(f) => Op::Function(f.clone()),
            Op::FusedMse => Op::FusedMse,
            Op::Select(_) => Op::Select(2),
            Op::GroupedReadout => Op::GroupedReadout,
            Op::AppendAttentionToken(zero) => Op::AppendAttentionToken(*zero),
            Op::Attention(_, opts, heads, None) => Op::Attention(2, *opts, *heads, None),
            Op::AttentionProbabilities(_, opts, None, tail) => {
                Op::AttentionProbabilities(2, *opts, None, *tail)
            }
            _ => return Err(invalid("unsupported packed graph operation")),
        };
        route.steps.push(Step {
            a: 0,
            b: step.b.map(|_| 1),
            op,
        });
        route.outputs.push(count);
        Ok(Self { route, layer })
    }

    fn is_matmul2d(&self, args: &[&V]) -> bool {
        matches!(
            self.route.steps.last().map(|step| &step.op),
            Some(Op::Function(F::Matmul))
        ) && args.iter().all(|x| x.shape().len() == 2)
    }

    fn kernel(&self, w: &[V], history: History<'_>) -> Result<Vec<Kernel<'static>>> {
        self.layer
            .iter()
            .map(|l| l.instantiate(w, history))
            .collect()
    }
    fn forward(
        &self,
        args: &[&V],
        w: &[V],
        history: History<'_>,
        half_reduce: bool,
        widened: Option<(&mut Vec<usize>, usize)>,
    ) -> Result<V> {
        if let Some(y) = self.transform(args[0], None) {
            return y;
        }
        if let Some(FloatLayer::Conv(cfg, Some((pad, mode)), relu)) = &self.layer {
            let padded = args[0].pad(pad, *mode)?;
            return Spatial::Conv(cfg.clone(), *relu).forward(&padded, w, &[], None, half_reduce);
        }
        if let Some((slots, slot)) = widened {
            slots.push(slot);
        }
        let inputs = args
            .iter()
            .map(|x| x.to_f32())
            .collect::<Result<Vec<_>>>()?;
        let y = Routing::eval_step(
            self.route.steps.last().unwrap(),
            &self.kernel(w, history)?,
            |i| &inputs[i],
        )?;
        y.pack16(args[0].dtype())
    }
    fn backward(
        &self,
        args: &[&V],
        out: &V,
        dy: &V,
        w: &[V],
        params: &[Tensor],
        history: History<'_>,
    ) -> Result<GraphGradients> {
        let mut values = args
            .iter()
            .map(|x| x.to_f32())
            .collect::<Result<Vec<_>>>()?;
        values.push(out.to_f32()?);
        let host: Vec<_> = self.layer.iter().map(|_| params.to_vec()).collect();
        self.route.backward(
            &mut self.kernel(w, history)?,
            &host,
            &values,
            &[dy.to_f32()?],
            None,
            true,
        )
    }
}

impl Gpu {
    /// Bind an explicit multi-input or multi-output graph in compact precision.
    pub fn accelerate_graph16(
        &self,
        graph: &ForwardGraph<'_>,
        dtype: DType,
    ) -> Result<Accelerated16> {
        packed16::format(dtype)?;
        self.accelerate_graph(graph)?.into_packed16(dtype)
    }

    /// Compile through the ordinary F32 graph binder and keep a 16-bit
    /// snapshot. Supply an F32 host module and F16 or BF16 as the device dtype.
    pub fn accelerate16<M: Module + 'static>(
        &self,
        model: &M,
        dtype: DType,
    ) -> Result<Accelerated16> {
        packed16::format(dtype)?;
        self.accelerate(model)?.into_packed16(dtype)
    }
}

impl Accelerated<'_> {
    /// Consume an existing model, packing its current device values.
    pub fn into_packed16(self, dtype: DType) -> Result<Accelerated16> {
        packed16::format(dtype)?;
        self.with_routing(|route, layers, params| {
            self.gpu.segment(|| {
                training::first_trainable(layers, params)?;
                let mut offsets = Vec::new();
                let mut weights = Vec::new();
                let mut running = Vec::new();
                let mut host_buffers = Vec::new();
                let mut buffers = Vec::new();
                for layer in layers {
                    let start = weights.len();
                    for param in layer.parameters() {
                        weights.push(param.pack16(dtype)?);
                    }
                    offsets.push(start..weights.len());
                    buffers.push(running.len());
                    let stats = match layer {
                        Kernel::BatchNorm(v) => &v.running,
                        Kernel::ChannelNorm(v) => &v.running,
                        _ => continue,
                    };
                    for (host, device) in stats {
                        host_buffers.push(host.clone());
                        running.push(device.clone());
                    }
                }
                let mut streams = streams::Streams::default();
                let mut steps = Vec::new();
                for (node, s) in route.steps.iter().enumerate() {
                    let mut range = 0..0;
                    let edges = std::iter::once(s.a)
                        .chain(s.b)
                        .chain(s.op.third())
                        .collect::<Vec<_>>();
                    let bridge = || {
                        Bridge::new(s, layers, edges.len(), &buffers)
                            .map(|b| Action::Bridge(Box::new(b)))
                            .map_err(|e| invalid(format!("packed graph node {node}: {e}")))
                    };
                    let action = match s.op {
                        Op::Input(i) => Action::Input(i),
                        Op::Pointwise(ref expr) => Action::Expression(expr.clone()),
                        Op::Gated(act, _) => Action::Map(packed16::Map16::Gate(act)),
                        Op::Function(F::Expand(ref shape)) => {
                            Action::Map(packed16::Map16::Expand(shape.clone()))
                        }
                        Op::Function(F::Softmax(axis)) => Action::Normalize(
                            isize::try_from(axis).map_err(|_| invalid("softmax axis overflow"))?,
                            0,
                        ),
                        Op::Function(F::LogSoftmax(axis)) => Action::Normalize(
                            isize::try_from(axis)
                                .map_err(|_| invalid("log softmax axis overflow"))?,
                            1,
                        ),
                        Op::Function(F::Softmin(axis)) => Action::Normalize(axis, 2),
                        Op::Function(F::Mean(axis, keep)) => Action::Reduce(axis, keep, true),
                        Op::Function(F::Sum(axis, keep)) => Action::Reduce(axis, keep, false),
                        Op::Function(F::Reshape(ref dims)) => Action::Reshape(dims.clone()),
                        Op::Function(ref f) => {
                            let binary = match f {
                                F::Add => Some(32),
                                F::Sub => Some(33),
                                F::Mul => Some(34),
                                F::Div => Some(35),
                                F::Minimum => Some(36),
                                F::Maximum => Some(37),
                                F::Atan2 => Some(61),
                                F::LogAddExp => Some(64),
                                F::LogAddExp2 => Some(65),
                                F::Hypot => Some(66),
                                _ => None,
                            };
                            if let Some(op) = binary {
                                Action::Map(packed16::Map16::Binary(op))
                            } else if let Some(op) = s.scalar(layers) {
                                Action::Expression(vec![op])
                            } else {
                                bridge()?
                            }
                        }
                        Op::Alias => Action::Alias,
                        Op::Detach => Action::Detach,
                        Op::Layer(i) => {
                            range = offsets[i].clone();
                            match &layers[i] {
                                Kernel::Parameter { .. } => Action::Weight,
                                Kernel::Spikes(cell, layout, rate) => {
                                    Action::Spikes(Box::new(crate::spikes::NativeScan::new(
                                        cell,
                                        dtype,
                                        Some(*layout),
                                        *rate,
                                    )?))
                                }
                                Kernel::Act(Activation::Relu) => Action::Relu,
                                Kernel::Act(act) => Action::Expression(vec![act.params()?]),
                                Kernel::Flatten(start) => Action::Flatten(*start),
                                Kernel::Softmax(axis, log) => {
                                    Action::Normalize(*axis, u32::from(*log))
                                }
                                Kernel::Softmin(axis) => Action::Normalize(*axis, 2),
                                Kernel::Softmax2d => Action::Softmax2d,
                                Kernel::Linear(_, _, relu) => Action::Linear(*relu),
                                Kernel::Identity => Action::Alias,
                                Kernel::Pool(k, s, pad, avg) => {
                                    let mut cfg = nn::PoolConfig::new(*k);
                                    cfg.stride = s.to_vec();
                                    cfg.padding = pad.to_vec();
                                    let op = if let Some(count) = avg {
                                        cfg.count_include_pad = *count;
                                        nn::PoolNd::avg(cfg)?
                                    } else {
                                        nn::PoolNd::max(cfg)?
                                    };
                                    Action::Pool(Box::new(pooling::PoolOp::standard(&op)?))
                                }
                                Kernel::Adaptive(shape, max) => Action::Pool(Box::new(
                                    pooling::PoolOp::adaptive_size(shape, *max)?,
                                )),
                                Kernel::PoolNd(op) => {
                                    if let Some((spec, stream, host)) = op.packed_fractional() {
                                        Action::Fractional(spec, streams.register(stream, host))
                                    } else {
                                        Action::Pool(Box::new(op.geometry()?))
                                    }
                                }
                                Kernel::Norm(shape, w, b, eps, rms) => {
                                    Action::Spatial(Box::new(Spatial::Norm {
                                        shape: shape.clone(),
                                        weight: w.is_some(),
                                        bias: b.is_some(),
                                        eps: *eps,
                                        rms: *rms,
                                    }))
                                }
                                Kernel::ChannelNorm(v) if v.running.is_empty() => {
                                    Action::Spatial(Box::new(Spatial::Channel {
                                        channels: v.channels,
                                        groups: v.groups,
                                        spatial_rank: v.spatial_rank,
                                        eps: v.eps,
                                    }))
                                }
                                Kernel::BatchNorm(v) if !v.framewise => {
                                    Action::Spatial(Box::new(Spatial::Tracked {
                                        batch: true,
                                        dimensions: v.dimensions,
                                        channels: v.channels,
                                        eps: v.eps,
                                        momentum: v.momentum,
                                        mode: v.mode,
                                        offset: buffers[i],
                                    }))
                                }
                                Kernel::ChannelNorm(v) => {
                                    Action::Spatial(Box::new(Spatial::Tracked {
                                        batch: false,
                                        dimensions: v.spatial_rank.expect("tracked instance norm"),
                                        channels: v.channels,
                                        eps: v.eps,
                                        momentum: v.momentum,
                                        mode: if v.frozen_stats() { 2 } else { 1 },
                                        offset: buffers[i],
                                    }))
                                }
                                Kernel::Conv(c, relu) if c.padding.is_none() => Action::Spatial(
                                    Box::new(Spatial::Conv(spatial::config(&c.layer), *relu)),
                                ),
                                _ => bridge()?,
                            }
                        }
                        _ => bridge()?,
                    };
                    steps.push(Node {
                        edges,
                        params: range,
                        action,
                    });
                }
                let inputs = std::iter::once(0)
                    .chain(route.extra_inputs.iter().copied())
                    .collect();
                let params: Vec<_> = params.iter().flatten().cloned().collect();
                let slots = params
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (t.id(), i))
                    .collect::<std::collections::HashMap<_, _>>();
                let mut names: Vec<_> = self
                    .source
                    .named_parameters()
                    .into_iter()
                    .filter_map(|(name, t)| slots.get(&t.id()).map(|&i| (name, i)))
                    .collect();
                names.sort_unstable();
                Ok(Accelerated16 {
                    gpu: self.gpu.clone(),
                    frame_v1: false,
                    dtype,
                    mode: Default::default(),
                    params,
                    names,
                    weights,
                    host_buffers,
                    running,
                    sync_training: layers
                        .iter()
                        .any(|layer| matches!(layer, Kernel::BatchNorm(bn) if !bn.local_training))
                        .then_some(false),
                    streams,
                    steps,
                    inputs,
                    outputs: route.outputs.clone(),
                    states: route.state_slots.clone(),
                    state_count: route.state_count,
                })
            })
        })
    }
}

fn accumulate(slot: &mut Option<V>, v: V) -> Result<()> {
    *slot = Some(match slot.take() {
        Some(prev) => prev.add(&v)?,
        None => v,
    });
    Ok(())
}

fn rows(x: &V) -> Result<V> {
    let k = *x
        .shape()
        .last()
        .ok_or_else(|| invalid("packed linear requires a feature axis"))?;
    x.reshape(&[x.numel() / k, k])
}

impl Node {
    fn args<'a>(&self, tape: &'a [V]) -> Vec<&'a V> {
        self.edges.iter().map(|&i| &tape[i]).collect()
    }
}
impl Accelerated16 {
    /// True when reproducing archived framewise BatchNorm training behavior.
    pub fn replays_frame_v1(&self) -> bool {
        self.frame_v1
    }

    pub(crate) fn trainable16(&self) -> impl Iterator<Item = bool> {
        self.params.iter().map(Tensor::requires_grad)
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn parameters(&self) -> &[V] {
        &self.weights
    }
    pub fn parameter_ids(&self) -> Vec<usize> {
        self.params.iter().map(Tensor::id).collect()
    }
    /// Persistent parameter buffers only. Does not include temporary storage or the host module.
    pub fn parameter_bytes(&self) -> u64 {
        self.weights.iter().map(V::storage_bytes).sum()
    }
    pub(crate) fn check_half_mode(&self, enabled: bool) -> Result<()> {
        if enabled && (self.dtype != DType::F16 || !self.gpu.supports_f16()) {
            return Err(invalid(
                "native F16 arithmetic requires F16 weights and Vulkan SHADER_F16",
            ));
        }
        Ok(())
    }

    /// Opt in to F16 accumulation in dense products and their pullbacks only.
    pub fn set_f16_accumulation(&mut self, enabled: bool) -> Result<()> {
        self.check_half_mode(enabled)?;
        self.mode.half_sum = enabled;
        Ok(())
    }
    /// Opt in to F16 axis sums, softmax-family and convolution reductions,
    /// and gradient sums for Linear biases, broadcast operands and affine norms.
    /// Long reductions, large partial sums, norm statistics and losses stay F32.
    /// Final outputs must still fit F16. Defaults to F32 accumulation.
    pub fn set_f16_reductions(&mut self, enabled: bool) -> Result<()> {
        self.check_half_mode(enabled)?;
        self.mode.half_reduce = enabled;
        Ok(())
    }

    // Historical frame replay keeps the original wide spatial and map reductions.
    fn half_extended_sums(&self) -> bool {
        self.mode.half_reduce && !self.frame_v1
    }

    /// Opt in to native F16 SGD arithmetic after F32 loss unscaling.
    /// Adam and the default SGD path continue to compute updates in F32.
    pub fn set_f16_sgd(&mut self, enabled: bool) -> Result<()> {
        self.check_half_mode(enabled)?;
        self.mode.half_sgd = enabled;
        Ok(())
    }

    /// Round Linear's matrix product before adding the bias, matching a
    /// separate matmul followed by addition. The default fused epilogue
    /// rounds only after bias addition. Neither mode changes the accumulator.
    pub fn set_round_before_bias(&mut self, enabled: bool) {
        self.mode.round_before_bias = enabled;
    }
    /// Validate a mode switch before changing any layer. Evaluation of a
    /// multi-rank SyncBatchNorm is local, but its training requires collectives.
    pub fn try_set_training(&mut self, training: bool) -> Result<()> {
        if training && self.sync_training.is_some() {
            return Err(Self::sync_training_error());
        }
        self.set_training(training);
        Ok(())
    }

    fn sync_training_error() -> Error {
        invalid("use GpuTensor::sync_batch_norm for multi-rank training outside a packed graph")
    }

    /// Switch stateful normalization between batch and stored statistics.
    /// Layers without running statistics always use the current input.
    /// An unsupported multi-rank training request fails on the next execution.
    /// Use [Self::try_set_training] to reject such a switch immediately.
    pub fn set_training(&mut self, training: bool) {
        if let Some(requested) = &mut self.sync_training {
            *requested = training;
            if training {
                return;
            }
        }
        for step in &mut self.steps {
            if let Action::Spatial(op) = &mut step.action {
                op.set_training(training);
            } else if let Action::Bridge(b) = &mut step.action
                && let Some(FloatLayer::FrameNorm(norm, _)) = &mut b.layer
                && norm.mode != 0
            {
                norm.mode = if training { 1 } else { 2 };
            }
        }
    }
    pub fn eval(&mut self) {
        self.set_training(false);
    }
    pub fn train(&mut self) {
        self.set_training(true);
    }
    /// Device bytes for running means, variances and exact batch counters.
    pub fn running_bytes(&self) -> u64 {
        self.running.iter().map(|v| v.buffer.size()).sum()
    }

    pub(crate) fn check_buffer16(&self, i: usize, t: &Tensor) -> Result<()> {
        if t.dtype() != DType::F32
            || t.shape() != self.running[i].shape()
            || !t.cpu_read(|v| v.iter().all(|x| x.is_finite()), |_| false)?
        {
            return Err(invalid("invalid compact normalization buffer"));
        }
        if self.host_buffers[i].dtype() == DType::I64 {
            if !t.data()[..4]
                .iter()
                .all(|x| (0.0..65536.0).contains(x) && x.fract() == 0.)
            {
                return Err(invalid("invalid compact batch count"));
            }
            batch_norm::decode_count(t)?;
        }
        Ok(())
    }

    pub fn sync_to_cpu(&self) -> Result<()> {
        for (p, w) in self.params.iter().zip(&self.weights) {
            if p.dtype() != DType::F32 || !p.is_leaf() || p.shape() != w.shape() {
                return Err(invalid("packed model host parameters changed"));
            }
        }
        let mut stats = if self.running.is_empty() {
            Vec::new()
        } else {
            self.gpu
                .download(&self.running.iter().collect::<Vec<_>>())?
        };
        for (i, (host, v)) in self.host_buffers.iter().zip(&mut stats).enumerate() {
            self.check_buffer16(i, v)?;
            if host.dtype() == DType::I64 {
                *v = batch_norm::decode_count(v)?;
            }
            if !host.is_leaf() || host.shape() != v.shape() || host.dtype() != v.dtype() {
                return Err(invalid("host normalization buffers changed"));
            }
        }
        for (p, w) in self.params.iter().zip(&self.weights) {
            p.assign_tensor(&w.to_cpu()?.to_dtype(DType::F32)?)?;
        }
        for (host, v) in self.host_buffers.iter().zip(stats) {
            host.assign_tensor(&v)?;
        }
        self.streams.sync(&self.gpu)
    }

    fn evaluate(
        &self,
        inputs: &[&V],
        running: &[GpuTensor],
        streams: &[Buffer],
        finite: Option<&GpuTensor>,
        retain: bool,
        mut scan: Option<&mut spike::Scan<'_>>,
    ) -> Result<Tape16> {
        if self.sync_training == Some(true) {
            return Err(Self::sync_training_error());
        }
        if inputs.len() != self.inputs.len() {
            return Err(invalid("packed graph input count mismatch"));
        }
        for x in inputs {
            x.check(&self.gpu, self.dtype)?;
        }
        let mut tape = Vec::with_capacity(self.steps.len() + 1);
        let mut fractional = std::collections::BTreeMap::new();
        let mut charges = std::collections::BTreeMap::new();
        tape.push(inputs[0].clone());
        for step in &self.steps {
            let args = step.args(&tape);
            let x = args[0];
            let w = &self.weights[step.params.clone()];
            let y = match &step.action {
                Action::Alias | Action::Detach => x.clone(),
                Action::Input(i) => inputs[*i].clone(),
                Action::Weight => w[0].clone(),
                Action::Linear(relu) => {
                    let a = rows(x)?;
                    let mut shape = x.shape().to_vec();
                    *shape.last_mut().unwrap() = w[0].shape()[0];
                    a.product(&w[0], [false, true], w.get(1), *relu, self.mode)?
                        .reshape(&shape)?
                }
                Action::Spikes(cell) => {
                    let cell = cell.for_frame_replay(self.frame_v1);
                    let (value, history) = if let Some(s) = &mut scan {
                        let initial = s.initial.get(s.next.len());
                        let (y, v, h) = cell.stateful().forward(x, initial, w.first(), retain)?;
                        s.next.push(v);
                        (y, h)
                    } else {
                        let (y, _, h) = cell.forward(x, None, w.first(), retain)?;
                        (y, h)
                    };
                    if retain {
                        charges.insert(tape.len() - 1, history);
                    }
                    value
                }
                Action::Relu => x.relu()?,
                Action::Spatial(op) => {
                    op.forward(x, w, running, finite, self.half_extended_sums())?
                }
                Action::Pool(op) => x.pool16(op, None)?,
                Action::Fractional(spec, slot) => {
                    let pass =
                        x.fractional16(*spec, pooling::FractionalSamples::Stream(&streams[*slot]))?;
                    let y = pass.output.clone();
                    fractional.insert(tape.len() - 1, pass);
                    y
                }
                Action::Expression(ops) => x.expression(ops, None)?,
                Action::Normalize(axis, op) => x.normalize(
                    layout::axis(*axis, x.shape().len())?,
                    *op,
                    None,
                    self.mode.half_reduce,
                )?,
                Action::Softmax2d => match x.shape().len() {
                    3 => x.normalize(0, 0, None, self.mode.half_reduce)?,
                    4 => x.normalize(1, 0, None, self.mode.half_reduce)?,
                    _ => return Err(invalid("Softmax2d requires CHW or NCHW")),
                },
                Action::Reduce(axis, keep, mean) => {
                    x.reduce_axis16(*axis, *keep, *mean, None, self.mode.half_reduce)?
                }
                Action::Reshape(dims) => x.reshape(&map::inferred_shape(x.numel(), dims)?)?,
                Action::Flatten(start) => {
                    if *start >= x.shape().len() {
                        return Err(invalid("packed flatten axis out of range"));
                    }
                    let mut shape = x.shape()[..*start].to_vec();
                    shape.push(x.shape()[*start..].iter().product());
                    x.reshape(&shape)?
                }
                Action::Map(op) => op.forward(&args)?,
                Action::Bridge(bridge) if bridge.is_matmul2d(&args) => {
                    x.product(args[1], [false, false], None, false, self.mode)?
                }
                Action::Bridge(bridge) => bridge.forward(
                    &args,
                    w,
                    History {
                        frame_v1: self.frame_v1,
                        host: &self.host_buffers,
                        device: running,
                    },
                    self.half_extended_sums(),
                    scan.as_mut().map(|s| (&mut s.widened, tape.len())),
                )?,
            };
            tape.push(y);
        }
        if self.state_count != 0 {
            let initial = &inputs[inputs.len() - self.state_count..];
            for frame in self.states.chunks_exact(self.state_count) {
                for (&index, x) in frame.iter().zip(initial) {
                    if tape[index].shape() != x.shape() {
                        return Err(invalid("packed graph state shape changed"));
                    }
                }
            }
        }
        Ok(Tape16 {
            values: tape,
            fractional,
            charges,
        })
    }

    fn output_tensors(&self, tape: &[V]) -> Vec<V> {
        self.outputs.iter().map(|&i| tape[i].clone()).collect()
    }

    pub fn forward_multi(&self, inputs: &[&V]) -> Result<Vec<V>> {
        self.gpu.segment(|| {
            Ok(self.output_tensors(
                &self
                    .evaluate(
                        inputs,
                        &self.running,
                        &self.streams.device,
                        None,
                        false,
                        None,
                    )?
                    .values,
            ))
        })
    }

    pub fn forward(&self, input: &V) -> Result<V> {
        if self.outputs.len() != 1 {
            return Err(invalid("use forward_multi for a multi-output packed graph"));
        }
        Ok(self.forward_multi(&[input])?.remove(0))
    }

    pub fn vjp(&self, inputs: &[&V], seeds: &[&V]) -> Result<GraphGradients16> {
        self.gpu.segment(|| {
            let tape = self.evaluate(
                inputs,
                &self.running,
                &self.streams.device,
                None,
                true,
                None,
            )?;
            self.backward(&tape, seeds, true, None)
        })
    }

    fn backward(
        &self,
        saved: &Tape16,
        seeds: &[&V],
        input_grads: bool,
        mut sweep: Option<spike::Sweep<'_>>,
    ) -> Result<GraphGradients16> {
        let tape = &saved.values;
        if seeds.len() != self.outputs.len() {
            return Err(invalid("expected one seed per packed output"));
        }
        let mut grads = vec![None; tape.len()];
        let mut params = vec![None; self.weights.len()];
        for (&i, &dy) in self.outputs.iter().zip(seeds) {
            dy.check(&self.gpu, self.dtype)?;
            if dy.shape() != tape[i].shape() {
                return Err(invalid("packed gradient shape mismatch"));
            }
            accumulate(&mut grads[i], dy.clone())?;
        }
        let mut active = vec![input_grads];
        for step in &self.steps {
            active.push(match step.action {
                Action::Input(_) => input_grads,
                Action::Detach => false,
                Action::Spikes(_) if sweep.is_some() => true,
                _ => {
                    self.params[step.params.clone()]
                        .iter()
                        .any(Tensor::requires_grad)
                        || (!matches!(step.action, Action::Weight)
                            && step.edges.iter().any(|&i| active[i]))
                }
            });
        }
        for (i, step) in self.steps.iter().enumerate().rev() {
            if matches!(step.action, Action::Input(_)) || !active[i + 1] {
                continue;
            }
            let state = if let (Action::Spikes(_), Some(s)) = (&step.action, &mut sweep) {
                Some(s.boundary(i + 1)?)
            } else {
                None
            };
            let dy = match grads[i + 1].take() {
                Some(seed) => seed,
                // A detached spike output can still carry a terminal voltage loss.
                None if state.as_ref().is_some_and(|(_, dv)| dv.is_some()) => {
                    V::allocate(&self.gpu, tape[i + 1].shape(), self.dtype)?
                }
                None => continue,
            };
            let args = step.args(tape);
            let x = args[0];
            let out = &tape[i + 1];
            let w = &self.weights[step.params.clone()];
            let host = &self.params[step.params.clone()];
            let dw = &mut params[step.params.clone()];
            let needs = |k: usize| active[step.edges[k]];
            let mut feed = |k: usize, v: V| accumulate(&mut grads[step.edges[k]], v);
            match &step.action {
                Action::Input(_) | Action::Detach => {}
                Action::Alias => feed(0, dy)?,
                Action::Pool(op) => feed(0, x.pool16(op, Some(&dy))?)?,
                Action::Fractional(..) => feed(0, saved.fractional[&i].backward(&dy)?)?,
                Action::Spatial(op) => {
                    let wanted = [
                        needs(0),
                        host.first().is_some_and(Tensor::requires_grad),
                        host.get(1).is_some_and(Tensor::requires_grad),
                    ];
                    let [dx, grad_w, grad_b] = op.backward(x, w, out, &dy, wanted, self)?;
                    if let Some(dx) = dx {
                        feed(0, dx)?;
                    }
                    for (slot, value) in dw.iter_mut().zip([grad_w, grad_b]) {
                        if let Some(g) = value {
                            accumulate(slot, g)?;
                        }
                    }
                }
                Action::Spikes(cell) => {
                    let cell = cell.for_frame_replay(self.frame_v1);
                    let history = saved
                        .charges
                        .get(&i)
                        .cloned()
                        .ok_or_else(|| invalid("missing FP16 spike history"))?;
                    let (dx, grad_w) = if let Some((initial, carry)) = state {
                        let (dx, prev, dw) = cell.stateful().backward(
                            x,
                            initial,
                            w.first(),
                            history,
                            &dy,
                            carry.as_ref(),
                        )?;
                        *carry = Some(prev);
                        (dx, dw)
                    } else {
                        let (dx, _, dw) = cell.backward(x, None, w.first(), history, &dy, None)?;
                        (dx, dw)
                    };
                    if needs(0) {
                        feed(0, dx)?;
                    }
                    if let Some(g) = grad_w
                        && host[0].requires_grad()
                    {
                        accumulate(&mut dw[0], g)?;
                    }
                }
                Action::Weight => accumulate(&mut dw[0], dy)?,
                Action::Relu => feed(0, x.relu_vjp(&dy)?)?,
                Action::Expression(ops) => feed(0, x.expression(ops, Some(&dy))?)?,
                Action::Normalize(axis, op) => feed(
                    0,
                    out.normalize(
                        layout::axis(*axis, x.shape().len())?,
                        *op,
                        Some(&dy),
                        self.mode.half_reduce,
                    )?,
                )?,
                Action::Softmax2d => feed(
                    0,
                    out.normalize(x.shape().len() - 3, 0, Some(&dy), self.mode.half_reduce)?,
                )?,
                Action::Reduce(axis, keep, mean) => {
                    feed(0, x.reduce_axis(*axis, *keep, *mean, Some(&dy))?)?
                }
                Action::Reshape(_) | Action::Flatten(_) => feed(0, dy.reshape(x.shape())?)?,
                Action::Linear(relu) => {
                    let grad = if *relu { out.relu_vjp(&dy)? } else { dy };
                    let g = rows(&grad)?;
                    if needs(0) {
                        feed(
                            0,
                            g.product(&w[0], [false, false], None, false, self.mode)?
                                .reshape(x.shape())?,
                        )?;
                    }
                    if host[0].requires_grad() {
                        accumulate(
                            &mut dw[0],
                            g.product(&rows(x)?, [true, false], None, false, self.mode)?,
                        )?;
                    }
                    if host.get(1).is_some_and(Tensor::requires_grad) {
                        accumulate(
                            &mut dw[1],
                            g.reduce_axis16(0, false, false, None, self.mode.half_reduce)?,
                        )?;
                    }
                }
                Action::Map(op) => {
                    op.backward(&args, &dy, self.half_extended_sums(), needs, feed)?
                }
                Action::Bridge(bridge) if bridge.is_matmul2d(&args) => {
                    if needs(0) {
                        feed(
                            0,
                            dy.product(args[1], [false, true], None, false, self.mode)?,
                        )?;
                    }
                    if needs(1) {
                        feed(1, x.product(&dy, [true, false], None, false, self.mode)?)?;
                    }
                }
                Action::Bridge(bridge) => {
                    if let Some(dx) = bridge.transform(x, Some((out, &dy))) {
                        feed(0, dx?)?;
                        continue;
                    }
                    if let Some(FloatLayer::Conv(cfg, Some((pad, mode)), relu)) = &bridge.layer {
                        let padded = x.pad(pad, *mode)?;
                        let wanted = [
                            needs(0),
                            host[0].requires_grad(),
                            host.get(1).is_some_and(Tensor::requires_grad),
                        ];
                        let [dx, gw, gb] = Spatial::Conv(cfg.clone(), *relu)
                            .backward(&padded, w, out, &dy, wanted, self)?;
                        if let Some(dx) = dx {
                            feed(0, x.pad_vjp(pad, *mode, &dx)?)?;
                        }
                        for (slot, g) in dw.iter_mut().zip([gw, gb]) {
                            if let Some(g) = g {
                                accumulate(slot, g)?;
                            }
                        }
                        continue;
                    }
                    let g = bridge.backward(
                        &args,
                        out,
                        &dy,
                        w,
                        host,
                        History {
                            frame_v1: self.frame_v1,
                            host: &self.host_buffers,
                            device: &self.running,
                        },
                    )?;
                    for (j, v) in g.inputs.iter().enumerate() {
                        if let Some(v) = v
                            && needs(j)
                        {
                            feed(j, v.pack16(self.dtype)?)?;
                        }
                    }
                    for (slot, v) in dw.iter_mut().zip(g.parameters) {
                        if let Some(v) = v {
                            accumulate(slot, v.pack16(self.dtype)?)?;
                        }
                    }
                }
            }
        }
        Ok(GraphGradients16 {
            parameters: params,
            inputs: self.inputs.iter().map(|&i| grads[i].clone()).collect(),
            outputs: self.output_tensors(tape),
        })
    }

    /// Optimize a scalar graph output. This objective has already been
    /// rounded to the model precision. Use step_with_loss for an F32 objective.
    pub fn step_objective(
        &mut self,
        inputs: &[&V],
        lr: f32,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.train_objective16(inputs, scaler, Update16::Sgd(lr, self.mode.half_sgd))
    }

    /// A packed SGD step using an existing F32 regression/classification objective.
    pub fn step(
        &mut self,
        input: &V,
        target: Target<'_>,
        lr: f32,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.train_target16(input, target, scaler, Update16::Sgd(lr, self.mode.half_sgd))
    }

    pub(crate) fn train_target16(
        &mut self,
        input: &V,
        target: Target<'_>,
        scaler: &mut GradScaler,
        update: Update16<'_>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.train16(&[input], scaler, update, |outputs, scale| {
            let [out] = outputs else {
                return Err(invalid("use step_with_loss for multiple packed outputs"));
            };
            let (loss, seed) = out.loss_seed(target, scale)?;
            Ok((loss, vec![seed]))
        })
    }

    /// The loss callback receives widened F32 outputs and returns an F32 scalar
    /// and unscaled seeds. Scaled gradients and candidate weights use 16-bit
    /// buffers. Nonfinite candidates skip the whole step, with one 4-byte read.
    pub fn step_with_loss(
        &mut self,
        inputs: &[&V],
        lr: f32,
        scaler: &mut GradScaler,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.train_custom16(inputs, scaler, Update16::Sgd(lr, self.mode.half_sgd), loss)
    }

    pub(crate) fn train_objective16(
        &mut self,
        inputs: &[&V],
        scaler: &mut GradScaler,
        update: Update16<'_>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.train_custom16(inputs, scaler, update, Accelerated::scalar_objective)
    }

    pub(crate) fn train_custom16(
        &mut self,
        inputs: &[&V],
        scaler: &mut GradScaler,
        update: Update16<'_>,
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        let dtype = self.dtype;
        let gpu = self.gpu.clone();
        self.train16(inputs, scaler, update, |outputs, scale| {
            let wide = outputs.iter().map(V::to_f32).collect::<Result<Vec<_>>>()?;
            let (value, seeds) = loss(&wide)?;
            let seeds = seeds
                .iter()
                .map(|g| {
                    gpu.check(g)?;
                    g.pack16_scaled(dtype, scale)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((value, seeds))
        })
    }

    fn train16(
        &mut self,
        inputs: &[&V],
        scaler: &mut GradScaler,
        update: Update16<'_>,
        loss: impl FnOnce(&[V], f32) -> Result<(GpuTensor, Vec<V>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        self.update16(scaler, update, |net, running, streams, flag, scale| {
            let tape = net.evaluate(inputs, running, streams, Some(flag), true, None)?;
            let (value, seeds) = loss(&net.output_tensors(&tape.values), scale)?;
            let grads = net.backward(&tape, &seeds.iter().collect::<Vec<_>>(), false, None)?;
            Ok((value, grads.parameters))
        })
    }

    /// Apply unscaled, already summed device gradients. Skips the entire SGD
    /// update if a candidate is nonfinite. No normalization or forward replay.
    pub fn apply_gradients(&mut self, gradients: &[Option<V>], lr: f32) -> Result<StepOutcome> {
        self.apply_gradients16(gradients, Update16::Sgd(lr, self.mode.half_sgd))
            .map(|(_, outcome)| outcome)
    }

    pub(crate) fn apply_gradients16(
        &mut self,
        gradients: &[Option<V>],
        update: Update16<'_>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        if self.sync_training == Some(true) {
            return Err(Self::sync_training_error());
        }
        if gradients.len() != self.weights.len()
            || gradients
                .iter()
                .zip(self.trainable16())
                .any(|(g, train)| g.is_some() && !train)
        {
            return Err(invalid(
                "packed gradients must match the model and skip frozen weights",
            ));
        }
        let mut scaler = GradScaler::new(xiyiml::amp::GradScalerConfig {
            enabled: false,
            ..Default::default()
        })?;
        // External VJPs do not necessarily have a scalar loss. A fresh zero
        // scalar leaves the existing finite check on gradients and weights.
        self.update16(&mut scaler, update, |net, _, _, _, _| {
            Ok((net.gpu.allocate(&[])?, gradients.to_vec()))
        })
    }

    fn update16(
        &mut self,
        scaler: &mut GradScaler,
        mut update: Update16<'_>,
        compute: impl FnOnce(
            &Self,
            &[GpuTensor],
            &[Buffer],
            &GpuTensor,
            f32,
        ) -> Result<(GpuTensor, Vec<Option<V>>)>,
    ) -> Result<(GpuTensor, StepOutcome)> {
        if let Update16::Sgd(lr, half) = update {
            if !lr.is_finite() || lr < 0. {
                return Err(invalid("invalid packed SGD learning rate"));
            }
            if half && (lr > 65504. || (lr > 0. && lr <= 2f32.powi(-25))) {
                return Err(invalid(
                    "learning rate outside the nonzero finite F16 range",
                ));
            }
        }
        let state = scaler.state_dict()?;
        let scale = scaler.get_scale() as f32;
        let (enc, (value, flag, next, running, streams)) = self.gpu.capture(|| {
            // Keep all running updates private until the same finite check
            // as the weights and Adam history has succeeded.
            let flag = self.gpu.allocate(&[])?;
            let mut running = Vec::with_capacity(self.running.len());
            let streams = self.gpu.record(|enc| {
                enc.clear_buffer(&flag.buffer);
                for old in &self.running {
                    let candidate = self.gpu.allocate(old.shape())?;
                    candidate.copy_from(enc, &old.buffer);
                    running.push(candidate);
                }
                Ok(self.streams.candidates(&self.gpu, enc))
            })?;
            let (value, gradients) = compute(self, &running, &streams, &flag, scale)?;
            self.gpu.check(&value)?;
            if value.tokens.is_some() || value.numel() != 1 {
                return Err(invalid("packed graph loss must be a floating scalar"));
            }
            if gradients.iter().all(Option::is_none) {
                return Err(invalid("no connected packed graph parameters"));
            }
            let mut next = self.weights.clone();
            for (i, (w, g)) in next.iter_mut().zip(gradients).enumerate() {
                if let Some(g) = g {
                    *w = update.candidate(i, w, &g, scale, &value, &flag)?;
                }
            }
            Ok((value, flag, next, running, streams))
        })?;
        let finite = self.gpu.finite_flag(enc, &flag)?;
        let status = amp::finish_scale(scaler, state, finite)?;
        if finite {
            self.weights = next;
            self.running = running;
            self.commit_streams16(streams);
        }
        Ok((value, status))
    }
}

impl Accelerated16 {
    /// Names and resident parameter slots, including aliases of tied weights.
    pub fn parameter_names(&self) -> &[(String, usize)] {
        &self.names
    }

    pub(crate) fn host_parameter16(&self, index: usize) -> &Tensor {
        &self.params[index]
    }

    pub(crate) fn mode16(&self) -> packed16::ArithmeticMode {
        self.mode
    }

    // The compiled plan stores only immutable operator descriptions, never
    // parameter values. Include routing and aliases, even for equal shapes.
    pub(crate) fn schema16(&self) -> String {
        format!(
            "{:?}",
            (
                &self.names,
                &self.steps,
                &self.inputs,
                &self.outputs,
                &self.states,
                self.state_count
            )
        )
    }

    pub(crate) fn restore16(
        &mut self,
        weights: Vec<V>,
        mode: packed16::ArithmeticMode,
    ) -> Result<()> {
        self.check_half_mode(mode.half_sum || mode.half_reduce || mode.half_sgd)?;
        self.mode = mode;
        self.weights = weights;
        Ok(())
    }
}
