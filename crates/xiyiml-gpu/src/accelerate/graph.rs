use super::*;
mod fusion;
mod gradients;
mod memory;
pub use memory::{SpikeCalibration, SpikeNetworkPlan, SpikeTrainer};
mod monitor;
mod telemetry;
pub use telemetry::{GpuLayerSample, GpuMemory};
mod stream;
pub use monitor::{GpuMonitor, GpuRecord};
pub use stream::{SpikeStream, SpikeTape, SpikeTapeGradients};
mod packed;
pub use packed::{
    Accelerated16, GraphGradients16, SpikeStream16, SpikeTape16, SpikeTapeGradients16,
};
// These operations are linear in the data input. Their tangent uses
// the same routing and their adjoint is implemented by Step::layout_vjp.
// Keep the match exhaustive. Constant padding needs a zero-padded tangent.
macro_rules! linear_layout {
    () => {
        F::Reshape(_)
            | F::FlattenRange(..)
            | F::RestoreFrames
            | F::ReshapeAs
            | F::ExpectDim(..)
            | F::ExpectRank(_)
            | F::Unsqueeze(_)
            | F::Squeeze(_)
            | F::Expand(_)
            | F::Mean(..)
            | F::Sum(..)
            | F::Concat(_)
            | F::Narrow(..)
            | F::Select(..)
            | F::Permute(_)
            | F::Transpose(..)
            | F::Flip(_)
            | F::Repeat(_)
            | F::Tile(_)
            | F::Roll(..)
            | F::Rot90(..)
            | F::Diff(..)
            | F::RepeatInterleave(..)
            | F::SplitHeads(_)
            | F::MergeHeads
            | F::Tril(_)
            | F::Triu(_)
            | F::Sequence(..)
            | F::Diagonal(..)
            | F::AffineGrid(..)
            | F::Interpolate(_)
            | F::InterpolateAntialias(..)
            | F::Cumsum(_)
            | F::DiagEmbed(..)
    };
}
mod higher;
pub use higher::GraphDirection;
mod ottt;
pub use ottt::{GpuOttt, GpuOtttAdam};
mod snn;
pub use fusion::FusionReport;
pub use gradients::GraphGradients;
use nn::{ForwardGraph, GraphFunction as F, GraphOp};
use std::collections::{HashMap, HashSet};

pub(super) enum Mixed {
    Host(Tensor),
    Device(GpuTensor),
}

#[derive(Debug)]
enum Op {
    Input(usize),
    Detach,
    Layer(usize),
    Function(F),
    Select(usize),
    Attention(usize, nn::AttentionOptions, usize, Option<Box<GpuTensor>>),
    AttentionProbabilities(usize, nn::AttentionOptions, Option<Box<GpuTensor>>, u32),
    AppendAttentionToken(bool),
    GroupedReadout,
    Angles(Option<usize>),
    Coefficients(usize),
    Gated(Activation, Option<usize>),
    Pointwise(Vec<(u32, f32, f32)>),
    FusedMse,
    Alias,
}

impl Op {
    fn third(&self) -> Option<usize> {
        match self {
            Self::Select(i)
            | Self::Attention(i, ..)
            | Self::AttentionProbabilities(i, ..)
            | Self::Coefficients(i) => Some(*i),
            Self::Angles(i) | Self::Gated(_, i) => *i,
            _ => None,
        }
    }
}

#[derive(Debug)]
struct Step {
    a: usize,
    b: Option<usize>,
    op: Op,
}

#[derive(Debug, Default)]
pub(super) struct Routing {
    steps: Vec<Step>,
    outputs: Vec<usize>,
    extra_inputs: Vec<usize>,
    state_count: usize,
    state_slots: Vec<usize>,
    reused: Vec<bool>,
    spike_means: usize,
    resizes: Vec<(usize, usize, usize)>,
    products: Vec<(usize, bool)>,
}

// Layers are identified by concrete type and data address. Trait object
// vtables can differ between codegen units for the same borrowed module.
pub(crate) type LayerId = (std::any::TypeId, usize);
pub(crate) fn layer_id(layer: &dyn Any) -> LayerId {
    (layer.type_id(), std::ptr::from_ref(layer).addr())
}

enum Binding<'a> {
    Slot(usize),
    Graph(Box<ForwardGraph<'a>>, Vec<usize>),
}

// A frame suspends the current graph while a child graph is inlined. The
// outermost graph stays borrowed, while child graphs are owned by the stack.
struct Frame<'a> {
    graph: Option<Box<ForwardGraph<'a>>>,
    owner: Option<LayerId>,
    name: String,
    values: Vec<usize>,
    pending: Vec<Leaf<'a>>,
    next: usize,
}

#[derive(Default)]
struct Builder<'a> {
    graph: Routing,
    layers: Vec<Kernel<'a>>,
    parameters: Vec<Vec<Tensor>>,
    modules: HashMap<LayerId, usize>,
    weight_slots: HashMap<usize, usize>,
    fallback: Vec<String>,
    hybrid: bool,
    registry: Option<GpuRegistry>,
}

impl<'a> Builder<'a> {
    fn push(&mut self, a: usize, b: Option<usize>, op: Op) -> usize {
        self.graph.steps.push(Step { a, b, op });
        self.graph.steps.len()
    }

    fn inputs(
        &mut self,
        input: usize,
        program: &ForwardGraph<'a>,
        root: bool,
    ) -> Result<Vec<usize>> {
        let mut values = vec![input];
        if root {
            self.graph.state_count = program.sequence_layout().map_or(0, |(_, n)| n);
            for index in 1..program.input_count() {
                let slot = self.push(0, None, Op::Input(index));
                self.graph.extra_inputs.push(slot);
                values.push(slot);
            }
        } else if program.input_count() != 1 || program.output_indices().len() != 1 {
            return Err(invalid(
                "apply expects one input and output. Use call_module or call_graph for multiple ports",
            ));
        }
        // Keep the guard in the program, including nested and fused inference.
        // Otherwise a longer sequence could silently lose its trailing frames.
        if let Some((steps, states)) = program.sequence_layout() {
            for slot in &mut values[..program.input_count() - states] {
                *slot = self.push(
                    *slot,
                    None,
                    Op::Function(F::ExpectDim(0, steps, Some(steps))),
                );
            }
        }
        Ok(values)
    }

    fn root(&mut self, gpu: &Gpu, program: &ForwardGraph<'a>, name: &str) -> Result<usize> {
        let inputs = self.inputs(0, program, true)?;
        self.expand(gpu, program, name, inputs, true)
    }

    fn expand(
        &mut self,
        gpu: &Gpu,
        outer: &ForwardGraph<'a>,
        name: &str,
        values: Vec<usize>,
        root: bool,
    ) -> Result<usize> {
        let mut stack = vec![Frame {
            graph: None,
            owner: None,
            name: name.to_owned(),
            values,
            pending: Vec::new(),
            next: 0,
        }];
        let mut active = HashSet::new();
        loop {
            let frame = stack.last_mut().unwrap();
            if let Some(leaf) = frame.pending.pop() {
                let slot = frame.values.last_mut().unwrap();
                let id = layer_id(leaf.any);
                if active.contains(&id) {
                    return Err(invalid(format!(
                        "recursive GPU graph at {} ({})",
                        leaf.name,
                        leaf.module.module_type_name()
                    )));
                }
                match self.apply(gpu, *slot, &leaf, program_f32(&leaf)?)? {
                    Binding::Slot(i) => *slot = i,
                    Binding::Graph(graph, values) => {
                        active.insert(id);
                        stack.push(Frame {
                            graph: Some(graph),
                            owner: Some(id),
                            name: leaf.name,
                            values,
                            pending: Vec::new(),
                            next: 0,
                        });
                    }
                }
                continue;
            }
            let program = frame.graph.as_deref().unwrap_or(outer);
            let values = &mut frame.values;
            let Some((a, b, op)) = program.operations().get(frame.next) else {
                let outputs = program.output_indices();
                let first = values[*outputs
                    .first()
                    .ok_or_else(|| invalid("missing graph output"))?];
                if let Some(id) = frame.owner {
                    active.remove(&id);
                    stack.pop();
                    *stack.last_mut().unwrap().values.last_mut().unwrap() = first;
                    continue;
                }
                if root {
                    self.graph.outputs = outputs.iter().map(|&i| values[i]).collect();
                    self.graph.state_slots =
                        program.state_indices().iter().map(|&i| values[i]).collect();
                }
                return Ok(first);
            };
            frame.next += 1;
            let left = values[*a];
            let right = b.map(|v| values[v]);
            let result = match op {
                GraphOp::Layer(m, any) => {
                    let path = match program.layer_name(frame.next) {
                        Some(key) => format!("{}.{key}", frame.name),
                        None => format!("{}.{}", frame.name, frame.next),
                    };
                    leaves(*m, *any, &path, &mut frame.pending);
                    frame.pending.reverse();
                    left
                }
                GraphOp::Detach => self.push(left, None, Op::Detach),
                GraphOp::WherePositive { otherwise } => {
                    self.push(left, right, Op::Select(values[*otherwise]))
                }
                GraphOp::Function(f) => self.push(left, right, Op::Function(f.clone())),
                GraphOp::Mamba3Coefficients { trap } => {
                    self.push(left, right, Op::Coefficients(values[*trap]))
                }
                GraphOp::Mamba3Angles { prior } => {
                    self.push(left, right, Op::Angles(prior.map(|i| values[i])))
                }
                GraphOp::Attention { value, options } => self.push(
                    left,
                    right,
                    Op::Attention(values[*value], *options, 0, None),
                ),
                GraphOp::ConfiguredAttention {
                    value,
                    options,
                    mask,
                    dropout,
                    extras,
                } => {
                    let mut k = right.unwrap();
                    let mut v = values[*value];
                    let mut causal_tail = 0;
                    if let Some(layer) = extras {
                        let zero = layer.adds_zero_attention();
                        let pair = layer.bias_kv();
                        for (i, slot) in [&mut k, &mut v].into_iter().enumerate() {
                            let param = pair.map(|b| self.weight(gpu, b[i].clone())).transpose()?;
                            *slot = self.push(*slot, param, Op::AppendAttentionToken(zero));
                        }
                        if options.causal {
                            causal_tail = u32::from(zero) + u32::from(pair.is_some());
                        }
                    }
                    let mask = mask
                        .as_ref()
                        .map(|m| gpu.upload_attention_mask(m).map(Box::new))
                        .transpose()?;
                    if !dropout.is_active() && causal_tail == 0 {
                        self.push(left, Some(k), Op::Attention(v, *options, 0, mask))
                    } else {
                        let p = self.push(
                            left,
                            Some(k),
                            Op::AttentionProbabilities(v, *options, mask, causal_tail),
                        );
                        // Keep dropout as an ordinary stochastic node: repeated calls
                        // share a stream, but each call retains its own backward seed.
                        let dropped = if dropout.is_active() {
                            let leaf = Leaf {
                                name: format!("{}.{}.dropout", frame.name, frame.next),
                                module: *dropout,
                                any: *dropout,
                            };
                            let Binding::Slot(dropped) = self.apply(gpu, p, &leaf, None)? else {
                                return Err(invalid("expected a native dropout kernel"));
                            };
                            dropped
                        } else {
                            p
                        };
                        let readout = if options.enable_gqa {
                            Op::GroupedReadout
                        } else {
                            Op::Function(F::Matmul)
                        };
                        self.push(dropped, Some(v), readout)
                    }
                }
                GraphOp::MaskedAttention {
                    value,
                    options,
                    mask,
                } => {
                    let resident = gpu.upload_attention_mask(mask)?;
                    self.push(
                        left,
                        right,
                        Op::Attention(values[*value], *options, 0, Some(Box::new(resident))),
                    )
                }
            };
            values.push(result);
        }
    }

    // All uses of a shared raw tensor in the graph see the same slot. Its
    // adjoint is gathered at this one node before a single optimizer step.
    fn weight(&mut self, gpu: &Gpu, p: Tensor) -> Result<usize> {
        let id = p.id();
        if let Some(&slot) = self.weight_slots.get(&id) {
            return Ok(slot);
        }
        let i = self.layers.len();
        self.layers.push(Kernel::Parameter {
            value: gpu.upload(&p)?,
            snapshot: false,
        });
        self.parameters.push(vec![p]);
        self.graph.reused.push(false);
        let slot = self.push(0, None, Op::Layer(i));
        self.weight_slots.insert(id, slot);
        Ok(slot)
    }

    // Arithmetic dispatches write fresh buffers, so private weights can be
    // read directly. Snapshot direct outputs, views and opaque consumers,
    // whose result or gradient could alias an in-place optimizer update.
    fn protect_weights(&mut self) {
        if self.weight_slots.is_empty() {
            return;
        }
        let mut protect = |slot: usize| {
            if let Some(i) = slot.checked_sub(1)
                && let Op::Layer(k) = self.graph.steps[i].op
                && let Kernel::Parameter { snapshot, .. } = &mut self.layers[k]
            {
                *snapshot = true;
            }
        };
        for &slot in self.graph.outputs.iter().chain(&self.graph.state_slots) {
            protect(slot);
        }
        for step in &self.graph.steps {
            if matches!(
                step.op,
                Op::Function(F::Add | F::Sub | F::Mul | F::Div | F::Matmul)
            ) {
                continue;
            }
            protect(step.a);
            if let Some(b) = step.b {
                protect(b);
            }
            if let Some(c) = step.op.third() {
                protect(c);
            }
        }
    }

    fn expression(
        &mut self,
        gpu: &Gpu,
        input: usize,
        program: ForwardGraph<'a>,
        params: Vec<Tensor>,
    ) -> Result<Binding<'a>> {
        // Borrowed child layers own their own parameters. Materialize raw
        // handles only when referenced explicitly by the expression.
        let used = program.consumers();
        let mut values = vec![input];
        for (p, used) in params.into_iter().zip(used.into_iter().skip(1)) {
            values.push(if used != 0 {
                self.weight(gpu, p)?
            } else {
                input
            });
        }
        Ok(Binding::Graph(Box::new(program), values))
    }

    fn apply(
        &mut self,
        gpu: &Gpu,
        input: usize,
        leaf: &Leaf<'a>,
        program: Option<ForwardGraph<'a>>,
    ) -> Result<Binding<'a>> {
        if let Some(program) = program {
            let values = self.inputs(input, &program, false)?;
            return Ok(Binding::Graph(Box::new(program), values));
        }
        let id = layer_id(leaf.any);
        let previous = self.modules.get(&id).copied();
        if let Some(i) = previous
            && (!self.parameters[i].is_empty()
                || matches!(&self.layers[i],Kernel::BatchNorm(l) if !l.running.is_empty())
                || matches!(&self.layers[i],Kernel::TemporalNorm(l) if !l.running.is_empty())
                || matches!(&self.layers[i],Kernel::ChannelNorm(l) if !l.running.is_empty()))
            && !matches!(self.layers[i], Kernel::Cpu(_))
        {
            self.graph.reused[i] = true;
            return Ok(Binding::Slot(self.push(input, None, Op::Layer(i))));
        }
        // Shared fractional layers advance one stream but save winners per node.
        let lowered = match previous.map(|i| &self.layers[i]) {
            Some(Kernel::PoolNd(op)) if op.is_fractional() => Some(Kernel::PoolNd(op.clone())),
            Some(Kernel::Dropout(op)) => Some(Kernel::Dropout(op.clone())),
            Some(Kernel::Coding(c)) if c.stochastic() => Some(Kernel::Coding(c.clone())),
            Some(Kernel::RRelu(op)) => Some(Kernel::RRelu(op.clone())),
            _ => gpu.lower(leaf.any)?,
        };
        let layer = match lowered {
            Some(op) => op,
            None if let Some(registry) = &self.registry
                && let Some((program, params)) = registry.graph(leaf)? =>
            {
                return self.expression(gpu, input, program, params);
            }
            None if let Some(registry) = &self.registry
                && let Some(op) = registry.lower(gpu, leaf)? =>
            {
                Kernel::Registered(Box::new(op))
            }
            None if let Some(op) = snn::builtin(gpu, leaf)? => Kernel::Registered(Box::new(op)),
            None if self.hybrid => {
                self.fallback.push(format!(
                    "{} ({})",
                    leaf.name,
                    leaf.module.module_type_name()
                ));
                Kernel::Cpu(leaf.module)
            }
            None => {
                return Err(invalid(format!(
                    "unsupported GPU graph layer {} ({})",
                    leaf.name,
                    leaf.module.module_type_name()
                )));
            }
        };
        if matches!(layer, Kernel::Identity) {
            return Ok(Binding::Slot(input));
        }
        self.parameters.push(leaf.module.parameters());
        self.modules.insert(id, self.layers.len());
        self.graph.reused.push(false);
        self.layers.push(layer);
        Ok(Binding::Slot(self.push(
            input,
            None,
            Op::Layer(self.layers.len() - 1),
        )))
    }
}

pub(super) fn program_f32<'a>(leaf: &Leaf<'a>) -> Result<Option<ForwardGraph<'a>>> {
    if leaf
        .any
        .downcast_ref::<xiyiml::snn::layer::FrameBatchNorm2d>()
        .is_some_and(|bn| bn.is_dynamic())
        || leaf
            .any
            .is::<xiyiml::snn::layer::MultiStep<nn::BatchNorm2d>>()
    {
        return Ok(None);
    }
    program_for(leaf)
}

pub(crate) fn program_for<'a>(leaf: &Leaf<'a>) -> Result<Option<ForwardGraph<'a>>> {
    if let Some(block) = leaf.any.downcast_ref::<nn::SwiGlu>() {
        let mut g = ForwardGraph::new();
        let input = g.input();
        let gate = g.apply_named(input, "gate", &block.gate)?;
        let activated = g.apply(gate, &nn::Silu)?;
        let value = g.apply_named(input, "value", &block.value)?;
        let gated = g.mul(activated, value)?;
        g.apply_named(gated, "output", &block.output)?;
        return Ok(Some(g));
    }
    if let Some(residual) = leaf.any.downcast_ref::<nn::Residual<nn::Sequential>>() {
        let mut g = ForwardGraph::new();
        let input = g.input();
        let y = g.apply(input, &residual.branch)?;
        g.add(input, y)?;
        return Ok(Some(g));
    }
    if let Some(graph) = snn::program(leaf)? {
        return Ok(Some(graph));
    }
    leaf.module.forward_graph()
}

pub(super) fn compile<'a>(
    gpu: &Gpu,
    source: &'a dyn Module,
    list: Vec<Leaf<'a>>,
    programs: Vec<Option<ForwardGraph<'a>>>,
    hybrid: bool,
    registry: Option<GpuRegistry>,
) -> Result<Accelerated<'a>> {
    let mut builder = Builder {
        hybrid,
        registry,
        ..Default::default()
    };
    if list.len() == 1
        && std::ptr::addr_eq(source, list[0].module)
        && let Some(program) = &programs[0]
    {
        let output = builder.root(gpu, program, &list[0].name)?;
        return finish(gpu, source, builder, output);
    }
    let mut x = 0;
    for (leaf, program) in list.into_iter().zip(programs) {
        x = match builder.apply(gpu, x, &leaf, program)? {
            Binding::Slot(slot) => slot,
            Binding::Graph(g, values) => builder.expand(gpu, &g, &leaf.name, values, false)?,
        };
    }
    finish(gpu, source, builder, x)
}

impl Gpu {
    /// Compile an object-safe, possibly borrowing model from its forward graph.
    /// This entry point does not require the outer module to implement Any.
    pub fn accelerate_module<'a>(&self, model: &'a dyn Module) -> Result<Accelerated<'a>> {
        self.accelerate_module_with(model, &GpuRegistry::default())
    }

    /// Compile a borrowed module with custom leaf decompositions or callbacks.
    pub fn accelerate_module_with<'a>(
        &self,
        model: &'a dyn Module,
        registry: &GpuRegistry,
    ) -> Result<Accelerated<'a>> {
        model.validate_initialized()?;
        let graph = model
            .forward_graph()?
            .ok_or_else(|| invalid("a borrowed GPU module must implement forward_graph"))?;
        graph.validate_initialized()?;
        let mut builder = Builder {
            registry: Some(registry.clone()),
            ..Default::default()
        };
        let output = builder.root(self, &graph, model.module_type_name())?;
        finish(self, model, builder, output)
    }

    /// Accelerate a graph of borrowed layers directly, using graph names for checkpoints.
    pub fn accelerate_graph<'a>(&self, graph: &'a ForwardGraph<'_>) -> Result<Accelerated<'a>> {
        self.build_graph(graph, false, None)
    }

    /// Explicit mixed inference for borrowed graphs. Check cpu_layers before deployment.
    pub fn hybrid_graph<'a>(&self, graph: &'a ForwardGraph<'_>) -> Result<Accelerated<'a>> {
        self.build_graph(graph, true, None)
    }

    /// Compile a custom module or sequential model with a local operator registry.
    pub fn accelerate_with<'a, M: Module + 'static>(
        &self,
        model: &'a M,
        registry: &GpuRegistry,
    ) -> Result<Accelerated<'a>> {
        model.validate_initialized()?;
        let mut list = Vec::new();
        leaves(model, model, "", &mut list);
        let programs = list.iter().map(program_f32).collect::<Result<Vec<_>>>()?;
        compile(self, model, list, programs, false, Some(registry.clone()))
    }

    /// Compile a borrowed graph with a local operator registry.
    pub fn accelerate_graph_with<'a>(
        &self,
        graph: &'a ForwardGraph<'_>,
        registry: &GpuRegistry,
    ) -> Result<Accelerated<'a>> {
        self.build_graph(graph, false, Some(registry.clone()))
    }

    fn build_graph<'a>(
        &self,
        graph: &'a ForwardGraph<'_>,
        hybrid: bool,
        registry: Option<GpuRegistry>,
    ) -> Result<Accelerated<'a>> {
        graph.validate_initialized()?;
        let mut builder = Builder {
            hybrid,
            registry,
            ..Default::default()
        };
        let output = builder.root(self, graph, "graph")?;
        finish(self, graph, builder, output)
    }
}

fn finish<'a>(
    gpu: &Gpu,
    source: &'a dyn Module,
    mut builder: Builder<'a>,
    output: usize,
) -> Result<Accelerated<'a>> {
    if builder.graph.outputs.is_empty() {
        builder.graph.outputs.push(output);
    }
    builder.protect_weights();
    if builder.fallback.is_empty() {
        builder.graph.optimize(&mut builder.layers);
    }
    let mut ids = source
        .parameters()
        .into_iter()
        .map(|x| x.id())
        .collect::<Vec<_>>();
    let mut used = builder
        .parameters
        .iter()
        .flatten()
        .map(Tensor::id)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    used.sort_unstable();
    if !builder.weight_slots.is_empty()
        && used
            .windows(2)
            .any(|w| w[0] == w[1] && builder.weight_slots.contains_key(&w[0]))
    {
        return Err(invalid(
            "use a GPU parameter either as a graph handle or through its owning layer, not both",
        ));
    }
    ids.dedup();
    used.dedup();
    if ids != used {
        return Err(invalid(
            "forward graph parameters must match the model's registered parameters",
        ));
    }
    Ok(Accelerated {
        cache: Default::default(),
        mode_override: None,
        gpu: gpu.clone(),
        source,
        plan: Plan::Graph(builder.layers, builder.graph),
        params: builder.parameters,
        fallback: builder.fallback,
    })
}

impl Routing {
    // Fold only exclusive split / SDPA / merge runs. Shared views retain their public layout.
    fn pack_heads(&mut self, uses: &[usize]) {
        for i in 0..self.steps.len().saturating_sub(4) {
            if uses[i + 1..i + 5] != [1; 4] {
                continue;
            }
            let [q, k, v, att, out] = &mut self.steps[i..i + 5] else {
                unreachable!()
            };
            if let Op::Function(F::SplitHeads(h)) = q.op
                && matches!(k.op, Op::Function(F::SplitHeads(n)) if n==h)
                && matches!(v.op, Op::Function(F::SplitHeads(n)) if n==h)
                && let Op::Attention(value, _, ref mut packed, _) = att.op
                && (att.a, att.b, value) == (i + 1, Some(i + 2), i + 3)
                && matches!(out.op, Op::Function(F::MergeHeads))
                && out.a == i + 4
            {
                *packed = h;
                for s in [q, k, v, out] {
                    s.op = Op::Alias;
                }
            }
        }
    }

    fn eval_step<'a>(
        step: &Step,
        layers: &[Kernel<'_>],
        at: impl Fn(usize) -> &'a GpuTensor,
    ) -> Result<GpuTensor> {
        let x = at(step.a);
        let y = || at(step.b.unwrap());
        Ok(match &step.op {
            Op::Layer(i) => layers[*i].run(x)?,
            Op::Alias | Op::Detach => x.clone(),
            Op::Input(_) => return Err(invalid("use forward_multi for multi-input graphs")),
            Op::Select(i) => x.where_positive(y(), at(*i))?,
            Op::Pointwise(ops) => x.pointwise(ops, None)?,
            Op::FusedMse if x.shape() == y().shape() => {
                x.regression_loss(y(), nn::RegressionLoss::Mse)?
            }
            Op::FusedMse => x
                .sub(y())?
                .square()?
                .reshape_infer(&[-1])?
                .mean_dim(0, false)?,
            Op::Gated(act, skip) => x.gated_mul(*act, y(), skip.map(&at))?,
            Op::Attention(v, o, h, mask) => {
                attention::Heads::new(x, y(), at(*v), *h)?.forward(*o, mask.as_deref())?
            }
            Op::AppendAttentionToken(zero) => x.append_attention_token(step.b.map(&at), *zero)?,
            Op::AttentionProbabilities(v, o, mask, tail) => {
                x.gpu
                    .attention_probabilities([x, y(), at(*v)], None, mask.as_deref(), *o, *tail)?
                    .0
            }
            Op::GroupedReadout => {
                let groups = x.head_groups(y(), true);
                x.group_heads(groups, false)?
                    .matmul(&y().group_heads(groups, true)?)?
                    .ungroup_heads(groups)?
            }
            Op::Angles(prior) => x.mamba3_angles(y(), prior.map(&at))?,
            Op::Coefficients(trap) => x.mamba3_coefficients(y(), at(*trap))?,
            Op::Function(f) => match f {
                F::Flow(flow) => x.flow(y(), flow)?,
                F::HeavyTail => x.heavy_tail_activation()?,
                F::Mamba3Rotary(mimo) => x.mamba3_rotary(y(), *mimo)?,
                F::SplitHeads(h) => x.split_heads(*h)?,
                F::MergeHeads => x.merge_heads()?,
                F::Permute(axes) => x.permute(axes)?,
                F::Expand(shape) => x.broadcast_to(shape)?,
                F::Flip(ds) => x.flip(ds)?,
                F::Roll(s, d) => x.roll(s, d)?,
                F::Rot90(k, d) => x.rot90(*k, *d)?,
                F::Repeat(r) => x.repeat(r)?,
                F::Tile(d) => x.tile(d)?,
                F::RepeatInterleave(n, d) => x.repeat_interleave(*n, *d)?,
                F::Diff(n, d) => x.diff(*n, *d)?,
                F::Select(d, i) => x.select(*d, *i)?,
                F::Unsqueeze(d) => x.unsqueeze(*d)?,
                F::Squeeze(d) => x.squeeze(*d)?,
                F::Narrow(d, start, len) => x.narrow(*d, *start, *len)?,
                F::Square => x.square()?,
                F::Regression(loss) => x.regression_loss(y(), *loss)?,
                F::Exp => x.exp()?,
                F::Log => x.log()?,
                F::Sqrt => x.sqrt()?,
                F::Rsqrt => x.rsqrt()?,
                F::Sin => x.sin()?,
                F::Cos => x.cos()?,
                F::Abs => x.abs()?,
                F::Reciprocal => x.reciprocal()?,
                F::Floor => x.floor()?,
                F::Ceil => x.ceil()?,
                F::Round => x.round()?,
                F::Sign => x.sign()?,
                F::Trunc => x.trunc()?,
                F::Frac => x.frac()?,
                F::Neg => x.neg()?,
                F::Exp2 => x.exp2()?,
                F::Log2 => x.log2()?,
                F::Log10 => x.log10()?,
                F::Log1p => x.log1p()?,
                F::Expm1 => x.expm1()?,
                F::Tan => x.tan()?,
                F::Atan => x.atan()?,
                F::Sinh => x.sinh()?,
                F::Cosh => x.cosh()?,
                F::Erf => x.erf()?,
                F::Asin => x.asin()?,
                F::Acos => x.acos()?,
                F::Asinh => x.asinh()?,
                F::Acosh => x.acosh()?,
                F::Atanh => x.atanh()?,
                F::Minimum => x.minimum(y())?,
                F::Maximum => x.maximum(y())?,
                F::Atan2 => x.atan2(y())?,
                F::LogAddExp => x.logaddexp(y())?,
                F::LogAddExp2 => x.logaddexp2(y())?,
                F::Hypot => x.hypot(y())?,
                F::Powf(p) => x.powf(map::exponent(*p)?)?,
                F::Amax(dim, keep) => x.max_dim(*dim, *keep)?,
                F::Amin(dim, keep) => x.min_dim(*dim, *keep)?,
                F::Var(dim, correction, keep) => x.var_dim(*dim, *correction, *keep)?,
                F::Std(dim, correction, keep) => x.std_dim(*dim, *correction, *keep)?,
                F::LogSumExp(dim, keep) => x.logsumexp(*dim, *keep)?,
                F::Softmax(axis) => x.softmax(*axis)?,
                F::LogSoftmax(axis) => x.log_softmax(*axis)?,
                F::Softmin(dim) => x.softmin(*dim)?,
                F::Glu(dim) => x.glu(*dim)?,
                F::GridSample(mode, padding, align) => {
                    x.grid_sample(y(), *mode, *padding, *align)?
                }
                F::AffineGrid(size, align) => x.affine_grid(size, *align)?,
                F::Pad(padding, mode) => x.pad(padding, *mode)?,
                F::Interpolate(l) => x.interpolate(&l.output_size, l.mode, l.align_corners)?,
                F::InterpolateAntialias(size, mode, align) => {
                    x.interpolate_antialias(*size, *mode, *align)?
                }
                F::Tanhshrink => x.tanhshrink()?,
                F::Cumsum(dim) => x.cumsum(*dim)?,
                F::Cumprod(d) => x.cumprod(*d)?,
                F::LogCumSumExp(d) => x.logcumsumexp(*d)?,
                F::MaxFirst(0 | -1, _) | F::MinFirst(0 | -1, _) if x.shape.is_empty() => x.clone(),
                F::MaxFirst(d, keep) => x.max_dim(*d, *keep)?,
                F::MinFirst(d, keep) => x.min_dim(*d, *keep)?,
                F::ExpectDim(axis, lower, upper) => {
                    if !x
                        .shape()
                        .get(*axis)
                        .is_some_and(|&n| n >= *lower && upper.is_none_or(|u| n <= u))
                    {
                        return Err(Error::InvalidShape(format!(
                            "invalid axis {axis} size in {:?}",
                            x.shape()
                        )));
                    }
                    x.clone()
                }
                F::ReshapeAs => x.reshape(y().shape())?,
                F::Sequence(rank, steps) => {
                    if x.shape().len() == *rank {
                        let mut shape = x.shape().to_vec();
                        shape.insert(1, *steps);
                        x.unsqueeze(1)?.broadcast_to(&shape)?
                    } else if x.shape().len() == *rank + 1 {
                        x.clone()
                    } else {
                        return Err(invalid("expected a frame or batch-first sequence"));
                    }
                }
                F::RestoreFrames => {
                    let ([frames, tail @ ..], [batch, time, ..]) = (x.shape(), y().shape()) else {
                        return Err(invalid("expected [B*T, ...] and [B,T,...]"));
                    };
                    if batch.checked_mul(*time) != Some(*frames) {
                        return Err(invalid("frame count mismatch"));
                    }
                    let mut shape = vec![*batch, *time];
                    shape.extend_from_slice(tail);
                    x.reshape(&shape)?
                }
                F::ExpectRank(rank) => {
                    if x.shape.len() != *rank {
                        return Err(Error::InvalidShape(format!(
                            "expected rank {rank}, got {}",
                            x.shape.len()
                        )));
                    }
                    x.clone()
                }
                F::FlattenRange(a, b) => x.flatten_range(*a, *b)?,
                F::Tril(k) => x.tril(*k)?,
                F::Triu(k) => x.triu(*k)?,
                F::Diagonal(k, a, b) => x.diagonal(*k, *a, *b)?,
                F::DiagEmbed(k, a, b) => x.diag_embed(*k, *a, *b)?,
                F::Clamp(min, max) => x.clamp_bounds(*min as f32, *max as f32)?,
                F::Add => x.add(y())?,
                F::Sub => x.sub(y())?,
                F::Mul => x.mul(y())?,
                F::Div => x.div(y())?,
                F::Matmul => x.matmul(y())?,
                F::Concat(d) => x.concat(y(), *d)?,
                F::Affine(s, b) => x.affine(*s as f32, *b as f32)?,
                F::Reshape(dims) => x.reshape_infer(dims)?,
                F::Transpose(a, b) => x.transpose(*a, *b)?,
                F::Sum(d, k) => x.sum_dim(*d, *k)?,
                F::Mean(d, k) => x.mean_dim(*d, *k)?,
            },
        })
    }

    pub(super) fn mixed(&self, layers: &[Kernel<'_>], gpu: &Gpu, input: Mixed) -> Result<Mixed> {
        self.require_single()?;
        let mut cpu = vec![None; self.steps.len() + 1];
        let mut device = vec![None; self.steps.len() + 1];
        match input {
            Mixed::Host(x) => cpu[0] = Some(x),
            Mixed::Device(x) => device[0] = Some(x),
        }
        let host_module = |s: &Step| match s.op {
            Op::Layer(i) => match &layers[i] {
                Kernel::Cpu(m) => Some(*m),
                _ => None,
            },
            _ => None,
        };
        let mut start = 0;
        while start < self.steps.len() {
            let host = host_module(&self.steps[start]).is_some();
            let count = self.steps[start..]
                .iter()
                .take_while(|s| host_module(s).is_some() == host)
                .count();
            let steps = &self.steps[start..start + count];
            if host {
                let mut indices = steps
                    .iter()
                    .map(|s| s.a)
                    .filter(|&i| i <= start && cpu[i].is_none())
                    .collect::<Vec<_>>();
                indices.sort_unstable();
                indices.dedup();
                let sources = indices
                    .iter()
                    .map(|&i| device[i].as_ref().unwrap())
                    .collect::<Vec<_>>();
                for (i, x) in indices.into_iter().zip(gpu.download(&sources)?) {
                    cpu[i] = Some(x);
                }
                for (j, s) in steps.iter().enumerate() {
                    let m = host_module(s).unwrap();
                    cpu[start + j + 1] = Some(no_grad(|| m.forward(cpu[s.a].as_ref().unwrap()))?);
                }
            } else {
                gpu.segment(|| {
                    for (j, s) in steps.iter().enumerate() {
                        let v=s.op.third();
                        for i in [Some(s.a), s.b, v].into_iter().flatten() {
                            if device[i].is_none() {
                                let host = cpu[i].as_ref().unwrap();
                                device[i] = Some(if matches!(s.op, Op::Layer(j) if matches!(layers[j], Kernel::Embedding(_))) {gpu.tokens(host)?} else {gpu.upload(host)?});
                            }
                        }
                        device[start + j + 1] =
                            Some(Self::eval_step(s, layers, |i| device[i].as_ref().unwrap())?);
                    }
                    Ok(())
                })?;
            }
            start += count;
        }
        Ok(match cpu[self.outputs[0]].take() {
            Some(x) => Mixed::Host(x),
            None => Mixed::Device(device[self.outputs[0]].take().unwrap()),
        })
    }
    fn require_single(&self) -> Result<()> {
        if self.outputs.len() != 1 || !self.extra_inputs.is_empty() {
            return Err(invalid(
                "graph requires forward_multi, vjp or step_with_loss",
            ));
        }
        Ok(())
    }

    fn evaluate(&self, layers: &[Kernel<'_>], inputs: &[&GpuTensor]) -> Result<Vec<GpuTensor>> {
        self.evaluate_layers(layers, inputs, |op, x| op.run(x))
    }

    fn evaluate_layers(
        &self,
        layers: &[Kernel<'_>],
        inputs: &[&GpuTensor],
        apply: impl FnMut(&Kernel<'_>, &GpuTensor) -> Result<GpuTensor>,
    ) -> Result<Vec<GpuTensor>> {
        self.evaluate_traced(layers, inputs, apply, |_| Ok(()))
    }

    fn evaluate_traced(
        &self,
        layers: &[Kernel<'_>],
        inputs: &[&GpuTensor],
        mut apply: impl FnMut(&Kernel<'_>, &GpuTensor) -> Result<GpuTensor>,
        mut begin: impl FnMut(usize) -> Result<()>,
    ) -> Result<Vec<GpuTensor>> {
        if inputs.len() != self.extra_inputs.len() + 1 {
            return Err(invalid("graph input count mismatch"));
        }
        let mut values = Vec::with_capacity(self.steps.len() + 1);
        values.push(inputs[0].clone());
        for step in &self.steps {
            begin(values.len())?;
            values.push(match step.op {
                Op::Input(i) => inputs[i].clone(),
                Op::Layer(i) => apply(&layers[i], &values[step.a])?,
                _ => Self::eval_step(step, layers, |i| &values[i])?,
            });
        }
        self.check_states(inputs, |i| &values[i])?;
        Ok(values)
    }

    fn check_states<'a>(
        &self,
        inputs: &[&GpuTensor],
        at: impl Fn(usize) -> &'a GpuTensor,
    ) -> Result<()> {
        if self.state_count != 0 {
            let initial = &inputs[inputs.len() - self.state_count..];
            for frame in self.state_slots.chunks_exact(self.state_count) {
                for (&slot, state) in frame.iter().zip(initial) {
                    if at(slot).shape() != state.shape()
                        || at(slot).tokens.is_some() != state.tokens.is_some()
                    {
                        return Err(invalid(
                            "recurrent state changed shape or type during unroll",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn replayable_inference(&self) -> bool {
        self.extra_inputs.is_empty()
            && self.state_count == 0
            && self.outputs.len() == 1
            && self.steps.iter().all(|s| {
                matches!(
                    s.op,
                    Op::Input(_)
                        | Op::Detach
                        | Op::Layer(_)
                        | Op::Function(_)
                        | Op::Select(_)
                        | Op::Gated(..)
                        | Op::Pointwise(_)
                        | Op::FusedMse
                        | Op::Alias
                )
            })
    }

    pub(super) fn forward(&self, layers: &[Kernel<'_>], input: &GpuTensor) -> Result<GpuTensor> {
        self.require_single()?;
        if self.resizes.is_empty() && self.products.is_empty() {
            return Ok(self
                .evaluate(layers, &[input])?
                .swap_remove(self.outputs[0]));
        }
        let mut values = Vec::with_capacity(self.steps.len() + 1);
        values.push(input.clone());
        let mut candidates = self.resizes.iter().copied().peekable();
        let mut products = self.products.iter().copied().peekable();
        let mut i = 0;
        while i < self.steps.len() {
            let step = &self.steps[i];
            if let Some((_, reduce)) = products.next_if(|&(start, _)| start == i) {
                let Op::Function(F::Transpose(a, b)) = step.op else {
                    unreachable!()
                };
                let rhs = &values[step.a];
                let lhs = &values[self.steps[i + 1].a];
                let rank = rhs.shape().len();
                if (2..=8).contains(&rank)
                    && a.min(b) == rank - 2
                    && a.max(b) == rank - 1
                    && lhs.shape().len() >= 2
                {
                    let reduced = if reduce {
                        match self.steps[i + 2].op {
                            Op::Function(F::Mean(_, keep)) => {
                                lhs.reduced_scores(rhs, true, keep)?
                            }
                            Op::Function(F::Sum(_, keep)) => {
                                lhs.reduced_scores(rhs, false, keep)?
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        None
                    };
                    let (y, count) = match reduced {
                        Some(y) => (y, 3),
                        None => (lhs.matmul_transposed(rhs)?, 2),
                    };
                    i += count;
                    values.resize(i, input.clone());
                    values.push(y);
                    continue;
                }
            }
            if let Some((_, up, last)) = candidates.next_if(|&(start, _, _)| start == i) {
                let Op::Layer(index) = step.op else {
                    unreachable!()
                };
                let Kernel::Conv(conv, relu) = &layers[index] else {
                    unreachable!()
                };
                let Op::Function(F::Interpolate(resize)) = &self.steps[up].op else {
                    unreachable!()
                };
                let pad = match &self.steps[last].op {
                    Op::Function(F::Pad(p, m)) => Some((p.as_slice(), *m)),
                    _ => None,
                };
                if let Some(y) = conv.layer.resized(&values[step.a], *relu, resize, pad)? {
                    values.resize(last + 1, input.clone());
                    values.push(y);
                    i = last + 1;
                    continue;
                }
            }
            values.push(Self::eval_step(step, layers, |j| &values[j])?);
            i += 1;
        }
        Ok(values.swap_remove(self.outputs[0]))
    }
    // The predicate of where_positive is a discrete choice with no VJP.
    // It cannot be the only path between the loss and trainable parameters.
    fn active(&self, params: &[Vec<Tensor>], inputs: bool) -> Vec<bool> {
        self.active_with_states(params, inputs, |_| false)
    }

    fn active_with_states(
        &self,
        params: &[Vec<Tensor>],
        inputs: bool,
        stateful: impl Fn(usize) -> bool,
    ) -> Vec<bool> {
        let mut active = Vec::with_capacity(self.steps.len() + 1);
        active.push(inputs);
        for s in &self.steps {
            active.push(match s.op {
                Op::Input(_) => inputs,
                Op::Detach => false,
                _ => {
                    stateful(active.len()) || matches!(s.op, Op::Layer(i) if params[i].iter().any(Tensor::requires_grad))
                        || (!matches!(s.op, Op::Select(_)) && active[s.a])
                        || (!matches!(s.op, Op::Function(F::RestoreFrames | F::ReshapeAs))
                            && s.b.is_some_and(|b| active[b]))
                        || s.op.third().is_some_and(|v| active[v])
                }
            });
        }
        active
    }

    pub(super) fn trainable(&self, params: &[Vec<Tensor>]) -> bool {
        let active = self.active(params, false);
        self.outputs.iter().any(|&i| active[i])
    }

    pub(super) fn train(
        &self,
        layers: &mut [Kernel<'_>],
        params: &[Vec<Tensor>],
        input: &GpuTensor,
        target: &mut cache::Labels,
        opt: mlp::Update<'_>,
        collect: Option<&mut Vec<Option<GpuTensor>>>,
    ) -> Result<GpuTensor> {
        self.require_single()?;
        let active = self.active(params, false);
        if !active[self.outputs[0]] {
            return Err(invalid("graph output has no trainable ancestors"));
        }
        let tape = self.evaluate(layers, &[input])?;
        let (loss, seed) = tape[self.outputs[0]].loss_seed(target)?;
        let update = collect.is_none().then_some(opt);
        let result = self.backward(layers, params, &tape, &[seed], update, false)?;
        if let Some(out) = collect {
            out.extend(
                result
                    .parameters
                    .into_iter()
                    .zip(params.iter().flatten())
                    .filter_map(|(g, p)| p.requires_grad().then_some(g)),
            );
        }
        Ok(loss)
    }

    fn backward(
        &self,
        layers: &mut [Kernel<'_>],
        params: &[Vec<Tensor>],
        tape: &[GpuTensor],
        seeds: &[GpuTensor],
        opt: Option<mlp::Update<'_>>,
        input_grads: bool,
    ) -> Result<GraphGradients> {
        self.backward_observed(
            layers,
            params,
            tape,
            seeds,
            opt,
            (input_grads, |_, _: &GpuTensor| Ok(())),
        )
    }

    fn backward_observed(
        &self,
        layers: &mut [Kernel<'_>],
        params: &[Vec<Tensor>],
        tape: &[GpuTensor],
        seeds: &[GpuTensor],
        opt: Option<mlp::Update<'_>>,
        (input_grads, mut observe): (bool, impl stream::BackwardObserver),
    ) -> Result<GraphGradients> {
        if seeds.len() != self.outputs.len() {
            return Err(invalid("provide one gradient per graph output"));
        }
        let active = self.active_with_states(params, input_grads, |slot| observe.stateful(slot));
        let mut pending: Vec<_> = self
            .reused
            .iter()
            .zip(params)
            .map(|(&shared, p)| {
                (shared || !matches!(opt, Some(mlp::Update::Sgd(_)))).then(|| vec![None; p.len()])
            })
            .collect();
        let mut grads: Vec<Option<GpuTensor>> = vec![None; tape.len()];
        for (&index, seed) in self.outputs.iter().zip(seeds) {
            tape[index].gpu.check(seed)?;
            if tape[index].tokens.is_some() || seed.tokens.is_some() {
                return Err(invalid("discrete graph outputs do not accept gradients"));
            }
            if seed.shape() != tape[index].shape() {
                return Err(Error::InvalidShape(
                    "gradient and output shapes must match".into(),
                ));
            }
            grads[index] = Some(match grads[index].take() {
                Some(prev) => prev.add(seed)?,
                None => seed.clone(),
            });
        }
        for (j, s) in self.steps.iter().enumerate().rev() {
            if matches!(s.op, Op::Input(_)) {
                continue;
            }
            let voltage = observe.visit(j + 1, &tape[j + 1], &mut grads[j + 1])?;
            let Some(dy) = grads[j + 1].take() else {
                continue;
            };
            let x = &tape[s.a];
            let y = || &tape[s.b.unwrap()];
            let mut feed = |index: usize, dx: GpuTensor| -> Result<()> {
                let dx = dx.fold_to(tape[index].shape())?;
                grads[index] = Some(match grads[index].take() {
                    None => dx,
                    Some(prev) => prev.add(&dx)?,
                });
                Ok(())
            };
            match &s.op {
                Op::Input(_) | Op::Detach => {}
                Op::Alias => feed(s.a, dy)?,
                Op::FusedMse | Op::Function(F::Regression(_)) => {
                    let b = s.b.unwrap();
                    if !active[s.a] && !active[b] {
                        continue;
                    }
                    let dx = if let Op::Function(F::Regression(loss)) = s.op {
                        x.regression_vjp(y(), loss, &dy)?
                    } else if x.shape() == y().shape() {
                        x.regression_vjp(y(), nn::RegressionLoss::Mse, &dy)?
                    } else {
                        let diff = x.sub(y())?;
                        dy.scale(1. / diff.numel() as f32)?.mul(&diff)?.scale(2.)?
                    };
                    if active[b] {
                        feed(b, dx.neg()?)?;
                    }
                    if active[s.a] {
                        feed(s.a, dx)?;
                    }
                }
                Op::Select(i) => {
                    let b = s.b.unwrap();
                    if active[b] || active[*i] {
                        let (left, right) = x.where_positive_vjp(y(), &tape[*i], &dy)?;
                        if active[b] {
                            feed(b, left)?;
                        }
                        if active[*i] {
                            feed(*i, right)?;
                        }
                    }
                }
                Op::Pointwise(ops) => {
                    if active[s.a] {
                        feed(s.a, x.pointwise(ops, Some(&dy))?)?;
                    }
                }
                Op::Gated(act, skip) => {
                    let b = s.b.unwrap();
                    if active[s.a] || active[b] {
                        let (gate, value) = x.gated_vjp(*act, y(), &dy)?;
                        if active[s.a] {
                            feed(s.a, gate)?;
                        }
                        if active[b] {
                            feed(b, value)?;
                        }
                    }
                    if let Some(i) = *skip
                        && active[i]
                    {
                        feed(i, dy)?;
                    }
                }
                Op::Angles(prior) => {
                    let (da, db, dc) = x.mamba3_angles_vjp(y(), prior.map(|i| &tape[i]), &dy)?;
                    if active[s.a] {
                        feed(s.a, da)?;
                    }
                    let b = s.b.unwrap();
                    if active[b] {
                        feed(b, db)?;
                    }
                    if let (Some(i), Some(g)) = (prior, dc)
                        && active[*i]
                    {
                        feed(*i, g)?;
                    }
                }
                Op::Coefficients(trap) => {
                    let (da, db, dc) = x.mamba3_coefficients_vjp(y(), &tape[*trap], &dy)?;
                    for (i, g) in [(s.a, da), (s.b.unwrap(), db), (*trap, dc)] {
                        if active[i] {
                            feed(i, g)?;
                        }
                    }
                }
                Op::AppendAttentionToken(_) => {
                    if active[s.a] {
                        feed(s.a, x.attention_token_input_grad(&dy)?)?;
                    }
                    if let Some(b) = s.b
                        && active[b]
                    {
                        feed(b, x.attention_token_bias_grad(&dy)?)?;
                    }
                }
                Op::AttentionProbabilities(_, options, ..) => {
                    let b = s.b.unwrap();
                    let p = &tape[j + 1];
                    let groups = x.head_groups(y(), options.enable_gqa);
                    let width = *x.shape().last().unwrap();
                    let scale = options.scale.unwrap_or_else(|| 1. / (width as f64).sqrt());
                    let ds = p
                        .softmax_vjp(p.shape().len() - 1, &dy)?
                        .scale(scale as f32)?
                        .group_heads(groups, false)?;
                    let q = x.group_heads(groups, false)?;
                    let k = y().group_heads(groups, true)?;
                    if active[s.a] {
                        feed(
                            s.a,
                            ds.matmul(&k)?.fold_to(q.shape())?.ungroup_heads(groups)?,
                        )?;
                    }
                    if active[b] {
                        feed(
                            b,
                            ds.matrix_product(&q, true, false)?
                                .fold_to(k.shape())?
                                .ungroup_heads(groups)?,
                        )?;
                    }
                }
                Op::GroupedReadout => {
                    let b = s.b.unwrap();
                    let groups = x.head_groups(y(), true);
                    let p = x.group_heads(groups, false)?;
                    let v = y().group_heads(groups, true)?;
                    let g = dy.group_heads(groups, false)?;
                    if active[s.a] {
                        feed(
                            s.a,
                            g.matrix_product(&v, false, true)?
                                .fold_to(p.shape())?
                                .ungroup_heads(groups)?,
                        )?;
                    }
                    if active[b] {
                        feed(
                            b,
                            p.matrix_product(&g, true, false)?
                                .fold_to(v.shape())?
                                .ungroup_heads(groups)?,
                        )?;
                    }
                }
                Op::Attention(v, o, h, mask) => {
                    let b = s.b.unwrap();
                    let grad = attention::Heads::new(x, y(), &tape[*v], *h)?.backward(
                        &dy,
                        *o,
                        mask.as_deref(),
                    )?;
                    for (i, d) in [
                        (s.a, grad.grad_query),
                        (b, grad.grad_key),
                        (*v, grad.grad_value),
                    ] {
                        if active[i] {
                            feed(i, d)?;
                        }
                    }
                }
                Op::Layer(i) => {
                    let need_input = active[s.a] && !matches!(layers[*i], Kernel::Embedding(_));
                    let mut update = training::LayerStep {
                        opt,
                        accumulated: pending[*i].as_mut(),
                    };
                    let dx = if let Some(boundary) = voltage {
                        Some(boundary.reverse(&layers[*i], x, &dy, &params[*i], &mut update)?)
                    } else {
                        layers[*i].reverse(x, &tape[j + 1], dy, &params[*i], update, need_input)?
                    };
                    if let Some(dx) = dx
                        && need_input
                    {
                        feed(s.a, dx)?;
                    }
                }
                Op::Function(f) => {
                    if let F::Flow(flow) = f {
                        let b = s.b.unwrap();
                        if active[s.a] || active[b] {
                            let (ds, du) = x.flow_vjp(y(), flow, &dy)?;
                            if active[s.a] {
                                feed(s.a, ds)?;
                            }
                            if active[b] {
                                feed(b, du)?;
                            }
                        }
                        continue;
                    }
                    if let F::GridSample(mode, padding, align) = f {
                        let b = s.b.unwrap();
                        let (dx, dg) = x.grid_sample_vjp(y(), *mode, *padding, *align, &dy)?;
                        if active[s.a] {
                            feed(s.a, dx)?;
                        }
                        if active[b] {
                            feed(b, dg)?;
                        }
                        continue;
                    }
                    if let F::Mamba3Rotary(mimo) = f {
                        let b = s.b.unwrap();
                        let (dx, da) = x.mamba3_rotary_vjp(y(), *mimo, &dy)?;
                        if active[s.a] {
                            feed(s.a, dx)?;
                        }
                        if active[b] {
                            feed(b, da)?;
                        }
                        continue;
                    }
                    let paired = match f {
                        F::Minimum => Some(36),
                        F::Maximum => Some(37),
                        F::Atan2 => Some(61),
                        F::LogAddExp => Some(64),
                        F::LogAddExp2 => Some(65),
                        F::Hypot => Some(66),
                        F::Mul | F::Div if active[s.a] && active[s.b.unwrap()] => {
                            Some(if matches!(f, F::Mul) { 34 } else { 35 })
                        }
                        _ => None,
                    };
                    if let Some(op) = paired {
                        let b = s.b.unwrap();
                        if active[s.a] || active[b] {
                            let (da, db) = x.binary_vjp(op, y(), &dy)?;
                            if active[s.a] {
                                feed(s.a, da)?;
                            }
                            if active[b] {
                                feed(b, db)?;
                            }
                        }
                        continue;
                    }
                    if active[s.a] {
                        let dx = match f {
                            linear_layout!() | F::Pad(..) => s.layout_vjp(x, &dy)?,

                            F::HeavyTail => x.heavy_tail_activation_vjp(&dy)?,
                            F::GridSample(..)
                            | F::Flow(_)
                            | F::Mamba3Rotary(_)
                            | F::Regression(_) => unreachable!(),
                            F::Square => dy.mul(x)?.scale(2.)?,
                            F::Exp => dy.mul(&tape[j + 1])?,
                            F::Log => dy.div(x)?,
                            F::Sqrt => dy.div(&tape[j + 1])?.scale(0.5)?,
                            F::Rsqrt => dy.mul(&tape[j + 1])?.div(x)?.scale(-0.5)?,
                            F::Sin => dy.mul(&x.cos()?)?,
                            F::Cos => dy.mul(&x.sin()?)?.scale(-1.)?,
                            F::Abs => dy.mul(&x.sign()?)?,
                            F::Reciprocal => x.map(23, 0., 0., Some(&dy))?,
                            F::Floor => x.map(25, 0., 0., Some(&dy))?,
                            F::Ceil => x.map(26, 0., 0., Some(&dy))?,
                            F::Round => x.map(27, 0., 0., Some(&dy))?,
                            F::Sign => x.map(28, 0., 0., Some(&dy))?,
                            F::Trunc => x.map(42, 0., 0., Some(&dy))?,
                            F::Frac => x.map(43, 0., 0., Some(&dy))?,
                            F::Neg => x.map(44, 0., 0., Some(&dy))?,
                            F::Exp2 => x.map(45, 0., 0., Some(&dy))?,
                            F::Log2 => x.map(46, 0., 0., Some(&dy))?,
                            F::Log10 => x.map(47, 0., 0., Some(&dy))?,
                            F::Log1p => x.map(48, 0., 0., Some(&dy))?,
                            F::Expm1 => x.map(49, 0., 0., Some(&dy))?,
                            F::Tan => x.map(50, 0., 0., Some(&dy))?,
                            F::Atan => x.map(51, 0., 0., Some(&dy))?,
                            F::Sinh => x.map(52, 0., 0., Some(&dy))?,
                            F::Cosh => x.map(53, 0., 0., Some(&dy))?,
                            F::Erf => x.map(54, 0., 0., Some(&dy))?,
                            F::Asin => x.map(55, 0., 0., Some(&dy))?,
                            F::Acos => x.map(56, 0., 0., Some(&dy))?,
                            F::Asinh => x.map(57, 0., 0., Some(&dy))?,
                            F::Acosh => x.map(58, 0., 0., Some(&dy))?,
                            F::Atanh => x.map(59, 0., 0., Some(&dy))?,
                            F::Clamp(lo, hi) => x.map(60, *lo as f32, *hi as f32, Some(&dy))?,
                            F::Softmax(a) => tape[j + 1].softmax_vjp(*a, &dy)?,
                            F::LogSoftmax(a) => tape[j + 1].log_softmax_vjp(*a, &dy)?,
                            F::Softmin(d) => tape[j + 1].softmin_vjp(*d, &dy)?,
                            F::Glu(d) => x.glu_vjp(*d, &dy)?,
                            F::Tanhshrink => x.activation_vjp(Activation::Tanhshrink, &dy)?,
                            F::Cumprod(d) => x.cumprod_vjp(*d, &tape[j + 1], &dy)?,
                            F::LogCumSumExp(d) => x.logcumsumexp_vjp(*d, &tape[j + 1], &dy)?,
                            F::MaxFirst(_, _) | F::MinFirst(_, _) if x.shape.is_empty() => {
                                dy.clone()
                            }
                            F::MaxFirst(d, _) | F::MinFirst(d, _) => {
                                x.row_vjp(*d, 26, 0, &tape[j + 1], &dy)?
                            }
                            F::Amax(d, _) => x.row_vjp(*d, 13, 0, &tape[j + 1], &dy)?,
                            F::Amin(d, _) => x.row_vjp(*d, 14, 0, &tape[j + 1], &dy)?,
                            F::Var(d, c, _) => x.row_vjp(*d, 15, *c, &tape[j + 1], &dy)?,
                            F::Std(d, c, _) => x.row_vjp(*d, 16, *c, &tape[j + 1], &dy)?,
                            F::LogSumExp(d, _) => x.row_vjp(*d, 17, 0, &tape[j + 1], &dy)?,
                            F::Powf(p) => x.powf_vjp(map::exponent(*p)?, &dy)?,
                            F::Minimum
                            | F::Maximum
                            | F::Atan2
                            | F::LogAddExp
                            | F::LogAddExp2
                            | F::Hypot => unreachable!(),
                            F::Add | F::Sub => dy.clone(),
                            F::Mul => dy.mul(y())?,
                            F::Div => dy.div(y())?,
                            F::Matmul => x.product_vjp(y(), &dy, true)?,
                            F::Affine(a, _) => dy.scale(*a as f32)?,
                        };
                        feed(s.a, dx)?;
                    }
                    if let Some(b) = s.b
                        && !matches!(f, F::RestoreFrames | F::ReshapeAs)
                        && active[b]
                    {
                        let dx = match f {
                            F::Add => dy,
                            F::Sub => dy.scale(-1.)?,
                            F::Mul => dy.mul(x)?,
                            F::Div => dy.mul(&tape[j + 1])?.div(y())?.scale(-1.)?,
                            F::Matmul => x.product_vjp(y(), &dy, false)?,
                            F::Concat(d) => dy.narrow(*d, x.shape[*d], y().shape[*d])?,
                            _ => unreachable!(),
                        };
                        feed(b, dx)?;
                    }
                }
            }
        }
        if let Some(update) = opt {
            for (i, (layer, slots)) in layers.iter().zip(pending).enumerate() {
                if let Some(slots) = slots {
                    layer.commit(i, &slots, update)?;
                }
            }
            return Ok(GraphGradients::default());
        }
        Ok(GraphGradients {
            outputs: self.outputs.iter().map(|&i| tape[i].clone()).collect(),
            inputs: std::iter::once(&0)
                .chain(&self.extra_inputs)
                .map(|&i| {
                    if tape[i].tokens.is_some() {
                        None
                    } else {
                        grads[i].take()
                    }
                })
                .collect(),
            parameters: pending.into_iter().flatten().flatten().collect(),
        })
    }
}

impl GpuTensor {
    pub(crate) fn fold_to(&self, shape: &[usize]) -> Result<Self> {
        if self.shape == shape {
            return Ok(self.clone());
        }
        let n = self
            .shape
            .len()
            .checked_sub(shape.len())
            .ok_or_else(|| invalid("bad broadcast gradient"))?;
        let mut out = self.clone();
        for i in 0..self.shape.len() {
            if (i < n || shape[i - n] == 1) && self.shape[i] != 1 {
                out = out.sum_dim(i as isize, true)?;
            }
        }
        out.reshape(shape)
    }
}

impl GpuTensor {
    pub fn split_heads(&self, heads: usize) -> Result<Self> {
        let r = self.shape.len();
        if !(2..=4).contains(&r) || heads == 0 || !self.shape[r - 1].is_multiple_of(heads) {
            return Err(Error::InvalidShape(
                "attention expects [...,T,C] (rank 2 to 4) with C divisible by heads".into(),
            ));
        }
        self.unflatten(-1, &[heads as isize, -1])?
            .transpose(r - 2, r - 1)
    }
    pub fn merge_heads(&self) -> Result<Self> {
        let r = self.shape.len();
        if !(3..=5).contains(&r) {
            return Err(Error::InvalidShape(
                "expected [..., heads, time, features]".into(),
            ));
        }
        self.transpose(r - 3, r - 2)?.flatten(r - 2)
    }
}

impl Step {
    fn layout_vjp(&self, x: &GpuTensor, dy: &GpuTensor) -> Result<GpuTensor> {
        let Op::Function(f) = &self.op else {
            return dy.reshape(x.shape());
        };
        Ok(match f {
            F::AffineGrid(size, align) => x.affine_grid_vjp(size, *align, dy)?,
            F::Pad(padding, mode) => x.pad_vjp(padding, *mode, dy)?,
            F::Interpolate(l) => x.interpolate_vjp(&l.output_size, l.mode, l.align_corners, dy)?,
            F::InterpolateAntialias(size, mode, align) => {
                x.interpolate_antialias_vjp(*size, *mode, *align, dy)?
            }
            F::Cumsum(d) => dy.scan_sum(*d, true)?,
            F::Flip(ds) => dy.flip(ds)?,
            F::Roll(s, d) => dy.roll_impl(s, d, true)?,
            F::Rot90(k, d) => dy.rot90(-k.rem_euclid(4), *d)?,
            F::Repeat(_) => x.repeat_vjp(dy)?,
            F::Tile(_) => x.repeat_vjp(dy)?,
            F::RepeatInterleave(n, d) => x.interleave_vjp(dy, *n, *d)?,
            F::Diff(n, d) => dy.differences(*n, *d, true)?,
            F::Select(d, i) => x.select_vjp(*d, *i, dy)?,
            F::Unsqueeze(_) => dy.reshape(x.shape())?,
            F::Squeeze(_) => dy.reshape(x.shape())?,
            F::Narrow(d, start, _) => dy.narrow_vjp(*d, *start, x.shape[*d])?,
            F::SplitHeads(_) => dy.merge_heads()?,
            F::MergeHeads => dy.split_heads(x.shape[x.shape.len() - 3])?,
            F::Permute(axes) => {
                let mut inverse = vec![0; axes.len()];
                for (i, &d) in axes.iter().enumerate() {
                    inverse[d] = i;
                }
                dy.permute(&inverse)?
            }
            F::Expand(_) => dy.clone(),

            F::ExpectRank(_) | F::ExpectDim(..) => dy.clone(),
            F::Sequence(rank, _) if x.shape().len() == *rank => dy.sum_dim(1, false)?,
            F::Sequence(..) => dy.clone(),
            F::RestoreFrames | F::ReshapeAs | F::FlattenRange(..) => dy.reshape(x.shape())?,
            F::Tril(k) => dy.tril(*k)?,
            F::Triu(k) => dy.triu(*k)?,
            F::Diagonal(k, a, b) => dy.diagonal_scatter(x.shape(), *k, *a, *b)?,
            F::DiagEmbed(k, a, b) => dy.diagonal(*k, *a, *b)?,

            F::Concat(d) => dy.narrow(*d, 0, x.shape[*d])?,

            F::Reshape(_) => dy.reshape(x.shape())?,
            F::Transpose(a, b) => dy.transpose(*a, *b)?,
            F::Sum(d, keep) | F::Mean(d, keep) => {
                let mut shape = x.shape.clone();
                let axis = if *d < 0 {
                    (shape.len() as isize + *d) as usize
                } else {
                    *d as usize
                };
                let width = shape[axis];
                shape[axis] = 1;
                let mut g = if *keep {
                    dy.clone()
                } else {
                    dy.reshape(&shape)?
                };
                if matches!(f, F::Mean(..)) {
                    g = g.scale(1. / width as f32)?;
                }
                g.broadcast_to(x.shape())?
            }
            _ => return Err(invalid("unsupported linear layout step")),
        })
    }
}
