//! A natively double-precision tape for sequential models, recurrent graphs and HH compositions.
//! The same compiled plan handles sequential models, explicit DAGs and shared layers.
use super::*;
mod attention;
mod bilinear;
mod parallel;
mod resident;
pub(crate) use resident::Prediction64;
mod resume;
pub use parallel::DataParallel64;
mod compile;
mod flow;
mod higher;
mod spike;
pub(crate) use spike::SpikeReaders;
pub use spike::{SpikeGraphDirection64, SpikeGraphGradients64, SpikeGraphTape64};
mod local;
mod mamba;
mod norm;
mod recurrent;
use crate::GpuRegistry;
use crate::accelerate::LayerId;
use std::collections::HashMap;
mod rows;
mod sequence;
mod spatial;
use crate::cable::layer64::Layout;
use std::any::Any;
use xiyiml::{
    DType,
    nn::{self, ForwardGraph, GraphFunction as F, GraphOp, Module},
    optim::AdamConfig,
    snn::SpikingLayer,
};
type V = GpuCableTensor64;
type Pass = GpuCablePass<V>;

#[derive(Debug, Clone)]
enum Op<'a> {
    Flow(Box<flow::Flow>),
    Local(Box<local::Block<'a>>),
    Weight(V),
    Linear(V, Option<V>),
    Conv(Box<conv64::Conv>),
    Flex(Box<crate::accelerate::Flex64>),
    Cable(Box<GpuHhLayer64<'a>>),
    Point(usize, f64, f64),
    Softmax(isize, bool, bool),
    Softmax2d,
    MaskedSoftmax,
    Half(isize, bool),
    Channels,

    Rows(rows::Row),
    Binary(usize),
    Choose,
    Grid(spatial::Grid),
    Spatial(Box<spatial::Layer<'a>>),
    Stack(Vec<usize>),
    Matrix,
    Embedding(Box<GpuEmbedding64>),
    Norm(Box<norm::Norm>),
    Random(Box<random64::Random<'a>>),
    Reshape(Vec<isize>),
    Shape(F),
    Flatten(usize),
    Transpose(usize, usize),
    Reduce(isize, bool, bool),
    Select(isize, isize),
    Narrow(usize, usize, usize),
    Concat(usize),
    Unsqueeze(isize),
    Squeeze(Option<isize>),
    Detach,
    Mse,
}

impl<'a> Op<'a> {
    fn random(&self) -> Option<&random64::Random<'a>> {
        match self {
            Self::Random(r) => Some(r),
            Self::Local(b) => b.dropout.as_ref(),
            _ => None,
        }
    }

    // These linear transformations act identically on a primal and its tangent.
    fn layout(&self, x: &V, y: Option<&V>) -> Result<V> {
        Ok(match self {
            Op::Reduce(d, k, m) => x.reduce(axis(x, *d)?, *k, *m)?,
            Op::Transpose(i, j) => x.swap(*i, *j)?,
            Op::Reshape(shape) => x.reshape(&map::inferred_shape(x.numel(), shape)?)?,
            Op::Shape(f) => match f {
                F::Flip(ds) => x.flip(ds)?,
                F::Roll(s, d) => x.roll(s, d)?,
                F::Tile(ns) => x.tile(ns)?,
                F::Repeat(ns) => x.repeat(ns)?,
                F::Rot90(k, d) => x.rot90(*k, *d)?,
                F::Diff(n, d) => x.diff(*n, *d)?,
                F::RepeatInterleave(n, d) => x.repeat_interleave(*n, *d)?,
                F::Tril(k) => x.tril(*k)?,
                F::Triu(k) => x.triu(*k)?,
                F::Diagonal(k, a, b) => x.diagonal(*k, *a, *b)?,
                F::DiagEmbed(k, a, b) => x.diag_embed(*k, *a, *b)?,
                F::ExpectRank(n) if x.shape().len() == *n => x.clone(),
                F::ExpectDim(d, lo, hi)
                    if x.shape()
                        .get(*d)
                        .is_some_and(|&n| n >= *lo && hi.is_none_or(|h| n <= h)) =>
                {
                    x.clone()
                }
                F::ReshapeAs => x.reshape(y.unwrap().shape())?,
                F::RestoreFrames => {
                    let ([frames, tail @ ..], [batch, time, ..]) = (x.shape(), y.unwrap().shape())
                    else {
                        return Err(invalid("expected frames and a sequence reference"));
                    };
                    if batch.checked_mul(*time) != Some(*frames) {
                        return Err(invalid("F64 frame count mismatch"));
                    }
                    let mut shape = vec![*batch, *time];
                    shape.extend_from_slice(tail);
                    x.reshape(&shape)?
                }
                F::FlattenRange(start, end) => {
                    let (i, j) = (axis(x, *start)?, axis(x, *end)?);
                    if i > j {
                        return Err(invalid("reversed F64 flatten range"));
                    }
                    let mut shape = x.shape().to_vec();
                    shape.splice(i..=j, [x.shape()[i..=j].iter().product()]);
                    x.reshape(&shape)?
                }
                F::SplitHeads(heads) => {
                    let mut shape = x.shape().to_vec();
                    let rank = shape.len();
                    if !(2..=4).contains(&rank)
                        || *heads == 0
                        || !shape[rank - 1].is_multiple_of(*heads)
                    {
                        return Err(invalid(
                            "expected rank 2-4 and a feature width divisible by the head count",
                        ));
                    }
                    shape[rank - 1] /= *heads;
                    shape.insert(rank - 1, *heads);
                    x.reshape(&shape)?.swap(rank - 2, rank - 1)?
                }
                F::MergeHeads => {
                    let rank = x.shape().len();
                    if !(3..=5).contains(&rank) {
                        return Err(invalid("expected [..., heads, time, features]"));
                    }
                    let v = x.swap(rank - 3, rank - 2)?;
                    let mut shape = v.shape().to_vec();
                    let width = shape.pop().unwrap();
                    shape[rank - 2] *= width;
                    v.reshape(&shape)?
                }
                F::Expand(shape) => x.expand64(shape)?,
                F::Permute(axes) => x.permute64(axes)?,
                F::Sequence(n, steps) if *n > 0 && x.shape().len() == *n => {
                    let mut shape = x.shape().to_vec();
                    shape.insert(1, 1);
                    let t = x.reshape(&shape)?;
                    shape[1] = *steps;
                    t.expand64(&shape)?
                }
                F::Sequence(n, _) if n.checked_add(1) == Some(x.shape().len()) => x.clone(),
                _ => {
                    return Err(invalid(format!(
                        "F64 shape {:?} does not satisfy {f:?}",
                        x.shape()
                    )));
                }
            },
            Op::Flatten(start) => {
                if *start >= x.shape().len() {
                    return Err(invalid("invalid F64 flatten axis"));
                }
                let mut shape = x.shape()[..*start].to_vec();
                shape.push(x.shape()[*start..].iter().product());
                x.reshape(&shape)?
            }
            Op::Select(d, i) => {
                let a = axis(x, *d)?;
                let start = normalize(*i, x.shape()[a])?;
                let mut shape = x.shape().to_vec();
                shape.remove(a);
                x.narrow64(a, start, 1)?.reshape(&shape)?
            }
            Op::Narrow(d, start, len) => x.narrow64(*d, *start, *len)?,
            Op::Concat(d) => x.concat64(y.unwrap(), *d)?,
            Op::Half(d, right) => {
                let i = axis(x, *d)?;
                let n = x.shape()[i];
                if !n.is_multiple_of(2) {
                    return Err(invalid("GLU requires an even feature width"));
                }
                x.narrow64(i, if *right { n / 2 } else { 0 }, n / 2)?
            }
            Op::Channels => {
                let shape = y.unwrap().shape();
                let n = x.numel();
                if n != 1 && shape.get(1) != Some(&n) {
                    return Err(invalid("PReLU slope count does not match input channels"));
                }
                let mut dims = vec![1; shape.len()];
                if n != 1 {
                    dims[1] = n;
                }
                x.reshape(&dims)?
            }
            Op::Unsqueeze(d) => {
                let mut shape = x.shape().to_vec();
                shape.insert(normalize(*d, shape.len() + 1)?, 1);
                x.reshape(&shape)?
            }
            Op::Squeeze(d) => {
                let mut shape = x.shape().to_vec();
                if let Some(d) = d {
                    let a = axis(x, *d)?;
                    if shape[a] == 1 {
                        shape.remove(a);
                    }
                } else {
                    shape.retain(|&n| n != 1);
                }
                x.reshape(&shape)?
            }
            _ => unreachable!(),
        })
    }
}

#[derive(Debug, Clone)]
struct Step {
    x: usize,
    y: Option<usize>,
    z: Option<usize>,
    kernel: usize,
}

impl Step {
    fn ports(&self) -> impl Iterator<Item = usize> {
        std::iter::once(self.x).chain(self.y).chain(self.z)
    }
}

#[derive(Debug, Clone)]
struct Kernel<'a> {
    op: Op<'a>,
    slots: Vec<usize>,
}

impl Kernel<'_> {
    fn weights(&self) -> Vec<&V> {
        match &self.op {
            Op::Local(b) => b.weights.iter().collect(),
            Op::Embedding(e) => vec![&e.weight],
            Op::Norm(n) => n.params.iter().collect(),
            Op::Weight(w) => vec![w],
            Op::Linear(w, b) => std::iter::once(w).chain(b).collect(),
            Op::Conv(c) => std::iter::once(&c.weight).chain(&c.bias).collect(),
            Op::Flex(m) => m.params.iter().collect(),
            Op::Cable(m) => m.cell.parameters(),
            _ => Vec::new(),
        }
    }
    fn replace(&mut self, values: &[V]) {
        let mut v = self.slots.iter().map(|&i| values[i].clone());
        match &mut self.op {
            Op::Local(b) => {
                for w in &mut b.weights {
                    *w = v.next().unwrap();
                }
            }
            Op::Embedding(e) => e.weight = v.next().unwrap(),
            Op::Norm(n) => {
                for p in &mut n.params {
                    *p = v.next().unwrap();
                }
            }
            Op::Weight(w) => *w = v.next().unwrap(),
            Op::Linear(w, b) => {
                *w = v.next().unwrap();
                *b = v.next();
            }
            Op::Conv(c) => {
                c.weight = v.next().unwrap();
                c.bias = v.next();
            }
            Op::Flex(m) => m.params.iter_mut().zip(v).for_each(|(p, w)| *p = w),
            Op::Cable(layer) => layer.cell.replace_parameters(v),
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Model64<'a> {
    host: crate::readback::HostCache<V>,
    resident: crate::storage::OpCache,
    gpu: Gpu,
    source: &'a dyn Module,
    params: Vec<Tensor>,
    active: Vec<bool>,
    // Lazily track the live storage handles for observers that outlive a step.
    pub(crate) spike_readers: SpikeReaders,
    ema_weights: std::sync::OnceLock<Arc<std::sync::Mutex<Vec<Buffer>>>>,
    steps: Vec<Step>,
    kernels: Vec<Kernel<'a>>,
    shared: HashMap<LayerId, usize>,
    lengths: Vec<(usize, usize)>,
    state_shapes: Vec<(usize, usize)>,
    scan: Option<sequence::Scan>,
    streams: usize,
    inputs: usize,
    outputs: Vec<usize>,
}

struct Tape<'a> {
    values: Vec<V>,
    saved: Vec<Saved<'a>>,
}

enum Saved<'a> {
    Norm(Box<norm::Sample>),
    Flow(Box<[V; 5]>),
    Local(Box<local::Trace<'a>>),
    Recurrent(Box<crate::recurrent::Trace64>),
    None,
    Cable(Box<(Layout, Pass)>),
    Tensor(V),
    Fractional(V, Buffer),
}
struct Gradients {
    inputs: Vec<Option<V>>,
    weights: Vec<Option<V>>,
    boundaries: Vec<V>,
}

type Loss64<'a> = Box<dyn FnOnce(&[V]) -> Result<crate::losses::double::Objective> + 'a>;
enum BoundUpdate<'a> {
    Standard(f64, Option<&'a mut GpuCableAdam64>),
    Grouped(&'a mut crate::GpuOptimizer<V>),
}

enum Target64<'a> {
    Custom(Loss64<'a>),
    Mse(&'a V),
    Classes(&'a V, usize),
    External(&'a [V]),
    Objective,
}

impl<'a> Model64<'a> {
    fn blank(gpu: &Gpu, model: &'a dyn Module) -> Self {
        Self {
            source: model,
            host: Default::default(),
            resident: Default::default(),
            gpu: gpu.clone(),
            params: vec![],
            active: vec![],
            ema_weights: Default::default(),
            spike_readers: Default::default(),
            steps: vec![],
            kernels: vec![],
            shared: HashMap::new(),
            lengths: vec![],
            state_shapes: vec![],
            scan: None,
            streams: 0,
            inputs: 1,
            outputs: vec![],
        }
    }
    pub(crate) fn bind(gpu: &Gpu, model: &'a dyn Module, any: Option<&'a dyn Any>) -> Result<Self> {
        Self::bind_with(gpu, model, any, None)
    }
    pub(crate) fn bind_with(
        gpu: &Gpu,
        model: &'a dyn Module,
        any: Option<&'a dyn Any>,
        registry: Option<&GpuRegistry>,
    ) -> Result<Self> {
        if !gpu.supports_cable_f64() {
            return Err(invalid("device lacks Vulkan shaderFloat64"));
        }
        model.validate_initialized()?;
        let mut bound = Self::blank(gpu, model);
        if let Some(program) = model.forward_graph()? {
            bound.inputs = program.input_count();
            // In a top-level static scan each stream is consumed only by one
            // axis-0 select per frame. Their adjoints own disjoint ranges.
            if let Some((_, states)) = program.sequence_layout() {
                bound.streams = bound.inputs - states;
            }
            bound.outputs = bound.compile(Some(program), None, registry)?;
        } else {
            bound.outputs = bound.compile(
                None,
                Some(any.ok_or_else(|| invalid("missing F64 module"))?),
                registry,
            )?;
        }
        // Repeated module uses refer to one weight snapshot, even when they
        // came through different nested subgraphs.
        let weights = bound.weights().into_iter().cloned().collect::<Vec<_>>();
        bound.shared = HashMap::new();
        for step in &mut bound.kernels {
            step.replace(&weights);
        }
        Ok(bound)
    }
    fn push(&mut self, x: usize, y: Option<usize>, op: Op<'a>, host: Vec<Tensor>) -> Result<usize> {
        self.push_ports(x, y, None, op, host)
    }
    fn push_ports(
        &mut self,
        x: usize,
        y: Option<usize>,
        z: Option<usize>,
        op: Op<'a>,
        host: Vec<Tensor>,
    ) -> Result<usize> {
        let mut slots = vec![];
        for p in host {
            if p.dtype() != DType::F64 {
                return Err(invalid("F64 graphs require all parameters in F64"));
            }
            let i = self
                .params
                .iter()
                .position(|h| h.id() == p.id())
                .unwrap_or_else(|| {
                    self.active.push(p.requires_grad());
                    self.params.push(p);
                    self.params.len() - 1
                });
            slots.push(i);
        }
        let step = Kernel { op, slots };
        if step.weights().len() != step.slots.len() {
            return Err(invalid("F64 parameter mapping mismatch"));
        }
        let kernel = self.kernels.len();
        self.kernels.push(step);
        self.steps.push(Step { x, y, z, kernel });
        Ok(self.inputs + self.steps.len() - 1)
    }
    pub(crate) fn weights(&self) -> Vec<&V> {
        let mut values = vec![None; self.params.len()];
        for step in &self.kernels {
            for (&i, w) in step.slots.iter().zip(step.weights()) {
                values[i] = Some(w);
            }
        }
        values.into_iter().map(Option::unwrap).collect()
    }
    fn install_weights(&mut self, weights: &[V]) {
        // Recorded bindings refer to the old allocations. In-place optimizer
        // writes keep the existing handles and do not need this invalidation.
        self.host = Default::default();
        self.resident = Default::default();
        for kernel in &mut self.kernels {
            kernel.replace(weights);
        }
        if let Some(live) = self.ema_weights.get() {
            let mut handles = live
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            handles.clear();
            handles.extend(weights.iter().map(|w| w.buffer().clone()));
        }
    }

    pub(crate) fn ema_weights(&self) -> Arc<std::sync::Mutex<Vec<Buffer>>> {
        let live = self.ema_weights.get_or_init(Default::default);
        let mut handles = live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if handles.is_empty() {
            handles.extend(self.weights().into_iter().map(|w| w.buffer().clone()));
        }
        live.clone()
    }
    pub(crate) fn ema_buffers(&self) -> impl Iterator<Item = ([usize; 3], &V)> {
        self.kernels.iter().filter_map(|kernel| match &kernel.op {
            Op::Norm(n) => n.ema_buffer(),
            _ => None,
        })
    }
    pub(crate) fn parameter_tensors(&self) -> &[Tensor] {
        &self.params
    }
    pub(crate) fn parameter_ids(&self) -> Vec<usize> {
        self.params.iter().map(Tensor::id).collect()
    }
    pub(crate) fn source(&self) -> &'a dyn Module {
        self.source
    }
    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }
    pub(crate) fn contains_hh(&self) -> bool {
        self.kernels
            .iter()
            .any(|kernel| matches!(kernel.op, Op::Cable(_)))
    }
    pub(crate) fn hh(&mut self) -> Option<&mut GpuHhLayer64<'a>> {
        if self.scan.is_none()
            && self.inputs == 1
            && self.outputs == [1]
            && let [
                Kernel {
                    op: Op::Cable(m), ..
                },
            ] = self.kernels.as_mut_slice()
            && self.steps.len() == 1
        {
            // Raw layer methods can replace the backing buffers independently
            // of install_weights. A subsequent EMA sample must resolve them.
            if let Some(live) = self.ema_weights.get() {
                live.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clear();
            }
            Some(m)
        } else {
            None
        }
    }
    pub(crate) fn can_classify(&self) -> bool {
        self.inputs == 1 && self.outputs.len() == 1
    }
    pub(crate) fn apply_device_gradients(
        &mut self,
        grads: &[Option<V>],
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<()> {
        self.check_active()?;
        if grads.len() != self.active.len()
            || grads
                .iter()
                .zip(&self.active)
                .any(|(g, &active)| g.as_ref().is_some_and(|g| !active || g.tokens.is_some()))
        {
            return Err(invalid(
                "expected F64 gradients in parameter order, None for frozen slots",
            ));
        }
        let refs = grads.iter().map(Option::as_ref).collect::<Vec<_>>();
        let (next, _) = train64::update64(
            &self.gpu,
            &self.weights(),
            &refs,
            lr,
            adam,
            UpdateCheck::Checked,
            grads.iter().flatten(),
        )?;
        self.install_weights(&next);
        Ok(())
    }

    fn check_active(&self) -> Result<()> {
        if !self.active.iter().any(|&v| v) {
            return Err(invalid("no trainable F64 parameters"));
        }
        self.check_flags()
    }
    pub(crate) fn check_flags(&self) -> Result<()> {
        if !self
            .params
            .iter()
            .map(Tensor::requires_grad)
            .eq(self.active.iter().copied())
        {
            return Err(invalid("frozen flags changed, rebind the F64 model"));
        }
        Ok(())
    }
    pub(crate) fn adam(&self, config: AdamConfig) -> Result<GpuCableAdam64> {
        self.check_active()?;
        GpuCableAdam64::new(&self.gpu, &self.weights(), config)
    }
    pub(crate) fn sync_to_cpu(&self) -> Result<()> {
        for k in &self.kernels {
            if let Some(r) = k.op.random() {
                r.sync(&self.gpu)?;
            }
            if let Op::Spatial(m) = &k.op {
                m.sync_rng(&self.gpu)?;
            }
            if let Op::Norm(n) = &k.op {
                n.sync()?;
            }
        }
        let values = download(&self.gpu, &self.weights())?;
        for (p, value) in self.params.iter().zip(values) {
            p.assign(&value.data())?;
        }
        Ok(())
    }
    fn forward(&self, inputs: &[V], training: bool) -> Result<Tape<'a>> {
        self.forward_mode(inputs, training, false)
    }

    // Higher derivatives need every gate expression on the differentiable
    // tape. Inference and ordinary VJPs use a fused recurrent scan instead.
    fn forward_mode(&self, inputs: &[V], training: bool, higher: bool) -> Result<Tape<'a>> {
        self.forward_stream(inputs, training, higher, None)
    }
    fn forward_stream(
        &self,
        inputs: &[V],
        training: bool,
        higher: bool,
        mut stream: Option<&mut spike::Forward<'_>>,
    ) -> Result<Tape<'a>> {
        if inputs.len() != self.inputs {
            return Err(invalid("F64 graph input count mismatch"));
        }
        for &(i, n) in &self.lengths {
            if i < inputs.len() && inputs[i].shape().first() != Some(&n) {
                return Err(invalid("F64 stream length differs from unrolled graph"));
            }
        }
        for x in inputs {
            x.check(&self.gpu)?;
        }
        let mut values = inputs.to_vec();
        let mut saved = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let x = &values[step.x];
            let y = || &values[step.y.unwrap()];
            let mut history = Saved::None;
            let out = match &self.kernels[step.kernel].op {
                Op::Weight(w) => w.clone(),
                Op::Linear(w, b) => {
                    let &[n, _] = w.shape() else {
                        return Err(invalid("invalid F64 linear weights"));
                    };
                    let flat = x.matrix()?;
                    let mut shape = x.shape().to_vec();
                    *shape.last_mut().unwrap() = n;
                    flat.mm(w, false, true, b.as_ref())?.reshape(&shape)?
                }
                Op::Flex(m) => match &mut stream {
                    Some(stage) if m.stateful() => stage.step(m, x)?,
                    _ => m.forward(x)?,
                },
                Op::Cable(h) => {
                    let layout = Layout::new(x, h.mode)?;
                    let seq = layout.convert(x, 0)?;
                    let op = if h.source().is_rate() { 2 } else { 1 };
                    if training {
                        let pass = h.cell.training(&seq, None)?;
                        let out = layout.convert(pass.output(), op)?;
                        history = Saved::Cable(Box::new((layout, pass)));
                        out
                    } else {
                        layout.convert(&h.cell.multi_step_with_state(&seq, None)?.0, op)?
                    }
                }
                Op::Conv(c) => {
                    let (y, padded) = c.forward(x)?;
                    history = Saved::Tensor(padded);
                    y
                }
                Op::Flow(f) => f.run(x, y(), training, &mut history)?,
                Op::Local(b) => {
                    if !higher && let local::Kind::Recurrent(spec) = &b.kind {
                        spec.scan(x, b, training, &mut history)?
                    } else {
                        let (out, trace) = b.run(self.source, step, &values, training, higher)?;
                        if training {
                            history = Saved::Local(Box::new(trace));
                        }
                        out
                    }
                }
                Op::Embedding(e) => e.forward(x)?,
                Op::Norm(n) => {
                    let (y, sample) = n.forward(x)?;
                    history = Saved::Norm(Box::new(sample));
                    y
                }
                Op::Random(r) => {
                    let (y, s) = r.sample(x)?;
                    if let Some(s) = s {
                        history = Saved::Tensor(s);
                    }
                    y
                }
                Op::Softmax2d => {
                    if !matches!(x.shape().len(), 3 | 4) {
                        return Err(invalid("Softmax2d requires CHW or NCHW"));
                    }
                    x.softmax64(axis(x, -3)?, false, false)?
                }
                Op::Softmax(d, log, neg) => x.softmax64(axis(x, *d)?, *log, *neg)?,
                Op::MaskedSoftmax => x.probability64(axis(x, -1)?, 2, false)?,
                Op::Point(code, a, b) => x.point(*code, x, *a, *b)?,
                Op::Grid(m) => m.apply(x, y(), None)?,
                Op::Spatial(m) => m.forward(x, &mut history)?,
                Op::Stack(frames) => sequence::stack(&values, frames)?,
                Op::Choose => x.choose64(y(), &values[step.z.unwrap()])?,
                Op::Rows(row) => row.run(x, None, None)?,
                Op::Binary(code) => x.binary(*code, y())?,
                Op::Matrix => x.matmul64(y())?,
                op @ (Op::Half(..)
                | Op::Channels
                | Op::Reduce(..)
                | Op::Transpose(..)
                | Op::Reshape(..)
                | Op::Shape(_)
                | Op::Flatten(..)
                | Op::Select(..)
                | Op::Narrow(..)
                | Op::Concat(..)
                | Op::Unsqueeze(..)
                | Op::Squeeze(..)) => op.layout(x, step.y.map(|i| &values[i]))?,
                Op::Detach => x.clone(),
                Op::Mse => x.mse_seed(y())?.0,
            };
            values.push(out);
            saved.push(history);
        }
        for &(i, n) in &self.lengths {
            if i >= inputs.len() && values[i].shape().first() != Some(&n) {
                return Err(invalid("F64 stream length differs from unrolled graph"));
            }
        }
        for &(initial, next) in &self.state_shapes {
            if values[initial].shape() != values[next].shape() {
                return Err(invalid("F64 recurrent state shape changed"));
            }
        }
        Ok(Tape { values, saved })
    }
    fn seeded(&self, tape: &Tape, seeds: &[V]) -> Result<Gradients> {
        if seeds.len() != self.outputs.len() {
            return Err(invalid("F64 output seed count mismatch"));
        }
        let mut adj = vec![None; tape.values.len()];

        for (&i, s) in self.outputs.iter().zip(seeds) {
            s.check(&self.gpu)?;
            if s.shape() != tape.values[i].shape() {
                return Err(invalid("F64 seed shape mismatch"));
            }
            add(&mut adj[i], s.clone())?;
        }
        Ok(Gradients {
            inputs: adj,
            weights: vec![None; self.params.len()],
            boundaries: vec![],
        })
    }

    // Inputs is the slot adjoint workspace until the reverse sweep completes.
    fn backward(&self, tape: &Tape, seeds: &[V]) -> Result<Gradients> {
        let mut g = self.seeded(tape, seeds)?;
        for j in (0..self.steps.len()).rev() {
            if let Some(dy) = g.inputs[self.inputs + j].take() {
                self.pullback(tape, j, dy, &mut g, true)?;
            }
        }
        g.inputs.truncate(self.inputs);
        Ok(g)
    }

    fn pullback(
        &self,
        tape: &Tape,
        j: usize,
        dy: V,
        g: &mut Gradients,
        keep_weights: bool,
    ) -> Result<()> {
        let Gradients {
            inputs: adj,
            weights,
            boundaries,
        } = g;
        let step = &self.steps[j];
        let idx = self.inputs + j;
        let x = &tape.values[step.x];
        let out = &tape.values[idx];
        let requested = |i: usize| {
            keep_weights
                && self.kernels[step.kernel]
                    .slots
                    .get(i)
                    .is_some_and(|&slot| self.active[slot])
        };
        let mut param = |k: usize, g: V| {
            let slot = self.kernels[step.kernel].slots[k];
            if requested(k) {
                add(&mut weights[slot], g)
            } else {
                Ok(())
            }
        };
        let dx = match &self.kernels[step.kernel].op {
            Op::Flow(_) => {
                let Saved::Flow(d) = &tape.saved[j] else {
                    unreachable!()
                };
                let i = step.y.unwrap();
                add(
                    &mut adj[i],
                    dy.binary(10, &d[1])?.fold_to(tape.values[i].shape())?,
                )?;
                dy.binary(10, &d[0])?
            }
            Op::Local(block) => {
                if let Saved::Recurrent(trace) = &tape.saved[j] {
                    let (dx, dw) = trace.backward(x, &dy)?;
                    for (i, v) in dw.into_iter().enumerate() {
                        param(i, v)?;
                    }
                    return add(&mut adj[step.x], dx);
                }
                let Saved::Local(trace) = &tape.saved[j] else {
                    unreachable!()
                };
                let nested = trace.plan.backward(&trace.tape, &[dy])?;
                return block.scatter(step, nested, adj, &mut param);
            }
            Op::Weight(_) => return param(0, dy),
            Op::Linear(w, _) => {
                let g = dy.matrix()?;
                if requested(0) {
                    param(0, g.mm(&x.matrix()?, true, false, None)?)?;
                }
                if requested(1) {
                    param(1, g.reduce(0, false, false)?)?;
                }
                g.mm(w, false, false, None)?.reshape(x.shape())?
            }
            Op::Flex(m) => {
                let (dx, dw) = m.backward(x, &dy)?;
                for (i, w) in dw.into_iter().enumerate() {
                    param(i, w)?;
                }
                dx
            }
            Op::Cable(h) => {
                let Saved::Cable(state) = &tape.saved[j] else {
                    unreachable!()
                };
                let (layout, pass) = state.as_ref();
                let seed = layout.convert(&dy, if h.source().is_rate() { 3 } else { 0 })?;
                let g = pass.backward(&seed, None)?;
                boundaries.push(g.grad_initial);
                for (k, v) in std::iter::once(g.grad_channels)
                    .chain(g.grad_synapse_log_gains)
                    .chain(g.grad_geometry_log_gains)
                    .enumerate()
                {
                    param(k, v)?;
                }
                layout.convert(&g.grad_input, 1)?
            }
            Op::Conv(c) => {
                let Saved::Tensor(padded) = &tape.saved[j] else {
                    unreachable!()
                };
                let active = std::array::from_fn(requested);
                let (dx, dw, db) = c.backward(x.shape(), padded, &dy, active)?;
                if let Some(dw) = dw {
                    param(0, dw)?;
                }
                if let Some(db) = db {
                    param(1, db)?;
                }
                dx
            }
            Op::Embedding(e) => {
                if requested(0) {
                    param(0, e.weight_grad(x, &dy)?)?;
                }
                return Ok(());
            }
            Op::Norm(n) => {
                let Saved::Norm(s) = &tape.saved[j] else {
                    unreachable!()
                };
                n.reverse(x, s, &dy, None, std::array::from_fn(requested), &mut param)?
            }
            Op::Random(_) => {
                if let Saved::Tensor(s) = &tape.saved[j] {
                    dy.binary(10, s)?
                } else {
                    dy
                }
            }
            Op::Softmax2d => out.softmax_grad64(axis(x, -3)?, &dy, false, false)?,
            Op::Softmax(d, log, neg) => out.softmax_grad64(axis(x, *d)?, &dy, *log, *neg)?,
            Op::MaskedSoftmax => out.softmax_grad64(axis(x, -1)?, &dy, false, false)?,
            Op::Channels => dy.reshape(x.shape())?,
            Op::Half(d, right) => {
                let i = axis(x, *d)?;
                dy.scatter64(x.shape(), i, if *right { dy.shape()[i] } else { 0 })?
            }
            Op::Point(code, a, b) => {
                let v = if matches!(*code, 1 | 2 | 6 | 7) {
                    out
                } else {
                    x
                };
                v.point(code + 16, &dy, *a, *b)?
            }
            Op::Stack(frames) => {
                for (t, &slot) in frames.iter().enumerate() {
                    add(
                        &mut adj[slot],
                        dy.narrow64(0, t, 1)?.reshape(tape.values[slot].shape())?,
                    )?;
                }
                return Ok(());
            }
            Op::Choose => {
                let no = step.z.unwrap();
                let yes = step.y.unwrap();
                // Mask is a predicate. Gradients flow through the chosen branches only.
                add(
                    &mut adj[yes],
                    x.binary(15, &dy)?.fold_to(tape.values[yes].shape())?,
                )?;
                add(
                    &mut adj[no],
                    x.binary(13, &dy)?.fold_to(tape.values[no].shape())?,
                )?;
                return Ok(());
            }
            Op::Rows(row) => row.run(x, None, Some(&dy))?,
            Op::Binary(_) | Op::Matrix | Op::Mse => {
                let i = step.y.unwrap();
                let y = &tape.values[i];
                let (l, r) = match &self.kernels[step.kernel].op {
                    Op::Binary(8) => (dy.clone(), dy),
                    Op::Binary(9) => (dy.clone(), dy.scaled(-1.)?),
                    Op::Binary(10) => (dy.binary(10, y)?, dy.binary(10, x)?),
                    Op::Binary(11) => {
                        let dx = dy.binary(11, y)?;
                        let db = dx.binary(12, out)?;
                        (dx, db)
                    }
                    Op::Binary(code) => (
                        dy.binary(10, &x.point(*code, y, 1., 0.)?)?,
                        dy.binary(10, &x.point(*code, y, 2., 0.)?)?,
                    ),
                    Op::Matrix => x.matmul_grad(y, &dy)?,
                    Op::Mse => {
                        let g = x
                            .binary(9, y)?
                            .binary(10, &dy)?
                            .scaled(2. / x.numel() as f64)?;
                        (g.clone(), g.scaled(-1.)?)
                    }
                    _ => unreachable!(),
                };
                add(&mut adj[i], r.fold_to(y.shape())?)?;
                l.fold_to(x.shape())?
            }
            Op::Grid(m) => {
                let i = step.y.unwrap();
                let (gx, gg) = m.reverse(x, &tape.values[i], &dy, None)?;
                add(&mut adj[i], gg)?;
                gx
            }
            Op::Spatial(m) => m.reverse(x, &dy, &tape.saved[j])?,
            Op::Reduce(d, _, m) => dy.expand_grad(x.shape(), axis(x, *d)?, *m)?,
            Op::Transpose(i, j) => dy.swap(*i, *j)?,
            Op::Select(d, i) => {
                let a = axis(x, *d)?;
                let start = normalize(*i, x.shape()[a])?;
                if step.x < self.streams {
                    if adj[step.x].is_none() {
                        adj[step.x] = Some(V::allocate(&self.gpu, x.shape())?);
                    }
                    dy.transfer64(adj[step.x].as_ref().unwrap(), a, start, true)?;
                    return Ok(());
                }
                dy.scatter64(x.shape(), a, start)?
            }
            Op::Narrow(d, start, _) => dy.scatter64(x.shape(), *d, *start)?,
            Op::Concat(d) => {
                let i = step.y.unwrap();
                let n = x.shape()[*d];
                add(&mut adj[i], dy.narrow64(*d, n, tape.values[i].shape()[*d])?)?;
                dy.narrow64(*d, 0, n)?
            }
            Op::Shape(F::Flip(ds)) => dy.flip(ds)?,
            Op::Shape(F::Roll(s, d)) => dy.roll_impl(s, d, true)?,
            Op::Shape(F::Tile(_) | F::Repeat(_)) => x.repeat_vjp(&dy)?,
            Op::Shape(F::Rot90(k, d)) => dy.rot90(-k.rem_euclid(4), *d)?,
            Op::Shape(F::Diff(n, d)) => dy.differences(*n, *d, true)?,
            Op::Shape(F::RepeatInterleave(n, d)) => x.interleave_vjp(&dy, *n, *d)?,
            Op::Shape(F::Tril(k)) => dy.tril(*k)?,
            Op::Shape(F::Triu(k)) => dy.triu(*k)?,
            Op::Shape(F::Diagonal(k, a, b)) => dy.diagonal_scatter(x.shape(), *k, *a, *b)?,
            Op::Shape(F::DiagEmbed(k, a, b)) => dy.diagonal(*k, *a, *b)?,
            Op::Shape(F::SplitHeads(_)) => Op::Shape(F::MergeHeads).layout(&dy, None)?,
            Op::Shape(F::MergeHeads) => {
                Op::Shape(F::SplitHeads(x.shape()[x.shape().len() - 3])).layout(&dy, None)?
            }
            Op::Shape(F::Expand(_)) => dy.fold_to(x.shape())?,
            Op::Shape(F::Sequence(n, _)) if x.shape().len() == *n => dy.reduce(1, false, false)?,
            Op::Shape(F::Permute(axes)) => {
                let mut inverse = vec![0; axes.len()];
                for (i, &j) in axes.iter().enumerate() {
                    inverse[j] = i;
                }
                dy.permute64(&inverse)?
            }
            Op::Shape(_) | Op::Reshape(_) | Op::Flatten(_) | Op::Squeeze(_) | Op::Unsqueeze(_) => {
                dy.reshape(x.shape())?
            }
            Op::Detach => return Ok(()),
        };
        add(&mut adj[step.x], dx)?;
        Ok(())
    }

    fn input_at(&self, i: usize, x: &Tensor) -> Result<V> {
        if self
            .steps
            .iter()
            .any(|s| s.x == i && matches!(self.kernels[s.kernel].op, Op::Embedding(_)))
        {
            self.gpu.tokens_f64(x)
        } else {
            self.gpu.upload_cable_f64(x)
        }
    }
    pub(crate) fn upload_input(&self, x: &Tensor) -> Result<V> {
        self.input_at(0, x)
    }
    fn upload_inputs(&self, data: &[&Tensor]) -> Result<Vec<V>> {
        data.iter()
            .enumerate()
            .map(|(i, t)| self.input_at(i, t))
            .collect()
    }
    fn upload(&self, data: &[&Tensor]) -> Result<Vec<V>> {
        data.iter().map(|x| self.gpu.upload_cable_f64(x)).collect()
    }
    pub(crate) fn validate_edit_inputs(&self, x: &[&Tensor]) -> Result<()> {
        let inputs = self.upload_inputs(x)?;
        self.gpu
            .capture(|| self.forward(&inputs, false).map(drop))
            .map(drop)
    }
    fn prediction_output(&self, x: &V) -> Result<V> {
        let [out] = self.outputs[..] else {
            return Err(invalid("use forward_multi for multiple outputs"));
        };
        let mut tape = self.forward(std::slice::from_ref(x), false)?;
        Ok(tape.values.swap_remove(out))
    }

    fn predict_host(&self, x: &Tensor, batches: Option<&[Tensor]>) -> Result<Tensor> {
        self.host
            .predict_group(&self.gpu, x, batches, self.steps.len() == 1, |input| {
                self.prediction_output(input)
            })
    }

    pub(crate) fn predict(&self, x: &Tensor) -> Result<Tensor> {
        if self.can_bind_predictions(x.dtype()) {
            return self.predict_host(x, None);
        }
        self.predict_prepared(&self.upload_input(x)?)
    }

    pub(crate) fn predict_async(&self, x: &Tensor) -> Result<crate::GpuReadback> {
        if self.can_bind_predictions(x.dtype()) {
            return self
                .host
                .predict_async(&self.gpu, x, |input| self.prediction_output(input));
        }
        self.predict_prepared_async(&self.upload_input(x)?)
    }

    pub(crate) fn predict_prepared(&self, x: &V) -> Result<Tensor> {
        self.predict_prepared_async(x)?.wait()
    }

    fn predict_prepared_async(&self, x: &V) -> Result<crate::GpuReadback> {
        if let Some(scan) = self.scan {
            return self
                .expand(scan, std::iter::once(x.shape()))?
                .predict_prepared_async(x);
        }
        self.gpu.compute_host_async(|| self.prediction_output(x))
    }

    pub(crate) fn forward_multi(&self, x: &[&Tensor]) -> Result<Vec<Tensor>> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.forward_multi(x);
        }
        let inputs = self.upload_inputs(x)?;
        let (encoder, tape) = self.gpu.capture(|| self.forward(&inputs, false))?;
        let ys = self
            .outputs
            .iter()
            .map(|&i| &tape.values[i])
            .collect::<Vec<_>>();
        self.gpu.download_after(Some(encoder), &ys)
    }
    pub(crate) fn vjp(&self, x: &[&Tensor], seeds: &[&Tensor]) -> Result<ModelGradients> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.vjp(x, seeds);
        }
        self.check_flags()?;
        let inputs = self.upload_inputs(x)?;
        let seeds = self.upload(seeds)?;
        let (encoder, (tape, g)) = self.gpu.capture(|| {
            let tape = self.forward(&inputs, true)?;
            let grad = self.backward(&tape, &seeds)?;
            Ok((tape, grad))
        })?;
        self.download_gradients(encoder, &tape, g)
    }
    fn download_gradients(
        &self,
        encoder: CommandEncoder,
        tape: &Tape,
        g: Gradients,
    ) -> Result<ModelGradients> {
        let tensors = self
            .outputs
            .iter()
            .map(|&i| &tape.values[i])
            .chain(g.inputs.iter().flatten())
            .chain(g.weights.iter().flatten())
            .collect::<Vec<_>>();
        let mut downloaded = self
            .gpu
            .download_after(Some(encoder), &tensors)?
            .into_iter();
        let outputs = downloaded.by_ref().take(self.outputs.len()).collect();
        let mut unpack = |t: Option<V>| t.and_then(|_| downloaded.next());
        let inputs = g.inputs.into_iter().map(&mut unpack).collect();
        let parameters = self
            .params
            .iter()
            .map(Tensor::id)
            .zip(g.weights.into_iter().map(unpack))
            .collect();
        Ok(ModelGradients {
            outputs,
            inputs,
            parameters,
        })
    }
    fn train(
        &mut self,
        inputs: &[V],
        target: Target64<'_>,
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<Option<f64>> {
        self.train_with(inputs, target, BoundUpdate::Standard(lr, adam))
    }

    fn train_with(
        &mut self,
        inputs: &[V],
        target: Target64<'_>,
        update: BoundUpdate<'_>,
    ) -> Result<Option<f64>> {
        if let Some(scan) = self.scan {
            let mut plan = self.expand(scan, inputs.iter().map(V::shape))?;
            let value = plan.train_with(inputs, target, update)?;
            // All expanded steps use the original kernels and optimizer slots.
            // Only weight handles change after a successful update.
            for (dst, src) in self.kernels.iter_mut().zip(plan.kernels) {
                *dst = src;
            }
            return Ok(value);
        }
        self.check_active()?;
        if let BoundUpdate::Grouped(opt) = &update {
            opt.check_model64(self)?;
        }
        // Restore RNG streams and running statistics if the update is rejected.
        let mut backups = vec![];
        let (g, loss) = self.gpu.segment(|| {
            for k in &self.kernels {
                let state = match &k.op {
                    Op::Embedding(e) => e.mutable_state(),
                    Op::Norm(n) => n.mutable_state(),
                    Op::Spatial(m) => m.stream(),
                    op => op.random().map(|r| r.stream()),
                };
                if let Some(state) = state {
                    let snapshot = self.gpu.allocate(&[state.size() as usize / 4])?;
                    self.gpu.record(|enc| {
                        enc.copy_buffer_to_buffer(state, 0, &snapshot.buffer, 0, state.size());
                        Ok(())
                    })?;
                    backups.push((state, snapshot));
                }
            }
            let tape = self.forward(inputs, true)?;
            if let Target64::Custom(objective) = target {
                let outputs = self
                    .outputs
                    .iter()
                    .map(|&i| tape.values[i].isolated_view())
                    .collect::<Vec<_>>();
                let (loss, seeds) = objective(&outputs)?;
                loss.check(&self.gpu)?;
                if loss.numel() != 1
                    || loss.tokens.is_some()
                    || seeds.iter().any(|s| s.tokens.is_some())
                {
                    return Err(invalid(
                        "F64 objective requires a scalar loss and floating output gradients",
                    ));
                }
                return Ok((self.backward(&tape, &seeds)?, Some(loss)));
            }
            if let Target64::External(seeds) = target {
                return Ok((self.backward(&tape, seeds)?, None));
            }
            let [i] = self.outputs[..] else {
                return Err(invalid("F64 loss requires a single output"));
            };
            let out = &tape.values[i];
            let (loss, seed) = match target {
                Target64::Mse(t) => out.mse_seed(t)?,
                Target64::Classes(t, max) => out.class_seed(t, max)?,
                Target64::Objective => {
                    if out.numel() != 1 {
                        return Err(invalid("expected a scalar F64 objective"));
                    }
                    (
                        out.clone(),
                        self.gpu
                            .upload_cable_f64(&Tensor::full(out.shape(), 1., DType::F64)?)?,
                    )
                }
                _ => unreachable!(),
            };
            Ok((self.backward(&tape, &[seed])?, Some(loss)))
        })?;
        let validate = g.inputs.iter().flatten().chain(&g.boundaries);
        let (next, value) = match update {
            BoundUpdate::Standard(lr, adam) => {
                let check = loss.as_ref().map_or(UpdateCheck::Checked, UpdateCheck::Mse);
                let grads = g.weights.iter().map(Option::as_ref).collect::<Vec<_>>();
                train64::update64(
                    &self.gpu,
                    &self.weights(),
                    &grads,
                    lr,
                    adam,
                    check,
                    validate.chain(g.weights.iter().flatten()),
                )
                .map(|(next, value)| (Some(next), value))
            }
            // Grouped optimizers write through the existing parameter handles.
            BoundUpdate::Grouped(opt) => loss
                .as_ref()
                .ok_or_else(|| invalid("grouped training needs a scalar objective"))
                .and_then(|loss| opt.commit_graph64(&g.weights, loss, validate))
                .map(|value| (None, Some(value))),
        }
        .or_else(|err| {
            if !backups.is_empty() {
                self.gpu.record(|enc| {
                    for (state, backup) in backups {
                        enc.copy_buffer_to_buffer(&backup.buffer, 0, state, 0, state.size());
                    }
                    Ok(())
                })?;
            }
            Err(err)
        })?;
        if let Some(next) = next {
            self.install_weights(&next);
        }
        Ok(value)
    }

    pub(crate) fn optimize_with_loss(
        &mut self,
        optimizer: &mut crate::GpuOptimizer<V>,
        inputs: &[&V],
        objective: impl FnOnce(&[V]) -> Result<crate::losses::double::Objective>,
    ) -> Result<f64> {
        self.device_objective(inputs, objective, BoundUpdate::Grouped(optimizer))
    }

    fn device_objective(
        &mut self,
        inputs: &[&V],
        objective: impl FnOnce(&[V]) -> Result<crate::losses::double::Objective>,
        update: BoundUpdate<'_>,
    ) -> Result<f64> {
        let inputs = inputs.iter().copied().cloned().collect::<Vec<_>>();
        for x in &inputs {
            x.check(&self.gpu)?;
        }
        self.train_with(&inputs, Target64::Custom(Box::new(objective)), update)?
            .ok_or_else(|| invalid("missing F64 device objective"))
    }

    pub(crate) fn optimize_prepared(
        &mut self,
        optimizer: &mut crate::GpuOptimizer<V>,
        x: &V,
        target: &V,
        classes: Option<usize>,
    ) -> Result<f64> {
        let objective = match classes {
            Some(max) if self.can_classify() => Target64::Classes(target, max),
            Some(_) => {
                return Err(invalid(
                    "F64 classification requires one input and one output",
                ));
            }
            None => Target64::Mse(target),
        };
        self.train_with(
            std::slice::from_ref(x),
            objective,
            BoundUpdate::Grouped(optimizer),
        )?
        .ok_or_else(|| invalid("missing F64 loss"))
    }

    pub(crate) fn step_with_loss(
        &mut self,
        inputs: &[&V],
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
        objective: impl FnOnce(&[V]) -> Result<crate::losses::double::Objective>,
    ) -> Result<f64> {
        self.device_objective(inputs, objective, BoundUpdate::Standard(lr, adam))
    }
    pub(crate) fn step_gradients(
        &mut self,
        inputs: &[&Tensor],
        seeds: &[&Tensor],
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<()> {
        self.train(
            &self.upload_inputs(inputs)?,
            Target64::External(&self.upload(seeds)?),
            lr,
            adam,
        )
        .map(drop)
    }
    pub(crate) fn step_objective(
        &mut self,
        inputs: &[&Tensor],
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<f64> {
        self.train(&self.upload_inputs(inputs)?, Target64::Objective, lr, adam)?
            .ok_or_else(|| invalid("missing F64 objective"))
    }
    pub(crate) fn train_mse(
        &mut self,
        x: &V,
        target: &V,
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<f64> {
        self.train(std::slice::from_ref(x), Target64::Mse(target), lr, adam)?
            .ok_or_else(|| invalid("missing F64 loss"))
    }
    pub(crate) fn train_classes(
        &mut self,
        x: &V,
        target: &V,
        max: usize,
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<f64> {
        if !self.can_classify() {
            return Err(invalid(
                "F64 classification requires one input and one output",
            ));
        }
        self.train(
            std::slice::from_ref(x),
            Target64::Classes(target, max),
            lr,
            adam,
        )?
        .ok_or_else(|| invalid("missing F64 cross entropy"))
    }
}

fn axis(x: &V, d: isize) -> Result<usize> {
    normalize(d, x.shape().len())
}
fn normalize(d: isize, n: usize) -> Result<usize> {
    let rank = n as isize;
    let i = if d < 0 { d + rank } else { d };
    if !(0..rank).contains(&i) {
        return Err(invalid("F64 axis or index out of range"));
    }
    Ok(i as usize)
}

fn add(slot: &mut Option<V>, delta: V) -> Result<()> {
    *slot = Some(if let Some(prior) = slot.take() {
        prior.binary(8, &delta)?
    } else {
        delta
    });
    Ok(())
}

// Read a VJP in binding-sized chunks, synchronizing once for typical models.
pub(super) fn download(gpu: &Gpu, values: &[&V]) -> Result<Vec<Tensor>> {
    gpu.download_after(None, values)
}
