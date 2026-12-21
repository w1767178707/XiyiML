//! A natively double-precision tape for sequential models, recurrent graphs and HH compositions.
//! The same compiled plan handles sequential models, explicit DAGs and shared layers.
use super::*;
mod compile;
mod higher;
use crate::GpuRegistry;
use crate::accelerate::LayerId;
use std::collections::HashMap;
mod sequence;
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
    Weight(V),
    Linear(V, Option<V>),
    Conv(Box<conv64::Conv>),
    Cable(Box<GpuHhLayer64<'a>>),
    Point(usize, f64, f64),
    Binary(usize),
    Choose(usize),
    Stack(Vec<usize>),
    Matrix,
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

impl Op<'_> {
    // These linear transformations act identically on a primal and its tangent.
    fn layout(&self, x: &V, y: Option<&V>) -> Result<V> {
        Ok(match self {
            Op::Reduce(d, k, m) => x.reduce(axis(x, *d)?, *k, *m)?,
            Op::Transpose(i, j) => x.swap(*i, *j)?,
            Op::Reshape(shape) => x.reshape(&map::inferred_shape(x.numel(), shape)?)?,
            Op::Shape(f) => match f {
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
    kernel: usize,
}

#[derive(Debug, Clone)]
struct Kernel<'a> {
    op: Op<'a>,
    slots: Vec<usize>,
}

impl Kernel<'_> {
    fn weights(&self) -> Vec<&V> {
        match &self.op {
            Op::Weight(w) => vec![w],
            Op::Linear(w, b) => std::iter::once(w).chain(b).collect(),
            Op::Conv(c) => std::iter::once(&c.weight).chain(&c.bias).collect(),
            Op::Cable(m) => m.cell.parameters(),
            _ => Vec::new(),
        }
    }
    fn replace(&mut self, values: &[V]) {
        let mut v = self.slots.iter().map(|&i| values[i].clone());
        match &mut self.op {
            Op::Weight(w) => *w = v.next().unwrap(),
            Op::Linear(w, b) => {
                *w = v.next().unwrap();
                *b = v.next();
            }
            Op::Conv(c) => {
                c.weight = v.next().unwrap();
                c.bias = v.next();
            }
            Op::Cable(layer) => layer.cell.replace_parameters(v),
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Model64<'a> {
    gpu: Gpu,
    source: &'a dyn Module,
    params: Vec<Tensor>,
    active: Vec<bool>,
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

struct Tape {
    values: Vec<V>,
    saved: Vec<Saved>,
}

enum Saved {
    None,
    Cable(Box<(Layout, Pass)>),
    Tensor(V),
}
struct Gradients {
    inputs: Vec<Option<V>>,
    weights: Vec<Option<V>>,
    boundaries: Vec<V>,
}

enum Target64<'a> {
    Mse(&'a V),
    Classes(&'a V, usize),
    External(&'a [V]),
    Objective,
}

impl<'a> Model64<'a> {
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
        let mut bound = Self {
            source: model,
            gpu: gpu.clone(),
            params: vec![],
            active: vec![],
            steps: vec![],
            kernels: vec![],
            shared: HashMap::new(),
            lengths: vec![],
            state_shapes: vec![],
            scan: None,
            streams: 0,
            inputs: 1,
            outputs: vec![],
        };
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
        self.steps.push(Step { x, y, kernel });
        Ok(self.inputs + self.steps.len() - 1)
    }
    fn weights(&self) -> Vec<&V> {
        let mut values = vec![None; self.params.len()];
        for step in &self.kernels {
            for (&i, w) in step.slots.iter().zip(step.weights()) {
                values[i] = Some(w);
            }
        }
        values.into_iter().map(Option::unwrap).collect()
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
            Some(m)
        } else {
            None
        }
    }
    pub(crate) fn can_classify(&self) -> bool {
        self.inputs == 1 && self.outputs.len() == 1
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
            if let Op::Random(r) = &k.op {
                r.sync(&self.gpu)?;
            }
        }
        let values = download(&self.gpu, &self.weights())?;
        for (p, value) in self.params.iter().zip(values) {
            p.assign(&value.data())?;
        }
        Ok(())
    }
    fn forward(&self, inputs: &[V], training: bool) -> Result<Tape> {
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
                Op::Random(r) => {
                    let (y, s) = r.sample(x)?;
                    if let Some(s) = s {
                        history = Saved::Tensor(s);
                    }
                    y
                }
                Op::Point(code, a, b) => x.point(*code, x, *a, *b)?,
                Op::Stack(frames) => sequence::stack(&values, frames)?,
                Op::Choose(no) => x.choose64(y(), &values[*no])?,
                Op::Binary(code) => x.binary(*code, y())?,
                Op::Matrix => x.matmul64(y())?,
                op @ (Op::Reduce(..)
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
            Op::Random(_) => {
                if let Saved::Tensor(s) = &tape.saved[j] {
                    dy.binary(10, s)?
                } else {
                    dy
                }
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
            Op::Choose(no) => {
                let yes = step.y.unwrap();
                // Mask is a predicate. Gradients flow through the chosen branches only.
                add(
                    &mut adj[yes],
                    x.binary(16, &dy)?.fold(tape.values[yes].shape())?,
                )?;
                add(
                    &mut adj[*no],
                    x.binary(13, &dy)?.fold(tape.values[*no].shape())?,
                )?;
                return Ok(());
            }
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
                add(&mut adj[i], r.fold(y.shape())?)?;
                l.fold(x.shape())?
            }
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
            Op::Shape(F::SplitHeads(_)) => Op::Shape(F::MergeHeads).layout(&dy, None)?,
            Op::Shape(F::MergeHeads) => {
                Op::Shape(F::SplitHeads(x.shape()[x.shape().len() - 3])).layout(&dy, None)?
            }
            Op::Shape(F::Expand(_)) => dy.fold(x.shape())?,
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

    fn upload(&self, data: &[&Tensor]) -> Result<Vec<V>> {
        data.iter().map(|x| self.gpu.upload_cable_f64(x)).collect()
    }
    pub(crate) fn validate_edit_inputs(&self, x: &[&Tensor]) -> Result<()> {
        let inputs = self.upload(x)?;
        self.gpu
            .capture(|| self.forward(&inputs, false).map(drop))
            .map(drop)
    }
    pub(crate) fn predict(&self, x: &Tensor) -> Result<Tensor> {
        self.predict_prepared(&self.gpu.upload_cable_f64(x)?)
    }
    pub(crate) fn predict_prepared(&self, x: &V) -> Result<Tensor> {
        if let Some(scan) = self.scan {
            return self
                .expand(scan, std::iter::once(x.shape()))?
                .predict_prepared(x);
        }
        let [out] = self.outputs[..] else {
            return Err(invalid("use forward_multi for multiple outputs"));
        };
        self.gpu
            .segment(|| Ok(self.forward(std::slice::from_ref(x), false)?.values[out].clone()))?
            .to_cpu()
    }
    pub(crate) fn forward_multi(&self, x: &[&Tensor]) -> Result<Vec<Tensor>> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.forward_multi(x);
        }
        let inputs = self.upload(x)?;
        let tape = self.gpu.segment(|| self.forward(&inputs, false))?;
        let ys = self
            .outputs
            .iter()
            .map(|&i| &tape.values[i])
            .collect::<Vec<_>>();
        download(&self.gpu, &ys)
    }
    pub(crate) fn vjp(&self, x: &[&Tensor], seeds: &[&Tensor]) -> Result<ModelGradients> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.vjp(x, seeds);
        }
        self.check_flags()?;
        let inputs = self.upload(x)?;
        let seeds = self.upload(seeds)?;
        let (tape, g) = self.gpu.segment(|| {
            let tape = self.forward(&inputs, true)?;
            let grad = self.backward(&tape, &seeds)?;
            Ok((tape, grad))
        })?;
        self.download_gradients(&tape, g)
    }
    fn download_gradients(&self, tape: &Tape, g: Gradients) -> Result<ModelGradients> {
        let tensors = self
            .outputs
            .iter()
            .map(|&i| &tape.values[i])
            .chain(g.inputs.iter().flatten())
            .chain(g.weights.iter().flatten())
            .collect::<Vec<_>>();
        let mut downloaded = download(&self.gpu, &tensors)?.into_iter();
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
        if let Some(scan) = self.scan {
            let mut plan = self.expand(scan, inputs.iter().map(V::shape))?;
            let value = plan.train(inputs, target, lr, adam)?;
            // All expanded steps use the original kernels and optimizer slots.
            // Only weight handles change after a successful update.
            for (dst, src) in self.kernels.iter_mut().zip(plan.kernels) {
                *dst = src;
            }
            return Ok(value);
        }
        self.check_active()?;
        // A rejected update must not consume the next minibatch's draws.
        let mut backups = vec![];
        let (g, loss) = self.gpu.segment(|| {
            for k in &self.kernels {
                if let Op::Random(r) = &k.op {
                    let snapshot = self.gpu.allocate(&[2])?;
                    self.gpu.record(|enc| {
                        enc.copy_buffer_to_buffer(r.stream(), 0, &snapshot.buffer, 0, 8);
                        Ok(())
                    })?;
                    backups.push((r.stream(), snapshot));
                }
            }
            let tape = self.forward(inputs, true)?;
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
        let check = loss.as_ref().map_or(UpdateCheck::Checked, UpdateCheck::Mse);
        let validate = g
            .inputs
            .iter()
            .flatten()
            .chain(g.weights.iter().flatten())
            .chain(&g.boundaries);
        let grads = g.weights.iter().map(Option::as_ref).collect::<Vec<_>>();
        let (next, value) = train64::update64(
            &self.gpu,
            &self.weights(),
            &grads,
            lr,
            adam,
            check,
            validate,
        )
        .or_else(|err| {
            if !backups.is_empty() {
                self.gpu.record(|enc| {
                    for (stream, backup) in backups {
                        enc.copy_buffer_to_buffer(&backup.buffer, 0, stream, 0, 8);
                    }
                    Ok(())
                })?;
            }
            Err(err)
        })?;
        for step in &mut self.kernels {
            step.replace(&next);
        }
        Ok(value)
    }
    pub(crate) fn step_gradients(
        &mut self,
        inputs: &[&Tensor],
        seeds: &[&Tensor],
        lr: f64,
        adam: Option<&mut GpuCableAdam64>,
    ) -> Result<()> {
        self.train(
            &self.upload(inputs)?,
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
        self.train(&self.upload(inputs)?, Target64::Objective, lr, adam)?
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
fn download(gpu: &Gpu, values: &[&V]) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(values.len());
    let mut begin = 0;
    while begin < values.len() {
        let mut size = 0;
        let mut end = begin;
        while end < values.len() && size + values[end].buffer().size() <= gpu.0.limit {
            size += values[end].buffer().size();
            end += 1;
        }
        if begin == end {
            return Err(invalid("oversized F64 download"));
        }
        let group = &values[begin..end];
        gpu.readback(
            size,
            |enc, staging| {
                let mut offset = 0;
                for v in group {
                    let bytes = v.buffer().size();
                    enc.copy_buffer_to_buffer(v.buffer(), 0, staging, offset, bytes);
                    offset += bytes;
                }
            },
            |bytes| {
                let mut remaining: &[f64] = bytemuck::try_cast_slice(bytes).map_err(backend)?;
                for v in group {
                    let (data, tail) = remaining.split_at(v.numel());
                    out.push(Tensor::new(data.to_vec(), v.shape().to_vec())?);
                    remaining = tail;
                }
                Ok(())
            },
        )?;
        begin = end;
    }
    Ok(out)
}
