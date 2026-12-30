use super::{Calibration, Calibrator, Converted, Op, invalid};
use crate::{
    Result, Tensor,
    nn::{self, Module, Sequential},
};
use std::{
    any::Any,
    collections::HashSet,
    sync::atomic::{AtomicUsize, Ordering},
};

/// A value in one conversion graph. Reuse a handle for fan-out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Node {
    graph: usize,
    index: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Layer<'a> {
    Child(&'a Sequential, usize),
    Direct(&'a dyn Module, &'a dyn Any),
}
impl<'a> Layer<'a> {
    pub(super) fn get<T: Module + 'static>(self) -> Option<&'a T> {
        match self {
            Self::Child(parent, i) => parent.get_as(i),
            Self::Direct(_, typed) => typed.downcast_ref(),
        }
    }
    pub(super) fn module(self) -> &'a dyn Module {
        match self {
            Self::Child(parent, i) => parent.get(i).expect("registered child"),
            Self::Direct(layer, _) => layer,
        }
    }
}

#[derive(Debug)]
enum Operation<'a> {
    Apply(String, Layer<'a>),
    Add,
    External(super::external::FxOp),
    Concat(usize),
}
#[derive(Debug)]
struct Vertex<'a> {
    operation: Operation<'a>,
    sources: Vec<usize>,
}

/// Explicit single-input evaluation graph. Only ancestors of the requested
/// output participate. Each application of a shared module has its own
/// calibration and membrane state. Reusing a Node shares the result itself.
#[derive(Debug)]
pub struct ConversionGraph<'a> {
    id: usize,
    vertices: Vec<Vertex<'a>>,
    names: HashSet<String>,
}
impl Default for ConversionGraph<'_> {
    fn default() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            vertices: Vec::new(),
            names: HashSet::new(),
        }
    }
}
impl<'a> ConversionGraph<'a> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn input(&self) -> Node {
        Node {
            graph: self.id,
            index: 0,
        }
    }
    fn check(&self, node: Node) -> Result<usize> {
        if node.graph != self.id || node.index > self.vertices.len() {
            return Err(invalid("node belongs to a different conversion graph"));
        }
        Ok(node.index)
    }
    fn push(&mut self, operation: Operation<'a>, sources: Vec<usize>) -> Node {
        self.vertices.push(Vertex { operation, sources });
        Node {
            graph: self.id,
            index: self.vertices.len(),
        }
    }

    /// Apply an evaluation-mode layer or Sequential block without copying its weights.
    pub fn apply<M: Module + 'static>(
        &mut self,
        name: impl Into<String>,
        from: Node,
        layer: &'a M,
    ) -> Result<Node> {
        let input = self.check(from)?;
        let name = name.into();
        if name.is_empty() || name.contains('.') || !self.names.insert(name.clone()) {
            return Err(invalid("empty, dotted or duplicate conversion node name"));
        }
        Ok(self.push(
            Operation::Apply(name, Layer::Direct(layer, layer)),
            vec![input],
        ))
    }
    pub fn relu(&mut self, name: impl Into<String>, from: Node) -> Result<Node> {
        self.apply(name, from, &nn::Relu)
    }
    /// Residual addition follows Tensor::add broadcasting.
    pub fn add(&mut self, left: Node, right: Node) -> Result<Node> {
        Ok(self.push(Operation::Add, vec![self.check(left)?, self.check(right)?]))
    }
    /// Concatenate along a frame axis, excluding the streaming time dimension.
    pub fn concat(&mut self, inputs: &[Node], axis: usize) -> Result<Node> {
        if inputs.is_empty() {
            return Err(invalid("empty conversion graph concatenation"));
        }
        let sources = inputs
            .iter()
            .map(|&n| self.check(n))
            .collect::<Result<_>>()?;
        Ok(self.push(Operation::Concat(axis), sources))
    }

    pub(super) fn external(&mut self, op: super::external::FxOp, inputs: &[Node]) -> Result<Node> {
        let sources = inputs
            .iter()
            .map(|&n| self.check(n))
            .collect::<Result<_>>()?;
        Ok(self.push(Operation::External(op), sources))
    }

    fn visit<V>(
        &self,
        output: Node,
        input: V,
        mut apply: impl FnMut(&Operation<'a>, &[usize], &[V]) -> Result<V>,
    ) -> Result<V> {
        let end = self.check(output)?;
        let mut remap = vec![None; end + 1];
        remap[end] = Some(0);
        for (i, v) in self.vertices[..end].iter().enumerate().rev() {
            if remap[i + 1].is_some() {
                for &src in &v.sources {
                    remap[src] = Some(0);
                }
            }
        }
        let mut values = vec![input];
        for (i, v) in self.vertices[..end].iter().enumerate() {
            if remap[i + 1].is_some() {
                let sources: Vec<_> = v
                    .sources
                    .iter()
                    .map(|&n| remap[n].expect("ancestor"))
                    .collect();
                remap[i + 1] = Some(values.len());
                values.push(apply(&v.operation, &sources, &values)?);
            }
        }
        Ok(values.pop().expect("input or result"))
    }

    /// Evaluate the original unconverted net, retaining normal gradient behavior.
    pub fn forward(&self, output: Node, input: &Tensor) -> Result<Tensor> {
        self.visit(output, input.clone(), |operation, sources, values| {
            let first = &values[sources[0]];
            match operation {
                Operation::Apply(_, layer) => {
                    let layer = layer.module();
                    if layer.named_mode_states().iter().any(|(_, train)| *train) {
                        return Err(invalid("conversion graph expects evaluation mode"));
                    }
                    layer.forward(first)
                }
                Operation::External(op) => op.forward(|i| &values[sources[i]]),
                Operation::Add => first.add(&values[sources[1]]),
                Operation::Concat(axis) => Tensor::concat(
                    &sources
                        .iter()
                        .map(|&n| values[n].clone())
                        .collect::<Vec<_>>(),
                    *axis,
                ),
            }
        })
    }
    pub fn temporal(&self, output: Node) -> Result<super::transformer::TemporalGraph<'a>> {
        use super::transformer::{StageKind, TemporalGraph};
        let mut graph = TemporalGraph::new(1)?;
        let mut id = 0;
        self.visit(output, graph.input(0)?, |op, sources, values| {
            let x = values[sources[0]];
            id += 1;
            match op {
                Operation::Apply(name, layer) => graph.trace_layer(name.clone(), x, *layer),
                Operation::External(op) => {
                    let op = *op;
                    let args: Vec<_> = sources.iter().map(|&j| values[j]).collect();
                    graph.apply(format!(".fx{id}"), &args, StageKind::Other, move |v| {
                        op.forward(|i| &v[i])
                    })
                }
                Operation::Add => graph.add(format!(".add{id}"), x, values[sources[1]]),
                Operation::Concat(axis) => {
                    let axis = *axis;
                    let args: Vec<_> = sources.iter().map(|&j| values[j]).collect();
                    graph.apply(format!(".concat{id}"), &args, StageKind::Other, move |v| {
                        Tensor::concat(v, axis)
                    })
                }
            }
        })?;
        Ok(graph)
    }
    pub fn convert(
        &self,
        output: Node,
        samples: &Tensor,
        mode: Calibration,
    ) -> Result<Converted<'a>> {
        self.convert_batches(output, std::slice::from_ref(samples), mode, 1.)
    }
    pub fn convert_batches(
        &self,
        output: Node,
        batches: &[Tensor],
        mode: Calibration,
        momentum: f64,
    ) -> Result<Converted<'a>> {
        self.calibrator(output, mode, momentum)?
            .finish_with(batches)
    }

    pub fn calibrator(
        &self,
        output: Node,
        mode: Calibration,
        momentum: f64,
    ) -> Result<Calibrator<'a>> {
        Calibrator::new(mode, momentum, |net| {
            self.visit(output, 0, |operation, sources, values| {
                let src = |i: usize| values[sources[i]];
                match operation {
                    Operation::Apply(name, layer) => {
                        net.register(layer.module())?;
                        net.compile(*layer, name, src(0))
                    }
                    Operation::External(op) => Ok(net.emit(
                        Op::External(*op),
                        sources.iter().map(|&n| values[n]).collect(),
                    )),
                    Operation::Add => Ok(net.emit(Op::Add, vec![src(0), src(1)])),
                    Operation::Concat(axis) => Ok(net.emit(
                        Op::Concat(*axis),
                        sources.iter().map(|&n| values[n]).collect(),
                    )),
                }
            })
        })
    }
}
