//! Inline user definitions iteratively. Only an ancestor referring to itself
//! is a cycle. Separate calls to the same child share the parameter storage.
use super::*;
use crate::accelerate::{Leaf, layer_id, leaves, program_for};
use std::collections::HashSet;

struct Frame<'a> {
    graph: Option<ForwardGraph<'a>>,
    owner: Option<LayerId>,
    values: Vec<usize>,
    pending: Vec<Leaf<'a>>,
    next: usize,
}

impl<'a> Model64<'a> {
    pub(super) fn compile(
        &mut self,
        graph: Option<ForwardGraph<'a>>,
        root: Option<&'a dyn Any>,
        registry: Option<&GpuRegistry>,
    ) -> Result<Vec<usize>> {
        let mut pending = vec![];
        if let Some(any) = root {
            leaves(self.source, any, "", &mut pending);
            pending.reverse();
        }
        let mut stack = vec![Frame {
            graph,
            owner: None,
            values: (0..self.inputs).collect(),
            pending,
            next: 0,
        }];
        let mut active = HashSet::new();
        let mut declared = self
            .source
            .parameters()
            .iter()
            .map(Tensor::id)
            .collect::<HashSet<_>>();
        let mut weights = HashMap::new();
        loop {
            let frame = stack.last_mut().unwrap();
            if let Some(leaf) = frame.pending.pop() {
                let slot = frame.values.last_mut().unwrap();
                let id = layer_id(leaf.any);
                if active.contains(&id) {
                    return Err(invalid(format!(
                        "recursive F64 graph in {}",
                        leaf.module.module_type_name()
                    )));
                }
                let mut values = vec![*slot];
                let graph = if let Some(p) = program_for(&leaf)? {
                    p
                } else if let Some(out) = self.native(leaf.module, leaf.any, *slot)? {
                    *slot = out;
                    continue;
                } else if let Some(registry) = registry
                    && let Some((graph, params)) = registry.graph(&leaf)?
                {
                    let used = graph.consumers();
                    for (param, n) in params.into_iter().zip(used.into_iter().skip(1)) {
                        let key = param.id();
                        if !declared.contains(&key) {
                            return Err(invalid(
                                "registered graph parameter missing from F64 model",
                            ));
                        }
                        // A child can consume the parameter through its own layer.
                        values.push(if n == 0 {
                            *slot
                        } else if let Some(&i) = weights.get(&key) {
                            i
                        } else {
                            let value = self.gpu.upload_cable_f64(&param)?;
                            let i = self.push(*slot, None, Op::Weight(value), vec![param])?;
                            weights.insert(key, i);
                            i
                        });
                    }
                    graph
                } else {
                    return Err(invalid(format!(
                        "unsupported F64 module {} (provide forward_graph or register_graph)",
                        leaf.module.module_type_name()
                    )));
                };
                if graph.input_count() != values.len() || graph.output_indices().len() != 1 {
                    return Err(invalid(
                        "nested F64 layer needs a single input and output, use call_graph for multiple ports",
                    ));
                }
                active.insert(id);
                stack.push(Frame {
                    graph: Some(graph),
                    owner: Some(id),
                    values,
                    pending: vec![],
                    next: 0,
                });
                continue;
            }
            if let Some((left, right, op)) = frame
                .graph
                .as_ref()
                .and_then(|g| g.operations().get(frame.next))
            {
                frame.next += 1;
                let values = &mut frame.values;
                let x = values[*left];
                let y = right.map(|i| values[i]);
                let out = match op {
                    GraphOp::Layer(m, any) => {
                        leaves(*m, *any, "", &mut frame.pending);
                        frame.pending.reverse();
                        x
                    }
                    GraphOp::WherePositive { otherwise } => {
                        self.push(x, y, Op::Choose(values[*otherwise]), vec![])?
                    }
                    GraphOp::Detach => self.push(x, None, Op::Detach, vec![])?,
                    GraphOp::Function(f) => {
                        let op = match f {
                            F::Add => Op::Binary(8),
                            F::Sub => Op::Binary(9),
                            F::Mul => Op::Binary(10),
                            F::Div => Op::Binary(11),
                            F::Square => Op::Point(5, 0., 0.),
                            F::Exp => Op::Point(6, 0., 0.),
                            F::Sqrt => Op::Point(7, 0., 0.),
                            F::Neg => Op::Point(4, -1., 0.),
                            F::Affine(a, b) => Op::Point(4, *a, *b),
                            F::Select(d, i) => Op::Select(*d, *i),
                            F::Narrow(d, i, n) => Op::Narrow(*d, *i, *n),
                            F::Concat(d) => Op::Concat(*d),
                            F::Unsqueeze(d) => Op::Unsqueeze(*d),
                            F::Squeeze(d) => Op::Squeeze(*d),
                            F::ExpectRank(_)
                            | F::ExpectDim(..)
                            | F::ReshapeAs
                            | F::RestoreFrames
                            | F::FlattenRange(..)
                            | F::Sequence(..)
                            | F::Expand(_)
                            | F::SplitHeads(_)
                            | F::MergeHeads
                            | F::Permute(_) => Op::Shape(f.clone()),
                            F::Reshape(s) => Op::Reshape(s.clone()),
                            F::Transpose(i, j) => Op::Transpose(*i, *j),
                            F::Matmul => Op::Matrix,
                            F::Sum(d, keep) | F::Mean(d, keep) => {
                                Op::Reduce(*d, *keep, matches!(f, F::Mean(..)))
                            }
                            F::Regression(nn::RegressionLoss::Mse) => Op::Mse,
                            _ => {
                                return Err(invalid(format!(
                                    "unsupported F64 graph operation {f:?}"
                                )));
                            }
                        };
                        self.push(x, y, op, vec![])?
                    }
                    _ => return Err(invalid("unsupported F64 graph node")),
                };
                values.push(out);
                continue;
            }

            let Frame {
                graph,
                values,
                owner,
                ..
            } = stack.pop().unwrap();
            let outputs = if let Some(g) = graph {
                if let Some((steps, states)) = g.sequence_layout() {
                    let streams = g.input_count() - states;
                    self.lengths
                        .extend(values[..streams].iter().map(|&i| (i, steps)));
                    self.state_shapes.extend(
                        g.state_indices()
                            .iter()
                            .enumerate()
                            .map(|(t, &i)| (values[streams + t % states], values[i])),
                    );
                }

                g.output_indices().iter().map(|&i| values[i]).collect()
            } else {
                values
            };
            let Some(parent) = stack.last_mut() else {
                let mut storage = HashSet::new();
                for p in &self.params {
                    if !declared.remove(&p.id()) {
                        return Err(invalid("F64 graph uses an undeclared parameter"));
                    }
                    // Reusing the same Tensor ID is legal. Distinct leaves on one
                    // storage would overwrite one another during sync_to_cpu.
                    if !p.is_leaf() || !storage.insert(p.storage_id()) {
                        return Err(invalid(
                            "F64 parameters must be independent leaves, share weights by reusing the same tensor",
                        ));
                    }
                }
                if !declared.is_empty() {
                    return Err(invalid(
                        "F64 model declares a parameter missing from its graph",
                    ));
                }
                return Ok(outputs);
            };
            active.remove(&owner.unwrap());
            *parent.values.last_mut().unwrap() = outputs[0];
        }
    }
    fn native(&mut self, m: &'a dyn Module, any: &'a dyn Any, x: usize) -> Result<Option<usize>> {
        if any.is::<nn::Identity>() {
            return Ok(Some(x));
        }
        if let Some(fused) = any.downcast_ref::<nn::LinearRelu>() {
            let y = self.native(&fused.linear, &fused.linear, x)?.unwrap();
            return self.push(y, None, Op::Point(0, 0., 0.), vec![]).map(Some);
        }
        if let Some(&kernel) = self.shared.get(&layer_id(any)) {
            self.steps.push(Step { x, y: None, kernel });
            return Ok(Some(self.inputs + self.steps.len() - 1));
        }
        let op = if let Some(l) = any.downcast_ref::<nn::Linear>() {
            Op::Linear(
                self.gpu.upload_cable_f64(&l.weight)?,
                l.bias
                    .as_ref()
                    .map(|b| self.gpu.upload_cable_f64(b))
                    .transpose()?,
            )
        } else if let Some(c) = conv64::Conv::lower(&self.gpu, any)? {
            Op::Conv(Box::new(c))
        } else if let Some(h) = any.downcast_ref::<SpikingLayer<HhCable>>() {
            Op::Cable(Box::new(self.gpu.accelerate_hh_f64(h)?))
        } else if let Some(l) = any.downcast_ref::<nn::Flatten>() {
            Op::Flatten(l.start_dim())
        } else if let Some(random) = random64::Random::lower(&self.gpu, any)? {
            Op::Random(Box::new(random))
        } else if any.is::<nn::Relu>() {
            Op::Point(0, 0., 0.)
        } else if any.is::<nn::Sigmoid>() {
            Op::Point(1, 0., 0.)
        } else if any.is::<nn::Tanh>() {
            Op::Point(2, 0., 0.)
        } else if any.is::<nn::Silu>() {
            Op::Point(3, 0., 0.)
        } else {
            return Ok(None);
        };
        if std::mem::size_of_val(m) > 0 {
            self.shared.insert(layer_id(any), self.kernels.len());
        }
        self.push(x, None, op, m.parameters()).map(Some)
    }
}
