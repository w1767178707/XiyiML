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
        self.compile_at(graph, root, registry, (0..self.inputs).collect())
    }

    pub(super) fn compile_at(
        &mut self,
        graph: Option<ForwardGraph<'a>>,
        root: Option<&'a dyn Any>,
        registry: Option<&GpuRegistry>,
        values: Vec<usize>,
    ) -> Result<Vec<usize>> {
        let mut pending = vec![];
        if let Some(any) = root {
            leaves(self.source, any, "", &mut pending);
            pending.reverse();
        }
        let mut stack = vec![Frame {
            graph,
            owner: None,
            values,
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
                        self.push_ports(x, y, Some(values[*otherwise]), Op::Choose, vec![])?
                    }
                    GraphOp::Detach => self.push(x, None, Op::Detach, vec![])?,
                    GraphOp::Function(f) => {
                        let op = match f {
                            F::Flow(f) => flow::Flow::lower(&self.gpu, f)?,
                            F::HeavyTail => Op::Point(173, 0., 0.),
                            F::Mamba3Rotary(mimo) => mamba::Spec::Rotary(*mimo).operation(),
                            F::Amax(d, k) => rows::Row::lower(0, *d, *k, 0),
                            F::Amin(d, k) => rows::Row::lower(1, *d, *k, 0),
                            F::MaxFirst(d, k) => rows::Row::lower(2, *d, *k, 0),
                            F::MinFirst(d, k) => rows::Row::lower(3, *d, *k, 0),
                            F::Var(d, c, k) => rows::Row::lower(4, *d, *k, *c),
                            F::Std(d, c, k) => rows::Row::lower(5, *d, *k, *c),
                            F::LogSumExp(d, k) => rows::Row::lower(6, *d, *k, 0),
                            F::Cumsum(d) => rows::Row::lower(7, *d, true, 0),
                            F::Cumprod(d) => rows::Row::lower(8, *d, true, 0),
                            F::LogCumSumExp(d) => rows::Row::lower(9, *d, true, 0),
                            F::Minimum => Op::Binary(208),
                            F::Maximum => Op::Binary(209),
                            F::LogAddExp => Op::Binary(210),
                            F::LogAddExp2 => Op::Binary(211),
                            F::Hypot => Op::Binary(212),
                            F::Atan2 => Op::Binary(213),
                            F::Tanhshrink => Op::Point(70, 0., 0.),
                            F::Softmax(d) | F::LogSoftmax(d) => {
                                Op::Softmax(*d as isize, matches!(f, F::LogSoftmax(_)), false)
                            }
                            F::Softmin(d) => Op::Softmax(*d, false, true),
                            F::Clamp(lo, hi) => Op::Point(126, *lo, *hi),
                            F::Powf(p) => Op::Point(127, *p, 0.),
                            F::Exp2 => Op::Point(122, std::f64::consts::LN_2, 0.),
                            F::Log2 => Op::Point(123, std::f64::consts::LOG2_E, 0.),
                            F::Log10 => Op::Point(123, std::f64::consts::LOG10_E, 0.),
                            F::Abs => Op::Point(112, 0., 0.),
                            F::Log => Op::Point(113, 0., 0.),
                            F::Rsqrt => Op::Point(114, 0., 0.),
                            F::Reciprocal => Op::Point(115, 0., 0.),
                            F::Floor => Op::Point(116, 0., 0.),
                            F::Ceil => Op::Point(117, 0., 0.),
                            F::Round => Op::Point(118, 0., 0.),
                            F::Sign => Op::Point(119, 0., 0.),
                            F::Trunc => Op::Point(120, 0., 0.),
                            F::Frac => Op::Point(121, 0., 0.),
                            F::Log1p => Op::Point(124, 0., 0.),
                            F::Expm1 => Op::Point(125, 0., 0.),
                            F::Sin => Op::Point(160, 0., 0.),
                            F::Cos => Op::Point(161, 0., 0.),
                            F::Tan => Op::Point(162, 0., 0.),
                            F::Atan => Op::Point(163, 0., 0.),
                            F::Sinh => Op::Point(164, 0., 0.),
                            F::Cosh => Op::Point(165, 0., 0.),
                            F::Erf => Op::Point(166, 0., 0.),
                            F::Asin => Op::Point(167, 0., 0.),
                            F::Acos => Op::Point(168, 0., 0.),
                            F::Asinh => Op::Point(169, 0., 0.),
                            F::Acosh => Op::Point(170, 0., 0.),
                            F::Atanh => Op::Point(171, 0., 0.),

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
                            | F::Flip(_)
                            | F::Roll(..)
                            | F::Tile(_)
                            | F::Repeat(_)
                            | F::Rot90(..)
                            | F::Diff(..)
                            | F::RepeatInterleave(..)
                            | F::Tril(_)
                            | F::Triu(_)
                            | F::Diagonal(..)
                            | F::DiagEmbed(..)
                            | F::Permute(_) => Op::Shape(f.clone()),
                            F::GridSample(mode, padding, align) => {
                                Op::Grid(spatial::Grid(*mode, *padding, *align))
                            }
                            F::Pad(..)
                            | F::Interpolate(_)
                            | F::InterpolateAntialias(..)
                            | F::AffineGrid(..) => {
                                Op::Spatial(Box::new(spatial::Layer::function(f)?))
                            }
                            F::Reshape(s) => Op::Reshape(s.clone()),
                            F::Transpose(i, j) => Op::Transpose(*i, *j),
                            F::Matmul => Op::Matrix,
                            F::Sum(d, keep) | F::Mean(d, keep) => {
                                Op::Reduce(*d, *keep, matches!(f, F::Mean(..)))
                            }
                            F::Glu(axis) => {
                                values.push(self.gate64(x, *axis)?);
                                continue;
                            }
                            F::Regression(loss) => {
                                use nn::RegressionLoss::*;
                                let op = match loss {
                                    Mse => {
                                        values.push(self.push(x, y, Op::Mse, vec![])?);
                                        continue;
                                    }
                                    Mae | SmoothL1(0.) => Op::Point(112, 0., 0.),
                                    SmoothL1(beta) => Op::Point(172, *beta, 1. / beta),
                                    Huber(delta) => Op::Point(172, *delta, 1.),
                                };
                                let diff = self.push(x, y, Op::Binary(9), vec![])?;
                                let l = self.push(diff, None, op, vec![])?;
                                let flat = self.push(l, None, Op::Reshape(vec![-1]), vec![])?;
                                values.push(self.push(
                                    flat,
                                    None,
                                    Op::Reduce(0, false, true),
                                    vec![],
                                )?);
                                continue;
                            }
                        };
                        self.push(x, y, op, vec![])?
                    }
                    GraphOp::Attention { .. }
                    | GraphOp::ConfiguredAttention { .. }
                    | GraphOp::MaskedAttention { .. } => self.attention(x, y, op, values)?,
                    GraphOp::Mamba3Angles { prior } => self.push_ports(
                        x,
                        y,
                        prior.map(|i| values[i]),
                        mamba::Spec::Angles.operation(),
                        vec![],
                    )?,
                    GraphOp::Mamba3Coefficients { trap } => self.push_ports(
                        x,
                        y,
                        Some(values[*trap]),
                        mamba::Spec::Coefficients.operation(),
                        vec![],
                    )?,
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
    fn leaf64(&mut self, x: usize, w: &Tensor) -> Result<usize> {
        self.push(
            x,
            None,
            Op::Weight(self.gpu.upload_cable_f64(w)?),
            vec![w.clone()],
        )
    }

    fn gate64(&mut self, x: usize, d: isize) -> Result<usize> {
        let left = self.push(x, None, Op::Half(d, false), vec![])?;
        let right = self.push(x, None, Op::Half(d, true), vec![])?;
        let gate = self.push(right, None, Op::Point(1, 0., 0.), vec![])?;
        self.push(left, Some(gate), Op::Binary(10), vec![])
    }

    fn initialized64(&self, any: &dyn Any) -> Result<Option<Op<'a>>> {
        macro_rules! lazy {
            ($($kind:ident),+) => {$(if let Some(l)=any.downcast_ref::<nn::$kind>() {
                return l.with_materialized(|layer|self.initialized64(layer));
            })+};
        }
        lazy!(
            LazyLinear,
            LazyConv1d,
            LazyConv2d,
            LazyConv3d,
            LazyConvTranspose1d,
            LazyConvTranspose2d,
            LazyConvTranspose3d,
            LazyBatchNorm1d,
            LazyBatchNorm2d,
            LazyBatchNorm3d,
            LazyInstanceNorm1d,
            LazyInstanceNorm2d,
            LazyInstanceNorm3d
        );
        Ok(if let Some(l) = any.downcast_ref::<nn::Linear>() {
            Some(Op::Linear(
                self.gpu.upload_cable_f64(&l.weight)?,
                l.bias
                    .as_ref()
                    .map(|b| self.gpu.upload_cable_f64(b))
                    .transpose()?,
            ))
        } else if let Some(l) = any.downcast_ref::<nn::Embedding>() {
            Some(Op::Embedding(Box::new(GpuEmbedding64::from_cpu(
                &self.gpu, l,
            )?)))
        } else if let Some(l) = any.downcast_ref::<nn::EmbeddingBag>() {
            Some(Op::Embedding(Box::new(GpuEmbedding64::from_bag(
                &self.gpu, l,
            )?)))
        } else if let Some(n) = norm::Norm::lower(&self.gpu, any)? {
            Some(Op::Norm(Box::new(n)))
        } else {
            conv64::Conv::lower(&self.gpu, any)?.map(|conv| Op::Conv(Box::new(conv)))
        })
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
            self.steps.push(Step {
                x,
                y: None,
                z: None,
                kernel,
            });
            return Ok(Some(self.inputs + self.steps.len() - 1));
        }
        if let Some(l) = any.downcast_ref::<nn::Glu>() {
            return self.gate64(x, l.axis).map(Some);
        }
        if let Some(l) = any.downcast_ref::<nn::PRelu>() {
            let w = self.leaf64(x, &l.weight)?;
            let slope = self.push(w, Some(x), Op::Channels, vec![])?;
            let neg = self.push(x, Some(slope), Op::Binary(10), vec![])?;
            return self
                .push_ports(x, Some(x), Some(neg), Op::Choose, vec![])
                .map(Some);
        }
        if let Some(l) = any.downcast_ref::<nn::Bilinear>() {
            return self.push_bilinear(l, x, x).map(Some);
        }
        let op = if let Some(layer) = self.initialized64(any)? {
            layer
        } else if let Some(op) = scalar_layer(any) {
            op
        } else if let Some(layer) = any.downcast_ref::<nn::Mamba3>() {
            mamba::Spec::layer(&self.gpu, layer)?
        } else if let Some(block) = recurrent::lower(&self.gpu, any)? {
            Op::Local(Box::new(block))
        } else if let Some(cell) = crate::accelerate::Flex64::lower(&self.gpu, any)? {
            Op::Flex(Box::new(cell))
        } else if let Some(h) = any.downcast_ref::<SpikingLayer<HhCable>>() {
            Op::Cable(Box::new(self.gpu.accelerate_hh_f64(h)?))
        } else if let Some(layer) = spatial::Layer::lower(&self.gpu, any)? {
            Op::Spatial(Box::new(layer))
        } else if let Some(l) = any.downcast_ref::<nn::Flatten>() {
            Op::Flatten(l.start_dim())
        } else if let Some(random) = self.random_layer(any)? {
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

fn scalar_layer(any: &dyn Any) -> Option<Op<'static>> {
    macro_rules! layer {
        ($($kind:ident => $code:literal),*)=>{$(if any.is::<nn::$kind>(){return Some(Op::Point($code,0.,0.));})*};
    }
    layer!(Gelu=>64,GeluTanh=>65,Selu=>67,Mish=>68,Softsign=>69,Tanhshrink=>70,Hardsigmoid=>71,Hardswish=>72,LogSigmoid=>73);
    Some(if any.is::<nn::Relu6>() {
        Op::Point(66, 0., 6.)
    } else if let Some(l) = any.downcast_ref::<nn::Hardtanh>() {
        Op::Point(66, l.min, l.max)
    } else if let Some(l) = any.downcast_ref::<nn::Celu>() {
        Op::Point(74, l.alpha, 0.)
    } else if let Some(l) = any.downcast_ref::<nn::Elu>() {
        Op::Point(75, l.alpha, 0.)
    } else if let Some(l) = any.downcast_ref::<nn::LeakyRelu>() {
        Op::Point(76, l.negative_slope, 0.)
    } else if let Some(l) = any.downcast_ref::<nn::Threshold>() {
        Op::Point(77, l.threshold, l.value)
    } else if let Some(l) = any.downcast_ref::<nn::Hardshrink>() {
        Op::Point(78, l.lambda, 0.)
    } else if let Some(l) = any.downcast_ref::<nn::Softshrink>() {
        Op::Point(78, l.lambda, l.lambda)
    } else if let Some(l) = any.downcast_ref::<nn::Softplus>() {
        Op::Point(79, l.beta, l.threshold)
    } else if let Some(l) = any.downcast_ref::<nn::Softmax>() {
        Op::Softmax(l.axis() as isize, false, false)
    } else if let Some(l) = any.downcast_ref::<nn::LogSoftmax>() {
        Op::Softmax(l.axis, true, false)
    } else if let Some(l) = any.downcast_ref::<nn::Softmin>() {
        Op::Softmax(l.dim, false, true)
    } else if any.is::<nn::Softmax2d>() {
        Op::Softmax2d
    } else {
        return None;
    })
}
