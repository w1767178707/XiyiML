//! Forward-over-reverse on the existing device routing plan. Propagate a
//! primal and tangent together, then an adjoint and its directional derivative.
use super::*;
mod attn;
mod layers;
mod math;
mod spike;
mod temporal_dual;
use layers::Layer;

/// Directions in declared input order and in [`Accelerated::parameter_ids`]
/// order. An empty slice or a missing entry denotes zero.
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphDirection<'a> {
    pub inputs: &'a [Option<&'a GpuTensor>],
    pub parameters: &'a [Option<&'a GpuTensor>],
}

enum Objective<'a> {
    Linear(&'a [&'a GpuTensor]),
    Mse(&'a GpuTensor),
}

#[derive(Clone)]
struct Dual(GpuTensor, GpuTensor);

impl Dual {
    fn map(&self, f: impl Fn(&GpuTensor) -> Result<GpuTensor>) -> Result<Self> {
        Ok(Self(f(&self.0)?, f(&self.1)?))
    }
    fn sub(&self, rhs: &Self) -> Result<Self> {
        Ok(Self(self.0.sub(&rhs.0)?, self.1.sub(&rhs.1)?))
    }
    fn product_tangent(&self, rhs: &Self) -> Result<GpuTensor> {
        self.1.mul(&rhs.0)?.add(&self.0.mul(&rhs.1)?)
    }
    fn mul(&self, rhs: &Self) -> Result<Self> {
        Ok(Self(self.0.mul(&rhs.0)?, self.product_tangent(rhs)?))
    }
    fn add(&self, rhs: &Self) -> Result<Self> {
        Ok(Self(self.0.add(&rhs.0)?, self.1.add(&rhs.1)?))
    }
    fn scale(&self, a: f32) -> Result<Self> {
        self.map(|t| t.scale(a))
    }
    fn softmax_pullback(&self, g: &Self, scale: f32) -> Result<Self> {
        let (a, b) = self
            .0
            .gpu
            .softmax_dual_vjp([&self.0, &self.1], [&g.0, &g.1], scale)?;
        Ok(Self(a, b))
    }
    fn slope(&self, ops: &[(u32, f32, f32)], out: &GpuTensor) -> Result<Self> {
        let x = &self.0;
        let gpu = &x.gpu;
        let kernel = gpu.cached_program(
            &gpu.0.curvature,
            ["curvature"],
            &[],
            concat!(
                include_str!("../../map.wgsl"),
                "\n",
                include_str!("curvature.wgsl")
            ),
        )?;
        let mut p = [0u32; 32];
        p[0] = x.numel() as u32;
        p[2] = ops.len() as u32;
        let tree = ops.iter().any(|s| s.0 >> 16 != 0);
        for (i, &(op, a, b)) in ops.iter().enumerate() {
            p[8 + i] = if tree { op } else { op | ((i as u32) << 8) };
            p[16 + i] = a.to_bits();
            p[24 + i] = b.to_bits();
        }
        let f = gpu.allocate(x.shape())?;
        let df = gpu.allocate(x.shape())?;
        let groups = p[0].div_ceil(128);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernel[0],
                &p,
                &[
                    &x.buffer,
                    &self.1.buffer,
                    &f.buffer,
                    &out.buffer,
                    &df.buffer,
                ],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(Self(f, df))
    }
}

fn check(t: &GpuTensor, like: &GpuTensor) -> Result<()> {
    like.gpu.check(t)?;
    if t.tokens.is_some() || t.shape() != like.shape() {
        return Err(invalid(
            "HVP expects a floating tensor of the matching shape",
        ));
    }
    Ok(())
}

fn tangent(like: &GpuTensor, t: Option<&GpuTensor>) -> Result<GpuTensor> {
    if let Some(t) = t {
        check(t, like)?;
        Ok(t.clone())
    } else {
        like.gpu.allocate(like.shape())
    }
}

impl Accelerated<'_> {
    /// H v of the sum of dot products of graph outputs with fixed seeds.
    /// Returns primal outputs and Hessian products for inputs and parameters.
    /// Stochastic nodes sample once per successful call. Both derivative
    /// sweeps reuse that mask or selection. A failed call discards its
    /// unsubmitted draws. Unsupported operators fail explicitly.
    pub fn hessian_vector_product(
        &self,
        inputs: &[&GpuTensor],
        direction: &GraphDirection<'_>,
        seeds: &[&GpuTensor],
    ) -> Result<GraphGradients> {
        self.hvp(inputs, direction, Objective::Linear(seeds))
    }

    /// H v for a single-output mean squared error, including loss curvature.
    pub fn mse_hessian_vector_product(
        &self,
        inputs: &[&GpuTensor],
        direction: &GraphDirection<'_>,
        target: &GpuTensor,
    ) -> Result<GraphGradients> {
        self.hvp(inputs, direction, Objective::Mse(target))
    }

    /// Return J v for every graph output, in output order. Supports input
    /// and parameter directions, including graphs without trainable weights.
    pub fn jvp(
        &self,
        inputs: &[&GpuTensor],
        direction: &GraphDirection<'_>,
    ) -> Result<Vec<GpuTensor>> {
        self.forward_jvp(inputs, direction).map(|(_, t)| t)
    }

    /// Return primal outputs and J v from the same forward evaluation. In a
    /// stochastic model both use exactly the same samples. No reverse sweep
    /// or parameter updates are performed.
    pub fn forward_jvp(
        &self,
        inputs: &[&GpuTensor],
        direction: &GraphDirection<'_>,
    ) -> Result<(Vec<GpuTensor>, Vec<GpuTensor>)> {
        self.linearize(inputs, direction, None, |route, _, values, _| {
            Ok(route
                .outputs
                .iter()
                .map(|&i| {
                    let Dual(y, dy) = values[i].clone();
                    (y, dy)
                })
                .unzip())
        })
    }

    fn linearize<R>(
        &self,
        inputs: &[&GpuTensor],
        direction: &GraphDirection<'_>,
        seeds: Option<usize>,
        finish: impl FnOnce(&Routing, &[Vec<Tensor>], Vec<Dual>, Vec<Rule<'_>>) -> Result<R>,
    ) -> Result<R> {
        self.with_routing(|route, layers, params| {
            training::first_trainable(layers, params)?;
            self.gpu.segment(|| {
                if inputs.len() != route.extra_inputs.len() + 1
                    || seeds.is_some_and(|n| n != route.outputs.len())
                    || (!direction.inputs.is_empty() && direction.inputs.len() != inputs.len())
                {
                    return Err(invalid("JVP/HVP input, output or parameter count mismatch"));
                }
                let mut incoming = Vec::new();
                for (i, &x) in inputs.iter().enumerate() {
                    self.gpu.check(x)?;
                    if x.tokens.is_some() {
                        return Err(invalid("JVP/HVP requires floating inputs"));
                    }
                    incoming.push(Dual(
                        x.clone(),
                        tangent(x, direction.inputs.get(i).copied().flatten())?,
                    ));
                }
                let weights = parameter_directions(layers, params, direction)?;
                let mut values = vec![incoming[0].clone()];
                let mut rules = Vec::with_capacity(seeds.map_or(0, |_| route.steps.len()));
                for step in &route.steps {
                    let (dual, rule) = step.pushforward(&values, &incoming, layers, &weights)?;
                    values.push(dual);
                    if seeds.is_some() {
                        rules.push(rule);
                    }
                }
                route.check_states(inputs, |i| &values[i].0)?;
                finish(route, params, values, rules)
            })
        })
    }
    fn hvp(
        &self,
        inputs: &[&GpuTensor],
        direction: &GraphDirection<'_>,
        objective: Objective<'_>,
    ) -> Result<GraphGradients> {
        let n = match objective {
            Objective::Linear(s) => s.len(),
            Objective::Mse(_) => 1,
        };
        self.linearize(
            inputs,
            direction,
            Some(n),
            |route, params, values, rules| {
                let mut adj = vec![None; values.len()];
                let mut outputs = Vec::new();
                for (j, &i) in route.outputs.iter().enumerate() {
                    let Dual(y, dy) = &values[i];
                    let seed = match objective {
                        Objective::Linear(seeds) => {
                            check(seeds[j], y)?;
                            Dual(seeds[j].clone(), tangent(y, None)?)
                        }
                        Objective::Mse(target) => {
                            check(target, y)?;
                            Dual(y.sub(target)?, dy.clone()).scale(2. / y.numel() as f32)?
                        }
                    };
                    accumulate(&mut adj[i], seed)?;
                    outputs.push(y.clone());
                }
                let mut grads: Vec<_> = params.iter().map(|v| vec![None; v.len()]).collect();
                let mut add_weight = |l, k, v| add_product(params, &mut grads, l, k, v);
                for (j, rule) in rules.into_iter().enumerate().rev() {
                    let Some(seed) = adj[j + 1].take() else {
                        continue;
                    };
                    let s = &route.steps[j];
                    if matches!(s.op, Op::Input(_)) {
                        adj[j + 1] = Some(seed);
                        continue;
                    }
                    let mut feed = |i: usize, g: Dual| {
                        accumulate(&mut adj[i], g.map(|v| v.fold_to(values[i].0.shape()))?)
                    };
                    rule.pullback(s, &values, &values[j + 1], seed, &mut feed, &mut add_weight)?;
                }
                Ok(GraphGradients {
                    outputs,
                    inputs: std::iter::once(0)
                        .chain(route.extra_inputs.iter().copied())
                        .map(|i| adj[i].take().map(|v| v.1))
                        .collect(),
                    parameters: grads.into_iter().flatten().collect(),
                })
            },
        )
    }
}

/// Accumulate the same parameter at multiple graph sites and time windows.
fn add_product(
    params: &[Vec<Tensor>],
    products: &mut [Vec<Option<GpuTensor>>],
    layer: usize,
    index: usize,
    value: GpuTensor,
) -> Result<()> {
    if params[layer][index].requires_grad() {
        let slot = &mut products[layer][index];
        *slot = Some(match slot.take() {
            Some(prev) => prev.add(&value)?,
            None => value,
        });
    }
    Ok(())
}

fn parameter_directions(
    layers: &[Kernel<'_>],
    params: &[Vec<Tensor>],
    direction: &GraphDirection<'_>,
) -> Result<Vec<Vec<GpuTensor>>> {
    if !direction.parameters.is_empty()
        && direction.parameters.len() != params.iter().map(Vec::len).sum::<usize>()
    {
        return Err(invalid("JVP/HVP parameter direction count mismatch"));
    }
    let mut directions = direction.parameters.iter().copied();
    let mut weights = Vec::new();
    for (layer, host) in layers.iter().zip(params) {
        let owned = layer.parameters();
        if owned.len() != host.len() {
            return Err(invalid("JVP/HVP parameter mapping mismatch"));
        }
        let mut dw = Vec::new();
        for (p, w) in host.iter().zip(owned) {
            let d = directions.next().flatten();
            if d.is_some() && !p.requires_grad() {
                return Err(invalid("JVP/HVP direction supplied for frozen parameter"));
            }
            dw.push(tangent(w, d)?);
        }
        weights.push(dw);
    }

    Ok(weights)
}

fn accumulate(slot: &mut Option<Dual>, g: Dual) -> Result<()> {
    *slot = Some(match slot.take() {
        Some(prev) => prev.add(&g)?,
        None => g,
    });
    Ok(())
}

enum Rule<'a> {
    Stop,
    Parameter(usize),
    Layout,
    Select(usize),
    Layer(usize, Layer<'a>),
    Attention(Box<attn::Attention>),
    AttentionProbabilities(usize, f32),
    GroupedReadout(usize),
    Add(f32),
    Product(Dual, Dual),
    Point(Dual),
    Row(Dual, Vec<usize>),
    Matmul,
    Regression(Dual),
    Scan([u32; 4]),
    Softmax(usize, bool),
    Softmin(usize),
    Glu(usize, Box<[Dual; 2]>),
    Linear(usize, &'a GpuTensor, &'a [GpuTensor], bool),
    Cable(usize, Box<CableRule<'a>>),
}

fn cable_direction<'a>(
    input: &'a GpuTensor,
    params: &'a [GpuTensor],
    synapses: bool,
) -> GpuCableDirection<'a> {
    GpuCableDirection {
        input: Some(input),
        channels: params.first(),
        synapse_log_gains: if synapses { params.get(1) } else { None },
        geometry_log_gains: params.get(1 + usize::from(synapses)),
        initial: None,
    }
}
struct CableRule<'a> {
    pass: GpuCablePass,
    dir: GpuTensor,
    params: &'a [GpuTensor],
    synapses: bool,
    mode: StepMode,
    rate: bool,
}

fn softmax_jvp(y: &GpuTensor, dx: &GpuTensor, d: usize, log: bool) -> Result<GpuTensor> {
    if log {
        dx.sub(&y.exp()?.mul(dx)?.sum_dim(d as isize, true)?)
    } else {
        y.softmax_vjp(d, dx)
    }
}
impl Step {
    fn pushforward<'a>(
        &self,
        values: &[Dual],
        incoming: &[Dual],
        layers: &'a [Kernel<'_>],
        weights: &'a [Vec<GpuTensor>],
    ) -> Result<(Dual, Rule<'a>)> {
        let x = &values[self.a];
        let rhs = || &values[self.b.unwrap()];
        let eval = || Routing::eval_step(self, layers, |i| &values[i].0);
        if let Op::Input(i) = self.op {
            return Ok((incoming[i].clone(), Rule::Stop));
        }
        if let Op::AttentionProbabilities(v, options, ref mask, tail) = self.op {
            let k = rhs();
            let (p, dp, scale) = x.0.gpu.attention_probabilities(
                [&x.0, &k.0, &values[v].0],
                Some([&x.1, &k.1]),
                mask.as_deref(),
                options,
                tail,
            )?;
            let groups = x.0.head_groups(&k.0, options.enable_gqa);
            return Ok((Dual(p, dp), Rule::AttentionProbabilities(groups, scale)));
        }
        if let Op::GroupedReadout = self.op {
            let groups = x.0.head_groups(&rhs().0, true);
            let p = x.grouped(groups, false)?;
            let v = rhs().grouped(groups, true)?;
            let y = p.matrix(&v, false, false)?.restore_heads(groups, 0)?;
            return Ok((y, Rule::GroupedReadout(groups)));
        }
        if let Op::Attention(value, options, heads, ref mask) = self.op {
            let (out, tape) = attn::Attention::forward(
                x,
                rhs(),
                &values[value],
                options,
                heads,
                mask.as_deref(),
            )?;
            return Ok((out, Rule::Attention(Box::new(tape))));
        }
        if let Op::Layer(i) = self.op
            && let Kernel::Cable(layer, mode, rate) = &layers[i]
        {
            if layer.is_topology() || x.0.shape().len() < 3 {
                return Err(invalid(
                    "graph HVP expects a fixed HH tree with batch and time axes",
                ));
            }
            let pass = layer.cell.training(&x.0.spike_layout(*mode, true)?, None)?;
            let dir = x.1.spike_layout(*mode, true)?;
            let params = &weights[i];
            let synapses = layer.cell.has_synapses();
            let dy = pass.jvp(&cable_direction(&dir, params, synapses))?;
            let y = Dual(pass.output().clone(), dy).map(|t| {
                if *rate {
                    t.mean_dim(0, false)
                } else {
                    t.spike_layout(*mode, false)
                }
            })?;
            return Ok((
                y,
                Rule::Cable(
                    i,
                    Box::new(CableRule {
                        pass,
                        dir,
                        params,
                        synapses,
                        mode: *mode,
                        rate: *rate,
                    }),
                ),
            ));
        }
        let scalar = self.scalar(layers);
        let ops = match &self.op {
            Op::Pointwise(ops) => Some(ops.as_slice()),
            _ => scalar.as_ref().map(std::slice::from_ref),
        };
        if let Some(ops) = ops {
            let y = eval()?;
            let slope = x.slope(ops, &y)?;
            return Ok((Dual(y, x.1.mul(&slope.0)?), Rule::Point(slope)));
        }
        let unsupported = || invalid(format!("unsupported graph HVP step {:?}", self.op));
        let (dy, rule) = match &self.op {
            Op::Detach => (tangent(&x.0, None)?, Rule::Stop),
            Op::Select(i) => (
                x.0.where_positive(&rhs().1, &values[*i].1)?,
                Rule::Select(*i),
            ),
            Op::Function(F::Pad(padding, mode)) => {
                let linear = match mode {
                    nn::PaddingMode::Constant(_) => nn::PaddingMode::Constant(0.),
                    other => *other,
                };
                (x.1.pad(padding, linear)?, Rule::Layout)
            }
            Op::Gated(act, _) => {
                let y = rhs();
                let a = x.0.activate(*act)?;
                let slope = x.slope(&[act.params()?], &a)?;
                let gate = Dual(a, x.1.mul(&slope.0)?);
                let mut dy = gate.product_tangent(y)?;
                if let Some(i) = self.op.third() {
                    dy = dy.add(&values[i].1)?;
                }
                (dy, Rule::Product(slope.mul(y)?, gate))
            }
            Op::Function(F::Add | F::Sub) => {
                let plus = matches!(self.op, Op::Function(F::Add));
                (
                    if plus {
                        x.1.add(&rhs().1)?
                    } else {
                        x.1.sub(&rhs().1)?
                    },
                    Rule::Add(if plus { 1. } else { -1. }),
                )
            }
            Op::Function(F::Mul) => (
                x.product_tangent(rhs())?,
                Rule::Product(rhs().clone(), x.clone()),
            ),
            Op::Function(F::Div) => {
                let y = rhs();
                let out = eval()?;
                let dy = x.1.sub(&out.mul(&y.1)?)?.div(&y.0)?;
                let inv = Dual(y.0.reciprocal()?, y.1.div(&y.0.square()?)?.scale(-1.)?);
                let z = Dual(out, dy);
                let right = z.mul(&inv)?.scale(-1.)?;
                return Ok((z, Rule::Product(inv, right)));
            }
            Op::Function(
                op @ (F::Minimum | F::Maximum | F::Hypot | F::Atan2 | F::LogAddExp | F::LogAddExp2),
            ) => return x.binary_rule(rhs(), op, eval()?),
            Op::Function(
                op @ (F::Var(..)
                | F::Std(..)
                | F::LogSumExp(..)
                | F::MaxFirst(..)
                | F::MinFirst(..)
                | F::Amin(..)
                | F::Amax(..)),
            ) => return x.row_rule(op, eval()?),
            Op::Function(F::Matmul) => {
                let y = rhs();
                (x.1.matmul(&y.0)?.add(&x.0.matmul(&y.1)?)?, Rule::Matmul)
            }
            Op::FusedMse | Op::Function(F::Regression(nn::RegressionLoss::Mse)) => {
                let y = rhs();
                let diff = Dual(x.0.sub(&y.0)?, x.1.sub(&y.1)?);
                let grad = diff.scale(2. / diff.0.numel() as f32)?;
                (grad.0.mul(&diff.1)?.sum()?, Rule::Regression(grad))
            }
            Op::Function(F::Regression(loss)) => return x.regression_rule(rhs(), *loss, eval()?),
            Op::Function(F::Cumprod(d) | F::LogCumSumExp(d)) => {
                let log = matches!(self.op, Op::Function(F::LogCumSumExp(_)));
                return x.scan_rule(*d, log, eval()?);
            }
            Op::Function(F::Softmin(d)) => return x.softmin(*d),
            Op::Function(F::Glu(d)) => return x.glu(*d),
            Op::Function(F::Softmax(d) | F::LogSoftmax(d)) => {
                let log = matches!(self.op, Op::Function(F::LogSoftmax(_)));
                let y = eval()?;
                let dy = softmax_jvp(&y, &x.1, *d, log)?;
                return Ok((Dual(y, dy), Rule::Softmax(*d, log)));
            }
            Op::Layer(i) => match &layers[*i] {
                Kernel::Parameter { .. } => (weights[*i][0].clone(), Rule::Parameter(*i)),
                Kernel::Linear(w, _, relu) => {
                    let dw = &weights[*i];
                    let y = eval()?;
                    let mut dy = x.1.linear(w, None)?.add(&x.0.linear(&dw[0], dw.get(1))?)?;
                    if *relu {
                        dy = y.activation_vjp(Activation::Relu, &dy)?;
                    }
                    return Ok((Dual(y, dy), Rule::Linear(*i, w, dw, *relu)));
                }
                Kernel::Identity => return Ok((x.clone(), Rule::Layout)),
                Kernel::Flatten(_) => (
                    Routing::eval_step(self, layers, |i| &values[i].1)?,
                    Rule::Layout,
                ),
                Kernel::Softmax(d, log) => {
                    let y = eval()?;
                    let axis = if *d < 0 {
                        (*d + x.0.shape().len() as isize) as usize
                    } else {
                        *d as usize
                    };
                    let dy = softmax_jvp(&y, &x.1, axis, *log)?;
                    return Ok((Dual(y, dy), Rule::Softmax(axis, *log)));
                }
                Kernel::Softmin(d) => return x.softmin(*d),
                Kernel::Glu(d) => return x.glu(*d),
                Kernel::Softmax2d => {
                    let y = eval()?;
                    let axis = x.0.shape().len() - 3;
                    let dy = y.softmax_vjp(axis, &x.1)?;
                    return Ok((Dual(y, dy), Rule::Softmax(axis, false)));
                }
                other => {
                    let (y, layer) = Layer::forward(other, x, &weights[*i])?;
                    return Ok((y, Rule::Layer(*i, layer)));
                }
            },
            Op::Alias | Op::AppendAttentionToken(_) | Op::Function(linear_layout!()) => (
                Routing::eval_step(self, layers, |i| &values[i].1)?,
                Rule::Layout,
            ),
            _ => return Err(unsupported()),
        };
        Ok((Dual(eval()?, dy), rule))
    }
}

impl Rule<'_> {
    fn pullback(
        self,
        s: &Step,
        values: &[Dual],
        out: &Dual,
        g: Dual,
        feed: &mut impl FnMut(usize, Dual) -> Result<()>,
        weight: &mut impl FnMut(usize, usize, GpuTensor) -> Result<()>,
    ) -> Result<()> {
        let x = &values[s.a];
        match self {
            Self::Stop => Ok(()),
            Self::Parameter(i) => weight(i, 0, g.1),
            Self::AttentionProbabilities(groups, scale) => {
                let b = s.b.unwrap();
                let q = x.grouped(groups, false)?;
                let k = values[b].grouped(groups, true)?;
                let ds = out.softmax_pullback(&g, scale)?.grouped(groups, false)?;
                let dq = ds
                    .matrix(&k, false, false)?
                    .map(|t| t.fold_to(q.0.shape()))?;
                let dk = ds
                    .matrix(&q, true, false)?
                    .map(|t| t.fold_to(k.0.shape()))?;
                feed(s.a, dq.restore_heads(groups, 0)?)?;
                feed(b, dk.restore_heads(groups, 0)?)
            }
            Self::GroupedReadout(groups) => {
                let b = s.b.unwrap();
                let p = x.grouped(groups, false)?;
                let v = values[b].grouped(groups, true)?;
                let g = g.grouped(groups, false)?;
                let dp = g.matrix(&v, false, true)?.map(|t| t.fold_to(p.0.shape()))?;
                let dv = p.matrix(&g, true, false)?.map(|t| t.fold_to(v.0.shape()))?;
                feed(s.a, dp.restore_heads(groups, 0)?)?;
                feed(b, dv.restore_heads(groups, 0)?)
            }
            Self::Attention(tape) => {
                let [q, k, v] = tape.backward(g)?;
                feed(s.a, q)?;
                feed(s.b.unwrap(), k)?;
                feed(s.op.third().unwrap(), v)
            }
            Self::Layer(i, layer) => {
                let dx = layer.backward(x, out, g, |k, t| weight(i, k, t))?;
                feed(s.a, dx)
            }
            Self::Select(no) => {
                let yes = s.b.unwrap();
                let branch =
                    |t: &GpuTensor| x.0.where_positive_vjp(&values[yes].0, &values[no].0, t);
                let (a, b) = branch(&g.0)?;
                let (da, db) = branch(&g.1)?;
                feed(yes, Dual(a, da))?;
                feed(no, Dual(b, db))
            }
            Self::Point(slope) => feed(s.a, g.mul(&slope)?),
            Self::Row(slope, shape) => feed(s.a, g.map(|t| t.reshape(&shape))?.mul(&slope)?),
            Self::Add(sign) => {
                feed(s.b.unwrap(), g.scale(sign)?)?;
                feed(s.a, g)
            }
            Self::Product(a, b) => {
                if let Some(i) = s.op.third() {
                    feed(i, g.clone())?;
                }
                feed(s.a, g.mul(&a)?)?;
                feed(s.b.unwrap(), g.mul(&b)?)
            }
            Self::Scan(p) => feed(s.a, x.scan_reverse(p, out, &g)?),
            Self::Regression(grad) => {
                let dx = g.mul(&grad)?;
                feed(s.b.unwrap(), dx.scale(-1.)?)?;
                feed(s.a, dx)
            }
            Self::Matmul => {
                let b = s.b.unwrap();
                let y = &values[b];
                for (i, left) in [(s.a, true), (b, false)] {
                    let base = x.0.product_vjp(&y.0, &g.0, left)?;
                    let cross = if left {
                        x.0.product_vjp(&y.1, &g.0, true)?
                    } else {
                        x.1.product_vjp(&y.0, &g.0, false)?
                    };
                    let d = x.0.product_vjp(&y.0, &g.1, left)?.add(&cross)?;
                    feed(i, Dual(base, d))?;
                }
                Ok(())
            }
            Self::Glu(axis, slopes) => {
                let a = g.mul(&slopes[0])?;
                let b = g.mul(&slopes[1])?;
                feed(s.a, Dual(a.0.concat(&b.0, axis)?, a.1.concat(&b.1, axis)?))
            }
            Self::Softmax(axis, _) | Self::Softmin(axis) => {
                let log = matches!(self, Self::Softmax(_, true));
                let sum = |v: &GpuTensor| v.sum_dim(axis as isize, true);
                let Dual(y, dy) = out;
                let dx = if log {
                    let dot = y.exp()?.mul(dy)?.mul(&sum(&g.0)?)?;
                    Dual(
                        y.log_softmax_vjp(axis, &g.0)?,
                        y.log_softmax_vjp(axis, &g.1)?.sub(&dot)?,
                    )
                } else if axis + 1 == y.shape().len() {
                    out.softmax_pullback(&g, 1.)?
                } else {
                    let a = dy.mul(&g.0.sub(&sum(&y.mul(&g.0)?)?)?)?;
                    let b = y.mul(&sum(&dy.mul(&g.0)?)?)?;
                    Dual(
                        y.softmax_vjp(axis, &g.0)?,
                        y.softmax_vjp(axis, &g.1)?.add(&a)?.sub(&b)?,
                    )
                };
                feed(
                    s.a,
                    if matches!(self, Self::Softmin(_)) {
                        dx.scale(-1.)?
                    } else {
                        dx
                    },
                )
            }
            Self::Linear(i, w, dw, relu) => {
                let g = if relu {
                    g.map(|t| out.0.activation_vjp(Activation::Relu, t))?
                } else {
                    g
                };
                let flat = |v: &GpuTensor, width: usize| v.reshape(&[v.numel() / width, width]);
                let x2 = x.map(|t| flat(t, w.shape()[1]))?;
                let gt = g.map(|t| flat(t, w.shape()[0])?.transpose(0, 1))?;
                weight(i, 0, gt.1.matmul(&x2.0)?.add(&gt.0.matmul(&x2.1)?)?)?;
                if let Some(b) = dw.get(1) {
                    weight(i, 1, g.1.fold_to(b.shape())?)?;
                }
                feed(
                    s.a,
                    Dual(g.0.matmul(w)?, g.1.matmul(w)?.add(&g.0.matmul(&dw[0])?)?),
                )
            }
            Self::Cable(i, rule) => {
                let (dx, grads) = rule.reverse(g)?;
                for (k, t) in grads.into_iter().enumerate() {
                    weight(i, k, t)?;
                }
                feed(s.a, dx)
            }
            Self::Layout => {
                if let Op::AppendAttentionToken(_) = s.op {
                    if let Some(b) = s.b {
                        feed(b, g.map(|v| x.0.attention_token_bias_grad(v))?)?;
                    }
                    return feed(s.a, g.map(|v| x.0.attention_token_input_grad(v))?);
                }
                if let Op::Function(F::Concat(d)) = s.op {
                    let b = s.b.unwrap();
                    feed(
                        b,
                        g.map(|v| v.narrow(d, x.0.shape()[d], values[b].0.shape()[d]))?,
                    )?;
                }
                feed(s.a, g.map(|v| s.layout_vjp(&x.0, v))?)
            }
        }
    }
}

impl CableRule<'_> {
    fn reverse(&self, g: Dual) -> Result<(Dual, Vec<GpuTensor>)> {
        let seed = g.map(|t| {
            if self.rate {
                let shape = self.pass.output().shape();
                let mut repeats = vec![1; shape.len()];
                repeats[0] = shape[0];
                t.scale(1. / shape[0] as f32)?
                    .unsqueeze(0)?
                    .repeat(&repeats)
            } else {
                t.spike_layout(self.mode, true)
            }
        })?;
        let dir = cable_direction(&self.dir, self.params, self.synapses);
        let base = self.pass.backward(&seed.0, None)?;
        let cross = self.pass.backward(&seed.1, None)?;
        let hv = self.pass.hessian_vector_product(&dir, &seed.0, None)?;
        let dx = Dual(base.grad_input, hv.grad_input.add(&cross.grad_input)?)
            .map(|t| t.spike_layout(self.mode, false))?;
        let params = |p: GpuCableGradients| {
            std::iter::once(p.grad_channels)
                .chain(p.grad_synapse_log_gains)
                .chain(p.grad_geometry_log_gains)
        };
        let grads = params(hv)
            .zip(params(cross))
            .map(|(a, b)| a.add(&b))
            .collect::<Result<_>>()?;
        Ok((dx, grads))
    }
}
