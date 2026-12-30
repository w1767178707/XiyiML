//! Matrix-free forward-over-reverse in double precision.
//! One primal tape fixes dropout samples, masks and HH integration endpoints.
use super::*;
use crate::ModelDirection;

pub(super) struct Tangents {
    pub(super) slots: Vec<V>,
    pub(super) weights: Vec<Option<V>>,
    pub(super) blocks: HashMap<usize, Tangents>,
}
fn direction(like: &V, d: Option<&Tensor>) -> Result<V> {
    if let Some(t) = d {
        if like.tokens.is_some() {
            return Err(invalid(
                "embedding IDs are discrete and do not accept tangents",
            ));
        }
        if t.shape() != like.shape() {
            return Err(invalid("F64 tangent shape mismatch"));
        }
        like.gpu().upload_cable_f64(t)
    } else {
        V::allocate(like.gpu(), like.shape())
    }
}
impl Tangents {
    fn hh<'a>(
        &'a self,
        slots: &[usize],
        cell: &GpuHhLayer64<'_>,
        seq: &'a V,
    ) -> GpuCableDirection<'a, V> {
        let mut iter = slots.iter().map(|&i| self.weights[i].as_ref());
        let channels = iter.next().flatten();
        let synapse_log_gains = cell
            .cell
            .synapses
            .as_ref()
            .and_then(|_| iter.next().flatten());
        GpuCableDirection {
            input: Some(seq),
            initial: None,
            channels,
            synapse_log_gains,
            geometry_log_gains: iter.next().flatten(),
        }
    }
}

impl local::Trace<'_> {
    fn directions(&self, step: &Step, k: &Kernel, d: &Tangents) -> Result<Tangents> {
        let mut slots = step.ports().map(|i| d.slots[i].clone()).collect::<Vec<_>>();
        for &slot in &k.slots {
            slots.push(match &d.weights[slot] {
                Some(t) => t.clone(),
                None => V::allocate(&self.plan.gpu, self.tape.values[slots.len()].shape())?,
            });
        }
        for t in &self.tape.values[slots.len()..self.plan.inputs] {
            slots.push(V::allocate(&self.plan.gpu, t.shape())?);
        }
        let mut nested = Tangents {
            slots,
            weights: vec![],
            blocks: HashMap::new(),
        };
        self.plan.pushforward(&self.tape, &mut nested)?;
        Ok(nested)
    }
}

impl Model64<'_> {
    fn tangents(&self, inputs: &[V], d: &ModelDirection<'_>) -> Result<Tangents> {
        self.check_flags()?;
        if (!d.inputs.is_empty() && d.inputs.len() != self.inputs)
            || (!d.parameters.is_empty() && d.parameters.len() != self.params.len())
        {
            return Err(invalid(
                "expected one tangent per input and parameter or empty slices",
            ));
        }
        let mut slots = Vec::with_capacity(self.inputs + self.steps.len());
        for (i, t) in inputs.iter().enumerate() {
            slots.push(direction(t, d.inputs.get(i).copied().flatten())?);
        }
        let mut weights = Vec::with_capacity(self.params.len());
        for (i, p) in self.weights().into_iter().enumerate() {
            let entry = d.parameters.get(i).copied().flatten();
            if entry.is_some() && !self.active[i] {
                return Err(invalid("direction for frozen F64 parameter"));
            }
            weights.push(entry.map(|t| direction(p, Some(t))).transpose()?);
        }
        Ok(Tangents {
            slots,
            weights,
            blocks: HashMap::new(),
        })
    }

    fn pushforward(&self, tape: &Tape, d: &mut Tangents) -> Result<()> {
        self.pushforward_stream(tape, d, None)
    }
    pub(super) fn pushforward_stream(
        &self,
        tape: &Tape,
        d: &mut Tangents,
        mut stream: Option<&mut spike::DualForward<'_>>,
    ) -> Result<()> {
        for (j, step) in self.steps.iter().enumerate() {
            let k = &self.kernels[step.kernel];
            let x = &tape.values[step.x];
            let dx = &d.slots[step.x];
            let y = || &tape.values[step.y.unwrap()];
            let dy = || &d.slots[step.y.unwrap()];
            let w = |i: usize| k.slots.get(i).and_then(|&slot| d.weights[slot].as_ref());
            let out = &tape.values[self.inputs + j];
            let val = match &k.op {
                Op::Flow(_) => {
                    let Saved::Flow(s) = &tape.saved[j] else {
                        unreachable!()
                    };
                    flow::directional(&s[0], &s[1], dx, dy())?
                }
                Op::Local(_) => {
                    let Saved::Local(trace) = &tape.saved[j] else {
                        unreachable!()
                    };
                    let t = trace.directions(step, k, d)?;
                    let out = t.slots[trace.plan.outputs[0]].clone();
                    d.blocks.insert(j, t);
                    out
                }
                Op::Weight(v) => match w(0) {
                    Some(t) => t.clone(),
                    None => V::allocate(&self.gpu, v.shape())?,
                },
                Op::Linear(weight, _) => {
                    let a = dx.matrix()?.mm(weight, false, true, w(1))?;
                    match w(0) {
                        Some(dw) => a.binary(8, &x.matrix()?.mm(dw, false, true, None)?)?,
                        None => a,
                    }
                    .reshape(out.shape())?
                }
                Op::Conv(c) => {
                    let a = c.with_weights(&c.weight, w(1)).forward(dx)?.0;
                    match w(0) {
                        Some(dw) => a.binary(8, &c.with_weights(dw, None).forward(x)?.0)?,
                        None => a,
                    }
                }
                Op::Flex(m) => match &mut stream {
                    Some(stage) if m.stateful() => stage.step(x, dx)?,
                    _ => m.product(x, dx, w, None)?.0,
                },
                Op::Cable(h) => {
                    let Saved::Cable(state) = &tape.saved[j] else {
                        unreachable!()
                    };
                    let (layout, pass) = state.as_ref();
                    let seq = layout.convert(dx, 0)?;
                    let z = pass.jvp(&d.hh(&k.slots, h, &seq))?;
                    layout.convert(&z, if h.source().is_rate() { 2 } else { 1 })?
                }
                Op::Embedding(e) => match w(0) {
                    Some(dw) => e.tangent(x, dw)?,
                    None => V::allocate(&self.gpu, out.shape())?,
                },
                Op::Norm(n) => {
                    let Saved::Norm(s) = &tape.saved[j] else {
                        unreachable!()
                    };
                    n.jvp(x, s, dx, w(0), w(1))?
                }
                Op::Random(_) => {
                    if let Saved::Tensor(slope) = &tape.saved[j] {
                        dx.binary(10, slope)?
                    } else {
                        dx.clone()
                    }
                }
                Op::Softmax2d => out.softmax_grad64(axis(x, -3)?, dx, false, false)?,
                Op::MaskedSoftmax => out.softmax_grad64(axis(x, -1)?, dx, false, false)?,
                Op::Softmax(d, log, neg) => {
                    let i = axis(x, *d)?;
                    if *log {
                        let avg = out
                            .point(6, out, 0., 0.)?
                            .binary(10, dx)?
                            .reduce(i, true, false)?;
                        dx.binary(9, &avg)?
                    } else {
                        out.softmax_grad64(i, dx, false, *neg)?
                    }
                }
                Op::Point(code, a, b) => {
                    let eval = if matches!(code, 1 | 2 | 6 | 7) {
                        out
                    } else {
                        x
                    };
                    eval.point(code + 16, dx, *a, *b)?
                }
                Op::Grid(m) => m.apply(x, y(), Some((dx, dy())))?,
                Op::Spatial(m) => m.jvp(x, dx, &tape.saved[j])?,
                Op::Stack(frames) => sequence::stack(&d.slots, frames)?,
                Op::Choose => x.choose64(dy(), &d.slots[step.z.unwrap()])?,
                Op::Rows(row) => row.run(x, Some(dx), None)?,
                Op::Binary(8 | 9) => {
                    let Op::Binary(op) = k.op else { unreachable!() };
                    dx.binary(op, dy())?
                }
                Op::Binary(10) => dx.binary(10, y())?.binary(8, &x.binary(10, dy())?)?,
                Op::Binary(11) => dx.binary(9, &out.binary(10, dy())?)?.binary(11, y())?,
                Op::Binary(code) => x
                    .point(*code, y(), 1., 0.)?
                    .binary(10, dx)?
                    .binary(8, &x.point(*code, y(), 2., 0.)?.binary(10, dy())?)?,
                Op::Matrix => dx.matmul64(y())?.binary(8, &x.matmul64(dy())?)?,
                Op::Mse => x
                    .binary(9, y())?
                    .binary(10, &dx.binary(9, dy())?)?
                    .fold_to(&[])?
                    .scaled(2. / x.numel() as f64)?,
                Op::Detach => V::allocate(&self.gpu, x.shape())?,
                op => op.layout(dx, step.y.map(|i| &d.slots[i]))?,
            };
            d.slots.push(val);
        }
        Ok(())
    }

    // d(J^T g) = J^T dg + (dJ)^T g. The ordinary pullback supplies
    // the first part. Only operations with a changing Jacobian enter here.
    fn curvature(
        &self,
        tape: &Tape,
        d: &Tangents,
        j: usize,
        g: &V,
        h: &mut Gradients,
    ) -> Result<()> {
        let step = &self.steps[j];
        let k = &self.kernels[step.kernel];
        let x = &tape.values[step.x];
        let dx = &d.slots[step.x];
        let out = &tape.values[self.inputs + j];
        let mut weight = |i: usize, v: V| {
            let index = k.slots[i];
            if self.active[index] {
                add(&mut h.weights[index], v)
            } else {
                Ok(())
            }
        };
        let term = match &k.op {
            Op::Norm(n) => {
                let Saved::Norm(s) = &tape.saved[j] else {
                    unreachable!()
                };
                let dw = k.slots.first().and_then(|&i| d.weights[i].as_ref());
                let scale_grad = k.slots.first().is_some_and(|&i| self.active[i]);
                n.reverse(x, s, g, Some((dx, dw)), [scale_grad, false], &mut weight)?
            }

            Op::Flow(_) => {
                let Saved::Flow(s) = &tape.saved[j] else {
                    unreachable!()
                };
                let i = step.y.unwrap();
                let du = &d.slots[i];
                let rhs = flow::directional(&s[3], &s[4], dx, du)?.binary(10, g)?;
                add(&mut h.inputs[i], rhs.fold_to(tape.values[i].shape())?)?;
                flow::directional(&s[2], &s[3], dx, du)?.binary(10, g)?
            }
            Op::Softmax(..) | Op::Softmax2d | Op::MaskedSoftmax => {
                let (axis_id, log, neg) = match k.op {
                    Op::Softmax2d => (axis(x, -3)?, false, false),
                    Op::Softmax(dim, l, n) => (axis(x, dim)?, l, n),
                    _ => (axis(x, -1)?, false, false),
                };
                let dout = &d.slots[self.inputs + j];
                if log {
                    out.point(6, out, 0., 0.)?
                        .binary(10, dout)?
                        .binary(12, &g.reduce(axis_id, true, false)?)?
                } else {
                    let avg = out.binary(10, g)?.reduce(axis_id, true, false)?;
                    let change = dout.binary(10, g)?.reduce(axis_id, true, false)?;
                    let v = dout
                        .binary(10, &g.binary(9, &avg)?)?
                        .binary(9, &out.binary(10, &change)?)?;
                    if neg { v.scaled(-1.)? } else { v }
                }
            }
            Op::Point(code, a, b) if !matches!(code, 0 | 4) => {
                let eval = if matches!(code, 1 | 2 | 6 | 7) {
                    out
                } else {
                    x
                };
                eval.point(code + 32, &g.binary(10, dx)?, *a, *b)?
            }
            Op::Linear(..) => {
                let grad = g.matrix()?;
                if self.active[k.slots[0]] {
                    weight(0, grad.mm(&dx.matrix()?, true, false, None)?)?;
                }
                let Some(dw) = &d.weights[k.slots[0]] else {
                    return Ok(());
                };
                grad.mm(dw, false, false, None)?.reshape(x.shape())?
            }
            Op::Conv(c) => {
                let Some(dw) = &d.weights[k.slots[0]] else {
                    if self.active[k.slots[0]] {
                        weight(0, c.weight_gradient(dx, g)?)?;
                    }
                    return Ok(());
                };
                let t = c.with_weights(dw, None);
                let (input, dw, _) = t.backward(
                    x.shape(),
                    &t.input(dx)?,
                    g,
                    [self.active[k.slots[0]], false],
                )?;
                if let Some(dw) = dw {
                    weight(0, dw)?;
                }
                input
            }
            Op::Flex(m) => {
                let (term, dw) = m.product(x, dx, |i| d.weights[k.slots[i]].as_ref(), Some(g))?;
                for (i, v) in dw.into_iter().enumerate() {
                    weight(i, v)?;
                }
                term
            }
            Op::Cable(cell) => {
                let Saved::Cable(state) = &tape.saved[j] else {
                    unreachable!()
                };
                let (layout, pass) = state.as_ref();
                let seq = layout.convert(dx, 0)?;
                let seed = layout.convert(g, if cell.source().is_rate() { 3 } else { 0 })?;
                let hv = pass.hessian_vector_product(&d.hh(&k.slots, cell, &seq), &seed, None)?;
                for (i, v) in std::iter::once(hv.grad_channels)
                    .chain(hv.grad_synapse_log_gains)
                    .chain(hv.grad_geometry_log_gains)
                    .enumerate()
                {
                    weight(i, v)?;
                }
                layout.convert(&hv.grad_input, 1)?
            }
            Op::Grid(m) => {
                let i = step.y.unwrap();
                let (gx, gg) = m.reverse(x, &tape.values[i], g, Some((dx, &d.slots[i])))?;
                add(&mut h.inputs[i], gg)?;
                gx
            }
            Op::Spatial(m) => {
                let Some(hv) = m.curvature(x, dx, g, &d.slots[self.inputs + j], &tape.saved[j])?
                else {
                    return Ok(());
                };
                hv
            }
            Op::Rows(row) => row.run(x, Some(dx), Some(g))?,
            Op::Binary(10 | 11 | 210..=213) | Op::Matrix | Op::Mse => {
                let i = step.y.unwrap();
                let y = &tape.values[i];
                let dy = &d.slots[i];
                let (l, r) = match k.op {
                    Op::Binary(10) => (g.binary(10, dy)?, g.binary(10, dx)?),
                    Op::Binary(11) => {
                        let gx = g.binary(11, y)?;
                        let l = gx.binary(12, &dy.binary(11, y)?)?;
                        let r = gx
                            .binary(12, &d.slots[self.inputs + j])?
                            .binary(9, &l.binary(10, out)?)?;
                        (l, r)
                    }
                    Op::Binary(code) => {
                        let cross = x.point(code, y, 4., 0.)?;
                        let a = x
                            .point(code, y, 3., 0.)?
                            .binary(10, dx)?
                            .binary(8, &cross.binary(10, dy)?)?;
                        let b = x
                            .point(code, y, 5., 0.)?
                            .binary(10, dy)?
                            .binary(8, &cross.binary(10, dx)?)?;
                        (g.binary(10, &a)?, g.binary(10, &b)?)
                    }
                    Op::Matrix => dx.matmul_grad(dy, g)?,
                    Op::Mse => {
                        let l = dx
                            .binary(9, dy)?
                            .binary(10, g)?
                            .scaled(2. / x.numel() as f64)?;
                        (l.clone(), l.scaled(-1.)?)
                    }
                    _ => unreachable!(),
                };
                add(&mut h.inputs[i], r.fold_to(y.shape())?)?;
                l.fold_to(x.shape())?
            }
            _ => return Ok(()),
        };
        add(&mut h.inputs[step.x], term)
    }

    pub(crate) fn jvp(&self, x: &[&Tensor], d: &ModelDirection<'_>) -> Result<Vec<Tensor>> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.jvp(x, d);
        }
        let inputs = self.upload_inputs(x)?;
        let mut t = self.tangents(&inputs, d)?;
        self.gpu
            .segment(|| self.pushforward(&self.forward_mode(&inputs, true, true)?, &mut t))?;
        download(
            &self.gpu,
            &self
                .outputs
                .iter()
                .map(|&i| &t.slots[i])
                .collect::<Vec<_>>(),
        )
    }

    pub(crate) fn hvp(
        &self,
        x: &[&Tensor],
        d: &ModelDirection<'_>,
        seeds: &[&Tensor],
        mse: bool,
    ) -> Result<ModelGradients> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.hvp(x, d, seeds, mse);
        }
        let inputs = self.upload_inputs(x)?;
        let seeds = self.upload(seeds)?;
        let mut t = self.tangents(&inputs, d)?;
        let (encoder, (tape, h)) = self.gpu.capture(|| {
            let tape = self.forward_mode(&inputs, true, true)?;
            self.pushforward(&tape, &mut t)?;
            let (first, second) = if mse {
                let ([i], [target]) = (self.outputs.as_slice(), seeds.as_slice()) else {
                    return Err(invalid("expected a single MSE output"));
                };
                let out = &tape.values[*i];
                if out.shape() != target.shape() {
                    return Err(invalid("MSE target shape mismatch"));
                }
                let scale = 2. / out.numel() as f64;
                (
                    self.seeded(&tape, &[out.binary(9, target)?.scaled(scale)?])?,
                    self.seeded(&tape, &[t.slots[*i].scaled(scale)?])?,
                )
            } else {
                let first = self.seeded(&tape, &seeds)?;
                let zeros = seeds
                    .iter()
                    .map(|s| V::allocate(&self.gpu, s.shape()))
                    .collect::<Result<Vec<_>>>()?;
                (first, self.seeded(&tape, &zeros)?)
            };
            let (_, second) = self.reverse_higher(&tape, &t, first, second)?;
            Ok((tape, second))
        })?;
        self.download_gradients(encoder, &tape, h)
    }

    fn reverse_higher(
        &self,
        tape: &Tape,
        t: &Tangents,
        mut first: Gradients,
        mut second: Gradients,
    ) -> Result<(Gradients, Gradients)> {
        for j in (0..self.steps.len()).rev() {
            self.reverse_step(tape, t, j, &mut first, &mut second)?;
        }
        first.inputs.truncate(self.inputs);
        second.inputs.truncate(self.inputs);
        Ok((first, second))
    }

    pub(super) fn reverse_step(
        &self,
        tape: &Tape,
        t: &Tangents,
        j: usize,
        first: &mut Gradients,
        second: &mut Gradients,
    ) -> Result<()> {
        let i = self.inputs + j;
        if let Some(g) = first.inputs[i].take() {
            // Carry both adjoints through each block in one reverse sweep,
            // reusing its saved primal draws and forward tangents.
            if let Saved::Local(trace) = &tape.saved[j] {
                let step = &self.steps[j];
                let kernel = &self.kernels[step.kernel];
                let Op::Local(block) = &kernel.op else {
                    unreachable!()
                };
                let a = trace.plan.seeded(&trace.tape, &[g])?;
                let mut b = Gradients {
                    inputs: vec![None; trace.tape.values.len()],
                    weights: vec![],
                    boundaries: vec![],
                };
                b.inputs[trace.plan.outputs[0]] = second.inputs[i].take();
                let (a, b) = trace
                    .plan
                    .reverse_higher(&trace.tape, &t.blocks[&j], a, b)?;
                block.scatter(step, a, &mut first.inputs, &mut |_, _| Ok(()))?;
                block.scatter(step, b, &mut second.inputs, &mut |n, v| {
                    let slot = kernel.slots[n];
                    if self.active[slot] {
                        add(&mut second.weights[slot], v)?;
                    }
                    Ok(())
                })?;
                return Ok(());
            }
            self.curvature(tape, t, j, &g, second)?;
            self.pullback(tape, j, g, first, false)?;
        }
        if let Some(h) = second.inputs[i].take() {
            self.pullback(tape, j, h, second, true)?;
        }
        Ok(())
    }
}
