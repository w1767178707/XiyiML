//! Matrix-free forward-over-reverse in double precision.
//! One primal tape fixes dropout samples, masks and HH integration endpoints.
use super::*;
use crate::ModelDirection;

struct Tangents {
    slots: Vec<V>,
    weights: Vec<Option<V>>,
}
fn direction(like: &V, d: Option<&Tensor>) -> Result<V> {
    if let Some(t) = d {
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
        Ok(Tangents { slots, weights })
    }

    fn pushforward(&self, tape: &Tape, d: &mut Tangents) -> Result<()> {
        for (j, step) in self.steps.iter().enumerate() {
            let k = &self.kernels[step.kernel];
            let x = &tape.values[step.x];
            let dx = &d.slots[step.x];
            let y = || &tape.values[step.y.unwrap()];
            let dy = || &d.slots[step.y.unwrap()];
            let w = |i: usize| k.slots.get(i).and_then(|&slot| d.weights[slot].as_ref());
            let out = &tape.values[self.inputs + j];
            let val = match &k.op {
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
                Op::Cable(h) => {
                    let Saved::Cable(state) = &tape.saved[j] else {
                        unreachable!()
                    };
                    let (layout, pass) = state.as_ref();
                    let seq = layout.convert(dx, 0)?;
                    let z = pass.jvp(&d.hh(&k.slots, h, &seq))?;
                    layout.convert(&z, if h.source().is_rate() { 2 } else { 1 })?
                }
                Op::Random(_) => {
                    if let Saved::Tensor(slope) = &tape.saved[j] {
                        dx.binary(10, slope)?
                    } else {
                        dx.clone()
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
                Op::Stack(frames) => sequence::stack(&d.slots, frames)?,
                Op::Choose(no) => x.choose64(dy(), &d.slots[*no])?,
                Op::Binary(8 | 9) => {
                    let Op::Binary(op) = k.op else { unreachable!() };
                    dx.binary(op, dy())?
                }
                Op::Binary(10) => dx.binary(10, y())?.binary(8, &x.binary(10, dy())?)?,
                Op::Binary(11) => dx.binary(9, &out.binary(10, dy())?)?.binary(11, y())?,
                Op::Binary(_) => unreachable!(),
                Op::Matrix => dx.matmul64(y())?.binary(8, &x.matmul64(dy())?)?,
                Op::Mse => x
                    .binary(9, y())?
                    .binary(10, &dx.binary(9, dy())?)?
                    .fold(&[])?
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
            Op::Point(code, _, _) if !matches!(code, 0 | 4) => {
                let eval = if matches!(code, 1 | 2 | 6 | 7) {
                    out
                } else {
                    x
                };
                eval.binary(code + 32, &g.binary(10, dx)?)?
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
            Op::Binary(10 | 11) | Op::Matrix | Op::Mse => {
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
                add(&mut h.inputs[i], r.fold(y.shape())?)?;
                l.fold(x.shape())?
            }
            _ => return Ok(()),
        };
        add(&mut h.inputs[step.x], term)
    }

    pub(crate) fn jvp(&self, x: &[&Tensor], d: &ModelDirection<'_>) -> Result<Vec<Tensor>> {
        if let Some(scan) = self.scan {
            return self.expand_host(scan, x)?.jvp(x, d);
        }
        let inputs = self.upload(x)?;
        let mut t = self.tangents(&inputs, d)?;
        self.gpu
            .segment(|| self.pushforward(&self.forward(&inputs, true)?, &mut t))?;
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
        let inputs = self.upload(x)?;
        let seeds = self.upload(seeds)?;
        let mut t = self.tangents(&inputs, d)?;
        let (tape, h) = self.gpu.segment(|| {
            let tape = self.forward(&inputs, true)?;
            self.pushforward(&tape, &mut t)?;
            let (mut first, mut second) = if mse {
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
            for j in (0..self.steps.len()).rev() {
                let i = self.inputs + j;
                if let Some(g) = first.inputs[i].take() {
                    self.curvature(&tape, &t, j, &g, &mut second)?;
                    self.pullback(&tape, j, g, &mut first, false)?;
                }
                if let Some(h) = second.inputs[i].take() {
                    self.pullback(&tape, j, h, &mut second, true)?;
                }
            }
            second.inputs.truncate(self.inputs);
            Ok((tape, second))
        })?;
        self.download_gradients(&tape, h)
    }
}
