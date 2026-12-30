//! Analytic recurrent JVP and forward-over-reverse. Only higher-order calls
//! unroll the recurrence. Ordinary training uses the fused BPTT kernels.
use super::*;
use crate::recurrent::{Kind, Shape};

/// The first slots are the input, parameters, zero hidden and zero cell.
/// Subsequent steps reuse the graph's existing tensor and activation rules.
pub(in crate::accelerate::graph::higher) struct Unroll {
    values: Vec<Dual>,
    steps: Vec<(Step, Rule<'static>)>,
    params: usize,
}

impl Unroll {
    fn step(&mut self, a: usize, b: Option<usize>, op: Op) -> Result<usize> {
        let step = Step { a, b, op };
        let (out, rule) = step.pushforward(&self.values, &[], &[], &[])?;
        self.steps.push((step, rule));
        self.values.push(out);
        Ok(self.values.len() - 1)
    }
    fn unary(&mut self, a: usize, op: F) -> Result<usize> {
        self.step(a, None, Op::Function(op))
    }
    fn binary(&mut self, a: usize, b: usize, op: F) -> Result<usize> {
        self.step(a, Some(b), Op::Function(op))
    }
    fn activate(&mut self, x: usize, act: Activation) -> Result<usize> {
        self.step(x, None, Op::Pointwise(vec![act.params()?]))
    }
    fn linear(&mut self, x: usize, wt: usize, bias: Option<usize>) -> Result<usize> {
        let y = self.binary(x, wt, F::Matmul)?;
        if let Some(b) = bias {
            self.binary(y, b, F::Add)
        } else {
            Ok(y)
        }
    }
    fn join(&mut self, rows: &[usize]) -> Result<usize> {
        if rows.is_empty() {
            return Err(invalid("empty recurrent sequence"));
        }
        if let [x] = rows {
            return Ok(*x);
        }
        let (left, right) = rows.split_at(rows.len() / 2);
        let a = self.join(left)?;
        let b = self.join(right)?;
        self.binary(a, b, F::Concat(0))
    }

    pub(super) fn forward(op: &GpuRecurrent, x: &Dual, dw: &[GpuTensor]) -> Result<(Dual, Self)> {
        let s = op.layout(&x.0)?;
        let mut values = vec![x.clone()];
        for (w, d) in op.parameters().iter().zip(dw) {
            values.push(Dual(w.clone(), d.clone()));
        }
        for width in [op.width(), op.config.hidden_size] {
            let zero = x.0.gpu.allocate(&[s.batch, width])?;
            values.push(Dual(zero.clone(), zero));
        }
        let mut tape = Self {
            values,
            steps: vec![],
            params: dw.len(),
        };
        let mut f = tape.unary(0, F::Reshape(vec![s.rows as isize, -1]))?;
        let (b, t) = (s.batch as isize, s.time as isize);
        for layer in 0..op.config.num_layers {
            if layer > 0
                && let Some(slope) = op.interlayer_slope(&s)?
            {
                let dropped = tape.values[f].map(|v| v.mul(&slope))?;
                let step = Step {
                    a: f,
                    b: None,
                    op: Op::Layer(0),
                };
                tape.steps
                    .push((step, Rule::Layer(0, Layer::Sample(slope))));
                f = tape.values.len();
                tape.values.push(dropped);
            }
            // The gate projections use [time * batch, features] so each time
            // step is a contiguous range and W_ih is applied just once.
            if op.config.batch_first {
                f = tape.unary(f, F::Reshape(vec![b, t, -1]))?;
                f = tape.unary(f, F::Transpose(0, 1))?;
                f = tape.unary(f, F::Reshape(vec![s.rows as isize, -1]))?;
            }
            let first = layer * op.dirs();
            let forward = tape.direction(op, &s, f, first)?;
            f = if op.dirs() == 2 {
                let reverse = tape.direction(op, &s, f, first + 1)?;
                tape.binary(forward, reverse, F::Concat(1))?
            } else {
                forward
            };
            if op.config.batch_first {
                f = tape.unary(f, F::Reshape(vec![t, b, -1]))?;
                f = tape.unary(f, F::Transpose(0, 1))?;
                f = tape.unary(f, F::Reshape(vec![s.rows as isize, -1]))?;
            }
        }
        let out = tape.unary(
            f,
            F::Reshape(s.output.into_iter().map(|d| d as isize).collect()),
        )?;
        Ok((tape.values[out].clone(), tape))
    }

    fn direction(
        &mut self,
        op: &GpuRecurrent,
        s: &Shape,
        input: usize,
        index: usize,
    ) -> Result<usize> {
        let stride = self.params / (op.config.num_layers * op.dirs());
        let iw = 1 + index * stride;
        let hw = iw + 1 + usize::from(op.bias);
        let wi = self.unary(iw, F::Transpose(0, 1))?;
        let wh = self.unary(hw, F::Transpose(0, 1))?;
        let projected = self.linear(input, wi, op.bias.then_some(iw + 1))?;
        let projection = if op.config.proj_size != 0 {
            Some(self.unary(iw + stride - 1, F::Transpose(0, 1))?)
        } else {
            None
        };
        let mut h = self.params + 1;
        let mut c = self.params + 2;
        let mut rows = vec![0; s.time];
        let width = op.config.hidden_size;
        let gate = |i| F::Narrow(1, i * width, width);
        for step in 0..s.time {
            let t = if index.is_multiple_of(op.dirs()) {
                step
            } else {
                s.time - 1 - step
            };
            let x = self.unary(projected, F::Narrow(0, t * s.batch, s.batch))?;
            let y = self.linear(h, wh, op.bias.then_some(hw + 1))?;
            h = match op.kind {
                Kind::Tanh | Kind::Relu => {
                    let sum = self.binary(x, y, F::Add)?;
                    self.activate(
                        sum,
                        if op.kind == Kind::Tanh {
                            Activation::Tanh
                        } else {
                            Activation::Relu
                        },
                    )?
                }
                Kind::Gru => {
                    let mut sigmoid_gate = |i| {
                        let a = self.unary(x, gate(i))?;
                        let b = self.unary(y, gate(i))?;
                        let sum = self.binary(a, b, F::Add)?;
                        self.activate(sum, Activation::Sigmoid)
                    };
                    let r = sigmoid_gate(0)?;
                    let z = sigmoid_gate(1)?;
                    let a = self.unary(x, gate(2))?;
                    let b = self.unary(y, gate(2))?;
                    let rb = self.binary(r, b, F::Mul)?;
                    let sum = self.binary(a, rb, F::Add)?;
                    let n = self.activate(sum, Activation::Tanh)?;
                    let diff = self.binary(h, n, F::Sub)?;
                    let carry = self.binary(z, diff, F::Mul)?;
                    self.binary(n, carry, F::Add)?
                }
                Kind::Lstm => {
                    let sum = self.binary(x, y, F::Add)?;
                    let mut get = |i, act| {
                        let part = self.unary(sum, gate(i))?;
                        self.activate(part, act)
                    };
                    let i = get(0, Activation::Sigmoid)?;
                    let f = get(1, Activation::Sigmoid)?;
                    let g = get(2, Activation::Tanh)?;
                    let o = get(3, Activation::Sigmoid)?;
                    let old = self.binary(f, c, F::Mul)?;
                    let update = self.binary(i, g, F::Mul)?;
                    c = self.binary(old, update, F::Add)?;
                    let exposed = self.activate(c, Activation::Tanh)?;
                    let raw = self.binary(o, exposed, F::Mul)?;
                    if let Some(w) = projection {
                        self.binary(raw, w, F::Matmul)?
                    } else {
                        raw
                    }
                }
            };
            rows[t] = h;
        }
        self.join(&rows)
    }

    pub(super) fn backward(
        self,
        g: Dual,
        weight: &mut dyn FnMut(usize, GpuTensor) -> Result<()>,
    ) -> Result<Dual> {
        let mut adj = vec![None; self.values.len()];
        *adj.last_mut().unwrap() = Some(g);
        for (j, (s, rule)) in self.steps.into_iter().enumerate().rev() {
            let out = j + self.params + 3;
            let Some(seed) = adj[out].take() else {
                continue;
            };
            rule.pullback(
                &s,
                &self.values,
                &self.values[out],
                seed,
                &mut |i, d| {
                    accumulate(&mut adj[i], d.map(|v| v.fold_to(self.values[i].0.shape()))?)
                },
                &mut |_, _, _| Err(invalid("unexpected weight in recurrent expression")),
            )?;
        }
        for k in 0..self.params {
            if let Some(d) = adj[k + 1].take() {
                weight(k, d.1)?;
            }
        }
        adj[0]
            .take()
            .ok_or_else(|| invalid("missing recurrent input adjoint"))
    }
}
