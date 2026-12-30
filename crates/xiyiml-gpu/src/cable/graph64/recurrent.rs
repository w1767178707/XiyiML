//! Build a native F64 scan using one input projection per layer and direction.
use super::*;
use crate::accelerate::dropout::Dropout;
pub(super) use crate::recurrent::Spec;
use crate::recurrent::{GpuRecurrent, Kind};

impl GpuTensor64 {
    pub(crate) fn recurrent_projection(&self, w: &Self, bias: Option<&Self>) -> Result<Self> {
        self.mm(w, false, true, bias)
    }
}

pub(super) fn lower<'a>(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<local::Block<'a>>> {
    let Some((source, config, kind, cell)) = GpuRecurrent::descriptor(any) else {
        return Ok(None);
    };
    let params = source.parameters();
    let bias = GpuRecurrent::validate_parameters(&params, &config, kind, DType::F64)?;
    let weights = params
        .iter()
        .map(|p| gpu.upload_cable_f64(p))
        .collect::<Result<_>>()?;
    let dropout = if config.num_layers > 1 && config.dropout > 0. {
        Some(random64::Random::Drop(Dropout::dense(
            gpu,
            source,
            config.dropout,
        )?))
    } else {
        None
    };
    Ok(Some(local::Block {
        kind: local::Kind::Recurrent(Spec {
            config,
            kind,
            cell,
            bias,
        }),
        weights,
        dropout,
    }))
}

struct Scan {
    batch: usize,
    time: usize,
    weights: usize,
    hidden: usize,
    cell: Option<usize>,
    // In the explicit plan each layer/direction owns one leading state slice.
    explicit: bool,
    final_h: Vec<usize>,
    final_c: Vec<usize>,
}

impl<'a> Model64<'a> {
    pub(crate) fn bind_recurrent<M: Module + 'static>(
        gpu: &Gpu,
        layer: &'a M,
        shape: &[usize],
    ) -> Result<Self> {
        let Some(local::Block {
            kind: local::Kind::Recurrent(spec),
            weights,
            dropout,
        }) = lower(gpu, layer)?
        else {
            return Err(invalid("expected an RNN, GRU, LSTM or recurrent cell"));
        };
        if spec.cell && shape.len() > 2 {
            return Err(invalid("cell input must be [I] or [B,I]"));
        }
        let (batch, time) = spec.dimensions(shape)?;
        gpu.check_cable_shape(shape)?;
        let mut p = Self::blank(gpu, layer);
        let lstm = spec.kind == Kind::Lstm;
        p.inputs = 2 + usize::from(lstm);
        for (value, host) in weights.into_iter().zip(layer.parameters()) {
            p.push(0, None, Op::Weight(value), vec![host])?;
        }
        // Check all bound dimensions before the first recurrent kernel. An
        // equally sized tensor in a different layout must not silently reshape.
        let mut check = |slot, shape: &[usize]| -> Result<()> {
            p.one(slot, Op::Shape(F::ExpectRank(shape.len())))?;
            for (axis, &width) in shape.iter().enumerate() {
                p.one(slot, Op::Shape(F::ExpectDim(axis, width, Some(width))))?;
            }
            Ok(())
        };
        check(0, shape)?;
        check(1, &spec.state_shape(shape, batch, spec.width()))?;
        if lstm {
            check(2, &spec.state_shape(shape, batch, spec.config.hidden_size))?;
        }
        let states = spec.config.num_layers * (1 + usize::from(spec.config.bidirectional));
        let hidden = p.reshape(1, &[states, batch, spec.width()])?;
        let cell = lstm
            .then(|| p.reshape(2, &[states, batch, spec.config.hidden_size]))
            .transpose()?;
        let scan = Scan {
            batch,
            time,
            weights: p.inputs,
            hidden,
            cell,
            explicit: true,
            final_h: vec![],
            final_c: vec![],
        };
        spec.compile_scan(&mut p, shape, scan, dropout.as_ref())?;
        Ok(p)
    }
}

impl Spec {
    pub(super) fn scan(
        &self,
        x: &V,
        block: &local::Block,
        training: bool,
        history: &mut Saved,
    ) -> Result<V> {
        let stream = match &block.dropout {
            Some(random64::Random::Drop(d)) if d.distribution(x.shape(), x.numel())?.is_some() => {
                Some(&d.stream)
            }
            _ => None,
        };
        let (out, trace) =
            crate::GpuRecurrent64::scan_graph(x, self, &block.weights, stream, training)?;
        if let Some(t) = trace {
            *history = Saved::Recurrent(Box::new(t));
        }
        Ok(out)
    }

    fn width(&self) -> usize {
        if self.config.proj_size > 0 {
            self.config.proj_size
        } else {
            self.config.hidden_size
        }
    }
    fn state_shape(&self, input: &[usize], batch: usize, width: usize) -> Vec<usize> {
        let mut shape = Vec::new();
        if !self.cell {
            shape.push(self.config.num_layers * (1 + usize::from(self.config.bidirectional)));
        }
        if input.len() == if self.cell { 2 } else { 3 } {
            shape.push(batch);
        }
        shape.push(width);
        shape
    }
    fn dimensions(&self, shape: &[usize]) -> Result<(usize, usize)> {
        let (b, t, _) = crate::recurrent::dimensions(&self.config, self.kind, self.cell, shape)?;
        Ok((b, t))
    }
    pub(super) fn expand<'a>(
        &self,
        p: &mut Model64<'a>,
        inputs: &mut Vec<V>,
        dropout: Option<&random64::Random<'a>>,
    ) -> Result<usize> {
        let (batch, time) = self.dimensions(inputs[0].shape())?;
        let hidden = inputs.len();
        inputs.push(V::allocate(&p.gpu, &[batch, self.width()])?);
        let cell = if self.kind == Kind::Lstm {
            inputs.push(V::allocate(&p.gpu, &[batch, self.config.hidden_size])?);
            Some(hidden + 1)
        } else {
            None
        };
        p.inputs = inputs.len();
        let scan = Scan {
            batch,
            time,
            weights: 1,
            hidden,
            cell,
            explicit: false,
            final_h: vec![],
            final_c: vec![],
        };
        self.compile_scan(p, inputs[0].shape(), scan, dropout)
    }
    fn compile_scan<'a>(
        &self,
        p: &mut Model64<'a>,
        shape: &[usize],
        mut scan: Scan,
        dropout: Option<&random64::Random<'a>>,
    ) -> Result<usize> {
        let cfg = &self.config;
        let (batch, time) = (scan.batch, scan.time);
        let dirs = 1 + usize::from(cfg.bidirectional);
        let width = self.width();
        let mut output = shape.to_vec();
        *output.last_mut().unwrap() = dirs * width;
        let mut seq = if cfg.batch_first {
            let x = p.reshape(0, &[batch, time, cfg.input_size])?;
            p.one(x, Op::Transpose(0, 1))?
        } else {
            p.reshape(0, &[time, batch, cfg.input_size])?
        };
        for layer in 0..cfg.num_layers {
            let n = if layer == 0 {
                cfg.input_size
            } else {
                dirs * width
            };
            let flat = p.reshape(seq, &[time * batch, n])?;
            seq = self.direction(p, &mut scan, flat, layer * dirs, false)?;
            if dirs == 2 {
                let back = self.direction(p, &mut scan, flat, layer * dirs + 1, true)?;
                seq = p.two(seq, back, Op::Concat(2))?;
            }
            if layer + 1 < cfg.num_layers && dropout.is_some() {
                // The source draws its interlayer mask in batch-major order.
                let batch_major = p.one(seq, Op::Transpose(0, 1))?;
                let dropped = p.dropout(batch_major, dropout)?;
                seq = p.one(dropped, Op::Transpose(0, 1))?;
            }
        }
        // Each Select reads a unique time slot of a projected gate matrix.
        // Its reverse can write that range directly, avoiding quadratic scatters.
        p.streams = p.inputs + p.steps.len();
        if cfg.batch_first {
            seq = p.one(seq, Op::Transpose(0, 1))?;
        }
        let seq = p.reshape(seq, &output)?;
        if scan.explicit {
            p.outputs.push(seq);
            for (slots, width) in [(scan.final_h, width), (scan.final_c, cfg.hidden_size)] {
                if let Some(&first) = slots.first() {
                    let stacked = p.one(first, Op::Stack(slots))?;
                    let state = p.reshape(stacked, &self.state_shape(shape, batch, width))?;
                    p.outputs.push(state);
                }
            }
        }
        Ok(seq)
    }

    fn direction(
        &self,
        p: &mut Model64,
        s: &mut Scan,
        x: usize,
        index: usize,
        reverse: bool,
    ) -> Result<usize> {
        let stride = 1 + usize::from(self.bias);
        let projected = self.config.proj_size > 0;
        let base = s.weights + index * (stride * 2 + usize::from(projected));
        let wi = p.one(base, Op::Transpose(0, 1))?;
        let wh = p.one(base + stride, Op::Transpose(0, 1))?;
        let projection = projected
            .then(|| p.one(base + 2 * stride, Op::Transpose(0, 1)))
            .transpose()?;
        let mut all = p.two(x, wi, Op::Matrix)?;
        if self.bias {
            all = p.two(all, base + 1, Op::Binary(8))?;
        }
        let width = self.config.hidden_size;
        let all = p.reshape(all, &[s.time, s.batch, width * self.kind.gates()])?;
        let mut state = |slot| {
            if s.explicit {
                p.one(slot, Op::Select(0, index as isize))
            } else {
                Ok(slot)
            }
        };
        let mut h = state(s.hidden)?;
        let mut c = s.cell.map(state).transpose()?;
        let mut rows = vec![0; s.time];
        let gate = |i: usize| Op::Narrow(1, i * width, width);
        for step in 0..s.time {
            let t = if reverse { s.time - 1 - step } else { step };
            let x = p.one(all, Op::Select(0, t as isize))?;
            let mut y = p.two(h, wh, Op::Matrix)?;
            if self.bias {
                y = p.two(y, base + stride + 1, Op::Binary(8))?;
            }
            h = match self.kind {
                Kind::Tanh | Kind::Relu => {
                    let sum = p.two(x, y, Op::Binary(8))?;
                    let code = if self.kind == Kind::Tanh { 2 } else { 0 };
                    p.one(sum, Op::Point(code, 0., 0.))?
                }
                Kind::Gru => {
                    let mut control = |i| {
                        let a = p.one(x, gate(i))?;
                        let b = p.one(y, gate(i))?;
                        let sum = p.two(a, b, Op::Binary(8))?;
                        p.one(sum, Op::Point(1, 0., 0.))
                    };
                    let r = control(0)?;
                    let z = control(1)?;
                    let a = p.one(x, gate(2))?;
                    let b = p.one(y, gate(2))?;
                    let rb = p.two(r, b, Op::Binary(10))?;
                    let sum = p.two(a, rb, Op::Binary(8))?;
                    let n = p.one(sum, Op::Point(2, 0., 0.))?;
                    let diff = p.two(h, n, Op::Binary(9))?;
                    let carry = p.two(z, diff, Op::Binary(10))?;
                    p.two(n, carry, Op::Binary(8))?
                }
                Kind::Lstm => {
                    let sum = p.two(x, y, Op::Binary(8))?;
                    let mut get = |i, act| {
                        let part = p.one(sum, gate(i))?;
                        p.one(part, Op::Point(act, 0., 0.))
                    };
                    let i = get(0, 1)?;
                    let f = get(1, 1)?;
                    let g = get(2, 2)?;
                    let o = get(3, 1)?;
                    let old = p.two(f, c.expect("LSTM cell state"), Op::Binary(10))?;
                    let update = p.two(i, g, Op::Binary(10))?;
                    let next = p.two(old, update, Op::Binary(8))?;
                    c = Some(next);
                    let exposed = p.one(next, Op::Point(2, 0., 0.))?;
                    let raw = p.two(o, exposed, Op::Binary(10))?;
                    if let Some(w) = projection {
                        p.two(raw, w, Op::Matrix)?
                    } else {
                        raw
                    }
                }
            };
            rows[t] = h;
        }
        if s.explicit {
            if !self.cell {
                s.final_h.push(h);
            }
            s.final_c.extend(c);
        }
        p.one(rows[0], Op::Stack(rows))
    }
}
