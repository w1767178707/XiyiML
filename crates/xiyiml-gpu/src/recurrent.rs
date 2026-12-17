use super::*;
mod packed;
pub use packed::GpuPackedSequence;
use std::any::Any;
use xiyiml::{
    DType,
    nn::{self, Module, RecurrentConfig, RnnBase},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Tanh,
    Relu,
    Gru,
    Lstm,
}

impl Kind {
    fn rnn(options: nn::RnnOptions) -> Self {
        match options.nonlinearity {
            nn::RnnNonlinearity::Tanh => Self::Tanh,
            nn::RnnNonlinearity::Relu => Self::Relu,
        }
    }
    fn gates(self) -> usize {
        match self {
            Self::Gru => 3,
            Self::Lstm => 4,
            _ => 1,
        }
    }
    fn saved(self) -> usize {
        match self {
            Self::Gru => 4,
            Self::Lstm => 7,
            _ => 1,
        }
    }
}

/// A device snapshot of a dense Elman, GRU or LSTM cell or sequence.
#[derive(Clone, Debug)]
pub struct GpuRecurrent {
    gpu: Gpu,
    config: RecurrentConfig,
    kind: Kind,
    bias: bool,
    cell: bool,
    params: Vec<GpuTensor>,
}

/// Sequence states use [layers * directions, batch, width]. A cell omits
/// the first axis and unbatched inputs omit the batch axis.
#[derive(Clone, Debug)]
pub struct RecurrentState {
    pub hidden: GpuTensor,
    pub cell: Option<GpuTensor>,
}

#[derive(Debug)]
pub struct RecurrentVjp {
    pub output: GpuTensor,
    pub state: RecurrentState,
    pub grad_input: GpuTensor,
    pub grad_initial: RecurrentState,
    /// Aligned to the source module's parameters(), including frozen parameters.
    pub grad_parameters: Vec<GpuTensor>,
}

struct Shape {
    schedule: Option<Buffer>,
    rows: usize,
    batch: usize,
    time: usize,
    output: Vec<usize>,
    hidden: Vec<usize>,
    memory: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct Tape {
    input: GpuTensor,
    history: GpuTensor,
    gates: GpuTensor,
    cfg: [u32; 12],
}

struct Pass {
    output: GpuTensor,
    state: Vec<GpuTensor>,
    tape: Vec<Tape>,
}

type Saved = std::cell::RefCell<Vec<(Buffer, Vec<Tape>)>>;

#[derive(Debug, Clone)]
pub(super) struct Layer {
    pub op: GpuRecurrent,
    saved: Option<Saved>,
}

impl Layer {
    pub(super) fn new(op: GpuRecurrent) -> Self {
        Self { op, saved: None }
    }

    pub(super) fn capture(&mut self, enabled: bool) {
        self.saved = enabled.then(Default::default);
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let Some(saved) = &self.saved else {
            return self.op.forward(x);
        };
        let s = self.op.layout(x)?;
        let pass = self.op.pass(x, &s, None, true)?;
        saved
            .borrow_mut()
            .push(((*pass.output.buffer).clone(), pass.tape));
        Ok(pass.output)
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        y: &GpuTensor,
        grad: &GpuTensor,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let mut list = self
            .saved
            .as_ref()
            .ok_or_else(|| invalid("missing recurrent training tape"))?
            .borrow_mut();
        // A shared layer can have multiple executions, including unused graph branches.
        let i = list
            .iter()
            .rposition(|(buffer, _)| buffer == &y.buffer)
            .ok_or_else(|| invalid("missing recurrent forward pass"))?;
        let tape = list.swap_remove(i).1;
        let s = self.op.layout(x)?;
        let (dx, dw, _) = self.op.backward(&s, x, grad, None, &tape)?;
        Ok((dx, dw))
    }
}

fn append(dst: &mut Option<GpuTensor>, item: GpuTensor, axis: usize) -> Result<()> {
    *dst = Some(match dst.take() {
        None => item,
        Some(old) => old.concat(&item, axis)?,
    });
    Ok(())
}

impl GpuRecurrent {
    pub fn from_cpu<M: Module + 'static>(gpu: &Gpu, layer: &M) -> Result<Self> {
        Self::layer(gpu, layer)?.ok_or_else(|| {
            invalid("expected a dense RNN, GRU or LSTM without active interlayer dropout")
        })
    }

    pub(super) fn layer(gpu: &Gpu, layer: &dyn Any) -> Result<Option<Self>> {
        let (source, config, kind, cell): (&dyn Module, _, _, _) =
            if let Some(m) = layer.downcast_ref::<nn::Rnn>() {
                (m, m.config().clone(), Kind::rnn(m.options()), false)
            } else if let Some(m) = layer.downcast_ref::<nn::Gru>() {
                (m, m.config().clone(), Kind::Gru, false)
            } else if let Some(m) = layer.downcast_ref::<nn::Lstm>() {
                (m, m.config().clone(), Kind::Lstm, false)
            } else if let Some(m) = layer.downcast_ref::<nn::RnnCell>() {
                (
                    m,
                    RecurrentConfig::new(m.input.in_features(), m.hidden.in_features()),
                    Kind::rnn(m.options()),
                    true,
                )
            } else if let Some(m) = layer.downcast_ref::<nn::GruCell>() {
                (
                    m,
                    RecurrentConfig::new(m.input.in_features(), m.hidden.in_features()),
                    Kind::Gru,
                    true,
                )
            } else if let Some(m) = layer.downcast_ref::<nn::LstmCell>() {
                let mut cfg = RecurrentConfig::new(m.input.in_features(), m.hidden_size());
                if m.output_size() != m.hidden_size() {
                    cfg.proj_size = m.output_size();
                }
                (m, cfg, Kind::Lstm, true)
            } else {
                return Ok(None);
            };
        if source.is_training() && config.num_layers > 1 && config.dropout > 0. {
            return Ok(None);
        }
        let parameters = source.parameters();
        let dirs = 1 + usize::from(config.bidirectional);
        let projected = config.proj_size > 0;
        let count = parameters.len() / (config.num_layers * dirs);
        let bias = count == 4 + usize::from(projected);
        let out = if projected {
            config.proj_size
        } else {
            config.hidden_size
        };
        let g = kind.gates() * config.hidden_size;
        let mut shapes = Vec::new();
        for l in 0..config.num_layers {
            let input = if l == 0 {
                config.input_size
            } else {
                out * dirs
            };
            for _ in 0..dirs {
                for width in [input, out] {
                    shapes.push(vec![g, width]);
                    if bias {
                        shapes.push(vec![g]);
                    }
                }
                if projected {
                    shapes.push(vec![out, config.hidden_size]);
                }
            }
        }
        if parameters.len() != shapes.len()
            || parameters.iter().zip(shapes).any(|(p, shape)| {
                p.shape() != shape
                    || p.dtype() != DType::F32
                    || !p
                        .cpu_read(|v| v.iter().all(|a| a.is_finite()), |_| false)
                        .unwrap_or(false)
            })
        {
            return Err(invalid(
                "invalid recurrent parameters: expected finite F32 input and recurrent gate maps",
            ));
        }
        let params = parameters
            .iter()
            .map(|p| gpu.upload(p))
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            gpu: gpu.clone(),
            config,
            kind,
            bias,
            cell,
            params,
        }))
    }

    pub fn parameters(&self) -> &[GpuTensor] {
        &self.params
    }

    fn dirs(&self) -> usize {
        1 + usize::from(self.config.bidirectional)
    }
    fn cells(&self) -> usize {
        self.dirs() * self.config.num_layers
    }
    fn width(&self) -> usize {
        if self.config.proj_size > 0 {
            self.config.proj_size
        } else {
            self.config.hidden_size
        }
    }
    fn memory(&self) -> usize {
        if self.kind == Kind::Lstm {
            self.config.hidden_size
        } else {
            0
        }
    }
    fn weights(&self, idx: usize) -> &[GpuTensor] {
        let n = self.params.len() / self.cells();
        &self.params[idx * n..(idx + 1) * n]
    }

    fn layout(&self, x: &GpuTensor) -> Result<Shape> {
        self.gpu.check(x)?;
        let (b, t, unbatched) = match x.shape() {
            [_] if self.cell => (1, 1, true),
            &[n, _] if self.cell => (n, 1, false),
            &[n, _] => (1, n, true),
            [_, _, _] if self.cell && self.kind == Kind::Gru => {
                return Err(invalid("GRUCell expects [I] or [B,I]"));
            }
            &[m, n, _] if self.config.batch_first => (m, n, false),
            &[m, n, _] => (n, m, false),
            _ => return Err(invalid("recurrent input rank mismatch")),
        };
        if x.shape.last() != Some(&self.config.input_size) {
            return Err(invalid("recurrent input feature width mismatch"));
        }
        let mut output = x.shape.clone();
        *output.last_mut().unwrap() = self.dirs() * self.width();
        let state = |width| {
            let mut s = Vec::new();
            if !self.cell {
                s.push(self.cells());
            }
            if !unbatched {
                s.push(b);
            }
            s.push(width);
            s
        };
        Ok(Shape {
            schedule: None,
            rows: b * t,
            batch: b,
            time: t,
            output,
            hidden: state(self.width()),
            memory: (self.memory() != 0).then(|| state(self.memory())),
        })
    }

    fn seed(&self, s: &Shape, initial: Option<&RecurrentState>) -> Result<Option<GpuTensor>> {
        let Some(state) = initial else {
            return Ok(None);
        };
        self.gpu.check(&state.hidden)?;
        if state.hidden.shape != s.hidden
            || state.cell.as_ref().map(GpuTensor::shape) != s.memory.as_deref()
        {
            return Err(invalid("recurrent state layout mismatch"));
        }
        let rows = s.batch * self.cells();
        let h = state.hidden.reshape(&[rows, self.width()])?;
        if let Some(c) = &state.cell {
            self.gpu.check(c)?;
            Ok(Some(h.concat(&c.reshape(&[rows, self.memory()])?, 1)?))
        } else {
            Ok(Some(h))
        }
    }

    fn scratch(&self, s: &Shape, seed: Option<&GpuTensor>, idx: usize) -> Result<GpuTensor> {
        let count = s.batch * (self.width() + self.memory());
        let value = if let Some(table) = &s.schedule {
            let value = self.gpu.allocate(&[count + table.size() as usize / 4])?;
            self.gpu.record(|enc| {
                enc.copy_buffer_to_buffer(table, 0, &value.buffer, count as u64 * 4, table.size());
                Ok(())
            })?;
            value
        } else {
            self.gpu
                .allocate(&[s.batch, self.width() + self.memory()])?
        };
        if let Some(src) = seed {
            let n = count as u64 * 4;
            self.gpu.record(|enc| {
                enc.copy_buffer_to_buffer(&src.buffer, idx as u64 * n, &value.buffer, 0, n);
                Ok(())
            })?;
        }
        Ok(value)
    }

    fn unpack(&self, s: &Shape, mut states: Vec<GpuTensor>) -> Result<RecurrentState> {
        let packed = if states.len() == 1 && s.schedule.is_none() {
            states.pop().unwrap()
        } else {
            let all = self
                .gpu
                .allocate(&[self.cells() * s.batch, self.width() + self.memory()])?;
            self.gpu.record(|enc| {
                for (i, value) in states.iter().enumerate() {
                    let n = all.buffer.size() / self.cells() as u64;
                    enc.copy_buffer_to_buffer(&value.buffer, 0, &all.buffer, i as u64 * n, n);
                }
                Ok(())
            })?;
            all
        };
        if let Some(shape) = s.memory.as_deref() {
            let hidden = packed.narrow(1, 0, self.width())?.reshape(&s.hidden)?;
            let cell = packed
                .narrow(1, self.width(), self.memory())?
                .reshape(shape)?;
            Ok(RecurrentState {
                hidden,
                cell: Some(cell),
            })
        } else {
            Ok(RecurrentState {
                hidden: packed.reshape(&s.hidden)?,
                cell: None,
            })
        }
    }

    fn pass(
        &self,
        x: &GpuTensor,
        s: &Shape,
        initial: Option<&RecurrentState>,
        save: bool,
    ) -> Result<Pass> {
        let gpu = &self.gpu;
        let h = self.config.hidden_size;
        let o = self.width();
        let g = h * self.kind.gates();
        let rows = s.rows;
        let projected = self.config.proj_size != 0;
        let seed = self.seed(s, initial)?;
        let mut features = x.reshape(&[rows, self.config.input_size])?;
        let mut state = Vec::new();
        let mut tape = Vec::new();
        for layer in 0..self.config.num_layers {
            let mut both = None;
            for d in 0..self.dirs() {
                let idx = layer * self.dirs() + d;
                let w = self.weights(idx);
                let wh = 1 + usize::from(self.bias);
                let input = features.linear(&w[0], self.bias.then(|| &w[1]))?;
                let carry = self.scratch(s, seed.as_ref(), idx)?;
                let y = gpu.allocate(&[rows, o])?;
                let previous = if save {
                    gpu.allocate(&[rows, o])?
                } else {
                    gpu.allocate(&[1])?
                };
                let gates = if save {
                    gpu.allocate(&[rows, h * self.kind.saved()])?
                } else if projected {
                    gpu.allocate(&[s.batch, h])?
                } else {
                    gpu.allocate(&[1])?
                };
                // Transpose on-device once per pass so in-place optimizer updates
                // also reach cached dispatches. BPTT reads the original layout.
                let tiled = self.kind == Kind::Gru && h <= 128 && s.time >= 4;
                let recurrent = if tiled {
                    w[wh].transpose(0, 1)?
                } else {
                    w[wh].clone()
                };
                let cfg = [
                    s.batch as u32,
                    s.time as u32,
                    h as u32,
                    o as u32,
                    self.kind as u32,
                    g as u32,
                    (d as u32) | ((seed.is_some() as u32) << 1),
                    self.config.batch_first as u32,
                    self.bias as u32,
                    if tiled { 2 } else { projected as u32 },
                    save as u32,
                    (h * self.kind.saved()) as u32,
                ];
                let groups = s.batch as u32;
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        &gpu.0.recurrent[s.schedule.is_some() as usize][0],
                        &cfg,
                        &[
                            &input.buffer,
                            &recurrent.buffer,
                            if self.bias {
                                &w[wh + 1].buffer
                            } else {
                                &gpu.0.dummy
                            },
                            if projected {
                                &w.last().unwrap().buffer
                            } else {
                                &gpu.0.dummy
                            },
                            &carry.buffer,
                            &y.buffer,
                            &gates.buffer,
                            &previous.buffer,
                        ],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )
                })?;
                state.push(carry);
                if save {
                    tape.push(Tape {
                        input: features.clone(),
                        history: previous,
                        gates,
                        cfg,
                    });
                }
                append(&mut both, y, 1)?;
            }
            features = both.unwrap();
        }
        Ok(Pass {
            output: features.reshape(&s.output)?,
            state,
            tape,
        })
    }

    /// Dense sequence or cell output with zero initial state.
    pub fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let s = self.layout(x)?;
        self.gpu
            .segment(|| Ok(self.pass(x, &s, None, false)?.output))
    }

    pub fn forward_with_state(
        &self,
        x: &GpuTensor,
        initial: Option<&RecurrentState>,
    ) -> Result<(GpuTensor, RecurrentState)> {
        let s = self.layout(x)?;
        self.gpu.segment(|| {
            let pass = self.pass(x, &s, initial, false)?;
            Ok((pass.output, self.unpack(&s, pass.state)?))
        })
    }

    /// Sequence VJP with zero initial state and zero final-state gradient.
    pub fn vjp(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<RecurrentVjp> {
        self.vjp_with_state(x, None, grad, None)
    }

    /// Use a later chunk's grad_initial as grad_final when backpropagating across chunks.
    pub fn vjp_with_state(
        &self,
        x: &GpuTensor,
        initial: Option<&RecurrentState>,
        grad: &GpuTensor,
        grad_final: Option<&RecurrentState>,
    ) -> Result<RecurrentVjp> {
        let s = self.layout(x)?;
        self.gpu.segment(|| {
            let pass = self.pass(x, &s, initial, true)?;
            let (grad_input, grad_parameters, states) =
                self.backward(&s, x, grad, grad_final, &pass.tape)?;
            Ok(RecurrentVjp {
                output: pass.output,
                state: self.unpack(&s, pass.state)?,
                grad_input,
                grad_initial: self.unpack(&s, states)?,
                grad_parameters,
            })
        })
    }

    fn backward(
        &self,
        s: &Shape,
        x: &GpuTensor,
        grad: &GpuTensor,
        grad_final: Option<&RecurrentState>,
        tape: &[Tape],
    ) -> Result<(GpuTensor, Vec<GpuTensor>, Vec<GpuTensor>)> {
        let gpu = &self.gpu;
        gpu.check(grad)?;
        if grad.shape != s.output {
            return Err(invalid("recurrent gradient shape mismatch"));
        }
        let rows = s.rows;
        let h = self.config.hidden_size;
        let o = self.width();
        let g = h * self.kind.gates();
        let projected = self.config.proj_size != 0;
        let seed = self.seed(s, grad_final)?;
        let mut dy = grad.reshape(&[rows, self.dirs() * o])?;
        let mut params = Vec::new();
        let mut states = Vec::new();
        for layer in (0..self.config.num_layers).rev() {
            let mut total: Option<GpuTensor> = None;
            for d in (0..self.dirs()).rev() {
                let idx = layer * self.dirs() + d;
                let w = self.weights(idx);
                let wh = 1 + usize::from(self.bias);
                let Tape {
                    input,
                    history,
                    gates,
                    cfg,
                } = &tape[idx];
                let mut cfg = *cfg;
                cfg[6] = (d as u32) | ((seed.is_some() as u32) << 1);
                let part = if self.dirs() == 1 {
                    dy.clone()
                } else {
                    dy.narrow(1, d * o, o)?
                };
                let carry = self.scratch(s, seed.as_ref(), idx)?;
                let di = gpu.allocate(&[rows, g])?;
                let extra = if projected {
                    gpu.allocate(&[rows, o])?
                } else if self.kind == Kind::Gru {
                    gpu.allocate(&[rows, g])?
                } else {
                    gpu.allocate(&[1])?
                };
                let groups = s.batch as u32;
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        &gpu.0.recurrent[s.schedule.is_some() as usize][1],
                        &cfg,
                        &[
                            &part.buffer,
                            &w[wh].buffer,
                            &history.buffer,
                            if projected {
                                &w.last().unwrap().buffer
                            } else {
                                &gpu.0.dummy
                            },
                            &carry.buffer,
                            &di.buffer,
                            &gates.buffer,
                            &extra.buffer,
                        ],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )
                })?;
                let dx = di.matmul(&w[0])?;
                total = Some(if let Some(v) = total { v.add(&dx)? } else { dx });
                let dh = if self.kind == Kind::Gru { &extra } else { &di };
                if projected {
                    let raw = gates.narrow(1, h * 6, h)?;
                    params.push(extra.matrix_product(&raw, true, false)?);
                }
                let db = if self.bias {
                    Some(di.sum_dim(0, false)?)
                } else {
                    None
                };
                if let Some(ref b) = db {
                    params.push(if self.kind == Kind::Gru {
                        dh.sum_dim(0, false)?
                    } else {
                        b.clone()
                    });
                }
                params.push(dh.matrix_product(history, true, false)?);
                if let Some(b) = db {
                    params.push(b);
                }
                params.push(di.matrix_product(input, true, false)?);
                states.push(carry);
            }
            dy = total.unwrap();
        }
        params.reverse();
        states.reverse();
        Ok((dy.reshape(x.shape())?, params, states))
    }
}
