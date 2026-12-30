use super::*;
use crate::accelerate::dropout::Distribution;
mod packed;
mod precision;
use crate::cable::CableTensor;
pub use packed::{GpuPackedSequence, GpuPackedSequence64};
pub(super) use precision::F32_SOURCE;
pub(crate) use precision::RecurrentOps;
use std::any::Any;
use xiyiml::{
    DType,
    nn::{self, Module, RecurrentConfig, RnnBase},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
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
    pub(crate) fn gates(self) -> usize {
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
pub struct DeviceRecurrent<T> {
    gpu: Gpu,
    pub(super) config: RecurrentConfig,
    pub(super) kind: Kind,
    pub(super) bias: bool,
    cell: bool,
    params: Vec<T>,
    dropout_stream: Option<Buffer>,
    dropout_active: bool,
}

/// Sequence states use [layers * directions, batch, width]. A cell omits
/// the first axis and unbatched inputs omit the batch axis.
#[derive(Clone, Debug)]
pub struct RecurrentState<T = GpuTensor> {
    pub hidden: T,
    pub cell: Option<T>,
}

#[derive(Debug)]
pub struct RecurrentVjp<T = GpuTensor> {
    pub output: T,
    pub state: RecurrentState<T>,
    pub grad_input: T,
    pub grad_initial: RecurrentState<T>,
    /// Aligned to the source module's parameters(), including frozen parameters.
    pub grad_parameters: Vec<T>,
}

/// Single-precision recurrent snapshot with dense and packed sequence support.
pub type GpuRecurrent = DeviceRecurrent<GpuTensor>;
/// Dynamic F64 recurrent snapshot. Upload the parameters once, then vary batch
/// size, time and the packed schedule across calls. Only valid rows enter the GPU.
/// The explicit VJP returns gradients for the input, initial state and weights.
///
/// ```no_run
/// # use xiyiml::{Result, nn::{Gru, PackedSequence}};
/// # use xiyiml_gpu::{Gpu, GpuRecurrent64, GpuTensor64};
/// # fn run(gpu:&Gpu, layer:&Gru, x:&PackedSequence, dy:&GpuTensor64)->Result<()> {
/// let op = GpuRecurrent64::from_cpu(gpu, layer)?;
/// let rows = gpu.upload_packed_f64(x)?;
/// let gradients = op.vjp_packed(&rows, None, dy, None)?;
/// let dx = rows.with_data(gradients.grad_input)?;
/// # Ok(())
/// # }
/// ```
pub type GpuRecurrent64 = DeviceRecurrent<GpuTensor64>;
/// Hidden and optional cell state on a double-precision device.
pub type RecurrentState64 = RecurrentState<GpuTensor64>;
/// Double-precision output, state and gradients from a recurrent pass.
pub type RecurrentVjp64 = RecurrentVjp<GpuTensor64>;

#[derive(Debug, Clone)]
pub(crate) struct Spec {
    pub config: RecurrentConfig,
    pub kind: Kind,
    pub cell: bool,
    pub bias: bool,
}

/// An ordinary graph only needs the zero-state input and parameter pullback.
/// Keep the exact weights and inter-layer masks used by this execution.
pub(crate) struct Trace64 {
    op: GpuRecurrent64,
    tape: Vec<Tape<GpuTensor64>>,
}
impl Trace64 {
    pub(crate) fn backward(
        &self,
        x: &GpuTensor64,
        dy: &GpuTensor64,
    ) -> Result<(GpuTensor64, Vec<GpuTensor64>)> {
        let shape = self.op.layout(x)?;
        let (dx, dw, _) = self.op.backward(&shape, x, dy, None, &self.tape)?;
        Ok((dx, dw))
    }
}
impl GpuRecurrent64 {
    pub(crate) fn scan_graph(
        x: &GpuTensor64,
        spec: &Spec,
        params: &[GpuTensor64],
        stream: Option<&Buffer>,
        training: bool,
    ) -> Result<(GpuTensor64, Option<Trace64>)> {
        let op = Self {
            gpu: x.gpu().clone(),
            config: spec.config.clone(),
            kind: spec.kind,
            cell: spec.cell,
            bias: spec.bias,
            params: params.to_vec(),
            dropout_stream: stream.cloned(),
            dropout_active: stream.is_some(),
        };
        let shape = op.layout(x)?;
        let pass = op.pass(x, &shape, None, training)?;
        let trace = training.then_some(Trace64 {
            op,
            tape: pass.tape,
        });
        Ok((pass.output, trace))
    }
}

pub(crate) fn dimensions(
    config: &RecurrentConfig,
    kind: Kind,
    cell: bool,
    shape: &[usize],
) -> Result<(usize, usize, bool)> {
    let (b, t, unbatched) = match shape {
        [_] if cell => (1, 1, true),
        &[n, _] if cell => (n, 1, false),
        &[n, _] => (1, n, true),
        [_, _, _] if cell && kind == Kind::Gru => {
            return Err(invalid("GRUCell expects [I] or [B,I]"));
        }
        &[m, n, _] if config.batch_first => (m, n, false),
        &[m, n, _] => (n, m, false),
        _ => return Err(invalid("recurrent input rank mismatch")),
    };
    if b == 0 || t == 0 || shape.last() != Some(&config.input_size) {
        return Err(invalid("invalid recurrent batch, time or feature width"));
    }

    Ok((b, t, unbatched))
}

pub(super) struct Shape {
    schedule: Option<Buffer>,
    pub(super) rows: usize,
    pub(super) batch: usize,
    pub(super) time: usize,
    pub(super) output: Vec<usize>,
    hidden: Vec<usize>,
    memory: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct Tape<T: RecurrentOps = GpuTensor> {
    input: T,
    input_seed: Option<T::Mask>,
    history: T,
    gates: T,
    cfg: [u32; 12],
}

struct Pass<T: RecurrentOps> {
    output: T,
    state: Vec<T>,
    tape: Vec<Tape<T>>,
}

type Saved = std::cell::RefCell<Vec<(Buffer, Vec<Tape>)>>;

#[derive(Debug, Clone)]
pub(super) struct Layer<'a> {
    pub op: GpuRecurrent,
    pub source: &'a dyn Module,
    saved: Option<Saved>,
}

impl Layer<'_> {
    pub(super) fn set_training(&mut self, training: bool) {
        self.op.dropout_active = training;
        if let Some(saved) = &mut self.saved {
            saved.get_mut().clear();
        }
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

fn append<T: RecurrentOps>(dst: &mut Option<T>, item: T, axis: usize) -> Result<()> {
    *dst = Some(match dst.take() {
        None => item,
        Some(old) => old.concat(&item, axis)?,
    });
    Ok(())
}

impl GpuRecurrent {
    pub(crate) fn descriptor(
        layer: &dyn Any,
    ) -> Option<(&dyn Module, RecurrentConfig, Kind, bool)> {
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
            } else {
                let m = layer.downcast_ref::<nn::LstmCell>()?;
                let mut cfg = RecurrentConfig::new(m.input.in_features(), m.hidden_size());
                if m.output_size() != m.hidden_size() {
                    cfg.proj_size = m.output_size();
                }
                (m, cfg, Kind::Lstm, true)
            };
        Some((source, config, kind, cell))
    }
    pub(crate) fn validate_parameters(
        parameters: &[Tensor],
        config: &RecurrentConfig,
        kind: Kind,
        dtype: DType,
    ) -> Result<bool> {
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
                    || p.dtype() != dtype
                    || !p
                        .cpu_read(
                            |v| v.iter().all(|a| a.is_finite()),
                            |v| v.iter().all(|a| a.is_finite()),
                        )
                        .unwrap_or(false)
            })
        {
            return Err(invalid(
                "invalid recurrent parameters: expected finite input and recurrent gate maps",
            ));
        }
        Ok(bias)
    }
    pub(super) fn layer<'a>(gpu: &Gpu, layer: &'a dyn Any) -> Result<Option<Layer<'a>>> {
        let Some((source, config, kind, cell)) = Self::descriptor(layer) else {
            return Ok(None);
        };
        let op = Self::snapshot(gpu, source, config, kind, cell, true)?;
        Ok(Some(Layer {
            op,
            source,
            saved: None,
        }))
    }
}

impl<T: RecurrentOps> DeviceRecurrent<T> {
    pub fn from_cpu<M: Module + 'static>(gpu: &Gpu, layer: &M) -> Result<Self> {
        let (source, config, kind, cell) = GpuRecurrent::descriptor(layer)
            .ok_or_else(|| invalid("expected a dense RNN, GRU or LSTM"))?;
        Self::snapshot(gpu, source, config, kind, cell, false)
    }

    fn snapshot(
        gpu: &Gpu,
        source: &dyn Module,
        config: RecurrentConfig,
        kind: Kind,
        cell: bool,
        switchable: bool,
    ) -> Result<Self> {
        // Only a bound model can be switched back to training after an eval bind.
        let dropout_stream =
            ((switchable || source.is_training()) && config.num_layers > 1 && config.dropout > 0.)
                .then(|| gpu.rng_stream(source))
                .transpose()?;
        let parameters = source.parameters();
        let bias = GpuRecurrent::validate_parameters(
            &parameters,
            &config,
            kind,
            if T::DOUBLE { DType::F64 } else { DType::F32 },
        )?;
        let params = parameters
            .iter()
            .map(|p| T::upload(gpu, p))
            .collect::<Result<_>>()?;
        Ok(Self {
            gpu: gpu.clone(),
            config,
            kind,
            bias,
            cell,
            params,
            dropout_stream,
            dropout_active: source.is_training(),
        })
    }
    /// Copy the inter-layer dropout stream back to the source module.
    pub fn sync_rng(&self, source: &dyn Module) -> Result<()> {
        if let Some(stream) = &self.dropout_stream {
            self.gpu.sync_rng_stream(source, stream)?;
        }
        Ok(())
    }
}
impl GpuRecurrent {
    pub(super) fn checkpoint_stream(&self) -> Option<(&Buffer, String)> {
        self.dropout_stream.as_ref().map(|stream| {
            (
                stream,
                format!("recurrent/{:?}/{:?}", self.kind, self.config),
            )
        })
    }

    pub(super) fn interlayer_slope(&self, s: &Shape) -> Result<Option<GpuTensor>> {
        if !self.dropout_active || self.dropout_stream.is_none() {
            return Ok(None);
        }
        let ones = self
            .gpu
            .allocate(&[s.rows, self.dirs() * self.width()])?
            .affine(0., 1.)?;
        self.interlayer(ones, s, &mut None, false).map(Some)
    }
}
impl<T: RecurrentOps> DeviceRecurrent<T> {
    fn interlayer(&self, x: T, s: &Shape, seed: &mut Option<T::Mask>, reverse: bool) -> Result<T> {
        if !self.dropout_active {
            return Ok(x);
        }
        let Some(stream) = &self.dropout_stream else {
            return Ok(x);
        };
        let batch = (!self.config.batch_first && s.schedule.is_none()).then_some(s.batch);
        x.mask(self.config.dropout, batch, stream, seed, reverse)
    }

    pub fn parameters(&self) -> &[T] {
        &self.params
    }

    pub(super) fn dirs(&self) -> usize {
        1 + usize::from(self.config.bidirectional)
    }
    fn cells(&self) -> usize {
        self.dirs() * self.config.num_layers
    }
    pub(super) fn width(&self) -> usize {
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
    fn weights(&self, idx: usize) -> &[T] {
        let n = self.params.len() / self.cells();
        &self.params[idx * n..(idx + 1) * n]
    }

    pub(super) fn layout(&self, x: &T) -> Result<Shape> {
        x.check(&self.gpu)?;
        if x.token_info().is_some() {
            return Err(invalid("expected floating recurrent input"));
        }
        let (b, t, unbatched) = dimensions(&self.config, self.kind, self.cell, x.shape())?;
        let mut output = x.shape().to_vec();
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

    fn seed(&self, s: &Shape, initial: Option<&RecurrentState<T>>) -> Result<Option<T>> {
        let Some(state) = initial else {
            return Ok(None);
        };
        state.hidden.check(&self.gpu)?;
        if state.hidden.token_info().is_some()
            || state
                .cell
                .as_ref()
                .is_some_and(|v| v.token_info().is_some())
            || state.hidden.shape() != s.hidden
            || state.cell.as_ref().map(T::shape) != s.memory.as_deref()
        {
            return Err(invalid("recurrent state layout mismatch"));
        }
        let rows = s.batch * self.cells();
        let h = state.hidden.view(&[rows, self.width()])?;
        if let Some(c) = &state.cell {
            c.check(&self.gpu)?;
            Ok(Some(h.concat(&c.view(&[rows, self.memory()])?, 1)?))
        } else {
            Ok(Some(h))
        }
    }

    fn scratch(&self, s: &Shape, seed: Option<&T>, idx: usize) -> Result<T> {
        let count = s.batch * (self.width() + self.memory());
        let bytes = if T::DOUBLE { 8 } else { 4 };
        let value = if let Some(table) = &s.schedule {
            let value = T::allocate(&self.gpu, &[count + table.size() as usize / bytes])?;
            self.gpu.record(|enc| {
                enc.copy_buffer_to_buffer(
                    table,
                    0,
                    value.buffer(),
                    (count * bytes) as u64,
                    table.size(),
                );
                Ok(())
            })?;
            value
        } else {
            T::allocate(&self.gpu, &[s.batch, self.width() + self.memory()])?
        };
        if let Some(src) = seed {
            let n = (count * bytes) as u64;
            self.gpu.record(|enc| {
                enc.copy_buffer_to_buffer(src.buffer(), idx as u64 * n, value.buffer(), 0, n);
                Ok(())
            })?;
        }
        Ok(value)
    }

    fn unpack(&self, s: &Shape, mut states: Vec<T>) -> Result<RecurrentState<T>> {
        let packed = if states.len() == 1 && s.schedule.is_none() {
            states.pop().unwrap()
        } else {
            let all = T::allocate(
                &self.gpu,
                &[self.cells() * s.batch, self.width() + self.memory()],
            )?;
            self.gpu.record(|enc| {
                for (i, value) in states.iter().enumerate() {
                    let n = all.buffer().size() / self.cells() as u64;
                    enc.copy_buffer_to_buffer(value.buffer(), 0, all.buffer(), i as u64 * n, n);
                }
                Ok(())
            })?;
            all
        };
        if let Some(shape) = s.memory.as_deref() {
            let hidden = packed.narrow(1, 0, self.width())?.view(&s.hidden)?;
            let cell = packed.narrow(1, self.width(), self.memory())?.view(shape)?;
            Ok(RecurrentState {
                hidden,
                cell: Some(cell),
            })
        } else {
            Ok(RecurrentState {
                hidden: packed.view(&s.hidden)?,
                cell: None,
            })
        }
    }

    fn pass(
        &self,
        x: &T,
        s: &Shape,
        initial: Option<&RecurrentState<T>>,
        save: bool,
    ) -> Result<Pass<T>> {
        let gpu = &self.gpu;
        let h = self.config.hidden_size;
        let o = self.width();
        let g = h * self.kind.gates();
        let rows = s.rows;
        let projected = self.config.proj_size != 0;
        let seed = self.seed(s, initial)?;
        let mut features = x.view(&[rows, self.config.input_size])?;
        let mut state = Vec::new();
        let mut tape = Vec::new();
        for layer in 0..self.config.num_layers {
            let mut input_seed = None;
            if layer > 0 {
                features = self.interlayer(features, s, &mut input_seed, false)?;
            }
            let mut both = None;
            for d in 0..self.dirs() {
                let idx = layer * self.dirs() + d;
                let w = self.weights(idx);
                let wh = 1 + usize::from(self.bias);
                let input = features.project(&w[0], self.bias.then(|| &w[1]))?;
                let carry = self.scratch(s, seed.as_ref(), idx)?;
                let y = T::allocate(gpu, &[rows, o])?;
                let previous = if save {
                    T::allocate(gpu, &[rows, o])?
                } else {
                    T::allocate(gpu, &[1])?
                };
                let gates = if save {
                    T::allocate(gpu, &[rows, h * self.kind.saved()])?
                } else if projected {
                    T::allocate(gpu, &[s.batch, h])?
                } else {
                    T::allocate(gpu, &[1])?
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
                        &precision::kernels(gpu, s.schedule.is_some(), T::DOUBLE)?[0],
                        &cfg,
                        &[
                            input.buffer(),
                            recurrent.buffer(),
                            if self.bias {
                                w[wh + 1].buffer()
                            } else {
                                &gpu.0.dummy
                            },
                            if projected {
                                w.last().unwrap().buffer()
                            } else {
                                &gpu.0.dummy
                            },
                            carry.buffer(),
                            y.buffer(),
                            gates.buffer(),
                            previous.buffer(),
                        ],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )
                })?;
                state.push(carry);
                if save {
                    tape.push(Tape {
                        input: features.clone(),
                        input_seed: input_seed.clone(),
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
            output: features.view(&s.output)?,
            state,
            tape,
        })
    }

    /// Dense sequence or cell output with zero initial state.
    pub fn forward(&self, x: &T) -> Result<T> {
        let s = self.layout(x)?;
        self.gpu
            .segment(|| Ok(self.pass(x, &s, None, false)?.output))
    }

    pub fn forward_with_state(
        &self,
        x: &T,
        initial: Option<&RecurrentState<T>>,
    ) -> Result<(T, RecurrentState<T>)> {
        let s = self.layout(x)?;
        self.gpu.segment(|| {
            let pass = self.pass(x, &s, initial, false)?;
            Ok((pass.output, self.unpack(&s, pass.state)?))
        })
    }

    /// Sequence VJP with zero initial state and zero final-state gradient.
    pub fn vjp(&self, x: &T, grad: &T) -> Result<RecurrentVjp<T>> {
        self.vjp_with_state(x, None, grad, None)
    }

    /// Use a later chunk's grad_initial as grad_final when backpropagating across chunks.
    pub fn vjp_with_state(
        &self,
        x: &T,
        initial: Option<&RecurrentState<T>>,
        grad: &T,
        grad_final: Option<&RecurrentState<T>>,
    ) -> Result<RecurrentVjp<T>> {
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
        x: &T,
        grad: &T,
        grad_final: Option<&RecurrentState<T>>,
        tape: &[Tape<T>],
    ) -> Result<(T, Vec<T>, Vec<T>)> {
        let gpu = &self.gpu;
        grad.check(gpu)?;
        if grad.token_info().is_some() || grad.shape() != s.output {
            return Err(invalid("recurrent gradient shape mismatch"));
        }
        let rows = s.rows;
        let h = self.config.hidden_size;
        let o = self.width();
        let g = h * self.kind.gates();
        let projected = self.config.proj_size != 0;
        let seed = self.seed(s, grad_final)?;
        let mut dy = grad.view(&[rows, self.dirs() * o])?;
        let mut params = Vec::new();
        let mut states = Vec::new();
        for layer in (0..self.config.num_layers).rev() {
            let mut total: Option<T> = None;
            for d in (0..self.dirs()).rev() {
                let idx = layer * self.dirs() + d;
                let w = self.weights(idx);
                let wh = 1 + usize::from(self.bias);
                let Tape {
                    input,
                    history,
                    gates,
                    cfg,
                    ..
                } = &tape[idx];
                let mut cfg = *cfg;
                cfg[6] = (d as u32) | ((seed.is_some() as u32) << 1);
                let part = if self.dirs() == 1 {
                    dy.clone()
                } else {
                    dy.narrow(1, d * o, o)?
                };
                let carry = self.scratch(s, seed.as_ref(), idx)?;
                let di = T::allocate(gpu, &[rows, g])?;
                let extra = if projected {
                    T::allocate(gpu, &[rows, o])?
                } else if self.kind == Kind::Gru {
                    T::allocate(gpu, &[rows, g])?
                } else {
                    T::allocate(gpu, &[1])?
                };
                let groups = s.batch as u32;
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        &precision::kernels(gpu, s.schedule.is_some(), T::DOUBLE)?[1],
                        &cfg,
                        &[
                            part.buffer(),
                            w[wh].buffer(),
                            history.buffer(),
                            if projected {
                                w.last().unwrap().buffer()
                            } else {
                                &gpu.0.dummy
                            },
                            carry.buffer(),
                            di.buffer(),
                            gates.buffer(),
                            extra.buffer(),
                        ],
                        [groups.min(65535), groups.div_ceil(65535)],
                    )
                })?;
                let dx = di.matrix_product(&w[0], false, false)?;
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
            if layer > 0 {
                // Both directions consume one masked input. Apply the same
                // diagonal once to their sum, leaving final states untouched.
                let mut seed = tape[layer * self.dirs()].input_seed.clone();
                dy = self.interlayer(dy, s, &mut seed, true)?;
            }
        }
        params.reverse();
        states.reverse();
        Ok((dy.view(x.shape())?, params, states))
    }
}
