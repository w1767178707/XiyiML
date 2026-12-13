use super::super::{Model, Neuron, SpikingCell, SpikingLayer, Srm, SrmState, StatefulNeuron};
use super::*;
use std::fmt::Debug;

/// Single-step dynamics for feedback networks. The stream is held by Recurrent.
pub trait FeedbackCell: SpikingCell {
    /// Multiple channels use the last axis. Feedback acts on the current, channel zero.
    const CHANNELS: usize = 1;
    type State: Clone + Debug;
    fn feedback_step(
        &self,
        input: &Tensor,
        initial: Option<&Self::State>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Self::State)>;
    fn detach_memory(state: &Self::State) -> Self::State;
}
impl FeedbackCell for Neuron {
    type State = Tensor;
    fn feedback_step(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        if let (Some(s), Some(_)) = (state, self.w()) {
            let (out, v) =
                self.multi_step_with_weight(&input.unsqueeze(0)?, initial, Some(s.get("w")?))?;
            Ok((out.squeeze(Some(0))?, v))
        } else {
            self.single_step_with_state(input, initial)
        }
    }
    fn detach_memory(state: &Tensor) -> Tensor {
        state.detach()
    }
}
impl<M: Model<N>, const N: usize> FeedbackCell for StatefulNeuron<M, N> {
    const CHANNELS: usize = M::CHANNELS;
    type State = [Tensor; N];
    fn feedback_step(
        &self,
        input: &Tensor,
        initial: Option<&Self::State>,
        _: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Self::State)> {
        self.single_step_with_state(input, initial)
    }
    fn detach_memory(state: &Self::State) -> Self::State {
        state.each_ref().map(Tensor::detach)
    }
}
impl FeedbackCell for Srm {
    type State = SrmState;
    fn feedback_step(
        &self,
        input: &Tensor,
        initial: Option<&SrmState>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, SrmState)> {
        if let Some(s) = state {
            let (y, h) = self.run(
                &input.unsqueeze(0)?,
                initial,
                [s.get("epsilon")?, s.get("eta")?, s.get("threshold_kernel")?],
            )?;
            Ok((y.squeeze(Some(0))?, h))
        } else {
            self.single_step_with_state(input, initial)
        }
    }
    fn detach_memory(state: &SrmState) -> SrmState {
        state.detach()
    }
}

#[derive(Clone, Debug)]
pub struct RecurrentState<S> {
    pub output: Tensor,
    pub memory: S,
}

type Step<M, S> = fn(&M, &Tensor, Option<&S>, Option<&FunctionalState<'_>>) -> Result<(Tensor, S)>;
type Feedback = fn(&Tensor, &Tensor) -> Result<Tensor>;
#[derive(Debug)]
enum Connection {
    ElementWise(Feedback),
    Linear(nn::Linear, usize),
}

/// Feedback combines the current input with the previous output. Spiking constructors
/// also preserve the cell's complete state across frames.
#[derive(Debug)]
pub struct Recurrent<M, S = ()> {
    mode: StepMode,
    pub module: M,
    channels: usize,
    connection: Connection,
    step: Step<M, S>,
    detach: fn(&S) -> S,
    memory: RefCell<Option<RecurrentState<S>>>,
}
impl Connection {
    fn linear(input: usize, out: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        if out == 0 {
            return Err(shape("feedback requires at least one output feature"));
        }
        let total = input
            .checked_add(out)
            .ok_or_else(|| shape("feedback dimension overflow"))?;
        Ok(Self::Linear(nn::Linear::new(total, input, bias, rng)?, out))
    }
}
impl<M: Module> Recurrent<M> {
    fn shared(module: M, connection: Connection) -> Self {
        Self {
            module,
            channels: 1,
            connection,
            step: |module, x, _, s| Ok((apply(module, x, s)?, ())),
            detach: |_| (),
            mode: StepMode::BatchFirst,
            memory: RefCell::new(None),
        }
    }
    /// combine receives (previous output, current input).
    pub fn element_wise(module: M, combine: Feedback) -> Self {
        Self::shared(module, Connection::ElementWise(combine))
    }
    pub fn linear(module: M, input: usize, out: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        Ok(Self::shared(
            module,
            Connection::linear(input, out, bias, rng)?,
        ))
    }
}
impl<C: FeedbackCell> Recurrent<SpikingLayer<C>, C::State> {
    fn spiking(cell: C, connection: Connection) -> Self {
        Self {
            module: SpikingLayer::sequence(cell),
            channels: C::CHANNELS,
            connection,
            step: |m, x, h, s| m.neuron.feedback_step(x, h, s),
            detach: C::detach_memory,
            mode: StepMode::BatchFirst,
            memory: RefCell::new(None),
        }
    }
    /// combine receives (previous output, current input).
    pub fn element_wise_spiking(cell: C, combine: Feedback) -> Self {
        Self::spiking(cell, Connection::ElementWise(combine))
    }
    pub fn linear_spiking(cell: C, features: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        Ok(Self::spiking(
            cell,
            Connection::linear(features, features, bias, rng)?,
        ))
    }
}
impl<M: Module, S: Clone + Debug> Recurrent<M, S> {
    pub fn projection(&self) -> Option<&nn::Linear> {
        if let Connection::Linear(layer, _) = &self.connection {
            Some(layer)
        } else {
            None
        }
    }
    pub fn state(&self) -> Option<RecurrentState<S>> {
        self.memory.borrow().clone()
    }
    pub fn reset(&self) {
        self.memory.replace(None);
    }
    pub fn detach_state(&self) {
        self.memory.replace(self.state().map(|s| RecurrentState {
            output: s.output.detach(),
            memory: (self.detach)(&s.memory),
        }));
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&RecurrentState<S>>,
    ) -> Result<(Tensor, RecurrentState<S>)> {
        self.scan(x, initial, None)
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&RecurrentState<S>>,
    ) -> Result<(Tensor, RecurrentState<S>)> {
        let (_, state) = self.scan(&x.unsqueeze(0)?, initial, None)?;
        Ok((state.output.clone(), state))
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, h) = self.multi_step_with_state(x, self.state().as_ref())?;
        self.memory.replace(Some(h));
        Ok(y)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, h) = self.single_step_with_state(x, self.state().as_ref())?;
        self.memory.replace(Some(h));
        Ok(y)
    }
    fn scan(
        &self,
        x: &Tensor,
        initial: Option<&RecurrentState<S>>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, RecurrentState<S>)> {
        let shape_in = sequence(x)?;
        if !x.dtype().is_floating() {
            return Err(invalid("expected floating recurrent input"));
        }
        let mut drive_shape = &shape_in[1..];
        if self.channels != 1 {
            if self.channels == 0
                || drive_shape.len() < 2
                || drive_shape.last() != Some(&self.channels)
            {
                return Err(shape(
                    "feedback cell requires its input channels after the batch axis",
                ));
            }
            drive_shape = &drive_shape[..drive_shape.len() - 1];
        }
        let mut out_shape = drive_shape.to_vec();
        if let Connection::Linear(layer, n) = &self.connection {
            if out_shape.len() < 2 || out_shape.last() != Some(&layer.out_features()) {
                return Err(shape(
                    "feedback projection expected [time,batch,...,in_features]",
                ));
            }
            *out_shape.last_mut().unwrap() = *n;
        }
        let mut prev = if let Some(h) = initial {
            same_frame(&h.output, &out_shape, x.dtype())?;
            h.output.clone()
        } else {
            Tensor::full(&out_shape, 0., x.dtype())?
        };
        let mut memory = initial.map(|s| s.memory.clone());
        let mut outputs = Vec::with_capacity(shape_in[0]);
        let body = state.map(|s| s.child("cell"));
        let projection = state.map(|s| s.child("feedback"));
        for i in 0..shape_in[0] {
            let frame = x.select(0, i as isize)?;
            let current = if self.channels > 1 {
                frame.select(-1, 0)?
            } else {
                frame.clone()
            };
            let drive = match &self.connection {
                Connection::ElementWise(f) => f(&prev, &current)?,
                Connection::Linear(layer, _) => apply(
                    layer,
                    &Tensor::concat(&[current, prev], out_shape.len() - 1)?,
                    projection.as_ref(),
                )?,
            };
            same_frame(&drive, drive_shape, x.dtype())?;
            let drive = if self.channels > 1 {
                let extra = frame.narrow(drive_shape.len(), 1, self.channels - 1)?;
                Tensor::concat(&[drive.unsqueeze(-1)?, extra], drive_shape.len())?
            } else {
                drive
            };
            let (y, h) = (self.step)(&self.module, &drive, memory.as_ref(), body.as_ref())?;
            same_frame(&y, &out_shape, x.dtype())?;
            outputs.push(y.clone());
            prev = y;
            memory = Some(h);
        }
        Ok((
            Tensor::stack(&outputs, 0)?,
            RecurrentState {
                output: prev,
                memory: memory.unwrap(),
            },
        ))
    }
}
fn prefix<V>(items: Vec<(String, V)>) -> Vec<(String, V)> {
    items
        .into_iter()
        .map(|(n, v)| {
            (
                if n.is_empty() {
                    "cell".into()
                } else {
                    format!("cell.{n}")
                },
                v,
            )
        })
        .collect()
}
fn inner<V: Clone>(items: &[(String, V)]) -> Vec<(String, V)> {
    items
        .iter()
        .filter_map(|(n, v)| {
            Some((
                if n == "cell" {
                    String::new()
                } else {
                    n.strip_prefix("cell.")?.into()
                },
                v.clone(),
            ))
        })
        .collect()
}
impl<M: Module, S: Clone + Debug> Recurrent<M, S> {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        Ok(self.scan(x, None, state)?.0)
    }
}
impl<M: Module, S: Clone + Debug + 'static> Module for Recurrent<M, S> {
    sequence_module!(0);
    fn parameters(&self) -> Vec<Tensor> {
        let mut p = self.module.parameters();
        if let Some(m) = self.projection() {
            p.extend(m.parameters());
        }
        p
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = prefix(self.module.named_parameters());
        if let Some(m) = self.projection() {
            p.extend(
                m.named_parameters()
                    .into_iter()
                    .map(|(n, v)| (format!("feedback.{n}"), v)),
            );
        }
        p
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        prefix(self.module.named_buffers())
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        let mut p = vec![("cell".into(), &self.module as &dyn Module)];
        if let Some(m) = self.projection() {
            p.push(("feedback".into(), m));
        }
        p
    }
    fn validate_initialized(&self) -> Result<()> {
        self.module.validate_initialized()
    }
    fn apply_dtype_preference(&self, d: DType) -> Result<()> {
        self.module.apply_dtype_preference(d)
    }
    fn validate_state_dict(&self, s: &BTreeMap<String, Tensor>) -> Result<()> {
        self.module.validate_state_dict(
            &s.iter()
                .filter_map(|(k, v)| Some((k.strip_prefix("cell.")?.into(), v.clone())))
                .collect(),
        )
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        prefix(self.module.rng_states())
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.module.load_rng_states(&inner(s))
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut modes = vec![(String::new(), self.is_training())];
        modes.extend(prefix(self.module.named_mode_states()));
        if let Some(layer) = self.projection() {
            modes.push(("feedback".into(), layer.is_training()));
        }
        modes
    }
    fn load_mode_states(&mut self, s: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(s)?;
        self.module.load_mode_states(&inner(s))
    }
    fn train(&mut self) {
        self.module.train()
    }
    fn eval(&mut self) {
        self.module.eval()
    }
    fn is_training(&self) -> bool {
        self.module.is_training()
    }
}

impl<M: Module, S: Clone + Debug + 'static> nn::TemporalMemory for Recurrent<M, S> {
    stream_memory!(memory, "feedback");
}
