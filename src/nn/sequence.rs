//! Multi-layer, bidirectional recurrent sequences with explicit carried state.
use super::recurrent::{cell_state_shape, compatible_state_dtype};
use super::{
    Dropout, Linear, LstmCell, Module, PackedSequence, RnnCell, RnnOptions, pack_padded_sequence,
    pad_packed_sequence, rng_children,
};
use crate::{
    Error, Result, Tensor,
    random::{Rng, RngState},
};

#[derive(Debug)]
pub struct GruCell {
    pub input: Linear,
    pub hidden: Linear,
    input_size: usize,
    hidden_size: usize,
}
impl GruCell {
    pub fn new(input_size: usize, hidden_size: usize, rng: &mut Rng) -> Result<Self> {
        Self::with_bias(input_size, hidden_size, true, rng)
    }
    /// Select whether both gate maps have trainable biases.
    pub fn with_bias(
        input_size: usize,
        hidden_size: usize,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        let gates = hidden_size
            .checked_mul(3)
            .ok_or_else(|| Error::InvalidShape("GRU gates overflow".into()))?;
        let cell = Self {
            input: Linear::new(input_size, gates, bias, rng)?,
            hidden: Linear::new(hidden_size, gates, bias, rng)?,
            input_size,
            hidden_size,
        };
        reset_recurrent(&cell.parameters(), hidden_size, rng)?;
        Ok(cell)
    }
    pub fn step(&self, input: &Tensor, previous: &Tensor) -> Result<Tensor> {
        let shape = cell_state_shape(input, self.input_size, self.hidden_size)?;
        if previous.shape() != shape {
            return Err(Error::InvalidShape(
                "GRU cell input/state shape mismatch".into(),
            ));
        }
        let x = self.input.forward(input)?;
        self.step_projected(&x, previous)
    }
    fn step_projected(&self, x: &Tensor, previous: &Tensor) -> Result<Tensor> {
        let h = self.hidden.forward(previous)?;
        super::gru_gates::update(x, &h, previous, self.hidden_size)
    }
    /// Single step with optional hidden state. An omitted state starts at zero.
    pub fn forward_with_state(&self, input: &Tensor, initial: Option<&Tensor>) -> Result<Tensor> {
        if let Some(h) = initial {
            return self.step(input, h);
        }
        let shape = cell_state_shape(input, self.input_size, self.hidden_size)?;
        self.step(input, &Tensor::full(&shape, 0.0, input.dtype())?)
    }
}
impl Module for GruCell {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_with_state(input, None)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        [(&self.input, "input"), (&self.hidden, "hidden")]
            .into_iter()
            .flat_map(|(m, p)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(n, t)| (format!("{p}.{n}"), t))
            })
            .collect()
    }
}
fn reset_recurrent(parameters: &[Tensor], hidden: usize, rng: &mut Rng) -> Result<()> {
    let bound = 1.0 / (hidden as f64).sqrt();
    for p in parameters {
        p.assign(
            &(0..p.numel())
                .map(|_| (rng.uniform() * 2.0 - 1.0) * bound)
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct RecurrentConfig {
    pub input_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub bidirectional: bool,
    pub dropout: f64,
    pub batch_first: bool,
    /// LSTM output/recurrent projection width; zero disables projection.
    pub proj_size: usize,
}
impl RecurrentConfig {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
            num_layers: 1,
            bidirectional: false,
            dropout: 0.0,
            batch_first: true,
            proj_size: 0,
        }
    }
}

/// Common interface for a stateful RNN, GRU, or LSTM. Passing `None` starts from zero.
pub trait RnnBase: Module {
    /// Hidden state for RNN/GRU, or (hidden, cell) for LSTM.
    type State;
    fn config(&self) -> &RecurrentConfig;
    fn sequence(
        &self,
        input: &Tensor,
        initial: Option<&Self::State>,
    ) -> Result<(Tensor, Self::State)>;
    fn packed_sequence(
        &self,
        input: &PackedSequence,
        initial: Option<&Self::State>,
    ) -> Result<(PackedSequence, Self::State)>;
}
#[derive(Clone, Copy, Debug)]
enum Kind {
    Rnn(RnnOptions),
    Gru { bias: bool },
    Lstm { bias: bool },
}
#[derive(Debug)]
enum Cell {
    Rnn(RnnCell),
    Gru(GruCell),
    Lstm(LstmCell),
}
impl Cell {
    fn module(&self) -> &dyn Module {
        match self {
            Self::Rnn(m) => m,
            Self::Gru(m) => m,
            Self::Lstm(m) => m,
        }
    }
    fn step(
        &self,
        input: &Tensor,
        hidden: &Tensor,
        cell: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        match self {
            Self::Rnn(m) => Ok((m.step(input, hidden)?, None)),
            Self::Gru(m) => Ok((m.step(input, hidden)?, None)),
            Self::Lstm(m) => {
                let (h, c) = m.step(
                    input,
                    hidden,
                    cell.ok_or_else(|| Error::InvalidArgument("LSTM state absent".into()))?,
                )?;
                Ok((h, Some(c)))
            }
        }
    }
}
#[derive(Debug)]
struct Sequence {
    layers: Vec<Vec<Cell>>,
    config: RecurrentConfig,
    kind: Kind,
    dropout: Dropout,
    training: bool,
}
impl Sequence {
    fn new(config: RecurrentConfig, kind: Kind, rng: &mut Rng) -> Result<Self> {
        if config.num_layers == 0 || config.input_size == 0 || config.hidden_size == 0 {
            return Err(Error::InvalidArgument(
                "recurrent dimensions and layers must be positive".into(),
            ));
        }
        if config.proj_size > 0
            && (!matches!(kind, Kind::Lstm { .. }) || config.proj_size >= config.hidden_size)
        {
            return Err(Error::InvalidArgument(
                "only LSTM supports a projection smaller than hidden_size".into(),
            ));
        }
        let directions = if config.bidirectional { 2 } else { 1 };
        let output_size = if config.proj_size == 0 {
            config.hidden_size
        } else {
            config.proj_size
        };
        super::checked_elements(&[config.num_layers, directions, config.hidden_size])?;
        let next = output_size
            .checked_mul(directions)
            .ok_or_else(|| Error::InvalidShape("recurrent width overflow".into()))?;
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let input = if i == 0 { config.input_size } else { next };
            let mut cells = Vec::new();
            for _ in 0..directions {
                let cell = match kind {
                    Kind::Rnn(options) => Cell::Rnn(RnnCell::with_options(
                        input,
                        config.hidden_size,
                        options,
                        rng,
                    )?),
                    Kind::Gru { bias } => {
                        Cell::Gru(GruCell::with_bias(input, config.hidden_size, bias, rng)?)
                    }
                    Kind::Lstm { bias } => Cell::Lstm(LstmCell::with_projection_and_bias(
                        input,
                        config.hidden_size,
                        config.proj_size,
                        bias,
                        rng,
                    )?),
                };
                reset_recurrent(&cell.module().parameters(), config.hidden_size, rng)?;
                cells.push(cell);
            }
            layers.push(cells);
        }
        Ok(Self {
            dropout: Dropout::new(config.dropout, rng.next_u64())?,
            layers,
            config,
            kind,
            training: true,
        })
    }
    fn run(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
        initial_cell: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        if input.ndim() == 2 {
            let axis = if self.config.batch_first {
                0isize
            } else {
                1isize
            };
            let initial = initial.map(|h| h.unsqueeze(1)).transpose()?;
            let initial_cell = initial_cell.map(|c| c.unsqueeze(1)).transpose()?;
            let (output, hidden, cell) = self.run(
                &input.unsqueeze(axis)?,
                initial.as_ref(),
                initial_cell.as_ref(),
            )?;
            return Ok((
                output.squeeze(Some(axis))?,
                hidden.squeeze(Some(1))?,
                cell.map(|c| c.squeeze(Some(1))).transpose()?,
            ));
        }
        let mut sequence = if self.config.batch_first {
            input.clone()
        } else {
            input.transpose(0, 1)?
        };
        let s = sequence.shape();
        if s.len() != 3 || s[2] != self.config.input_size || s[1] == 0 {
            return Err(Error::InvalidShape(
                "recurrent input expects nonempty [batch,time,input]".into(),
            ));
        }
        let batch = s[0];
        let time = s[1];
        let hidden = self.config.hidden_size;
        let output_size = if self.config.proj_size == 0 {
            hidden
        } else {
            self.config.proj_size
        };
        let dirs = if self.config.bidirectional { 2 } else { 1 };
        let state_shape = vec![self.config.num_layers * dirs, batch, output_size];
        let cell_shape = vec![self.config.num_layers * dirs, batch, hidden];
        if initial.is_some_and(|h| h.shape() != state_shape)
            || initial_cell.is_some_and(|h| h.shape() != cell_shape)
        {
            return Err(Error::InvalidShape(
                "recurrent initial state shape mismatch".into(),
            ));
        }
        let mut final_hidden = Vec::new();
        let mut final_cell = Vec::new();
        for (layer, cells) in self.layers.iter().enumerate() {
            let mut direction_outputs = Vec::new();
            for (direction, cell) in cells.iter().enumerate() {
                let index = layer * dirs + direction;
                let zero = |width| Tensor::zeros(&[batch, width])?.to_dtype(input.dtype());
                let mut state = if let Some(h) = initial {
                    h.narrow(0, index, 1)?.reshape(&[batch, output_size])?
                } else {
                    zero(output_size)?
                };
                let mut memory = if matches!(self.kind, Kind::Lstm { .. }) {
                    Some(if let Some(c) = initial_cell {
                        c.narrow(0, index, 1)?.reshape(&[batch, hidden])?
                    } else {
                        zero(hidden)?
                    })
                } else {
                    None
                };
                // In inference every input step is known up front. One time-major
                // projection makes its step slices contiguous and reuses packed weights.
                let projected = match cell {
                    Cell::Gru(gru)
                        if !crate::is_grad_enabled()
                            && time > 1
                            && matches!(
                                sequence.dtype(),
                                crate::DType::F32 | crate::DType::F64
                            )
                            && !crate::amp::autocast_config().enabled =>
                    {
                        Some((gru, gru.input.forward(&sequence.transpose(0, 1)?)?))
                    }
                    _ => None,
                };
                if let Some((gru, projection)) = &projected
                    && batch > 0
                    && batch.saturating_mul(hidden).saturating_mul(3 * hidden) < 262_144
                    && state.dtype() == projection.dtype()
                    && projection.shape_ref() == [time, batch, hidden * 3]
                    && let Some(project) = gru.hidden.recurrent_affine(state.dtype())
                {
                    let (output, last) =
                        super::gru_gates::scan(projection, &state, direction == 1, project)?;
                    direction_outputs.push(output);
                    final_hidden.push(last);
                    continue;
                }
                let mut outputs = Vec::with_capacity(time);
                for step in 0..time {
                    let t = if direction == 0 {
                        step
                    } else {
                        time - 1 - step
                    };
                    if let Some((gru, projection)) = &projected {
                        state = gru.step_projected(
                            &projection.narrow(0, t, 1)?.squeeze(Some(0))?,
                            &state,
                        )?;
                    } else {
                        let x = sequence.narrow(1, t, 1)?.squeeze(Some(1))?;
                        (state, memory) = cell.step(&x, &state, memory.as_ref())?;
                    }
                    outputs.push(state.clone());
                }
                if direction == 1 {
                    outputs.reverse();
                }
                direction_outputs.push(Tensor::stack(&outputs, 1)?);
                final_hidden.push(state);
                if let Some(c) = memory {
                    final_cell.push(c);
                }
            }
            sequence = if direction_outputs.len() == 1 {
                direction_outputs.remove(0)
            } else {
                Tensor::concat(&direction_outputs, 2)?
            };
            if layer + 1 < self.layers.len() {
                sequence = self.dropout.forward(&sequence)?;
            }
        }
        if !self.config.batch_first {
            sequence = sequence.transpose(0, 1)?;
        }
        Ok((
            sequence,
            Tensor::stack(&final_hidden, 0)?,
            if final_cell.is_empty() {
                None
            } else {
                Some(Tensor::stack(&final_cell, 0)?)
            },
        ))
    }
    fn named(&self) -> Vec<(String, Tensor)> {
        self.layers
            .iter()
            .enumerate()
            .flat_map(|(l, dirs)| {
                dirs.iter().enumerate().flat_map(move |(d, c)| {
                    c.module()
                        .named_parameters()
                        .into_iter()
                        .map(move |(n, t)| (format!("layers.{l}.{d}.{n}"), t))
                })
            })
            .collect()
    }

    fn run_packed(
        &self,
        input: &PackedSequence,
        initial: Option<&Tensor>,
        initial_cell: Option<&Tensor>,
    ) -> Result<(PackedSequence, Tensor, Option<Tensor>)> {
        input.validate()?;
        if input.data.shape() != [input.data.shape()[0], self.config.input_size]
            || !input.data.dtype().is_floating()
        {
            return Err(Error::InvalidShape(
                "packed recurrent data must be floating [valid_timesteps,input_size]".into(),
            ));
        }
        let batch = input.batch_size();
        let hidden = self.config.hidden_size;
        let output_size = if self.config.proj_size == 0 {
            hidden
        } else {
            self.config.proj_size
        };
        let dirs = if self.config.bidirectional { 2 } else { 1 };
        let shape = vec![self.config.num_layers * dirs, batch, output_size];
        let cell_shape = vec![self.config.num_layers * dirs, batch, hidden];
        if initial.is_some_and(|h| {
            h.shape() != shape || !compatible_state_dtype(input.data.dtype(), h.dtype())
        }) || initial_cell.is_some_and(|c| {
            c.shape() != cell_shape || !compatible_state_dtype(input.data.dtype(), c.dtype())
        }) {
            return Err(Error::InvalidShape(
                "packed recurrent initial state shape or dtype mismatch".into(),
            ));
        }
        let sort_state = |state: Option<&Tensor>| -> Result<Option<Tensor>> {
            state
                .map(|s| match &input.sorted_indices {
                    Some(order) => s.index_select(1, order),
                    None => Ok(s.clone()),
                })
                .transpose()
        };
        let initial = sort_state(initial)?;
        let initial_cell = sort_state(initial_cell)?;
        let mut offsets = Vec::with_capacity(input.time_steps());
        let mut offset = 0;
        for &active in &input.batch_sizes {
            offsets.push(offset);
            offset += active;
        }
        let mut data = input.data.clone();
        let mut final_hidden = Vec::with_capacity(self.config.num_layers * dirs);
        let mut final_cell = Vec::with_capacity(self.config.num_layers * dirs);
        for (layer, cells) in self.layers.iter().enumerate() {
            let mut direction_outputs = Vec::with_capacity(dirs);
            for (direction, cell) in cells.iter().enumerate() {
                let state_index = layer * dirs + direction;
                let zero = |width| Tensor::full(&[batch, width], 0.0, input.data.dtype());
                let mut state = match &initial {
                    Some(h) => h.select(0, state_index as isize)?,
                    None => zero(output_size)?,
                };
                let mut memory = if matches!(self.kind, Kind::Lstm { .. }) {
                    Some(match &initial_cell {
                        Some(c) => c.select(0, state_index as isize)?,
                        None => zero(hidden)?,
                    })
                } else {
                    None
                };
                let mut outputs: Vec<Option<Tensor>> =
                    (0..input.time_steps()).map(|_| None).collect();
                for step in 0..input.time_steps() {
                    let t = if direction == 0 {
                        step
                    } else {
                        input.time_steps() - 1 - step
                    };
                    let active = input.batch_sizes[t];
                    let x = data.narrow(0, offsets[t], active)?;
                    let h = state.narrow(0, 0, active)?;
                    let c = memory
                        .as_ref()
                        .map(|c| c.narrow(0, 0, active))
                        .transpose()?;
                    let (next_hidden, next_cell) = cell.step(&x, &h, c.as_ref())?;
                    outputs[t] = Some(next_hidden.clone());
                    state = replace_active_prefix(&state, next_hidden, active, batch)?;
                    if let Some(next) = next_cell {
                        memory = Some(replace_active_prefix(
                            memory.as_ref().expect("LSTM memory"),
                            next,
                            active,
                            batch,
                        )?);
                    }
                }
                let outputs: Vec<_> = outputs
                    .into_iter()
                    .map(|x| x.expect("every packed timestep is visited"))
                    .collect();
                direction_outputs.push(Tensor::concat(&outputs, 0)?);
                final_hidden.push(state);
                if let Some(c) = memory {
                    final_cell.push(c);
                }
            }
            data = if dirs == 1 {
                direction_outputs.remove(0)
            } else {
                Tensor::concat(&direction_outputs, 1)?
            };
            if layer + 1 < self.layers.len() {
                data = self.dropout.forward(&data)?;
            }
        }
        let restore_order = |state: Tensor| -> Result<Tensor> {
            match &input.unsorted_indices {
                Some(order) => state.index_select(1, order),
                None => Ok(state),
            }
        };
        let hidden = restore_order(Tensor::stack(&final_hidden, 0)?)?;
        let cell = if final_cell.is_empty() {
            None
        } else {
            Some(restore_order(Tensor::stack(&final_cell, 0)?)?)
        };
        Ok((input.with_data(data)?, hidden, cell))
    }
}

fn replace_active_prefix(
    previous: &Tensor,
    active_values: Tensor,
    active: usize,
    batch: usize,
) -> Result<Tensor> {
    if active == batch {
        Ok(active_values)
    } else {
        Tensor::concat(
            &[active_values, previous.narrow(0, active, batch - active)?],
            0,
        )
    }
}
macro_rules! recurrent_wrapper {
    ($name:ident,$kind:expr) => {
        #[derive(Debug)]
        pub struct $name(Sequence);
        impl $name {
            pub fn new(config: RecurrentConfig, rng: &mut Rng) -> Result<Self> {
                Ok(Self(Sequence::new(config, $kind, rng)?))
            }
            pub fn forward_with_state(
                &self,
                input: &Tensor,
                initial: Option<&Tensor>,
            ) -> Result<(Tensor, Tensor)> {
                let (y, h, _) = self.0.run(input, initial, None)?;
                Ok((y, h))
            }
            /// Skip padding entirely and return final states in original batch order.
            pub fn forward_packed(
                &self,
                input: &PackedSequence,
                initial: Option<&Tensor>,
            ) -> Result<(PackedSequence, Tensor)> {
                let (output, hidden, _) = self.0.run_packed(input, initial, None)?;
                Ok((output, hidden))
            }
            /// Length-aware padded execution. Invalid timesteps have zero outputs.
            pub fn forward_with_lengths(
                &self,
                input: &Tensor,
                lengths: &[usize],
                initial: Option<&Tensor>,
            ) -> Result<(Tensor, Tensor)> {
                let packed =
                    pack_padded_sequence(input, lengths, self.0.config.batch_first, false)?;
                let time = input.shape()[if self.0.config.batch_first { 1 } else { 0 }];
                let (output, hidden) = self.forward_packed(&packed, initial)?;
                Ok((
                    pad_packed_sequence(&output, self.0.config.batch_first, 0.0, Some(time))?.0,
                    hidden,
                ))
            }
        }
        impl RnnBase for $name {
            type State = Tensor;

            fn config(&self) -> &RecurrentConfig {
                &self.0.config
            }

            fn sequence(
                &self,
                input: &Tensor,
                initial: Option<&Tensor>,
            ) -> Result<(Tensor, Tensor)> {
                self.forward_with_state(input, initial)
            }

            fn packed_sequence(
                &self,
                input: &PackedSequence,
                initial: Option<&Tensor>,
            ) -> Result<(PackedSequence, Tensor)> {
                self.forward_packed(input, initial)
            }
        }
        impl Module for $name {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                Ok(self.0.run(input, None, None)?.0)
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.0.named().into_iter().map(|(_, t)| t).collect()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.0.named()
            }
            fn rng_states(&self) -> Vec<(String, RngState)> {
                self.0
                    .dropout
                    .rng_states()
                    .into_iter()
                    .map(|(n, s)| (format!("dropout.{n}"), s))
                    .collect()
            }
            fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
                self.validate_rng_states(s)?;
                self.0.dropout.load_rng_states(&rng_children(s, "dropout"))
            }
            fn train(&mut self) {
                self.0.training = true;
                self.0.dropout.train();
            }
            fn eval(&mut self) {
                self.0.training = false;
                self.0.dropout.eval();
            }
            fn is_training(&self) -> bool {
                self.0.training
            }
        }
    };
}
recurrent_wrapper!(Rnn, Kind::Rnn(RnnOptions::default()));
impl Rnn {
    /// Configure the Elman activation and bias without changing GRU/LSTM config.
    pub fn with_options(
        config: RecurrentConfig,
        options: RnnOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self(Sequence::new(config, Kind::Rnn(options), rng)?))
    }
}
recurrent_wrapper!(Gru, Kind::Gru { bias: true });
impl Gru {
    /// Configure both gate biases for every layer and direction.
    pub fn with_bias(config: RecurrentConfig, bias: bool, rng: &mut Rng) -> Result<Self> {
        Ok(Self(Sequence::new(config, Kind::Gru { bias }, rng)?))
    }
}
#[derive(Debug)]
pub struct Lstm(Sequence);
impl Lstm {
    pub fn new(config: RecurrentConfig, rng: &mut Rng) -> Result<Self> {
        Self::with_bias(config, true, rng)
    }
    /// Configure both gate biases for every layer and direction. Projections are bias-free.
    pub fn with_bias(config: RecurrentConfig, bias: bool, rng: &mut Rng) -> Result<Self> {
        Ok(Self(Sequence::new(config, Kind::Lstm { bias }, rng)?))
    }
    pub fn forward_with_state(
        &self,
        input: &Tensor,
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (y, h, c) = self
            .0
            .run(input, initial.map(|s| s.0), initial.map(|s| s.1))?;
        Ok((y, (h, c.expect("LSTM always produces cell state"))))
    }
    pub fn forward_packed(
        &self,
        input: &PackedSequence,
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(PackedSequence, (Tensor, Tensor))> {
        let (output, hidden, cell) =
            self.0
                .run_packed(input, initial.map(|s| s.0), initial.map(|s| s.1))?;
        Ok((output, (hidden, cell.expect("LSTM always produces memory"))))
    }
    pub fn forward_with_lengths(
        &self,
        input: &Tensor,
        lengths: &[usize],
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let packed = pack_padded_sequence(input, lengths, self.0.config.batch_first, false)?;
        let time = input.shape()[if self.0.config.batch_first { 1 } else { 0 }];
        let (output, state) = self.forward_packed(&packed, initial)?;
        Ok((
            pad_packed_sequence(&output, self.0.config.batch_first, 0.0, Some(time))?.0,
            state,
        ))
    }
}
impl RnnBase for Lstm {
    type State = (Tensor, Tensor);

    fn config(&self) -> &RecurrentConfig {
        &self.0.config
    }

    fn sequence(
        &self,
        input: &Tensor,
        initial: Option<&Self::State>,
    ) -> Result<(Tensor, Self::State)> {
        self.forward_with_state(input, initial.map(|(hidden, cell)| (hidden, cell)))
    }

    fn packed_sequence(
        &self,
        input: &PackedSequence,
        initial: Option<&Self::State>,
    ) -> Result<(PackedSequence, Self::State)> {
        self.forward_packed(input, initial.map(|(hidden, cell)| (hidden, cell)))
    }
}

impl Module for Lstm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.0.run(x, None, None)?.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.named().into_iter().map(|(_, t)| t).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.0.named()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.0
            .dropout
            .rng_states()
            .into_iter()
            .map(|(n, s)| (format!("dropout.{n}"), s))
            .collect()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.0.dropout.load_rng_states(&rng_children(s, "dropout"))
    }
    fn train(&mut self) {
        self.0.training = true;
        self.0.dropout.train();
    }
    fn eval(&mut self) {
        self.0.training = false;
        self.0.dropout.eval();
    }
    fn is_training(&self) -> bool {
        self.0.training
    }
}
