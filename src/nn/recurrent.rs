//! Recurrent cells and differentiable batch-first sequence unrolling.
use super::{Linear, Module};
use crate::{DType, Error, Result, Tensor, random::Rng};

// A projected LSTM can emit low-precision hidden state while carrying F32 memory.
pub(super) fn compatible_state_dtype(input: DType, state: DType) -> bool {
    let policy = crate::amp::autocast_config();
    input == state
        || (policy.enabled
            && [input, state]
                .iter()
                .all(|&dtype| dtype == DType::F32 || dtype == policy.dtype))
}

pub(super) fn cell_state_shape(
    input: &Tensor,
    input_size: usize,
    width: usize,
) -> Result<Vec<usize>> {
    let mut shape = input.shape();
    if !(1..=2).contains(&shape.len()) || shape.last() != Some(&input_size) {
        return Err(Error::InvalidShape(
            "cell expects input [input_size] or [batch, input_size]".into(),
        ));
    }
    *shape.last_mut().expect("rank checked") = width;
    Ok(shape)
}

fn sequence_shape(input: &Tensor, input_size: usize) -> Result<(usize, usize)> {
    let shape = input.shape();
    if shape.len() != 3 || shape[2] != input_size {
        return Err(Error::InvalidShape(
            "sequence expects [batch, time, input_size]".into(),
        ));
    }
    Ok((shape[0], shape[1]))
}

fn named_pair(input: &Linear, hidden: &Linear) -> Vec<(String, Tensor)> {
    input
        .named_parameters()
        .into_iter()
        .map(|(n, t)| (format!("input.{n}"), t))
        .chain(
            hidden
                .named_parameters()
                .into_iter()
                .map(|(n, t)| (format!("hidden.{n}"), t)),
        )
        .collect()
}

/// Activation of an Elman recurrent cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RnnNonlinearity {
    #[default]
    Tanh,
    Relu,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RnnOptions {
    pub nonlinearity: RnnNonlinearity,
    pub bias: bool,
}
impl Default for RnnOptions {
    fn default() -> Self {
        Self {
            nonlinearity: RnnNonlinearity::Tanh,
            bias: true,
        }
    }
}
/// Elman cell with explicit activation and optional input/hidden biases.
#[derive(Debug)]
pub struct RnnCell {
    pub input: Linear,
    pub hidden: Linear,
    input_size: usize,
    hidden_size: usize,
    options: RnnOptions,
}

impl RnnCell {
    pub fn options(&self) -> RnnOptions {
        self.options
    }

    pub fn new(input_size: usize, hidden_size: usize, rng: &mut Rng) -> Result<Self> {
        Self::with_options(input_size, hidden_size, RnnOptions::default(), rng)
    }
    pub fn with_options(
        input_size: usize,
        hidden_size: usize,
        options: RnnOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        let cell = Self {
            input: Linear::new(input_size, hidden_size, options.bias, rng)?,
            hidden: Linear::new(hidden_size, hidden_size, options.bias, rng)?,
            input_size,
            hidden_size,
            options,
        };
        reset(&cell.parameters(), hidden_size, rng)?;
        Ok(cell)
    }
    pub fn step(&self, input: &Tensor, previous: &Tensor) -> Result<Tensor> {
        if previous.shape() != cell_state_shape(input, self.input_size, self.hidden_size)? {
            return Err(Error::InvalidShape("RNN cell state shape mismatch".into()));
        }
        let output = self
            .input
            .forward(input)?
            .add(&self.hidden.forward(previous)?)?;
        match self.options.nonlinearity {
            RnnNonlinearity::Tanh => output.tanh(),
            RnnNonlinearity::Relu => output.relu(),
        }
    }
    /// No implicit detaching: all time steps participate in backpropagation.
    pub fn forward_sequence(
        &self,
        input: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, time) = sequence_shape(input, self.input_size)?;
        let mut state = match initial {
            Some(s) => s.clone(),
            None => Tensor::zeros(&[batch, self.hidden_size])?.to_dtype(input.dtype())?,
        };
        let mut outputs = Vec::with_capacity(time);
        for t in 0..time {
            let x = input.narrow(1, t, 1)?.reshape(&[batch, self.input_size])?;
            state = self.step(&x, &state)?;
            outputs.push(state.clone());
        }
        Ok((Tensor::stack(&outputs, 1)?, state))
    }
}
impl Module for RnnCell {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.ndim() == 1 || input.ndim() == 2 {
            let shape = cell_state_shape(input, self.input_size, self.hidden_size)?;
            return self.step(input, &Tensor::full(&shape, 0.0, input.dtype())?);
        }
        Ok(self.forward_sequence(input, None)?.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        named_pair(&self.input, &self.hidden)
    }
}

/// LSTM cell with packed input/forget/candidate/output gates.
#[derive(Debug)]
pub struct LstmCell {
    pub input: Linear,
    pub hidden: Linear,
    /// Optional bias-free projection from cell width to recurrent/output width.
    pub projection: Option<Linear>,
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
}
impl LstmCell {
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
        Self::with_projection_and_bias(input_size, hidden_size, 0, bias, rng)
    }
    /// Projected LSTM. Zero selects the ordinary cell; a nonzero projection must
    /// be smaller than hidden_size. Cell memory retains the full hidden width.
    pub fn with_projection(
        input_size: usize,
        hidden_size: usize,
        proj_size: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::with_projection_and_bias(input_size, hidden_size, proj_size, true, rng)
    }
    /// Configure the recurrent projection and both gate biases independently.
    pub fn with_projection_and_bias(
        input_size: usize,
        hidden_size: usize,
        proj_size: usize,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        if proj_size > 0 && proj_size >= hidden_size {
            return Err(Error::InvalidArgument(
                "LSTM projection must be smaller than hidden size".into(),
            ));
        }
        let output_size = if proj_size == 0 {
            hidden_size
        } else {
            proj_size
        };
        let gates = hidden_size
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidShape("LSTM gate size overflow".into()))?;
        let input = Linear::new(input_size, gates, bias, rng)?;
        let cell = Self {
            input,
            hidden: Linear::new(output_size, gates, bias, rng)?,
            projection: if proj_size == 0 {
                None
            } else {
                Some(Linear::new(hidden_size, proj_size, false, rng)?)
            },
            input_size,
            hidden_size,
            output_size,
        };
        reset(&cell.parameters(), hidden_size, rng)?;
        Ok(cell)
    }
    pub fn output_size(&self) -> usize {
        self.output_size
    }
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    /// Set the combined forget bias explicitly (for example +1 for long memory).
    pub fn with_forget_bias(self, value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::InvalidArgument("forget bias must be finite".into()));
        }
        let (Some(ib), Some(hb)) = (&self.input.bias, &self.hidden.bias) else {
            return Err(Error::InvalidArgument(
                "forget bias requires LSTM gate biases".into(),
            ));
        };
        for (b, fill) in [(ib, value), (hb, 0.0)] {
            let mut values = b.data();
            values[self.hidden_size..2 * self.hidden_size].fill(fill);
            b.assign(&values)?;
        }
        Ok(self)
    }
    /// Return `(hidden, cell)` without retaining implicit state between batches.
    pub fn step(&self, input: &Tensor, hidden: &Tensor, cell: &Tensor) -> Result<(Tensor, Tensor)> {
        let hidden_shape = cell_state_shape(input, self.input_size, self.output_size)?;
        let axis = hidden_shape.len() - 1;
        let mut cell_shape = hidden_shape.clone();
        cell_shape[axis] = self.hidden_size;
        if hidden.shape() != hidden_shape
            || cell.shape() != cell_shape
            || !compatible_state_dtype(input.dtype(), cell.dtype())
            || !compatible_state_dtype(input.dtype(), hidden.dtype())
        {
            return Err(Error::InvalidShape(
                "LSTM hidden or cell state has incompatible shape or dtype".into(),
            ));
        }
        let gates = self
            .input
            .forward(input)?
            .add(&self.hidden.forward(hidden)?)?;
        let h = self.hidden_size;
        let i = gates.narrow(axis, 0, h)?.sigmoid()?;
        let f = gates.narrow(axis, h, h)?.sigmoid()?;
        let g = gates.narrow(axis, 2 * h, h)?.tanh()?;
        let o = gates.narrow(axis, 3 * h, h)?.sigmoid()?;
        let c = f.mul(cell)?.add(&i.mul(&g)?)?;
        let raw = o.mul(&c.tanh()?)?;
        Ok((
            match &self.projection {
                Some(p) => p.forward(&raw)?,
                None => raw,
            },
            c,
        ))
    }
    /// Single step for `[features]` or `[batch, features]`. An omitted state starts at zero.
    pub fn forward_with_state(
        &self,
        input: &Tensor,
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor)> {
        if let Some((h, c)) = initial {
            return self.step(input, h, c);
        }
        let zero = |width| {
            Tensor::full(
                &cell_state_shape(input, self.input_size, width)?,
                0.0,
                input.dtype(),
            )
        };
        self.step(input, &zero(self.output_size)?, &zero(self.hidden_size)?)
    }
    /// Run a batch-first sequence; call `detach` on carried states to truncate BPTT.
    pub fn forward_sequence(
        &self,
        input: &Tensor,
        initial: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let (batch, time) = sequence_shape(input, self.input_size)?;
        let (mut hidden, mut cell) = match initial {
            Some((h, c)) => (h.clone(), c.clone()),
            None => (
                Tensor::zeros(&[batch, self.output_size])?.to_dtype(input.dtype())?,
                Tensor::zeros(&[batch, self.hidden_size])?.to_dtype(input.dtype())?,
            ),
        };
        let mut outputs = Vec::with_capacity(time);
        for t in 0..time {
            let x = input.narrow(1, t, 1)?.reshape(&[batch, self.input_size])?;
            (hidden, cell) = self.step(&x, &hidden, &cell)?;
            outputs.push(hidden.clone());
        }
        Ok((Tensor::stack(&outputs, 1)?, (hidden, cell)))
    }
}

fn reset(parameters: &[Tensor], hidden: usize, rng: &mut Rng) -> Result<()> {
    let bound = 1.0 / (hidden as f64).sqrt();
    for p in parameters {
        p.assign(
            &(0..p.numel())
                .map(|_| (2.0 * rng.uniform() - 1.0) * bound)
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}
impl Module for LstmCell {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.ndim() == 3 {
            Ok(self.forward_sequence(input, None)?.0)
        } else {
            Ok(self.forward_with_state(input, None)?.0)
        }
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut parameters = named_pair(&self.input, &self.hidden);
        if let Some(projection) = &self.projection {
            parameters.extend(
                projection
                    .named_parameters()
                    .into_iter()
                    .map(|(n, t)| (format!("projection.{n}"), t)),
            );
        }
        parameters
    }
}
