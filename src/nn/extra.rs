//! Parameterized activations and convenient regularization layers.
use super::{Dropout, Linear, Module, rng_children};
use crate::{
    Error, Result, Tensor,
    random::{Rng, RngState},
};

fn piecewise_linear(
    input: &Tensor,
    forward: impl Fn(f64) -> f64,
    derivative: impl Fn(f64) -> f64,
) -> Result<Tensor> {
    let values = input.data();
    let output = values.iter().copied().map(forward).collect();
    let slopes = values.iter().copied().map(derivative).collect::<Vec<_>>();
    let graph_slopes = Tensor::new_with_dtype(slopes.clone(), input.shape(), input.dtype())?;
    Tensor::operation_with_graph(
        output,
        input.shape(),
        vec![input.clone()],
        move |gradient| {
            Ok(vec![
                gradient
                    .iter()
                    .zip(&slopes)
                    .map(|(g, slope)| g * slope)
                    .collect(),
            ])
        },
        move |gradient| Ok(vec![gradient.mul(&graph_slopes)?]),
    )
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Identity;
impl Module for Identity {
    fn forward_with_state(
        &self,
        x: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(x)
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct LeakyRelu {
    pub negative_slope: f64,
}
impl Default for LeakyRelu {
    fn default() -> Self {
        Self {
            negative_slope: 0.01,
        }
    }
}
impl Module for LeakyRelu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !self.negative_slope.is_finite() {
            return Err(Error::InvalidArgument(
                "LeakyReLU slope must be finite".into(),
            ));
        }
        x.leaky_relu(self.negative_slope)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Elu {
    pub alpha: f64,
}
impl Default for Elu {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}
impl Module for Elu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !self.alpha.is_finite() {
            return Err(Error::InvalidArgument("ELU alpha must be finite".into()));
        }
        x.elu(self.alpha)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Selu;
impl Module for Selu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.elu(1.6732632423543772)?.scale(1.0507009873554805)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Softplus {
    pub beta: f64,
    pub threshold: f64,
}
impl Default for Softplus {
    fn default() -> Self {
        Self {
            beta: 1.0,
            threshold: 20.0,
        }
    }
}
impl Module for Softplus {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.softplus(self.beta, self.threshold)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Mish;
impl Module for Mish {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&x.softplus(1.0, 20.0)?.tanh()?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Relu6;
impl Module for Relu6 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Hardtanh { min: 0.0, max: 6.0 }.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Hardtanh {
    pub min: f64,
    pub max: f64,
}
impl Default for Hardtanh {
    fn default() -> Self {
        Self {
            min: -1.0,
            max: 1.0,
        }
    }
}
impl Module for Hardtanh {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.min.is_nan() || self.max.is_nan() || self.min >= self.max {
            return Err(Error::InvalidArgument(
                "Hardtanh min must be less than max".into(),
            ));
        }
        piecewise_linear(
            x,
            |x| x.clamp(self.min, self.max),
            |x| {
                if x > self.min && x < self.max {
                    1.0
                } else {
                    0.0
                }
            },
        )
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
fn hard_gate(x: &Tensor, slope: f64) -> Result<Tensor> {
    piecewise_linear(
        x,
        |x| (x + 3.0).clamp(0.0, 6.0) / 6.0,
        |x| if x > -3.0 && x < 3.0 { slope } else { 0.0 },
    )
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Hardsigmoid;
impl Module for Hardsigmoid {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // PyTorch CPU promotes its single-precision backward constant even
        // for double inputs. Hardswish uses its own full-precision slope.
        hard_gate(x, f64::from(1.0_f32 / 6.0))
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Hardswish;
impl Module for Hardswish {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&hard_gate(x, 1.0 / 6.0)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct LogSigmoid;
impl Module for LogSigmoid {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.neg()?.softplus(1.0, 20.0)?.neg()
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct LogSoftmax {
    pub axis: isize,
}
impl Module for LogSoftmax {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.log_softmax_dim(self.axis)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Glu {
    pub axis: isize,
}
impl Default for Glu {
    fn default() -> Self {
        Self { axis: -1 }
    }
}
impl Module for Glu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let rank = x.ndim() as isize;
        let dim = if self.axis < 0 {
            self.axis + rank
        } else {
            self.axis
        };
        if dim < 0 || dim >= rank || !x.shape()[dim as usize].is_multiple_of(2) {
            return Err(Error::InvalidShape("GLU axis must have even length".into()));
        }
        let axis = dim as usize;
        let half = x.shape()[axis] / 2;
        x.narrow(axis, 0, half)?
            .mul(&x.narrow(axis, half, half)?.sigmoid()?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[derive(Debug)]
pub struct PRelu {
    pub weight: Tensor,
    channels: usize,
}
impl PRelu {
    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn new(channels: usize, initial: f64) -> Result<Self> {
        if channels == 0 || !initial.is_finite() {
            return Err(Error::InvalidArgument(
                "PReLU needs positive channels and finite slope".into(),
            ));
        }
        super::checked_elements(&[channels])?;
        Ok(Self {
            weight: Tensor::parameter(vec![initial; channels], vec![channels])?,
            channels,
        })
    }
}
impl Module for PRelu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.weight.shape() != [self.channels] {
            return Err(Error::InvalidShape("PReLU parameter shape changed".into()));
        }
        prelu(x, &self.weight)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
}
/// Shared or per-channel slope with PyTorch's negative branch derivative at zero.
pub fn prelu(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    if !x.dtype().is_floating()
        || x.dtype() != weight.dtype()
        || weight.ndim() > 1
        || weight.numel() == 0
    {
        return Err(Error::InvalidArgument(
            "PReLU requires a same-dtype floating scalar or vector slope".into(),
        ));
    }
    let shape = x.shape();
    let mut broadcast = vec![1; x.ndim()];
    if weight.numel() != 1 {
        if shape.len() < 2 || shape[1] != weight.numel() {
            return Err(Error::InvalidShape("PReLU channel mismatch".into()));
        }
        broadcast[1] = weight.numel();
    }
    let slope = if broadcast.is_empty() {
        weight.reshape(&[])?
    } else {
        weight.reshape(&broadcast)?
    };
    Tensor::where_cond(
        &x.gt(&Tensor::full(&[], 0.0, x.dtype())?)?,
        x,
        &x.mul(&slope)?,
    )
}

/// Drop full channels with a single Bernoulli mask per batch/channel.
#[derive(Debug)]
pub struct ChannelDropoutNd<const D: usize> {
    dropout: Dropout,
}
impl<const D: usize> ChannelDropoutNd<D> {
    /// Leading axes with independent draws. PyTorch treats rank-three Dropout2d
    /// as `[N,C,L]` and rank-four Dropout3d as unbatched `[C,D,H,W]`.
    pub fn mask_axes(rank: usize) -> Result<usize> {
        match (D, rank) {
            (0, 3..) | (2, 3..=4) => Ok(2),
            (1, 2..=3) | (3, 4..=5) => Ok(rank - D),
            _ => Err(Error::InvalidShape(
                "invalid spatial rank for channel dropout".into(),
            )),
        }
    }
    pub fn probability(&self) -> f64 {
        self.dropout.probability()
    }
    pub fn new(probability: f64, seed: u64) -> Result<Self> {
        Ok(Self {
            dropout: Dropout::new(probability, seed)?,
        })
    }
    fn with_mask(
        &self,
        x: &Tensor,
        mask: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let axes = Self::mask_axes(x.ndim())?;
        if x.numel() == 0 {
            return Ok(x.clone());
        }
        let mut shape = x.shape();
        shape[axes..].fill(1);
        x.mul(&mask(&Tensor::ones(&shape)?.to_dtype(x.dtype())?)?)
    }
}
impl<const D: usize> Module for ChannelDropoutNd<D> {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.with_mask(x, |ones| self.dropout.forward(ones))
    }
    fn forward_with_state(
        &self,
        x: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.with_mask(x, |ones| {
            self.dropout
                .forward_with_state(ones, &state.child("dropout"))
        })
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.dropout
            .rng_states()
            .into_iter()
            .map(|(n, s)| (format!("dropout.{n}"), s))
            .collect()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(s)?;
        self.dropout.load_rng_states(&rng_children(s, "dropout"))
    }
    fn train(&mut self) {
        self.dropout.train();
    }
    fn eval(&mut self) {
        self.dropout.eval();
    }
    fn is_training(&self) -> bool {
        self.dropout.is_training()
    }
}
/// Channel dropout with an arbitrary number of batched spatial axes.
pub type ChannelDropout = ChannelDropoutNd<0>;
pub type Dropout1d = ChannelDropoutNd<1>;
pub type Dropout2d = ChannelDropoutNd<2>;
pub type Dropout3d = ChannelDropoutNd<3>;

/// A residual block that preserves both branches' gradients.
#[derive(Debug)]
pub struct Residual<M: Module> {
    pub branch: M,
}
impl<M: Module> Module for Residual<M> {
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        visit(&mut self.branch)
    }
    fn temporal_memory(&self) -> Option<&dyn crate::nn::TemporalMemory> {
        self.branch.temporal_memory()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.branch.named_children()
    }
    fn forward_frames_with_state(
        &self,
        x: &Tensor,
        s: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        x.add(&self.branch.forward_frames_with_state(x, s)?)
    }
    fn forward_with_state(
        &self,
        x: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        x.add(&self.branch.forward_with_state(x, state)?)
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        self.branch.apply_dtype_preference(dtype)
    }
    fn validate_initialized(&self) -> Result<()> {
        self.branch.validate_initialized()
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        self.branch.validate_state_dict(state)
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.add(&self.branch.forward(x)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.branch.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.branch.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.branch.named_buffers()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.branch.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.branch.load_rng_states(s)
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.branch.named_mode_states()
    }
    fn validate_mode_states(&self, states: &[(String, bool)]) -> Result<()> {
        self.branch.validate_mode_states(states)
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.branch.load_mode_states(states)
    }
    fn train(&mut self) {
        self.branch.train();
    }
    fn eval(&mut self) {
        self.branch.eval();
    }
    fn is_training(&self) -> bool {
        self.branch.is_training()
    }
}

/// Gated linear unit used by modern transformer feed-forward blocks.
#[derive(Debug)]
pub struct SwiGlu {
    pub gate: Linear,
    pub value: Linear,
    pub output: Linear,
}
impl SwiGlu {
    pub fn new(input: usize, hidden: usize, output: usize, rng: &mut Rng) -> Result<Self> {
        Ok(Self {
            gate: Linear::new(input, hidden, false, rng)?,
            value: Linear::new(input, hidden, false, rng)?,
            output: Linear::new(hidden, output, false, rng)?,
        })
    }
}
impl Module for SwiGlu {
    fn forward_with_state(
        &self,
        x: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        let gate = self.gate.forward_with_state(x, &state.child("gate"))?;
        let value = self.value.forward_with_state(x, &state.child("value"))?;
        self.output
            .forward_with_state(&gate.silu()?.mul(&value)?, &state.child("output"))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.output
            .forward(&self.gate.forward(x)?.silu()?.mul(&self.value.forward(x)?)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        [
            (&self.gate, "gate"),
            (&self.value, "value"),
            (&self.output, "output"),
        ]
        .into_iter()
        .flat_map(|(m, p)| {
            m.named_parameters()
                .into_iter()
                .map(move |(n, t)| (format!("{p}.{n}"), t))
        })
        .collect()
    }
}
