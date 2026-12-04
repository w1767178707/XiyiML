//! Explicit differentiable parameter constraints. Build wrappers before binding
//! an optimizer. Derived weights are graph values, never assigned over originals.
use super::{
    Linear, Module, functional, mode_children, own_mode, prefix_mode_states, state_children,
};
use crate::{
    DType, Error, Result, Tensor, linalg, no_grad,
    random::{Rng, RngState},
};
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Debug,
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn floating(input: &Tensor) -> Result<()> {
    if !input.dtype().is_floating() || input.data().iter().any(|v| !v.is_finite()) {
        return Err(invalid("parametrization needs finite floating values"));
    }
    Ok(())
}
fn candidate<'a>(state: &'a BTreeMap<String, Tensor>, name: &str) -> Result<&'a Tensor> {
    state
        .get(name)
        .ok_or_else(|| invalid(&format!("missing parametrization state {name}")))
}
/// Extend Module with a pure candidate evaluation for transactional checkpoints.
/// The candidate path must use only supplied state and must not update buffers.
pub trait Parametrization: Module {
    fn candidate_value(&self, input: &Tensor, state: &BTreeMap<String, Tensor>) -> Result<Tensor>;
}

/// Original tensor plus a chain of shape-preserving differentiable constraints.
/// `Module::forward` ignores its argument and returns the constrained value.
#[derive(Debug)]
pub struct ParametrizedTensor {
    pub original: Tensor,
    transforms: Vec<Box<dyn Parametrization>>,
    shape: Vec<usize>,
    training: bool,
}
impl ParametrizedTensor {
    pub fn new(original: Tensor) -> Result<Self> {
        floating(&original)?;
        if !original.is_leaf() {
            return Err(invalid("original parameter must be a leaf"));
        }
        Ok(Self {
            shape: original.shape(),
            original,
            transforms: Vec::new(),
            training: true,
        })
    }
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, mut transform: impl Parametrization + 'static) -> Self {
        if self.training {
            transform.train();
        } else {
            transform.eval();
        }
        self.transforms.push(Box::new(transform));
        self
    }
    pub fn len(&self) -> usize {
        self.transforms.len()
    }
    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }
    pub fn value(&self) -> Result<Tensor> {
        floating(&self.original)?;
        let mut output = self.original.clone();
        for transform in &self.transforms {
            output = transform.forward(&output)?;
            self.check(&output)?;
        }
        Ok(output)
    }
    fn check(&self, value: &Tensor) -> Result<()> {
        if value.shape() != self.shape || value.dtype() != self.original.dtype() {
            return Err(invalid("parametrization must preserve shape and dtype"));
        }
        floating(value)
    }
}
impl Module for ParametrizedTensor {
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        for transform in &self.transforms {
            transform.apply_dtype_preference(dtype)?;
        }
        Ok(())
    }
    fn validate_initialized(&self) -> Result<()> {
        for transform in &self.transforms {
            transform.validate_initialized()?;
        }
        Ok(())
    }
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        self.value()
    }
    fn parameters(&self) -> Vec<Tensor> {
        let mut seen = HashSet::new();
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .filter(|t| seen.insert(t.id()))
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut values = vec![("original".into(), self.original.clone())];
        for (i, t) in self.transforms.iter().enumerate() {
            values.extend(
                t.named_parameters()
                    .into_iter()
                    .map(|(n, t)| (format!("{i}.{n}"), t)),
            );
        }
        values
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.transforms
            .iter()
            .enumerate()
            .flat_map(|(i, m)| {
                m.named_buffers()
                    .into_iter()
                    .map(move |(n, t)| (format!("{i}.{n}"), t))
            })
            .collect()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.transforms
            .iter()
            .enumerate()
            .flat_map(|(i, m)| {
                m.rng_states()
                    .into_iter()
                    .map(move |(n, s)| (format!("{i}.{n}"), s))
            })
            .collect()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        super::validate_rng_schema(&self.rng_states(), states)?;
        for (i, t) in self.transforms.iter().enumerate() {
            t.validate_rng_states(&super::rng_children(states, &i.to_string()))?;
        }
        Ok(())
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        for (i, t) in self.transforms.iter().enumerate() {
            t.load_rng_states(&super::rng_children(states, &i.to_string()))?;
        }
        Ok(())
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        no_grad(|| {
            let mut value = candidate(state, "original")?.clone();
            self.check(&value)?;
            for (i, t) in self.transforms.iter().enumerate() {
                let child = state_children(state, &i.to_string());
                t.validate_state_dict(&child)?;
                value = t.candidate_value(&value, &child)?;
                self.check(&value)?;
            }
            Ok(())
        })
    }
    fn train(&mut self) {
        self.training = true;
        for t in &mut self.transforms {
            t.train();
        }
    }
    fn eval(&mut self) {
        self.training = false;
        for t in &mut self.transforms {
            t.eval();
        }
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut states = vec![(String::new(), self.training)];
        for (i, t) in self.transforms.iter().enumerate() {
            states.extend(prefix_mode_states(&i.to_string(), t.named_mode_states()));
        }
        states
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.training = own_mode(states);
        for (i, t) in self.transforms.iter_mut().enumerate() {
            t.load_mode_states(&mode_children(states, &i.to_string()))?;
        }
        Ok(())
    }
}

/// Linear with an explicit constrained weight; original parameter identities survive.
#[derive(Debug)]
pub struct ParametrizedLinear {
    pub weight: ParametrizedTensor,
    pub bias: Option<Tensor>,
    input: usize,
    output: usize,
}
impl ParametrizedLinear {
    pub fn from_linear(linear: Linear) -> Result<Self> {
        let shape = linear.weight.shape();
        if shape.len() != 2 || shape.contains(&0) {
            return Err(invalid("parametrized Linear needs nonempty matrix weights"));
        }
        Ok(Self {
            input: shape[1],
            output: shape[0],
            weight: ParametrizedTensor::new(linear.weight)?,
            bias: linear.bias,
        })
    }
    pub fn with_parametrization(mut self, transform: impl Parametrization + 'static) -> Self {
        self.weight = self.weight.add(transform);
        self
    }
    pub fn weight_norm(linear: Linear, dim: Option<usize>) -> Result<Self> {
        let transform = WeightNorm::new(&linear.weight, dim)?;
        Ok(Self::from_linear(linear)?.with_parametrization(transform))
    }
    pub fn spectral_norm(
        linear: Linear,
        dim: usize,
        power_iterations: usize,
        eps: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        let transform = SpectralNorm::new(&linear.weight, dim, power_iterations, eps, rng)?;
        Ok(Self::from_linear(linear)?.with_parametrization(transform))
    }
}
impl Module for ParametrizedLinear {
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        self.weight.apply_dtype_preference(dtype)
    }
    fn validate_initialized(&self) -> Result<()> {
        self.weight.validate_initialized()
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.shape().last() != Some(&self.input)
            || input.dtype() != self.weight.original.dtype()
        {
            return Err(invalid("parametrized Linear input mismatch"));
        }
        let weight = self.weight.value()?;
        let mut output = input.matmul(&weight.transpose(0, 1)?)?;
        if let Some(bias) = &self.bias {
            if bias.shape() != [self.output] || bias.dtype() != input.dtype() {
                return Err(invalid("parametrized Linear bias mismatch"));
            }
            output = output.add(bias)?;
        }
        Ok(output)
    }
    fn parameters(&self) -> Vec<Tensor> {
        let mut values = self.weight.parameters();
        if let Some(b) = &self.bias {
            values.push(b.clone());
        }
        let mut seen = HashSet::new();
        values.retain(|t| seen.insert(t.id()));
        values
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut values = self
            .weight
            .named_parameters()
            .into_iter()
            .map(|(n, t)| (format!("weight.{n}"), t))
            .collect::<Vec<_>>();
        if let Some(b) = &self.bias {
            values.push(("bias".into(), b.clone()));
        }
        values
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.weight
            .named_buffers()
            .into_iter()
            .map(|(n, t)| (format!("weight.{n}"), t))
            .collect()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.weight
            .rng_states()
            .into_iter()
            .map(|(n, s)| (format!("weight.{n}"), s))
            .collect()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        super::validate_rng_schema(&self.rng_states(), states)?;
        self.weight
            .validate_rng_states(&super::rng_children(states, "weight"))
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        self.weight
            .load_rng_states(&super::rng_children(states, "weight"))
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.weight
            .validate_state_dict(&state_children(state, "weight"))
    }
    fn train(&mut self) {
        self.weight.train();
    }
    fn eval(&mut self) {
        self.weight.eval();
    }
    fn is_training(&self) -> bool {
        self.weight.is_training()
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.weight.named_mode_states()
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.weight.load_mode_states(states)
    }
}

fn norm_except(input: &Tensor, dim: Option<usize>) -> Result<Tensor> {
    floating(input)?;
    let shape = input.shape();
    if let Some(dim) = dim {
        if dim >= shape.len() || shape.contains(&0) {
            return Err(invalid(
                "weight norm needs a valid dimension and nonempty tensor",
            ));
        }
        let mut axes = vec![dim];
        axes.extend((0..shape.len()).filter(|&a| a != dim));
        let rows = shape[dim];
        let columns = input.numel() / rows;
        let norm = linalg::vector_norm(
            &input.permute(&axes)?.reshape(&[rows, columns])?,
            2.0,
            1,
            false,
        )?;
        let mut broadcast = vec![1; shape.len()];
        broadcast[dim] = rows;
        norm.reshape(&broadcast)
    } else {
        linalg::vector_norm(&input.flatten()?, 2.0, 0, false)
    }
}
#[derive(Debug)]
pub struct WeightNorm {
    pub magnitude: Tensor,
    dim: Option<usize>,
    shape: Vec<usize>,
}
impl WeightNorm {
    pub fn new(weight: &Tensor, dim: Option<usize>) -> Result<Self> {
        let magnitude = no_grad(|| norm_except(weight, dim))?.detach().copy();
        if magnitude.data().contains(&0.0) {
            return Err(invalid("weight normalization is undefined for zero norm"));
        }
        magnitude.set_requires_grad(weight.requires_grad())?;
        Ok(Self {
            magnitude,
            dim,
            shape: weight.shape(),
        })
    }
    fn apply(&self, input: &Tensor, magnitude: &Tensor) -> Result<Tensor> {
        if input.shape() != self.shape
            || input.dtype() != magnitude.dtype()
            || magnitude.shape() != self.magnitude.shape()
        {
            return Err(invalid("weight norm shape/dtype mismatch"));
        }
        floating(magnitude)?;
        let norm = norm_except(input, self.dim)?;
        if norm.data().contains(&0.0) {
            return Err(invalid("weight normalization is undefined for zero norm"));
        }
        input.mul(magnitude)?.div(&norm)
    }
}
impl Module for WeightNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.apply(input, &self.magnitude)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.magnitude.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("magnitude".into(), self.magnitude.clone())]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let g = candidate(state, "magnitude")?;
        if g.shape() != self.magnitude.shape() || g.dtype() != self.magnitude.dtype() {
            return Err(invalid("weight norm magnitude schema mismatch"));
        }
        floating(g)
    }
}
impl Parametrization for WeightNorm {
    fn candidate_value(&self, input: &Tensor, state: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.apply(input, candidate(state, "magnitude")?)
    }
}

fn matrix(input: &Tensor, dim: usize, shape: &[usize]) -> Result<Tensor> {
    floating(input)?;
    if input.shape() != shape || shape.len() < 2 || dim >= shape.len() || shape.contains(&0) {
        return Err(invalid(
            "spectral norm needs a nonempty rank >= 2 tensor and valid dimension",
        ));
    }
    let mut axes = vec![dim];
    axes.extend((0..shape.len()).filter(|&a| a != dim));
    input
        .permute(&axes)?
        .reshape(&[shape[dim], input.numel() / shape[dim]])
}
fn normalize_vector(input: &Tensor, eps: f64) -> Result<Tensor> {
    let norm = linalg::vector_norm(input, 2.0, 0, false)?;
    if norm.item()? <= eps {
        return Err(invalid(
            "spectral normalization encountered a zero power-iteration vector",
        ));
    }
    input.div(&norm)
}
fn iterate(
    matrix: &Tensor,
    mut u: Tensor,
    mut v: Tensor,
    iterations: usize,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    for _ in 0..iterations {
        u = normalize_vector(&matrix.matmul(&v)?, eps)?;
        v = normalize_vector(&matrix.transpose(0, 1)?.matmul(&u)?, eps)?;
    }
    Ok((u, v))
}
#[derive(Debug)]
pub struct SpectralNorm {
    pub u: Tensor,
    pub v: Tensor,
    dim: usize,
    iterations: usize,
    eps: f64,
    shape: Vec<usize>,
    training: bool,
}
impl SpectralNorm {
    pub fn new(
        weight: &Tensor,
        dim: usize,
        power_iterations: usize,
        eps: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        if power_iterations == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(invalid(
                "spectral norm requires positive iterations and epsilon",
            ));
        }
        let shape = weight.shape();
        let matrix = no_grad(|| matrix(weight, dim, &shape))?;
        let mut candidate = rng.clone();
        let (u, v) = no_grad(|| {
            let u = Tensor::new_with_dtype(
                (0..matrix.shape()[0]).map(|_| candidate.normal()).collect(),
                vec![matrix.shape()[0]],
                weight.dtype(),
            )?;
            let v = Tensor::new_with_dtype(
                (0..matrix.shape()[1]).map(|_| candidate.normal()).collect(),
                vec![matrix.shape()[1]],
                weight.dtype(),
            )?;
            iterate(
                &matrix,
                normalize_vector(&u, eps)?,
                normalize_vector(&v, eps)?,
                15,
                eps,
            )
        })?;
        let result = Self {
            u: u.detach().copy(),
            v: v.detach().copy(),
            dim,
            iterations: power_iterations,
            eps,
            shape,
            training: true,
        };
        result.apply(weight, &result.u, &result.v)?;
        *rng = candidate;
        Ok(result)
    }
    fn apply(&self, input: &Tensor, u: &Tensor, v: &Tensor) -> Result<Tensor> {
        let matrix = matrix(input, self.dim, &self.shape)?;
        if u.shape() != [matrix.shape()[0]]
            || v.shape() != [matrix.shape()[1]]
            || u.dtype() != input.dtype()
            || v.dtype() != input.dtype()
        {
            return Err(invalid("spectral norm vector schema mismatch"));
        }
        floating(u)?;
        floating(v)?;
        let sigma = u.mul(&matrix.matmul(v)?)?.sum()?;
        if !sigma.item()?.is_finite() || sigma.item()? == 0.0 {
            return Err(invalid(
                "spectral norm is undefined for zero estimated singular value",
            ));
        }
        input.div(&sigma)
    }
}
impl Module for SpectralNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        // Both state paths use independent snapshots: later forwards may update
        // persistent vectors while this derivative graph remains alive.
        let (u, v) = if self.training {
            no_grad(|| {
                iterate(
                    &matrix(input, self.dim, &self.shape)?,
                    self.u.detach().copy(),
                    self.v.detach().copy(),
                    self.iterations,
                    self.eps,
                )
            })?
        } else {
            (self.u.detach().copy(), self.v.detach().copy())
        };
        let output = self.apply(input, &u, &v)?;
        if self.training {
            self.u.assign_tensor(&u)?;
            self.v.assign_tensor(&v)?;
        }
        Ok(output)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("u".into(), self.u.clone()), ("v".into(), self.v.clone())]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        for (name, reference) in [("u", &self.u), ("v", &self.v)] {
            let value = candidate(state, name)?;
            if value.shape() != reference.shape() || value.dtype() != reference.dtype() {
                return Err(invalid("spectral norm vector schema mismatch"));
            }
            floating(value)?;
            let norm = no_grad(|| linalg::vector_norm(value, 2.0, 0, false))?.item()?;
            let tolerance = match value.dtype() {
                DType::F64 => 1e-10,
                DType::F32 => 1e-5,
                _ => 8. * value.dtype().epsilon().expect("floating"),
            };
            if (norm - 1.0).abs() > tolerance {
                return Err(invalid("spectral norm vectors must have unit length"));
            }
        }
        Ok(())
    }
    fn train(&mut self) {
        self.training = true;
    }
    fn eval(&mut self) {
        self.training = false;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
impl Parametrization for SpectralNorm {
    fn candidate_value(&self, input: &Tensor, state: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.apply(input, candidate(state, "u")?, candidate(state, "v")?)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Positive {
    minimum: f64,
}
impl Positive {
    pub fn new(minimum: f64) -> Result<Self> {
        if !minimum.is_finite() || minimum < 0.0 {
            return Err(invalid("positive minimum must be finite nonnegative"));
        }
        Ok(Self { minimum })
    }
}
impl Module for Positive {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        let x = input.clone();
        let above = input.gt(&Tensor::full(&[], 20.0, input.dtype())?)?;
        input
            .softplus(1.0, 20.0)?
            .with_graph_backward(move |g| {
                Ok(vec![g.mul(&Tensor::where_cond(
                    &above,
                    &x.ones_like()?,
                    &x.sigmoid()?,
                )?)?])
            })
            .add_scalar(self.minimum)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
impl Parametrization for Positive {
    fn candidate_value(&self, input: &Tensor, _: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.forward(input)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct UnitNorm {
    dim: isize,
    eps: f64,
}
impl UnitNorm {
    pub fn new(dim: isize, eps: f64) -> Result<Self> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(invalid("normalization epsilon must be finite positive"));
        }
        Ok(Self { dim, eps })
    }
}
impl Module for UnitNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        functional::normalize(input, 2.0, self.dim, self.eps)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
impl Parametrization for UnitNorm {
    fn candidate_value(&self, input: &Tensor, _: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.forward(input)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Symmetric;
impl Module for Symmetric {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        let shape = input.shape();
        if shape.len() < 2 || shape[shape.len() - 1] != shape[shape.len() - 2] {
            return Err(invalid("symmetric constraint needs square matrices"));
        }
        input.add(&input.transpose_dim(-1, -2)?)?.scale(0.5)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
impl Parametrization for Symmetric {
    fn candidate_value(&self, input: &Tensor, _: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.forward(input)
    }
}
/// Square orthogonal matrices via Cayley coordinates, not a right inverse of W.
#[derive(Clone, Copy, Debug, Default)]
pub struct CayleyOrthogonal;
impl Module for CayleyOrthogonal {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        floating(input)?;
        let shape = input.shape();
        if shape.len() < 2 || shape[shape.len() - 1] != shape[shape.len() - 2] {
            return Err(invalid("Cayley constraint needs square matrices"));
        }
        let skew = input.sub(&input.transpose_dim(-1, -2)?)?.scale(0.5)?;
        let eye = Tensor::eye(shape[shape.len() - 1], input.dtype())?;
        linalg::solve(&eye.add(&skew)?, &eye.sub(&skew)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
impl Parametrization for CayleyOrthogonal {
    fn candidate_value(&self, input: &Tensor, _: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.forward(input)
    }
}

#[derive(Debug)]
pub struct PruningMask {
    pub mask: Tensor,
}
impl PruningMask {
    pub fn new(mask: Tensor) -> Result<Self> {
        floating(&mask)?;
        if mask.data().iter().any(|&x| x != 0.0 && x != 1.0) {
            return Err(invalid("pruning mask must be binary"));
        }
        Ok(Self {
            mask: mask.detach().copy(),
        })
    }
    pub fn magnitude(weight: &Tensor, amount: f64) -> Result<Self> {
        floating(weight)?;
        if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
            return Err(invalid("pruning amount must be in [0,1]"));
        }
        let values = weight.data();
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&a, &b| values[a].abs().total_cmp(&values[b].abs()).then(a.cmp(&b)));
        let count = (values.len() as f64 * amount).round_ties_even() as usize;
        let mut mask = vec![1.0; values.len()];
        for &i in order.iter().take(count) {
            mask[i] = 0.0;
        }
        Self::new(Tensor::new_with_dtype(
            mask,
            weight.shape(),
            weight.dtype(),
        )?)
    }
    fn apply(&self, input: &Tensor, mask: &Tensor) -> Result<Tensor> {
        if input.shape() != self.mask.shape() || input.dtype() != mask.dtype() {
            return Err(invalid("pruning mask shape/dtype mismatch"));
        }
        if mask.shape() != self.mask.shape() || mask.data().iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err(invalid("pruning mask must remain binary and shape-matched"));
        }
        floating(input)?;
        input.mul(&mask.detach().copy())
    }
}
impl Module for PruningMask {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.apply(input, &self.mask)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("mask".into(), self.mask.clone())]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let mask = candidate(state, "mask")?;
        if mask.shape() != self.mask.shape()
            || mask.dtype() != self.mask.dtype()
            || mask.data().iter().any(|&v| v != 0.0 && v != 1.0)
        {
            return Err(invalid("invalid pruning mask candidate"));
        }
        Ok(())
    }
}
impl Parametrization for PruningMask {
    fn candidate_value(&self, input: &Tensor, state: &BTreeMap<String, Tensor>) -> Result<Tensor> {
        self.apply(input, candidate(state, "mask")?)
    }
}

fn unique(parameters: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut seen = HashSet::new();
    let mut output = Vec::new();
    let mut dtype = None;
    for t in parameters {
        if !seen.insert(t.id()) {
            continue;
        }
        if !t.is_leaf() || !t.dtype().is_floating() || dtype.is_some_and(|d| d != t.dtype()) {
            return Err(invalid(
                "parameter vectors require uniform floating leaf tensors",
            ));
        }
        dtype = Some(t.dtype());
        output.push(t.clone());
    }
    Ok(output)
}
/// Deduplicate tied tensor identities in first-occurrence order, including frozen
/// leaves. Distinct strided views remain separate vector segments.
pub fn parameters_to_vector(parameters: &[Tensor]) -> Result<Tensor> {
    let values = unique(parameters)?;
    if values.is_empty() {
        return Tensor::zeros(&[0]);
    }
    Tensor::concat(
        &values
            .iter()
            .map(Tensor::flatten)
            .collect::<Result<Vec<_>>>()?,
        0,
    )
}
/// Atomically copy values into existing leaves, preserving identities and strides.
/// Conflicting overlapping aliases are rejected before any value/version changes.
pub fn vector_to_parameters(vector: &Tensor, parameters: &[Tensor]) -> Result<()> {
    let targets = unique(parameters)?;
    let mut count = 0usize;
    for t in &targets {
        count = count
            .checked_add(t.numel())
            .ok_or_else(|| invalid("parameter vector length overflow"))?;
    }
    if vector.shape() != [count]
        || targets.first().is_some_and(|t| t.dtype() != vector.dtype())
        || !vector.dtype().is_floating()
    {
        return Err(invalid("parameter vector dtype/length mismatch"));
    }
    let source = vector.detach().copy();
    let mut offset = 0;
    let mut saved = Vec::new();
    let mut named = Vec::new();
    for (i, t) in targets.iter().enumerate() {
        saved.push((
            i.to_string(),
            source.narrow(0, offset, t.numel())?.reshape(&t.shape())?,
        ));
        named.push((i.to_string(), t.clone()));
        offset += t.numel();
    }
    crate::checkpoint::restore_named_tensors(&named, &saved)
}
