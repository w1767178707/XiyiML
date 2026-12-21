use super::{Module, checked_elements};
use crate::{Error, Result, Tensor, random::Rng};
use std::cell::RefCell;

/// Affine transformation of the final dimension, preserving all leading axes.
#[derive(Debug)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
    packed: crate::cpu::linear::WeightCache,
}

impl Linear {
    /// Wrap a finite [output, input] matrix and optional bias without allocating
    /// a second weight matrix. The tensors keep their identity and trainability.
    pub fn from_weights(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        let [out_features, in_features] = *weight.shape_ref().as_array::<2>().ok_or_else(|| {
            Error::InvalidShape("expected [out_features, in_features] linear weight".into())
        })?;
        if in_features == 0
            || out_features == 0
            || !matches!(weight.dtype(), crate::DType::F32 | crate::DType::F64)
            || bias
                .as_ref()
                .is_some_and(|b| b.shape_ref() != [out_features] || b.dtype() != weight.dtype())
            || !weight.all_finite()
            || bias.as_ref().is_some_and(|b| !b.all_finite())
        {
            return Err(Error::Format(
                "expected finite, compatible linear weights".into(),
            ));
        }
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            packed: Default::default(),
        })
    }

    /// Expected length of the input's final axis.
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Length of the output's final axis.
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Apply this affine map followed by ReLU. In no-grad F32/F64 inference
    /// the activation may reuse the freshly materialized affine output.
    pub fn forward_relu(&self, input: &Tensor) -> Result<Tensor> {
        self.forward(input)?.relu_linear_output()
    }

    fn compatible_parameters(&self, dtype: crate::DType) -> bool {
        self.weight.dtype() == dtype
            && self.weight.shape_ref() == [self.out_features, self.in_features]
            && self
                .bias
                .as_ref()
                .is_none_or(|b| b.dtype() == dtype && b.shape_ref() == [self.out_features])
    }

    fn inference_affine(
        &self,
        dtype: crate::DType,
    ) -> Option<crate::cpu::linear::InferenceAffine<'_>> {
        (self.weight.is_leaf() && self.compatible_parameters(dtype)).then_some(
            crate::cpu::linear::InferenceAffine {
                weight: &self.weight,
                bias: self.bias.as_ref(),
                cache: &self.packed,
            },
        )
    }

    pub(super) fn recurrent_affine(
        &self,
        dtype: crate::DType,
    ) -> Option<impl Fn(&[f64], &mut [f64]) + use<>> {
        (self.weight.is_leaf()
            && self.compatible_parameters(dtype)
            && !crate::profiler::is_enabled()
            && (dtype == crate::DType::F64
                || (dtype == crate::DType::F32
                    && crate::cpu::linear_precision() == crate::cpu::LinearPrecision::Float64)))
            .then(|| self.packed.inference(&self.weight, self.bias.as_ref()))
    }

    pub(super) fn try_feed_forward(
        input: &Tensor,
        first: &dyn std::any::Any,
        second: &dyn std::any::Any,
    ) -> Option<Result<Tensor>> {
        let dtype = input.dtype();
        if !matches!(dtype, crate::DType::F32 | crate::DType::F64)
            || crate::amp::is_autocast_enabled()
            || crate::profiler::is_enabled()
            || crate::cpu::linear_precision() != crate::cpu::LinearPrecision::Float64
            || crate::cpu::num_threads() == 1
        {
            return None;
        }
        let first = first.downcast_ref::<Self>()?.inference_affine(dtype)?;
        let second = second.downcast_ref::<Self>()?.inference_affine(dtype)?;
        crate::cpu::linear::parallel_feed_forward(input, first, second)
    }

    /// Install independently materialized affine parameters for an eval fusion.
    pub(super) fn with_fused_parameters(&self, weight: Tensor, bias: Tensor) -> Self {
        Self {
            weight,
            bias: Some(bias),
            in_features: self.in_features,
            out_features: self.out_features,
            packed: Default::default(),
        }
    }
    /// PyTorch-compatible uniform initialization, bound `1/sqrt(in_features)`.
    pub fn new(in_features: usize, out_features: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(Error::InvalidArgument(
                "linear feature counts must be positive".into(),
            ));
        }
        let count = checked_elements(&[in_features, out_features])?;
        let bound = 1.0 / (in_features as f64).sqrt();
        let weight = Tensor::parameter(
            (0..count)
                .map(|_| (2.0 * rng.uniform() - 1.0) * bound)
                .collect(),
            vec![out_features, in_features],
        )?;
        let bias = if bias {
            Some(Tensor::parameter(
                (0..out_features)
                    .map(|_| (2.0 * rng.uniform() - 1.0) * bound)
                    .collect(),
                vec![out_features],
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            packed: Default::default(),
        })
    }
}

impl Module for Linear {
    fn reusable_inference_replica(&self) -> bool {
        true
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        Self {
            weight: state.get("weight")?.clone(),
            bias: self
                .bias
                .as_ref()
                .map(|_| state.get("bias").cloned())
                .transpose()?,
            in_features: self.in_features,
            out_features: self.out_features,
            packed: Default::default(),
        }
        .forward(input)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let cast_dtype = match &self.bias {
            Some(bias) => crate::amp::lower_precision(&[input, &self.weight, bias]),
            None => crate::amp::lower_precision(&[input, &self.weight]),
        };
        if let Some(dtype) = cast_dtype {
            let cast = Self {
                weight: self.weight.to_dtype(dtype)?,
                bias: self.bias.as_ref().map(|b| b.to_dtype(dtype)).transpose()?,
                in_features: self.in_features,
                out_features: self.out_features,
                packed: Default::default(),
            };
            return crate::amp::disabled(|| cast.forward(&input.to_dtype(dtype)?));
        }
        let _profile = crate::profiler::record_operation("nn::linear", &[input, &self.weight]);
        let shape = input.shape_ref();
        if shape.last() != Some(&self.in_features) {
            return Err(Error::InvalidShape(format!(
                "linear expects final dimension {}, got {shape:?}",
                self.in_features
            )));
        }
        if matches!(input.dtype(), crate::DType::F32 | crate::DType::F64)
            && self.compatible_parameters(input.dtype())
        {
            return crate::cpu::linear::affine(
                input,
                &self.weight,
                self.bias.as_ref(),
                Some(&self.packed),
            );
        }
        let rows = input.numel() / self.in_features;
        let x = input.reshape(&[rows, self.in_features])?;
        let mut output = x.matmul(&self.weight.transpose(0, 1)?)?;
        if let Some(bias) = &self.bias {
            output = output.add(bias)?;
        }
        let mut shape = shape.to_vec();
        *shape.last_mut().expect("validated nonempty shape") = self.out_features;
        output.reshape(&shape)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, tensor)| tensor)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = vec![("weight".into(), self.weight.clone())];
        if let Some(bias) = &self.bias {
            params.push(("bias".into(), bias.clone()));
        }
        params
    }
}

/// An affine map followed by ReLU, with the same `weight` and `bias`
/// state-dictionary names as its inner Linear.
#[derive(Debug)]
pub struct LinearRelu {
    pub linear: Linear,
}

impl LinearRelu {
    pub fn new(in_features: usize, out_features: usize, bias: bool, rng: &mut Rng) -> Result<Self> {
        Ok(Linear::new(in_features, out_features, bias, rng)?.into())
    }
}

impl From<Linear> for LinearRelu {
    fn from(linear: Linear) -> Self {
        Self { linear }
    }
}

impl Module for LinearRelu {
    fn reusable_inference_replica(&self) -> bool {
        true
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.linear.forward_relu(input)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.linear
            .forward_with_state(input, state)?
            .relu_linear_output()
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.linear.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.linear.named_parameters()
    }
}

macro_rules! activation {
    ($name:ident, $method:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        impl Module for $name {
            fn forward_with_state(
                &self,
                input: &Tensor,
                _: &crate::func::FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.forward(input)
            }
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                input.$method()
            }
            fn parameters(&self) -> Vec<Tensor> {
                Vec::new()
            }
        }
    };
}
activation!(
    Relu,
    relu,
    "Rectified linear activation (zero derivative at the origin)."
);
activation!(Tanh, tanh, "Hyperbolic tangent activation.");
activation!(Sigmoid, sigmoid, "Numerically stable logistic sigmoid.");
activation!(
    Gelu,
    gelu,
    "Gaussian error linear unit using the Gaussian CDF."
);
activation!(
    GeluTanh,
    gelu_tanh,
    "Gaussian error linear unit using the tanh approximation."
);
activation!(Silu, silu, "Sigmoid linear unit (Swish).");

#[derive(Clone, Copy, Debug)]
pub struct Softmax {
    axis: usize,
}
impl Softmax {
    pub fn axis(&self) -> usize {
        self.axis
    }

    pub fn new(axis: usize) -> Self {
        Self { axis }
    }
}
impl Module for Softmax {
    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.softmax(self.axis)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

/// Flatten `start_dim..rank` into one dimension; `Flatten::default()` keeps batch.
#[derive(Clone, Copy, Debug)]
pub struct Flatten {
    start_dim: usize,
}
impl Default for Flatten {
    fn default() -> Self {
        Self { start_dim: 1 }
    }
}
impl Flatten {
    pub fn start_dim(&self) -> usize {
        self.start_dim
    }

    pub fn new(start_dim: usize) -> Self {
        Self { start_dim }
    }
}
impl Module for Flatten {
    fn forward_with_state(
        &self,
        input: &Tensor,
        _: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.forward(input)
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let shape = input.shape();
        if self.start_dim >= shape.len() {
            return Err(Error::InvalidShape(
                "flatten start dimension is outside input rank".into(),
            ));
        }
        let mut output = shape[..self.start_dim].to_vec();
        let dims = &shape[self.start_dim..];
        let flattened = if dims.contains(&0) {
            0
        } else {
            dims.iter()
                .try_fold(1usize, |n, &dim| n.checked_mul(dim))
                .ok_or_else(|| Error::InvalidShape("flattened dimension exceeds usize".into()))?
        };
        output.push(flattened);
        input.reshape(&output)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

/// Inverted dropout. Independent calls advance the explicitly seeded RNG.
#[derive(Debug)]
pub struct Dropout {
    probability: f64,
    rng: RefCell<Rng>,
    training: bool,
}
impl Dropout {
    pub fn probability(&self) -> f64 {
        self.probability
    }
    pub fn is_active(&self) -> bool {
        self.training && self.probability != 0.0
    }
    pub fn new(probability: f64, seed: u64) -> Result<Self> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(Error::InvalidArgument(
                "dropout probability must be in [0, 1]".into(),
            ));
        }
        Ok(Self {
            probability,
            rng: RefCell::new(Rng::new(seed)),
            training: true,
        })
    }
}
impl Module for Dropout {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        super::functional::dropout(
            input,
            self.probability,
            self.training,
            &mut self.rng.borrow_mut(),
        )
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        let draws = self.is_active() && self.probability < 1.0 && input.numel() > 0;
        super::functional::with_layer_rng(state, draws, |rng| {
            super::functional::dropout(input, self.probability, self.training, rng)
        })
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, crate::random::RngState)> {
        vec![("rng".into(), self.rng.borrow().state_dict())]
    }
    fn load_rng_states(&self, states: &[(String, crate::random::RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        self.rng.borrow_mut().load_state_dict(&states[0].1)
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

/// Dense embedding table. Repeated token indices accumulate their gradients.
#[derive(Debug)]
pub struct Embedding {
    pub weight: Tensor,
    vocabulary_size: usize,
    embedding_dim: usize,
    padding_idx: Option<usize>,
    max_norm: Option<f64>,
    norm_type: f64,
    scale_grad_by_freq: bool,
}
impl Embedding {
    pub fn new(vocabulary_size: usize, embedding_dim: usize, rng: &mut Rng) -> Result<Self> {
        if vocabulary_size == 0 || embedding_dim == 0 {
            return Err(Error::InvalidArgument(
                "embedding dimensions must be positive".into(),
            ));
        }
        let count = checked_elements(&[vocabulary_size, embedding_dim])?;
        let weight = Tensor::parameter(
            (0..count).map(|_| rng.normal()).collect(),
            vec![vocabulary_size, embedding_dim],
        )?;
        Ok(Self {
            weight,
            vocabulary_size,
            embedding_dim,
            padding_idx: None,
            max_norm: None,
            norm_type: 2.0,
            scale_grad_by_freq: false,
        })
    }
    pub fn padding_idx(mut self, index: usize) -> Result<Self> {
        if index >= self.vocabulary_size {
            return Err(Error::InvalidArgument(
                "embedding padding index outside vocabulary".into(),
            ));
        }
        let mut data = self.weight.data();
        data[index * self.embedding_dim..(index + 1) * self.embedding_dim].fill(0.0);
        self.weight.assign(&data)?;
        self.padding_idx = Some(index);
        Ok(self)
    }
    pub fn max_norm(mut self, norm: f64, p: f64) -> Result<Self> {
        if !norm.is_finite() || norm <= 0.0 || !p.is_finite() || p <= 0.0 {
            return Err(Error::InvalidArgument(
                "embedding norm and p must be finite positive".into(),
            ));
        }
        self.max_norm = Some(norm);
        self.norm_type = p;
        Ok(self)
    }
    pub fn scale_grad_by_freq(mut self, enabled: bool) -> Self {
        self.scale_grad_by_freq = enabled;
        self
    }

    pub fn options(&self) -> super::functional_layers::EmbeddingOptions {
        super::functional_layers::EmbeddingOptions {
            padding_idx: self.padding_idx.map(|i| i as isize),
            scale_grad_by_freq: self.scale_grad_by_freq,
        }
    }

    pub fn norm_limit(&self) -> Option<(f64, f64)> {
        self.max_norm.map(|m| (m, self.norm_type))
    }

    /// Lookup explicit integer indices without a floating-point conversion.
    pub fn lookup(&self, indices: &[usize]) -> Result<Tensor> {
        if indices.iter().any(|&i| i >= self.vocabulary_size) {
            return Err(Error::InvalidArgument(
                "embedding token outside vocabulary".into(),
            ));
        }
        if let Some(max_norm) = self.max_norm {
            let mut data = self.weight.data();
            let mut changed = false;
            for &index in indices {
                let row = &mut data[index * self.embedding_dim..(index + 1) * self.embedding_dim];
                let norm = row
                    .iter()
                    .map(|x| x.abs().powf(self.norm_type))
                    .sum::<f64>()
                    .powf(1.0 / self.norm_type);
                if norm > max_norm {
                    let scale = max_norm / (norm + 1e-7);
                    for x in row {
                        *x *= scale;
                    }
                    changed = true;
                }
            }
            if changed {
                self.weight.assign(&data)?;
            }
        }
        if self.padding_idx.is_none() && !self.scale_grad_by_freq {
            return self.weight.gather_rows(indices);
        }
        let data = self.weight.data();
        let dim = self.embedding_dim;
        let mut counts = vec![0usize; self.vocabulary_size];
        for &i in indices {
            counts[i] += 1;
        }
        let output = indices
            .iter()
            .flat_map(|&i| data[i * dim..(i + 1) * dim].iter().copied())
            .collect();
        let indices = indices.to_vec();
        let padding = self.padding_idx;
        let scale = self.scale_grad_by_freq;
        Tensor::operation(
            output,
            vec![indices.len(), dim],
            vec![self.weight.clone()],
            move |g| {
                let mut dw = vec![0.0; data.len()];
                for (row, &i) in indices.iter().enumerate() {
                    if Some(i) == padding {
                        continue;
                    }
                    let divisor = if scale { counts[i] as f64 } else { 1.0 };
                    for j in 0..dim {
                        dw[i * dim + j] += g[row * dim + j] / divisor;
                    }
                }
                Ok(vec![dw])
            },
        )
    }
}
impl Module for Embedding {
    /// For composition, accepts a tensor of finite nonnegative integral token IDs.
    /// Token inputs are discrete and have no gradients; use `lookup` for integer IDs.
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.requires_grad() {
            return Err(Error::InvalidArgument(
                "embedding token indices cannot require gradients".into(),
            ));
        }
        let indices = input
            .data()
            .into_iter()
            .map(|x| {
                if !x.is_finite() || x < 0.0 || x.fract() != 0.0 || x >= self.vocabulary_size as f64
                {
                    Err(Error::InvalidArgument(
                        "embedding token is outside vocabulary".into(),
                    ))
                } else {
                    Ok(x as usize)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut shape = input.shape();
        shape.push(self.embedding_dim);
        self.lookup(&indices)?.reshape(&shape)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
}
