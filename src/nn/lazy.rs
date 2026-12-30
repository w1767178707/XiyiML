//! Shape-inferred layers with explicit materialization boundaries. Materialize
//! before binding optimizers or loading state; tensor identities are then fixed.
use super::{
    BatchNorm1d, BatchNorm2d, BatchNorm3d, ConvNd, ConvNdConfig, InstanceNorm1d, InstanceNorm2d,
    InstanceNorm3d, Linear, Module, checked_elements, validate_rng_schema,
};
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    no_grad,
    random::{Rng, RngState},
};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
};

trait Materialized: Module + std::any::Any {}
impl<T: Module + 'static> Materialized for T {}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Input channels are inferred on first use; the remaining spatial settings are
/// explicit. Padding is symmetric zero padding. Ordinary convolutions require
/// zero output_padding, and transposed convolutions use the usual output rule.
#[derive(Clone, Debug)]
pub struct LazyConvConfig<const D: usize> {
    pub out_channels: usize,
    pub kernel_size: [usize; D],
    pub stride: [usize; D],
    pub padding: [usize; D],
    pub dilation: [usize; D],
    pub groups: usize,
    pub bias: bool,
    pub output_padding: [usize; D],
}
impl<const D: usize> LazyConvConfig<D> {
    pub fn new(out_channels: usize, kernel_size: [usize; D]) -> Self {
        Self {
            out_channels,
            kernel_size,
            stride: [1; D],
            padding: [0; D],
            dilation: [1; D],
            groups: 1,
            bias: true,
            output_padding: [0; D],
        }
    }
    fn config(&self, transposed: bool) -> Result<ConvNdConfig> {
        if !(1..=3).contains(&D)
            || self.out_channels == 0
            || self.groups == 0
            || !self.out_channels.is_multiple_of(self.groups)
            || self.kernel_size.contains(&0)
            || self.stride.contains(&0)
            || self.dilation.contains(&0)
            || (!transposed && self.output_padding.iter().any(|&n| n != 0))
            || (0..D).any(|i| {
                self.output_padding[i] >= self.stride[i]
                    && self.output_padding[i] >= self.dilation[i]
            })
        {
            return Err(invalid("invalid lazy convolution configuration"));
        }
        let mut config =
            ConvNdConfig::new(self.groups, self.out_channels, self.kernel_size.to_vec());
        config.stride = self.stride.to_vec();
        config.padding = self.padding.to_vec();
        config.dilation = self.dilation.to_vec();
        config.groups = self.groups;
        config.bias = self.bias;
        config.output_padding = self.output_padding.to_vec();
        config.transposed = transposed;
        Ok(config)
    }
}

#[derive(Clone, Debug)]
pub struct LazyBatchNormConfig {
    pub eps: f64,
    pub momentum: Option<f64>,
    pub affine: bool,
    pub track_running_stats: bool,
}
impl Default for LazyBatchNormConfig {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: Some(0.1),
            affine: true,
            track_running_stats: true,
        }
    }
}
#[derive(Clone, Debug)]
pub struct LazyInstanceNormConfig {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
}
impl Default for LazyInstanceNormConfig {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: 0.1,
            affine: false,
            track_running_stats: false,
        }
    }
}
fn norm_options(eps: f64, momentum: Option<f64>) -> Result<()> {
    if !eps.is_finite()
        || eps <= 0.0
        || momentum.is_some_and(|m| !m.is_finite() || !(0.0..=1.0).contains(&m))
    {
        return Err(invalid(
            "lazy normalization requires positive finite epsilon and momentum in [0,1]",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
enum Spec {
    Linear {
        out: usize,
        bias: bool,
    },
    Conv(ConvNdConfig),
    BatchNorm {
        dimensions: usize,
        config: LazyBatchNormConfig,
    },
    InstanceNorm {
        dimensions: usize,
        config: LazyInstanceNormConfig,
    },
}
impl Spec {
    fn random(&self) -> bool {
        matches!(self, Self::Linear { .. } | Self::Conv(_))
    }
    fn inferred(&self, input: &Tensor) -> Result<usize> {
        if !input.dtype().is_floating() {
            return Err(invalid("lazy layers require floating input"));
        }
        let shape = input.shape();
        let channel = match self {
            Self::Linear { .. } => shape.last().copied().filter(|n| *n > 0),
            Self::Conv(config) => {
                let dimensions = config.kernel_size.len();
                if shape.len() == dimensions + 1 {
                    Some(shape[0])
                } else if shape.len() == dimensions + 2 {
                    Some(shape[1])
                } else {
                    None
                }
            }
            Self::BatchNorm { dimensions, .. } => {
                if (*dimensions == 1 && matches!(shape.len(), 2 | 3))
                    || (*dimensions > 1 && shape.len() == dimensions + 2)
                {
                    Some(shape[1])
                } else {
                    None
                }
            }
            Self::InstanceNorm { dimensions, .. } => {
                if shape.len() == dimensions + 1 {
                    Some(shape[0])
                } else if shape.len() == dimensions + 2 {
                    Some(shape[1])
                } else {
                    None
                }
            }
        }
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("lazy input rank or feature/channel count is invalid"))?;
        if let Self::Conv(config) = self
            && !channel.is_multiple_of(config.groups)
        {
            return Err(invalid(
                "inferred input channels must be divisible by groups",
            ));
        }
        Ok(channel)
    }
    fn build(&self, features: usize, rng: &mut Rng) -> Result<Box<dyn Materialized>> {
        Ok(match self {
            Self::Linear { out, bias } => Box::new(Linear::new(features, *out, *bias, rng)?),
            Self::Conv(config) => {
                let mut config = config.clone();
                config.in_channels = features;
                Box::new(ConvNd::new(config, rng)?)
            }
            Self::BatchNorm {
                dimensions,
                config: c,
            } => {
                macro_rules! make {
                    ($name:ident) => {
                        Box::new(
                            $name::with_momentum(features, c.eps, c.momentum)?
                                .affine(c.affine)
                                .track_running_stats(c.track_running_stats),
                        ) as Box<dyn Materialized>
                    };
                }
                match dimensions {
                    1 => make!(BatchNorm1d),
                    2 => make!(BatchNorm2d),
                    _ => make!(BatchNorm3d),
                }
            }
            Self::InstanceNorm {
                dimensions,
                config: c,
            } => {
                macro_rules! make {
                    ($name:ident) => {
                        Box::new(
                            $name::new(features, c.eps)?
                                .affine(c.affine)
                                .track_running_stats(c.track_running_stats)
                                .momentum(c.momentum)?,
                        ) as Box<dyn Materialized>
                    };
                }
                match dimensions {
                    1 => make!(InstanceNorm1d),
                    2 => make!(InstanceNorm2d),
                    _ => make!(InstanceNorm3d),
                }
            }
        })
    }
}

#[derive(Debug)]
struct LazyCore {
    spec: Spec,
    inner: RefCell<Option<Box<dyn Materialized>>>,
    inferred: Cell<Option<usize>>,
    dtype: Cell<DType>,
    training: Cell<bool>,
    rng: RefCell<Rng>,
}
impl LazyCore {
    fn new(spec: Spec, seed: u64) -> Self {
        Self {
            spec,
            inner: RefCell::new(None),
            inferred: Cell::new(None),
            dtype: Cell::new(DType::F64),
            training: Cell::new(true),
            rng: RefCell::new(Rng::new(seed)),
        }
    }
    fn initialized(&self) -> bool {
        self.inferred.get().is_some()
    }
    fn candidate(&self, input: &Tensor) -> Result<(Box<dyn Materialized>, Rng, usize)> {
        let features = self.spec.inferred(input)?;
        let mut rng = self.rng.borrow().clone();
        let mut module = self.spec.build(features, &mut rng)?;
        module.to_dtype(self.dtype.get())?;
        if self.training.get() {
            module.train();
        } else {
            module.eval();
        }
        Ok((module, rng, features))
    }
    fn commit(&self, module: Box<dyn Materialized>, rng: Rng, features: usize) {
        self.inner.replace(Some(module));
        self.rng.replace(rng);
        self.inferred.set(Some(features));
    }
    fn materialize(&self, input: &Tensor) -> Result<()> {
        if self.initialized() {
            return Ok(());
        }
        let (module, rng, features) = self.candidate(input)?;
        let initial: BTreeMap<_, _> = module
            .state_dict()
            .into_iter()
            .map(|(n, t)| (n, t.copy()))
            .collect();
        no_grad(|| module.forward(input))?;
        // Validation is local: materialize does not count a training minibatch
        // or move running statistics. First forward updates them normally.
        module.load_state_dict(&initial)?;
        self.commit(module, rng, features);
        Ok(())
    }
    fn forward(&self, input: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        if self.initialized() {
            let features = self.spec.inferred(input)?;
            if Some(features) != self.inferred.get() {
                return Err(invalid("lazy layer input feature/channel count changed"));
            }
            let borrow = self.inner.borrow();
            let module = borrow.as_ref().expect("materialized module");
            return match state {
                Some(state) => module.forward_with_state(input, state),
                None => module.forward(input),
            };
        }
        if state.is_some() {
            return Err(invalid(
                "materialize the lazy layer before functional forward",
            ));
        }
        let (module, rng, features) = self.candidate(input)?;
        let output = module.forward(input)?;
        self.commit(module, rng, features);
        Ok(output)
    }
    fn to_dtype(&self, dtype: DType) -> Result<()> {
        if !dtype.is_floating() {
            return Err(invalid("lazy layers require floating dtype"));
        }
        if let Some(module) = self.inner.borrow().as_ref() {
            module.to_dtype(dtype)?;
        }
        self.dtype.set(dtype);
        Ok(())
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.inner
            .borrow()
            .as_ref()
            .map(|m| m.parameters())
            .unwrap_or_default()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner
            .borrow()
            .as_ref()
            .map(|m| m.named_parameters())
            .unwrap_or_default()
    }
    fn buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .borrow()
            .as_ref()
            .map(|m| m.named_buffers())
            .unwrap_or_default()
    }
    fn validate_initialized(&self) -> Result<()> {
        if self.initialized() {
            Ok(())
        } else {
            Err(invalid(
                "lazy layer is uninitialized; materialize or run a dry forward before binding an optimizer or loading/saving state",
            ))
        }
    }
    fn validate_state(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.validate_initialized()?;
        self.inner
            .borrow()
            .as_ref()
            .expect("validated module")
            .validate_state_dict(state)
    }
    fn mode(&self, training: bool) {
        if let Some(module) = self.inner.borrow_mut().as_mut() {
            if training {
                module.train();
            } else {
                module.eval();
            }
        }
        self.training.set(training);
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        if self.spec.random() {
            vec![("initialization".into(), self.rng.borrow().state_dict())]
        } else {
            Vec::new()
        }
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        validate_rng_schema(&self.rng_states(), states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        if let Some((_, state)) = states.first() {
            self.rng.borrow_mut().load_state_dict(state)?;
        }
        Ok(())
    }
}

macro_rules! lazy_methods {
    () => {
        /// True after a successful first forward or explicit materialize.
        pub fn is_initialized(&self) -> bool {
            self.0.initialized()
        }
        /// Validate and materialize without retaining a graph or advancing norm
        /// running statistics. Calling this again is a no-op.
        pub fn materialize(&self, input: &Tensor) -> Result<()> {
            self.0.materialize(input)
        }
        /// Inspect an initialized layer without replacing its parameters or buffers.
        /// Backends can lower the concrete layer while the borrow is held.
        pub fn with_materialized<R>(
            &self,
            f: impl FnOnce(&dyn std::any::Any) -> Result<R>,
        ) -> Result<R> {
            let inner = self.0.inner.borrow();
            let layer = inner
                .as_deref()
                .ok_or_else(|| invalid("materialize the lazy layer before backend binding"))?;
            f(layer)
        }
        pub fn dtype(&self) -> DType {
            self.0.dtype.get()
        }
    };
}
macro_rules! module {
    ($name:ident) => {
        impl Module for $name {
            fn forward(&self, input: &Tensor) -> Result<Tensor> {
                self.0.forward(input, None)
            }
            fn forward_with_state(
                &self,
                input: &Tensor,
                state: &FunctionalState<'_>,
            ) -> Result<Tensor> {
                self.0.forward(input, Some(state))
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.0.parameters()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.0.named_parameters()
            }
            fn named_buffers(&self) -> Vec<(String, Tensor)> {
                self.0.buffers()
            }
            fn validate_initialized(&self) -> Result<()> {
                self.0.validate_initialized()
            }
            fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
                self.0.validate_state(state)
            }
            fn to_dtype(&self, dtype: DType) -> Result<()> {
                self.0.to_dtype(dtype)
            }
            fn apply_dtype_preference(&self, dtype: DType) -> Result<()> {
                self.0.to_dtype(dtype)
            }
            fn train(&mut self) {
                self.0.mode(true);
            }
            fn eval(&mut self) {
                self.0.mode(false);
            }
            fn is_training(&self) -> bool {
                self.0.training.get()
            }
            fn rng_states(&self) -> Vec<(String, RngState)> {
                self.0.rng_states()
            }
            fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
                self.0.validate_rng_states(states)
            }
            fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
                self.0.load_rng_states(states)
            }
        }
    };
}

/// Linear transformation whose final input feature count is inferred. Default
/// dtype is F64, matching this crate's ordinary layers; set to_dtype beforehand
/// for F32 masters. Parameters do not exist until successful materialization.
#[derive(Debug)]
pub struct LazyLinear(LazyCore);
impl LazyLinear {
    pub fn new(out_features: usize, bias: bool, seed: u64) -> Result<Self> {
        if out_features == 0 {
            return Err(invalid("lazy linear output features must be positive"));
        }
        checked_elements(&[out_features])?;
        Ok(Self(LazyCore::new(
            Spec::Linear {
                out: out_features,
                bias,
            },
            seed,
        )))
    }
    pub fn in_features(&self) -> Option<usize> {
        self.0.inferred.get()
    }
    lazy_methods!();
}
module!(LazyLinear);

macro_rules! convolution {
    ($name:ident,$dimensions:expr,$transposed:expr) => {
        #[derive(Debug)]
        pub struct $name(LazyCore);
        impl $name {
            pub fn new(config: LazyConvConfig<$dimensions>, seed: u64) -> Result<Self> {
                Ok(Self(LazyCore::new(
                    Spec::Conv(config.config($transposed)?),
                    seed,
                )))
            }
            pub fn in_channels(&self) -> Option<usize> {
                self.0.inferred.get()
            }
            lazy_methods!();
        }
        module!($name);
    };
}
convolution!(LazyConv1d, 1, false);
convolution!(LazyConv2d, 2, false);
convolution!(LazyConv3d, 3, false);
convolution!(LazyConvTranspose1d, 1, true);
convolution!(LazyConvTranspose2d, 2, true);
convolution!(LazyConvTranspose3d, 3, true);

macro_rules! normalization {
    ($name:ident,$dimensions:expr,$config:ident,$variant:ident)=>{
        #[derive(Debug)]
        pub struct $name(LazyCore);
        impl $name {
            pub fn new(eps:f64)->Result<Self> {Self::with_config($config {eps,..Default::default()})}
            pub fn with_config(config:$config)->Result<Self> {
                norm_options(config.eps,normalization!(@momentum $variant,config))?;
                Ok(Self(LazyCore::new(Spec::$variant {dimensions:$dimensions,config},0)))
            }
            pub fn num_features(&self)->Option<usize> {self.0.inferred.get()}
            lazy_methods!();
        }
        module!($name);
    };
    (@momentum BatchNorm,$config:ident)=>{$config.momentum};
    (@momentum InstanceNorm,$config:ident)=>{Some($config.momentum)};
}
normalization!(LazyBatchNorm1d, 1, LazyBatchNormConfig, BatchNorm);
normalization!(LazyBatchNorm2d, 2, LazyBatchNormConfig, BatchNorm);
normalization!(LazyBatchNorm3d, 3, LazyBatchNormConfig, BatchNorm);
normalization!(LazyInstanceNorm1d, 1, LazyInstanceNormConfig, InstanceNorm);
normalization!(LazyInstanceNorm2d, 2, LazyInstanceNormConfig, InstanceNorm);
normalization!(LazyInstanceNorm3d, 3, LazyInstanceNormConfig, InstanceNorm);
