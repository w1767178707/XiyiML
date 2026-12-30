use super::*;
mod adam;
mod amp;
pub use adam::{AcceleratedAdam, HhAdamSnapshot};
pub(crate) use adam::{HhPlan, copy_hh_moments};
mod batch_norm;
mod bilinear;
pub(crate) mod configured_conv;
pub use bilinear::BilinearGrad;
mod cache;
mod mode;
mod sequence;
mod temporal_norm;
pub use cache::BoundInference;
pub use sequence::DynamicSequence;
mod channel_norm;
pub(crate) mod dropout;
mod dynamics_layer;
mod ema;
pub use ema::GpuEma;
mod optimizer;
pub use optimizer::{GpuOptimizer, GpuOptimizerConfig};
mod momentum;
pub use momentum::GpuMomentum;
pub(crate) mod resume;
pub use resume::GpuTrainingState;
mod graph;
pub use graph::{Accelerated16, GpuOttt, GpuOtttAdam, GraphGradients16, SpikeStream};
pub use graph::{SpikeCalibration, SpikeNetworkPlan, SpikeTrainer};
pub use graph::{SpikeStream16, SpikeTape16, SpikeTapeGradients16};
pub use graph::{SpikeTape, SpikeTapeGradients};
mod nonlinear;
mod rrelu;
pub use graph::{FusionReport, GraphDirection, GraphGradients};
pub use graph::{GpuLayerSample, GpuMemory, GpuMonitor, GpuRecord};
pub(crate) use graph::{LayerId, layer_id, program_for};
mod coding;
mod fptt;
pub(crate) mod rearrange;
mod registry;
pub(crate) use registry::flex::directional::SpikeDerivatives;
pub(crate) use registry::flex::double::{Dual64, Flex64};
pub use registry::flex::double::{SpikeDirection64, SpikeTape64, SpikeTapeGradients64};
mod snn_layers;
mod training;
pub use registry::{GpuOperator, GpuRegistry};
mod parallel;
pub use fptt::{GpuFptt, GraphFptt};
pub use parallel::{DataParallel, data_parallel};
use std::any::Any;
use xiyiml::{
    nn::{self, Module, StepMode},
    no_grad,
    snn::SpikingLayer,
};

/// Accelerate an existing XiyiML module. Unsupported layers produce a named error.
pub trait Accelerate: Module + Sized + 'static {
    fn on(&self, device: Device<'_>) -> Result<ModelRunner<'_>> {
        device.bind(self)
    }

    fn accelerate(&self, gpu: &Gpu) -> Result<Accelerated<'_>> {
        gpu.accelerate(self)
    }
}
impl<M: Module + 'static> Accelerate for M {}

/// A snapshot of model weights. Use sync_to_cpu after training, before saving.
#[derive(Debug)]
pub struct Accelerated<'a> {
    cache: cache::Cache,
    mode_override: Option<bool>,
    gpu: Gpu,
    source: &'a dyn Module,
    plan: Plan<'a>,
    fallback: Vec<String>,
    params: Vec<Vec<Tensor>>,
}

#[derive(Debug)]
enum Plan<'a> {
    Mlp {
        layers: Vec<&'a nn::Linear>,
        model: GpuMlp,
    },
    Chain(Vec<Kernel<'a>>),
    Graph(Vec<Kernel<'a>>, graph::Routing),
}

#[derive(Debug, Clone)]
enum Kernel<'a> {
    // A direct parameter handle in a decomposed custom layer. No input edge.
    Parameter { value: GpuTensor, snapshot: bool },
    Embedding(Box<GpuEmbedding>),
    Linear(GpuTensor, Option<GpuTensor>, bool),
    Bilinear(GpuTensor, Option<GpuTensor>),
    Conv(Box<configured_conv::Convolution>, bool),
    Pool([usize; 2], [usize; 2], [usize; 2], Option<bool>),
    Adaptive([usize; 2], bool),
    PoolNd(Box<pooling::PoolOp<'a>>),
    Act(Activation),
    Glu(isize),
    Resample(nn::Upsample),
    Softmin(isize),
    LocalNorm(nn::LocalResponseNorm),
    PRelu(GpuTensor),
    RRelu(Box<rrelu::RRelu<'a>>),
    Dropout(Box<dropout::Dropout<'a>>),
    Norm(Vec<usize>, Option<GpuTensor>, Option<GpuTensor>, f32, bool),
    ChannelNorm(Box<channel_norm::ChannelNorm>),
    BatchNorm(Box<batch_norm::BatchNorm>),
    TemporalNorm(Box<temporal_norm::TemporalNorm>),
    Softmax(isize, bool),
    Softmax2d,
    Flatten(usize),
    Rearrange(Box<rearrange::Rearrange>),
    Spikes(Box<GpuNeuron>, StepMode, bool),
    Srm(Box<GpuSrm>, StepMode, bool),
    Temporal(Box<GpuTemporal>),
    Standardized(Box<snn_layers::Standardized>),
    Coding(Box<coding::Coding<'a>>),
    TimeGate(Box<snn_layers::TimeGate>),
    Recurrent(Box<recurrent::Layer<'a>>),
    Mamba3(Box<mamba::Layer>),
    Dynamics(Box<dynamics_layer::Layer>, StepMode, bool),
    Cable(Box<dynamics_layer::Cable>, StepMode, bool),
    Registered(Box<registry::Registered>),
    Cpu(&'a dyn Module),
    Identity,
}

pub(crate) struct Leaf<'a> {
    name: String,
    pub(crate) module: &'a dyn Module,
    pub(crate) any: &'a dyn Any,
}

pub(crate) fn leaves<'a>(
    module: &'a dyn Module,
    any: &'a dyn Any,
    path: &str,
    out: &mut Vec<Leaf<'a>>,
) {
    if !any.is::<nn::Sequential>() {
        out.push(Leaf {
            name: if path.is_empty() { "<root>" } else { path }.to_owned(),
            module,
            any,
        });
        return;
    }
    let mut pending = vec![Leaf {
        name: path.to_owned(),
        module,
        any,
    }];
    while let Some(leaf) = pending.pop() {
        if let Some(seq) = leaf.any.downcast_ref::<nn::Sequential>() {
            let begin = pending.len();
            for (i, (key, child)) in seq.iter_named().enumerate() {
                let name = if leaf.name.is_empty() {
                    key.to_owned()
                } else {
                    format!("{}.{key}", leaf.name)
                };
                pending.push(Leaf {
                    name,
                    module: child,
                    any: seq.get_any(i).unwrap(),
                });
            }
            pending[begin..].reverse();
        } else {
            out.push(leaf);
        }
    }
}

fn mlp_layers<'a>(layers: &[Leaf<'a>]) -> Option<Vec<&'a nn::Linear>> {
    let mut linear = Vec::new();
    let mut need_activation = false;
    for layer in layers {
        if layer.any.is::<nn::Identity>() {
            continue;
        }
        if need_activation {
            if !layer.any.is::<nn::Relu>() {
                return None;
            }
            need_activation = false;
        } else if let Some(l) = layer.any.downcast_ref::<nn::LinearRelu>() {
            linear.push(&l.linear);
        } else {
            linear.push(layer.any.downcast_ref::<nn::Linear>()?);
            need_activation = true;
        }
    }
    need_activation.then_some(linear)
}

impl Gpu {
    // These stochastic layers advance one SplitMix64 stream on the device.
    // Preserve the host's cached normal sample when copying the counter back.
    pub(super) fn rng_stream(&self, source: &dyn Module) -> Result<Buffer> {
        let states = source.rng_states();
        let (_, rng) = states
            .first()
            .ok_or_else(|| invalid("missing layer RNG state"))?;
        let seed = rng.state;
        Ok(self.init(
            &[seed as u32, (seed >> 32) as u32],
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        ))
    }

    pub(super) fn sync_rng_stream(&self, source: &dyn Module, stream: &Buffer) -> Result<()> {
        let mut states = source.rng_states();
        let (_, rng) = states
            .first_mut()
            .ok_or_else(|| invalid("missing layer RNG state"))?;
        rng.state = self.readback(
            8,
            |enc, buf| enc.copy_buffer_to_buffer(stream, 0, buf, 0, 8),
            |bytes| Ok(u64::from_le_bytes(bytes.try_into().map_err(backend)?)),
        )?;
        source.load_rng_states(&states)
    }

    /// Compile supported modules without any implicit host fallback.
    pub fn accelerate<'a, M: Module + 'static>(&self, model: &'a M) -> Result<Accelerated<'a>> {
        self.compile_model(model, false)
    }

    /// Explicit mixed inference. Inspect cpu_layers() to see the fallback paths.
    pub fn hybrid<'a, M: Module + 'static>(&self, model: &'a M) -> Result<Accelerated<'a>> {
        self.compile_model(model, true)
    }

    fn compile_model<'a, M: Module + 'static>(
        &self,
        model: &'a M,
        hybrid: bool,
    ) -> Result<Accelerated<'a>> {
        let source: &dyn Module = model;
        model.validate_initialized()?;
        let mut list = Vec::new();
        leaves(model, model, "", &mut list);
        let mut fallback = Vec::new();
        let mut chain = Vec::new();
        let mut params = Vec::new();
        if let Some(layers) = mlp_layers(&list) {
            let model = GpuMlp::from_cpu(self, &layers)?;
            return Ok(Accelerated {
                cache: Default::default(),
                mode_override: None,
                gpu: self.clone(),
                source,
                plan: Plan::Mlp { layers, model },
                fallback,
                params,
            });
        }
        let programs = list
            .iter()
            .map(graph::program_f32)
            .collect::<Result<Vec<_>>>()?;
        if programs.iter().any(Option::is_some) {
            return graph::compile(self, source, list, programs, hybrid, None);
        }
        for leaf in list {
            let name = format!("{} ({})", leaf.name, leaf.module.module_type_name());
            let op = match self.lower(leaf.any) {
                Ok(Some(op)) => op,
                Ok(None) if hybrid => {
                    fallback.push(name);
                    Kernel::Cpu(leaf.module)
                }
                Ok(None) => {
                    return Err(invalid(format!(
                        "unsupported GPU layer {name}. Use Gpu::hybrid for explicit CPU fallback"
                    )));
                }
                Err(e) => return Err(invalid(format!("GPU layer {name}: {e}"))),
            };
            if matches!(op, Kernel::Identity) {
                continue;
            }
            if matches!(op, Kernel::Act(Activation::Relu))
                && let Some(Kernel::Linear(_, _, flag) | Kernel::Conv(_, flag)) = chain.last_mut()
            {
                *flag = true;
                continue;
            }
            params.push(leaf.module.parameters());
            chain.push(op);
        }
        Ok(Accelerated {
            cache: Default::default(),
            mode_override: None,
            gpu: self.clone(),
            source,
            plan: Plan::Chain(chain),
            fallback,
            params,
        })
    }

    fn lower_initialized(&self, any: &dyn Any) -> Result<Option<Kernel<'static>>> {
        Ok(if let Some(l) = any.downcast_ref::<nn::Linear>() {
            Some(self.affine_layer(l, false)?)
        } else if let Some(op) = configured_conv::Convolution::lower(self, any)? {
            Some(Kernel::Conv(Box::new(op), false))
        } else if let Some(op) = channel_norm::ChannelNorm::lower(self, any)? {
            Some(Kernel::ChannelNorm(Box::new(op)))
        } else {
            batch_norm::BatchNorm::lower(self, any)?.map(|op| Kernel::BatchNorm(Box::new(op)))
        })
    }

    fn lower<'a>(&self, any: &'a dyn Any) -> Result<Option<Kernel<'a>>> {
        if let Some(layer) = registry::flex::lower(self, any)? {
            return Ok(Some(Kernel::Registered(Box::new(layer))));
        }
        macro_rules! lazy {
            ($($kind:ident),+) => {$(if let Some(l) = any.downcast_ref::<nn::$kind>() {
                return l.with_materialized(|layer| self.lower_initialized(layer));
            })+};
        }
        lazy!(
            LazyLinear,
            LazyConv1d,
            LazyConv2d,
            LazyConv3d,
            LazyConvTranspose1d,
            LazyConvTranspose2d,
            LazyConvTranspose3d,
            LazyBatchNorm1d,
            LazyBatchNorm2d,
            LazyBatchNorm3d,
            LazyInstanceNorm1d,
            LazyInstanceNorm2d,
            LazyInstanceNorm3d
        );
        macro_rules! activation {
            ($($kind:ident),+) => {$(if any.is::<nn::$kind>() {return Ok(Some(Kernel::Act(Activation::$kind)));})+};
        }
        activation!(
            Relu,
            Sigmoid,
            Tanh,
            Silu,
            Gelu,
            GeluTanh,
            Relu6,
            Selu,
            Mish,
            Hardsigmoid,
            Hardswish,
            LogSigmoid,
            Softsign,
            Tanhshrink
        );
        let stage = if any.is::<nn::Identity>() {
            Kernel::Identity
        } else if let Some(l) = any.downcast_ref::<nn::Upsample>() {
            Kernel::Resample(l.clone())
        } else if let Some(l) = any.downcast_ref::<nn::UpsamplingNearest2d>() {
            Kernel::Resample(nn::Upsample {
                output_size: l.output_size.to_vec(),
                mode: nn::InterpolationMode::Nearest,
                align_corners: false,
            })
        } else if let Some(l) = any.downcast_ref::<nn::UpsamplingBilinear2d>() {
            Kernel::Resample(nn::Upsample {
                output_size: l.output_size.to_vec(),
                mode: nn::InterpolationMode::Bilinear,
                align_corners: true,
            })
        } else if let Some(l) = any.downcast_ref::<nn::Glu>() {
            Kernel::Glu(l.axis)
        } else if let Some(l) = any.downcast_ref::<nn::Softmin>() {
            Kernel::Softmin(l.dim)
        } else if let Some(l) = any.downcast_ref::<nn::LocalResponseNorm>() {
            Kernel::LocalNorm(*l)
        } else if let Some(l) = any.downcast_ref::<nn::PRelu>() {
            if l.weight.shape() != [l.channels()] {
                return Err(invalid("PReLU parameter shape changed"));
            }
            Kernel::PRelu(self.upload(&l.weight)?)
        } else if let Some(l) = any.downcast_ref::<nn::RRelu>() {
            Kernel::RRelu(Box::new(rrelu::RRelu::new(self, l)?))
        } else if let Some(d) = dropout::Dropout::lower(self, any)? {
            Kernel::Dropout(Box::new(d))
        } else if let Some(l) = any.downcast_ref::<nn::Embedding>() {
            Kernel::Embedding(Box::new(GpuEmbedding::from_cpu(self, l)?))
        } else if let Some(l) = any.downcast_ref::<nn::EmbeddingBag>() {
            Kernel::Embedding(Box::new(GpuEmbedding::from_bag(self, l)?))
        } else if let Some(op) = self.lower_initialized(any)? {
            op
        } else if let Some(l) = any.downcast_ref::<nn::Bilinear>() {
            Kernel::Bilinear(
                self.upload(&l.weight)?,
                l.bias.as_ref().map(|b| self.upload(b)).transpose()?,
            )
        } else if let Some(l) = any.downcast_ref::<nn::LinearRelu>() {
            self.affine_layer(&l.linear, true)?
        } else if let Some(l) = any.downcast_ref::<nn::MaxPool2d>() {
            let (k, s, p) = l.pool_config();
            Kernel::Pool(k, s, p, None)
        } else if let Some(l) = any.downcast_ref::<nn::AvgPool2d>() {
            let (k, s, p, count) = l.pool_config();
            Kernel::Pool(k, s, p, Some(count))
        } else if let Some(l) = any.downcast_ref::<nn::AdaptiveAvgPool2d>() {
            Kernel::Adaptive(l.output_size().try_into().unwrap(), false)
        } else if let Some(l) = any.downcast_ref::<nn::AdaptiveMaxPool2d>() {
            Kernel::Adaptive(l.output_size().try_into().unwrap(), true)
        } else if let Some(op) = pooling::PoolOp::lower(self, any)? {
            Kernel::PoolNd(Box::new(op))
        } else if let Some(op) = temporal_norm::TemporalNorm::lower(self, any)? {
            Kernel::TemporalNorm(Box::new(op))
        } else if let Some(l) = any.downcast_ref::<nn::LayerNorm>() {
            let weight = l.has_affine().then(|| self.upload(&l.weight)).transpose()?;
            let bias = l.has_bias().then(|| self.upload(&l.bias)).transpose()?;
            Kernel::Norm(
                l.normalized_shape().into(),
                weight,
                bias,
                l.eps() as f32,
                false,
            )
        } else if let Some(l) = any.downcast_ref::<nn::RmsNorm>() {
            Kernel::Norm(
                l.normalized_shape().into(),
                Some(self.upload(&l.weight)?),
                None,
                l.eps() as f32,
                true,
            )
        } else if any.is::<nn::Softmax2d>() {
            Kernel::Softmax2d
        } else if let Some(l) = any.downcast_ref::<nn::Softmax>() {
            Kernel::Softmax(
                l.axis()
                    .try_into()
                    .map_err(|_| invalid("invalid softmax dimension"))?,
                false,
            )
        } else if let Some(l) = any.downcast_ref::<nn::LogSoftmax>() {
            Kernel::Softmax(l.axis, true)
        } else if let Some(l) = any.downcast_ref::<nn::Flatten>() {
            Kernel::Flatten(l.start_dim())
        } else if let Some(plan) = any.downcast_ref::<nn::MaxUnpoolPlan>() {
            Kernel::Rearrange(Box::new(rearrange::Rearrange::Unpool(
                crate::vision_ops::GpuMaxUnpool::new(self, plan)?,
            )))
        } else if let Some(op) = rearrange::Rearrange::layer(any) {
            Kernel::Rearrange(Box::new(op))
        } else if let Some(l) = any.downcast_ref::<nn::Hardtanh>() {
            Kernel::Act(Activation::Hardtanh {
                min: l.min as f32,
                max: l.max as f32,
            })
        } else if let Some(l) = any.downcast_ref::<nn::LeakyRelu>() {
            Kernel::Act(Activation::LeakyRelu(l.negative_slope as f32))
        } else if let Some(l) = any.downcast_ref::<nn::Elu>() {
            Kernel::Act(Activation::Elu(l.alpha as f32))
        } else if let Some(l) = any.downcast_ref::<nn::Celu>() {
            Kernel::Act(Activation::Celu(l.alpha as f32))
        } else if let Some(l) = any.downcast_ref::<nn::Threshold>() {
            Kernel::Act(Activation::Threshold {
                threshold: l.threshold as f32,
                value: l.value as f32,
            })
        } else if let Some(l) = any.downcast_ref::<nn::Hardshrink>() {
            Kernel::Act(Activation::Hardshrink(l.lambda as f32))
        } else if let Some(l) = any.downcast_ref::<nn::Softshrink>() {
            Kernel::Act(Activation::Softshrink(l.lambda as f32))
        } else if let Some(l) = any.downcast_ref::<nn::Softplus>() {
            Kernel::Act(Activation::Softplus {
                beta: l.beta as f32,
                threshold: l.threshold as f32,
            })
        } else if let Some((cell, mode, rate)) = dynamics_layer::Cable::import(self, any)? {
            Kernel::Cable(Box::new(cell), mode, rate)
        } else if let Some((cell, mode, rate)) = dynamics_layer::Layer::import(self, any)? {
            Kernel::Dynamics(Box::new(cell), mode, rate)
        } else if let Some(layer) = any.downcast_ref::<nn::Mamba3>() {
            Kernel::Mamba3(Box::new(mamba::Layer::new(GpuMamba3::from_cpu(
                self, layer,
            )?)))
        } else if let Some(layer) = GpuRecurrent::layer(self, any)? {
            Kernel::Recurrent(Box::new(layer))
        } else if let Some(layer) = GpuTemporal::layer(self, any)? {
            Kernel::Temporal(Box::new(layer))
        } else if let Some(layer) = coding::Coding::lower(self, any)? {
            Kernel::Coding(Box::new(layer))
        } else if let Some(layer) = snn_layers::Standardized::lower(self, any)? {
            Kernel::Standardized(Box::new(layer))
        } else if let Some(layer) = any.downcast_ref::<xiyiml::snn::layer::TemporalWiseAttention>()
        {
            Kernel::TimeGate(Box::new(snn_layers::TimeGate::new(self, layer)?))
        } else if let Some(l) = any.downcast_ref::<SpikingLayer<xiyiml::snn::Srm>>() {
            let mode = l.step_mode().unwrap_or(StepMode::BatchFirst);
            Kernel::Srm(
                Box::new(GpuSrm::from_cpu(self, l.cell())?),
                mode,
                l.is_rate(),
            )
        } else if let Some(l) = any.downcast_ref::<SpikingLayer>() {
            let mode = l.step_mode().unwrap_or(StepMode::BatchFirst);
            Kernel::Spikes(
                Box::new(GpuNeuron::from_cpu(self, l.cell())?),
                mode,
                l.is_rate(),
            )
        } else {
            return Ok(None);
        };
        Ok(Some(stage))
    }

    fn affine_layer(&self, l: &nn::Linear, relu: bool) -> Result<Kernel<'static>> {
        Ok(Kernel::Linear(
            self.upload(&l.weight)?,
            l.bias.as_ref().map(|b| self.upload(b)).transpose()?,
            relu,
        ))
    }
}

impl GpuTensor {
    /// Apply a linear layer to the last axis, preserving all leading axes.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        self.linear_impl(weight, bias, false)
    }

    pub fn linear_relu(&self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        self.linear_impl(weight, bias, true)
    }

    fn linear_impl(&self, weight: &Self, bias: Option<&Self>, relu: bool) -> Result<Self> {
        let gpu = &self.gpu;
        gpu.check(weight)?;
        if let Some(b) = bias {
            gpu.check(b)?;
        }
        let [out, width] = weight.matrix()?;
        if self.shape.last() != Some(&width) || bias.is_some_and(|b| b.shape() != [out]) {
            return Err(Error::InvalidShape(
                "linear input or bias width mismatch".into(),
            ));
        }
        self.last_axis(|matrix| {
            let result = gpu.allocate(&[matrix.shape[0], out])?;
            let op = gpu.product(matrix, weight, &result, Product::Linear(bias, relu))?;
            gpu.record(|enc| {
                op.encode(enc);
                Ok(result)
            })
        })
    }

    fn last_axis(&self, f: impl FnOnce(&Self) -> Result<Self>) -> Result<Self> {
        let Some((&last, prefix)) = self.shape.split_last() else {
            return Err(Error::InvalidShape(
                "linear input must have a feature axis".into(),
            ));
        };
        if self.shape.len() == 2 {
            return f(self);
        }
        let y = f(&self.reshape(&[self.numel() / last, last])?)?;
        let mut shape = prefix.to_vec();
        shape.push(y.shape[1]);
        y.reshape(&shape)
    }
}

impl Kernel<'_> {
    fn replayable_inference(&self) -> bool {
        match self {
            // Both draws advance the stream in device commands, including
            // on replay. Capturing slopes belongs to a single gradient pass.
            Self::RRelu(layer) => !layer.capture,
            // Running statistics and the batch counter are updated by the
            // recorded dispatches, just like a normal training-mode forward.
            Self::Dropout(_) | Self::BatchNorm(_) | Self::Coding(_) => true,
            Self::PoolNd(op) => op.fractional_stream().is_none(),
            Self::Parameter { .. }
            | Self::Linear(..)
            | Self::Bilinear(..)
            | Self::Conv(..)
            | Self::Pool(..)
            | Self::Adaptive(..)
            | Self::Act(_)
            | Self::Glu(_)
            | Self::Resample(_)
            | Self::Softmin(_)
            | Self::LocalNorm(_)
            | Self::PRelu(_)
            | Self::Norm(..)
            | Self::ChannelNorm(_)
            | Self::Softmax(..)
            | Self::Softmax2d
            | Self::Flatten(_)
            | Self::Rearrange(_)
            | Self::Identity => true,
            _ => false,
        }
    }

    fn run(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let gpu = &x.gpu;
        match self {
            Self::Parameter { value, snapshot } => {
                if !snapshot {
                    return Ok(value.clone());
                }
                // Outputs can be aliases of parameter handles. Keep a snapshot
                // valid if the user holds it across an optimizer update.
                let snapshot = gpu.allocate(value.shape())?;
                gpu.record(|enc| {
                    snapshot.copy_from(enc, &value.buffer);
                    Ok(snapshot)
                })
            }
            Self::Registered(op) => op.forward(x),
            Self::Embedding(table) => table.forward(x),
            Self::Dropout(d) => d.run(x, false),
            Self::Linear(w, b, relu) => x.linear_impl(w, b.as_ref(), *relu),
            Self::Bilinear(w, b) => x.bilinear(x, w, b.as_ref()),
            Self::Conv(c, relu) => c.forward(x, *relu),
            Self::Pool(k, s, p, None) => gpu.max_pool2d(x, *k, *s, *p),
            Self::Pool(k, s, p, Some(count)) => gpu.avg_pool2d(x, *k, *s, *p, *count),
            Self::Adaptive(size, true) => gpu.adaptive_max_pool2d(x, *size),
            Self::Adaptive(size, false) => gpu.adaptive_avg_pool2d(x, *size),
            Self::PoolNd(op) => op.run(gpu, x, None),
            Self::ChannelNorm(layer) => layer.forward(x),
            Self::BatchNorm(layer) => layer.forward(x),
            Self::TemporalNorm(layer) => layer.forward(x),
            Self::Act(act) => x.activate(*act),
            Self::Glu(axis) => x.glu(*axis),
            Self::Resample(l) => x.interpolate(&l.output_size, l.mode, l.align_corners),
            Self::Softmin(axis) => x.softmin(*axis),
            Self::LocalNorm(layer) => x.local_response_norm(layer),
            Self::PRelu(weight) => x.prelu(weight),
            Self::RRelu(layer) => layer.forward(x),
            Self::Norm(shape, w, b, eps, false) => {
                x.layer_norm(shape, w.as_ref(), b.as_ref(), *eps)
            }
            Self::Norm(shape, w, _, eps, true) => x.rms_norm(shape, w.as_ref(), *eps),
            Self::Softmax2d => match x.shape.len() {
                3 => x.softmax(0),
                4 => x.softmax(1),
                _ => Err(invalid("Softmax2d requires CHW or NCHW")),
            },
            Self::Softmax(axis, log) => {
                let axis = if *axis < 0 {
                    (*axis + x.shape.len() as isize) as usize
                } else {
                    *axis as usize
                };
                if *log {
                    x.log_softmax(axis)
                } else {
                    x.softmax(axis)
                }
            }
            Self::Flatten(d) => x.flatten(*d),
            Self::Rearrange(op) => op.forward(x),
            Self::Dynamics(cell, mode, rate) => cell.forward(x, *mode, *rate),
            Self::Cable(cell, mode, rate) => cell.forward(x, *mode, *rate),
            Self::Temporal(layer) => layer.forward(x),
            Self::Standardized(layer) => layer.forward(x),
            Self::Coding(layer) => layer.forward(x),
            Self::TimeGate(layer) => layer.forward(x),
            Self::Recurrent(layer) => layer.forward(x),
            Self::Mamba3(layer) => layer.forward(x),
            Self::Srm(cell, mode, rate) => {
                let seq = x.spike_layout(*mode, true)?;
                if *rate {
                    return Ok(cell.spike_rate(&seq, None)?.0);
                }
                cell.multi_step_with_state(&seq, None)?
                    .0
                    .spike_layout(*mode, false)
            }
            Self::Spikes(cell, mode, rate) => cell.layer_forward(x, *mode, *rate),
            Self::Cpu(_) | Self::Identity => unreachable!("host stage in device segment"),
        }
    }
}

impl Accelerated<'_> {
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Synchronize the trained snapshot to its original model and use XiyiML's weight writer.
    pub fn save_weights(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        self.sync_to_cpu()?;
        xiyiml::checkpoint::save_model(path, self.source)
    }

    /// CPU fallback registration paths and concrete module types, in execution order.
    pub fn cpu_layers(&self) -> &[String] {
        &self.fallback
    }

    pub fn forward(&self, input: &GpuTensor) -> Result<GpuTensor> {
        self.gpu.check(input)?;
        match &self.plan {
            Plan::Mlp { model, .. } => input.last_axis(|x| model.forward(x)),
            Plan::Graph(ops, routing) if !self.fallback.is_empty() => {
                match routing.mixed(ops, &self.gpu, graph::Mixed::Device(input.clone()))? {
                    graph::Mixed::Device(y) => Ok(y),
                    graph::Mixed::Host(y) => self.gpu.upload(&y),
                }
            }
            Plan::Graph(ops, routing) => self.cached_forward(ops, Some(routing), input),
            Plan::Chain(ops) if self.fallback.is_empty() => self.cached_forward(ops, None, input),
            Plan::Chain(ops) => {
                let mut x = input.clone();
                let mut remaining = ops.as_slice();
                while !remaining.is_empty() {
                    let n = remaining
                        .iter()
                        .take_while(|op| !matches!(op, Kernel::Cpu(_)))
                        .count();
                    if n > 0 {
                        x = self
                            .gpu
                            .segment(|| remaining[..n].iter().try_fold(x, |x, k| k.run(&x)))?;
                        remaining = &remaining[n..];
                    } else {
                        let mut host = x.to_cpu()?;
                        while let Some((Kernel::Cpu(m), tail)) = remaining.split_first() {
                            host = no_grad(|| m.forward(&host))?;
                            remaining = tail;
                        }
                        x = self.gpu.upload(&host)?;
                    }
                }
                Ok(x)
            }
        }
    }

    pub(crate) fn upload_input(&self, input: &Tensor) -> Result<GpuTensor> {
        match &self.plan {
            Plan::Chain(ops) | Plan::Graph(ops, _)
                if ops.iter().any(|k| matches!(k, Kernel::Embedding(_))) =>
            {
                self.gpu.tokens(input)
            }
            _ => self.gpu.upload(input),
        }
    }

    pub fn predict(&self, input: &Tensor) -> Result<Tensor> {
        self.host_predict(input, None)
    }

    /// Submit one host prediction and return a private snapshot ticket.
    /// Submit independent requests before waiting to overlap GPU work with
    /// the caller. For repeated equal-shaped inputs see [Self::predict_many].
    /// Requires a device-only model. The input may be overwritten on return.
    pub fn predict_async(&self, input: &Tensor) -> Result<GpuReadback> {
        if !self.fallback.is_empty() {
            return Err(invalid(
                "asynchronous inference requires device kernels for every layer",
            ));
        }
        if self.can_cache_host(input) {
            return self
                .cache
                .host
                .predict_async(&self.gpu, input, |x| self.bound_forward(x));
        }
        let x = self.upload_input(input)?;
        self.gpu.compute_host_async(|| self.readback_forward(&x))
    }

    /// Evaluate equal-shaped requests independently and stack their outputs.
    /// Token batches retain their own ID bounds and integer metadata.
    pub fn predict_many(&self, batches: &[Tensor]) -> Result<Tensor> {
        let first = batches
            .first()
            .ok_or_else(|| invalid("expected at least one batch"))?;
        let shape = first.shape_ref();
        if batches[1..]
            .iter()
            .any(|x| x.shape_ref() != shape || x.dtype() != first.dtype())
        {
            return Err(invalid("expected batches of matching shape and dtype"));
        }
        self.host_predict(first, Some(batches))
    }

    // Token validation and custom kernels can depend on request values.
    // Only reuse programs whose host actions are independent of those values.
    fn can_cache_host(&self, input: &Tensor) -> bool {
        self.fallback.is_empty()
            && match &self.plan {
                Plan::Mlp { .. } => input.ndim() == 2,
                Plan::Chain(ops) => ops.iter().all(Kernel::replayable_inference),
                Plan::Graph(ops, routing) => {
                    routing.replayable_inference() && ops.iter().all(Kernel::replayable_inference)
                }
            }
    }

    fn host_predict(&self, input: &Tensor, batches: Option<&[Tensor]>) -> Result<Tensor> {
        if batches.is_some() && !self.fallback.is_empty() {
            return Err(invalid(
                "grouped inference requires device kernels for every layer",
            ));
        }
        if self.can_cache_host(input) {
            let single_layer = matches!(
                &self.plan,
                Plan::Chain(ops) | Plan::Graph(ops, _) if ops.len() == 1
            );
            return self
                .cache
                .host
                .predict_group(&self.gpu, input, batches, single_layer, |x| {
                    self.bound_forward(x)
                });
        }
        if let Plan::Graph(ops, routing) = &self.plan
            && !self.fallback.is_empty()
        {
            return match routing.mixed(ops, &self.gpu, graph::Mixed::Host(input.clone()))? {
                graph::Mixed::Host(y) => Ok(y),
                graph::Mixed::Device(y) => y.to_cpu(),
            };
        }
        if let Plan::Chain(ops) = &self.plan
            && !self.fallback.is_empty()
        {
            let mut host = input.clone();
            let mut rest = ops.as_slice();
            while !rest.is_empty() {
                if let Kernel::Cpu(module) = &rest[0] {
                    host = no_grad(|| module.forward(&host))?;
                    rest = &rest[1..];
                } else {
                    let n = rest
                        .iter()
                        .take_while(|l| !matches!(l, Kernel::Cpu(_)))
                        .count();
                    let x = if matches!(rest[0], Kernel::Embedding(_)) {
                        self.gpu.tokens(&host)?
                    } else {
                        self.gpu.upload(&host)?
                    };
                    host = self
                        .gpu
                        .compute_host(|| rest[..n].iter().try_fold(x, |x, k| k.run(&x)))?;
                    rest = &rest[n..];
                }
            }
            return Ok(host);
        }
        // Token bounds and user kernels can depend on values or host state.
        let route = match &self.plan {
            Plan::Chain(ops) => Some((ops, None)),
            Plan::Graph(ops, routing) => Some((ops, Some(routing))),
            _ => None,
        };
        if let Some(batches) = batches
            && let Some((ops, routing)) = route
            && ops.iter().any(|k| matches!(k, Kernel::Embedding(_)))
        {
            // A writable F32 slot loses the checked token metadata. Record
            // each request with its own IDs and discard the entire capture
            // if any later request fails validation.
            let outputs = self.gpu.compute_host_multi(|| {
                batches
                    .iter()
                    .map(|batch| self.device_forward(ops, routing, &self.gpu.tokens(batch)?))
                    .collect()
            })?;
            return Tensor::stack(&outputs, 0);
        }
        if let Some(batches) = batches {
            return self.bind_host_slot(input)?.predict_many(batches);
        }
        let x = self.upload_input(input)?;
        self.gpu.compute_host(|| self.readback_forward(&x))
    }

    /// Classify an already resident batch. Only one u32 per sample crosses to the host.
    pub fn classify(&self, input: &GpuTensor) -> Result<Vec<usize>> {
        if !self.fallback.is_empty() {
            let y = self.forward(input)?;
            if y.shape.len() != 2 {
                return Err(Error::InvalidShape(
                    "classification needs [batch, classes]".into(),
                ));
            }
            return y.argmax(1);
        }
        self.gpu
            .indices(|| self.readback_forward(input), None, false)
    }

    /// Classify a host batch, reading back one index per row. Repeated F32
    /// batches of the same shape reuse the recorded forward and argmax.
    pub fn predict_classes(&self, input: &Tensor) -> Result<Vec<usize>> {
        if !self.fallback.is_empty() {
            let x = self.predict(input)?;
            if x.ndim() != 2 {
                return Err(Error::InvalidShape(
                    "classification needs [batch, classes]".into(),
                ));
            }
            return x.argmax(1);
        }
        if input.dtype() == xiyiml::DType::F32 && self.can_cache_host(input) {
            return self.cache.labels.predict_classes(&self.gpu, input, |x| {
                self.gpu.index_output(&self.bound_forward(x)?, None, false)
            });
        }
        self.classify(&self.upload_input(input)?)
    }
    pub fn mlp_mut(&mut self) -> Result<&mut GpuMlp> {
        match &mut self.plan {
            Plan::Mlp { model, layers } => {
                // The caller can replace the entire MLP, including all
                // buffers referenced by previously recorded predictions.
                self.cache = cache::Cache::default();
                model.sync_flags(layers);
                Ok(model)
            }
            _ => Err(invalid(
                "the specialized MLP interface requires a Linear/ReLU stack ending in Linear",
            )),
        }
    }
}
