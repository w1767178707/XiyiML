//! Composable neural network layers with shared parameters and explicit training mode.
//!
//! Artificial neural network (ANN) layers include [`Linear`], [`Conv2d`], [`Lstm`], and [`TransformerEncoder`].
mod activations;
mod adaptive_softmax;
mod attention;
pub use activations::{Celu, Hardshrink, Softmax2d, Softshrink, Threshold, Unflatten};
mod configured_conv;
mod containers;
pub mod control_flow;
mod conv;
mod criterion;
mod distributed;
pub use distributed::{DistributedDataParallel, ShardedOptimizer};
pub mod detection;
pub(crate) mod dynamic_quantization;
mod embedding_bag;
mod extra;
mod flex;
pub use flex::{BlockMask, ScoreMod, ScoreTile, flex_attention};
mod flow;
mod fractional;
pub use flow::{FlowExpr, FlowMethod, ScalarFlow};
mod graph;
pub use graph::exchange::{
    GraphArchive, SequenceArchive, SequenceBackend, SequenceBlock, SequenceChild, SequenceResult,
};
pub use graph::{ForwardGraph, GraphFunction, GraphOp, GraphValue, RegressionLoss};
pub mod functional;
mod functional_layers;
mod fusion;
mod gru_gates;
mod higher;
mod image;
pub mod init;
mod layers;
mod lazy;
mod linear_cross_entropy;
pub mod mamba3;
pub use mamba3::{Mamba3, Mamba3Config, Mamba3State};
mod module_tools;
mod roi_align;
mod traversal;
pub use traversal::{ModuleInfo, get_submodule, module_summary, named_modules};
mod norm;
mod packed;
mod parallel;
mod process_group;
pub use norm::SyncBatchNorm;
pub use parallel::DataParallel;
pub use process_group::CpuProcessGroup;
pub(crate) use process_group::{CollectiveRun, agree, agree_with_flag};
mod padding;
pub use padding::*;
mod parameters;
pub mod parametrize;
mod recurrent;
mod regularization;
mod research_layers;
mod sampling;
mod sequence;
mod sequence_fusion;
mod spatial;
mod transformer;

pub use adaptive_softmax::{
    AdaptiveLogSoftmaxConfig, AdaptiveLogSoftmaxOutput, AdaptiveLogSoftmaxWithLoss,
};
pub use attention::{
    AttentionOptions, SdpaBackend, VarlenAttentionOptions, scaled_dot_product_attention,
    scaled_dot_product_attention_with_options, sdpa_backend, varlen_attn, varlen_attn_out,
    varlen_attn_with_lse, with_sdpa_backend,
};
pub use configured_conv::{
    ConfiguredConv, ConfiguredConv1d, ConfiguredConv2d, ConfiguredConv3d, ConfiguredConvOptions,
    ConvPadding, ConvPaddingMode,
};
pub use containers::{ModuleDict, ModuleList};
pub use conv::{AvgPool2d, Conv2d, Conv2dConfig, MaxPool2d};
pub use criterion::{
    BceLoss, BceWithLogitsLoss, CosineEmbeddingLoss, Criterion, CrossEntropyLoss, CtcLoss,
    GaussianNllLoss, HingeEmbeddingLoss, HuberLoss, KlDivLoss, L1Loss, MarginRankingLoss, MseLoss,
    MultiLabelMarginLoss, MultiLabelSoftMarginLoss, MultiMarginLoss, NllLoss, PoissonNllLoss,
    SmoothL1Loss, SoftMarginLoss, TripletMarginLoss, TripletMarginWithDistanceLoss,
};
pub use embedding_bag::{EmbeddingBag, EmbeddingBagMode};
pub use extra::*;
pub use fractional::{
    ChannelShuffle, FractionalMaxPool2d, FractionalMaxPool3d, FractionalPoolOutput,
};
pub use fusion::{fuse_conv_bn_eval, fuse_linear_bn_eval};
pub use image::*;
pub use layers::{
    Dropout, Embedding, Flatten, Gelu, GeluTanh, Linear, LinearRelu, Relu, Sigmoid, Silu, Softmax,
    Tanh,
};
pub use lazy::{
    LazyBatchNorm1d, LazyBatchNorm2d, LazyBatchNorm3d, LazyBatchNormConfig, LazyConv1d, LazyConv2d,
    LazyConv3d, LazyConvConfig, LazyConvTranspose1d, LazyConvTranspose2d, LazyConvTranspose3d,
    LazyInstanceNorm1d, LazyInstanceNorm2d, LazyInstanceNorm3d, LazyInstanceNormConfig, LazyLinear,
};
pub use linear_cross_entropy::{LinearCrossEntropyConfig, LinearCrossEntropyLoss};
pub use module_tools::{IncompatibleKeys, ModuleExt, ParameterSummary};
pub use norm::{
    BatchNorm1d, BatchNorm2d, BatchNorm3d, GroupNorm, InstanceNorm, InstanceNorm1d, InstanceNorm2d,
    InstanceNorm3d, LayerNorm, RmsNorm,
};
pub use packed::{
    PackedSequence, PaddingSide, RaggedBatch, invert_permutation, key_padding_mask_from_lengths,
    pack_padded_sequence, pack_padded_sequence_tensor, pack_padded_sequence_tensor_with_side,
    pack_padded_sequence_with_side, pack_sequence, pad_packed_sequence,
    pad_packed_sequence_with_side, pad_packed_sequence_with_value, pad_sequence,
    pad_sequence_with_side, pad_sequence_with_value, unpack_sequence, unpad_sequence,
    unpad_sequence_tensor, unpad_sequence_tensor_with_side, unpad_sequence_with_side,
};
pub use parameters::{ParameterDict, ParameterList};
pub use recurrent::{LstmCell, RnnCell, RnnNonlinearity, RnnOptions};
pub use regularization::{AlphaDropout, FeatureAlphaDropout};
pub use research_layers::{
    Bilinear, CosineSimilarity, LocalResponseNorm, PairwiseDistance, RRelu, Softmin, Softsign,
    Tanhshrink,
};
pub use sampling::*;
pub use sequence::{Gru, GruCell, Lstm, RecurrentConfig, Rnn, RnnBase};
pub use sequence_fusion::{
    EvalFusionKind, FusedEvalPair, SequentialFusionConfig, SequentialFusionReport,
    fuse_sequential_eval, preview_sequential_fusion,
};
pub use spatial::*;
pub use transformer::*;

use crate::random::RngState;
use crate::{Error, Result, Tensor};
use std::fmt::Debug;

/// Validate allocation size before constructing layer parameter/output vectors.
fn checked_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |count, &dim| {
        count
            .checked_mul(dim)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("layer tensor size overflows".into()))
    })
}

mod temporal_memory;
pub use temporal_memory::{MemorySlot, MemoryValue, TemporalMemory};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMode {
    Single,
    TimeMajor,
    BatchFirst,
    TimeLast,
}

/// Register child fields for both named traversal and time layout changes.
/// Invoke inside a Module implementation. Omit children with fixed layouts.
#[macro_export]
macro_rules! register_step_children {
    ($($field:ident),+ $(,)?) => {
        fn named_children(&self) -> ::std::vec::Vec<(::std::string::String, &dyn $crate::nn::Module)> {
            ::std::vec![$((::std::string::String::from(::std::stringify!($field)), &self.$field as &dyn $crate::nn::Module)),+]
        }
        fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn $crate::nn::Module)) {
            $(visit(&mut self.$field);)+
        }
    };
}

/// Implement this trait to define a layer or an arbitrary model graph.
///
/// `forward` borrows a model so recurrent calls share the same parameters. Stateful
/// layers use interior mutability for buffers, while `train` and `eval` explicitly
/// select dropout and normalization behavior. Evaluation does not itself disable
/// gradients: use [`crate::no_grad`] for inference.
pub trait Module: Debug {
    /// Implement either eager forward or a reusable graph for both eager and compiled execution.
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_graph()?
            .ok_or_else(|| {
                crate::Error::InvalidArgument(format!(
                    "{} must implement forward or forward_graph",
                    self.module_type_name()
                ))
            })?
            .forward(input)
    }
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        Ok(None)
    }
    /// Run all ports of a custom graph. Eager single-input layers also work
    /// with a one-element input list and return a single result.
    fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        if let Some(graph) = self.forward_graph()? {
            return graph.forward_multi(inputs);
        }
        let [input] = inputs else {
            return Err(crate::Error::InvalidArgument(format!(
                "{} expects a single input",
                self.module_type_name()
            )));
        };
        Ok(vec![self.forward(input)?])
    }
    /// Optional equivalent of forward followed by mean_dim(axis, false).
    /// Returning None must leave the module's state unchanged.
    fn try_forward_mean(&self, _input: &Tensor, _axis: isize) -> Option<Result<Tensor>> {
        None
    }
    fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
        None
    }
    fn step_mode(&self) -> Option<StepMode> {
        None
    }
    /// A custom composite can expose the children whose layouts follow its own.
    /// Ordered frame containers keep their inner module in single-step mode.
    fn visit_step_children(&mut self, _visit: &mut dyn FnMut(&mut dyn Module)) {}
    fn supports_step_mode(&self, _mode: StepMode) -> bool {
        true
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        self.visit_step_children(&mut |child| child.set_step_mode(mode))
    }
    /// Allow DataParallel to reuse replicas during no-grad evaluation. Opt in
    /// only when forward is side-effect free and all mutable configuration is
    /// represented by registered tensors and training modes.
    fn reusable_inference_replica(&self) -> bool {
        false
    }
    /// Process group for a model wrapped as a whole in DistributedDataParallel.
    fn training_process_group(&self) -> Option<&CpuProcessGroup> {
        None
    }
    /// Complete distributed reduction once per optimizer update in the built-in trainers.
    fn synchronize_training_gradients(&self) -> Result<()> {
        Ok(())
    }
    /// Immediate child registrations in model order. Composite user modules
    /// can expose the same children and paths used by their state dictionary.
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        Vec::new()
    }
    /// Concrete root type used when checking ensemble compatibility.
    fn module_type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// Opt in to pure evaluation with externally supplied parameters and buffers.
    /// Read registered tensors through `state`; delegate to children with the
    /// same prefixes used in named_parameters/named_buffers. To update a private
    /// buffer, request it via [`crate::func::FunctionalState::buffer_for_update`].
    /// Do not mutate inputs, model state or RNG. Use [`crate::func::functional_call`]
    /// to resolve names, ties and defaults before entering this hook.
    fn forward_with_state(
        &self,
        _input: &Tensor,
        _state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        Err(Error::InvalidArgument(format!(
            "{} has no functional forward",
            self.module_type_name()
        )))
    }
    /// Evaluate ordered time-major frames from a fresh state. Stateful layers
    /// override this method to carry local state without touching a live stream.
    fn forward_frames_with_state(
        &self,
        x: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        let frames = x
            .unbind(0)?
            .into_iter()
            .map(|frame| self.forward_with_state(&frame, state))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&frames, 0)
    }
    fn parameters(&self) -> Vec<Tensor>;
    /// Reject incomplete lazy state before optimizer binding, training or model
    /// serialization. Custom composites must delegate to their children.
    /// Ordinary forward remains available to perform a materialization dry run.
    fn validate_initialized(&self) -> Result<()> {
        Ok(())
    }
    /// Propagate a model dtype to children which have no registered storage yet.
    /// Custom composites delegate this hook; ordinary callers use to_dtype.
    fn apply_dtype_preference(&self, _dtype: crate::DType) -> Result<()> {
        Ok(())
    }
    /// Checked, identity-deduplicated leaves for an optimizer. Frozen parameters
    /// remain registered in state_dict but are excluded from this result.
    fn trainable_parameters(&self) -> Result<Vec<Tensor>> {
        self.validate_initialized()?;
        let mut seen = std::collections::HashSet::new();
        let parameters: Vec<_> = self
            .parameters()
            .into_iter()
            .filter(|p| p.requires_grad() && seen.insert(p.id()))
            .collect();
        if parameters.iter().any(|p| !p.is_leaf()) {
            return Err(Error::InvalidArgument(
                "trainable model parameters must be leaves".into(),
            ));
        }
        Ok(parameters)
    }
    /// Complete state for callers which need to reject unmaterialized modules.
    /// The existing infallible state_dict remains an inspection interface.
    fn try_state_dict(&self) -> Result<std::collections::BTreeMap<String, Tensor>> {
        self.validate_initialized()?;
        Ok(self.state_dict())
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.parameters()
            .into_iter()
            .enumerate()
            .map(|(i, tensor)| (i.to_string(), tensor))
            .collect()
    }
    /// Persistent non-parameter state, for example batch normalization statistics.
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        Vec::new()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        validate_rng_schema(&self.rng_states(), states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)
    }
    /// Per-module training modes. The empty name denotes this module; descendants
    /// use dotted module paths. Override this together with `load_mode_states`
    /// when a custom module owns children with independent training modes.
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        vec![(String::new(), self.is_training())]
    }
    fn validate_mode_states(&self, states: &[(String, bool)]) -> Result<()> {
        validate_mode_schema(&self.named_mode_states(), states)
    }
    /// Restore modes without calling `train` or `eval` when the mode is unchanged.
    /// Composite modules restore each child independently to preserve mixed modes.
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        let training = own_mode(states);
        if training != self.is_training() {
            if training {
                self.train();
            } else {
                self.eval();
            }
        }
        Ok(())
    }
    /// Detached tensor handles, as in PyTorch state_dict; use copy() for snapshots.
    fn state_dict(&self) -> std::collections::BTreeMap<String, Tensor> {
        self.named_parameters()
            .into_iter()
            .chain(self.named_buffers())
            .map(|(n, t)| (n, t.detach()))
            .collect()
    }
    /// Read-only semantic validation of a complete candidate state. Generic
    /// checkpoint loaders call this before committing parameters, buffers, RNG
    /// or optimizer state. Override for invariants beyond shape/dtype; composite
    /// modules must delegate to their children using the same naming prefixes.
    /// Implementations must not mutate either the module or candidate tensors.
    fn validate_state_dict(
        &self,
        _state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        Ok(())
    }
    fn load_state_dict(&self, state: &std::collections::BTreeMap<String, Tensor>) -> Result<()> {
        self.validate_initialized()?;
        self.validate_state_dict(state)?;
        let expected = self
            .named_parameters()
            .into_iter()
            .chain(self.named_buffers())
            .collect::<Vec<_>>();
        let saved = state
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect::<Vec<_>>();
        crate::checkpoint::restore_named_tensors(&expected, &saved)
    }
    fn to_dtype(&self, dtype: crate::tensor::DType) -> Result<()> {
        migrate_floating_tensors(floating_state(self), dtype)?;
        self.apply_dtype_preference(dtype)
    }
    fn train(&mut self) {}
    fn eval(&mut self) {}
    /// Select a mode from a boolean flag, as in PyTorch's train(mode).
    fn set_training(&mut self, training: bool) {
        if training {
            self.train();
        } else {
            self.eval();
        }
    }
    fn is_training(&self) -> bool {
        false
    }
}

fn floating_state(module: &(impl Module + ?Sized)) -> Vec<Tensor> {
    module
        .parameters()
        .into_iter()
        .chain(module.named_buffers().into_iter().map(|(_, t)| t))
        .filter(|t| t.dtype().is_floating())
        .collect()
}

fn migrate_floating_tensors(values: Vec<Tensor>, dtype: crate::DType) -> Result<()> {
    if !dtype.is_floating() {
        return Err(Error::InvalidArgument(
            "neural network parameters require a floating dtype".into(),
        ));
    }
    if values.iter().any(|t| !t.is_leaf()) {
        return Err(Error::InvalidArgument(
            "model dtype conversion requires leaf parameters and buffers".into(),
        ));
    }
    let mut seen = std::collections::HashSet::new();
    for t in values {
        if seen.insert(t.id()) {
            t.to_dtype_in_place(dtype)?;
        }
    }
    Ok(())
}

// Child modules are owned ('static). Safe trait upcasts support structural
// conversion without imposing a 'static bound on the public Module trait.
trait OwnedLayer: Module + std::any::Any {}
impl<M: Module + 'static> OwnedLayer for M {}

/// Ordered composition with stable parameter names such as `0.weight`.
#[derive(Debug)]
pub struct Sequential {
    layers: Vec<(String, Box<dyn OwnedLayer>)>,
    training: bool,
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            training: true,
        }
    }

    /// Append a layer using a builder-style API.
    #[allow(clippy::should_implement_trait)]
    pub fn add(mut self, layer: impl Module + 'static) -> Self {
        self.push(layer);
        self
    }

    /// Append with an automatic numeric name, skipping keys already explicitly assigned.
    pub fn push(&mut self, layer: impl Module + 'static) -> &mut Self {
        let mut index = self.layers.len();
        let mut name = index.to_string();
        while self.get_named(&name).is_some() {
            index += 1;
            name = index.to_string();
        }
        self.insert_layer(name, layer)
    }

    /// Append with a stable name used by weights, buffers, RNG and functional calls.
    pub fn push_named(
        &mut self,
        name: impl Into<String>,
        layer: impl Module + 'static,
    ) -> Result<&mut Self> {
        let name = name.into();
        if name.is_empty() || name.contains('.') || self.get_named(&name).is_some() {
            return Err(Error::InvalidArgument(format!(
                "empty, dotted or duplicate Sequential name {name:?}"
            )));
        }
        Ok(self.insert_layer(name, layer))
    }

    pub fn add_named(
        mut self,
        name: impl Into<String>,
        layer: impl Module + 'static,
    ) -> Result<Self> {
        self.push_named(name, layer)?;
        Ok(self)
    }

    fn insert_layer(&mut self, name: String, mut layer: impl Module + 'static) -> &mut Self {
        layer.set_training(self.training);
        self.layers.push((name, Box::new(layer)));
        self
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }
    /// Borrow a child by its registration index.
    pub fn get(&self, index: usize) -> Option<&dyn Module> {
        self.layers
            .get(index)
            .map(|(_, layer)| layer.as_ref() as &dyn Module)
    }
    /// Borrow a child only when its concrete type matches.
    pub fn get_as<T: Module + 'static>(&self, index: usize) -> Option<&T> {
        self.get_any(index)?.downcast_ref()
    }
    /// Type-erased child for registering type-specific hooks without changing the layer.
    pub fn get_any(&self, index: usize) -> Option<&dyn std::any::Any> {
        Some(self.layers.get(index)?.1.as_ref())
    }
    /// Mutably borrow a child only when its concrete type matches.
    pub fn get_as_mut<T: Module + 'static>(&mut self, index: usize) -> Option<&mut T> {
        (self.layers.get_mut(index)?.1.as_mut() as &mut dyn std::any::Any).downcast_mut()
    }
    pub fn get_named(&self, name: &str) -> Option<&dyn Module> {
        self.layers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, m)| m.as_ref() as &dyn Module)
    }
    pub fn get_named_mut(&mut self, name: &str) -> Option<&mut (dyn Module + 'static)> {
        self.layers
            .iter_mut()
            .find(|(n, _)| n == name)
            .map(|(_, m)| m.as_mut() as &mut dyn Module)
    }
    /// Replace one registered child in place and return the original module.
    /// Its successor keeps the registration name and inherits this container's mode.
    /// Rebind optimizers after changing which parameters the model owns.
    pub fn replace_named(
        &mut self,
        name: &str,
        mut layer: impl Module + 'static,
    ) -> Result<Box<dyn Module>> {
        let (_, current) = self
            .layers
            .iter_mut()
            .find(|(n, _)| n == name)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown Sequential layer {name:?}")))?;
        layer.set_training(self.training);
        let previous = std::mem::replace(current, Box::new(layer));
        Ok(previous)
    }
    pub fn iter_named(&self) -> impl ExactSizeIterator<Item = (&str, &dyn Module)> {
        self.layers
            .iter()
            .map(|(name, layer)| (name.as_str(), layer.as_ref() as &dyn Module))
    }
    /// Collect selected child outputs in one forward pass, stopping at the last
    /// requested child. Results retain autograd history in normal grad mode.
    /// Names are validated before any stateful layer runs.
    pub fn forward_intermediates(
        &self,
        input: &Tensor,
        names: &[&str],
    ) -> Result<std::collections::BTreeMap<String, Tensor>> {
        let mut pending = std::collections::HashSet::new();
        for &name in names {
            if self.get_named(name).is_none() {
                return Err(Error::InvalidArgument(format!(
                    "unknown Sequential feature {name:?}"
                )));
            }
            pending.insert(name);
        }
        let mut outputs = std::collections::BTreeMap::new();
        let mut x = input.clone();
        for (name, layer) in &self.layers {
            if pending.is_empty() {
                break;
            }
            x = layer.forward(&x)?;
            if pending.remove(name.as_str()) {
                outputs.insert(name.clone(), x.clone());
            }
        }
        Ok(outputs)
    }
    /// Visit the children in forward order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &dyn Module> {
        self.layers
            .iter()
            .map(|(_, layer)| layer.as_ref() as &dyn Module)
    }
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn forward_frames_with_state(
        &self,
        x: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.layers.iter().try_fold(x.clone(), |v, (name, layer)| {
            layer.forward_frames_with_state(&v, &state.child(name))
        })
    }
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        for (_, child) in &mut self.layers {
            visit(child.as_mut());
        }
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.iter_named()
            .map(|(name, layer)| (name.to_owned(), layer))
            .collect()
    }
    fn to_dtype(&self, dtype: crate::DType) -> Result<()> {
        dynamic_quantization::migrate_sequential(self, dtype)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        self.layers
            .iter()
            .try_fold(input.clone(), |x, (name, layer)| {
                layer.forward_with_state(&x, &state.child(name))
            })
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        for (_, layer) in &self.layers {
            layer.apply_dtype_preference(dtype)?;
        }
        Ok(())
    }
    fn validate_initialized(&self) -> Result<()> {
        for (_, layer) in &self.layers {
            layer.validate_initialized()?;
        }
        Ok(())
    }
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        use std::any::Any;
        if crate::is_grad_enabled() {
            return self
                .layers
                .iter()
                .try_fold(input.clone(), |x, (_, layer)| layer.forward(&x));
        }
        let mut output = input.clone();
        let mut remaining = self.layers.as_slice();
        while let [(_, layer), rest @ ..] = remaining {
            let first = layer.as_ref() as &dyn Any;
            if let [(_, activation), tail @ ..] = rest
                && (activation.as_ref() as &dyn Any).is::<Relu>()
                && (first.is::<Linear>() || first.is::<Conv2d>())
            {
                if let [(_, projection), after @ ..] = tail
                    && let Some(result) =
                        Linear::try_feed_forward(&output, first, projection.as_ref())
                {
                    output = result?;
                    remaining = after;
                    continue;
                }
                output = layer.forward(&output)?.relu_linear_output()?;
                remaining = tail;
            } else {
                output = layer.forward(&output)?;
                remaining = rest;
            }
        }
        Ok(output)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.layers
            .iter()
            .flat_map(|(_, layer)| layer.parameters())
            .collect()
    }
    fn validate_state_dict(
        &self,
        state: &std::collections::BTreeMap<String, Tensor>,
    ) -> Result<()> {
        for (name, module) in &self.layers {
            module.validate_state_dict(&state_children(state, name))?;
        }
        Ok(())
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.layers
            .iter()
            .flat_map(|(i, layer)| {
                layer
                    .named_parameters()
                    .into_iter()
                    .map(move |(name, tensor)| (format!("{i}.{name}"), tensor))
            })
            .collect()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.layers
            .iter()
            .flat_map(|(i, layer)| {
                layer
                    .named_buffers()
                    .into_iter()
                    .map(move |(name, tensor)| (format!("{i}.{name}"), tensor))
            })
            .collect()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.layers
            .iter()
            .flat_map(|(i, m)| {
                m.rng_states()
                    .into_iter()
                    .map(move |(n, s)| (format!("{i}.{n}"), s))
            })
            .collect()
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        for (name, m) in &self.layers {
            m.load_rng_states(&rng_children(states, name))?;
        }
        Ok(())
    }

    fn named_mode_states(&self) -> Vec<(String, bool)> {
        let mut states = vec![(String::new(), self.training)];
        for (name, module) in &self.layers {
            states.extend(prefix_mode_states(name, module.named_mode_states()));
        }
        states
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.validate_mode_states(states)?;
        self.training = own_mode(states);
        for (name, module) in &mut self.layers {
            module.load_mode_states(&mode_children(states, name))?;
        }
        Ok(())
    }

    fn train(&mut self) {
        self.training = true;
        for (_, layer) in &mut self.layers {
            layer.train();
        }
    }

    fn eval(&mut self) {
        self.training = false;
        for (_, layer) in &mut self.layers {
            layer.eval();
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

fn validate_rng_schema(
    expected: &[(String, RngState)],
    actual: &[(String, RngState)],
) -> Result<()> {
    let names = |values: &[(String, RngState)]| {
        values
            .iter()
            .map(|(n, _)| n.clone())
            .collect::<std::collections::BTreeSet<_>>()
    };
    if actual.len() != expected.len()
        || names(expected) != names(actual)
        || names(actual).len() != actual.len()
    {
        return Err(Error::InvalidArgument(
            "module RNG state names differ".into(),
        ));
    }
    for (_, state) in actual {
        state.validate()?;
    }
    Ok(())
}

fn rng_children(states: &[(String, RngState)], prefix: &str) -> Vec<(String, RngState)> {
    let prefix = format!("{prefix}.");
    states
        .iter()
        .filter_map(|(name, state)| {
            name.strip_prefix(&prefix)
                .map(|n| (n.to_owned(), state.clone()))
        })
        .collect()
}

pub(crate) fn state_children(
    state: &std::collections::BTreeMap<String, Tensor>,
    prefix: &str,
) -> std::collections::BTreeMap<String, Tensor> {
    let prefix = format!("{prefix}.");
    state
        .iter()
        .filter_map(|(name, value)| {
            name.strip_prefix(&prefix)
                .map(|name| (name.to_owned(), value.clone()))
        })
        .collect()
}

fn validate_mode_schema(expected: &[(String, bool)], actual: &[(String, bool)]) -> Result<()> {
    let names = |values: &[(String, bool)]| {
        values
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<std::collections::BTreeSet<_>>()
    };
    let expected_names = names(expected);
    let actual_names = names(actual);
    if expected.len() != actual.len()
        || expected_names != actual_names
        || expected_names.len() != expected.len()
        || actual_names.len() != actual.len()
    {
        return Err(Error::InvalidArgument(
            "module mode state names differ or contain duplicates".into(),
        ));
    }
    Ok(())
}

fn own_mode(states: &[(String, bool)]) -> bool {
    states
        .iter()
        .find(|(name, _)| name.is_empty())
        .expect("validated module mode schema includes its own mode")
        .1
}

fn prefix_mode_states(prefix: &str, states: Vec<(String, bool)>) -> Vec<(String, bool)> {
    states
        .into_iter()
        .map(|(name, training)| {
            (
                if name.is_empty() {
                    prefix.to_owned()
                } else {
                    format!("{prefix}.{name}")
                },
                training,
            )
        })
        .collect()
}

fn mode_children(states: &[(String, bool)], prefix: &str) -> Vec<(String, bool)> {
    let descendants = format!("{prefix}.");
    states
        .iter()
        .filter_map(|(name, training)| {
            if name == prefix {
                Some((String::new(), *training))
            } else {
                name.strip_prefix(&descendants)
                    .map(|name| (name.to_owned(), *training))
            }
        })
        .collect()
}
