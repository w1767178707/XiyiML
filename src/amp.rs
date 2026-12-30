//! CPU autocast policies and dynamic loss scaling, entirely in safe Rust.
//! Autocast covers explicitly registered operations, not every PyTorch AMP op.
//! Keep trainable weights F32; compute kernels remain reference CPU kernels.
//! Registered low-precision entries: matmul, ordinary/functional Linear and
//! Conv2d/ConvNd. Registered F32 entries: MSE, MAE, Huber, CE, NLL, BCE/logits,
//! KL and Poisson losses. Half normalization inputs with F32 state use F32
//! intermediates and return the input dtype. CPU sum/mean/softmax retain their
//! normal dtype; unlisted kernels are unchanged. There is no cast cache.
//! GradScaler uses a positive representable F32 scale and F64 factors. A
//! backoff which would round to zero is rejected, rather than dividing by zero
//! on the next iteration; update_with_scale can recover at that boundary.
use crate::{DType, Error, Result, Tensor, optim::Optimizer};
use std::{
    cell::Cell,
    collections::BTreeMap,
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutocastConfig {
    pub enabled: bool,
    pub dtype: DType,
}
impl Default for AutocastConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            dtype: DType::BF16,
        }
    }
}
thread_local! { static AUTOCAST:Cell<AutocastConfig> = const { Cell::new(AutocastConfig {enabled:false,dtype:DType::BF16}) }; }
fn invalid(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
pub fn is_autocast_enabled() -> bool {
    AUTOCAST.get().enabled
}
pub fn autocast_dtype() -> DType {
    AUTOCAST.get().dtype
}
pub fn autocast_config() -> AutocastConfig {
    AUTOCAST.get()
}
/// Scoped and unwind-safe. Invalid dtypes do not change the current context.
pub fn autocast_value<T>(config: AutocastConfig, f: impl FnOnce() -> T) -> Result<T> {
    if !matches!(config.dtype, DType::F16 | DType::BF16) {
        return Err(invalid("CPU autocast dtype must be F16 or BF16"));
    }
    struct Restore(AutocastConfig);
    impl Drop for Restore {
        fn drop(&mut self) {
            AUTOCAST.set(self.0);
        }
    }
    let _restore = Restore(AUTOCAST.replace(config));
    Ok(f())
}
/// Fallible scoped autocast, flattened for ordinary tensor expressions.
pub fn autocast<T>(config: AutocastConfig, f: impl FnOnce() -> Result<T>) -> Result<T> {
    autocast_value(config, f)?
}
pub(crate) fn disabled<T>(f: impl FnOnce() -> T) -> T {
    let mut config = AUTOCAST.get();
    config.enabled = false;
    // Existing context is always valid.
    autocast_value(config, f).expect("stored autocast dtype is valid")
}
pub(crate) fn lower_precision(inputs: &[&Tensor]) -> Option<DType> {
    let c = AUTOCAST.get();
    (c.enabled
        && !inputs.is_empty()
        && inputs
            .iter()
            .all(|x| x.dtype().is_floating() && x.dtype() != DType::F64)
        && inputs.iter().any(|x| x.dtype() != c.dtype))
    .then_some(c.dtype)
}
pub(crate) fn promote_precision(inputs: &[&Tensor]) -> bool {
    is_autocast_enabled()
        && !inputs.is_empty()
        && inputs
            .iter()
            .all(|x| x.dtype().is_floating() && x.dtype() != DType::F64)
        && inputs
            .iter()
            .any(|x| matches!(x.dtype(), DType::F16 | DType::BF16))
}
pub(crate) fn norm_input(input: &Tensor, parameters: &[&Tensor]) -> bool {
    // Native mixed normalization accepts F32 state with half inputs, even
    // outside autocast. Keep running-statistic updates in the state dtype.
    matches!(input.dtype(), DType::F16 | DType::BF16)
        && parameters.iter().all(|p| p.dtype() == DType::F32)
}

/// Stable identity for one optimizer in a scaler iteration. Keep this token
/// with its optimizer; keys are not serialized and cannot be rebound mid-cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OptimizerKey(u64);
impl OptimizerKey {
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}
impl Default for OptimizerKey {
    fn default() -> Self {
        Self::new()
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct GradScalerConfig {
    pub enabled: bool,
    pub init_scale: f64,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: u64,
}
impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            init_scale: 65536.,
            growth_factor: 2.,
            backoff_factor: 0.5,
            growth_interval: 2000,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct GradScalerState {
    pub config: GradScalerConfig,
    pub scale: f64,
    pub growth_tracker: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    Applied,
    SkippedNonFinite,
}
#[derive(Clone, Debug)]
struct Pending {
    parameters: Vec<usize>,
    found_inf: bool,
    stepped: bool,
}
#[derive(Debug)]
pub struct GradScaler {
    state: GradScalerState,
    pending: BTreeMap<OptimizerKey, Pending>,
}
fn scale_value(x: f64) -> Result<f64> {
    let v = x as f32;
    if !v.is_finite() || v <= 0. {
        return Err(invalid(
            "loss scale must be positive and representable in F32",
        ));
    }
    Ok(f64::from(v))
}
fn validate_state(state: &GradScalerState) -> Result<()> {
    let c = &state.config;
    scale_value(c.init_scale)?;
    scale_value(state.scale)?;
    if !c.growth_factor.is_finite()
        || c.growth_factor <= 1.
        || !c.backoff_factor.is_finite()
        || c.backoff_factor <= 0.
        || c.backoff_factor >= 1.
        || c.growth_interval == 0
        || state.growth_tracker >= c.growth_interval
    {
        return Err(invalid(
            "invalid GradScaler configuration or growth tracker",
        ));
    }
    if state.scale != f64::from(state.scale as f32) {
        return Err(invalid("stored loss scale must be an exact F32 value"));
    }
    Ok(())
}
impl GradScaler {
    pub fn new(config: GradScalerConfig) -> Result<Self> {
        let state = GradScalerState {
            scale: scale_value(config.init_scale)?,
            config,
            growth_tracker: 0,
        };
        validate_state(&state)?;
        Ok(Self {
            state,
            pending: BTreeMap::new(),
        })
    }
    pub fn is_enabled(&self) -> bool {
        self.state.config.enabled
    }
    pub fn get_scale(&self) -> f64 {
        if self.is_enabled() {
            self.state.scale
        } else {
            1.
        }
    }
    pub fn growth_tracker(&self) -> u64 {
        self.state.growth_tracker
    }
    /// Scale each accumulated microbatch loss using the same scale until update.
    pub fn scale(&self, loss: &Tensor) -> Result<Tensor> {
        if !loss.dtype().is_floating() {
            return Err(invalid("scaled loss must be floating"));
        }
        if self.is_enabled() {
            // Native scale is an F32 scalar tensor: two rank-zero floating
            // values promote half to F32, while a shaped half input stays half.
            if loss.ndim() == 0 && matches!(loss.dtype(), DType::F16 | DType::BF16) {
                loss.to_dtype(DType::F32)?.scale(self.state.scale)
            } else {
                loss.scale(self.state.scale)
            }
        } else {
            Ok(loss.clone())
        }
    }
    fn ids(opt: &(impl Optimizer + ?Sized)) -> Result<Vec<usize>> {
        let ids = opt.parameters().iter().map(Tensor::id).collect::<Vec<_>>();
        if ids
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != ids.len()
        {
            return Err(invalid(
                "GradScaler optimizer parameters must have unique identities",
            ));
        }
        Ok(ids)
    }
    /// Unscale before clipping. Every gradient is checked before any is written.
    /// F16 optimizer gradients are rejected, matching ordinary Torch unscale;
    /// F32 weights with half autocast computations are the intended use.
    pub fn unscale(
        &mut self,
        opt: &mut (impl Optimizer + ?Sized),
        key: OptimizerKey,
    ) -> Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        if self.pending.contains_key(&key) {
            return Err(invalid(
                "optimizer was already unscaled or stepped; call update first",
            ));
        }
        let ids = Self::ids(opt)?;
        if self
            .pending
            .values()
            .any(|p| p.parameters.iter().any(|id| ids.contains(id)))
        {
            return Err(invalid(
                "optimizers sharing parameters cannot be unscaled in one cycle",
            ));
        }
        let mut any = false;
        for p in opt.parameters() {
            if let Some(g) = p.grad_slice() {
                if p.dtype() == DType::F16 {
                    return Err(invalid(
                        "cannot unscale F16 optimizer gradients; keep master parameters F32",
                    ));
                }
                if !p.dtype().is_floating() || !p.requires_grad() || g.len() != p.numel() {
                    return Err(invalid("invalid optimizer gradient"));
                }
                any = true;
            }
        }
        if !any {
            return Err(invalid("GradScaler found no gradients for this optimizer"));
        }
        let mut found_inf = false;
        for p in opt.parameters() {
            if let Some(mut gradient) = p.grad_slice_mut() {
                for v in gradient.iter_mut() {
                    *v /= self.state.scale;
                    found_inf |= !v.is_finite();
                }
            }
        }
        self.pending.insert(
            key,
            Pending {
                parameters: ids,
                found_inf,
                stepped: false,
            },
        );
        Ok(())
    }
    /// Last nonfinite observation for this optimizer in the current cycle.
    /// Returns None before unscaling, after update, or for a disabled scaler.
    /// Manual edits to gradients are checked again by step.
    pub fn found_nonfinite(&self, key: OptimizerKey) -> Option<bool> {
        self.pending.get(&key).map(|p| p.found_inf)
    }
    /// Apply a finite update or skip it without touching parameter/optimizer state.
    /// Failure from the optimizer preserves this scaler's unscaled phase for retry.
    pub fn step(
        &mut self,
        opt: &mut (impl Optimizer + ?Sized),
        key: OptimizerKey,
    ) -> Result<StepOutcome> {
        if !self.is_enabled() {
            opt.step()?;
            return Ok(StepOutcome::Applied);
        }
        if !self.pending.contains_key(&key) {
            self.unscale(opt, key)?;
        }
        let ids = Self::ids(opt)?;
        let p = self.pending.get_mut(&key).expect("registered optimizer");
        if p.parameters != ids || p.stepped {
            return Err(invalid(
                "optimizer binding changed or optimizer already stepped",
            ));
        }
        p.found_inf = p.found_inf || !crate::optim::gradients_are_finite(opt.parameters());
        if p.found_inf {
            p.stepped = true;
            return Ok(StepOutcome::SkippedNonFinite);
        }
        opt.step()?;
        p.stepped = true;
        Ok(StepOutcome::Applied)
    }
    pub fn update(&mut self) -> Result<()> {
        self.update_with_scale(None)
    }
    /// All optimizers registered in this cycle must have completed step. A manual
    /// scale may also be installed at an otherwise empty iteration boundary.
    pub fn update_with_scale(&mut self, new_scale: Option<f64>) -> Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        if self.pending.values().any(|p| !p.stepped)
            || self.pending.is_empty() && new_scale.is_none()
        {
            return Err(invalid("update needs completed optimizer steps"));
        }
        let mut next = self.state.clone();
        if let Some(value) = new_scale {
            next.scale = scale_value(value)?;
        } else if self.pending.values().any(|p| p.found_inf) {
            next.scale = scale_value(next.scale * next.config.backoff_factor)?;
            next.growth_tracker = 0;
        } else {
            next.growth_tracker += 1;
            if next.growth_tracker == next.config.growth_interval {
                let increased = (next.scale * next.config.growth_factor) as f32;
                if increased.is_finite() {
                    next.scale = f64::from(increased);
                }
                next.growth_tracker = 0;
            }
        }
        validate_state(&next)?;
        self.state = next;
        self.pending.clear();
        Ok(())
    }
    /// Serialize only at an update boundary; in-flight gradient phases are not portable.
    pub fn state_dict(&self) -> Result<GradScalerState> {
        if !self.pending.is_empty() {
            return Err(invalid("save GradScaler after update, not mid-iteration"));
        }
        Ok(self.state.clone())
    }
    pub fn load_state_dict(&mut self, state: &GradScalerState) -> Result<()> {
        if !self.pending.is_empty() {
            return Err(invalid("cannot restore GradScaler mid-iteration"));
        }
        validate_state(state)?;
        self.state = state.clone();
        Ok(())
    }
    /// Portable bytes suitable for a TrainingMetadata extension.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let s = self.state_dict()?;
        let mut b = b"NFAMP001".to_vec();
        b.push(u8::from(s.config.enabled));
        for v in [
            s.config.init_scale,
            s.config.growth_factor,
            s.config.backoff_factor,
            s.scale,
        ] {
            b.extend(v.to_le_bytes());
        }
        b.extend(s.config.growth_interval.to_le_bytes());
        b.extend(s.growth_tracker.to_le_bytes());
        let hash = checksum(&b);
        b.extend(hash.to_le_bytes());
        Ok(b)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 65
            || &bytes[..8] != b"NFAMP001"
            || bytes[8] > 1
            || checksum(&bytes[..57])
                != u64::from_le_bytes(bytes[57..65].try_into().expect("width"))
        {
            return Err(invalid("invalid GradScaler byte state"));
        }
        let read = |i| f64::from_le_bytes(bytes[i..i + 8].try_into().expect("width"));
        let state = GradScalerState {
            config: GradScalerConfig {
                enabled: bytes[8] != 0,
                init_scale: read(9),
                growth_factor: read(17),
                backoff_factor: read(25),
                growth_interval: u64::from_le_bytes(bytes[41..49].try_into().expect("width")),
            },
            scale: read(33),
            growth_tracker: u64::from_le_bytes(bytes[49..57].try_into().expect("width")),
        };
        validate_state(&state)?;
        Ok(Self {
            state,
            pending: BTreeMap::new(),
        })
    }
}
impl Default for GradScaler {
    fn default() -> Self {
        Self::new(GradScalerConfig::default()).expect("default scaler configuration")
    }
}
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
