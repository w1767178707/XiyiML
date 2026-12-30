//! Temporal normalization. Module forwards are batch-first, explicit methods time-first.
use super::{Neuron, NeuronConfig, Reset};
use crate::{
    DType, Error, Result, Tensor,
    func::FunctionalState,
    nn::{
        BatchNorm1d, Module, StepMode,
        functional::{ChannelNormOptions, batch_norm},
    },
};
use std::cell::Cell;

mod mpbn;
pub use mpbn::{MpbnConfig, MpbnLif};

fn invalid() -> Error {
    Error::InvalidArgument(
        "invalid temporal normalization input, statistics or configuration".into(),
    )
}
fn finite(t: &Tensor) -> bool {
    t.data().iter().all(|v| v.is_finite())
}
fn dimensions(x: &Tensor, c: usize) -> Result<Vec<usize>> {
    let s = x.shape();
    if !(3..=6).contains(&s.len()) || s[2] != c || s.contains(&0) || !x.dtype().is_floating() {
        return Err(invalid());
    }
    Ok(s)
}
fn shape(x: &Tensor, c: usize) -> Result<usize> {
    let s = dimensions(x, c)?;
    if !finite(x) {
        return Err(invalid());
    }
    Ok(s[0])
}
fn get(s: Option<&FunctionalState<'_>>, key: &str, t: &Tensor, update: bool) -> Result<Tensor> {
    match s {
        None => Ok(t.clone()),
        Some(s) if update => s.buffer_for_update(key).cloned(),
        Some(s) => s.get(key).cloned(),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TemporalNormConfig {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
}
impl Default for TemporalNormConfig {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: 0.1,
            affine: true,
            track_running_stats: true,
        }
    }
}

#[derive(Debug)]
struct Norm {
    bn: BatchNorm1d,
    cfg: TemporalNormConfig,
    bias: bool,
}
impl Norm {
    fn new(c: usize, cfg: TemporalNormConfig, bias: bool) -> Result<Self> {
        let bn = BatchNorm1d::new(c, cfg.eps, cfg.momentum)?
            .affine(cfg.affine)
            .track_running_stats(cfg.track_running_stats);
        Ok(Self { bn, cfg, bias })
    }
    fn names(&self, prefix: &str, buffers: bool) -> Vec<(String, Tensor)> {
        let list = if buffers {
            self.bn.named_buffers()
        } else {
            self.bn.named_parameters()
        };
        list.into_iter()
            .filter(|(k, _)| self.bias || k != "bias")
            .map(|(k, v)| (format!("{prefix}{k}"), v))
            .collect()
    }
    fn stage(&self, s: Option<&FunctionalState<'_>>, training: bool) -> Result<Stage> {
        let weight = self
            .cfg
            .affine
            .then(|| get(s, "weight", &self.bn.weight, false))
            .transpose()?;
        let bias = (self.bias && self.cfg.affine)
            .then(|| get(s, "bias", &self.bn.bias, false))
            .transpose()?;
        let stats = if self.cfg.track_running_stats {
            let mean = get(s, "running_mean", &self.bn.running_mean, training)?;
            let var = get(s, "running_var", &self.bn.running_var, training)?;
            let count = get(
                s,
                "num_batches_tracked",
                &self.bn.num_batches_tracked,
                training,
            )?;
            if mean.requires_grad()
                || var.requires_grad()
                || !finite(&mean)
                || !finite(&var)
                || var.data().iter().any(|&x| x < 0.)
                || count.ndim() != 0
                || count.data_i64()?[0] < 0
            {
                return Err(invalid());
            }
            Some(Stats {
                mean: if training { mean.copy() } else { mean.clone() },
                var: if training { var.copy() } else { var.clone() },
                count: count.data_i64()?[0],
                dest: [mean, var, count],
            })
        } else {
            None
        };
        Ok(Stage {
            weight,
            bias,
            stats,
            cfg: self.cfg,
            training,
        })
    }
}

// Delay running-statistic writes until every frame and the output tensor succeed.
struct Stats {
    mean: Tensor,
    var: Tensor,
    count: i64,
    dest: [Tensor; 3],
}
struct Stage {
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    stats: Option<Stats>,
    cfg: TemporalNormConfig,
    training: bool,
}
impl Stage {
    fn apply(&mut self, x: &Tensor) -> Result<Tensor> {
        let out = batch_norm(
            x,
            self.stats.as_ref().map(|s| (&s.mean, &s.var)),
            self.weight.as_ref(),
            self.bias.as_ref(),
            ChannelNormOptions {
                use_input_stats: self.training || self.stats.is_none(),
                momentum: self.cfg.momentum,
                eps: self.cfg.eps,
            },
        )?;
        if let Some(st) = &mut self.stats
            && self.training
        {
            st.count = st.count.checked_add(1).ok_or_else(invalid)?;
        }
        Ok(out)
    }
    fn check(&self) -> Result<()> {
        if let Some(st) = &self.stats
            && (!finite(&st.mean) || !finite(&st.var))
        {
            return Err(invalid());
        }
        Ok(())
    }
    fn commit(self) -> Result<()> {
        if self.training
            && let Some(st) = self.stats
        {
            st.dest[0].assign_tensor(&st.mean)?;
            st.dest[1].assign_tensor(&st.var)?;
            st.dest[2].assign_tensor(&Tensor::from_i64(vec![st.count], [])?)?;
        }
        Ok(())
    }
}

fn direct_eval(x: &Tensor, training: bool, norm: &Norm) -> bool {
    !training
        && norm.cfg.track_running_stats
        && !crate::is_grad_enabled()
        && matches!(x.dtype(), DType::F32 | DType::F64)
}

// Preserve each dtype's rounding between subtraction, division and affine operations.
fn eval_sequence(x: &Tensor, norms: &[Norm], scale: Option<&Tensor>) -> Result<Tensor> {
    let c = norms[0].bn.num_features();
    let shape = dimensions(x, c)?;
    let (time, batch) = (shape[0], shape[1]);
    let gains = scale.map(Tensor::data);
    let mut params = Vec::with_capacity(norms.len() * c);
    for norm in norms {
        let stage = norm.stage(None, false)?;
        let stats = stage.stats.ok_or_else(invalid)?;
        for p in [&stats.mean, &stats.var]
            .into_iter()
            .chain(stage.weight.iter())
            .chain(stage.bias.iter())
        {
            if p.dtype() != x.dtype() || p.shape() != [c] {
                return Err(invalid());
            }
        }
        let mean = stats.mean.data();
        let std = stats.var.add_scalar(norm.cfg.eps)?.sqrt()?.data();
        let weight = stage.weight.map(|t| t.data());
        let bias = stage.bias.map(|t| t.data());
        for j in 0..c {
            params.push((
                mean[j],
                std[j],
                weight
                    .as_ref()
                    .map(|v| (v[j], bias.as_ref().map_or(0., |v| v[j]))),
            ));
        }
    }
    let swapped = x.transpose(0, 1)?;
    let batch_first = !x.is_contiguous() && swapped.is_contiguous();
    let source = if batch_first { &swapped } else { x };
    let spatial = x.numel() / (batch * time * c);
    macro_rules! kernel {
        ($ty:ty) => {
            |values: &mut [$ty]| {
                for (i, frame) in values.chunks_exact_mut(c * spatial).enumerate() {
                    let t = if batch_first { i % time } else { i / batch };
                    let offset = if gains.is_some() { 0 } else { t * c };
                    let gain = gains.as_ref().map_or(1., |v| v[t]) as $ty;
                    for (slice, &(mean, std, affine)) in
                        frame.chunks_exact_mut(spatial).zip(&params[offset..])
                    {
                        let normalize = |v: $ty| (v - mean as $ty) / std as $ty;
                        if let Some((w, b)) = affine {
                            for v in slice {
                                *v = (normalize(*v) * w as $ty + b as $ty) * gain;
                            }
                        } else {
                            for v in slice {
                                *v = normalize(*v) * gain;
                            }
                        }
                    }
                }
                if !values.iter().fold(true, |ok, v| ok & v.is_finite()) {
                    return Err(invalid());
                }
                Ok(())
            }
        };
    }
    let out = source.cpu_map_detached(kernel!(f32), kernel!(f64))?;
    if batch_first {
        out.transpose(0, 1)
    } else {
        Ok(out)
    }
}

fn checked_steps(t: usize, c: usize) -> Result<()> {
    if t == 0
        || c == 0
        || t.checked_mul(c)
            .is_none_or(|n| n > isize::MAX as usize / 32)
    {
        return Err(invalid());
    }
    Ok(())
}

/// Shared statistics over time and batch, with an independent learned gain per frame.
#[derive(Debug)]
pub struct TemporalEffectiveBatchNorm {
    mode: StepMode,
    norm: Norm,
    pub scale: Tensor,
    training: bool,
}
impl TemporalEffectiveBatchNorm {
    /// Number of channels and normalization settings.
    pub fn config(&self) -> (usize, TemporalNormConfig) {
        (self.norm.bn.num_features(), self.norm.cfg)
    }

    pub fn new(steps: usize, channels: usize) -> Result<Self> {
        Self::with_config(steps, channels, Default::default())
    }
    pub fn with_config(steps: usize, channels: usize, cfg: TemporalNormConfig) -> Result<Self> {
        checked_steps(steps, channels)?;
        Ok(Self {
            norm: Norm::new(channels, cfg, true)?,
            scale: Tensor::parameter(vec![1.; steps], [steps])?,
            mode: StepMode::BatchFirst,
            training: true,
        })
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn run(&self, x: &Tensor, s: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let steps = dimensions(x, self.norm.bn.num_features())?[0];
        let scale = get(s, "scale", &self.scale, false)?;
        if scale.shape() != [steps] || scale.dtype() != x.dtype() {
            return Err(invalid());
        }
        if s.is_none() && direct_eval(x, self.training, &self.norm) {
            return eval_sequence(x, std::slice::from_ref(&self.norm), Some(&scale));
        }
        if !finite(x) {
            return Err(invalid());
        }
        let mut bn = self.norm.stage(s, self.training)?;
        let mut y = x.shape();
        y.remove(0);
        y[0] *= steps;
        let mut broadcast = vec![1; x.ndim()];
        broadcast[0] = steps;
        let output = bn
            .apply(&x.reshape(&y)?)?
            .reshape(&x.shape())?
            .mul(&scale.reshape(&broadcast)?)?;
        if !finite(&output) {
            return Err(invalid());
        }
        bn.check()?;
        bn.commit()?;
        Ok(output)
    }
}
impl Module for TemporalEffectiveBatchNorm {
    fn step_mode(&self) -> Option<StepMode> {
        Some(self.mode)
    }
    fn supports_step_mode(&self, mode: StepMode) -> bool {
        mode != StepMode::Single
    }
    fn set_step_mode(&mut self, mode: StepMode) {
        if self.supports_step_mode(mode) {
            self.mode = mode;
        }
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        super::layer::with_time_axis(self.mode, 0, x, |t| self.run(t, None))
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        super::layer::with_time_axis(self.mode, 0, x, |t| self.run(t, Some(s)))
    }
    fn forward_frames_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(s))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|p| p.1).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = self.norm.names("", false);
        p.push(("scale".into(), self.scale.clone()));
        p
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.norm.names("", true)
    }
    fn train(&mut self) {
        self.training = true
    }
    fn eval(&mut self) {
        self.training = false
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl crate::nn::TemporalMemory for BatchNormThroughTime {
    fn reset_memory(&self) {
        self.reset();
    }
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        Ok(vec![crate::nn::MemorySlot::new(
            "position",
            self.position(),
            |v| self.position.set(v),
        )])
    }
}

/// Separate scale and statistics at each time index. BNTT has no affine shift.
#[derive(Debug)]
pub struct BatchNormThroughTime {
    mode: crate::nn::StepMode,
    norms: Vec<Norm>,
    position: Cell<usize>,
    training: bool,
}
impl BatchNormThroughTime {
    /// Maximum sequence length, channels and normalization settings.
    pub fn config(&self) -> (usize, usize, TemporalNormConfig) {
        let first = &self.norms[0];
        (self.norms.len(), first.bn.num_features(), first.cfg)
    }

    pub fn new(steps: usize, channels: usize) -> Result<Self> {
        Self::with_config(steps, channels, Default::default())
    }
    pub fn with_config(steps: usize, channels: usize, cfg: TemporalNormConfig) -> Result<Self> {
        checked_steps(steps, channels)?;
        let mut norms = Vec::new();
        norms.try_reserve_exact(steps).map_err(|_| invalid())?;
        for _ in 0..steps {
            norms.push(Norm::new(channels, cfg, false)?);
        }
        Ok(Self {
            norms,
            mode: crate::nn::StepMode::BatchFirst,
            position: Cell::new(0),
            training: true,
        })
    }
    pub fn position(&self) -> usize {
        self.position.get()
    }
    pub fn reset(&self) {
        self.position.set(0)
    }
    pub fn multi_step_at(&self, x: &Tensor, start: usize) -> Result<Tensor> {
        self.run(x, start, None)
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let start = self.position.get();
        let y = self.multi_step_at(x, start)?;
        self.position.set(start + y.shape()[0]);
        Ok(y)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
    fn run(&self, x: &Tensor, start: usize, s: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let t = dimensions(x, self.norms[0].bn.num_features())?[0];
        if start
            .checked_add(t)
            .is_none_or(|end| end > self.norms.len())
        {
            return Err(invalid());
        }
        if s.is_none() && direct_eval(x, self.training, &self.norms[0]) {
            return eval_sequence(x, &self.norms[start..start + t], None);
        }
        if !finite(x) {
            return Err(invalid());
        }
        let mut stages = Vec::with_capacity(t);
        let mut outputs = Vec::with_capacity(t);
        for i in 0..t {
            let child = s.map(|s| s.child("bn_list").child(&(start + i).to_string()));
            let mut stage = self.norms[start + i].stage(child.as_ref(), self.training)?;
            outputs.push(stage.apply(&x.select(0, i as isize)?)?);
            stage.check()?;
            stages.push(stage);
        }
        let y = Tensor::stack(&outputs, 0)?;
        if !finite(&y) {
            return Err(invalid());
        }
        for stage in stages {
            stage.commit()?
        }
        Ok(y)
    }
    fn names(&self, buffers: bool) -> Vec<(String, Tensor)> {
        self.norms
            .iter()
            .enumerate()
            .flat_map(|(i, n)| n.names(&format!("bn_list.{i}."), buffers))
            .collect()
    }
}
impl Module for BatchNormThroughTime {
    sequence_module!(0);

    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|p| p.1).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.names(false)
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.names(true)
    }
    fn train(&mut self) {
        self.training = true
    }
    fn eval(&mut self) {
        self.training = false
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl BatchNormThroughTime {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.run(x, 0, state)
    }
}
