//! Local synaptic plasticity. The two spike trains are observations. Updates
//! are detached from autograd and can be applied directly or added to a gradient.
use super::storage_scalar;
use crate::{DType, Error, Result, Tensor, nn};
mod layout;
use layout::Layout;
pub mod functional;
mod learner;
pub use learner::{StdpLearner, StepMode};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LearningRule {
    /// Euler-decayed spike traces with an immediate pair update.
    #[default]
    Stdp,
    /// Exponential spike traces. Reward at frame t credits the pair at t - 1.
    Mstdp,
    /// Reward credits a low-pass filtered history of previous pairs.
    Mstdpet { tau_trace: f64 },
}

#[derive(Debug, Clone, Copy)]
pub struct StdpConfig {
    pub rule: LearningRule,
    pub tau_pre: f64,
    pub tau_post: f64,
    /// Depression amplitude as a function of the current weight.
    pub f_pre: fn(f64) -> f64,
    /// Potentiation amplitude as a function of the current weight.
    pub f_post: fn(f64) -> f64,
}
impl Default for StdpConfig {
    fn default() -> Self {
        Self {
            rule: LearningRule::Stdp,
            tau_pre: 2.,
            tau_post: 2.,
            f_pre: |w| w,
            f_post: |w| w,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StdpState {
    /// Shape of a presynaptic frame, including convolution padding.
    pub trace_pre: Tensor,
    pub trace_post: Tensor,
    /// Unreduced pair contribution [batch, ...weight_shape] for reward rules.
    pub eligibility: Option<Tensor>,
    /// Decayed eligibility [batch, ...weight_shape] for MSTDPET.
    pub trace_e: Option<Tensor>,
}

type Modulator<T> = dyn Fn(&T) -> Result<(T, T)> + Send + Sync;
/// Paired tensor modulation shared by the CPU and accelerator learners.
/// The callback receives the current weight once per sequence and returns
/// depression and potentiation amplitudes broadcastable to that weight.
pub struct StdpModulation<T>(Box<Modulator<T>>);
impl<T> std::fmt::Debug for StdpModulation<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StdpModulation(..)")
    }
}
impl<T> StdpModulation<T> {
    pub fn new(f: impl Fn(&T) -> Result<(T, T)> + Send + Sync + 'static) -> Self {
        Self(Box::new(f))
    }
    pub fn evaluate(&self, weight: &T) -> Result<(T, T)> {
        (self.0)(weight)
    }
}

/// Learns a shared weight tensor. A sequence uses the same weights throughout.
/// Call train_step for online weight changes between frames.
#[derive(Debug)]
pub struct Stdp {
    weight: Tensor,
    config: StdpConfig,
    layout: Layout,
    modulation: Option<StdpModulation<Tensor>>,
    state: Option<StdpState>,
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn shape(message: &str) -> Error {
    Error::InvalidShape(message.into())
}
fn finite(data: &[f64]) -> Result<()> {
    if data.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(invalid("nonfinite plasticity input or update"))
    }
}
fn checked(t: &Tensor, kind: DType, dims: &[usize]) -> Result<Vec<f64>> {
    if t.shape() != dims || t.dtype() != kind {
        return Err(shape("plasticity tensor shape or dtype mismatch"));
    }
    let data = t.data();
    finite(&data)?;
    Ok(data)
}

impl Stdp {
    pub fn linear(weight: &Tensor, config: StdpConfig) -> Result<Self> {
        Self::new(weight, Layout::linear(), config)
    }

    pub fn from_conv2d(layer: &nn::Conv2d, config: StdpConfig) -> Result<Self> {
        let c = layer.config();
        Self::conv(
            &layer.weight,
            nn::ConfiguredConvOptions {
                stride: c.stride,
                dilation: c.dilation,
                groups: c.groups,
                padding: nn::ConvPadding::Symmetric(c.padding),
                ..Default::default()
            },
            config,
        )
    }

    pub fn from_conv_nd(layer: &nn::ConvNd, config: StdpConfig) -> Result<Self> {
        let c = layer.config();
        if c.transposed {
            return Err(invalid("STDP expects a non-transposed convolution"));
        }
        Self::new(&layer.weight, Layout::from_nd(c), config)
    }

    pub fn from_configured_conv<const D: usize>(
        layer: &nn::ConfiguredConv<D>,
        config: StdpConfig,
    ) -> Result<Self> {
        Self::conv(&layer.weight, layer.options(), config)
    }

    /// Supports one to three spatial axes, stride, dilation and channel groups.
    pub fn conv<const D: usize>(
        weight: &Tensor,
        options: nn::ConfiguredConvOptions<D>,
        config: StdpConfig,
    ) -> Result<Self> {
        Self::new(weight, Layout::conv(weight, options)?, config)
    }

    fn new(weight: &Tensor, layout: Layout, config: StdpConfig) -> Result<Self> {
        layout.validate(weight)?;
        let positive = |x: f64| x.is_finite() && x > 0.;
        if !positive(config.tau_pre)
            || !positive(config.tau_post)
            || (config.rule == LearningRule::Stdp && (config.tau_pre < 1. || config.tau_post < 1.))
            || matches!(config.rule,LearningRule::Mstdpet{tau_trace} if !positive(tau_trace))
        {
            return Err(invalid(
                "plasticity time constants must be positive and finite, with Euler decay requiring at least one step",
            ));
        }
        Ok(Self {
            weight: weight.clone(),
            config,
            layout,
            modulation: None,
            state: None,
        })
    }
    /// Override scalar f_pre and f_post with a read-only tensor callback.
    /// The callback is evaluated without autograd, including during online updates.
    pub fn with_modulation(
        mut self,
        f: impl Fn(&Tensor) -> Result<(Tensor, Tensor)> + Send + Sync + 'static,
    ) -> Self {
        self.modulation = Some(StdpModulation::new(f));
        self
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }
    pub fn state(&self) -> Option<StdpState> {
        self.state.clone()
    }
    pub fn reset(&mut self) {
        self.state = None;
    }
    pub fn single_step_with_state(
        &self,
        pre: &Tensor,
        post: &Tensor,
        reward: Option<&Tensor>,
        state: Option<&StdpState>,
    ) -> Result<(Tensor, StdpState)> {
        self.multi_step_with_state(&pre.unsqueeze(0)?, &post.unsqueeze(0)?, reward, state)
    }
    /// Spike inputs are time-major [T, B, C, ...]. Reward is absent for STDP
    /// and scalar, `[B]`, `[T, 1]` or `[T, B]` for reward-modulated learning.
    /// Returns the sum of updates over time, batch and spatial locations.
    pub fn multi_step_with_state(
        &self,
        pre: &Tensor,
        post: &Tensor,
        reward: Option<&Tensor>,
        state: Option<&StdpState>,
    ) -> Result<(Tensor, StdpState)> {
        let dtype = self.weight.dtype();
        let dims = self.weight.shape();
        let (pre, plan) = self.layout.prepare(&dims, pre, post)?;
        let a = pre.shape();
        let b = post.shape();
        let (steps, batch) = (a[0], a[1]);
        let cfg = self.config;
        let rewards = Rewards::new(reward, cfg.rule, steps, batch)?;
        let w = checked(&self.weight, dtype, &dims)?;
        let x = pre.data();
        let y = post.data();
        finite(&x)?;
        finite(&y)?;
        let initial = |t: Option<&Tensor>, s: &[usize], len: usize| match t {
            Some(t) => checked(t, dtype, s),
            None => Ok(vec![0.; len]),
        };
        let mut p = initial(state.map(|s| &s.trace_pre), &a[1..], x.len() / steps)?;
        let mut q = initial(state.map(|s| &s.trace_post), &b[1..], y.len() / steps)?;
        let use_reward = cfg.rule != LearningRule::Stdp;
        let filtered = matches!(cfg.rule, LearningRule::Mstdpet { .. });
        if state.is_some_and(|s| {
            s.eligibility.is_some() != use_reward || s.trace_e.is_some() != filtered
        }) {
            return Err(shape("plasticity state does not match learning rule"));
        }
        let mut full = vec![batch];
        full.extend_from_slice(&dims);
        let eligibility = |t: Option<&Tensor>| -> Result<Vec<f64>> {
            let n = batch
                .checked_mul(w.len())
                .filter(|&n| n <= isize::MAX as usize / 8)
                .ok_or_else(|| shape("plasticity eligibility size overflows"))?;
            initial(t, &full, n)
        };
        let mut pair = if use_reward {
            eligibility(state.and_then(|s| s.eligibility.as_ref()))?
        } else {
            Vec::new()
        };
        let mut history = if filtered {
            eligibility(state.and_then(|s| s.trace_e.as_ref()))?
        } else {
            Vec::new()
        };
        let mut factors = Vec::with_capacity(w.len());
        if let Some(modulation) = &self.modulation {
            let (pre, post) = crate::no_grad(|| modulation.evaluate(&self.weight))?;
            let pre = checked(&pre.expand(&dims)?, dtype, &dims)?;
            let post = checked(&post.expand(&dims)?, dtype, &dims)?;
            factors.extend(pre.into_iter().zip(post).map(|(a, b)| [a, b]));
        } else {
            for &value in &w {
                let f = [(cfg.f_pre)(value), (cfg.f_post)(value)];
                finite(&f)?;
                factors.push(f);
            }
        }
        let mut dw = vec![0.; w.len()];
        let retention = |tau: f64| if use_reward { (-1. / tau).exp() } else { 0. };
        let pre_decay = retention(cfg.tau_pre);
        let post_decay = retention(cfg.tau_post);
        let history_decay = if let LearningRule::Mstdpet { tau_trace } = cfg.rule {
            retention(tau_trace)
        } else {
            0.
        };
        let update = |trace: &mut [f64], spikes: &[f64], tau: f64, decay: f64| -> Result<()> {
            if use_reward {
                for (v, &z) in trace.iter_mut().zip(spikes) {
                    *v = storage_scalar(*v * decay + z, dtype);
                }
            } else {
                for (v, &z) in trace.iter_mut().zip(spikes) {
                    *v = storage_scalar(*v - *v / tau + z, dtype);
                }
            }
            finite(trace)
        };
        let stride_in = p.len() / batch;
        let stride_out = q.len() / batch;
        let frames = x.chunks_exact(p.len()).zip(y.chunks_exact(q.len()));
        for (t, (in_frame, out_frame)) in frames.enumerate() {
            update(&mut p, in_frame, cfg.tau_pre, pre_decay)?;
            update(&mut q, out_frame, cfg.tau_post, post_decay)?;
            for lane in 0..batch {
                let i = lane * stride_in;
                let j = lane * stride_out;
                let pre = (&in_frame[i..i + stride_in], &p[i..i + stride_in]);
                let post = (&out_frame[j..j + stride_out], &q[j..j + stride_out]);
                if use_reward {
                    let offset = lane * w.len();
                    let pair = &mut pair[offset..offset + w.len()];
                    let credits: &[f64] = if let LearningRule::Mstdpet { tau_trace } = cfg.rule {
                        let e = &mut history[offset..offset + w.len()];
                        for (v, &u) in e.iter_mut().zip(pair.iter()) {
                            *v = storage_scalar(*v * history_decay + u / tau_trace, dtype);
                        }
                        finite(e)?;
                        e
                    } else {
                        pair
                    };
                    let r = rewards.at(t, lane);
                    for (total, &e) in dw.iter_mut().zip(credits.iter()) {
                        *total += r * e;
                    }
                    plan.evaluate::<false>(pair, &factors, pre, post);
                    for v in pair.iter_mut() {
                        *v = storage_scalar(*v, dtype);
                    }
                    finite(pair)?;
                } else {
                    plan.evaluate::<true>(&mut dw, &factors, pre, post);
                }
            }
        }
        let tensor = |x: Vec<f64>, dims: &[usize]| Tensor::new_with_dtype(x, dims.to_vec(), dtype);
        if dw.iter().any(|&x| !dtype.can_represent_finite(x)) {
            return Err(invalid("STDP delta overflows weight dtype"));
        }
        Ok((
            tensor(dw, &dims)?,
            StdpState {
                trace_pre: tensor(p, &a[1..])?,
                trace_post: tensor(q, &b[1..])?,
                eligibility: use_reward.then(|| tensor(pair, &full)).transpose()?,
                trace_e: filtered.then(|| tensor(history, &full)).transpose()?,
            },
        ))
    }
    pub fn single_step(
        &mut self,
        pre: &Tensor,
        post: &Tensor,
        reward: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (delta, state) = self.single_step_with_state(pre, post, reward, self.state.as_ref())?;
        self.state = Some(state);
        Ok(delta)
    }
    pub fn multi_step(
        &mut self,
        pre: &Tensor,
        post: &Tensor,
        reward: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (delta, state) = self.multi_step_with_state(pre, post, reward, self.state.as_ref())?;
        self.state = Some(state);
        Ok(delta)
    }
    pub fn train_step(
        &mut self,
        pre: &Tensor,
        post: &Tensor,
        reward: Option<&Tensor>,
        lr: f64,
    ) -> Result<Tensor> {
        self.train_sequence(&pre.unsqueeze(0)?, &post.unsqueeze(0)?, reward, lr)
    }
    /// Apply the summed update once. State and weights are unchanged on failure.
    pub fn train_sequence(
        &mut self,
        pre: &Tensor,
        post: &Tensor,
        reward: Option<&Tensor>,
        lr: f64,
    ) -> Result<Tensor> {
        let (delta, state) = self.multi_step_with_state(pre, post, reward, self.state.as_ref())?;
        self.apply(&delta, lr)?;
        self.state = Some(state);
        Ok(delta)
    }
    fn scaled(&self, delta: &Tensor, scale: f64) -> Result<Vec<f64>> {
        if !scale.is_finite() {
            return Err(invalid("plasticity scale must be finite"));
        }
        let mut values = checked(delta, self.weight.dtype(), &self.weight.shape())?;
        for x in &mut values {
            *x *= scale;
        }
        finite(&values)?;
        Ok(values)
    }
    /// Add lr * delta to the connected synaptic weight.
    pub fn apply(&self, delta: &Tensor, lr: f64) -> Result<()> {
        let mut update = self.scaled(delta, lr)?;
        for (u, w) in update.iter_mut().zip(self.weight.data()) {
            *u += w;
            if !self.weight.dtype().can_represent_finite(*u) {
                return Err(invalid("plasticity weight overflow"));
            }
        }
        self.weight.assign(&update)
    }
    /// Subtract scale * delta from the gradient for a minimizing optimizer.
    pub fn accumulate_grad(&self, delta: &Tensor, scale: f64) -> Result<()> {
        let mut grad = self.scaled(delta, -scale)?;
        if let Some(existing) = self.weight.grad() {
            for (g, x) in grad.iter_mut().zip(existing) {
                *g += x;
            }
            finite(&grad)?;
        }
        self.weight.set_grad(grad)
    }
}

struct Rewards {
    data: Vec<f64>,
    stride: usize,
    per_lane: bool,
}
impl Rewards {
    fn new(
        reward: Option<&Tensor>,
        rule: LearningRule,
        steps: usize,
        batch: usize,
    ) -> Result<Self> {
        if rule == LearningRule::Stdp {
            if reward.is_some() {
                return Err(invalid("plain STDP does not accept reward"));
            }
            return Ok(Self {
                data: vec![],
                stride: 0,
                per_lane: false,
            });
        }
        let r = reward.ok_or_else(|| invalid("reward-modulated STDP requires reward"))?;
        if !r.dtype().is_floating() {
            return Err(invalid("reward must be floating"));
        }
        let (stride, per_lane) = match r.shape().as_slice() {
            [] | [1] => (0, false),
            [b] if *b == batch => (0, true),
            [t, b] if *t == steps && (*b == 1 || *b == batch) => (*b, *b != 1),
            _ => return Err(shape("reward must be scalar, [B], [T,1] or [T,B]")),
        };
        let data = r.data();
        finite(&data)?;
        Ok(Self {
            data,
            stride,
            per_lane,
        })
    }
    fn at(&self, t: usize, lane: usize) -> f64 {
        self.data[t * self.stride + if self.per_lane { lane } else { 0 }]
    }
}
