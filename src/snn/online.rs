//! Time-major online training with explicit state. Closures must return new state
//! without mutating their input, parameters or external streams.
use super::{SrmState, layer::RecurrentState, rnn::RnnState};
use crate::{DType, Error, Result, Tensor, is_grad_enabled, no_grad, optim::Optimizer};
mod sequential;
pub use sequential::{OtttOutput, OtttSequential, OtttState};

fn invalid(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn finite(t: &Tensor) -> Result<()> {
    let invalid_value = match t.dtype() {
        DType::F32 | DType::F64 => t.cpu_read(
            |v| !v.iter().fold(true, |ok, x| ok & x.is_finite()),
            |v| !v.iter().fold(true, |ok, x| ok & x.is_finite()),
        )?,
        ty => ty.is_floating() && t.data().iter().any(|v| !v.is_finite()),
    };
    if invalid_value {
        return Err(invalid("nonfinite online training value"));
    }
    Ok(())
}

fn read32<T>(tensor: &Tensor, run: impl FnOnce(&[f32]) -> Result<T>) -> Result<T> {
    tensor.cpu_read(run, |_| Err(invalid("FPTT dtype changed during training")))?
}

// Keep each F32 rounding point of the separate scale, add and subtract operations.
fn regularized32(
    p: &Tensor,
    avg: &Tensor,
    grad: Option<&Tensor>,
    prev: Option<&Tensor>,
    alpha: f64,
) -> Result<Vec<f64>> {
    let k = alpha / p.numel() as f64;
    let f = 0.5 / alpha;
    read32(p, |w| {
        read32(avg, |a| {
            let compute = |g: &[f32], v: &[f32]| {
                if w.len() != a.len()
                    || (!v.is_empty() && v.len() != w.len())
                    || (!g.is_empty() && g.len() != w.len())
                {
                    return Err(invalid("FPTT parameter shape changed during training"));
                }
                let pair = w.iter().zip(a);
                // Two F32 operands multiply exactly in F64. When the scale
                // fits F32 we can round directly at the same operation.
                if !v.is_empty()
                    && !g.is_empty()
                    && f64::from(f as f32) == f
                    && f64::from(k as f32) == k
                {
                    let (f, k) = (f as f32, k as f32);
                    return Ok(pair
                        .zip(v)
                        .zip(g)
                        .map(|(((&x, &a), &v), &d)| f64::from(d + (x - (a + v * f)) * k))
                        .collect());
                }
                let penalty = |weight: f32, mean: f32| (f64::from(weight - mean) * k) as f32;
                let center = |mean: f32, g: f32| mean + (f64::from(g) * f) as f32;
                Ok(match (v.is_empty(), g.is_empty()) {
                    (true, true) => pair.map(|(&x, &a)| f64::from(penalty(x, a))).collect(),
                    (true, false) => pair
                        .zip(g)
                        .map(|((&x, &a), &d)| f64::from(d + penalty(x, a)))
                        .collect(),
                    (false, true) => pair
                        .zip(v)
                        .map(|((&x, &a), &v)| f64::from(penalty(x, center(a, v))))
                        .collect(),
                    (false, false) => pair
                        .zip(v)
                        .zip(g)
                        .map(|(((&x, &a), &v), &d)| f64::from(d + penalty(x, center(a, v))))
                        .collect(),
                })
            };
            let with_prev = |g: &[f32]| match prev {
                Some(t) => read32(t, |v| compute(g, v)),
                None => compute(g, &[]),
            };
            match grad {
                Some(t) => read32(t, with_prev),
                None => with_prev(&[]),
            }
        })
    })
}

fn average32(p: &Tensor, avg: &Tensor, grad: Option<&Tensor>, factor: f64) -> Result<Tensor> {
    let values = read32(p, |w| {
        read32(avg, |a| {
            let Some(grad) = grad else {
                return Ok(w.iter().zip(a).map(|(&v, &m)| (v + m) * 0.5).collect());
            };
            read32(grad, |g| {
                let rows = w.iter().zip(a).zip(g);
                Ok(if f64::from(factor as f32) == factor {
                    rows.map(|((&v, &m), &d)| (v + m) * 0.5 - d * (factor as f32))
                        .collect()
                } else {
                    rows.map(|((&v, &m), &d)| (v + m) * 0.5 - (f64::from(d) * factor) as f32)
                        .collect()
                })
            })
        })
    })?;
    Tensor::from_f32_values(values, p.shape())
}

pub trait OnlineState: Sized {
    fn truncated(&self) -> Result<Self>;
}
impl OnlineState for () {
    fn truncated(&self) -> Result<Self> {
        Ok(())
    }
}
impl OnlineState for Tensor {
    fn truncated(&self) -> Result<Self> {
        finite(self)?;
        Ok(self.detach())
    }
}
impl<const N: usize> OnlineState for [Tensor; N] {
    fn truncated(&self) -> Result<Self> {
        for t in self {
            finite(t)?;
        }
        Ok(self.each_ref().map(Tensor::detach))
    }
}
impl OnlineState for SrmState {
    fn truncated(&self) -> Result<Self> {
        for t in [&self.inputs, &self.spikes, &self.voltage] {
            finite(t)?;
        }
        Ok(self.detach())
    }
}
impl OnlineState for RnnState {
    fn truncated(&self) -> Result<Self> {
        finite(&self.hidden)?;
        if let Some(c) = &self.cell {
            finite(c)?;
        }
        Ok(self.detach())
    }
}
impl<S: OnlineState> OnlineState for RecurrentState<S> {
    fn truncated(&self) -> Result<Self> {
        Ok(Self {
            output: self.output.truncated()?,
            memory: self.memory.truncated()?,
        })
    }
}

fn validate(opt: &dyn Optimizer, x: &Tensor, y: &Tensor) -> Result<usize> {
    let n = x.shape().first().copied().unwrap_or(0);
    if n == 0 || x.numel() == 0 || y.numel() == 0 || y.shape().first() != Some(&n) {
        return Err(invalid(
            "expected equally long nonempty input and target sequences",
        ));
    }
    if !is_grad_enabled()
        || opt.parameters().is_empty()
        || opt
            .parameters()
            .iter()
            .any(|p| !p.is_leaf() || !p.requires_grad() || p.numel() == 0)
    {
        return Err(invalid(
            "online training requires gradients and nonempty trainable optimizer parameters",
        ));
    }
    finite(x)?;
    finite(y)?;
    for p in opt.parameters() {
        finite(p)?;
    }
    Ok(n)
}
fn scalar(loss: &Tensor) -> Result<f64> {
    let value = loss.item()?;
    if loss.ndim() != 0 || !loss.requires_grad() || !value.is_finite() {
        return Err(invalid("expected a finite differentiable scalar loss"));
    }
    Ok(value)
}

fn connected(loss: &Tensor, params: &[Tensor]) -> Result<Vec<Option<Tensor>>> {
    scalar(loss)?;
    let grads = loss.gradients_optional(params, None, false)?;
    if grads.iter().all(Option::is_none) {
        return Err(invalid("loss is disconnected from optimizer parameters"));
    }
    Ok(grads)
}

// A failed probe must roll back optimizer moments as well as parameter data.
fn update<T>(
    opt: &mut dyn Optimizer,
    grads: Vec<Option<Tensor>>,
    probe: impl FnOnce(&[Tensor]) -> Result<T>,
) -> Result<T> {
    let values = grads.into_iter().map(|g| g.map(|t| t.data())).collect();
    apply_update(opt, values, probe)
}

fn apply_update<T>(
    opt: &mut dyn Optimizer,
    grads: Vec<Option<Vec<f64>>>,
    probe: impl FnOnce(&[Tensor]) -> Result<T>,
) -> Result<T> {
    if grads
        .iter()
        .flatten()
        .any(|g| !g.iter().fold(true, |ok, x| ok & x.is_finite()))
    {
        return Err(invalid("nonfinite online training value"));
    }
    opt.zero_grad();
    let result = (|| {
        for (p, g) in opt.parameters().iter().zip(grads) {
            if let Some(g) = g {
                p.set_grad(g)?;
            }
        }
        let mut probe = Some(probe);
        let mut output = None;
        if let Some(result) = opt.try_step_with_probe(&mut |params| {
            output = Some(probe
                .take()
                .ok_or_else(|| invalid("duplicate optimizer probe"))?(
                params
            )?);
            Ok(())
        }) {
            result?;
            return output.ok_or_else(|| invalid("optimizer skipped online probe"));
        }
        let saved = opt.state_dict();
        let before: Vec<_> = opt.parameters().iter().map(|p| p.detach().copy()).collect();
        let result = (|| {
            opt.step()?;
            for p in opt.parameters() {
                finite(p)?;
            }
            probe
                .take()
                .ok_or_else(|| invalid("duplicate optimizer probe"))?(opt.parameters())
        })();
        if result.is_err() {
            for (p, v) in opt.parameters().iter().zip(before) {
                p.assign(&v.data())?;
            }
            opt.load_state_dict(&saved)?;
        }
        result
    })();
    opt.zero_grad();
    result
}

/// One optimizer update per chunk, using the mean loss of its actual frame count.
/// On failure, earlier chunks stay committed. The next chunk starts from detached state.
pub fn tbptt<S: OnlineState>(
    optimizer: &mut dyn Optimizer,
    x: &Tensor,
    targets: &Tensor,
    state: &mut Option<S>,
    chunk: usize,
    mut step: impl FnMut(&Tensor, &Tensor, Option<&S>) -> Result<(Tensor, S)>,
) -> Result<Vec<f64>> {
    if chunk == 0 {
        return Err(invalid("TBPTT chunk length must be positive"));
    }
    let n = validate(optimizer, x, targets)?;
    let mut history = Vec::with_capacity(n);
    for start in (0..n).step_by(chunk) {
        let count = chunk.min(n - start);
        let mut carry = state.as_ref().map(OnlineState::truncated).transpose()?;
        let mut losses = Vec::with_capacity(count);
        for t in start..start + count {
            let (loss, next) = step(
                &x.select(0, t as isize)?,
                &targets.select(0, t as isize)?,
                carry.as_ref(),
            )?;
            history.push(scalar(&loss)?);
            losses.push(loss);
            carry = Some(next);
        }
        let next = carry.as_ref().map(OnlineState::truncated).transpose()?;
        let grads = connected(&Tensor::stack(&losses, 0)?.mean()?, optimizer.parameters())?;
        update(optimizer, grads, |_| Ok(()))?;
        *state = next;
    }
    Ok(history)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Train,
    Probe,
}

#[derive(Debug)]
pub struct Fptt {
    alpha: f64,
    params: Vec<Tensor>,
    average: Vec<Tensor>,
}
impl Fptt {
    pub fn new(optimizer: &dyn Optimizer, alpha: f64) -> Result<Self> {
        if !alpha.is_finite()
            || alpha <= 0.
            || !(2. * alpha).is_finite()
            || !(0.5 / alpha).is_finite()
            || optimizer.parameters().is_empty()
        {
            return Err(invalid(
                "FPTT requires positive finite alpha and parameters",
            ));
        }
        let params = optimizer.parameters().to_vec();
        for p in &params {
            finite(p)?;
        }
        let average = params.iter().map(|p| p.detach().copy()).collect();
        Ok(Self {
            alpha,
            params,
            average,
        })
    }
    pub fn running_average(&self) -> Vec<Tensor> {
        self.average.iter().map(Tensor::copy).collect()
    }

    /// Uses SpikingJelly's per-parameter mean-square regularizer. A probe recomputes
    /// the current example with updated weights and detached post-step state.
    /// Its returned state is discarded. Only Train advances the explicit stream.
    pub fn train<S: OnlineState>(
        &mut self,
        optimizer: &mut dyn Optimizer,
        x: &Tensor,
        targets: &Tensor,
        state: &mut Option<S>,
        mut step: impl FnMut(&Tensor, &Tensor, Option<&S>, Pass) -> Result<(Tensor, S)>,
    ) -> Result<Vec<f64>> {
        let n = validate(optimizer, x, targets)?;
        if self.params.len() != optimizer.parameters().len()
            || self
                .params
                .iter()
                .zip(optimizer.parameters())
                .zip(&self.average)
                .any(|((a, b), v)| {
                    a.id() != b.id() || b.dtype() != v.dtype() || b.shape() != v.shape()
                })
        {
            return Err(invalid("FPTT optimizer or parameter schema changed"));
        }
        let mut history = Vec::with_capacity(n);
        // A conditional branch can leave some parameters disconnected. Keep
        // those gradients absent instead of allocating a full zero tensor.
        let mut previous: Option<Vec<Option<Tensor>>> = None;
        let factor = 0.5 / self.alpha;
        for t in 0..n {
            let input = x.select(0, t as isize)?;
            let target = targets.select(0, t as isize)?;
            let carry = state.as_ref().map(OnlineState::truncated).transpose()?;
            let _frame = (t + 1 < n).then(|| crate::cpu::cache_online_input(&input));
            let (loss, h) = step(&input, &target, carry.as_ref(), Pass::Train)?;
            history.push(scalar(&loss)?);
            let h = h.truncated()?;
            // Check the task loss before the regularizer connects every parameter.
            let grads = connected(&loss, &self.params)?;
            drop(loss);
            let values = no_grad(|| -> Result<_> {
                let mut values = Vec::with_capacity(grads.len());
                for (i, (p, avg)) in self.params.iter().zip(&self.average).enumerate() {
                    let g = grads[i].as_ref();
                    let prev = previous.as_ref().and_then(|v| v[i].as_ref());
                    let value = if p.dtype() == DType::F32 {
                        regularized32(p, avg, g, prev, self.alpha)?
                    } else {
                        let center = if let Some(g) = prev {
                            avg.add(&g.scale(factor)?)?
                        } else {
                            avg.clone()
                        };
                        let penalty = p.sub(&center)?.scale(self.alpha / p.numel() as f64)?;
                        match g {
                            None => penalty.data(),
                            Some(g) => g.add(&penalty)?.data(),
                        }
                    };
                    values.push(Some(value));
                }
                Ok(values)
            })?;
            drop(grads);
            drop(previous.take());
            let result = apply_update(optimizer, values, |params| {
                if t + 1 == n {
                    return Ok(None);
                }
                let (probe, _) = step(&input, &target, Some(&h), Pass::Probe)?;
                let gradient = connected(&probe, params)?;
                drop(probe);
                let average = no_grad(|| -> Result<Vec<Tensor>> {
                    params
                        .iter()
                        .zip(&self.average)
                        .zip(&gradient)
                        .map(|((p, a), g)| {
                            let next = if p.dtype() == DType::F32 {
                                // Nonfinite probe gradients propagate through the affine update.
                                average32(p, a, g.as_ref(), factor)?
                            } else if let Some(g) = g {
                                finite(g)?;
                                p.add(a)?.scale(0.5)?.sub(&g.scale(factor)?)?
                            } else {
                                p.add(a)?.scale(0.5)?
                            };
                            finite(&next)?;
                            Ok(next)
                        })
                        .collect()
                })?;
                Ok(Some((gradient, average)))
            })?;
            if let Some((g, a)) = result {
                previous = Some(g);
                self.average = a;
            }
            *state = Some(h);
        }
        Ok(history)
    }
}

/// Current spike and exponentially filtered spike history for online learning through time.
#[derive(Debug, Clone)]
pub struct SpikeTrace {
    pub spike: Tensor,
    pub trace: Tensor,
}
fn check_pair(source: &Tensor, value: &Tensor) -> Result<()> {
    if source.dtype() != value.dtype()
        || source.shape() != value.shape()
        || !source.dtype().is_floating()
    {
        return Err(invalid("spike and trace must match in shape and dtype"));
    }
    Ok(())
}
/// Use the second argument's value and send the upstream gradient to both arguments.
pub fn replace_for_grad(source: &Tensor, value: &Tensor) -> Result<Tensor> {
    check_pair(source, value)?;
    if !is_grad_enabled() {
        return Ok(value.detach());
    }
    if !source.requires_grad() {
        return Ok(value.clone());
    }
    if value.requires_grad() {
        return Tensor::operation_with_graph(
            value.data(),
            value.shape(),
            vec![source.clone(), value.clone()],
            |g| Ok(vec![g.to_vec(), g.to_vec()]),
            |g| Ok(vec![g.clone(), g.clone()]),
        );
    }
    Tensor::operation_with_graph(
        value.data(),
        value.shape(),
        vec![source.clone()],
        |g| Ok(vec![g.to_vec()]),
        |g| Ok(vec![g.clone()]),
    )
}
impl SpikeTrace {
    /// Forward on spikes, evaluate the parameter gradient at the trace.
    /// The operator must be stateless and deterministic (e.g. Linear or Conv2d).
    pub fn project(&self, module: &dyn crate::nn::Module) -> Result<Tensor> {
        self.project_with(|x| module.forward(x))
    }
    fn project_with(&self, apply: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
        if !is_grad_enabled() {
            check_pair(&self.spike, &self.trace)?;
            return apply(&self.spike);
        }
        let proxy = replace_for_grad(&self.spike, &self.trace)?;
        let value = no_grad(|| apply(&self.spike))?;
        replace_for_grad(&apply(&proxy)?, &value.detach())
    }
    /// Apply a deterministic parameter-free map such as pooling to both signals.
    pub fn map(&self, module: &dyn crate::nn::Module) -> Result<Self> {
        if !module.parameters().is_empty() {
            return Err(invalid("use project for trainable layers"));
        }
        self.map_with(|x| module.forward(x))
    }
    fn map_with(&self, apply: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        check_pair(&self.spike, &self.trace)?;
        let spike = apply(&self.spike)?;
        let trace = no_grad(|| apply(&self.trace))?.detach();
        check_pair(&spike, &trace)?;
        Ok(Self { spike, trace })
    }
}

/// Detached state for OTTT and SLTT LIF updates.
#[derive(Debug, Clone)]
pub struct OnlineLifState {
    pub voltage: Tensor,
    pub trace: Option<Tensor>,
}
impl OnlineState for OnlineLifState {
    fn truncated(&self) -> Result<Self> {
        Ok(Self {
            voltage: self.voltage.truncated()?,
            trace: self
                .trace
                .as_ref()
                .map(OnlineState::truncated)
                .transpose()?,
        })
    }
}
#[derive(Debug)]
pub struct OnlineLif {
    pub(super) sequence: super::SpikingLayer,
    pub(super) graph_step: super::layer::LifStep,
    pub(super) retention: f64,
    pub(super) track: bool,
}
impl OnlineLif {
    /// Dynamics used for both frame execution and the unrolled training graph.
    pub fn neuron(&self) -> &super::Neuron {
        &self.sequence.neuron
    }
    pub fn tracks_trace(&self) -> bool {
        self.track
    }
    pub fn ottt(tau: f64, decay_input: bool, config: super::NeuronConfig) -> Result<Self> {
        Ok(Self {
            sequence: super::SpikingLayer::sequence(super::Neuron::lif(tau, decay_input, config)?),
            graph_step: super::layer::LifStep::new(tau, decay_input, config)?,
            retention: 1. - 1. / tau,
            track: true,
        })
    }
    pub fn sltt(tau: f64, decay_input: bool, config: super::NeuronConfig) -> Result<Self> {
        Ok(Self {
            track: false,
            ..Self::ottt(tau, decay_input, config)?
        })
    }
    pub fn step(
        &self,
        x: &Tensor,
        prior: Option<&OnlineLifState>,
    ) -> Result<(SpikeTrace, OnlineLifState)> {
        if !self.track && prior.is_some_and(|p| p.trace.is_some()) {
            return Err(invalid("SLTT state cannot include an OTTT trace"));
        }
        let prev = prior.map(OnlineState::truncated).transpose()?;
        let (spike, voltage) = self
            .sequence
            .cell()
            .single_step_with_state(x, prev.as_ref().map(|s| &s.voltage))?;
        finite(&voltage)?;
        let trace = if let Some(t) = prev.as_ref().and_then(|s| s.trace.as_ref()) {
            if t.shape() != x.shape() || t.dtype() != x.dtype() {
                return Err(invalid("online LIF trace must match the input frame"));
            }
            no_grad(|| t.scale(self.retention)?.add(&spike))?
        } else {
            spike.detach()
        };
        finite(&trace)?;
        let state = OnlineLifState {
            voltage: voltage.detach(),
            trace: self.track.then(|| trace.clone()),
        };
        Ok((SpikeTrace { spike, trace }, state))
    }
}

/// Time-major OTTT. Accumulated mode sums independent per-frame gradients
/// without retaining a graph across frames. Returns total loss and detached outputs.
pub fn ottt<S: OnlineState>(
    optimizer: &mut dyn Optimizer,
    x: &Tensor,
    targets: &Tensor,
    state: &mut Option<S>,
    online: bool,
    mut step: impl FnMut(&Tensor, &Tensor, Option<&S>) -> Result<(Tensor, Tensor, S)>,
) -> Result<(f64, Tensor)> {
    let count = validate(optimizer, x, targets)?;
    let mut carry = state.as_ref().map(OnlineState::truncated).transpose()?;
    let mut total = 0.;
    let mut outputs: Vec<Tensor> = Vec::with_capacity(count);
    let mut sums: Vec<Option<Tensor>> = if online {
        Vec::new()
    } else {
        vec![None; optimizer.parameters().len()]
    };
    for t in 0..count {
        let (loss, y, next) = step(
            &x.select(0, t as isize)?,
            &targets.select(0, t as isize)?,
            if online && t > 0 {
                state.as_ref()
            } else {
                carry.as_ref()
            },
        )?;
        finite(&y)?;
        if outputs
            .first()
            .is_some_and(|z| z.shape() != y.shape() || z.dtype() != y.dtype())
        {
            return Err(invalid("online output schema changed"));
        }
        total += scalar(&loss)?;
        if !total.is_finite() {
            return Err(invalid("online loss overflow"));
        }
        let grads = connected(&loss, optimizer.parameters())?;
        carry = Some(next.truncated()?);
        if online {
            update(optimizer, grads, |_| Ok(()))?;
            *state = carry.take();
        } else {
            for (sum, g) in sums.iter_mut().zip(grads) {
                if let Some(g) = g {
                    finite(&g)?;
                    *sum = Some(match sum.take() {
                        Some(v) => v.add(&g)?,
                        None => g,
                    });
                }
            }
        }
        outputs.push(y.detach());
    }
    let y = Tensor::stack(&outputs, 0)?;
    if !online {
        update(optimizer, sums, |_| Ok(()))?;
        *state = carry;
    }
    Ok((total, y))
}
