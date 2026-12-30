//! Differentiable plasticity steps. Inputs, traces and weights remain connected to autograd.
use super::{invalid, shape};
use crate::{Result, Tensor, amp};

#[derive(Debug, Clone, Copy)]
pub struct TraceRule {
    pub tau_pre: f64,
    pub tau_post: f64,
    pub f_pre: fn(&Tensor) -> Result<Tensor>,
    pub f_post: fn(&Tensor) -> Result<Tensor>,
}
impl Default for TraceRule {
    fn default() -> Self {
        Self {
            tau_pre: 2.,
            tau_post: 2.,
            f_pre: |x| Ok(x.clone()),
            f_post: |x| Ok(x.clone()),
        }
    }
}
pub type TracePair = (Tensor, Tensor);
pub type SpikeStep = (Tensor, TracePair);

fn decay(t: &Tensor, spike: &Tensor, tau: f64, exponential: bool) -> Result<Tensor> {
    if !tau.is_finite() || tau <= 0. || (!exponential && tau < 1.) {
        return Err(invalid("invalid time constant for plasticity rule"));
    }
    let decayed = if exponential {
        t.scale((-1. / tau).exp())?
    } else {
        t.sub(&t.div(&Tensor::full(&[], tau, t.dtype())?)?)?
    };
    decayed.add(spike)
}

// Matrix multiplication implements a sum of element-wise spike/trace
// products. Preserve the promoted dtype of those products even inside AMP.
fn sum_pairs(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let dtype = left.dtype().promote(right.dtype());
    amp::autocast(
        amp::AutocastConfig {
            enabled: false,
            ..amp::autocast_config()
        },
        || left.to_dtype(dtype)?.matmul(&right.to_dtype(dtype)?),
    )
}

impl TraceRule {
    fn traces(
        &self,
        x: &Tensor,
        y: &Tensor,
        trace: (&Tensor, &Tensor),
        w: &Tensor,
        rank: usize,
        exp: bool,
    ) -> Result<TracePair> {
        let a = x.shape();
        let b = y.shape();
        let dims = w.shape();
        let c = usize::from(rank > 1);
        if a.len() != rank
            || b.len() != rank
            || dims.len() != rank.max(2)
            || dims[0] != b[c]
            || dims[1] != a[c]
            || (rank > 1 && a[0] != b[0])
            || trace.0.shape() != a
            || trace.1.shape() != b
            || a[c..].contains(&0)
            || b[c..].contains(&0)
            || dims.contains(&0)
        {
            return Err(shape(
                "spikes, traces and synaptic weight shapes must agree",
            ));
        }
        if [w, x, y, trace.0, trace.1]
            .iter()
            .any(|t| !t.dtype().is_floating())
        {
            return Err(invalid("spikes, traces and weights must be floating"));
        }
        Ok((
            decay(trace.0, x, self.tau_pre, exp)?,
            decay(trace.1, y, self.tau_post, exp)?,
        ))
    }
    fn combine(&self, w: &Tensor, plus: &Tensor, minus: &Tensor) -> Result<Tensor> {
        let dw = (self.f_post)(w)?
            .mul(plus)?
            .sub(&(self.f_pre)(w)?.mul(minus)?)?;
        if dw.shape() != plus.shape() {
            return Err(shape("weight function changed update shape"));
        }
        Ok(dw)
    }
}

/// Euler spike traces and the batch-summed pair update.
pub fn stdp_linear_step(
    x: &Tensor,
    y: &Tensor,
    trace: (&Tensor, &Tensor),
    w: &Tensor,
    rule: TraceRule,
) -> Result<SpikeStep> {
    let (p, q) = rule.traces(x, y, trace, w, 2, false)?;
    let dw = rule.combine(
        w,
        &sum_pairs(&y.transpose(0, 1)?, &p)?,
        &sum_pairs(&q.transpose(0, 1)?, x)?,
    )?;
    Ok((dw, (p, q)))
}
/// Exponential spike traces and one eligibility matrix per example.
pub fn mstdp_linear_step(
    x: &Tensor,
    y: &Tensor,
    trace: (&Tensor, &Tensor),
    w: &Tensor,
    rule: TraceRule,
) -> Result<SpikeStep> {
    let (p, q) = rule.traces(x, y, trace, w, 2, true)?;
    let dw = rule.combine(
        w,
        &y.unsqueeze(2)?.mul(&p.unsqueeze(1)?)?,
        &q.unsqueeze(2)?.mul(&x.unsqueeze(1)?)?,
    )?;
    Ok((dw, (p, q)))
}
/// Unbatched eligibility for delayed reward.
pub fn mstdpet_linear_step(
    x: &Tensor,
    y: &Tensor,
    trace: (&Tensor, &Tensor),
    w: &Tensor,
    rule: TraceRule,
) -> Result<SpikeStep> {
    let (p, q) = rule.traces(x, y, trace, w, 1, true)?;
    let dw = rule.combine(
        w,
        &y.unsqueeze(1)?.mul(&p.unsqueeze(0)?)?,
        &q.unsqueeze(1)?.mul(&x.unsqueeze(0)?)?,
    )?;
    Ok((dw, (p, q)))
}
/// Filter the previous eligibility, then scale it by broadcastable reward.
pub fn mstdpet_reward_step(
    reward: &Tensor,
    eligibility: &Tensor,
    history: &Tensor,
    tau_trace: f64,
) -> Result<(Tensor, Tensor)> {
    if !tau_trace.is_finite()
        || tau_trace <= 0.
        || ![reward, eligibility, history]
            .iter()
            .all(|t| t.dtype().is_floating())
    {
        return Err(invalid("invalid eligibility time constant or dtype"));
    }
    let next = history
        .scale((-1. / tau_trace).exp())?
        .add(&eligibility.div(&Tensor::full(&[], tau_trace, eligibility.dtype())?)?)?;
    Ok((reward.mul(&next)?, next))
}

/// Valid convolution. Pass explicitly padded spikes and traces for padded layers.
pub fn stdp_conv_step<const D: usize>(
    x: &Tensor,
    y: &Tensor,
    trace: (&Tensor, &Tensor),
    w: &Tensor,
    stride: [usize; D],
    rule: TraceRule,
) -> Result<SpikeStep> {
    if !(1..=3).contains(&D)
        || stride.contains(&0)
        || w.ndim() != D + 2
        || x.ndim() != w.ndim()
        || y.ndim() != w.ndim()
    {
        return Err(shape("expected 1-3 spatial dimensions and nonzero strides"));
    }
    let dims = w.shape();
    let a = x.shape();
    let b = y.shape();
    let kernel = &dims[2..];
    for i in 0..D {
        if kernel[i] == 0
            || kernel[i] > a[i + 2]
            || b[i + 2] != (a[i + 2] - kernel[i]) / stride[i] + 1
        {
            return Err(shape("output size disagrees with kernel and stride"));
        }
    }
    let (p, q) = rule.traces(x, y, trace, w, D + 2, false)?;
    let matrix = |v: &Tensor| {
        v.transpose(0, 1)?
            .reshape(&[v.shape()[1], v.numel() / v.shape()[1]])
    };
    let spikes = matrix(y)?;
    let traces = matrix(&q)?;
    let size: usize = kernel.iter().product();
    let weight = w.reshape(&[dims[0], dims[1], size])?;
    let mut updates = Vec::with_capacity(size);
    for tap in 0..size {
        let mut j = tap;
        let (mut u, mut v) = (x.clone(), p.clone());
        for i in (0..D).rev() {
            let start = j % kernel[i];
            j /= kernel[i];
            let end = start + a[i + 2] - kernel[i] + 1;
            let slice = |t: &Tensor| {
                t.slice(
                    (i + 2) as isize,
                    Some(start as isize),
                    Some(end as isize),
                    stride[i],
                )
            };
            u = slice(&u)?;
            v = slice(&v)?;
        }
        let plus = sum_pairs(&spikes, &matrix(&v)?.transpose(0, 1)?)?;
        let minus = sum_pairs(&traces, &matrix(&u)?.transpose(0, 1)?)?;
        updates.push(rule.combine(&weight.select(2, tap as isize)?, &plus, &minus)?);
    }
    // Convolution assigns each tap to a zeros_like(weight) destination.
    let update = Tensor::stack(&updates, 2)?
        .reshape(&dims)?
        .to_dtype(w.dtype())?;
    Ok((update, (p, q)))
}

pub fn stdp_conv1d_step(
    x: &Tensor,
    y: &Tensor,
    trace: (&Tensor, &Tensor),
    w: &Tensor,
    stride: [usize; 1],
    rule: TraceRule,
) -> Result<SpikeStep> {
    stdp_conv_step(x, y, trace, w, stride, rule)
}
pub fn stdp_conv2d_step(
    x: &Tensor,
    y: &Tensor,
    trace: (&Tensor, &Tensor),
    w: &Tensor,
    stride: [usize; 2],
    rule: TraceRule,
) -> Result<SpikeStep> {
    stdp_conv_step(x, y, trace, w, stride, rule)
}
