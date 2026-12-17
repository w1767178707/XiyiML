//! Temporal reductions, supervised spike-train objectives and class coding.
use super::TemporalCrossEntropy;
use crate::{DType, Error, Result, Tensor, loss, nn::Criterion};
mod forward;
pub mod fusion;
mod memory;
mod neuron;
pub(crate) use forward::map_frames;
pub use forward::{
    chunk_multi_step_forward, multi_step_forward, seq_to_ann_forward, seq_to_ann_forward_many,
    t_last_multi_step_forward, t_last_seq_to_ann_forward,
};
pub use memory::{
    Memories, MemorySlot, MemorySource, MemoryValue, TemporalMemory, collect_reset_modules,
    detach_net, extract_memories, load_memories, memories, named_memories, reset_collected_modules,
    reset_net, to_functional_forward, with_memories,
};
pub use neuron::{
    QuadraticOutput, QuadraticRecovery, bit_pack_spike_dense, bit_spike_compress,
    bit_spike_decompress, izhikevich_multi_step, izhikevich_step, lif_charge, voltage_reset,
};

fn invalid() -> Error {
    Error::InvalidArgument("invalid spike train, target, or kernel parameters".into())
}

/// Stateless time-major transforms for Sequential and ForwardGraph models.
#[derive(Clone, Copy, Debug)]
pub enum SpikeCoding {
    MultiLevel {
        maximum: usize,
        window: Option<(f64, f64)>,
    },
    ToBinary {
        slots: usize,
    },
    BinSum {
        slots: usize,
    },
}

impl crate::nn::Module for SpikeCoding {
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match *self {
            Self::MultiLevel { maximum, window } => multi_level_spike_count(x, maximum, window),
            Self::ToBinary { slots } => spike_count_to_binary(x, slots),
            Self::BinSum { slots } => temporal_bin_sum(x, slots),
        }
    }
}

fn detached_f32(x: &Tensor) -> bool {
    x.dtype() == DType::F32 && (!crate::is_grad_enabled() || !x.requires_grad())
}

fn check_finite(values: &[f32]) -> Result<()> {
    if values.iter().fold(true, |ok, v| ok & v.is_finite()) {
        Ok(())
    } else {
        Err(invalid())
    }
}

/// Saturating counts with an inclusive straight-through gradient window.
pub fn multi_level_spike_count(
    x: &Tensor,
    maximum: usize,
    window: Option<(f64, f64)>,
) -> Result<Tensor> {
    let limit = match x.dtype() {
        DType::F64 => 1u64 << 53,
        DType::F32 => 1 << 24,
        DType::F16 => 1 << 11,
        DType::BF16 => 1 << 8,
        _ => 0,
    };
    let (low, high) = window.unwrap_or((0., maximum as f64));
    if maximum == 0 || maximum as u64 > limit || !low.is_finite() || !high.is_finite() || low > high
    {
        return Err(invalid());
    }
    if detached_f32(x) {
        return x.cpu_read(
            |values| {
                let cap = maximum as f32;
                let mut finite = true;
                let counts = Tensor::cpu_collect_f32(x.shape(), |out| {
                    // Validate and quantize in one pass. Independent lanes
                    // allow vector rounding without a branch per element.
                    let (blocks, tail) = values.as_chunks::<16>();
                    let mut valid = [true; 16];
                    for block in blocks {
                        let mut rounded = [0.; 16];
                        for i in 0..16 {
                            let v = block[i];
                            valid[i] &= v.is_finite();
                            rounded[i] = v.clamp(0., cap).round_ties_even();
                        }
                        out.extend_from_slice(&rounded);
                    }
                    finite = valid.into_iter().all(|ok| ok);
                    for &v in tail {
                        finite &= v.is_finite();
                        out.push(v.clamp(0., cap).round_ties_even());
                    }
                })?;
                if finite { Ok(counts) } else { Err(invalid()) }
            },
            |_| unreachable!(),
        )?;
    }
    let mut y = x.data();
    if y.iter().any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    let mask = (crate::is_grad_enabled() && x.requires_grad()).then(|| {
        y.iter()
            .map(|v| f64::from((low..=high).contains(v)))
            .collect::<Vec<_>>()
    });
    for v in &mut y {
        *v = v.clamp(0., maximum as f64).round_ties_even();
    }
    let Some(mask) = mask else {
        return Tensor::new_with_dtype(y, x.shape(), x.dtype());
    };
    let graph_mask = Tensor::new_with_dtype(mask.clone(), x.shape(), x.dtype())?;
    Tensor::operation_with_graph(
        y,
        x.shape(),
        vec![x.clone()],
        move |g| Ok(vec![g.iter().zip(&mask).map(|(a, b)| a * b).collect()]),
        move |g| Ok(vec![g.mul(&graph_mask)?]),
    )
}
fn axis(x: &Tensor, axis: isize) -> Result<(usize, usize, usize)> {
    let shape = x.shape();
    let rank = shape.len() as isize;
    if !(-rank..rank).contains(&axis) || shape.contains(&0) {
        return Err(invalid());
    }
    let a = axis.rem_euclid(rank) as usize;
    Ok((a, shape[a], shape[a + 1..].iter().product()))
}

/// Boolean mask of the first event in each lane. Silent lanes stay false.
pub fn first_spike_index(x: &Tensor, time_dim: isize) -> Result<Tensor> {
    let (_, steps, width) = axis(x, time_dim)?;
    let mut mask = vec![false; x.numel()];
    let mut fired = vec![false; width];
    for (i, v) in x.data().into_iter().enumerate() {
        if v != 0. && v != 1. {
            return Err(invalid());
        }
        if i % (steps * width) == 0 {
            fired.fill(false);
        }
        if v != 0. && !fired[i % width] {
            mask[i] = true;
            fired[i % width] = true;
        }
    }
    Tensor::from_bool(mask, x.shape())
}

/// Zero-based first firing time. Silent neurons receive the caller's sentinel.
pub fn first_spike_time(x: &Tensor, time_dim: isize, silent: i64) -> Result<Tensor> {
    let (a, steps, width) = axis(x, time_dim)?;
    let mut shape = x.shape();
    shape.remove(a);
    let mut out = vec![silent; x.numel() / steps];
    for (i, m) in first_spike_index(x, time_dim)?
        .data_bool()?
        .into_iter()
        .enumerate()
    {
        if m {
            out[(i / width / steps) * width + i % width] = ((i / width) % steps) as i64;
        }
    }
    Tensor::from_i64(out, shape)
}

pub fn redundant_one_hot(labels: &Tensor, classes: usize, repeats: usize) -> Result<Tensor> {
    if labels.dtype() != DType::I64 || labels.ndim() != 1 || classes == 0 || repeats == 0 {
        return Err(invalid());
    }
    let cols = classes.checked_mul(repeats).ok_or_else(invalid)?;
    let batch = labels.numel();
    let mut y = Vec::new();
    let n = batch.checked_mul(cols).ok_or_else(invalid)?;
    y.try_reserve_exact(n).map_err(|_| invalid())?;
    y.resize(n, 0.);
    for (b, k) in labels.data_i64()?.into_iter().enumerate() {
        let c = usize::try_from(k)
            .ok()
            .filter(|i| *i < classes)
            .ok_or_else(invalid)?;
        let start = b * cols + c * repeats;
        y[start..start + repeats].fill(1.);
    }
    Tensor::new(y, [batch, cols])
}

pub trait ThresholdTarget {
    fn set_threshold(&mut self, value: Tensor) -> Result<()>;
}

pub fn set_threshold_margin<T: crate::nn::Module + ThresholdTarget>(
    layer: &mut T,
    labels: &Tensor,
    base: f64,
    negative: f64,
    positive: f64,
) -> Result<()> {
    let threshold = if layer.is_training() {
        threshold_margin(labels, true, base, negative, positive)?
    } else if base.is_finite() {
        Tensor::scalar(base)
    } else {
        return Err(invalid());
    };
    layer.set_threshold(threshold)
}

pub fn set_step_mode(model: &mut dyn crate::nn::Module, mode: crate::nn::StepMode) {
    model.set_step_mode(mode);
}

/// Check all participating layers before changing the first one.
pub fn try_set_step_mode(
    model: &mut dyn crate::nn::Module,
    mode: crate::nn::StepMode,
) -> Result<()> {
    fn check(model: &mut dyn crate::nn::Module, mode: crate::nn::StepMode) -> Result<()> {
        if !model.supports_step_mode(mode) {
            return Err(Error::InvalidArgument(format!(
                "{} does not support {mode:?} execution",
                model.module_type_name()
            )));
        }
        let mut result = Ok(());
        model.visit_step_children(&mut |m| {
            if result.is_ok() {
                result = check(m, mode)
            }
        });
        result
    }
    check(model, mode)?;
    model.set_step_mode(mode);
    Ok(())
}

pub fn threshold_margin(
    labels: &Tensor,
    training: bool,
    base: f64,
    negative: f64,
    positive: f64,
) -> Result<Tensor> {
    if ![base, negative, positive].iter().all(|v| v.is_finite())
        || labels.data().iter().any(|&x| x != 0. && x != 1.)
    {
        return Err(invalid());
    }
    let dtype = if labels.dtype().is_floating() {
        labels.dtype()
    } else {
        DType::F64
    };
    let values = labels
        .data()
        .into_iter()
        .map(|x| {
            if !training {
                base
            } else if x == 1. {
                positive
            } else {
                negative
            }
        })
        .collect::<Vec<_>>();
    if values.iter().any(|&v| !dtype.can_represent_finite(v)) {
        return Err(invalid());
    }
    Tensor::new_with_dtype(values, labels.shape(), dtype)
}

#[derive(Debug, Clone, Copy)]
pub enum Kernel {
    Linear,
    Polynomial(u32),
    Sigmoid(f64),
    Gaussian(f64),
}
#[derive(Debug, Clone, Copy)]
pub enum SimilarityLoss {
    Mse,
    L1,
    Bce,
}

pub fn kernel_dot_product(x: &Tensor, y: &Tensor, kernel: Kernel) -> Result<Tensor> {
    if x.ndim() != 2
        || y.ndim() != 2
        || x.shape()[1] != y.shape()[1]
        || x.numel() == 0
        || y.numel() == 0
        || !x.dtype().is_floating()
        || x.dtype() != y.dtype()
    {
        return Err(invalid());
    }
    let dot = x.matmul(&y.transpose(0, 1)?)?;
    match kernel {
        Kernel::Linear => Ok(dot),
        Kernel::Polynomial(d) if d >= 1 => dot.powf(d as f64),
        Kernel::Sigmoid(a) if a.is_finite() => dot.scale(a)?.sigmoid(),
        Kernel::Gaussian(sigma)
            if sigma > 0. && sigma.is_finite() && (-0.5 / sigma / sigma).is_finite() =>
        {
            let d = x
                .square()?
                .sum_dim(1, true)?
                .add(&y.square()?.sum_dim(1, false)?)?
                .sub(&dot.scale(2.)?)?;
            d.clamp(0., f64::INFINITY)?
                .scale(-0.5 / sigma / sigma)?
                .exp()
        }
        _ => Err(invalid()),
    }
}

/// Compare pairwise similarities of batch-first spike trains and multi-hot labels.
pub fn spike_similar_loss(
    spikes: &Tensor,
    labels: &Tensor,
    kernel: Kernel,
    kind: SimilarityLoss,
) -> Result<Tensor> {
    let shape = spikes.shape();
    if shape.len() < 2
        || shape.contains(&0)
        || labels.ndim() != 2
        || labels.shape()[0] != shape[0]
        || labels.numel() == 0
        || labels.data().iter().any(|&x| x != 0. && x != 1.)
    {
        return Err(invalid());
    }
    let x = spikes.reshape(&[shape[0], spikes.numel() / shape[0]])?;
    let x = if matches!(x.dtype(), DType::BF16 | DType::F16) {
        x.to_dtype(DType::F32)?
    } else {
        x
    };
    let mut sim = kernel_dot_product(&x, &x, kernel)?;
    if matches!(kernel, Kernel::Linear) {
        let norms = x.norm(2., 1, true)?;
        sim = sim.div(&norms.matmul(&norms.transpose(0, 1)?)?.add_scalar(1e-8)?)?;
    }
    let labels = labels.to_dtype(x.dtype())?;
    let target = labels.matmul(&labels.transpose(0, 1)?)?.clamp(0., 1.)?;
    match kind {
        SimilarityLoss::Mse => loss::mse(&sim, &target),
        SimilarityLoss::L1 => sim.sub(&target)?.abs()?.mean(),
        SimilarityLoss::Bce => {
            // The rounded dot product can slightly exceed the product of the norms.
            if matches!(kernel, Kernel::Linear) {
                sim = sim.clamp(f64::NEG_INFINITY, 1.)?;
            }
            loss::binary_cross_entropy(&sim, &target, None, loss::Reduction::Mean)
        }
    }
}

/// Mean firing-rate MSE with separate target rates for true and false classes.
#[derive(Debug, Clone, Copy)]
pub struct RateMse {
    pub layout: TemporalCrossEntropy,
    pub on: f64,
    pub off: f64,
}
impl Criterion for RateMse {
    fn forward(&self, x: &Tensor, target: &Tensor) -> Result<Tensor> {
        if x.ndim() != 3
            || x.numel() == 0
            || !x.dtype().is_floating()
            || !self.on.is_finite()
            || !self.off.is_finite()
        {
            return Err(invalid());
        }
        let axis = if matches!(self.layout, TemporalCrossEntropy::BatchFirst) {
            1
        } else {
            0
        };
        let rates = x.mean_dim(axis, false)?;
        let y = redundant_one_hot(target, x.shape()[2], 1)?
            .scale(self.on - self.off)?
            .add_scalar(self.off)?
            .to_dtype(rates.dtype())?;
        if y.shape() != rates.shape() {
            return Err(invalid());
        }
        loss::mse(&rates, &y)
    }
}

/// Split time-major input, carrying explicit state and optionally truncating BPTT.
pub fn chunk_forward<S>(
    input: &Tensor,
    chunk: usize,
    initial: Option<S>,
    mut forward: impl FnMut(&Tensor, Option<&S>) -> Result<(Tensor, S)>,
    mut boundary: impl FnMut(S) -> S,
) -> Result<(Tensor, S)> {
    if input.ndim() == 0 || input.numel() == 0 || chunk == 0 {
        return Err(invalid());
    }
    let steps = input.shape()[0];
    let mut state = initial;
    let parts = steps.div_ceil(chunk);
    let mut outputs = Vec::with_capacity(parts);
    forward::visit(input, 0, steps, Some(chunk), &mut |part| {
        let len = part.shape()[0];
        let (y, s) = forward(part, state.as_ref())?;
        if y.shape().first() != Some(&len) {
            return Err(invalid());
        }
        outputs.push(y);
        state = Some(if outputs.len() == parts {
            s
        } else {
            boundary(s)
        });
        Ok(())
    })?;
    Ok((Tensor::concat(&outputs, 0)?, state.ok_or_else(invalid)?))
}

/// Expand each time-major count to consecutive binary slots with a mean-gradient STE.
pub fn spike_count_to_binary(x: &Tensor, slots: usize) -> Result<Tensor> {
    let mut shape = x.shape();
    if shape.is_empty() || shape.contains(&0) || slots == 0 || !x.dtype().is_floating() {
        return Err(invalid());
    }
    let t = shape[0];
    shape[0] = t.checked_mul(slots).ok_or_else(invalid)?;
    let width = x.numel() / t;
    let size = x.numel().checked_mul(slots).ok_or_else(invalid)?;
    if detached_f32(x) && slots <= 1 << 24 {
        return x.cpu_read(
            |values| {
                check_finite(values)?;
                Tensor::cpu_collect_f32(shape, |out| {
                    for frame in values.chunks_exact(width) {
                        for slot in 0..slots {
                            out.extend(frame.iter().map(|&v| f32::from(v > slot as f32)));
                        }
                    }
                })
            },
            |_| unreachable!(),
        )?;
    }
    let mut data = Vec::new();
    data.try_reserve_exact(size).map_err(|_| invalid())?;
    let counts = x.data();
    if counts.iter().any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    for frame in counts.chunks_exact(width) {
        for slot in 0..slots {
            data.extend(frame.iter().map(|v| f64::from(*v > slot as f64)))
        }
    }
    Tensor::operation_with_graph(
        data,
        shape,
        vec![x.clone()],
        move |g| {
            let mut dx = vec![0.; width * t];
            for (i, frame) in g.chunks_exact(slots * width).enumerate() {
                for slot in frame.chunks_exact(width) {
                    for (d, s) in dx[i * width..].iter_mut().zip(slot) {
                        *d += *s
                    }
                }
            }
            for v in &mut dx {
                *v /= slots as f64
            }
            Ok(vec![dx])
        },
        move |g| Ok(vec![temporal_bin_sum(g, slots)?.scale(1. / slots as f64)?]),
    )
}

/// Sum consecutive time-major slots. A short final bin is padded with zeros.
pub fn temporal_bin_sum(x: &Tensor, slots: usize) -> Result<Tensor> {
    let mut shape = x.shape();
    if shape.is_empty() || shape.contains(&0) || slots == 0 || !x.dtype().is_floating() {
        return Err(invalid());
    }
    let t = shape[0];
    if slots >= t {
        return x.sum_dim(0, true);
    }
    if detached_f32(x) {
        let width = x.numel() / t;
        shape[0] = t.div_ceil(slots);
        return x.cpu_read(
            |values| {
                Tensor::cpu_collect_f32(shape, |out| {
                    let mut sums = vec![0f64; width];
                    for block in values.chunks(width * slots) {
                        sums.fill(0.);
                        for row in block.chunks_exact(width) {
                            for (v, &x) in sums.iter_mut().zip(row) {
                                *v += f64::from(x);
                            }
                        }
                        out.extend(sums.iter().map(|&v| v as f32));
                    }
                })
            },
            |_| unreachable!(),
        )?;
    }
    let pad = (slots - t % slots) % slots;
    let data = if pad > 0 {
        shape[0] = pad;
        Tensor::concat(&[x.clone(), Tensor::full(&shape, 0., x.dtype())?], 0)?
    } else {
        x.clone()
    };
    shape[0] = t.div_ceil(slots);
    shape.insert(1, slots);
    data.reshape(&shape)?.sum_dim(1, false)
}
