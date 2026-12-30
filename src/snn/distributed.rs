//! Temporal and channel parallelism over ordered CPU process groups.
//! All ranks must call matching collectives, including backward, in the same order.

use crate::{Error, Result, Tensor, nn::CpuProcessGroup};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn agree<T>(group: &CpuProcessGroup, tag: &str, local: Result<T>) -> Result<T> {
    if group.world_size() > 1
        && group.all_reduce_sum_tagged(tag, &[f64::from(local.is_err())])?[0] != 0.
    {
        return local.and_then(|_| Err(invalid("another rank rejected the operation")));
    }
    local
}

fn synchronized<T>(group: Option<&CpuProcessGroup>, tag: &str, r: Result<T>) -> Result<T> {
    match group {
        Some(g) => agree(g, tag, r),
        None => r,
    }
}

/// Pack `[T,B,S,H]` as contiguous `[S,T*B,H]` without folding the token axis.
pub fn pack_time_batch(x: &Tensor) -> Result<Tensor> {
    let [t, b, s, h] = x.shape()[..] else {
        return Err(invalid("expected [T,B,S,H]"));
    };
    let n = t
        .checked_mul(b)
        .ok_or_else(|| invalid("time-batch product overflow"))?;
    Ok(x.permute(&[2, 0, 1, 3])?.reshape(&[s, n, h])?.contiguous())
}
/// Unpack `[S,T*B,H]` into `[T,B,S,H]`.
pub fn unpack_time_batch(x: &Tensor, time_steps: usize) -> Result<Tensor> {
    let [s, n, h] = x.shape()[..] else {
        return Err(invalid("expected [S,T*B,H]"));
    };
    if time_steps == 0 || !n.is_multiple_of(time_steps) {
        return Err(invalid("time_steps must divide the folded batch"));
    }
    x.reshape(&[s, time_steps, n / time_steps, h])?
        .permute(&[1, 2, 0, 3])
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeReduction {
    Sum,
    Mean,
}

/// Reduce `[T*B,...]` to `[B,...]` preserving the order of examples.
pub fn reduce_time_batch(
    x: &Tensor,
    time_steps: usize,
    reduction: TimeReduction,
) -> Result<Tensor> {
    let shape = x.shape();
    if time_steps == 0
        || shape.is_empty()
        || !shape[0].is_multiple_of(time_steps)
        || !x.dtype().is_floating()
    {
        return Err(invalid(
            "expected a floating folded batch divisible by time_steps",
        ));
    }
    let t = x.reshape(&[&[time_steps, shape[0] / time_steps][..], &shape[1..]].concat())?;
    match reduction {
        TimeReduction::Sum => t.sum_dim(0, false),
        TimeReduction::Mean => t.mean_dim(0, false),
    }
}

/// Evaluate a complete window from reset with private buffers and RNG. Requires
/// the module's functional forward to implement fresh-window semantics.
pub fn run_functional_sequence(model: &dyn crate::nn::Module, x: &Tensor) -> Result<Tensor> {
    Ok(crate::func::functional_call_with_rng(
        model,
        &Default::default(),
        x,
        false,
        &model.rng_states(),
    )?
    .output)
}

/// Partition all items into ordered contiguous ranges, assigning one extra item
/// to each lower rank until the remainder is exhausted.
pub fn shard_range(total: usize, rank: usize, world: usize) -> Result<std::ops::Range<usize>> {
    if rank >= world {
        return Err(invalid("rank must be below world size"));
    }
    let width = total / world;
    let start = rank * width + rank.min(total % world);
    Ok(start..start + width + usize::from(rank < total % world))
}

// A replicated loss has one logical gradient. Forward sums sharded
// contributions, backward passes that gradient to each contributing rank.
fn sum_shards(x: &Tensor, group: &CpuProcessGroup, tag: &str) -> Result<Tensor> {
    if group.world_size() == 1 {
        return Ok(x.clone());
    }
    let label = format!("{tag}/{:?}/{:?}", x.dtype(), x.shape());
    let data = group.all_reduce_sum_tagged(&label, &x.data())?;
    let group = group.clone();
    Tensor::operation_with_graph(
        data,
        x.shape(),
        vec![x.clone()],
        |g| Ok(vec![g.to_vec()]),
        move |g| Ok(vec![replicate(g, &group, "sum/vjp")?]),
    )
}

// Replicated inputs need the sum of partial gradients from every shard.
fn replicate(x: &Tensor, group: &CpuProcessGroup, tag: &str) -> Result<Tensor> {
    if group.world_size() == 1 || !crate::is_grad_enabled() || !x.requires_grad() {
        return Ok(x.clone());
    }
    let label = format!("{tag}/{:?}/{:?}", x.dtype(), x.shape());
    let backward = group.clone();
    let graph = group.clone();
    Tensor::operation_with_graph(
        x.data(),
        x.shape(),
        vec![x.clone()],
        move |g| Ok(vec![backward.all_reduce_sum_tagged(&label, g)?]),
        move |g| Ok(vec![sum_shards(g, &graph, "replicate/vjp")?]),
    )
}

/// Evaluate independent, possibly uneven, time windows concurrently and gather
/// the complete time-major output on every rank. All ranks supply identical
/// input, parameters and a matching differentiable graph. Use the same loss
/// on every rank. Input and explicit parameter gradients are summed once.
/// Recurrent dependencies crossing a boundary require a state-carrying scan
/// such as [`super::functional::chunk_forward`] instead.
pub fn parallel_sequence(
    group: &CpuProcessGroup,
    sequence: &Tensor,
    parameters: &[Tensor],
    apply: impl FnOnce(&Tensor, &[Tensor]) -> Result<Tensor>,
) -> Result<Tensor> {
    let shape = sequence.shape();
    let steps = shape.first().copied().unwrap_or(0);
    let part = shard_range(steps, group.rank(), group.world_size())?;
    let schema = |x: &Tensor| (x.shape(), x.dtype(), x.requires_grad());
    let label = format!(
        "temporal/{:?}/{:?}/{:?}",
        crate::is_grad_enabled(),
        schema(sequence),
        parameters.iter().map(schema).collect::<Vec<_>>()
    );
    let local = (|| {
        if sequence.numel() == 0 || !sequence.dtype().is_floating() || steps < group.world_size() {
            return Err(invalid(
                "expected a floating sequence with at least one frame per rank",
            ));
        }
        let x = replicate(sequence, group, "temporal/input")?.narrow(0, part.start, part.len())?;
        let p = parameters
            .iter()
            .enumerate()
            .map(|(i, v)| replicate(v, group, &format!("temporal/param/{i}")))
            .collect::<Result<Vec<_>>>()?;
        let y = apply(&x, &p)?;
        if !y.dtype().is_floating() || y.numel() == 0 || y.shape().first() != Some(&part.len()) {
            return Err(invalid(
                "temporal output must preserve the number of frames",
            ));
        }
        Ok(y)
    })();
    let y = agree(group, &label, local)?;
    if group.world_size() == 1 {
        return Ok(y);
    }
    let mut full = y.shape();
    full[0] = steps;
    let width = y.numel() / part.len();
    let mut data = vec![
        0.;
        steps
            .checked_mul(width)
            .ok_or_else(|| invalid("output size overflow"))?
    ];
    let start = part.start * width;
    let len = y.numel();
    data[start..start + len].copy_from_slice(&y.data());
    let out = group.all_reduce_sum_tagged(
        &format!(
            "temporal/gather/{full:?}/{:?}/{}",
            y.dtype(),
            y.requires_grad()
        ),
        &data,
    )?;
    let graph = group.clone();
    Tensor::operation_with_graph(
        out,
        full,
        vec![y],
        move |g| Ok(vec![g[start..start + len].to_vec()]),
        move |g| {
            Ok(vec![replicate(g, &graph, "temporal/gather/vjp")?.narrow(
                0,
                part.start,
                part.len(),
            )?])
        },
    )
}
mod channel;
mod launch;
pub use channel::{ChannelMode, ChannelShardBatchNorm, ChannelShardConv};
pub use launch::{TcpRank, local_ranks, run_schedule};
mod planning;
pub use planning::{
    Objective, RankSchedule, Topology, TrainingPlan, TrainingShape, TransformerShape, plan_training,
};
mod language;
mod metrics;
mod vision;
pub use language::{
    DistributedLanguage, LanguageBatch, LanguageDecoder, LanguageModelConfig, LanguageRequest,
    LanguageUpdate, ParallelLanguage, ParallelLanguageUpdate,
};
pub use metrics::{LanguageMetrics, LossTotals, language_metrics};
pub use vision::{Classification, ClassificationMetrics, ImageLayout, classification_logits};
