use super::{Result, invalid, shard_range};
use crate::DType;
use std::ops::Range;

/// Dense transformer dimensions. kv_channels=None uses hidden/heads.
/// query_groups=None uses one query group per head.
#[derive(Clone, Copy, Debug)]
pub struct TransformerShape {
    pub layers: usize,
    pub hidden: usize,
    pub ffn_hidden: usize,
    pub heads: usize,
    pub query_groups: Option<usize>,
    pub kv_channels: Option<usize>,
    pub vocab: usize,
    pub learned_positions: Option<usize>,
    pub gated: bool,
    pub rms_norm: bool,
    pub tied_embeddings: bool,
    pub dtype: DType,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainingShape {
    pub model: TransformerShape,
    pub time_steps: usize,
    pub sequence_length: usize,
    pub global_batch: usize,
    pub micro_batch: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    Throughput,
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Topology {
    pub tensor: usize,
    pub pipeline: usize,
    pub context: usize,
    pub data: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainingPlan {
    pub topology: Topology,
    pub microbatches: usize,
    pub selective_recompute: bool,
    pub checkpoint: bool,
    pub parameter_bytes: f64,
    pub activation_bytes: f64,
    shape: TrainingShape,
}

/// Contiguous layer, head and data partitions. Each context rank owns two
/// mirrored token spans to balance causal attention.
#[derive(Clone, Debug)]
pub struct RankSchedule {
    pub layers: Range<usize>,
    pub heads: Range<usize>,
    pub samples: Range<usize>,
    pub tokens: Vec<Range<usize>>,
}
impl TrainingPlan {
    pub fn estimated_bytes(&self) -> f64 {
        self.parameter_bytes + self.activation_bytes
    }
    pub fn schedule(&self, rank: usize, microbatch: usize) -> Result<RankSchedule> {
        let p = self.topology;
        let c = self.shape;
        if [p.tensor, p.pipeline, p.context, p.data].contains(&0)
            || !c.model.heads.is_multiple_of(p.tensor)
            || !c.model.layers.is_multiple_of(p.pipeline)
            || !c.sequence_length.is_multiple_of(p.context)
            || (p.context > 1 && !(c.sequence_length / p.context).is_multiple_of(2))
            || c.micro_batch
                .checked_mul(p.data)
                .and_then(|v| v.checked_mul(self.microbatches))
                != Some(c.global_batch)
        {
            return Err(invalid("invalid topology or microbatch count"));
        }
        let tp = rank % p.tensor;
        let cp = (rank / p.tensor) % p.context;
        let dp = (rank / p.tensor / p.context) % p.data;
        let pp = rank / p.tensor / p.context / p.data;
        if pp >= p.pipeline || microbatch >= self.microbatches {
            return Err(invalid("rank or microbatch out of range"));
        }
        let offset = (microbatch * p.data + dp) * c.micro_batch;
        let tokens = if p.context == 1 {
            std::iter::once(0..c.sequence_length).collect()
        } else {
            let n = 2 * p.context;
            vec![
                shard_range(c.sequence_length, cp, n)?,
                shard_range(c.sequence_length, n - 1 - cp, n)?,
            ]
        };
        Ok(RankSchedule {
            layers: shard_range(c.model.layers, pp, p.pipeline)?,
            heads: shard_range(c.model.heads, tp, p.tensor)?,
            samples: offset..offset + c.micro_batch,
            tokens,
        })
    }
}

fn common_divisors(mut n: usize, mut size: usize) -> Vec<usize> {
    while size != 0 {
        (n, size) = (size, n % size);
    }
    let mut result = Vec::new();
    for a in 1..=n.isqrt() {
        if n.is_multiple_of(a) {
            result.push(a);
            if a != n / a {
                result.push(n / a);
            }
        }
    }
    result
}

impl TrainingShape {
    fn validate(&self) -> Result<()> {
        let m = self.model;
        if [
            self.time_steps,
            self.sequence_length,
            self.global_batch,
            self.micro_batch,
            m.layers,
            m.hidden,
            m.ffn_hidden,
            m.heads,
            m.query_groups.unwrap_or(m.heads),
            m.vocab,
        ]
        .contains(&0)
            || m.kv_channels == Some(0)
            || (m.kv_channels.is_none() && !m.hidden.is_multiple_of(m.heads))
            || !m.heads.is_multiple_of(m.query_groups.unwrap_or(m.heads))
            || m.learned_positions
                .is_some_and(|v| v < self.sequence_length)
            || !m.dtype.is_floating()
        {
            return Err(invalid(
                "invalid transformer dimensions, precision or temporal batch",
            ));
        }
        Ok(())
    }
    fn estimate(&self, p: Topology, recompute: bool) -> (f64, f64) {
        let m = self.model;
        let (tp, pp, cp) = (p.tensor as f64, p.pipeline as f64, p.context as f64);
        let (h, f, l, v) = (
            m.hidden as f64,
            m.ffn_hidden as f64,
            m.layers as f64,
            m.vocab as f64,
        );
        let q = m.kv_channels.unwrap_or(m.hidden / m.heads) as f64;
        let attention = 2. * h * q * (m.heads as f64 + m.query_groups.unwrap_or(m.heads) as f64);
        let mlp = h * f * if m.gated { 3. } else { 2. };
        let norm = h * if m.rms_norm { 2. } else { 4. };
        let embedding = h * v / tp;
        let input = embedding + h * m.learned_positions.unwrap_or(0) as f64;
        let extra = if p.pipeline == 1 {
            input + norm / 2. + if m.tied_embeddings { 0. } else { embedding }
        } else {
            input.max(embedding + norm / 2.)
        };
        let shard = p.data as f64 * cp;
        let bytes = match m.dtype {
            DType::F16 => 4. + 16. / shard,
            DType::BF16 => 6. + 12. / shard,
            DType::F64 => 16. + 16. / shard,
            _ => 8. + 8. / shard,
        };
        let params = ((attention + mlp) * l / pp / tp + norm * l / pp + extra) * bytes;
        let tokens =
            self.sequence_length as f64 / cp * self.micro_batch as f64 * self.time_steps as f64;
        let mut act = if recompute {
            (18. * h + 4. * f) * l / tp
        } else {
            h * (10. + 24. / tp) * l
        };
        act += (8. + h) * pp;
        if p.pipeline == 1 {
            act += if recompute {
                4. * (h + v)
            } else {
                2. * (v / tp + h)
            };
        }
        if !recompute {
            act *= 1.05;
        }
        (params, act * tokens * (m.dtype.element_size() as f64 / 2.))
    }
}

/// Enumerate feasible tensor/pipeline/context/data factorizations. Uses the
/// SpikingJelly dense transformer memory model with sharded optimizer state,
/// extended to F64. Estimates exclude runtime workspaces and communication
/// buffers. The returned partition is a schedule, not an execution backend.
pub fn plan_training(
    shape: TrainingShape,
    world_size: usize,
    memory_bytes: usize,
    objective: Objective,
    memory_fraction: f64,
) -> Result<TrainingPlan> {
    shape.validate()?;
    if world_size == 0 || memory_bytes == 0 || !(memory_fraction > 0. && memory_fraction <= 1.) {
        return Err(invalid("invalid world size or memory budget"));
    }
    let m = shape.model;
    let q = m.query_groups.unwrap_or(m.heads);
    let budget = memory_bytes as f64 * memory_fraction;
    let mut minimum = f64::INFINITY;
    for recompute in [false, true] {
        let mut best = None;
        for tensor in common_divisors(world_size, m.heads) {
            if !q.max(tensor).is_multiple_of(q.min(tensor)) {
                continue;
            }
            for pipeline in common_divisors(world_size / tensor, m.layers) {
                for context in
                    common_divisors(world_size / tensor / pipeline, shape.sequence_length)
                {
                    if context > 1
                        && (recompute
                            || !shape.sequence_length.is_multiple_of(context)
                            || !(shape.sequence_length / context).is_multiple_of(2))
                    {
                        continue;
                    }
                    let data = world_size / tensor / pipeline / context;
                    let Some(batch) = shape.micro_batch.checked_mul(data) else {
                        continue;
                    };
                    if !shape.global_batch.is_multiple_of(batch) {
                        continue;
                    }
                    let microbatches = shape.global_batch / batch;
                    if microbatches < pipeline {
                        continue;
                    }
                    let topology = Topology {
                        tensor,
                        pipeline,
                        context,
                        data,
                    };
                    let (parameter_bytes, activation_bytes) = shape.estimate(topology, recompute);
                    let total = parameter_bytes + activation_bytes;
                    minimum = minimum.min(total);
                    if total > budget {
                        continue;
                    }
                    let score = (
                        if objective == Objective::Memory {
                            total
                        } else {
                            0.
                        },
                        pipeline,
                        context,
                        tensor,
                    );
                    if best.as_ref().is_none_or(|(key, _)| score < *key) {
                        best = Some((
                            score,
                            TrainingPlan {
                                shape,
                                topology,
                                microbatches,
                                selective_recompute: recompute,
                                checkpoint: recompute || objective == Objective::Memory,
                                parameter_bytes,
                                activation_bytes,
                            },
                        ));
                    }
                }
            }
        }
        if let Some((_, plan)) = best {
            return Ok(plan);
        }
    }
    if minimum.is_finite() {
        Err(invalid(&format!(
            "estimated minimum {minimum} bytes exceeds budget {budget}"
        )))
    } else {
        Err(invalid(
            "no topology satisfies the model and batch constraints",
        ))
    }
}
