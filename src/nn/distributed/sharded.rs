//! Bucketed reduce-scatter, local optimizer state, and parameter all-gather.
use super::{CollectiveRun, CpuProcessGroup, Module, agree, named_trainable, schema, synchronize};
use crate::{
    Error, Result, Tensor,
    optim::{Adam, AdamConfig, Optimizer, Sgd, SgdConfig},
    tensor::ContiguousUpdate,
};
use std::{collections::HashSet, ops::Range};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn copy_range(t: &Tensor, start: usize, dst: &mut [f64]) {
    let end = start + dst.len();
    if t.dtype() == crate::DType::F32 {
        t.with_f32_data(|xs| {
            for (a, b) in dst.iter_mut().zip(&xs[start..end]) {
                *a = f64::from(*b);
            }
        });
    } else {
        t.with_f64_data(|xs| dst.copy_from_slice(&xs[start..end]));
    }
}

#[derive(Debug)]
struct Piece {
    parameter: usize,
    offset: usize,
    bucket: Range<usize>,
}

#[derive(Debug)]
struct Bucket {
    pieces: Vec<Piece>,
    width: usize,
    // Parameter boundaries inside this rank's chunk preserve independent
    // per-parameter steps, including parameters unused by every rank.
    owned: Vec<(usize, Range<usize>)>,
}

/// Owner-computes SGD or Adam. Model parameters remain available in full
/// for forward and backward. Each rank keeps only its own optimizer leaves
/// and moments, even when a single large matrix spans many ranks.
///
/// Construct on all ranks before training. Rank zero supplies the initial
/// weights. Use local mean losses and call [`Self::step`] once per update,
/// without an additional DDP gradient synchronization. Rebuild after changing
/// weights or trainability externally.
#[derive(Debug)]
pub struct ShardedOptimizer {
    group: CpuProcessGroup,
    params: Vec<Tensor>,
    versions: Vec<u64>,
    buckets: Vec<Bucket>,
    local: Option<Box<dyn Optimizer>>,
    learning_rate: f64,
    step: u64,
}

impl ShardedOptimizer {
    /// `bucket_elements` counts scalar elements across all ranks. Each bucket
    /// is padded to a multiple of the world size for communication only.
    pub fn adam(
        module: &(impl Module + ?Sized),
        group: CpuProcessGroup,
        config: AdamConfig,
        bucket_elements: usize,
    ) -> Result<Self> {
        Self::build(
            module,
            group,
            bucket_elements,
            format!("adam/{config:?}"),
            config.learning_rate,
            |p| Ok(Box::new(Adam::with_config(p, config)?)),
        )
    }

    /// Shard SGD parameters and optional momentum, using the native CPU optimizer.
    pub fn sgd(
        module: &(impl Module + ?Sized),
        group: CpuProcessGroup,
        config: SgdConfig,
        bucket_elements: usize,
    ) -> Result<Self> {
        Self::build(
            module,
            group,
            bucket_elements,
            format!("sgd/{config:?}"),
            config.learning_rate,
            |p| Ok(Box::new(Sgd::with_config(p, config)?)),
        )
    }

    fn build(
        module: &(impl Module + ?Sized),
        group: CpuProcessGroup,
        bucket_elements: usize,
        config: String,
        learning_rate: f64,
        make: impl FnOnce(Vec<Tensor>) -> Result<Box<dyn Optimizer>>,
    ) -> Result<Self> {
        let guard = CollectiveRun::new(Some(&group));
        let world = group.world_size();
        let capacity = bucket_elements
            .div_ceil(world)
            .checked_mul(world)
            .filter(|&n| n != 0 && n <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid("invalid optimizer bucket size"))?;
        let named = module.named_parameters();
        let trainable = named_trainable(module, &named)?;
        let mut storages = HashSet::new();
        if trainable.is_empty()
            || trainable.iter().any(|(_, p)| {
                !p.can_swap_update() || p.numel() == 0 || !storages.insert(p.storage_id())
            })
        {
            return Err(invalid(
                "sharding requires independent, nonempty contiguous F32/F64 parameter leaves",
            ));
        }
        let tag = format!("shard/init/{config}/{capacity}/{}", schema(&trainable));
        synchronize(
            &group,
            &tag,
            named.into_iter().chain(module.named_buffers()).collect(),
            module,
        )?;
        let params: Vec<_> = trainable.into_iter().map(|(_, p)| p).collect();
        let mut buckets = Vec::new();
        let mut used = 0;
        for (parameter, p) in params.iter().enumerate() {
            let mut offset = 0;
            while offset < p.numel() {
                if used == 0 {
                    buckets.push(Bucket {
                        pieces: vec![],
                        width: 0,
                        owned: vec![],
                    });
                }
                let len = (p.numel() - offset).min(capacity - used);
                let b = buckets.last_mut().unwrap();
                b.pieces.push(Piece {
                    parameter,
                    offset,
                    bucket: used..used + len,
                });
                used += len;
                offset += len;
                b.width = used.div_ceil(world);
                if used == capacity {
                    used = 0;
                }
            }
        }
        let mut shards = Vec::new();
        for b in &mut buckets {
            let start = b.width * group.rank();
            for part in &b.pieces {
                let left = part.bucket.start.max(start);
                let right = part.bucket.end.min(start + b.width);
                if left >= right {
                    continue;
                }
                let offset = part.offset + (left - part.bucket.start);
                let leaf = params[part.parameter]
                    .detach()
                    .flatten()?
                    .narrow(0, offset, right - left)?
                    .copy();
                leaf.set_requires_grad(true)?;
                shards.push(leaf);
                b.owned.push((part.parameter, left - start..right - start));
            }
        }
        // A rank may have no owned elements for a tiny model.
        let local = agree(
            Some(&group),
            "shard/bind",
            if shards.is_empty() {
                Ok(None)
            } else {
                make(shards).map(Some)
            },
        )?;
        guard.finish(Ok(Self {
            group,
            versions: params.iter().map(Tensor::version).collect(),
            params,
            buckets,
            local,
            learning_rate,
            step: 0,
        }))
    }

    pub fn process_group(&self) -> &CpuProcessGroup {
        &self.group
    }
    /// Trainable CPU leaves in the order accepted by [`Self::step_with_gradients`].
    pub fn parameters(&self) -> &[Tensor] {
        &self.params
    }
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
    /// Number of actual parameter elements owned here, excluding padding.
    pub fn local_elements(&self) -> usize {
        self.local
            .as_ref()
            .map_or(0, |o| o.parameters().iter().map(Tensor::numel).sum())
    }
    pub fn steps(&self) -> u64 {
        self.step
    }
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        if !lr.is_finite() || lr < 0. {
            return Err(invalid("invalid learning rate"));
        }
        if let Some(opt) = &mut self.local {
            opt.set_learning_rate(lr)?;
        }
        self.learning_rate = lr;
        Ok(())
    }

    /// Reduce the local mean-loss gradients, weighting each rank by sample count.
    pub fn step(&mut self, local_examples: usize) -> Result<()> {
        self.update(local_examples, None)
    }

    /// Like [`Self::step`], using supplied mean gradients without touching CPU
    /// leaf gradients. An absent local contribution is treated as zero. A
    /// parameter unused globally skips momentum, decay and its local step.
    pub fn step_with_gradients(
        &mut self,
        local_examples: usize,
        gradients: &[Option<Tensor>],
    ) -> Result<()> {
        self.update(local_examples, Some(gradients))
    }

    fn update(&mut self, samples: usize, gradients: Option<&[Option<Tensor>]>) -> Result<()> {
        let guard = CollectiveRun::new(Some(&self.group));
        if samples == 0
            || samples as u64 > (1 << 53)
            || gradients.is_some_and(|g| g.len() != self.params.len())
        {
            return Err(invalid(
                "expected a positive exact sample count and matching gradient slots",
            ));
        }
        let mut counts = vec![samples as f64];
        for (i, p) in self.params.iter().enumerate() {
            if p.version() != self.versions[i] || !p.requires_grad() {
                return Err(invalid("sharded model was modified outside the optimizer"));
            }
            let used = if let Some(g) = gradients {
                if g[i]
                    .as_ref()
                    .is_some_and(|x| x.shape_ref() != p.shape_ref() || x.dtype() != p.dtype())
                {
                    return Err(invalid("sharded gradient shape or dtype mismatch"));
                }
                g[i].is_some()
            } else {
                p.grad_slice().is_some()
            };
            counts.push(f64::from(used));
        }
        let tag = format!("shard/{}/{}", self.step, self.learning_rate.to_bits());
        let totals = self.group.sum(&tag, &counts)?;
        let active = &totals[1..];
        let weight = samples as f64 / totals[0];
        let mut leaves = self
            .local
            .as_ref()
            .map_or(&[][..], |o| o.parameters())
            .iter();
        let mut flat = Vec::new();
        for bucket in &self.buckets {
            flat.clear();
            flat.resize(bucket.width * self.group.world_size(), 0.);
            for piece in &bucket.pieces {
                let i = piece.parameter;
                let dst = &mut flat[piece.bucket.clone()];
                let start = piece.offset;
                if let Some(gradients) = gradients {
                    if let Some(g) = &gradients[i] {
                        copy_range(g, start, dst);
                    }
                } else if let Some(g) = self.params[i].grad_slice() {
                    dst.copy_from_slice(&g[start..start + dst.len()]);
                }
                for v in dst {
                    *v *= weight;
                }
            }
            let chunk = self.group.reduce_scatter_sum("shard/grad", &flat)?;
            for (i, range) in &bucket.owned {
                let p = leaves.next().unwrap();
                if active[*i] != 0. {
                    p.set_grad(chunk[range.clone()].to_vec())?;
                } else {
                    p.zero_grad();
                }
            }
        }
        // The optimizer's native probe rolls back both weights and moments
        // on failure. Gather into private storage before publishing any changes.
        let mut next: Vec<_> = self
            .params
            .iter()
            .zip(active)
            .map(|(p, &used)| {
                (used != 0.).then(|| match p.dtype() {
                    crate::DType::F32 => ContiguousUpdate::F32(Vec::with_capacity(p.numel())),
                    _ => ContiguousUpdate::F64(Vec::with_capacity(p.numel())),
                })
            })
            .collect();
        let mut gather = |leaves: &[Tensor]| -> Result<()> {
            let mut leaves = leaves.iter();
            for bucket in &self.buckets {
                flat.clear();
                flat.resize(bucket.width, 0.);
                for (_, range) in &bucket.owned {
                    copy_range(leaves.next().unwrap(), 0, &mut flat[range.clone()]);
                }
                let values = self.group.all_gather("shard/values", &flat)?;
                for p in &bucket.pieces {
                    // Pieces arrive in parameter order. Accumulate directly
                    // in the native dtype for a validated storage swap.
                    let src = &values[p.bucket.clone()];
                    match &mut next[p.parameter] {
                        Some(ContiguousUpdate::F32(v)) => v.extend(src.iter().map(|&x| x as f32)),
                        Some(ContiguousUpdate::F64(v)) => v.extend_from_slice(src),
                        None => {}
                    }
                }
            }
            self.group.barrier("shard/commit")
        };
        if let Some(opt) = &mut self.local {
            opt.try_step_with_probe(&mut gather)
                .ok_or_else(|| invalid("unsupported local optimizer layout"))??;
            opt.zero_grad();
        } else {
            gather(&[])?;
        }
        for (i, values) in next.into_iter().enumerate() {
            if let Some(mut values) = values {
                values.commit(&self.params[i]);
                self.versions[i] = self.params[i].version();
            }
        }
        self.step += 1;
        guard.finish(Ok(()))
    }
}
