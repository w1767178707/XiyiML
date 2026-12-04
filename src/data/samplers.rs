use super::*;

#[derive(Clone, Debug)]
pub struct SubsetRandomSampler {
    pub indices: Vec<usize>,
}
impl SubsetRandomSampler {
    pub fn new(indices: Vec<usize>) -> Self {
        Self { indices }
    }
}
impl Sampler for SubsetRandomSampler {
    fn sample(&self, length: usize, rng: &mut Rng) -> Result<Vec<usize>> {
        if self.indices.iter().any(|&i| i >= length) {
            return Err(Error::InvalidArgument(
                "subset sampler index out of range".into(),
            ));
        }
        let mut indices = self.indices.clone();
        rng.shuffle(&mut indices);
        Ok(indices)
    }
}

#[derive(Clone, Debug)]
pub struct WeightedRandomSampler {
    weights: Vec<f64>,
    num_samples: usize,
    replacement: bool,
}
impl WeightedRandomSampler {
    pub fn new(weights: Vec<f64>, num_samples: usize, replacement: bool) -> Result<Self> {
        let result = Self {
            weights,
            num_samples,
            replacement,
        };
        result.validate()?;
        Ok(result)
    }
    fn validate(&self) -> Result<()> {
        index_budget(self.num_samples)?;
        let positive = self.weights.iter().filter(|&&v| v > 0.0).count();
        if self.num_samples == 0
            || self.weights.is_empty()
            || self.weights.iter().any(|v| !v.is_finite() || *v < 0.0)
            || positive == 0
            || !self.replacement && self.num_samples > positive
        {
            return Err(Error::InvalidArgument("weighted sampling needs finite nonnegative weights, a positive sample count and enough positive weights without replacement".into()));
        }
        Ok(())
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }
    pub fn replacement(&self) -> bool {
        self.replacement
    }
}
impl Sampler for WeightedRandomSampler {
    fn sample(&self, length: usize, rng: &mut Rng) -> Result<Vec<usize>> {
        self.validate()?;
        if self.weights.len() != length {
            return Err(Error::InvalidArgument(
                "weight count must match dataset length".into(),
            ));
        }
        let mut candidate = rng.clone();
        let indices = if self.replacement {
            let scale = self.weights.iter().copied().fold(0.0f64, f64::max);
            let mut cumulative = Vec::with_capacity(length);
            let mut sum = 0.0;
            for &weight in &self.weights {
                sum += weight / scale;
                cumulative.push(sum);
            }
            let last = self
                .weights
                .iter()
                .rposition(|&w| w > 0.0)
                .expect("validated positive weights");
            (0..self.num_samples)
                .map(|_| {
                    let value = candidate.uniform() * sum;
                    cumulative.partition_point(|&v| v <= value).min(last)
                })
                .collect()
        } else {
            // Exponential races in log space avoid overflow for tiny/large weights.
            let mut keys: Vec<_> = self
                .weights
                .iter()
                .enumerate()
                .filter(|(_, w)| **w > 0.0)
                .map(|(i, &w)| {
                    let exponential = -(1.0 - candidate.uniform()).ln();
                    (exponential.ln() - w.ln(), i)
                })
                .collect();
            keys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            keys.into_iter()
                .take(self.num_samples)
                .map(|(_, i)| i)
                .collect()
        };
        *rng = candidate;
        Ok(indices)
    }
}

/// Deterministic rank partitioning only; does not perform interprocess training
/// or communication. Call set_epoch to obtain another reproducible shuffle.
#[derive(Clone, Debug)]
pub struct DistributedSampler {
    pub num_replicas: usize,
    pub rank: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub drop_last: bool,
    epoch: u64,
}
impl DistributedSampler {
    pub fn new(
        num_replicas: usize,
        rank: usize,
        shuffle: bool,
        seed: u64,
        drop_last: bool,
    ) -> Result<Self> {
        if num_replicas == 0 || rank >= num_replicas {
            return Err(Error::InvalidArgument(
                "distributed sampler requires positive replicas and rank < replicas".into(),
            ));
        }
        Ok(Self {
            num_replicas,
            rank,
            shuffle,
            seed,
            drop_last,
            epoch: 0,
        })
    }
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}
impl Sampler for DistributedSampler {
    fn sample(&self, length: usize, _rng: &mut Rng) -> Result<Vec<usize>> {
        if self.num_replicas == 0 || self.rank >= self.num_replicas {
            return Err(Error::InvalidArgument(
                "invalid distributed sampler rank/replicas".into(),
            ));
        }
        let count = if self.drop_last {
            length / self.num_replicas
        } else {
            length.div_ceil(self.num_replicas)
        };
        let total = count
            .checked_mul(self.num_replicas)
            .ok_or_else(|| Error::InvalidShape("distributed sampler size overflow".into()))?;
        index_budget(length)?;
        index_budget(total)?;
        let mut indices: Vec<_> = (0..length).collect();
        if self.shuffle {
            Rng::new(self.seed.wrapping_add(self.epoch)).shuffle(&mut indices);
        }
        if total > length {
            for i in length..total {
                indices.push(indices[(i - length) % length]);
            }
        }
        indices.truncate(total);
        Ok(indices
            .into_iter()
            .skip(self.rank)
            .step_by(self.num_replicas)
            .collect())
    }
}

#[derive(Clone, Debug)]
pub struct BatchSampler<S: Sampler> {
    sampler: S,
    batch_size: usize,
    drop_last: bool,
}
impl<S: Sampler> BatchSampler<S> {
    pub fn new(sampler: S, batch_size: usize, drop_last: bool) -> Result<Self> {
        if batch_size == 0 {
            return Err(Error::InvalidArgument(
                "batch sampler size must be positive".into(),
            ));
        }
        Ok(Self {
            sampler,
            batch_size,
            drop_last,
        })
    }
    pub fn sampler(&self) -> &S {
        &self.sampler
    }
    pub fn sample_batches(&self, length: usize, rng: &mut Rng) -> Result<Vec<Vec<usize>>> {
        let indices = self.sampler.sample(length, rng)?;
        Ok(indices
            .chunks(self.batch_size)
            .filter(|b| !self.drop_last || b.len() == self.batch_size)
            .map(<[usize]>::to_vec)
            .collect())
    }
}
