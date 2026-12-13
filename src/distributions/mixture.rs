//! Same-family mixtures with independent component noise at expanded batches.
use super::*;

#[derive(Clone, Debug)]
pub struct MixtureSameFamily<D> {
    mixture: Categorical,
    components: D,
    batch: Vec<usize>,
    event: Vec<usize>,
}
impl<D: ExpandableDistribution> MixtureSameFamily<D> {
    pub fn new(mixture: Categorical, components: D) -> Result<Self> {
        let mut cb = components.batch_shape();
        let k = cb
            .pop()
            .ok_or_else(|| invalid("mixture components need a final category batch axis"))?;
        if k != mixture.num_categories() {
            return Err(invalid("mixture category/component counts differ"));
        }
        let batch = broadcast(&mixture.batch_shape(), &cb)?;
        let component_batch = extended(&[], &batch, &[k])?;
        let event = components.event_shape();
        let components = components.expand_batch(&component_batch)?;
        let mixture = mixture.expand_batch(&batch)?;
        Ok(Self {
            mixture,
            components,
            batch,
            event,
        })
    }
    pub fn mixture_distribution(&self) -> &Categorical {
        &self.mixture
    }
    pub fn component_distribution(&self) -> &D {
        &self.components
    }
    fn weights(&self) -> Result<Tensor> {
        let mut p = self.mixture.probs().clone();
        for _ in &self.event {
            p = p.unsqueeze(-1)?;
        }
        Ok(p)
    }
    fn axis(&self) -> isize {
        -(self.event.len() as isize) - 1
    }
}
impl<D: ExpandableDistribution> Distribution for MixtureSameFamily<D> {
    fn batch_shape(&self) -> Vec<usize> {
        self.batch.clone()
    }
    fn event_shape(&self) -> Vec<usize> {
        self.event.clone()
    }
    fn mean(&self) -> Result<Tensor> {
        self.weights()?
            .mul(&self.components.mean()?)?
            .sum_dim(self.axis(), false)
    }
    fn variance(&self) -> Result<Tensor> {
        let mean = self.mean()?.unsqueeze(self.axis())?;
        self.weights()?
            .mul(
                &self
                    .components
                    .variance()?
                    .add(&self.components.mean()?.sub(&mean)?.square()?)?,
            )?
            .sum_dim(self.axis(), false)
    }
    fn entropy(&self) -> Result<Tensor> {
        Err(invalid("mixture entropy is not generally analytic"))
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() < self.event.len() || x.shape()[x.ndim() - self.event.len()..] != self.event {
            return Err(invalid("mixture value event shape mismatch"));
        }
        self.components
            .log_prob(&x.unsqueeze(self.axis())?)?
            .add(self.mixture.logits())?
            .logsumexp(-1, false)
    }
    fn cdf(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() < self.event.len() || x.shape()[x.ndim() - self.event.len()..] != self.event {
            return Err(invalid("mixture value event shape mismatch"));
        }
        self.components
            .cdf(&x.unsqueeze(self.axis())?)?
            .mul(self.mixture.probs())?
            .sum_dim(-1, false)
    }
    fn sample(&self, s: &[usize], rng: &mut Rng) -> Result<Tensor> {
        // Both shape checks happen before RNG consumption.
        let expected = extended(s, &self.batch, &self.event)?;
        let axis = s.len() + self.batch.len();
        let draws = self.components.sample(s, rng)?;
        let mut index = self.mixture.sample(s, rng)?.unsqueeze(axis as isize)?;
        for _ in &self.event {
            index = index.unsqueeze(-1)?;
        }
        let mut shape = expected;
        shape.insert(axis, 1);
        draws
            .gather(axis as isize, &index.expand(&shape)?)?
            .squeeze(Some(axis as isize))
    }
}
impl<D: ExpandableDistribution> ExpandableDistribution for MixtureSameFamily<D> {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        let k = self.mixture.num_categories();
        Self::new(
            self.mixture.expand_batch(b)?,
            self.components.expand_batch(&extended(&[], b, &[k])?)?,
        )
    }
}
