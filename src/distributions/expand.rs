use super::*;

/// Broadcast distribution parameters to a batch shape before sampling. This
/// creates independent noise at every expanded batch position, unlike expanding
/// an already sampled tensor. Event dimensions cannot be expanded.
pub trait ExpandableDistribution: Distribution + Sized {
    fn expand_batch(&self, batch: &[usize]) -> Result<Self>;
}
impl ExpandableDistribution for Normal {
    fn expand_batch(&self, batch: &[usize]) -> Result<Self> {
        self.expand(batch)
    }
}
impl ExpandableDistribution for Uniform {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.low.expand(b)?, &self.high.expand(b)?)
    }
}
impl ExpandableDistribution for Bernoulli {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Ok(Self {
            probs: self.probs.expand(b)?,
            logits: self.logits.expand(b)?,
        })
    }
}
impl ExpandableDistribution for Categorical {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        let shape = extended(&[], b, &[self.num_categories()])?;
        Ok(Self {
            probs: self.probs.expand(&shape)?,
            logits: self.logits.expand(&shape)?,
        })
    }
}
impl ExpandableDistribution for OneHotCategorical {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Ok(Self {
            categorical: self.categorical.expand_batch(b)?,
        })
    }
}
impl ExpandableDistribution for Exponential {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.rate.expand(b)?)
    }
}
impl ExpandableDistribution for Laplace {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.loc.expand(b)?, &self.scale.expand(b)?)
    }
}
impl ExpandableDistribution for LogNormal {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Ok(Self {
            normal: self.normal.expand(b)?,
        })
    }
}
impl ExpandableDistribution for Gamma {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(&self.concentration().expand(b)?, &self.rate().expand(b)?)
    }
}
impl ExpandableDistribution for Beta {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(
            &self.concentration1().expand(b)?,
            &self.concentration0().expand(b)?,
        )
    }
}
impl ExpandableDistribution for Dirichlet {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        Self::new(
            &self
                .concentration()
                .expand(&extended(&[], b, &self.event_shape())?)?,
        )
    }
}
impl ExpandableDistribution for MultivariateNormal {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        self.expand(b)
    }
}
impl ExpandableDistribution for LowRankMultivariateNormal {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        self.expand(b)
    }
}
impl<D: ExpandableDistribution> ExpandableDistribution for Independent<D> {
    fn expand_batch(&self, b: &[usize]) -> Result<Self> {
        let old = self.base.batch_shape();
        let mut shape = b.to_vec();
        shape.extend_from_slice(&old[old.len() - self.reinterpreted_batch_ndims..]);
        Self::new(
            self.base.expand_batch(&shape)?,
            self.reinterpreted_batch_ndims,
        )
    }
}
