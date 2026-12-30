//! Specialize only when the sequence length changes. Optionally retain recent plans,
//! copying named weights and BN buffers from the previous device snapshot.
use super::*;
use xiyiml::snn::layer::SequenceSteps;

#[derive(Debug)]
pub struct DynamicSequence<'m, M> {
    source: &'m M,
    steps: SequenceSteps,
    length: usize,
    current: Accelerated<'m>,
    native_length: bool,
    capacity: usize,
    recent: std::collections::VecDeque<(usize, Accelerated<'m>)>,
}
impl Gpu {
    /// The model must use the supplied shared length, e.g. via
    /// `SnasCellConfig::build_dynamic` or `FrameBatchNorm2d::dynamic`.
    pub fn dynamic_sequence<'m, M: Module + 'static>(
        &self,
        model: &'m M,
        steps: &SequenceSteps,
    ) -> Result<DynamicSequence<'m, M>> {
        Ok(DynamicSequence {
            source: model,
            steps: steps.clone(),
            length: steps.get(),
            current: self.accelerate(model)?,
            native_length: (model as &dyn Any)
                .downcast_ref::<xiyiml::snn::layer::FrameBatchNorm2d>()
                .is_some_and(|m| m.is_dynamic()),
            capacity: 0,
            recent: Default::default(),
        })
    }
}
impl<'m, M: Module + 'static> DynamicSequence<'m, M> {
    pub fn model(&self) -> &Accelerated<'m> {
        &self.current
    }

    /// Apply this mode to the active specialization and any future lengths.
    pub fn set_training(&mut self, training: bool) -> Result<()> {
        self.current.set_training(training)
    }

    pub fn train(&mut self) -> Result<()> {
        self.current.train()
    }

    pub fn eval(&mut self) -> Result<()> {
        self.current.eval()
    }

    pub fn is_training(&self) -> bool {
        self.current.is_training()
    }

    /// Retain up to this many additional specialized graphs, most recently
    /// used first. Zero (default) releases each old plan as soon as possible.
    /// Stochastic plans are excluded to avoid silently rewinding random streams.
    pub fn set_cache_capacity(&mut self, additional: usize) {
        self.capacity = additional;
        self.recent.truncate(additional);
    }

    /// Number of inactive specializations occupying device memory.
    pub fn cached_plans(&self) -> usize {
        self.recent.len()
    }

    fn cacheable(net: &Accelerated<'_>) -> bool {
        match &net.plan {
            Plan::Chain(ops) | Plan::Graph(ops, _) => !ops.iter().any(|op| {
                matches!(
                    op,
                    Kernel::RRelu(_)
                        | Kernel::Dropout(_)
                        | Kernel::Recurrent(_)
                        | Kernel::Registered(_)
                ) || matches!(op,Kernel::PoolNd(pool) if pool.is_fractional())
                    || matches!(op, Kernel::Coding(c) if c.stochastic())
            }),
            _ => false,
        }
    }

    /// For batch-first sequences. Use for_steps for static image encoders.
    pub fn for_input(&mut self, x: &GpuTensor) -> Result<&mut Accelerated<'m>> {
        self.current.gpu.check(x)?;
        let t = *x
            .shape()
            .get(1)
            .ok_or_else(|| invalid("expected batch and time axes"))?;
        self.for_steps(t)
    }
    /// Select the simulation length for inference, VJPs or SGD.
    pub fn for_steps(&mut self, length: usize) -> Result<&mut Accelerated<'m>> {
        self.select(length, None)
    }
    /// Keep momentum, schedule and per-parameter history across changes.
    /// Reject a change in parameter order instead of moving history to another slot.
    pub fn with_optimizer(
        &mut self,
        length: usize,
        optimizer: &mut GpuOptimizer,
    ) -> Result<&mut Accelerated<'m>> {
        self.select(length, Some(optimizer))
    }
    fn select(
        &mut self,
        length: usize,
        optimizer: Option<&mut GpuOptimizer>,
    ) -> Result<&mut Accelerated<'m>> {
        if let Some(opt) = &optimizer {
            self.current.check_optimizer(opt)?;
        }
        let previous = self.steps.get();
        self.steps.set(length)?;
        if length != self.length {
            if self.native_length {
                self.length = length;
                return Ok(&mut self.current);
            }
            let reuse = self
                .recent
                .iter()
                .position(|(k, _)| *k == length)
                .and_then(|i| self.recent.remove(i))
                .map(|(_, plan)| plan);
            match self.specialize(optimizer, reuse) {
                Ok(next) => {
                    let old = std::mem::replace(&mut self.current, next);
                    if self.capacity > 0 && Self::cacheable(&old) {
                        self.recent.push_front((self.length, old));
                        self.recent.truncate(self.capacity);
                    }
                    self.length = length;
                }
                Err(e) => {
                    self.steps.set(previous)?;
                    return Err(e);
                }
            }
        }
        Ok(&mut self.current)
    }

    fn specialize(
        &self,
        optimizer: Option<&mut GpuOptimizer>,
        reuse: Option<Accelerated<'m>>,
    ) -> Result<Accelerated<'m>> {
        let gpu = &self.current.gpu;
        self.current.sync_random_sources()?;
        let mut next = match reuse {
            Some(existing) => existing,
            None => gpu.accelerate(self.source)?,
        };
        if let Some(training) = self.current.mode_override {
            next.set_training(training)?;
        }
        if optimizer.is_none()
            && self.source.named_parameters().is_empty()
            && self.source.named_buffers().is_empty()
        {
            return Ok(next);
        }
        let src = ema::slots(&self.current)?;
        let dst = ema::slots(&next)?;
        if src.len() != dst.len()
            || src.iter().zip(&dst).any(|((key, s), (other, d))| {
                key != other || s.counter != d.counter || s.tensor.shape() != d.tensor.shape()
            })
        {
            return Err(invalid(
                "changing the time length changed registered parameters or buffers",
            ));
        }
        gpu.record(|enc| {
            for (s, d) in src.values().zip(dst.values()) {
                d.tensor.copy_from(enc, &s.tensor.buffer);
            }
            Ok(())
        })?;
        if let Some(opt) = optimizer {
            if self.current.parameter_ids() != next.parameter_ids() {
                return Err(invalid(
                    "changing the time length changed optimizer slot order",
                ));
            }
            let new = next.with_routing(|_, ops, _| {
                Ok(ops.iter().flat_map(Kernel::parameters).cloned().collect())
            })?;
            let old = std::mem::replace(&mut opt.parameters, new);
            if let Err(err) = next.check_optimizer(opt) {
                opt.parameters = old;
                return Err(err);
            }
        }
        Ok(next)
    }
}
