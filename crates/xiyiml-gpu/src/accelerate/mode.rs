//! Switch execution policy without uploading parameters or resetting RNG streams.
use super::*;

impl Accelerated<'_> {
    /// The most recent explicit mode, or the CPU root's mode at binding.
    /// Before the first explicit switch, children retain their individual modes.
    pub fn is_training(&self) -> bool {
        self.mode_override
            .unwrap_or_else(|| self.source.is_training())
    }

    /// Enable training behavior recursively on the bound GPU model.
    pub fn train(&mut self) -> Result<()> {
        self.set_training(true)
    }

    /// Use evaluation behavior without modifying the borrowed CPU model.
    /// This does not turn off gradient computation.
    pub fn eval(&mut self) -> Result<()> {
        self.set_training(false)
    }

    /// Switch between training and evaluation in place. This preserves device
    /// parameters, running statistics and random streams. Cached commands are
    /// invalidated because the operations and even output shapes may change.
    ///
    /// Returns an error without changing any layer if a CPU fallback, a custom
    /// kernel without a mode contract, or multi-rank training is required.
    pub fn set_training(&mut self, training: bool) -> Result<()> {
        if self.mode_override == Some(training) {
            return Ok(());
        }
        if let Plan::Chain(ops) | Plan::Graph(ops, _) = &mut self.plan {
            // Validate the entire plan before changing any layer. The first
            // explicit switch must propagate even when the root already agrees.
            for op in ops.iter() {
                match op {
                    Kernel::Cpu(_) => {
                        return Err(invalid(
                            "cannot switch a borrowed CPU fallback in place; rebind the hybrid model",
                        ));
                    }
                    Kernel::Registered(r) if r.recurrence().is_none() && !r.mode_independent() => {
                        return Err(invalid(
                            "custom GPU operator needs a mode contract; implement GpuOperator::mode_independent for mode-independent kernels",
                        ));
                    }
                    Kernel::BatchNorm(bn) if training => bn.validate_training()?,
                    Kernel::TemporalNorm(layer) if training => {
                        for bn in &layer.frames {
                            bn.validate_training()?;
                        }
                    }
                    _ => {}
                }
            }
            for op in ops {
                match op {
                    Kernel::Dropout(layer) => layer.set_training(training),
                    Kernel::RRelu(layer) => layer.set_training(training),
                    Kernel::Recurrent(layer) => layer.set_training(training),
                    Kernel::ChannelNorm(layer) => {
                        layer.training = training && !layer.running.is_empty()
                    }
                    Kernel::BatchNorm(layer) => layer.set_training(training),
                    Kernel::TemporalNorm(layer) => {
                        for bn in &mut layer.frames {
                            bn.set_training(training);
                        }
                    }
                    Kernel::Coding(c) => {
                        if let coding::Coding::Slots(layer, _) = c.as_mut() {
                            layer.set_training(training);
                        }
                    }
                    Kernel::Registered(r) if r.recurrence().is_some() => r.flex_mode(training),
                    _ => {}
                }
            }
        }
        self.mode_override = Some(training);
        self.clear_cache();
        Ok(())
    }
}

impl batch_norm::BatchNorm {
    fn validate_training(&self) -> Result<()> {
        if !self.local_training {
            return Err(invalid(
                "use GpuTensor::sync_batch_norm for multi-rank training outside a captured graph",
            ));
        }
        if let Some((counter, _)) = self.running.get(2)
            && counter.data_i64()?[0] == i64::MAX
        {
            return Err(invalid("overflowing batch counter"));
        }
        Ok(())
    }

    fn set_training(&mut self, training: bool) {
        // Mode zero always uses batch statistics and has no running buffers.
        if !self.running.is_empty() {
            self.mode = if training { 1 } else { 2 };
        }
    }
}

impl AcceleratedAdam<'_, '_> {
    /// Switch the borrowed model without rebuilding Adam's moments.
    pub fn set_training(&mut self, training: bool) -> Result<()> {
        self.model.set_training(training)
    }

    pub fn train(&mut self) -> Result<()> {
        self.model.train()
    }

    pub fn eval(&mut self) -> Result<()> {
        self.model.eval()
    }

    pub fn is_training(&self) -> bool {
        self.model.is_training()
    }
}
