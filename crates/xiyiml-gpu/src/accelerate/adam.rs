use super::*;
use mlp::{AdamState, Update};
use xiyiml::optim::AdamConfig;

/// Adam, AdamW or AMSGrad for a device-only model. Moments and parameters
/// stay on the GPU. Dropping the optimizer retains the updated parameters.
#[derive(Debug)]
pub struct AcceleratedAdam<'net, 'model> {
    model: &'net mut Accelerated<'model>,
    state: AdamState,
    flags: Vec<bool>,
}

impl<'model> Accelerated<'model> {
    fn trainable_flags(&self) -> Vec<bool> {
        match &self.plan {
            Plan::Mlp { layers, .. } => layers
                .iter()
                .flat_map(|l| l.parameters())
                .map(|p| p.requires_grad())
                .collect(),
            _ => self
                .params
                .iter()
                .flatten()
                .map(Tensor::requires_grad)
                .collect(),
        }
    }

    /// Attach fresh optimizer state. Set frozen parameters before calling this method.
    pub fn adam(&mut self, config: AdamConfig) -> Result<AcceleratedAdam<'_, 'model>> {
        let flags = self.trainable_flags();
        let state = match &mut self.plan {
            Plan::Mlp { model, layers } => {
                model.sync_flags(layers);
                model.adam_state(config)?
            }
            Plan::Graph(ops, _) | Plan::Chain(ops) => {
                training::first_trainable(ops, &self.params)?;
                let layers = ops.iter().zip(&self.params).map(|(op, host)| {
                    op.parameters()
                        .into_iter()
                        .zip(host)
                        .map(|(p, t)| t.requires_grad().then_some(p))
                });
                AdamState::new(&self.gpu, config, layers, false)?
            }
        };
        self.clear_training_cache();
        Ok(AcceleratedAdam {
            model: self,
            state,
            flags,
        })
    }

    fn clear_training_cache(&mut self) {
        self.cache.clear_training();
        if let Plan::Mlp { model, .. } = &mut self.plan {
            model.clear_training();
        }
    }
}

impl Drop for AcceleratedAdam<'_, '_> {
    fn drop(&mut self) {
        self.model.clear_training_cache();
    }
}

impl<'model> AcceleratedAdam<'_, 'model> {
    pub fn model(&self) -> &Accelerated<'model> {
        self.model
    }

    pub fn steps(&self) -> u64 {
        self.state.steps
    }

    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        self.state.set_learning_rate(lr)
    }

    fn validate(&self) -> Result<()> {
        if self.flags != self.model.trainable_flags() {
            return Err(invalid(
                "trainable parameters changed. Recreate the Adam optimizer",
            ));
        }
        Ok(())
    }

    /// Return the pre-update mean loss without waiting for the device.
    pub fn step(&mut self, input: &GpuTensor, target: Target<'_>) -> Result<GpuTensor> {
        self.validate()?;
        let loss = self
            .model
            .step_with(input, target, Update::Adam(&self.state))?;
        self.state.steps += 1;
        Ok(loss)
    }

    /// Repeat Adam updates on a fixed batch and keep all losses on device.
    pub fn step_many(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        count: usize,
    ) -> Result<GpuTensor> {
        self.validate()?;
        let losses = self
            .model
            .repeat_updates(input, target, Update::Adam(&self.state), count)?;
        self.state.steps += count as u64;
        Ok(losses)
    }

    pub fn train_batch(&mut self, input: &Tensor, labels: &[usize]) -> Result<f64> {
        let gpu = self.model.gpu.clone();
        let input = self.model.upload_input(input)?;
        gpu.compute_host(|| self.step(&input, Target::Classes(labels)))?
            .item()
    }

    /// Reuse the resident order for every epoch. Return one sample-weighted loss per epoch.
    pub fn train_epochs(&mut self, batches: &GpuBatches, epochs: usize) -> Result<GpuTensor> {
        self.validate()?;
        let history = batches.train_with(self.model, epochs, Update::Adam(&self.state))?;
        self.state.steps += (epochs * batches.steps()) as u64;
        Ok(history)
    }

    /// Read the complete loss history once.
    pub fn fit(&mut self, batches: &GpuBatches, epochs: usize) -> Result<Vec<f64>> {
        let means = self.train_epochs(batches, epochs)?.to_cpu()?.data();
        if means.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite epoch loss after GPU training"));
        }
        Ok(means)
    }
}
