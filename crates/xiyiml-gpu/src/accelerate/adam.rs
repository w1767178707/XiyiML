use super::*;
use mlp::{AdamState, Update};
use std::path::Path;
use xiyiml::optim::AdamConfig;

mod cable;
pub use cable::HhAdamSnapshot;
pub(crate) use cable::{HhPlan, copy_hh_moments};

/// Adam, AdamW or AMSGrad for a device-only model. Moments and parameters
/// stay on the GPU. Dropping the optimizer retains the updated parameters.
#[derive(Debug)]
pub struct AcceleratedAdam<'net, 'model> {
    pub(super) model: &'net mut Accelerated<'model>,
    pub(super) state: AdamState,
    flags: Vec<bool>,
}

impl<'model> Accelerated<'model> {
    pub(super) fn trainable_flags(&self) -> Vec<bool> {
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
        let state = self.new_adam_state(config)?;
        self.clear_training_cache();
        Ok(AcceleratedAdam {
            model: self,
            state,
            flags,
        })
    }

    pub(super) fn new_adam_state(&mut self, config: AdamConfig) -> Result<AdamState> {
        match &mut self.plan {
            Plan::Mlp { model, layers } => {
                model.sync_flags(layers);
                model.adam_state(config)
            }
            Plan::Graph(ops, _) | Plan::Chain(ops) => {
                training::first_trainable(ops, &self.params)?;
                let layers = ops.iter().zip(&self.params).map(|(op, host)| {
                    op.parameters()
                        .into_iter()
                        .zip(host)
                        .map(|(p, t)| t.requires_grad().then_some(p))
                });
                AdamState::new(&self.gpu, config, layers, false)
            }
        }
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

    /// Current hyperparameters, including any restored learning rate.
    pub fn config(&self) -> &AdamConfig {
        self.state.config()
    }

    /// Save model, optimizer, device random streams and optional loop state together.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, state: &GpuTrainingState) -> Result<()> {
        self.save_checkpoint_with_extras(path, state, &[])
    }

    /// Include named CPU tensors alongside the complete optimizer state.
    pub fn save_checkpoint_with_extras(
        &self,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        self.validate()?;
        self.model
            .save_training(path.as_ref(), state, Some(&self.state), extras)
    }

    /// Replace the model and optimizer, including the saved Adam variant and
    /// hyperparameters. Use the returned RNG, scaler and EMA to continue.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<GpuTrainingState> {
        Ok(self
            .load_checkpoint_checked(path.as_ref(), resume::no_extras)?
            .0)
    }

    /// Restore the optimizer and return user tensors sorted by name.
    pub fn load_checkpoint_with_extras(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Vec<(String, Tensor)>)> {
        self.load_checkpoint_checked(path.as_ref(), Ok)
    }

    pub(crate) fn load_checkpoint_checked<T>(
        &mut self,
        path: &Path,
        check: impl FnOnce(resume::Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, T)> {
        self.validate()?;
        let (state, optimizer, checked) = self.model.load_training(path, true, check)?;
        self.model.clear_training_cache();
        self.state = optimizer.expect("requested Adam state");
        Ok((state, checked))
    }

    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        self.state.set_learning_rate(lr)
    }

    pub(super) fn validate(&self) -> Result<()> {
        Gpu::check_adam_recording()?;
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
        self.state.step_model(self.model, input, target)
    }

    /// Differentiate a scalar graph output without supplying an explicit seed.
    pub fn step_objective(&mut self, inputs: &[&GpuTensor]) -> Result<GpuTensor> {
        self.step_with_loss(inputs, Accelerated::scalar_objective)
    }

    /// One Adam-family step from a user-defined scalar loss and its output gradients.
    pub fn step_with_loss(
        &mut self,
        inputs: &[&GpuTensor],
        loss: impl FnOnce(&[GpuTensor]) -> Result<(GpuTensor, Vec<GpuTensor>)>,
    ) -> Result<GpuTensor> {
        self.validate()?;
        let value = self
            .model
            .custom_loss(inputs, Update::Adam(&self.state), loss)?;
        self.state.steps += 1;
        Ok(value)
    }

    /// One Adam-family step from user-supplied output gradients.
    pub fn step_gradients(&mut self, inputs: &[&GpuTensor], seeds: &[&GpuTensor]) -> Result<()> {
        self.validate()?;
        self.state.step_model_gradients(self.model, inputs, seeds)
    }

    /// Repeat Adam updates on a fixed batch and keep all losses on device.
    pub fn step_many(
        &mut self,
        input: &GpuTensor,
        target: Target<'_>,
        count: usize,
    ) -> Result<GpuTensor> {
        self.validate()?;
        self.state.repeat_model(self.model, input, target, count)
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

impl AdamState {
    pub(crate) fn step_model(
        &mut self,
        model: &mut Accelerated<'_>,
        input: &GpuTensor,
        target: Target<'_>,
    ) -> Result<GpuTensor> {
        let loss = model.step_with(input, target, Update::Adam(self))?;
        self.steps += 1;
        Ok(loss)
    }

    pub(crate) fn repeat_model(
        &mut self,
        model: &mut Accelerated<'_>,
        input: &GpuTensor,
        target: Target<'_>,
        count: usize,
    ) -> Result<GpuTensor> {
        let losses = model.repeat_updates(input, target, Update::Adam(self), count)?;
        self.steps += count as u64;
        Ok(losses)
    }

    pub(crate) fn step_model_gradients(
        &mut self,
        model: &mut Accelerated<'_>,
        inputs: &[&GpuTensor],
        seeds: &[&GpuTensor],
    ) -> Result<()> {
        model.differentiate(inputs, Some(Update::Adam(self)), |_| {
            Ok(((), seeds.iter().copied().cloned().collect()))
        })?;
        self.steps += 1;
        Ok(())
    }
}
