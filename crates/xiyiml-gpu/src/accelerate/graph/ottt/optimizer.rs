use super::*;
use std::path::Path;
use xiyiml::optim::AdamConfig;

/// Adam, AdamW or AMSGrad for online, detached frame training. Dropping the
/// optimizer retains the updated weights and frame state in the runner.
#[derive(Debug)]
pub struct GpuOtttAdam<'runner, 'model> {
    runner: &'runner mut GpuOttt<'model>,
    state: mlp::AdamState,
    flags: Vec<bool>,
}

impl<'model> GpuOttt<'model> {
    /// Attach a fresh optimizer to this stream, preserving weights and carry.
    pub fn adam(&mut self, config: AdamConfig) -> Result<GpuOtttAdam<'_, 'model>> {
        let flags = self.model.trainable_flags();
        let state = self.model.new_adam_state(config)?;
        Ok(GpuOtttAdam {
            runner: self,
            state,
            flags,
        })
    }
}

impl<'model> GpuOtttAdam<'_, 'model> {
    fn validate(&self) -> Result<()> {
        Gpu::check_adam_recording()?;
        if self.runner.model.trainable_flags() != self.flags {
            return Err(invalid(
                "trainable parameters changed, recreate the OTTT optimizer",
            ));
        }
        Ok(())
    }

    fn update<T>(
        &mut self,
        run: impl FnOnce(&mut GpuOttt<'model>, Update<'_>) -> Result<T>,
    ) -> Result<T> {
        self.validate()?;
        let result = run(self.runner, Update::Adam(&self.state))?;
        // schedule() checks for overflow before submission.
        self.state.steps += 1;
        Ok(result)
    }

    pub fn steps(&self) -> u64 {
        self.state.steps
    }

    pub fn config(&self) -> &AdamConfig {
        self.state.config()
    }

    pub fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        self.state.set_learning_rate(lr)
    }

    /// Start a new sequence, preserving the weights and optimizer history.
    pub fn reset(&mut self) {
        self.runner.reset();
    }

    pub fn sync_to_cpu(&self) -> Result<()> {
        self.runner.sync_to_cpu()
    }

    /// One update using mean squared error or cross entropy. Returns the
    /// scalar loss and prediction from before the update.
    pub fn step(
        &mut self,
        frame: &GpuTensor,
        target: Target<'_>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.step_with_loss(frame, |y| y.loss_seed(&mut cache::Labels::direct(target)))
    }

    /// Sum the individual frame losses and gradients, then update once.
    pub fn step_targets(
        &mut self,
        frames: &[&GpuTensor],
        targets: &[Target<'_>],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        self.update(|net, opt| net.run_targets(frames, targets, opt))
    }

    /// Consume a scalar loss and its prediction gradient from a device callback.
    pub fn step_with_loss(
        &mut self,
        frame: &GpuTensor,
        loss: impl FnOnce(&GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.update(|net, opt| net.run_one(frame, opt, loss))
    }

    /// As [GpuOttt::step_accumulated], with a single Adam-family update for
    /// the full chunk. A failed callback discards the entire chunk.
    pub fn step_accumulated(
        &mut self,
        frames: &[&GpuTensor],
        loss: impl FnMut(usize, &GpuTensor) -> Result<(GpuTensor, GpuTensor)>,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        self.update(|net, opt| net.run(frames, opt, loss))
    }

    /// Save the optimizer moments and counter together with the frame state.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, state: &GpuTrainingState) -> Result<()> {
        self.validate()?;
        self.runner
            .save_training(path.as_ref(), state, Some(&self.state))
    }

    /// Resume an Adam-family checkpoint, including the original settings.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<GpuTrainingState> {
        self.validate()?;
        let (metadata, optimizer) = self.runner.load_training(path.as_ref(), true)?;
        self.state = optimizer.expect("requested Adam state");
        Ok(metadata)
    }
}
