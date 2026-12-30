//! Bind a partition to the resident parameter slots of an F64 graph.
use super::*;
use crate::{GpuTensor64, ModelRunner, cable::Model64};
use std::path::Path;
use xiyiml::{optim::ParameterGroup, scheduler::LrScheduler};

impl GpuOptimizer<GpuTensor64> {
    pub(crate) fn from_model64(
        model: &Model64<'_>,
        settings: Option<&[(f64, f64)]>,
        select: impl FnMut(&str, &Tensor) -> usize,
        config: GpuOptimizerConfig,
    ) -> Result<Self> {
        model.check_flags()?;
        let single = [(config.rate, config.decay)];
        let groups = ParameterGroup::by_name(model.source(), settings.unwrap_or(&single), select)?;
        let weights = model.weights().into_iter().cloned().collect::<Vec<_>>();
        let mut optimizer = Self::bind_named(
            model.source(),
            model.parameter_tensors().iter(),
            &weights,
            groups,
            config,
        )?;
        optimizer.spike_readers = Some(model.spike_readers.clone());
        Ok(optimizer)
    }

    pub(crate) fn check_model64(&self, model: &Model64<'_>) -> Result<()> {
        model.check_flags()?;
        if model
            .weights()
            .into_iter()
            .map(CableTensor::buffer)
            .ne(self.parameters.iter().map(CableTensor::buffer))
            || model
                .parameter_tensors()
                .iter()
                .map(Tensor::requires_grad)
                .ne(self.groups.iter().map(Option::is_some))
        {
            return Err(invalid(
                "optimizer is bound to another F64 graph or outdated weights",
            ));
        }
        Ok(())
    }

    pub(crate) fn commit_graph64<'a>(
        &mut self,
        gradients: &[Option<GpuTensor64>],
        loss: &GpuTensor64,
        extra: impl Iterator<Item = &'a GpuTensor64>,
    ) -> Result<f64> {
        match self.update(
            gradients,
            Validation::Graph64 {
                extra: extra.collect(),
                loss,
            },
        )? {
            Commit::Applied(Some(value)) => Ok(value),
            _ => Err(invalid(
                "invalid F64 grouped optimizer update, no changes committed",
            )),
        }
    }

    /// Store this F64 runner's weights, buffers, streams, group histories,
    /// caller-maintained progress and optional scheduler in one file.
    pub fn save_checkpoint(
        &self,
        runner: &ModelRunner<'_>,
        path: impl AsRef<Path>,
        state: &GpuTrainingState,
        schedule: Option<&LrScheduler>,
    ) -> Result<()> {
        let model = runner.double_graph()?;
        self.check_model64(model)?;
        model.save_training(path.as_ref(), state, None, &self.records(schedule)?)
    }

    /// Validate the complete snapshot before publishing the graph or optimizer.
    pub fn load_checkpoint(
        &mut self,
        runner: &mut ModelRunner<'_>,
        path: impl AsRef<Path>,
    ) -> Result<(GpuTrainingState, Option<LrScheduler>)> {
        let model = runner.double_graph_mut()?;
        self.check_model64(model)?;
        let (state, (mut candidate, schedule)) =
            model.load_training(path.as_ref(), None, |records| {
                self.stage(records.into_iter().collect())
            })?;
        // F64 restoration installs new weight handles atomically. Bind the
        // staged history to those exact handles, including shared layers.
        candidate.parameters = model.weights().into_iter().cloned().collect();
        *self = candidate;
        Ok((state, schedule))
    }
}
