//! Grouped optimizers use the same prepared batches as F64 SGD and Adam.
use super::*;

impl<'a> ModelRunner<'a> {
    pub(crate) fn double_graph(&self) -> Result<&Model64<'a>> {
        match &self.0 {
            Backend::Double(model) => Ok(model),
            _ => Err(invalid("expected an F64 GPU binding")),
        }
    }
    pub(crate) fn double_graph_mut(&mut self) -> Result<&mut Model64<'a>> {
        match &mut self.0 {
            Backend::Double(model) => Ok(model),
            _ => Err(invalid("expected an F64 GPU binding")),
        }
    }

    /// Bind a single group to every active parameter of an F64 GPU graph.
    pub fn optimizer_f64(
        &self,
        config: impl Into<GpuOptimizerConfig>,
    ) -> Result<GpuOptimizer<GpuTensor64>> {
        GpuOptimizer::from_model64(self.double_graph()?, None, |_, _| 0, config.into())
    }

    /// Group trainable F64 parameters by registration name. Specify one
    /// (learning rate, weight decay) pair per nonempty group.
    pub fn optimizer_by_name_f64(
        &self,
        settings: &[(f64, f64)],
        select: impl FnMut(&str, &Tensor) -> usize,
        config: impl Into<GpuOptimizerConfig>,
    ) -> Result<GpuOptimizer<GpuTensor64>> {
        GpuOptimizer::from_model64(self.double_graph()?, Some(settings), select, config.into())
    }

    /// Take one grouped F64 step on a prepared classification or MSE batch.
    /// Returns the pre-update loss after finite-value checks.
    pub fn optimize_prepared_f64(
        &mut self,
        optimizer: &mut GpuOptimizer<GpuTensor64>,
        batch: &PreparedBatch,
    ) -> Result<f64> {
        let model = self.double_graph_mut()?;
        match &batch.0 {
            Batch::Double(x, y) => model.optimize_prepared(optimizer, x, y, None),
            Batch::Classes64(x, y, max) => model.optimize_prepared(optimizer, x, y, Some(*max)),
            _ => Err(invalid("expected a prepared F64 batch")),
        }
    }

    /// Apply resident parameter gradients from [Self::vjp_resident_f64].
    /// Checks the binding and submits asynchronously without a host readback.
    /// Use [Self::optimize_with_loss_f64] for a checked forward/backward step.
    pub fn apply_optimizer_gradients_f64(
        &mut self,
        optimizer: &mut GpuOptimizer<GpuTensor64>,
        gradients: &[Option<GpuTensor64>],
    ) -> Result<()> {
        optimizer.check_model64(self.double_graph()?)?;
        optimizer.step(gradients)
    }

    /// Use a scalar F64 loss and one device-resident gradient per graph output.
    pub fn optimize_with_loss_f64(
        &mut self,
        optimizer: &mut GpuOptimizer<GpuTensor64>,
        inputs: &[&GpuTensor64],
        objective: impl FnOnce(&[GpuTensor64]) -> Result<losses::double::Objective>,
    ) -> Result<f64> {
        self.double_graph_mut()?
            .optimize_with_loss(optimizer, inputs, objective)
    }
}
