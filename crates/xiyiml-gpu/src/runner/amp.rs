//! Mixed precision for reusable, resident F32 batches.
use super::*;
use xiyiml::amp::{GradScaler, StepOutcome};
impl ModelRunner<'_> {
    /// One SGD update using F16 or BF16 products on a prepared F32 GPU batch.
    /// Keep the returned scalar on the device or read it with `to_cpu`.
    pub fn mixed_precision_step_prepared(
        &mut self,
        dtype: DType,
        batch: &PreparedBatch,
        lr: impl Into<f64>,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        let lr = self.sgd_rate(lr)?;
        let (Backend::Gpu(model), Batch::Gpu(input, labels)) = (&mut self.0, &batch.0) else {
            return Err(invalid(
                "mixed precision needs a GPU F32 model and prepared GPU F32 batch",
            ));
        };
        model.mixed_precision_step_as(dtype, input, labels.target(), lr as f32, scaler)
    }
}
impl ModelAdam<'_, '_> {
    /// One Adam-family update under F16 or BF16 autocast. Advance the
    /// scheduler only when the returned outcome is StepOutcome::Applied.
    pub fn mixed_precision_step_prepared(
        &mut self,
        dtype: DType,
        batch: &PreparedBatch,
        scaler: &mut GradScaler,
    ) -> Result<(GpuTensor, StepOutcome)> {
        let (AdamBackend::Gpu(opt), Batch::Gpu(input, labels)) = (&mut self.0, &batch.0) else {
            return Err(invalid(
                "mixed precision needs a GPU F32 model and prepared GPU F32 batch",
            ));
        };
        opt.mixed_precision_step_as(dtype, input, labels.target(), scaler)
    }
}
