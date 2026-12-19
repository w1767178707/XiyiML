use super::*;
use xiyiml::nn::RegressionLoss;

fn params(n: u32, loss: RegressionLoss) -> Result<[u32; 4]> {
    use RegressionLoss::*;
    let (kind, limit) = match loss {
        Mse => (0, 1.),
        Mae | SmoothL1(0.) => (1, 1.),
        Huber(delta) => (2, delta as f32),
        SmoothL1(beta) => (3, beta as f32),
    };
    if !limit.is_normal() || limit <= 0. {
        return Err(invalid(
            "regression threshold must be a positive normal F32",
        ));
    }
    Ok([n, kind, limit.to_bits(), n.div_ceil(256)])
}

impl GpuTensor {
    /// Scalar mean over matching prediction and target shapes.
    pub fn regression_loss(&self, target: &Self, loss: RegressionLoss) -> Result<Self> {
        let gpu = &self.gpu;
        gpu.check(target)?;
        if self.shape != target.shape || self.numel() == 0 {
            return Err(Error::InvalidShape(
                "regression requires matching nonempty shapes".into(),
            ));
        }
        if self.tokens.is_some() || target.tokens.is_some() {
            return Err(invalid("regression requires floating-point inputs"));
        }
        let args = params(self.numel() as u32, loss)?;
        let blocks = args[3];
        let partial = gpu.allocate(&[blocks as usize])?;
        let result = gpu.allocate(&[])?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.regression[0],
                &args,
                &[&self.buffer, &target.buffer, &partial.buffer],
                [blocks.min(65535), blocks.div_ceil(65535)],
            )?;
            gpu.dispatch(
                enc,
                &gpu.0.regression[2],
                &args,
                &[
                    &self.buffer,
                    &target.buffer,
                    &result.buffer,
                    &partial.buffer,
                ],
                [1, 1],
            )?;
            Ok(result)
        })
    }

    // Called only after the corresponding forward validated inputs and seed shape.
    pub(super) fn regression_vjp(
        &self,
        target: &Self,
        loss: RegressionLoss,
        seed: &Self,
    ) -> Result<Self> {
        let args = params(self.numel() as u32, loss)?;
        let blocks = args[3];
        let grad = self.gpu.allocate(self.shape())?;
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &self.gpu.0.regression[1],
                &args,
                &[&self.buffer, &target.buffer, &grad.buffer, &seed.buffer],
                [blocks.min(65535), blocks.div_ceil(65535)],
            )?;
            Ok(grad)
        })
    }
}
