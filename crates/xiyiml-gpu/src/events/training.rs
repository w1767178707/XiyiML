use super::*;
use xiyiml::nn::Module;

/// Derivative of a binary projection. The weight gradient uses CPU [out, in]
/// layout. Input derivatives include silent units for upstream surrogate VJPs.
#[derive(Debug)]
pub struct PackedLinearGrad {
    pub grad_input: GpuTensor,
    pub grad_weight: GpuTensor,
    pub grad_bias: Option<GpuTensor>,
}

impl GpuSpikeLinear {
    pub(super) fn derivatives(
        &self,
        x: &GpuPackedSpikes,
        dy: &GpuTensor,
        transposed: bool,
    ) -> Result<PackedLinearGrad> {
        let gpu = &self.weight.gpu;
        gpu.check(dy)?;
        if !Arc::ptr_eq(&gpu.0, &x.gpu.0) || dy.tokens.is_some() {
            return Err(invalid(
                "packed gradient requires floating point data on the model device",
            ));
        }
        let [width, out] = self.weight.matrix()?;
        let mut shape = x.shape.clone();
        if shape.last() != Some(&width) {
            return Err(invalid("packed input width mismatch"));
        }
        *shape.last_mut().unwrap() = out;
        if dy.shape() != shape {
            return Err(invalid("packed output gradient shape mismatch"));
        }
        let rows = dy.numel() / out;
        let grad_weight = gpu.allocate(&if transposed {
            [width, out]
        } else {
            [out, width]
        })?;
        gpu.record(|encoder| {
            gpu.dispatch(
                encoder,
                &gpu.0.events[4],
                &[
                    rows as u32,
                    width as u32,
                    out as u32,
                    0,
                    x.frame,
                    transposed as u32,
                    0,
                    0,
                ],
                &[&x.buffer, &grad_weight.buffer, &dy.buffer],
                grid_128(width.div_ceil(8) * out),
            )
        })?;
        self.projection_gradients(x.shape(), dy, grad_weight)
    }
    pub(super) fn projection_gradients(
        &self,
        shape: &[usize],
        dy: &GpuTensor,
        grad_weight: GpuTensor,
    ) -> Result<PackedLinearGrad> {
        let out = *dy.shape().last().unwrap();
        let matrix = dy.reshape(&[dy.numel() / out, out])?;
        let grad_input = matrix.matmul_transposed(&self.weight)?.reshape(shape)?;
        let grad_bias = self
            .bias
            .as_ref()
            .map(|_| matrix.sum_dim(0, false))
            .transpose()?;
        Ok(PackedLinearGrad {
            grad_input,
            grad_weight,
            grad_bias,
        })
    }

    /// Compute parameter and input gradients without expanding the packed spikes.
    pub fn vjp(&self, x: &GpuPackedSpikes, dy: &GpuTensor) -> Result<PackedLinearGrad> {
        self.cached_gradients((&x.buffer, x.shape()), &[x.frame], dy, || {
            self.derivatives(x, dy, false)
        })
    }

    pub(super) fn cached_gradients(
        &self,
        input: (&storage::Storage, &[usize]),
        params: &[u32],
        dy: &GpuTensor,
        build: impl FnOnce() -> Result<PackedLinearGrad>,
    ) -> Result<PackedLinearGrad> {
        if dy.tokens.is_some() {
            return Err(invalid("expected floating spike output gradient"));
        }
        let gpu = &self.weight.gpu;
        let [dx, dw, grad_bias] = gpu.0.projections.run_group(
            gpu,
            projection_inputs(input, &self.weight, self.bias.as_ref(), Some(dy)),
            params,
            || {
                let g = build()?;
                Ok([Some(g.grad_input), Some(g.grad_weight), g.grad_bias])
            },
        )?;
        Ok(PackedLinearGrad {
            grad_input: dx.unwrap(),
            grad_weight: dw.unwrap(),
            grad_bias,
        })
    }

    /// One SGD update from a supplied output gradient. Returns dX computed
    /// with the pre-update weights. Frozen parameters remain unchanged.
    pub fn step_gradients(
        &mut self,
        x: &GpuPackedSpikes,
        dy: &GpuTensor,
        lr: f32,
    ) -> Result<GpuTensor> {
        self.update(lr, |layer| layer.derivatives(x, dy, true))
    }

    pub(super) fn update(
        &mut self,
        lr: f32,
        gradients: impl FnOnce(&Self) -> Result<PackedLinearGrad>,
    ) -> Result<GpuTensor> {
        mlp::Update::sgd(lr)?;
        if !self.train_weight && !self.train_bias {
            return Err(invalid("no trainable spike parameters"));
        }
        self.weight.gpu.segment(|| {
            let grad = gradients(self)?;
            if self.train_weight {
                self.weight.sgd(&grad.grad_weight, lr)?;
            }
            if self.train_bias
                && let (Some(b), Some(db)) = (&self.bias, grad.grad_bias)
            {
                b.sgd(&db, lr)?;
            }
            Ok(grad.grad_input)
        })
    }

    /// Export the trained device snapshot to a matching CPU SpikeLinear.
    pub fn copy_to(&self, target: &SpikeLinear) -> Result<()> {
        let [width, out] = self.weight.matrix()?;
        let host = &target.0;
        if host.weight.shape() != [out, width]
            || self.bias.is_some() != host.bias.is_some()
            || host.bias.as_ref().is_some_and(|b| b.shape() != [out])
        {
            return Err(invalid("spike linear layout mismatch"));
        }
        let weight = self.weight.transpose(0, 1)?;
        let values = self.weight.gpu.download(
            &std::iter::once(&weight)
                .chain(self.bias.iter())
                .collect::<Vec<_>>(),
        )?;
        for (p, value) in host.parameters().iter().zip(&values) {
            if p.dtype() != value.dtype()
                || !value.cpu_read(|data| data.iter().all(|v| v.is_finite()), |_| false)?
            {
                return Err(invalid("expected finite matching F32 spike parameters"));
            }
        }
        host.weight.assign_tensor(&values[0])?;
        if let Some(b) = &host.bias {
            b.assign_tensor(&values[1])?;
        }
        Ok(())
    }
}
