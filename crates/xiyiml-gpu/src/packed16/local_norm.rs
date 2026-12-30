//! Read compact activations directly. Only the backward scale scratch is F32.
use super::*;
use xiyiml::nn::LocalResponseNorm;

impl GpuTensor16 {
    /// Normalize across neighboring channels without expanding the input.
    pub fn local_response_norm(&self, layer: &LocalResponseNorm) -> Result<Self> {
        self.local16(layer, None)
    }

    /// Use the packed forward output and its upstream gradient.
    pub fn local_response_norm_vjp(
        &self,
        layer: &LocalResponseNorm,
        y: &Self,
        grad: &Self,
    ) -> Result<Self> {
        self.local16(layer, Some((y, grad)))
    }

    pub(crate) fn local16(
        &self,
        layer: &LocalResponseNorm,
        back: Option<(&Self, &Self)>,
    ) -> Result<Self> {
        if self.shape.len() < 3 {
            return Err(Error::InvalidShape(
                "expected [batch,channels,spatial...]".into(),
            ));
        }
        let (window, alpha, beta, k) = layer.config();
        let a = (alpha / window as f64) as f32;
        let beta = beta as f32;
        let k = k as f32;
        if !a.is_finite() || !beta.is_finite() || !k.is_finite() || k <= 0. {
            return Err(invalid(
                "invalid F32 local response normalization parameters",
            ));
        }
        if let Some((y, dy)) = back {
            for arg in [y, dy] {
                arg.check(&self.gpu, self.dtype)?;
                if arg.shape != self.shape {
                    return Err(invalid(
                        "packed local response normalization shape mismatch",
                    ));
                }
            }
        }
        let mut cfg = self.config(u32::from(back.is_some()), a);
        cfg[4] = self.shape[1] as u32;
        cfg[5] = self.shape[2..].iter().product::<usize>() as u32;
        cfg[6] = window.min(u32::MAX as usize) as u32;
        cfg[8] = beta.to_bits();
        cfg[9] = k.to_bits();
        let dst = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        let grid = grid_128(self.numel().div_ceil(2));
        if let Some((y, dy)) = back {
            let scale = self.gpu.allocate(&self.shape)?;
            let program = self.gpu.packed16_program()?;
            self.gpu.record(|enc| {
                self.gpu.dispatch(
                    enc,
                    &program[28],
                    &cfg,
                    &[&self.buffer, &scale.buffer],
                    grid,
                )?;
                self.gpu.dispatch(
                    enc,
                    &program[29],
                    &cfg,
                    &[
                        &self.buffer,
                        &dst.buffer,
                        &dy.buffer,
                        &y.buffer,
                        &scale.buffer,
                    ],
                    grid,
                )
            })?;
        } else {
            dst.encode(28, &cfg, &[&self.buffer, &dst.buffer], grid)?;
        }
        Ok(dst)
    }
}
