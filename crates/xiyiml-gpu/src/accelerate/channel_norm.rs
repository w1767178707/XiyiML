use super::*;
use training::LayerStep;

#[derive(Debug, Clone)]
pub(super) struct ChannelNorm {
    pub(super) groups: usize,
    pub(super) channels: usize,
    pub(super) spatial_rank: Option<usize>,
    pub(super) eps: f32,
    pub(super) params: Vec<GpuTensor>,
    pub(super) running: Vec<(Tensor, GpuTensor)>,
    pub(super) momentum: f32,
    pub(super) training: bool,
}

impl ChannelNorm {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let mut running = Vec::new();
        let mut momentum = 0.;
        let mut training = false;
        let (groups, channels, spatial_rank, eps, params) =
            if let Some(l) = any.downcast_ref::<nn::GroupNorm>() {
                (l.groups(), l.channels(), None, l.eps(), l.parameters())
            } else {
                let layer = any
                    .downcast_ref::<nn::InstanceNorm>()
                    .or_else(|| any.downcast_ref::<nn::InstanceNorm1d>().map(|l| &**l))
                    .or_else(|| any.downcast_ref::<nn::InstanceNorm2d>().map(|l| &**l))
                    .or_else(|| any.downcast_ref::<nn::InstanceNorm3d>().map(|l| &**l));
                let Some(l) = layer else { return Ok(None) };
                if l.tracks_running_stats() {
                    for b in [&l.running_mean, &l.running_var] {
                        if b.shape() != [l.channels()] || !b.is_leaf() {
                            return Err(invalid("invalid instance norm buffers"));
                        }
                        running.push((b.clone(), gpu.upload(b)?));
                    }
                    training = l.is_training();
                    momentum = l.running_momentum() as f32;
                }
                (
                    l.channels(),
                    l.channels(),
                    Some(l.dimensions()),
                    l.eps(),
                    l.parameters(),
                )
            };
        let eps = eps as f32;
        if !eps.is_finite() || eps <= 0. || params.iter().any(|t| t.shape() != [channels]) {
            return Err(invalid("invalid channel normalization configuration"));
        }
        let params = params
            .iter()
            .map(|t| gpu.upload(t))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            groups,
            channels,
            spatial_rank,
            eps,
            params,
            running,
            momentum,
            training,
        }))
    }

    pub(super) fn frozen_stats(&self) -> bool {
        !self.running.is_empty() && !self.training
    }

    pub(super) fn layout(&self, x: &GpuTensor) -> Result<[usize; 3]> {
        Self::shape_layout(
            x.shape(),
            x.numel(),
            self.channels,
            self.groups,
            self.spatial_rank,
            self.frozen_stats(),
        )
    }

    pub(super) fn shape_layout(
        shape: &[usize],
        elements: usize,
        channels: usize,
        groups: usize,
        spatial_rank: Option<usize>,
        frozen_stats: bool,
    ) -> Result<[usize; 3]> {
        let batch = match spatial_rank {
            Some(d) if shape.len() == d + 1 && shape[0] == channels => 1,
            rank if shape.len() >= 2
                && rank.is_none_or(|d| shape.len() == d + 2)
                && shape[1] == channels =>
            {
                shape[0]
            }
            _ => {
                return Err(Error::InvalidShape(
                    "channel normalization rank or channels mismatch".into(),
                ));
            }
        };
        let width = elements / batch / channels;
        if spatial_rank.is_none() && elements / groups == 1 {
            return Err(invalid(
                "group norm requires more than one value per group across the batch",
            ));
        }
        if spatial_rank.is_some() && width == 1 && !frozen_stats {
            return Err(Error::InvalidShape(
                "instance normalization requires two spatial values".into(),
            ));
        }
        Ok([batch, channels, width])
    }

    fn unit(&self, x: &GpuTensor) -> Result<GpuTensor> {
        if self.frozen_stats() {
            let axes = [1, self.channels, 1];
            return x.sub(&self.running[0].1.reshape(&axes)?)?.mul(
                &self.running[1]
                    .1
                    .affine(1., self.eps)?
                    .rsqrt()?
                    .reshape(&axes)?,
            );
        }
        let width = x.numel() / x.shape()[0] / self.groups;
        x.reshape(&[x.numel() / width, width])?
            .layer_norm(&[width], None, None, self.eps)?
            .reshape(x.shape())
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let v = x.reshape(&self.layout(x)?)?;
        let mut out = self.unit(&v)?;
        if let [w, b] = self.params.as_slice() {
            let axes = [1, self.channels, 1];
            out = out.mul(&w.reshape(&axes)?)?.add(&b.reshape(&axes)?)?;
        }
        if self.training {
            let m = self.momentum;
            // Average unbiased per-instance variances for running statistics only.
            let stats = [v.mean_dim(2, false)?, v.var_dim(2, 1, false)?];
            for ((_, old), value) in self.running.iter().zip(stats) {
                let new = old
                    .scale(1. - m)?
                    .add(&value.mean_dim(0, false)?.scale(m)?)?;
                // Zero selects the row kernel's overwrite mode for the persistent buffer.
                old.sgd(&new, 0.)?;
            }
        }
        out.reshape(x.shape())
    }

    pub(super) fn reverse(
        &self,
        x: &GpuTensor,
        grad: &GpuTensor,
        params: &[Tensor],
        step: &mut LayerStep<'_>,
        need_input: bool,
    ) -> Result<Option<GpuTensor>> {
        let shape = self.layout(x)?;
        let v = x.reshape(&shape)?;
        let dy = grad.reshape(&shape)?;
        let train = |i: usize| params.get(i).is_some_and(Tensor::requires_grad);
        let unit = if train(0) || (need_input && !self.frozen_stats()) {
            Some(self.unit(&v)?)
        } else {
            None
        };
        let dx = if need_input {
            let axes = [1, self.channels, 1];
            let g = if let Some(w) = self.params.first() {
                dy.mul(&w.reshape(&axes)?)?
            } else {
                dy.clone()
            };
            let result = if self.frozen_stats() {
                g.mul(
                    &self.running[1]
                        .1
                        .affine(1., self.eps)?
                        .rsqrt()?
                        .reshape(&axes)?,
                )?
            } else {
                let rows = shape[0] * self.groups;
                let dims = [rows, x.numel() / rows];
                let z = unit.as_ref().unwrap().reshape(&dims)?;
                let g = g.reshape(&dims)?;
                let projected = z.mul(&g)?.mean_dim(1, true)?;
                let residual = g.sub(&g.mean_dim(1, true)?)?.sub(&z.mul(&projected)?)?;
                residual.mul(
                    &v.reshape(&dims)?
                        .var_dim(1, 0, true)?
                        .affine(1., self.eps)?
                        .rsqrt()?,
                )?
            };
            Some(result.reshape(x.shape())?)
        } else {
            None
        };
        if train(0) {
            step.apply(
                0,
                &self.params[0],
                &dy.mul(unit.as_ref().unwrap())?.sum_dim(2, false)?,
            )?;
        }
        if train(1) {
            step.apply(1, &self.params[1], &dy.sum_dim(2, false)?)?;
        }
        Ok(dx)
    }
}
