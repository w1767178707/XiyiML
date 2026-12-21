//! Shared row projection for normalization tangents and adjoints.
use super::*;

enum Stats {
    Centered(Dual),
    Rms(Dual),
    Frozen(GpuTensor),
}

pub(in super::super) struct Norm {
    unit: Dual,
    stats: Stats,
    affine: Option<(Dual, Vec<usize>)>,
    bias: bool,
    layout: Vec<usize>,
}

impl Norm {
    pub(super) fn forward(
        layer: &Kernel<'_>,
        x: &Dual,
        dw: &[GpuTensor],
    ) -> Result<(GpuTensor, Self)> {
        // The row layout groups values sharing a mean/variance. The affine
        // layout broadcasts gamma and beta over all other dimensions.
        let shape = x.0.shape();
        let mut frozen = None;
        let mut rms = false;
        let (layout, axes, width, eps, w) = match layer {
            Kernel::Norm(dims, w, _, eps, is_rms) => {
                rms = *is_rms;
                (
                    shape.to_vec(),
                    dims.clone(),
                    dims.iter().product(),
                    *eps,
                    w.as_ref(),
                )
            }
            Kernel::ChannelNorm(c) => {
                let dims = c.layout(&x.0)?;
                if c.frozen_stats() {
                    frozen = Some(&c.running);
                }
                (
                    dims.to_vec(),
                    vec![1, dims[1], 1],
                    x.0.numel() / dims[0] / c.groups,
                    c.eps,
                    c.params.first(),
                )
            }
            _ => unreachable!(),
        };
        let rows = [x.0.numel() / width, width];
        let (unit, stats) = if let Some(buffers) = frozen {
            let Dual(v, dv) = x.map(|t| t.reshape(&layout))?;
            let inv = buffers[1].1.affine(1., eps)?.rsqrt()?.reshape(&axes)?;
            let z = v.sub(&buffers[0].1.reshape(&axes)?)?.mul(&inv)?;
            (Dual(z, dv.mul(&inv)?), Stats::Frozen(inv))
        } else {
            let Dual(v, dv) = x.map(|t| t.reshape(&rows))?;
            let (z, variance) = if rms {
                (
                    v.rms_norm(&[width], None, eps)?,
                    v.square()?.mean_dim(1, true)?,
                )
            } else {
                (
                    v.layer_norm(&[width], None, None, eps)?,
                    v.var_dim(1, 0, true)?,
                )
            };
            let inv = variance.affine(1., eps)?.rsqrt()?;
            let proj = z.mul(&dv)?.mean_dim(1, true)?;
            let mut residual = dv.sub(&z.mul(&proj)?)?;
            if !rms {
                residual = residual.sub(&dv.mean_dim(1, true)?)?;
            }
            let unit = Dual(z, residual.mul(&inv)?);
            let dinv = inv.square()?.mul(&proj)?.scale(-1.)?;
            let inv = Dual(inv, dinv);
            (
                unit,
                if rms {
                    Stats::Rms(inv)
                } else {
                    Stats::Centered(inv)
                },
            )
        };
        let affine = if let Some(w) = w {
            Some((
                Dual(w.reshape(&axes)?, dw[0].reshape(&axes)?),
                w.shape().to_vec(),
            ))
        } else {
            None
        };
        let mut dy = if let Some((a, _)) = &affine {
            unit.map(|t| t.reshape(&layout))?.product_tangent(a)?
        } else {
            unit.1.reshape(&layout)?
        };
        if let Some(db) = dw.get(1) {
            dy = dy.add(&db.reshape(&axes)?)?;
        }
        Ok((
            dy.reshape(shape)?,
            Self {
                unit,
                stats,
                affine,
                bias: dw.len() == 2,
                layout,
            },
        ))
    }

    pub(super) fn backward(
        self,
        g: Dual,
        mut weight: impl FnMut(usize, GpuTensor) -> Result<()>,
    ) -> Result<Dual> {
        let shape = g.0.shape();
        let mut seed = g.map(|t| t.reshape(&self.layout))?;
        if let Some((a, param)) = &self.affine {
            let axes = a.0.shape();
            let unit = self.unit.map(|t| t.reshape(&self.layout))?;
            weight(
                0,
                seed.product_tangent(&unit)?.fold_to(axes)?.reshape(param)?,
            )?;
            if self.bias {
                weight(1, seed.1.fold_to(axes)?.reshape(param)?)?;
            }
            seed = seed.mul(a)?;
        }
        let dx = match &self.stats {
            Stats::Frozen(inv) => seed.map(|t| t.mul(inv))?,
            Stats::Centered(inv) | Stats::Rms(inv) => {
                let seed = seed.map(|t| t.reshape(self.unit.0.shape()))?;
                let projection = seed.mul(&self.unit)?.map(|t| t.mean_dim(1, true))?;
                let mut residual = seed.sub(&self.unit.mul(&projection)?)?;
                if matches!(self.stats, Stats::Centered(_)) {
                    residual = residual.sub(&seed.map(|t| t.mean_dim(1, true))?)?;
                }
                residual.mul(inv)?
            }
        };
        dx.map(|t| t.reshape(shape))
    }
}
