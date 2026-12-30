//! Directional derivatives of binary and row-wise pullbacks.
use super::*;

impl Dual {
    pub(super) fn binary_rule(
        &self,
        other: &Self,
        op: &F,
        y: GpuTensor,
    ) -> Result<(Dual, Rule<'static>)> {
        let code = match op {
            F::Minimum => 36,
            F::Maximum => 37,
            F::Atan2 => 61,
            F::LogAddExp => 64,
            F::LogAddExp2 => 65,
            F::Hypot => 66,
            _ => return Err(invalid("expected a binary derivative rule")),
        };
        let one = y.gpu.allocate(y.shape())?.affine(0., 1.)?;
        // Keep the slopes at output shape. The graph reduces broadcast axes
        // only after multiplying them by the incoming adjoints.
        let (a, b) = self.0.binary_vjp(code, &other.0, &one)?;
        let dx = &self.1;
        let dz = &other.1;
        let dy = a.mul(dx)?.add(&b.mul(dz)?)?;
        let (da, db) = match op {
            F::Minimum | F::Maximum => {
                let zero = y.gpu.allocate(y.shape())?;
                (zero.clone(), zero)
            }
            F::LogAddExp | F::LogAddExp2 => {
                let mut v = a.mul(&b)?.mul(&dx.sub(dz)?)?;
                if matches!(op, F::LogAddExp2) {
                    v = v.scale(std::f32::consts::LN_2)?;
                }
                (v.clone(), v.neg()?)
            }
            F::Atan2 => {
                let inv = a.square()?.add(&b.square()?)?;
                let rel = a.mul(dz)?.sub(&b.mul(dx)?)?.scale(2.)?;
                (
                    inv.mul(dz)?.sub(&rel.mul(&a)?)?,
                    inv.mul(dx)?.add(&rel.mul(&b)?)?.neg()?,
                )
            }
            F::Hypot => (
                dx.sub(&dy.mul(&a)?)?.div(&y)?,
                dz.sub(&dy.mul(&b)?)?.div(&y)?,
            ),
            _ => unreachable!(),
        };
        Ok((Dual(y, dy), Rule::Product(Dual(a, da), Dual(b, db))))
    }

    pub(super) fn row_rule(&self, op: &F, y: GpuTensor) -> Result<(Dual, Rule<'static>)> {
        let (dim, code, correction) = match *op {
            F::Amax(d, _) => (d, 13, 0),
            F::Amin(d, _) => (d, 14, 0),
            F::Var(d, c, _) => (d, 15, c),
            F::Std(d, c, _) => (d, 16, c),
            F::LogSumExp(d, _) => (d, 17, 0),
            F::MaxFirst(..) | F::MinFirst(..) if self.0.shape.is_empty() => {
                let slope = Dual(y.gpu.allocate(&[])?.affine(0., 1.)?, y.gpu.allocate(&[])?);
                return Ok((self.clone(), Rule::Point(slope)));
            }
            F::MaxFirst(d, _) | F::MinFirst(d, _) => (d, 26, 0),
            _ => return Err(invalid("expected a reduction derivative rule")),
        };
        let shape = self.0.shape();
        let axis = self.0.reduction_axis(dim)?;
        let one = y.gpu.allocate(y.shape())?.affine(0., 1.)?;
        let slope = self.0.row_vjp(dim, code, correction, &y, &one)?;
        let dx = &self.1;
        let dy = slope.mul(dx)?.sum_dim(dim, true)?;
        let row = dy.shape().to_vec();
        let ds = match op {
            F::Var(..) | F::Std(..) => {
                let centered = dx
                    .sub(&dx.mean_dim(dim, true)?)?
                    .scale(1. / (shape[axis] - correction) as f32)?;
                if matches!(op, F::Var(..)) {
                    centered.scale(2.)?
                } else {
                    let std = y.reshape(&row)?;
                    let v = centered.sub(&slope.mul(&dy)?)?.div(&std)?;
                    std.where_positive(&v, &y.gpu.allocate(&[])?)?
                }
            }
            F::LogSumExp(..) => slope.mul(&dx.sub(&dy)?)?,
            _ => y.gpu.allocate(shape)?,
        };
        let tangent = dy.reshape(y.shape())?;
        Ok((Dual(y, tangent), Rule::Row(Dual(slope, ds), row)))
    }
}

impl Dual {
    pub(super) fn regression_rule(
        &self,
        other: &Dual,
        loss: nn::RegressionLoss,
        y: GpuTensor,
    ) -> Result<(Dual, Rule<'static>)> {
        let gpu = &y.gpu;
        let one = gpu.allocate(&[])?.affine(0., 1.)?;
        let slope = self.0.regression_vjp(&other.0, loss, &one)?;
        let delta = self.sub(other)?;
        let dy = slope.mul(&delta.1)?.sum()?;
        let interior = |limit: f64, scale: f64| -> Result<GpuTensor> {
            let gate = delta.0.abs()?.affine(-1., limit as f32)?;
            let value = delta.1.scale((scale / delta.1.numel() as f64) as f32)?;
            gate.where_positive(&value, &gpu.allocate(&[])?)
        };
        let ds = match loss {
            nn::RegressionLoss::Huber(radius) => interior(radius, 1.)?,
            nn::RegressionLoss::SmoothL1(beta) if beta > 0. => interior(beta, beta.recip())?,
            nn::RegressionLoss::Mae | nn::RegressionLoss::SmoothL1(_) => {
                gpu.allocate(slope.shape())?
            }
            nn::RegressionLoss::Mse => unreachable!("MSE uses a fused direction"),
        };
        Ok((Dual(y, dy), Rule::Regression(Dual(slope, ds))))
    }

    fn scans(&self) -> Result<&[ComputePipeline; 2]> {
        let gpu = &self.0.gpu;
        gpu.cached_program(
            &gpu.0.scan_higher,
            ["forward", "reverse"],
            &[],
            include_str!("scan.wgsl"),
        )
    }
    pub(super) fn scan_rule(
        &self,
        d: isize,
        log: bool,
        y: GpuTensor,
    ) -> Result<(Dual, Rule<'static>)> {
        let shape = y.shape();
        let gpu = &y.gpu;
        let (width, stride) = if shape.is_empty() {
            (1, 1)
        } else {
            let axis = y.reduction_axis(d)?;
            (shape[axis], shape[axis + 1..].iter().product::<usize>())
        };
        let p = [
            (y.numel() / width) as u32,
            width as u32,
            stride as u32,
            log as u32,
        ];
        let dy = gpu.allocate(shape)?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &self.scans()?[0],
                &p,
                &[&self.0.buffer, &self.1.buffer, &y.buffer, &dy.buffer],
                grid_128(p[0] as usize),
            )
        })?;
        Ok((Dual(y, dy), Rule::Scan(p)))
    }
    pub(super) fn scan_reverse(&self, p: [u32; 4], out: &Dual, g: &Dual) -> Result<Dual> {
        let gpu = &self.0.gpu;
        let dx = self.map(|v| gpu.allocate(v.shape()))?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &self.scans()?[1],
                &p,
                &[
                    &self.0.buffer,
                    &self.1.buffer,
                    &out.0.buffer,
                    &out.1.buffer,
                    &g.0.buffer,
                    &g.1.buffer,
                    &dx.0.buffer,
                    &dx.1.buffer,
                ],
                grid_128(p[0] as usize),
            )
        })?;
        Ok(dx)
    }
}
