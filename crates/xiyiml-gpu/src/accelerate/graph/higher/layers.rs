//! Device-local rules for parameterized, stochastic and spatial layers.
use super::*;
use configured_conv::Convolution;
use pooling::PoolOp;
mod batch;
mod norm;
use norm::Norm;

pub(super) enum Layer<'a> {
    Conv(&'a Convolution, Box<Convolution>, bool),
    Sample(GpuTensor),
    PRelu(&'a GpuTensor, GpuTensor, Vec<usize>),
    Pool(Box<PoolOp<'a>>),
    Resample(&'a nn::Upsample),
    Rearrange(&'a rearrange::Rearrange),
    Bilinear(&'a GpuTensor, &'a [GpuTensor]),
    Norm(Box<Norm>),
    Batch(batch::Batch),
    Registered(&'a registry::Registered, &'a [GpuTensor]),
}

impl<'a> Layer<'a> {
    pub(super) fn forward(
        layer: &'a Kernel<'_>,
        x: &Dual,
        dw: &'a [GpuTensor],
    ) -> Result<(Dual, Self)> {
        let Dual(v, dv) = x;
        let primal = || layer.run(v);
        match layer {
            Kernel::Conv(c, relu) => {
                // d(C(x,w)+b) = C(dx,w)+C(x,dw)+db. Preserve the exact
                // configured padding, groups, transposition and stride.
                let y = primal()?;
                let mut linear = c.clone();
                if let Some(b) = &c.layer.bias {
                    linear.layer.bias = Some(v.gpu.allocate(b.shape())?);
                }
                let mut direction = c.clone();
                direction.layer.weight = dw[0].clone();
                direction.layer.bias = dw.get(1).cloned();
                let mut dy = linear
                    .forward(dv, false)?
                    .add(&direction.forward(v, false)?)?;
                if *relu {
                    dy = y.activation_vjp(Activation::Relu, &dy)?;
                }
                Ok((Dual(y, dy), Self::Conv(c, direction, *relu)))
            }
            Kernel::Dropout(d) => Self::sample(dv, d.sampled(v)?),
            Kernel::RRelu(r) => Self::sample(dv, r.sampled(v)?),
            Kernel::PRelu(w) => {
                let y = primal()?;
                let mut shape = vec![1; v.shape().len()];
                if w.numel() > 1 {
                    shape[1] = w.numel();
                }
                let ds = v.where_positive(&v.gpu.allocate(&[])?, &dw[0].reshape(&shape)?)?;
                let dy = v.prelu_input(w, Some(dv))?.add(&v.mul(&ds)?)?;
                Ok((Dual(y, dy), Self::PRelu(w, ds, shape)))
            }
            Kernel::Pool(k, s, p, include) => {
                let mut config = nn::PoolConfig::new(*k);
                config.stride = s.to_vec();
                config.padding = p.to_vec();
                let layer = if let Some(flag) = include {
                    config.count_include_pad = *flag;
                    nn::PoolNd::avg(config)?
                } else {
                    nn::PoolNd::max(config)?
                };
                Self::pool(x, Box::new(PoolOp::standard(&layer)?), primal)
            }
            Kernel::Adaptive(size, maximum) => {
                let layer = nn::AdaptivePoolNd::new(*size, *maximum)?;
                Self::pool(x, Box::new(PoolOp::adaptive(&layer)?), primal)
            }
            Kernel::PoolNd(op) => Self::pool(x, op.clone(), primal),
            Kernel::Bilinear(w, _) => {
                let dy = dv
                    .bilinear(v, w, None)?
                    .add(&v.bilinear(dv, w, None)?)?
                    .add(&v.bilinear(v, &dw[0], dw.get(1))?)?;
                Ok((Dual(primal()?, dy), Self::Bilinear(w, dw)))
            }
            Kernel::Rearrange(op) => Ok((x.map(|t| op.forward(t))?, Self::Rearrange(op))),
            Kernel::BatchNorm(layer) => {
                let (y, tape) = batch::Batch::forward(layer, x, dw)?;
                Ok((y, Self::Batch(tape)))
            }
            Kernel::Norm(..) | Kernel::ChannelNorm(_) => {
                // Run the normal primal exactly once for tracked instance statistics.
                let y = primal()?;
                let (dy, stats) = Norm::forward(layer, x, dw)?;
                Ok((Dual(y, dy), Self::Norm(Box::new(stats))))
            }
            Kernel::Registered(r) => {
                let y = r.forward(v)?;
                let dy = r.jvp(v, &y, dv, dw)?;
                Ok((Dual(y, dy), Self::Registered(r, dw)))
            }
            Kernel::Resample(l) => Ok((x.map(|v| layer.run(v))?, Self::Resample(l))),
            _ => Err(invalid("unsupported GPU layer in graph HVP")),
        }
    }
    fn sample(dx: &GpuTensor, (y, s): (GpuTensor, GpuTensor)) -> Result<(Dual, Self)> {
        Ok((Dual(y, dx.mul(&s)?), Self::Sample(s)))
    }
    fn pool(
        x: &Dual,
        op: Box<PoolOp<'a>>,
        primal: impl FnOnce() -> Result<GpuTensor>,
    ) -> Result<(Dual, Self)> {
        // Keep the original 2D kernels for the primal. Only fractional
        // pools need a private copy to retain one winner tape per node.
        let y = if op.is_fractional() {
            op.run(&x.0.gpu, &x.0, None)?
        } else {
            primal()?
        };
        let dy = op.jvp(&x.0, &x.1)?;
        Ok((Dual(y, dy), Self::Pool(op)))
    }

    pub(super) fn backward(
        self,
        x: &Dual,
        y: &Dual,
        g: Dual,
        mut weight: impl FnMut(usize, GpuTensor) -> Result<()>,
    ) -> Result<Dual> {
        let Dual(v, dv) = x;
        match self {
            Self::Conv(c, d, relu) => {
                let g = if relu {
                    g.map(|t| y.0.activation_vjp(Activation::Relu, t))?
                } else {
                    g
                };
                let (base, _, _) = c.backward_selected(v, &g.0, true, false, false)?;
                let (dx, dw, db) =
                    c.backward_selected(v, &g.1, true, true, c.layer.bias.is_some())?;
                // One call supplies both mixed terms, C_x^T(g,dw) and C_w^T(dx,g).
                let (cross_x, cross_w, _) = d.backward_selected(dv, &g.0, true, true, false)?;
                weight(0, dw.unwrap().add(&cross_w.unwrap())?)?;
                if let Some(db) = db {
                    weight(1, db)?;
                }
                Ok(Dual(base.unwrap(), dx.unwrap().add(&cross_x.unwrap())?))
            }
            Self::Sample(s) => g.map(|t| t.mul(&s)),
            Self::PRelu(w, ds, shape) => {
                let d = v.where_positive(&v.gpu.allocate(&[])?, &x.product_tangent(&g)?)?;
                weight(0, d.fold_to(&shape)?.reshape(w.shape())?)?;
                Ok(Dual(
                    v.prelu_input(w, Some(&g.0))?,
                    v.prelu_input(w, Some(&g.1))?.add(&ds.mul(&g.0)?)?,
                ))
            }
            Self::Pool(op) => {
                let primal = if op.is_fractional() {
                    op.clone().run(&v.gpu, v, Some(&g.0))?
                } else {
                    op.run(&v.gpu, v, Some(&g.0))?
                };
                Ok(Dual(primal, op.run(&v.gpu, v, Some(&g.1))?))
            }
            Self::Rearrange(op) => g.map(|t| op.reverse(v, t)),
            Self::Bilinear(w, dw) => {
                // For tied inputs the two mixed contractions also supply
                // the ordinary left and right input adjoints.
                let left = dv.bilinear_vjp(v, w, None, &g.0)?;
                let right = v.bilinear_vjp(dv, w, None, &g.0)?;
                let seed = v.bilinear_vjp(v, w, dw.get(1), &g.1)?;
                let table = v.bilinear_vjp(v, &dw[0], None, &g.0)?;
                weight(
                    0,
                    seed.grad_weight
                        .add(&left.grad_weight)?
                        .add(&right.grad_weight)?,
                )?;
                if let Some(db) = seed.grad_bias {
                    weight(1, db)?;
                }
                let base = left.grad_left.add(&right.grad_right)?;
                let cross = left.grad_right.add(&right.grad_left)?;
                let dg = seed.grad_left.add(&seed.grad_right)?;
                let dp = table.grad_left.add(&table.grad_right)?;
                Ok(Dual(base, dg.add(&cross)?.add(&dp)?))
            }
            Self::Norm(stats) => stats.backward(g, weight),
            Self::Batch(tape) => tape.backward(x, g, weight),
            Self::Registered(r, dw) => {
                let (base, _) = r.backward(v, &y.0, &g.0)?;
                let (dx, grads) = r.backward(v, &y.0, &g.1)?;
                let (cross, mixed) = r.hvp(v, &y.0, &g.0, dv, dw)?;
                for (i, (a, b)) in grads.into_iter().zip(mixed).enumerate() {
                    weight(i, a.add(&b)?)?;
                }
                Ok(Dual(base, dx.add(&cross)?))
            }
            Self::Resample(l) => {
                g.map(|t| v.interpolate_vjp(&l.output_size, l.mode, l.align_corners, t))
            }
        }
    }
}

impl Dual {
    pub(super) fn softmin(&self, d: isize) -> Result<(Self, Rule<'static>)> {
        let y = self.0.softmin(d)?;
        let dy = y.softmin_vjp(d, &self.1)?;
        Ok((Self(y, dy), Rule::Softmin(self.0.reduction_axis(d)?)))
    }

    pub(super) fn glu(&self, d: isize) -> Result<(Self, Rule<'static>)> {
        let y = self.0.glu(d)?;
        let axis = self.0.reduction_axis(d)?;
        let half = y.shape()[axis];
        let a = self.map(|t| t.narrow(axis, 0, half))?;
        let b = self.map(|t| t.narrow(axis, half, half))?;
        let sig = b.0.activate(Activation::Sigmoid)?;
        let slope = b.slope(&[Activation::Sigmoid.params()?], &sig)?;
        let gate = Self(sig, b.1.mul(&slope.0)?);
        let dy = a.product_tangent(&gate)?;
        Ok((
            Self(y, dy),
            Rule::Glu(axis, Box::new([gate, a.mul(&slope)?])),
        ))
    }
}
