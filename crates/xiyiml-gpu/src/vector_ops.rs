#[derive(Clone, Debug)]
pub struct GumbelSample {
    output: DeviceTensor,
    soft: DeviceTensor,
    axis: usize,
    tau: Real,
}
impl GumbelSample {
    pub fn output(&self) -> &DeviceTensor {
        &self.output
    }
    /// The derivative of a hard sample is that of the saved soft relaxation.
    pub fn vjp(&self, grad: &DeviceTensor) -> Result<DeviceTensor> {
        self.soft.softmax_vjp(self.axis, grad)?.scale(1. / self.tau)
    }
}

fn validate(x: &DeviceTensor, t: &DeviceTensor, shape: &[usize]) -> Result<()> {
    t.check(&x.gpu)?;
    if x.tokens.is_some() || t.tokens.is_some() || t.shape != shape {
        return Err(invalid(
            "expected matching floating vector inputs or gradients",
        ));
    }
    Ok(())
}

fn config(dims: [u32; 6], p: Real, eps: Real) -> [u32; 10] {
    let mut cfg = [0; 10];
    cfg[..6].copy_from_slice(&dims);
    let scalars = [p, eps];
    let bits = bytemuck::cast_slice(&scalars);
    cfg[6..6 + bits.len()].copy_from_slice(bits);
    cfg
}
impl DeviceTensor {
    fn vector_dispatch(&self, op: usize, p: [u32; 10], buffers: &[&Buffer]) -> Result<()> {
        let k = kernels(&self.gpu)?;
        self.gpu.record(|enc| {
            self.gpu
                .dispatch(enc, &k[op], &p, buffers, grid_128(p[0] as usize))
        })
    }
    // mode=0 returns the reduced norm, 1 normalizes, 2 preserves the derivative
    // of the unclamped norm for cosine similarity.
    fn vector_op(
        &self,
        p: Real,
        dim: isize,
        eps: Real,
        mode: u32,
        keepdim: bool,
        grad: Option<&Self>,
    ) -> Result<Self> {
        if self.tokens.is_some() || p.is_nan() || (mode != 0 && (!eps.is_finite() || eps <= 0.)) {
            return Err(invalid("invalid floating vector, norm order or epsilon"));
        }
        let axis = self.reduction_axis(dim)?;
        let width = self.shape[axis];
        let stride = self.shape[axis + 1..].iter().product::<usize>();
        let mut shape = self.shape.clone();
        if mode == 0 {
            if keepdim {
                shape[axis] = 1;
            } else {
                shape.remove(axis);
            }
        }
        let cfg = config(
            [
                (self.numel() / width) as u32,
                width as u32,
                stride as u32,
                mode,
                0,
                0,
            ],
            p,
            eps,
        );
        if let Some(dy) = grad {
            validate(self, dy, &shape)?;
            let out = Self::allocate(&self.gpu, self.shape())?;
            self.vector_dispatch(
                1,
                cfg,
                &[self.buffer(), self.buffer(), out.buffer(), dy.buffer()],
            )?;
            Ok(out)
        } else {
            let out = Self::allocate(&self.gpu, &shape)?;
            self.vector_dispatch(0, cfg, &[self.buffer(), self.buffer(), out.buffer()])?;
            Ok(out)
        }
    }

    pub fn vector_norm(&self, p: Real, dim: isize, keepdim: bool) -> Result<Self> {
        self.vector_op(p, dim, 0., 0, keepdim, None)
    }
    pub fn vector_norm_vjp(&self, p: Real, dim: isize, keepdim: bool, grad: &Self) -> Result<Self> {
        self.vector_op(p, dim, 0., 0, keepdim, Some(grad))
    }
    pub fn normalize(&self, p: Real, dim: isize, eps: Real) -> Result<Self> {
        self.vector_op(p, dim, eps, 1, true, None)
    }
    pub fn normalize_vjp(&self, p: Real, dim: isize, eps: Real, grad: &Self) -> Result<Self> {
        self.vector_op(p, dim, eps, 1, true, Some(grad))
    }

    fn pair(&self, y: &Self) -> Result<(Self, Self)> {
        validate(self, y, y.shape())?;
        let (shape, _) = map::broadcast_params(0, self.shape(), y.shape())?;
        Ok((self.broadcast_to(&shape)?, y.broadcast_to(&shape)?))
    }
    pub fn cosine_similarity(&self, y: &Self, dim: isize, eps: Real) -> Result<Self> {
        self.gpu.segment(|| {
            let (a, b) = self.pair(y)?;
            a.normalize(2., dim, eps)?
                .mul(&b.normalize(2., dim, eps)?)?
                .sum_dim(dim, false)
        })
    }
    pub fn cosine_similarity_vjp(
        &self,
        y: &Self,
        dim: isize,
        eps: Real,
        grad: &Self,
    ) -> Result<(Self, Self)> {
        self.gpu.segment(|| {
            let (a, b) = self.pair(y)?;
            let mut shape = a.shape.clone();
            shape.remove(a.reduction_axis(dim)?);
            validate(self, grad, &shape)?;
            let d = grad.unsqueeze(dim)?;
            let reverse = |u: &Self, v: &Self| {
                let g = d.mul(&v.normalize(2., dim, eps)?)?;
                u.vector_op(2., dim, eps, 2, true, Some(&g))
            };
            Ok((
                reverse(&a, &b)?.fold_to(self.shape())?,
                reverse(&b, &a)?.fold_to(y.shape())?,
            ))
        })
    }
    pub fn pairwise_distance(&self, y: &Self, p: Real, eps: Real, keepdim: bool) -> Result<Self> {
        self.gpu.segment(|| {
            validate(self, y, y.shape())?;
            self.sub(y)?.affine(1., eps)?.vector_norm(p, -1, keepdim)
        })
    }
    pub fn pairwise_distance_vjp(
        &self,
        y: &Self,
        p: Real,
        eps: Real,
        keepdim: bool,
        grad: &Self,
    ) -> Result<(Self, Self)> {
        self.gpu.segment(|| {
            validate(self, y, y.shape())?;
            let d = self
                .sub(y)?
                .affine(1., eps)?
                .vector_norm_vjp(p, -1, keepdim, grad)?;
            Ok((d.fold_to(self.shape())?, d.fold_to(y.shape())?.scale(-1.)?))
        })
    }

    fn distance_config(&self, y: Option<&Self>, p: Real) -> Result<(Self, Self, Self, [u32; 10])> {
        let rhs = y.unwrap_or(self);
        validate(self, rhs, rhs.shape())?;
        if p.is_nan() || p < 0. {
            return Err(invalid("distance order must be nonnegative"));
        }
        let [.., rows, width] = self.shape[..] else {
            return Err(invalid("distance needs rows of feature vectors"));
        };
        let [.., cols, w] = rhs.shape[..] else {
            return Err(invalid("expected a second feature matrix"));
        };
        if w != width {
            return Err(invalid("distance feature widths differ"));
        }
        let mut shape = map::broadcast_params(
            0,
            &self.shape[..self.shape.len() - 2],
            &rhs.shape[..rhs.shape.len() - 2],
        )?
        .0;
        let expand = |x: &Self, n| {
            let mut dims = shape.clone();
            dims.extend([n, width]);
            x.broadcast_to(&dims)
        };
        let a = expand(self, rows)?;
        let b = expand(rhs, cols)?;
        if y.is_none() {
            if self.shape.len() != 2 || rows < 2 {
                return Err(invalid("pdist requires a matrix with at least two rows"));
            }
            shape.push(
                rows.checked_mul(rows - 1)
                    .ok_or_else(|| invalid("too many row pairs"))?
                    / 2,
            );
        } else {
            shape.extend([rows, cols]);
        }
        let out = Self::allocate(&self.gpu, &shape)?;
        let cfg = config(
            [
                out.numel() as u32,
                width as u32,
                1,
                if y.is_none() { 3 } else { 4 },
                rows as u32,
                cols as u32,
            ],
            p,
            0.,
        );
        Ok((a, b, out, cfg))
    }
    fn distances(
        &self,
        y: Option<&Self>,
        p: Real,
        grad: Option<&Self>,
    ) -> Result<(Self, Option<Self>)> {
        self.gpu.segment(|| {
            let (a, b, out, cfg) = self.distance_config(y, p)?;
            if let Some(d) = grad {
                validate(self, d, out.shape())?;
            }
            self.vector_dispatch(0, cfg, &[a.buffer(), b.buffer(), out.buffer()])?;
            let Some(d) = grad else {
                return Ok((out, None));
            };
            let reverse = |x: &Self, v: &Self, swap: bool| {
                let dx = Self::allocate(&self.gpu, x.shape())?;
                let mut params = cfg;
                params[0] = x.numel() as u32;
                if swap {
                    params[3] = 5;
                    params.swap(4, 5);
                }
                self.vector_dispatch(
                    2,
                    params,
                    &[
                        x.buffer(),
                        v.buffer(),
                        dx.buffer(),
                        d.buffer(),
                        out.buffer(),
                    ],
                )?;
                Ok::<_, Error>(dx)
            };
            let da = reverse(&a, &b, false)?.fold_to(self.shape())?;
            let db = if let Some(y) = y {
                Some(reverse(&b, &a, true)?.fold_to(y.shape())?)
            } else {
                None
            };
            Ok((da, db))
        })
    }
    pub fn pdist(&self, p: Real) -> Result<Self> {
        Ok(self.distances(None, p, None)?.0)
    }
    pub fn pdist_vjp(&self, p: Real, grad: &Self) -> Result<Self> {
        Ok(self.distances(None, p, Some(grad))?.0)
    }
    pub fn cdist(&self, y: &Self, p: Real) -> Result<Self> {
        Ok(self.distances(Some(y), p, None)?.0)
    }
    pub fn cdist_vjp(&self, y: &Self, p: Real, grad: &Self) -> Result<(Self, Self)> {
        let (dx, dy) = self.distances(Some(y), p, Some(grad))?;
        Ok((dx, dy.expect("second distance input")))
    }

    /// Convert checked integer IDs from Gpu::tokens to a floating-point indicator tensor.
    pub fn one_hot(&self, classes: Option<usize>) -> Result<Self> {
        let info = self
            .tokens
            .filter(|i| i.integer)
            .ok_or_else(|| invalid("one_hot requires integer IDs from Gpu::tokens"))?;
        let width = classes.unwrap_or(info.max + 1);
        if width <= info.max {
            return Err(invalid("one_hot index outside classes"));
        }
        let mut shape = self.shape.clone();
        shape.push(width);
        let out = Self::allocate(&self.gpu, &shape)?;
        self.vector_dispatch(
            3,
            config([out.numel() as u32, width as u32, 0, 0, 0, 0], 0., 0.),
            &[self.buffer(), out.buffer(), &self.gpu.0.dummy],
        )?;
        Ok(out)
    }

    /// Sample from a device stream. Every command replay draws fresh noise.
    pub fn gumbel_softmax(
        &self,
        tau: Real,
        hard: bool,
        dim: isize,
        rng: &mut GpuRng,
    ) -> Result<GumbelSample> {
        let axis = self.reduction_axis(dim)?;
        if self.tokens.is_some() || !tau.is_finite() || tau <= 0. || !tau.recip().is_finite() {
            return Err(invalid("expected floating logits and positive temperature"));
        }
        let stream = rng.stream_for(self)?;
        self.gpu.segment(|| {
            let noisy = Self::allocate(&self.gpu, self.shape())?;
            let n = self.numel() as u32;
            self.vector_dispatch(
                3,
                config([n, 0, 0, 1, 0, 0], 0., tau),
                &[self.buffer(), noisy.buffer(), stream],
            )?;
            self.vector_dispatch(4, config([1, n, 0, 0, 0, 0], 0., 0.), &[stream])?;
            let soft = noisy.softmax(axis)?;
            let output = if hard {
                let width = self.shape[axis] as u32;
                let stride = self.shape[axis + 1..].iter().product::<usize>() as u32;
                let one = Self::allocate(&self.gpu, self.shape())?;
                self.vector_dispatch(
                    3,
                    config([n / width, width, stride, 2, 0, 0], 0., 0.),
                    &[soft.buffer(), one.buffer(), &self.gpu.0.dummy],
                )?;
                one
            } else {
                soft.clone()
            };
            Ok(GumbelSample {
                output,
                soft,
                axis,
                tau,
            })
        })
    }
}
