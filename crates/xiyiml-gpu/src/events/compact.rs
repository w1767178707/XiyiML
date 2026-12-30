use super::*;
use GpuTensor16 as V;
use xiyiml::DType;

/// F16 or BF16 SpikeLinear snapshot. Weights use CPU [out, in] layout.
#[derive(Clone, Debug)]
pub struct GpuSpikeLinear16 {
    weight: V,
    bias: Option<V>,
    train_weight: bool,
    train_bias: bool,
}

#[derive(Debug)]
pub struct PackedLinearGrad16 {
    /// Dense surrogate gradients, including silent channels.
    pub grad_input: V,
    pub grad_weight: V,
    pub grad_bias: Option<V>,
}

impl Gpu {
    /// Upload a trainable snapshot in the selected 16-bit format.
    pub fn spike_linear16(&self, layer: &SpikeLinear, dtype: DType) -> Result<GpuSpikeLinear16> {
        packed16::format(dtype)?;
        let w = &layer.0.weight;
        let b = layer.0.bias.as_ref();
        if w.ndim() != 2 || b.is_some_and(|v| v.shape() != [w.shape()[0]]) {
            return Err(invalid("invalid SpikeLinear parameters"));
        }
        let upload = |p: &Tensor| self.upload16(&p.to_dtype(dtype)?);
        Ok(GpuSpikeLinear16 {
            weight: upload(w)?,
            bias: b.map(upload).transpose()?,
            train_weight: w.requires_grad(),
            train_bias: b.is_some_and(Tensor::requires_grad),
        })
    }
}

impl GpuPackedSpikes {
    fn compact_shape(&self, weight: &V, bias: Option<&V>) -> Result<Vec<usize>> {
        weight.check(&self.gpu, weight.dtype())?;
        let &[out, width] = weight.shape() else {
            return Err(invalid("packed spike weight must have shape [out, in]"));
        };
        if let Some(b) = bias {
            b.check(&self.gpu, weight.dtype())?;
        }
        if self.shape.last() != Some(&width) || bias.is_some_and(|b| b.shape() != [out]) {
            return Err(invalid("packed spike input or bias width mismatch"));
        }
        let mut shape = self.shape.clone();
        *shape.last_mut().unwrap() = out;
        Ok(shape)
    }

    fn compact_dispatch(
        &self,
        dst: &V,
        rhs: &V,
        out: usize,
        bias: Option<&V>,
        backward: bool,
    ) -> Result<()> {
        let width = *self.shape.last().unwrap();
        let rows = self.shape.iter().product::<usize>() / width;
        let mut cfg = dst.config(bias.is_some() as u32, 0.);
        cfg[4..8].copy_from_slice(&[rows as u32, width as u32, out as u32, self.frame]);
        let storage: [&Buffer; 4] = [
            &self.buffer,
            &dst.buffer,
            &rhs.buffer,
            bias.map_or(&self.gpu.0.dummy, |v| &v.buffer),
        ];
        if backward {
            dst.encode(26, &cfg, &storage[..3], grid_128(dst.numel().div_ceil(8)))
        } else {
            dst.encode(25, &cfg, &storage, grid_128(dst.numel().div_ceil(2)))
        }
    }

    /// Project packed spikes without materializing dense input or F32 weights.
    pub fn linear16(&self, weight: &V, bias: Option<&V>) -> Result<V> {
        let shape = self.compact_shape(weight, bias)?;
        let y = V::allocate(&self.gpu, &shape, weight.dtype())?;
        self.compact_dispatch(&y, weight, weight.shape()[0], bias, false)?;
        Ok(y)
    }
}

impl GpuSpikeLinear16 {
    pub fn weight(&self) -> &V {
        &self.weight
    }
    pub fn bias(&self) -> Option<&V> {
        self.bias.as_ref()
    }
    pub fn forward(&self, x: &GpuPackedSpikes) -> Result<V> {
        x.linear16(&self.weight, self.bias())
    }

    /// Indirect dispatch over active sites. Compact weights are read in place.
    pub fn forward_events(&self, x: &GpuSpikeEvents) -> Result<V> {
        x.gpu.segment(|| {
            let acc = x.project16(&self.weight, None)?;
            let Some(b) = self.bias() else {
                return acc.pack16(self.weight.dtype());
            };
            let y = V::allocate(&x.gpu, acc.shape(), b.dtype())?;
            let mut p = y.config(0, 0.);
            p[6] = b.numel() as u32;
            y.encode(
                27,
                &p,
                &[&acc.buffer, &y.buffer, &b.buffer],
                grid_128(y.numel().div_ceil(2)),
            )?;
            Ok(y)
        })
    }

    /// Active sites scatter dY into an F32 weight accumulator. All returned
    /// gradients are compact. Atomic order may differ from the bitstream VJP.
    pub fn vjp_events(&self, x: &GpuSpikeEvents, dy: &V) -> Result<PackedLinearGrad16> {
        x.gpu.segment(|| {
            let dw = x.project16(&self.weight, Some(dy))?.pack16(dy.dtype())?;
            self.gradients(x.shape(), dy, dw)
        })
    }

    /// F32 accumulation with compact storage for all gradients.
    pub fn vjp(&self, x: &GpuPackedSpikes, dy: &V) -> Result<PackedLinearGrad16> {
        let shape = x.compact_shape(&self.weight, self.bias())?;
        let gpu = &x.gpu;
        dy.check(gpu, self.weight.dtype())?;
        if dy.shape() != shape {
            return Err(invalid("packed output gradient shape mismatch"));
        }
        gpu.segment(|| {
            let out = self.weight.shape()[0];
            let grad_weight = V::allocate(gpu, self.weight.shape(), dy.dtype())?;
            x.compact_dispatch(&grad_weight, dy, out, None, true)?;
            self.gradients(x.shape(), dy, grad_weight)
        })
    }

    fn gradients(&self, shape: &[usize], dy: &V, grad_weight: V) -> Result<PackedLinearGrad16> {
        let out = self.weight.shape()[0];
        let matrix = dy.reshape(&[dy.numel() / out, out])?;
        let grad_input = matrix.matmul(&self.weight)?.reshape(shape)?;
        let grad_bias = self
            .bias
            .as_ref()
            .map(|_| matrix.reduce_axis(0, false, false, None))
            .transpose()?;
        Ok(PackedLinearGrad16 {
            grad_input,
            grad_weight,
            grad_bias,
        })
    }

    /// External-gradient SGD. Return dX with the pre-update weights.
    /// As in dense SpikeLinear, the caller owns loss scaling and finite checks.
    pub fn step_gradients(&mut self, x: &GpuPackedSpikes, dy: &V, lr: f32) -> Result<V> {
        self.update(lr, |layer| layer.vjp(x, dy))
    }

    /// External-gradient SGD directly from a resident event list.
    pub fn step_events(&mut self, x: &GpuSpikeEvents, dy: &V, lr: f32) -> Result<V> {
        self.update(lr, |layer| layer.vjp_events(x, dy))
    }

    fn update(
        &mut self,
        lr: f32,
        grad: impl FnOnce(&Self) -> Result<PackedLinearGrad16>,
    ) -> Result<V> {
        mlp::Update::sgd(lr)?;
        if !self.train_weight && !self.train_bias {
            return Err(invalid("no trainable spike parameters"));
        }
        let (dx, weight, bias) = self.weight.gpu.segment(|| {
            let g = grad(self)?;
            let weight = if self.train_weight {
                self.weight.sub_scaled(&g.grad_weight, lr)?
            } else {
                self.weight.clone()
            };
            let bias = match (&self.bias, g.grad_bias) {
                (Some(w), Some(db)) if self.train_bias => Some(w.sub_scaled(&db, lr)?),
                _ => self.bias.clone(),
            };
            Ok((g.grad_input, weight, bias))
        })?;
        self.weight = weight;
        self.bias = bias;
        Ok(dx)
    }
}
