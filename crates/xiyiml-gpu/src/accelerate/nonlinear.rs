use super::*;

fn grid(n: u32) -> [u32; 2] {
    [n.min(65535), n.div_ceil(65535)]
}

impl GpuTensor {
    fn upstream<'a>(&'a self, shape: &[usize], grad: Option<&'a Self>) -> Result<&'a Buffer> {
        if let Some(g) = grad {
            self.gpu.check(g)?;
            if g.shape() != shape {
                return Err(Error::InvalidShape(
                    "activation gradient shape mismatch".into(),
                ));
            }
            Ok(&g.buffer)
        } else {
            Ok(&self.gpu.0.dummy)
        }
    }

    pub fn glu(&self, axis: isize) -> Result<Self> {
        self.glu_impl(axis, None)
    }

    pub fn glu_vjp(&self, axis: isize, grad: &Self) -> Result<Self> {
        self.glu_impl(axis, Some(grad))
    }

    fn glu_impl(&self, axis: isize, grad: Option<&Self>) -> Result<Self> {
        let axis = self.reduction_axis(axis)?;
        let mut shape = self.shape.clone();
        if !shape[axis].is_multiple_of(2) {
            return Err(Error::InvalidShape("GLU needs an even axis".into()));
        }
        shape[axis] /= 2;
        let stride = shape[axis..].iter().product::<usize>() as u32;
        let n = (self.numel() / 2) as u32;
        let dy = self.upstream(&shape, grad)?;
        let dst = self
            .gpu
            .allocate(if grad.is_some() { &self.shape } else { &shape })?;
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &self.gpu.0.nonlinear[0],
                &[n, stride, 0, grad.is_some() as u32, 0, 0, 0, 0],
                &[&self.buffer, dy, &dst.buffer],
                grid(n.div_ceil(256)),
            )?;
            Ok(dst)
        })
    }

    /// Shared scalar or one learned slope per channel on dimension 1.
    pub fn prelu(&self, weight: &Self) -> Result<Self> {
        self.prelu_input(weight, None)
    }

    /// Returns gradients for the input and the slope, respectively.
    pub fn prelu_vjp(&self, weight: &Self, grad: &Self) -> Result<(Self, Self)> {
        self.gpu.segment(|| {
            Ok((
                self.prelu_input(weight, Some(grad))?,
                self.prelu_slope(weight, grad)?,
            ))
        })
    }

    fn prelu_layout(&self, weight: &Self, reverse: bool) -> Result<[u32; 8]> {
        self.gpu.check(weight)?;
        let channels = weight.numel();
        if weight.shape.len() > 1 || (channels != 1 && self.shape.get(1) != Some(&channels)) {
            return Err(Error::InvalidShape("PReLU channel mismatch".into()));
        }
        let stride = if channels == 1 {
            self.numel()
        } else {
            self.shape[2..].iter().product()
        };
        Ok([
            self.numel() as u32,
            stride as u32,
            channels as u32,
            reverse as u32,
            0,
            0,
            0,
            0,
        ])
    }

    pub(super) fn prelu_input(&self, weight: &Self, grad: Option<&Self>) -> Result<Self> {
        let p = self.prelu_layout(weight, grad.is_some())?;
        let dy = self.upstream(&self.shape, grad)?;
        let dst = self.gpu.allocate(&self.shape)?;
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &self.gpu.0.nonlinear[1],
                &p,
                &[&self.buffer, dy, &dst.buffer, &weight.buffer],
                grid(p[0].div_ceil(256)),
            )?;
            Ok(dst)
        })
    }

    pub(super) fn prelu_slope(&self, weight: &Self, grad: &Self) -> Result<Self> {
        let mut p = self.prelu_layout(weight, true)?;
        let dy = self.upstream(&self.shape, Some(grad))?;
        // A shared slope still needs enough workgroups to saturate the device.
        let blocks = (p[0] / p[2]).div_ceil(4096).min(256);
        p[4] = blocks;
        let partial = self.gpu.allocate(&[blocks as usize, weight.numel()])?;
        self.gpu.segment(|| {
            self.gpu.record(|enc| {
                self.gpu.dispatch(
                    enc,
                    &self.gpu.0.nonlinear[2],
                    &p,
                    &[&self.buffer, dy, &partial.buffer],
                    grid(p[2] * blocks),
                )
            })?;
            if blocks == 1 {
                partial.reshape(&weight.shape)
            } else {
                partial.sum_dim(0, false)?.reshape(&weight.shape)
            }
        })
    }

    pub fn local_response_norm(&self, layer: &nn::LocalResponseNorm) -> Result<Self> {
        self.local_impl(layer, None)
    }

    /// Pass the output of this same layer and the upstream gradient.
    pub fn local_response_norm_vjp(
        &self,
        layer: &nn::LocalResponseNorm,
        y: &Self,
        grad: &Self,
    ) -> Result<Self> {
        self.local_impl(layer, Some((y, grad)))
    }

    fn local_impl(
        &self,
        layer: &nn::LocalResponseNorm,
        back: Option<(&Self, &Self)>,
    ) -> Result<Self> {
        if self.shape.len() < 3 {
            return Err(Error::InvalidShape(
                "expected [batch,channels,spatial...]".into(),
            ));
        }
        let (size, alpha, beta, k) = layer.config();
        let a = (alpha / size as f64) as f32;
        let k = k as f32;
        let beta = beta as f32;
        if !a.is_finite() || !beta.is_finite() || !k.is_finite() || k <= 0. {
            return Err(invalid(
                "invalid F32 local response normalization parameters",
            ));
        }
        let stride = self.shape[2..].iter().product::<usize>() as u32;
        let p = [
            self.numel() as u32,
            stride,
            self.shape[1] as u32,
            back.is_some() as u32,
            size.min(u32::MAX as usize) as u32,
            a.to_bits(),
            beta.to_bits(),
            k.to_bits(),
        ];
        let dy = self.upstream(&self.shape, back.map(|(_, g)| g))?;
        let temp = self.gpu.allocate(&self.shape)?;
        let groups = grid(p[0].div_ceil(256));
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &self.gpu.0.nonlinear[3],
                &p,
                &[&self.buffer, &temp.buffer],
                groups,
            )?;
            let Some((y, _)) = back else {
                return Ok(temp);
            };
            let y = self.upstream(&self.shape, Some(y))?;
            let dst = self.gpu.allocate(&self.shape)?;
            self.gpu.dispatch(
                enc,
                &self.gpu.0.nonlinear[4],
                &p,
                &[&self.buffer, dy, &dst.buffer, y, &temp.buffer],
                groups,
            )?;
            Ok(dst)
        })
    }
}
