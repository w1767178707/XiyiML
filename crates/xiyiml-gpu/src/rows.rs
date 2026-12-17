use super::*;

impl GpuTensor {
    pub fn sum_dim(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 0, 0)
    }
    pub fn mean_dim(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 1, 0)
    }
    pub fn max_dim(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 2, 0)
    }
    pub fn min_dim(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 3, 0)
    }
    pub fn var_dim(&self, axis: isize, correction: usize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 10, correction)
    }
    pub fn std_dim(&self, axis: isize, correction: usize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 11, correction)
    }
    pub fn logsumexp(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(axis, keepdim, 12, 0)
    }
    pub fn cumsum(&self, axis: isize) -> Result<Self> {
        self.scan_sum(axis, false)
    }
    pub fn cumprod(&self, dim: isize) -> Result<Self> {
        self.prefix(dim, 22, None)
    }
    pub fn logcumsumexp(&self, dim: isize) -> Result<Self> {
        self.prefix(dim, 23, None)
    }
    pub fn cumprod_vjp(&self, dim: isize, output: &Self, grad: &Self) -> Result<Self> {
        self.prefix(dim, 24, Some((output, grad)))
    }
    pub fn logcumsumexp_vjp(&self, dim: isize, output: &Self, grad: &Self) -> Result<Self> {
        self.prefix(dim, 25, Some((output, grad)))
    }
    fn prefix(&self, dim: isize, op: u32, backward: Option<(&Self, &Self)>) -> Result<Self> {
        let (mut y, mut dy) = (None, None);
        if let Some((out, grad)) = backward {
            if self.shape != out.shape || self.shape != grad.shape {
                return Err(invalid("prefix scan gradient shape mismatch"));
            }
            y = Some(out);
            dy = Some(grad);
        }
        if self.shape.is_empty() && matches!(dim, 0 | -1) {
            for t in [y, dy].into_iter().flatten() {
                self.gpu.check(t)?;
            }
            return Ok(dy.unwrap_or(self).clone());
        }
        self.rows(&self.shape, self.reduction_axis(dim)?, [op, 0, 0], dy, y)
    }
    pub(super) fn scan_sum(&self, axis: isize, reverse: bool) -> Result<Self> {
        let dim = self.reduction_axis(axis)?;
        self.rows(
            &self.shape,
            dim,
            [if reverse { 19 } else { 18 }, 0, 0],
            None,
            None,
        )
    }
    pub(super) fn reduction_axis(&self, axis: isize) -> Result<usize> {
        let n = self.shape.len();
        let a = if axis < 0 { axis + n as isize } else { axis } as usize;
        if a >= n {
            return Err(invalid("reduction axis out of range"));
        }
        Ok(a)
    }
    pub(super) fn row_vjp(
        &self,
        axis: isize,
        op: u32,
        correction: usize,
        y: &Self,
        dy: &Self,
    ) -> Result<Self> {
        let a = self.reduction_axis(axis)?;
        if y.shape != dy.shape
            || dy.numel() != self.numel() / self.shape[a]
            || correction >= self.shape[a]
        {
            return Err(invalid("invalid reduction gradient"));
        }
        self.rows(
            &self.shape,
            a,
            [op, 0, correction as u32],
            Some(dy),
            Some(y),
        )
    }
    pub fn sum(&self) -> Result<Self> {
        self.reshape(&[self.numel()])?.sum_dim(0, false)
    }
    pub fn mean(&self) -> Result<Self> {
        self.reshape(&[self.numel()])?.mean_dim(0, false)
    }
    pub fn softmin(&self, axis: isize) -> Result<Self> {
        self.softmax_impl(self.reduction_axis(axis)?, 20, None)
    }

    /// Call on the output of softmin.
    pub fn softmin_vjp(&self, axis: isize, grad: &Self) -> Result<Self> {
        self.softmax_impl(self.reduction_axis(axis)?, 21, Some(grad))
    }

    pub fn softmax(&self, axis: usize) -> Result<Self> {
        self.softmax_impl(axis, 4, None)
    }
    pub fn log_softmax(&self, axis: usize) -> Result<Self> {
        self.softmax_impl(axis, 5, None)
    }
    /// Call on the output of softmax.
    pub fn softmax_vjp(&self, axis: usize, grad: &Self) -> Result<Self> {
        self.softmax_impl(axis, 8, Some(grad))
    }
    /// Call on the output of log_softmax.
    pub fn log_softmax_vjp(&self, axis: usize, grad: &Self) -> Result<Self> {
        self.softmax_impl(axis, 9, Some(grad))
    }

    fn reduce_dim(&self, axis: isize, keep: bool, op: u32, correction: usize) -> Result<Self> {
        let axis = self.reduction_axis(axis)?;
        let mut shape = self.shape.clone();
        if correction >= shape[axis] {
            return Err(Error::InvalidShape(
                "invalid reduction axis or correction".into(),
            ));
        }
        if keep {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        self.rows(&shape, axis, [op, 0, correction as u32], None, None)
    }
    fn softmax_impl(&self, axis: usize, op: u32, grad: Option<&Self>) -> Result<Self> {
        if axis >= self.shape.len() || grad.is_some_and(|g| g.shape != self.shape) {
            return Err(Error::InvalidShape(
                "softmax axis or gradient shape mismatch".into(),
            ));
        }
        self.rows(&self.shape, axis, [op, 0, 0], grad, None)
    }

    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f32,
    ) -> Result<Self> {
        self.normalize(normalized_shape, weight, bias, eps, 6)
    }
    pub fn rms_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        eps: f32,
    ) -> Result<Self> {
        self.normalize(normalized_shape, weight, None, eps, 7)
    }
    fn normalize(
        &self,
        dims: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f32,
        op: u32,
    ) -> Result<Self> {
        if dims.is_empty()
            || !self.shape.ends_with(dims)
            || [weight, bias]
                .into_iter()
                .flatten()
                .any(|t| t.shape() != dims)
        {
            return Err(Error::InvalidShape(
                "normalization requires matching trailing dimensions".into(),
            ));
        }
        if !eps.is_finite() || eps <= 0. {
            return Err(invalid("epsilon must be positive and finite"));
        }
        let width = dims.iter().product::<usize>();
        self.reshape(&[self.numel() / width, width])?.rows(
            &self.shape,
            1,
            [op, eps.to_bits(), 0],
            weight,
            bias,
        )
    }
    fn rows(
        &self,
        shape: &[usize],
        axis: usize,
        [op, eps, correction]: [u32; 3],
        aux: Option<&Self>,
        bias: Option<&Self>,
    ) -> Result<Self> {
        let gpu = &self.gpu;
        for t in [aux, bias].into_iter().flatten() {
            gpu.check(t)?;
        }
        let width = self.shape[axis];
        let stride = self.shape[axis + 1..].iter().product::<usize>();
        let groups = (self.numel() / width) as u32;
        let (pipeline, blocks) = if (22..=26).contains(&op) {
            (&gpu.0.ordered_rows, groups.div_ceil(128))
        } else {
            (&gpu.0.rows, groups)
        };
        let out = gpu.allocate(shape)?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                pipeline,
                &[
                    width as u32,
                    stride as u32,
                    groups,
                    op,
                    eps,
                    aux.is_some() as u32,
                    bias.is_some() as u32,
                    correction,
                ],
                &[
                    &self.buffer,
                    aux.map_or(&gpu.0.dummy, |v| &v.buffer),
                    bias.map_or(&gpu.0.dummy, |v| &v.buffer),
                    &out.buffer,
                ],
                [blocks.min(65535), blocks.div_ceil(65535)],
            )?;
            Ok(out)
        })
    }
}
