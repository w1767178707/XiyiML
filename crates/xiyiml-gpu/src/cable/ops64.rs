//! F64 operations used by the bound model. Reuse cable storage and device validation.
use super::*;
type V = GpuCableTensor64;

fn config(dims: [usize; 4], a: f64, b: f64) -> [u32; 36] {
    let mut p = [0u32; 36];
    p[..4].copy_from_slice(&dims.map(|n| n as u32));
    p[8..12].copy_from_slice(bytemuck::cast_slice(&[a, b]));
    p
}

fn grid(groups: usize) -> [u32; 2] {
    [groups.min(65535) as u32, groups.div_ceil(65535) as u32]
}

impl V {
    fn graph_kernels(&self) -> Result<&[ComputePipeline; 9]> {
        let gpu = self.gpu();
        gpu.cached_program(
            &gpu.0.graph64,
            [
                "point",
                "product",
                "reduce_axis",
                "reorder",
                "classify",
                "choose64",
                "probability",
                "dense_point64",
                "mutate64",
            ],
            &[],
            concat!(
                include_str!("../hh_real64.wgsl"),
                "\n",
                include_str!("math64.wgsl"),
                "\n",
                include_str!("graph64.wgsl"),
                "\n",
                include_str!("functions64.wgsl")
            ),
        )
    }

    pub(crate) fn shared_activation(&self, op: crate::Activation64) -> Result<()> {
        let (code, a, b) = op.coefficients()?;
        let p = config([self.numel(), code, 0, 0], a, b);
        self.execute(8, &p, &[self.buffer()], self.numel().div_ceil(64))
    }

    fn execute(&self, k: usize, p: &[u32; 36], buffers: &[&Buffer], groups: usize) -> Result<()> {
        let gpu = self.gpu();
        let kernels = self.graph_kernels()?;
        gpu.record(|enc| gpu.dispatch(enc, &kernels[k], p, buffers, grid(groups)))
    }

    pub(super) fn point(&self, op: usize, y: &Self, a: f64, b: f64) -> Result<Self> {
        if self.tokens.is_none()
            && y.tokens.is_none()
            && self.numel() <= 65_536
            && (self.shape() == y.shape() || y.numel() <= 65_536)
        {
            // Binding identity and both shapes are already part of the key.
            // Keep the complete coefficient bits, including signed zero.
            let mut key = [0u32; 5];
            key[0] = op as u32;
            key[1..].copy_from_slice(bytemuck::cast_slice(&[a, b]));
            let gpu = self.gpu();
            let inputs = [self, y];
            return gpu.0.point_ops.run(
                gpu,
                &inputs[..1 + usize::from(!std::ptr::eq(self, y))],
                &key,
                || self.point_uncached(op, y, a, b),
            );
        }
        self.point_uncached(op, y, a, b)
    }
    fn point_uncached(&self, op: usize, y: &Self, a: f64, b: f64) -> Result<Self> {
        let mut p = config([self.numel(), op, 0, 0], a, b);
        let (kernel, lanes, out) = if self.shape() == y.shape() {
            let out = V::allocate(self.gpu(), self.shape())?;
            if matches!(op, 0 | 4 | 5 | 8..=12 | 16 | 64 | 80 | 96) {
                (7, 128, out)
            } else {
                (0, 64, out)
            }
        } else {
            let (shape, info) = map::broadcast_params(op as u32, self.shape(), y.shape())?;
            let out = V::allocate(self.gpu(), &shape)?;
            p[0] = out.numel() as u32;
            p[4] = info[2];
            p[12..].copy_from_slice(&info[8..]);
            (0, 64, out)
        };
        self.execute(
            kernel,
            &p,
            &[self.buffer(), out.buffer(), y.buffer()],
            out.numel().div_ceil(lanes),
        )?;
        Ok(out)
    }
    fn gather64(&self, shape: &[usize], info: &[u32; 32]) -> Result<Self> {
        let mut out = V::allocate(self.gpu(), shape)?;
        // Permutation and expansion preserve checked integer indices.
        out.tokens = self.tokens;
        let mut p = config([out.numel(), 14, 0, 0], 0., 0.);
        p[4] = info[2];
        p[12..28].copy_from_slice(&info[8..24]);
        self.execute(
            0,
            &p,
            &[self.buffer(), out.buffer(), self.buffer()],
            out.numel().div_ceil(64),
        )?;
        Ok(out)
    }
    pub(super) fn permute64(&self, axes: &[usize]) -> Result<Self> {
        let (shape, info) = map::permutation(self.shape(), axes)?;
        match info {
            Some(p) => self.gather64(&shape, &p),
            None => self.reshape(&shape),
        }
    }
    pub(super) fn expand64(&self, shape: &[usize]) -> Result<Self> {
        let n = shape
            .iter()
            .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?));
        if n.is_none_or(|n| n == 0) {
            return Err(invalid("invalid F64 expansion size"));
        }
        let (output, info) = map::broadcast_params(14, self.shape(), shape)?;
        if output != shape {
            return Err(invalid("incompatible F64 expansion shape"));
        }
        if n == Some(self.numel() as u32) {
            return self.reshape(shape);
        }
        self.gather64(shape, &info)
    }
    pub(super) fn choose64(&self, yes: &Self, no: &Self) -> Result<Self> {
        let (branches, _) = map::broadcast_params(0, yes.shape(), no.shape())?;
        let (shape, _) = map::broadcast_params(0, self.shape(), &branches)?;
        let out = V::allocate(self.gpu(), &shape)?;
        let mut p = config([out.numel(), 0, 0, 0], 0., 0.);
        for (j, v) in [self, yes, no].iter().enumerate() {
            if v.shape() != shape {
                let (_, info) = map::broadcast_params(0, v.shape(), &shape)?;
                p[1] = info[2];
                p[2] |= 1 << j;
                p[4..12].copy_from_slice(&info[8..16]);
                p[12 + j * 8..20 + j * 8].copy_from_slice(&info[16..24]);
            }
        }
        self.execute(
            5,
            &p,
            &[self.buffer(), out.buffer(), yes.buffer(), no.buffer()],
            out.numel().div_ceil(64),
        )?;
        Ok(out)
    }
    pub(super) fn binary(&self, op: usize, y: &Self) -> Result<Self> {
        self.point(op, y, 0., 0.)
    }
    pub(super) fn scaled(&self, a: f64) -> Result<Self> {
        self.point(4, self, a, 0.)
    }

    // Vector promotion is a view. Only the synthetic row/column is removed.
    fn promoted(&self, left: bool) -> Result<Self> {
        match self.shape() {
            &[n] => self.reshape(&if left { [1, n] } else { [n, 1] }),
            [] => Err(invalid("F64 matmul expects tensors of rank at least one")),
            _ => Ok(self.clone()),
        }
    }
    pub(super) fn matmul64(&self, b: &V) -> Result<Self> {
        if self.shape().len() >= 2 && b.shape().len() >= 2 {
            return self.mm(b, false, false, None);
        }
        let a2 = self.promoted(true)?;
        let b2 = b.promoted(false)?;
        let result = a2.mm(&b2, false, false, None)?;
        let mut shape = result.shape().to_vec();
        if self.shape().len() == 1 {
            shape.remove(shape.len() - 2);
        }
        if b.shape().len() == 1 {
            shape.pop();
        }
        result.reshape(&shape)
    }
    // Preserve any broadcast axes until the caller reduces each contribution.
    pub(super) fn matmul_grad(&self, b: &V, seed: &V) -> Result<(Self, Self)> {
        let mut shape = seed.shape().to_vec();
        if b.shape().len() == 1 {
            shape.push(1);
        }
        if self.shape().len() == 1 {
            shape.insert(shape.len() - 1, 1);
        }
        let grad = seed.reshape(&shape)?;
        let left = grad.mm(&b.promoted(false)?, false, true, None)?;
        let mut right = self.promoted(true)?.mm(&grad, true, false, None)?;
        if b.shape().len() == 1 {
            right = right.reshape(&right.shape()[..right.shape().len() - 1])?;
        }
        Ok((left, right))
    }

    // Broadcast the leading axes by indexing the source matrices in the
    // tiled kernel. No replicated matrices or per-batch dispatches.
    pub(super) fn mm(&self, b: &Self, ta: bool, tb: bool, bias: Option<&Self>) -> Result<Self> {
        if self.tokens.is_none()
            && b.tokens.is_none()
            && bias.is_none_or(|v| v.tokens.is_none())
            && self.numel() <= 65_536
            && b.numel() <= 65_536
        {
            let inputs = [self, b, bias.unwrap_or(self)];
            let gpu = self.gpu();
            return gpu.0.products.run(
                gpu,
                &inputs[..2 + usize::from(bias.is_some())],
                &[u32::from(ta), u32::from(tb)],
                || self.mm_uncached(b, ta, tb, bias),
            );
        }
        self.mm_uncached(b, ta, tb, bias)
    }

    fn mm_uncached(&self, b: &Self, ta: bool, tb: bool, bias: Option<&Self>) -> Result<Self> {
        let [a @ .., rows, cols] = self.shape() else {
            return Err(invalid("expected F64 left matrix"));
        };
        let [batch @ .., r, c] = b.shape() else {
            return Err(invalid("expected F64 right matrix"));
        };
        let (m, k) = if ta { (*cols, *rows) } else { (*rows, *cols) };
        let (l, n) = if tb { (*c, *r) } else { (*r, *c) };
        if k != l || bias.is_some_and(|v| v.shape() != [n]) {
            return Err(invalid("invalid F64 matrix product shape or bias"));
        }
        let (mut shape, info) = map::broadcast_params(0, a, batch)?;
        shape.extend([m, n]);
        let out = V::allocate(self.gpu(), &shape)?;
        let batches = out.numel() / (m * n);
        let flags = usize::from(ta) + 2 * usize::from(tb) + 4 * usize::from(bias.is_some());
        let mut p = config([m, n, k, flags], 0., 0.);
        p[4] = batches as u32;
        p[5] = info[2];
        p[12..].copy_from_slice(&info[8..]);
        self.execute(
            1,
            &p,
            &[
                self.buffer(),
                out.buffer(),
                b.buffer(),
                bias.map_or(&self.gpu().0.dummy, |v| v.buffer()),
            ],
            batches * m.div_ceil(16) * n.div_ceil(16),
        )?;
        Ok(out)
    }
    pub(super) fn matrix(&self) -> Result<Self> {
        let &d = self
            .shape()
            .last()
            .ok_or_else(|| invalid("linear requires a feature dimension"))?;
        self.reshape(&[self.numel() / d, d])
    }

    pub(super) fn reduce(&self, axis: usize, keep: bool, mean: bool) -> Result<Self> {
        let Some(&width) = self.shape().get(axis) else {
            return Err(invalid("invalid F64 reduction axis"));
        };
        if width != 1 && self.tokens.is_none() && self.numel() <= 65_536 {
            let gpu = self.gpu();
            return gpu.0.point_ops.run(
                gpu,
                &[self],
                &[axis as u32, u32::from(keep), u32::from(mean)],
                || self.reduce_uncached(axis, width, keep, mean),
            );
        }
        self.reduce_uncached(axis, width, keep, mean)
    }

    fn reduce_uncached(&self, axis: usize, width: usize, keep: bool, mean: bool) -> Result<Self> {
        let mut shape = self.shape().to_vec();
        let inner = shape[axis + 1..].iter().product();
        if keep {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        if width == 1 {
            return self.reshape(&shape);
        }
        let out = V::allocate(self.gpu(), &shape)?;
        let p = config(
            [out.numel(), width, inner, 0],
            if mean { 1. / width as f64 } else { 1. },
            0.,
        );
        let groups = if width <= 8 {
            out.numel().div_ceil(64)
        } else {
            out.numel()
        };
        self.execute(2, &p, &[self.buffer(), out.buffer()], groups)?;
        Ok(out)
    }
    pub(super) fn expand_grad(&self, shape: &[usize], axis: usize, mean: bool) -> Result<Self> {
        let width = shape[axis];
        let inner = shape[axis + 1..].iter().product();
        let out = V::allocate(self.gpu(), shape)?;
        let p = config(
            [out.numel(), width, inner, 0],
            if mean { 1. / width as f64 } else { 1. },
            0.,
        );
        self.execute(
            3,
            &p,
            &[self.buffer(), out.buffer()],
            out.numel().div_ceil(64),
        )?;
        Ok(out)
    }
    pub(crate) fn fold_to(&self, shape: &[usize]) -> Result<Self> {
        let n: usize = shape.iter().product();
        if n == self.numel() {
            return self.reshape(shape);
        }
        if self.shape().ends_with(shape) || n == 1 {
            return self
                .reshape(&[self.numel() / n, n])?
                .reduce(0, false, false)?
                .reshape(shape);
        }
        let mut out = self.clone();
        for (axis, &d) in self.shape().iter().enumerate() {
            let size = shape
                .iter()
                .rev()
                .nth(self.shape().len() - 1 - axis)
                .copied()
                .unwrap_or(1);
            if size == 1 && d != 1 {
                out = out.reduce(axis, true, false)?;
            }
        }
        out.reshape(shape)
    }
    pub(super) fn swap(&self, i: usize, j: usize) -> Result<Self> {
        let (i, j) = (i.min(j), i.max(j));
        let mut shape = self.shape().to_vec();
        if j >= shape.len() {
            return Err(invalid("invalid transpose axes"));
        }
        if i == j {
            return Ok(self.clone());
        }
        let mut p = config(
            [self.numel(), shape[i], shape[j + 1..].iter().product(), 1],
            0.,
            0.,
        );
        p[4] = shape[j] as u32;
        p[5] = shape[i + 1..j].iter().product::<usize>() as u32;
        shape.swap(i, j);
        let out = V::allocate(self.gpu(), &shape)?;
        self.execute(
            3,
            &p,
            &[self.buffer(), out.buffer()],
            out.numel().div_ceil(64),
        )?;
        Ok(out)
    }
    // Gather or scatter a contiguous range in each outer row. A time-major
    // frame is a single buffer copy with no compute pipeline or CPU readback.
    pub(super) fn transfer64(
        &self,
        out: &Self,
        d: usize,
        start: usize,
        scatter: bool,
    ) -> Result<()> {
        let (wide, small) = if scatter { (out, self) } else { (self, out) };
        let width: usize = wide.shape()[d..].iter().product();
        let inner = small.numel() / (wide.numel() / width);
        let offset = start * wide.shape()[d + 1..].iter().product::<usize>();
        if width == wide.numel() {
            let (a, b) = if scatter { (0, offset) } else { (offset, 0) };
            return self.gpu().record(|e| {
                e.copy_buffer_to_buffer(
                    self.buffer(),
                    a as u64 * 8,
                    out.buffer(),
                    b as u64 * 8,
                    small.numel() as u64 * 8,
                );
                Ok(())
            });
        }
        let mut p = config(
            [small.numel(), width, inner, 2 + usize::from(scatter)],
            0.,
            0.,
        );
        p[4] = offset as u32;
        self.execute(
            3,
            &p,
            &[self.buffer(), out.buffer()],
            small.numel().div_ceil(64),
        )
    }
    pub(super) fn narrow64(&self, d: usize, start: usize, len: usize) -> Result<Self> {
        let mut shape = self.shape().to_vec();
        if d >= shape.len() || len == 0 || len > shape[d] || start > shape[d] - len {
            return Err(invalid("invalid F64 narrow range"));
        }
        if len == shape[d] {
            return Ok(self.clone());
        }
        shape[d] = len;
        let mut out = Self::allocate(self.gpu(), &shape)?;
        self.transfer64(&out, d, start, false)?;
        out.tokens = self.tokens;
        Ok(out)
    }
    pub(super) fn scatter64(&self, shape: &[usize], d: usize, start: usize) -> Result<Self> {
        let out = Self::allocate(self.gpu(), shape)?;
        self.transfer64(&out, d, start, true)?;
        Ok(out)
    }
    pub(super) fn concat64(&self, y: &Self, d: usize) -> Result<Self> {
        let mut shape = self.shape().to_vec();
        if d >= shape.len()
            || shape.len() != y.shape().len()
            || shape
                .iter()
                .zip(y.shape())
                .enumerate()
                .any(|(i, (a, b))| i != d && a != b)
        {
            return Err(invalid("incompatible F64 concat shapes"));
        }
        shape[d] += y.shape()[d];
        let out = Self::allocate(self.gpu(), &shape)?;
        self.transfer64(&out, d, 0, true)?;
        y.transfer64(&out, d, self.shape()[d], true)?;
        Ok(out)
    }
    pub(super) fn class_seed(&self, labels: &Self, max: usize) -> Result<(Self, Self)> {
        labels.check(self.gpu())?;
        let &[m, n] = self.shape() else {
            return Err(invalid("classification requires [batch, classes]"));
        };
        if labels.shape() != [m] || max >= n {
            return Err(invalid("invalid F64 class index or count"));
        }
        let grad = V::allocate(self.gpu(), self.shape())?;
        let losses = V::allocate(self.gpu(), &[m])?;
        let p = config([m, n, 0, 0], 0., 0.);
        self.execute(
            4,
            &p,
            &[
                self.buffer(),
                grad.buffer(),
                labels.buffer(),
                losses.buffer(),
            ],
            m.div_ceil(64),
        )?;
        Ok((losses.reduce(0, false, true)?, grad))
    }
}

impl V {
    pub(super) fn softmax64(&self, axis: usize, log: bool, neg: bool) -> Result<Self> {
        self.probability64(axis, log as usize, neg)
    }
    pub(super) fn probability64(&self, axis: usize, mode: usize, neg: bool) -> Result<Self> {
        let n = *self
            .shape()
            .get(axis)
            .ok_or_else(|| invalid("invalid F64 softmax axis"))?;
        if n >= 32 && mode < 2 {
            return crate::rows::normalized_row(
                self,
                axis,
                if neg {
                    20
                } else if mode == 1 {
                    5
                } else {
                    4
                },
                None,
            );
        }
        let stride = self.shape()[axis + 1..].iter().product();
        let rows = self.numel() / n;
        let out = V::allocate(self.gpu(), self.shape())?;
        self.execute(
            6,
            &config([rows, n, stride, mode], if neg { -1. } else { 1. }, 0.),
            &[self.buffer(), out.buffer()],
            rows.div_ceil(64),
        )?;
        Ok(out)
    }
    pub(super) fn softmax_grad64(&self, d: usize, grad: &V, log: bool, neg: bool) -> Result<V> {
        if d >= self.shape().len() {
            return Err(invalid("invalid F64 softmax gradient axis"));
        }
        let op = match (log, neg) {
            (false, false) => 8,
            (true, false) => 9,
            (false, true) => 21,
            (true, true) => 22,
        };
        crate::rows::normalized_row(self, d, op, Some(grad))
    }
}

impl V {
    pub(crate) fn reduction_axis(&self, d: isize) -> Result<usize> {
        crate::layout::axis(d, self.shape.len())
    }
    pub fn sum_dim(&self, d: isize, keep: bool) -> Result<Self> {
        self.reduce(self.reduction_axis(d)?, keep, false)
    }
    pub fn mean_dim(&self, d: isize, keep: bool) -> Result<Self> {
        self.reduce(self.reduction_axis(d)?, keep, true)
    }
    pub fn narrow(&self, d: usize, start: usize, len: usize) -> Result<Self> {
        self.narrow64(d, start, len)
    }
    pub(crate) fn layout_result(
        &self,
        shape: &[usize],
        mut p: [u32; 40],
        grad: Option<&Self>,
    ) -> Result<Self> {
        let gpu = self.gpu();
        if self.tokens.is_some() {
            return Err(invalid("layout transform expects floating values"));
        }
        let kernels = gpu.cached_program(
            &gpu.0.layout64,
            ["layout_transform"],
            &[],
            concat!(
                "enable wgpu_f64; alias Scalar=f64;\n",
                include_str!("../layout.wgsl")
            ),
        )?;
        let out = V::allocate(gpu, shape)?;
        p[0] = out.numel() as u32;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[0],
                &p,
                &[self.buffer(), grad.unwrap_or(self).buffer(), out.buffer()],
                grid(out.numel().div_ceil(256)),
            )
        })?;
        Ok(out)
    }
}

impl V {
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        self.expand64(shape)
    }
    pub fn affine(&self, a: f64, b: f64) -> Result<Self> {
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid("non-finite affine coefficients"));
        }
        self.point(4, self, a, b)
    }
    pub fn scale(&self, a: f64) -> Result<Self> {
        self.affine(a, 0.)
    }
    pub fn add(&self, y: &Self) -> Result<Self> {
        y.check(&self.gpu)?;
        self.binary(8, y)
    }
    pub fn sub(&self, y: &Self) -> Result<Self> {
        y.check(&self.gpu)?;
        self.binary(9, y)
    }
    pub fn mul(&self, y: &Self) -> Result<Self> {
        y.check(&self.gpu)?;
        self.binary(10, y)
    }
    pub fn div(&self, y: &Self) -> Result<Self> {
        y.check(&self.gpu)?;
        self.binary(11, y)
    }
    pub fn matmul(&self, y: &Self) -> Result<Self> {
        y.check(&self.gpu)?;
        self.matmul64(y)
    }
    pub fn softmax(&self, axis: usize) -> Result<Self> {
        self.softmax64(axis, false, false)
    }
    pub fn log_softmax(&self, axis: usize) -> Result<Self> {
        self.softmax64(axis, true, false)
    }
    pub fn softmax_vjp(&self, axis: usize, grad: &Self) -> Result<Self> {
        grad.check(&self.gpu)?;
        if grad.shape() != self.shape() {
            return Err(invalid("softmax gradient shape mismatch"));
        }
        self.softmax_grad64(axis, grad, false, false)
    }
}

impl V {
    pub fn sum(&self) -> Result<Self> {
        self.reshape(&[self.numel()])?.reduce(0, false, false)
    }
    pub fn mean(&self) -> Result<Self> {
        self.reshape(&[self.numel()])?.reduce(0, false, true)
    }
    pub fn log_softmax_vjp(&self, axis: usize, grad: &Self) -> Result<Self> {
        grad.check(&self.gpu)?;
        if grad.shape() != self.shape() {
            return Err(invalid("log_softmax gradient shape mismatch"));
        }
        self.softmax_grad64(axis, grad, true, false)
    }
    pub fn matmul_transposed(&self, rhs: &Self) -> Result<Self> {
        self.matrix_product(rhs, false, true)
    }
    pub(crate) fn matrix_product(&self, rhs: &Self, ta: bool, tb: bool) -> Result<Self> {
        rhs.check(&self.gpu)?;
        self.mm(rhs, ta, tb, None)
    }
}

impl V {
    pub fn square(&self) -> Result<Self> {
        self.point(5, self, 0., 0.)
    }
}

mod grouped;

mod elementwise;
