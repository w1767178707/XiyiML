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
    fn execute(
        &self,
        k: usize,
        p: &[u32; 36],
        out: &Self,
        other: &[&Buffer],
        groups: usize,
    ) -> Result<()> {
        let gpu = self.gpu();
        let kernels = gpu.cached_program(
            &gpu.0.graph64,
            [
                "point",
                "product",
                "reduce_axis",
                "reorder",
                "classify",
                "choose64",
            ],
            &[],
            concat!(
                include_str!("../hh_real64.wgsl"),
                "\n",
                include_str!("graph64.wgsl")
            ),
        )?;
        let mut args = vec![self.buffer(), out.buffer()];
        args.extend_from_slice(other);
        gpu.record(|enc| gpu.dispatch(enc, &kernels[k], p, &args, grid(groups)))
    }

    pub(super) fn point(&self, op: usize, y: &Self, a: f64, b: f64) -> Result<Self> {
        let (shape, info) = map::broadcast_params(op as u32, self.shape(), y.shape())?;
        let out = V::allocate(self.gpu(), &shape)?;
        let mut p = config([out.numel(), op, 0, 0], a, b);
        p[4] = info[2];
        p[12..].copy_from_slice(&info[8..]);
        self.execute(0, &p, &out, &[y.buffer()], out.numel().div_ceil(64))?;
        Ok(out)
    }
    fn gather64(&self, shape: &[usize], info: &[u32; 32]) -> Result<Self> {
        let out = V::allocate(self.gpu(), shape)?;
        let mut p = config([out.numel(), 14, 0, 0], 0., 0.);
        p[4] = info[2];
        p[12..28].copy_from_slice(&info[8..24]);
        self.execute(0, &p, &out, &[self.buffer()], out.numel().div_ceil(64))?;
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
            &out,
            &[yes.buffer(), no.buffer()],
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
            &out,
            &[b.buffer(), bias.map_or(&self.gpu().0.dummy, |v| v.buffer())],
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
        let mut shape = self.shape().to_vec();
        let Some(&width) = shape.get(axis) else {
            return Err(invalid("invalid F64 reduction axis"));
        };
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
        self.execute(2, &p, &out, &[], out.numel())?;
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
        self.execute(3, &p, &out, &[], out.numel().div_ceil(64))?;
        Ok(out)
    }
    pub(super) fn fold(&self, shape: &[usize]) -> Result<Self> {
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
        self.execute(3, &p, &out, &[], out.numel().div_ceil(64))?;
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
        self.execute(3, &p, out, &[], small.numel().div_ceil(64))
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
        let out = Self::allocate(self.gpu(), &shape)?;
        self.transfer64(&out, d, start, false)?;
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
            &grad,
            &[labels.buffer(), losses.buffer()],
            m.div_ceil(64),
        )?;
        Ok((losses.reduce(0, false, true)?, grad))
    }
}
