//! One lane per independent strided row. Prefix scans run a forward recurrence
//! and its exact reverse (no division by prefix products at zero).
use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) struct Row {
    op: usize,
    dim: isize,
    keep: bool,
    correction: usize,
}
impl Row {
    pub(super) fn lower(op: usize, dim: isize, keep: bool, correction: usize) -> Op<'static> {
        Op::Rows(Self {
            op,
            dim,
            keep,
            correction,
        })
    }
    pub(super) fn run(&self, x: &V, dx: Option<&V>, g: Option<&V>) -> Result<V> {
        let d = axis(x, self.dim)?;
        let mut shape = x.shape().to_vec();
        let n = shape[d];
        let stride: usize = shape[d + 1..].iter().product();
        let rows = x.numel() / n;
        if self.op < 7 && g.is_none() {
            if self.keep {
                shape[d] = 1;
            } else {
                shape.remove(d);
            }
        }
        let gpu = x.gpu();
        let out = V::allocate(gpu, &shape)?;
        let mode = usize::from(dx.is_some()) + usize::from(g.is_some()) * 2;
        let params = [
            rows,
            n,
            stride,
            self.op,
            mode,
            n.saturating_sub(self.correction),
            0,
            0,
        ]
        .map(|a| a as u32);
        let kernels = gpu.cached_program(
            &gpu.0.rows64,
            ["reduce64", "scan64"],
            &[],
            concat!(
                include_str!("../../hh_real64.wgsl"),
                "\n",
                include_str!("../math64.wgsl"),
                "\n",
                include_str!("rows.wgsl")
            ),
        )?;
        let mut buffers = vec![
            x.buffer(),
            out.buffer(),
            dx.unwrap_or(x).buffer(),
            g.unwrap_or(x).buffer(),
        ];
        let tmp;
        if self.op >= 7 {
            tmp = if g.is_some() && self.op != 7 {
                V::allocate(gpu, &[2, x.numel()])?
            } else {
                V::allocate(gpu, &[2])?
            };
            buffers.push(tmp.buffer());
        }
        let groups = rows.div_ceil(64);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[usize::from(self.op >= 7)],
                &params,
                &buffers,
                [groups.min(65535) as u32, groups.div_ceil(65535) as u32],
            )
        })?;
        Ok(out)
    }
}

impl V {
    pub fn max_dim(&self, d: isize, keep: bool) -> Result<Self> {
        self.row_op(0, d, keep, 0)
    }
    pub fn min_dim(&self, d: isize, keep: bool) -> Result<Self> {
        self.row_op(1, d, keep, 0)
    }
    pub fn var_dim(&self, d: isize, correction: usize, keep: bool) -> Result<Self> {
        self.row_op(4, d, keep, correction)
    }
    pub fn std_dim(&self, d: isize, correction: usize, keep: bool) -> Result<Self> {
        self.row_op(5, d, keep, correction)
    }
    pub fn logsumexp(&self, d: isize, keep: bool) -> Result<Self> {
        self.row_op(6, d, keep, 0)
    }
    pub fn cumsum(&self, d: isize) -> Result<Self> {
        self.row_op(7, d, true, 0)
    }
    pub fn cumprod(&self, d: isize) -> Result<Self> {
        self.row_op(8, d, true, 0)
    }
    pub fn logcumsumexp(&self, d: isize) -> Result<Self> {
        self.row_op(9, d, true, 0)
    }
    fn row_op(&self, op: usize, dim: isize, keep: bool, correction: usize) -> Result<Self> {
        Row {
            op,
            dim,
            keep,
            correction,
        }
        .run(self, None, None)
    }
    fn scan_vjp64(&self, op: usize, dim: isize, out: &Self, grad: &Self) -> Result<Self> {
        for v in [out, grad] {
            v.check(&self.gpu)?;
            if v.shape() != self.shape() {
                return Err(invalid("invalid F64 scan output or seed"));
            }
        }
        Row {
            op,
            dim,
            keep: true,
            correction: 0,
        }
        .run(self, None, Some(grad))
    }
    pub fn cumprod_vjp(&self, d: isize, out: &Self, grad: &Self) -> Result<Self> {
        self.scan_vjp64(8, d, out, grad)
    }
    pub fn logcumsumexp_vjp(&self, d: isize, out: &Self, grad: &Self) -> Result<Self> {
        self.scan_vjp64(9, d, out, grad)
    }
    pub fn softmin(&self, d: isize) -> Result<Self> {
        self.softmax64(axis(self, d)?, false, true)
    }
    pub fn softmin_vjp(&self, d: isize, grad: &Self) -> Result<Self> {
        self.softmax_grad64(axis(self, d)?, grad, false, true)
    }
}
