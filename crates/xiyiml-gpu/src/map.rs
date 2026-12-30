use super::*;

const POINTWISE_PLAN: u32 = u32::MAX;

pub(super) fn exponent(value: f64) -> Result<f32> {
    let p = value as f32;
    if !p.is_finite() || p.abs() >= 16_777_216. || (p.fract() == 0. && f64::from(p) != value) {
        return Err(invalid("exponent loses its domain or parity in F32"));
    }
    Ok(p)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation<T = f32> {
    Relu,
    Sigmoid,
    Tanh,
    Silu,
    Gelu,
    GeluTanh,
    Relu6,
    Selu,
    Mish,
    Hardsigmoid,
    Hardswish,
    LogSigmoid,
    Softsign,
    Tanhshrink,
    Hardtanh { min: T, max: T },
    LeakyRelu(T),
    Elu(T),
    Celu(T),
    Threshold { threshold: T, value: T },
    Hardshrink(T),
    Softshrink(T),
    Softplus { beta: T, threshold: T },
}

impl Activation {
    pub(super) fn params(self) -> Result<(u32, f32, f32)> {
        use Activation::*;
        let (op, a, b) = match self {
            Relu => (0, 0., 0.),
            Sigmoid => (1, 0., 0.),
            Tanh => (2, 0., 0.),
            Silu => (3, 0., 0.),
            Gelu => (4, 0., 0.),
            GeluTanh => (5, 0., 0.),
            Relu6 => (6, 0., 6.),
            Hardtanh { min, max } if min < max => (6, min, max),
            LeakyRelu(slope) => (7, slope, 0.),
            Elu(alpha) => (8, alpha, 1.),
            Selu => (8, 1.673_263_2, 1.050_701),
            Softplus { beta, threshold } if beta > 0. => (9, beta, threshold),
            Mish => (10, 0., 0.),
            Hardsigmoid => (11, 0., 0.),
            Hardswish => (12, 0., 0.),
            LogSigmoid => (13, 0., 0.),
            Softsign => (14, 0., 0.),
            Tanhshrink => (62, 0., 0.),
            Celu(alpha) if alpha > 0. => (29, alpha, 0.),
            Threshold { threshold, value } => (30, threshold, value),
            Hardshrink(lambda) if lambda >= 0. => (31, lambda, 0.),
            Softshrink(lambda) if lambda >= 0. => (31, lambda, 1.),
            _ => return Err(invalid("invalid GPU activation configuration")),
        };
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid("non-finite activation parameter"));
        }
        Ok((op, a, b))
    }
}

macro_rules! activation_methods {
    ($($method:ident: $op:ident),+) => {$(
        pub fn $method(&self)->Result<Self>{ self.activate(Activation::$op) }
    )+};
}
macro_rules! scalar_methods {
    ($($method:ident: $op:literal),+) => {$(
        pub fn $method(&self)->Result<Self>{ self.map($op,0.,0.,None) }
    )+};
}
macro_rules! binary_methods {
    ($($method:ident: $op:literal),+) => {$(
        pub fn $method(&self,rhs:&Self)->Result<Self>{ self.binary($op,rhs) }
    )+};
}

impl GpuTensor {
    pub fn numel(&self) -> usize {
        self.buffer.size() as usize / 4
    }

    pub fn flatten(&self, start_dim: usize) -> Result<Self> {
        if start_dim >= self.shape.len() {
            return Err(Error::InvalidShape("invalid flatten dimension".into()));
        }
        let mut shape = self.shape[..start_dim].to_vec();
        shape.push(self.shape[start_dim..].iter().product());
        self.reshape(&shape)
    }

    pub fn matmul(&self, right: &Self) -> Result<Self> {
        self.gpu.matmul(self, right)
    }

    pub fn activate(&self, op: Activation) -> Result<Self> {
        let (kind, a, b) = op.params()?;
        self.map(kind, a, b, None)
    }

    /// Multiply the local activation derivative by an upstream gradient.
    pub fn activation_vjp(&self, op: Activation, grad: &Self) -> Result<Self> {
        self.gpu.check(grad)?;
        if grad.shape != self.shape {
            return Err(Error::InvalidShape(
                "activation gradient shape mismatch".into(),
            ));
        }
        let (kind, a, b) = op.params()?;
        self.map(kind, a, b, Some(grad))
    }

    activation_methods!(
        relu: Relu,
        sigmoid: Sigmoid,
        tanh: Tanh,
        silu: Silu,
        gelu: Gelu,
        gelu_tanh: GeluTanh,
        relu6: Relu6,
        selu: Selu,
        mish: Mish,
        hardsigmoid: Hardsigmoid,
        hardswish: Hardswish,
        log_sigmoid: LogSigmoid,
        softsign: Softsign,
        tanhshrink: Tanhshrink
    );
    scalar_methods!(
        abs: 16,
        square: 17,
        sqrt: 18,
        exp: 19,
        log: 20,
        sin: 21,
        cos: 22,
        reciprocal: 23,
        rsqrt: 24,
        floor: 25,
        ceil: 26,
        round: 27,
        sign: 28,
        trunc: 42,
        frac: 43,
        neg: 44,
        exp2: 45,
        log2: 46,
        log10: 47,
        log1p: 48,
        expm1: 49,
        tan: 50,
        atan: 51,
        sinh: 52,
        cosh: 53,
        erf: 54,
        asin: 55,
        acos: 56,
        asinh: 57,
        acosh: 58,
        atanh: 59
    );
    binary_methods!(
        add: 32,
        sub: 33,
        mul: 34,
        div: 35,
        minimum: 36,
        maximum: 37,
        atan2: 61,
        logaddexp: 64,
        logaddexp2: 65,
        hypot: 66
    );
    fn reduced_pair(&self, op: u32, rhs: &Self, grad: &Self) -> Result<(Self, Self)> {
        self.gpu.segment(|| {
            let (a, b) = self.binary_vjp(op, rhs, grad)?;
            Ok((a.fold_to(self.shape())?, b.fold_to(rhs.shape())?))
        })
    }
    pub fn logaddexp_vjp(&self, rhs: &Self, grad: &Self) -> Result<(Self, Self)> {
        self.reduced_pair(64, rhs, grad)
    }
    pub fn logaddexp2_vjp(&self, rhs: &Self, grad: &Self) -> Result<(Self, Self)> {
        self.reduced_pair(65, rhs, grad)
    }
    pub fn hypot_vjp(&self, rhs: &Self, grad: &Self) -> Result<(Self, Self)> {
        self.reduced_pair(66, rhs, grad)
    }
    pub fn powf(&self, p: f32) -> Result<Self> {
        self.map(63, exponent(p as f64)?, 0., None)
    }
    pub fn powf_vjp(&self, p: f32, grad: &Self) -> Result<Self> {
        self.gpu.check(grad)?;
        if grad.shape != self.shape || grad.tokens.is_some() {
            return Err(invalid("expected a matching power gradient"));
        }
        self.map(63, exponent(p as f64)?, 0., Some(grad))
    }
    pub fn scale(&self, factor: f32) -> Result<Self> {
        self.affine(factor, 0.)
    }
    pub fn affine(&self, scale: f32, bias: f32) -> Result<Self> {
        if !scale.is_finite() || !bias.is_finite() {
            return Err(invalid("non-finite affine coefficients"));
        }
        self.map(15, scale, bias, None)
    }
    pub fn clamp(&self, min: f32, max: f32) -> Result<Self> {
        if min.is_nan() || max.is_nan() {
            return Err(invalid("invalid clamp bounds"));
        }
        self.map(6, min.min(max), max, None)
    }
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        if dim0 >= self.shape.len() || dim1 >= self.shape.len() {
            return Err(Error::InvalidShape("invalid transpose dimension".into()));
        }
        let mut axes: Vec<_> = (0..self.shape.len()).collect();
        axes.swap(dim0, dim1);
        self.permute(&axes)
    }

    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let (shape, params) = permutation(&self.shape, axes)?;
        let Some(p) = params else {
            return self.reshape(&shape);
        };
        self.dispatch_map(&shape, p, None)
    }

    pub(super) fn map(&self, op: u32, a: f32, b: f32, grad: Option<&Self>) -> Result<Self> {
        let mut p = [0; 32];
        p[1] = op;
        p[3] = u32::from(grad.is_some());
        p[4] = a.to_bits();
        p[5] = b.to_bits();
        if self.tokens.is_none() && self.numel() <= 65_536 {
            let inputs = [self, grad.unwrap_or(self)];
            return self.gpu.0.point_ops.run(
                &self.gpu,
                &inputs[..1 + usize::from(grad.is_some())],
                &p,
                || self.dispatch_map(&self.shape, p, grad),
            );
        }
        self.dispatch_map(&self.shape, p, grad)
    }

    pub(super) fn clamp_bounds(&self, lo: f32, hi: f32) -> Result<Self> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(invalid("invalid clamp bounds"));
        }
        self.map(60, lo, hi, None)
    }

    fn binary(&self, op: u32, other: &Self) -> Result<Self> {
        let (shape, p) = self.binary_params(op, other)?;
        if shape == self.shape
            && self.numel() <= 65_536
            && self.tokens.is_none()
            && other.tokens.is_none()
        {
            return self.gpu.0.point_ops.run(&self.gpu, &[self, other], &p, || {
                self.dispatch_map(&shape, p, Some(other))
            });
        }
        self.dispatch_map(&shape, p, Some(other))
    }

    pub(super) fn binary_vjp(&self, op: u32, other: &Self, grad: &Self) -> Result<(Self, Self)> {
        let gpu = &self.gpu;
        gpu.check(grad)?;
        let (shape, mut args) = self.binary_params(op, other)?;
        if grad.shape != shape {
            return Err(invalid("binary gradient shape mismatch"));
        }
        let da = gpu.allocate(&shape)?;
        let db = gpu.allocate(&shape)?;
        args[0] = grad.numel() as u32;
        let groups = args[0].div_ceil(256);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.binary_vjp,
                &args,
                &[
                    &self.buffer,
                    &other.buffer,
                    &da.buffer,
                    &grad.buffer,
                    &db.buffer,
                ],
                [groups.min(65535), groups.div_ceil(65535)],
            )?;
            Ok((da, db))
        })
    }

    pub(super) fn binary_params(&self, op: u32, other: &Self) -> Result<(Vec<usize>, [u32; 32])> {
        self.gpu.check(other)?;
        broadcast_params(op, self.shape(), other.shape())
    }

    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        if shape == self.shape {
            return Ok(self.clone());
        }
        if shape.len() > 8 || shape.len() < self.shape.len() {
            return Err(Error::InvalidShape("invalid GPU broadcast rank".into()));
        }
        let mut p = [0; 32];
        p[1] = 38;
        p[2] = shape.len() as u32;
        let mut stride = 1;
        for (i, &n) in shape.iter().rev().enumerate() {
            p[8 + i] = n as u32;
            let source = self.shape.iter().rev().nth(i).copied().unwrap_or(1);
            if source != 1 && source != n {
                return Err(Error::InvalidShape("incompatible GPU broadcast".into()));
            }
            if source != 1 {
                p[16 + i] = stride;
            }
            stride *= source as u32;
        }
        self.dispatch_map(shape, p, None)
    }

    pub fn concat(&self, other: &Self, axis: usize) -> Result<Self> {
        self.gpu.check(other)?;
        let mut shape = self.shape.clone();
        if axis >= shape.len()
            || shape.len() != other.shape.len()
            || shape
                .iter()
                .zip(&other.shape)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return Err(Error::InvalidShape(
                "GPU concat requires equal non-concatenated dimensions".into(),
            ));
        }
        let mut p = [0; 32];
        p[1] = 39;
        p[8] = shape[axis..].iter().product::<usize>() as u32;
        p[9] = other.shape[axis..].iter().product::<usize>() as u32;
        shape[axis] += other.shape[axis];
        self.dispatch_map(&shape, p, Some(other))
    }

    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        if axis >= self.shape.len()
            || len == 0
            || start > self.shape[axis]
            || len > self.shape[axis] - start
        {
            return Err(Error::InvalidShape("invalid GPU slice range".into()));
        }
        if len == self.shape[axis] {
            return Ok(self.clone());
        }
        let mut shape = self.shape.clone();
        let inner = shape[axis + 1..].iter().product::<usize>();
        let mut p = [0; 32];
        p[1] = 40;
        p[8] = (len * inner) as u32;
        p[9] = (shape[axis] * inner) as u32;
        p[10] = (start * inner) as u32;
        shape[axis] = len;
        self.dispatch_map(&shape, p, None)
    }

    pub fn reshape_infer(&self, dims: &[isize]) -> Result<Self> {
        let shape = inferred_shape(self.numel(), dims)?;
        self.reshape(&shape)
    }

    pub(super) fn narrow_vjp(&self, axis: usize, start: usize, width: usize) -> Result<Self> {
        let mut shape = self.shape.clone();
        let inner = shape[axis + 1..].iter().product::<usize>();
        let mut p = [0; 32];
        p[1] = 41;
        p[8] = (shape[axis] * inner) as u32;
        p[9] = (width * inner) as u32;
        p[10] = (start * inner) as u32;
        shape[axis] = width;
        self.dispatch_map(&shape, p, None)
    }

    pub(super) fn pointwise(&self, ops: &[(u32, f32, f32)], grad: Option<&Self>) -> Result<Self> {
        let mut params = [0; 32];
        params[1] = POINTWISE_PLAN;
        params[2] = ops.len() as u32;
        params[3] = u32::from(grad.is_some());
        for (i, &(op, a, b)) in ops.iter().enumerate() {
            params[8 + i] = op;
            params[16 + i] = a.to_bits();
            params[24 + i] = b.to_bits();
        }
        self.dispatch_map(self.shape(), params, grad)
    }

    fn dispatch_map(
        &self,
        shape: &[usize],
        mut params: [u32; 32],
        rhs: Option<&Self>,
    ) -> Result<Self> {
        let gpu = &self.gpu;
        let mut out = gpu.allocate(shape)?;
        out.tokens = match params[1] {
            38 | 40 => self.tokens,
            39 => self
                .tokens
                .zip(rhs.and_then(|t| t.tokens))
                .map(|(x, y)| x.union(y)),
            _ => None,
        };
        params[0] = out.numel() as u32;
        let count = params[0].div_ceil(256);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                // Small GELU dispatches fit within 64 workgroups. Keep them
                // on the existing pipeline without a second shader compile.
                if params[1] == 4 && count > 64 {
                    &gpu.specialized_map()?[0]
                } else if params[1] == POINTWISE_PLAN {
                    &gpu.0.pointwise[usize::from(params[8..16].iter().any(|&op| op >= 1 << 16))]
                } else {
                    &gpu.0.map
                },
                &params,
                &[
                    &self.buffer,
                    rhs.map_or(&gpu.0.dummy, |t| &t.buffer),
                    &out.buffer,
                ],
                [count.min(65535), count.div_ceil(65535)],
            )?;
            Ok(out)
        })
    }
}

pub(crate) fn inferred_shape(numel: usize, dims: &[isize]) -> Result<Vec<usize>> {
    let mut shape = Vec::with_capacity(dims.len());
    let mut known = 1usize;
    let mut infer = None;
    for (axis, &d) in dims.iter().enumerate() {
        if d == -1 && infer.is_none() {
            infer = Some(axis);
            shape.push(1);
        } else if d > 0 {
            known = known
                .checked_mul(d as usize)
                .ok_or_else(|| Error::InvalidShape("GPU shape overflow".into()))?;
            shape.push(d as usize);
        } else {
            return Err(Error::InvalidShape(
                "expected positive dimensions with at most one -1".into(),
            ));
        }
    }
    if let Some(i) = infer {
        shape[i] = numel / known;
    }
    Ok(shape)
}

pub(crate) fn broadcast_params(
    op: u32,
    lhs: &[usize],
    rhs: &[usize],
) -> Result<(Vec<usize>, [u32; 32])> {
    let mut p = [0; 32];
    p[1] = op;
    if lhs == rhs {
        return Ok((lhs.to_vec(), p));
    }
    let rank = lhs.len().max(rhs.len());
    if rank > 8 {
        return Err(Error::InvalidShape(
            "broadcast supports up to eight axes".into(),
        ));
    }
    p[2] = rank as u32;
    let mut shape = vec![1; rank];
    let mut strides = [1; 2];
    for j in 0..rank {
        let [a, b] = [lhs, rhs].map(|t| t.iter().rev().nth(j).copied().unwrap_or(1));
        if a != b && a != 1 && b != 1 {
            return Err(Error::InvalidShape("incompatible broadcast axes".into()));
        }
        shape[rank - 1 - j] = a.max(b);
        p[8 + j] = a.max(b) as u32;
        for (idx, size) in [a, b].into_iter().enumerate() {
            if size > 1 {
                p[16 + idx * 8 + j] = strides[idx];
                strides[idx] *= size as u32;
            }
        }
    }
    Ok((shape, p))
}

pub(crate) fn permutation(
    input: &[usize],
    axes: &[usize],
) -> Result<(Vec<usize>, Option<[u32; 32]>)> {
    let rank = input.len();
    if axes.len() != rank
        || rank > 8
        || axes
            .iter()
            .enumerate()
            .any(|(i, &d)| d >= rank || axes[..i].contains(&d))
    {
        return Err(Error::InvalidShape(
            "expected permutation of at most eight GPU axes".into(),
        ));
    }
    if axes.iter().copied().filter(|&i| input[i] > 1).is_sorted() {
        return Ok((axes.iter().map(|&i| input[i]).collect(), None));
    }
    let mut p = [0; 32];
    p[1] = 38;
    p[2] = rank as u32;
    let shape = axes.iter().map(|&d| input[d]).collect::<Vec<_>>();
    for (j, &axis) in axes.iter().rev().enumerate() {
        p[8 + j] = input[axis] as u32;
        p[16 + j] = input[axis + 1..].iter().product::<usize>() as u32;
    }

    Ok((shape, Some(p)))
}

impl Gpu {
    fn specialized_map(&self) -> Result<&[ComputePipeline; 2]> {
        self.cached_program(
            &self.0.specialized_map,
            ["gelu_map", "mutate"],
            &[],
            concat!(
                include_str!("map.wgsl"),
                "\n",
                include_str!("map_fast.wgsl")
            ),
        )
    }
}
impl GpuTensor {
    pub(super) fn shared_activation(&self, op: Activation) -> Result<()> {
        let (code, a, b) = op.params()?;
        let mut p = [0; 32];
        p[0] = self.numel() as u32;
        p[1] = code;
        p[4] = a.to_bits();
        p[5] = b.to_bits();
        let count = p[0].div_ceil(256);
        let kernel = &self.gpu.specialized_map()?[1];
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                kernel,
                &p,
                &[&self.buffer],
                [count.min(65535), count.div_ceil(65535)],
            )
        })
    }
}
