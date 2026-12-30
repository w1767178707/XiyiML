//! Device storage for two F16/BF16 elements per aligned 32-bit word.
//! F32 kernels cannot accidentally bind a packed buffer as an ordinary tensor.
use super::*;
use xiyiml::DType;

mod adam;
mod broadcast;
mod pool;
pub use pool::GpuFractionalPool16;
mod local_norm;
mod transform;
pub use adam::AcceleratedAdam16;
pub(crate) use adam::Update16;
pub(crate) use broadcast::Map16;

pub(crate) type Pipelines = [ComputePipeline; 32];

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ArithmeticMode {
    pub half_sum: bool,
    pub half_reduce: bool,
    pub half_sgd: bool,
    pub round_before_bias: bool,
}

#[derive(Clone, Debug)]
pub struct GpuTensor16 {
    pub(crate) gpu: Gpu,
    pub(crate) buffer: Buffer,
    shape: Vec<usize>,
    dtype: DType,
}

pub(crate) fn format(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        _ => Err(invalid("16-bit device storage requires F16 or BF16")),
    }
}

impl Gpu {
    /// Upload a CPU F16/BF16 tensor without widening it. Strided views are allowed.
    pub fn upload16(&self, t: &Tensor) -> Result<GpuTensor16> {
        let dtype = t.dtype();
        let shape = t.shape();
        self.bytes(&shape)?;
        let mut bits = match dtype {
            DType::F16 => t.data_f16_bits()?,
            DType::BF16 => t.data_bf16_bits()?,
            _ => return Err(invalid("upload16 requires a CPU F16 or BF16 tensor")),
        };
        if bits.len() % 2 != 0 {
            bits.push(0);
        }
        let words: Vec<_> = bits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| u32::from(v[0]) | (u32::from(v[1]) << 16))
            .collect();
        Ok(GpuTensor16 {
            gpu: self.clone(),
            buffer: self.init(&words, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST),
            shape,
            dtype,
        })
    }

    pub(crate) fn packed16_program(&self) -> Result<&Pipelines> {
        macro_rules! packed_source {
            ($($prefix:literal,)+) => {
                concat!(
                    $($prefix,)+
                    include_str!("rounding.wgsl"),
                    include_str!("map.wgsl"),
                    include_str!("packed16.wgsl"),
                    include_str!("packed16/pointwise.wgsl"),
                    include_str!("packed16/train.wgsl"),
                    include_str!("packed16/rows.wgsl"),
                    include_str!("packed16/spatial.wgsl"),
                    include_str!("packed16/broadcast.wgsl"),
                    include_str!("packed16/transform.wgsl"),
                    include_str!("events/compact.wgsl"),
                    include_str!("packed16/local_norm.wgsl")
                )
            };
        }
        let source = if self.supports_f16() {
            packed_source!(
                "enable f16;\nalias Narrow = f16;\n",
                "fn decode_half(v:u32)->vec2f{return vec2f(bitcast<vec2h>(v));}\n",
                "fn encode_half(v:vec2f)->u32{return bitcast<u32>(vec2h(v));}\n",
                "fn accumulate_half(s:vec2f,x:f32,y:vec2f)->vec2f{return vec2f(vec2h(s)+f16(x)*vec2h(y));}\n",
            )
        } else {
            packed_source!(
                "alias Narrow = f32;\n",
                "fn decode_half(v:u32)->vec2f{return unpack2x16float(v);}\n",
                "fn encode_half(v:vec2f)->u32{return pack2x16float(v);}\n",
                "fn accumulate_half(s:vec2f,x:f32,y:vec2f)->vec2f{return s+x*y;}\n",
            )
        };
        self.cached_program(
            &self.0.packed16,
            [
                "narrow16",
                "widen16",
                "point16",
                "reduce16",
                "candidate16",
                "product16",
                "tails16",
                "unary16",
                "expr16",
                "adam16",
                "mse16",
                "rows16",
                "gate16",
                "gate_grad16",
                "conv16",
                "conv_dw16",
                "conv_db16",
                "norm16",
                "norm_affine16",
                "broadcast16",
                "broadcast16_grad",
                "broadcast16_fold",
                "running16",
                "pad16",
                "resize16",
                "spike_linear16",
                "spike_dw16",
                "spike_bias16",
                "local16",
                "local_grad16",
                "fold_axis16",
                "permute16",
            ],
            &[],
            source,
        )
    }
}

impl GpuTensor {
    /// Convert F32 to a compact F16/BF16 tensor entirely on device.
    pub fn pack16(&self, dtype: DType) -> Result<GpuTensor16> {
        self.pack16_scaled(dtype, 1.)
    }

    pub(crate) fn pack16_scaled(&self, dtype: DType, scale: f32) -> Result<GpuTensor16> {
        if self.tokens.is_some() {
            return Err(invalid("cannot pack integer tokens as floating values"));
        }
        let out = GpuTensor16::allocate(&self.gpu, self.shape(), dtype)?;
        out.encode(
            0,
            &out.config(0, scale),
            &[&self.buffer, &out.buffer],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok(out)
    }
}

impl GpuTensor16 {
    pub(crate) fn allocate(gpu: &Gpu, shape: &[usize], dtype: DType) -> Result<Self> {
        format(dtype)?;
        let n = (gpu.bytes(shape)? / 4) as usize;
        let buffer = gpu.device_buffer16(n.div_ceil(2));
        Ok(Self {
            gpu: gpu.clone(),
            buffer,
            shape: shape.to_vec(),
            dtype,
        })
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    /// Includes two bytes of alignment padding if the element count is odd.
    pub fn storage_bytes(&self) -> u64 {
        self.buffer.size()
    }

    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        if self.gpu.bytes(shape)? / 4 != self.numel() as u64 {
            return Err(invalid("packed reshape changes the element count"));
        }
        Ok(Self {
            shape: shape.to_vec(),
            ..self.clone()
        })
    }

    /// Return the original F16/BF16 bits, transferring only packed storage.
    pub fn to_cpu(&self) -> Result<Tensor> {
        let bytes = self.storage_bytes();
        self.gpu.readback(
            bytes,
            |e, dst| e.copy_buffer_to_buffer(&self.buffer, 0, dst, 0, bytes),
            |v| self.decode_cpu(v),
        )
    }
    fn decode_cpu(&self, v: &[u8]) -> Result<Tensor> {
        let bits = v
            .as_chunks::<2>()
            .0
            .iter()
            .take(self.numel())
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        if self.dtype == DType::F16 {
            Tensor::from_f16_bits(bits, self.shape.clone())
        } else {
            Tensor::from_bf16_bits(bits, self.shape.clone())
        }
    }
    pub fn to_f32(&self) -> Result<GpuTensor> {
        let out = self.gpu.allocate(&self.shape)?;
        let cfg = self.config(0, 1.);
        self.encode(
            1,
            &cfg,
            &[&self.buffer, &out.buffer],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok(out)
    }

    pub(crate) fn check(&self, gpu: &Gpu, dtype: DType) -> Result<()> {
        if self.dtype != dtype || !Arc::ptr_eq(&self.gpu.0, &gpu.0) {
            return Err(invalid(
                "packed operands require identical device and dtype",
            ));
        }
        Ok(())
    }

    pub(crate) fn config(&self, op: u32, factor: f32) -> [u32; 32] {
        let mut cfg = [0; 32];
        cfg[0] = self.numel() as u32;
        cfg[1] = if self.dtype == DType::F16 { 1 } else { 2 };
        cfg[2] = op;
        cfg[3] = factor.to_bits();
        cfg
    }
    pub(crate) fn encode(
        &self,
        index: usize,
        cfg: &[u32; 32],
        buffers: &[&Buffer],
        grid: [u32; 2],
    ) -> Result<()> {
        let pipeline = &self.gpu.packed16_program()?[index];
        self.gpu
            .record(|enc| self.gpu.dispatch(enc, pipeline, cfg, buffers, grid))
    }
    fn binary(&self, rhs: &Self, op: u32, factor: f32) -> Result<Self> {
        rhs.check(&self.gpu, self.dtype)?;
        if self.shape != rhs.shape {
            if op <= 3 {
                return Map16::Binary(op + 32).forward(&[self, rhs]);
            }
            return Err(invalid("packed arithmetic requires equal shapes"));
        }
        let dst = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        let mut cfg = dst.config(op, factor);
        cfg[7] = u32::from(op <= 2 && self.dtype == DType::F16 && self.gpu.supports_f16());
        dst.encode(
            2,
            &cfg,
            &[&self.buffer, &dst.buffer, &rhs.buffer],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok(dst)
    }
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 0, 0.)
    }
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 1, 0.)
    }
    pub(crate) fn sub_scaled(&self, rhs: &Self, scale: f32) -> Result<Self> {
        self.binary(rhs, 8, scale)
    }
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 2, 0.)
    }
    pub fn square(&self) -> Result<Self> {
        self.mul(self)
    }
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 3, 0.)
    }
    pub fn scale(&self, factor: f32) -> Result<Self> {
        self.binary(self, 4, factor)
    }
    pub fn relu(&self) -> Result<Self> {
        self.binary(self, 5, 0.)
    }
    pub(crate) fn relu_vjp(&self, dy: &Self) -> Result<Self> {
        self.binary(dy, 6, 0.)
    }
    /// Gated linear unit with compact input and output, including odd-sized halves.
    pub fn glu(&self, axis: isize) -> Result<Self> {
        self.glu16(axis, None)
    }

    /// Gated linear unit pullback. Both operands must use the same device and dtype.
    pub fn glu_vjp(&self, axis: isize, grad: &Self) -> Result<Self> {
        self.glu16(axis, Some(grad))
    }

    pub(crate) fn glu16(&self, axis: isize, grad: Option<&Self>) -> Result<Self> {
        let axis = layout::axis(axis, self.shape.len())?;
        let mut shape = self.shape.clone();
        if !shape[axis].is_multiple_of(2) {
            return Err(Error::InvalidShape("GLU needs an even axis".into()));
        }
        shape[axis] /= 2;
        if let Some(dy) = grad {
            dy.check(&self.gpu, self.dtype)?;
            if dy.shape != shape {
                return Err(invalid("packed GLU gradient shape mismatch"));
            }
        }
        let dst = Self::allocate(
            &self.gpu,
            if grad.is_some() { &self.shape } else { &shape },
            self.dtype,
        )?;
        let mut cfg = dst.config(if grad.is_some() { 11 } else { 10 }, 0.);
        cfg[5] = shape[axis..].iter().product::<usize>() as u32;
        dst.encode(
            2,
            &cfg,
            &[&self.buffer, &dst.buffer, &grad.unwrap_or(self).buffer],
            grid_128(dst.numel().div_ceil(2)),
        )?;
        Ok(dst)
    }

    /// Apply a scalar nonlinearity without allocating an F32 tensor.
    pub fn activate(&self, op: Activation) -> Result<Self> {
        self.expression(&[op.params()?], None)
    }

    /// Multiply a local activation derivative by the upstream gradient.
    pub fn activation_vjp(&self, op: Activation, grad: &Self) -> Result<Self> {
        self.expression(&[op.params()?], Some(grad))
    }

    pub fn gelu(&self) -> Result<Self> {
        self.activate(Activation::Gelu)
    }

    pub fn silu(&self) -> Result<Self> {
        self.activate(Activation::Silu)
    }

    pub(crate) fn expression(&self, ops: &[(u32, f32, f32)], grad: Option<&Self>) -> Result<Self> {
        if let Some(dy) = grad {
            dy.check(&self.gpu, self.dtype)?;
            if self.shape != dy.shape {
                return Err(invalid("packed expression gradient shape mismatch"));
            }
        }
        if ops.is_empty() || ops.len() > 8 {
            return Err(invalid("invalid packed expression length"));
        }
        // Only a standalone square ends at a compact rounding boundary.
        if grad.is_none() && matches!(ops, [(17, _, _)]) {
            return self.square();
        }
        let mut cfg = self.config(ops.len() as u32, 0.);
        cfg[7] = u32::from(grad.is_some());
        let index = if let &[(op, a, b)] = ops {
            cfg[2] = op;
            cfg[3] = a.to_bits();
            cfg[4] = b.to_bits();
            7
        } else {
            // Plain sequential chains omit source slots. Normalize them to
            // the same representation as expressions containing branches.
            let chain = ops.iter().all(|op| op.0 < 1 << 16);
            for (i, &(op, a, b)) in ops.iter().enumerate() {
                cfg[8 + i] = if chain { op | ((i as u32) << 8) } else { op };
                cfg[16 + i] = a.to_bits();
                cfg[24 + i] = b.to_bits();
            }
            8
        };
        let dst = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        self.encode(
            index,
            &cfg,
            &[&self.buffer, &dst.buffer, &grad.unwrap_or(self).buffer],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok(dst)
    }

    fn gate_config(&self, act: Activation) -> Result<[u32; 32]> {
        let (op, a, b) = act.params()?;
        let mut cfg = self.config(op, a);
        cfg[4] = b.to_bits();
        Ok(cfg)
    }

    pub(crate) fn gate(&self, act: Activation, value: &Self, skip: Option<&Self>) -> Result<Self> {
        let mut cfg = self.gate_config(act)?;
        cfg[7] = u32::from(skip.is_some());
        let out = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        self.encode(
            12,
            &cfg,
            &[
                &self.buffer,
                &out.buffer,
                &value.buffer,
                &skip.unwrap_or(self).buffer,
            ],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok(out)
    }

    pub(crate) fn gate_vjp(
        &self,
        act: Activation,
        value: &Self,
        dy: &Self,
    ) -> Result<(Self, Self)> {
        let cfg = self.gate_config(act)?;
        let dx = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        let dv = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        self.encode(
            13,
            &cfg,
            &[
                &self.buffer,
                &dx.buffer,
                &value.buffer,
                &dy.buffer,
                &dv.buffer,
            ],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok((dx, dv))
    }

    pub fn softmax(&self, axis: usize) -> Result<Self> {
        self.normalize(axis, 0, None, false)
    }
    pub fn log_softmax(&self, axis: usize) -> Result<Self> {
        self.normalize(axis, 1, None, false)
    }
    pub fn softmin(&self, axis: isize) -> Result<Self> {
        self.normalize(layout::axis(axis, self.shape.len())?, 2, None, false)
    }

    pub(crate) fn normalize(
        &self,
        axis: usize,
        op: u32,
        dy: Option<&Self>,
        half: bool,
    ) -> Result<Self> {
        if let Some(g) = dy {
            g.check(&self.gpu, self.dtype)?;
            if g.shape() != self.shape() {
                return Err(invalid("compact normalization seed shape mismatch"));
            }
        }
        let source = dy.unwrap_or(self);
        self.row_op(
            axis,
            op,
            u32::from(dy.is_some()) | (u32::from(half) << 1),
            1.,
            &source.buffer,
            &self.gpu.0.dummy,
        )
    }

    fn row_op(
        &self,
        axis: usize,
        op: u32,
        flags: u32,
        scale: f32,
        source: &Buffer,
        losses: &Buffer,
    ) -> Result<Self> {
        let width = *self
            .shape
            .get(axis)
            .ok_or_else(|| invalid("packed normalization axis out of range"))?;
        let rows = (self.numel() / width) as u32;
        let mut cfg = self.config(op, scale);
        cfg[4..8].copy_from_slice(&[
            rows,
            self.shape[axis + 1..].iter().product::<usize>() as u32,
            width as u32,
            flags,
        ]);
        let dst = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        let pipeline = &self.gpu.packed16_program()?[11];
        self.gpu.record(|enc| {
            // A contiguous even row owns complete output words. Only
            // split words need the zero initialization for atomic OR.
            if cfg[5] != 1 || !width.is_multiple_of(2) {
                enc.clear_buffer(&dst.buffer);
            }
            self.gpu.dispatch(
                enc,
                pipeline,
                &cfg,
                &[&self.buffer, &dst.buffer, source, losses],
                [rows.min(65535), rows.div_ceil(65535)],
            )
        })?;
        Ok(dst)
    }
    pub(crate) fn loss_seed(&self, target: Target<'_>, scale: f32) -> Result<(GpuTensor, Self)> {
        if let Target::Mse(y) = target {
            return self.mse_seed(y, scale);
        }
        let axis = usize::from(self.shape.len() > 1);
        let width = *self
            .shape
            .get(axis)
            .ok_or_else(|| invalid("cross entropy needs a class axis"))?;
        let rows = self.numel() / width;
        let (labels, _) = target.prepare_for(&self.gpu, rows, width, &self.shape)?;
        let values = self.gpu.allocate(&[rows])?;
        let seed = self.row_op(axis, 3, 0, scale, &labels, &values.buffer)?;
        Ok((values.mean()?, seed))
    }

    fn mse_seed(&self, target: &GpuTensor, scale: f32) -> Result<(GpuTensor, Self)> {
        let (labels, _) =
            Target::Mse(target).prepare_for(&self.gpu, 1, self.numel(), self.shape())?;
        let partials = self.numel().div_ceil(256);
        let sums = self.gpu.allocate(&[partials])?;
        let seed = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        let mut cfg = self.config(0, scale);
        cfg[4] = partials as u32;
        self.encode(
            10,
            &cfg,
            &[&self.buffer, &seed.buffer, &labels, &sums.buffer],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok((
            if partials == 1 {
                sums.reshape(&[])?
            } else {
                sums.sum()?
            },
            seed,
        ))
    }

    /// Sum one axis on the device, using F32 accumulation and compact output.
    pub fn sum_dim(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_axis16(axis, keepdim, false, None, false)
    }

    /// Average one axis on the device, scaling before the final compact write.
    pub fn mean_dim(&self, axis: isize, keepdim: bool) -> Result<Self> {
        self.reduce_axis16(axis, keepdim, true, None, false)
    }

    pub(crate) fn reduce_axis(
        &self,
        axis: isize,
        keep: bool,
        mean: bool,
        seed: Option<&Self>,
    ) -> Result<Self> {
        self.reduce_axis16(axis, keep, mean, seed, false)
    }

    pub(crate) fn reduce_axis16(
        &self,
        axis: isize,
        keep: bool,
        mean: bool,
        seed: Option<&Self>,
        half: bool,
    ) -> Result<Self> {
        let axis = layout::axis(axis, self.shape.len())?;
        let mut shape = self.shape.clone();
        let size = shape[axis];
        let stride = shape[axis + 1..].iter().product::<usize>();
        if keep {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        if let Some(seed) = seed {
            seed.check(&self.gpu, self.dtype)?;
            if shape != seed.shape {
                return Err(invalid("packed reduction gradient shape mismatch"));
            }
        }
        // Both the forward and its VJP are just views for a singleton axis.
        if size == 1 {
            return match seed {
                Some(dy) => dy.reshape(&self.shape),
                None => self.reshape(&shape),
            };
        }
        let dst = Self::allocate(
            &self.gpu,
            if seed.is_some() { &self.shape } else { &shape },
            self.dtype,
        )?;
        let mut cfg = dst.config(7, if mean { 1. / size as f32 } else { 1. });
        cfg[4] = size as u32;
        cfg[5] = stride as u32;
        cfg[7] = u32::from(half);
        let words = dst.numel().div_ceil(2);
        if let Some(seed) = seed {
            dst.encode(
                2,
                &cfg,
                &[&self.buffer, &dst.buffer, &seed.buffer],
                grid_128(words),
            )?;
        } else {
            // A single thread per pair leaves long, narrow reductions
            // underoccupied. Keep coalesced serial reads on very wide grids.
            let (kernel, grid) = if size > 512 && (stride <= 16 || words <= 4096) {
                let blocks = words as u32;
                (30, [blocks.min(65535), blocks.div_ceil(65535)])
            } else {
                (3, grid_128(words))
            };
            dst.encode(kernel, &cfg, &[&self.buffer, &dst.buffer], grid)?;
        }
        Ok(dst)
    }

    pub(crate) fn sgd_candidate(
        &self,
        grad: &Self,
        lr: f32,
        half: bool,
        scale: f32,
        loss: &GpuTensor,
        flag: &GpuTensor,
    ) -> Result<Self> {
        grad.check(&self.gpu, self.dtype)?;
        if self.shape != grad.shape {
            return Err(invalid("SGD gradient and weight shapes differ"));
        }
        let dst = Self::allocate(&self.gpu, &self.shape, self.dtype)?;
        let mut cfg = self.config(u32::from(half), lr);
        cfg[7] = scale.to_bits();
        dst.encode(
            4,
            &cfg,
            &[
                &self.buffer,
                &dst.buffer,
                &grad.buffer,
                &loss.buffer,
                &flag.buffer,
            ],
            grid_128(self.numel().div_ceil(2)),
        )?;
        Ok(dst)
    }

    /// Matrix product with F32 accumulation and 16-bit output.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.product(rhs, [false, false], None, false, ArithmeticMode::default())
    }
    /// Native F16 multiplication and accumulation. Precision and range are
    /// lower than for matmul. Requires F16 buffers and SHADER_F16 support.
    pub fn matmul_f16_accum(&self, rhs: &Self) -> Result<Self> {
        self.product(
            rhs,
            [false, false],
            None,
            false,
            ArithmeticMode {
                half_sum: true,
                ..Default::default()
            },
        )
    }

    pub(crate) fn product(
        &self,
        rhs: &Self,
        [ta, tb]: [bool; 2],
        bias: Option<&Self>,
        relu: bool,
        mode: ArithmeticMode,
    ) -> Result<Self> {
        rhs.check(&self.gpu, self.dtype)?;
        if mode.half_sum && (!self.gpu.supports_f16() || self.dtype != DType::F16) {
            return Err(invalid(
                "F16 accumulation needs native F16 hardware and tensors",
            ));
        }
        let dims = |x: &Self, transposed| match x.shape() {
            &[r, c] => Ok(if transposed { (c, r) } else { (r, c) }),
            _ => Err(invalid("packed product requires two matrices")),
        };
        let (m, k) = dims(self, ta)?;
        let (l, n) = dims(rhs, tb)?;
        if l != k {
            return Err(invalid("packed product inner dimensions differ"));
        }
        if let Some(v) = bias {
            v.check(&self.gpu, self.dtype)?;
            if v.shape() != [n] {
                return Err(invalid("packed linear bias width mismatch"));
            }
        }
        let dst = Self::allocate(&self.gpu, &[m, n], self.dtype)?;
        let flags = u32::from(ta)
            | (u32::from(tb) << 1)
            | (u32::from(bias.is_some()) << 2)
            | (u32::from(relu) << 3)
            | (u32::from(mode.half_sum) << 4)
            | (u32::from(mode.round_before_bias) << 5);
        let mut cfg = dst.config(0, 0.);
        cfg[4..8].copy_from_slice(&[m as u32, k as u32, n as u32, flags]);
        let (index, grid) = if n.is_multiple_of(2) {
            let groups = (m.div_ceil(16) * n.div_ceil(16)) as u32;
            (5, [groups.min(65535), groups.div_ceil(65535)])
        } else if m >= 8 && n >= 15 && k >= 16 {
            // Each row uses seven full words and borrows the next column
            // to pack an odd row or finish the cross-row word.
            cfg[2] = 1;
            let groups = (m.div_ceil(16) * (n - 1).div_ceil(14)) as u32;
            (6, [groups.min(65535), groups.div_ceil(65535)])
        } else {
            (6, grid_128(dst.numel().div_ceil(2)))
        };
        dst.encode(
            index,
            &cfg,
            &[
                &self.buffer,
                &dst.buffer,
                &rhs.buffer,
                bias.map_or(&self.gpu.0.dummy, |v| &v.buffer),
            ],
            grid,
        )?;
        Ok(dst)
    }
}
impl Gpu {
    pub(crate) fn device_buffer16(&self, words: usize) -> Buffer {
        self.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("16-bit tensor"),
            size: (words as u64) * 4,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    }
}
