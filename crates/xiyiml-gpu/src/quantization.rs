//! Packed FP8/FP4 matrix operands, MXFP8 quantization and scaled products.
//! The packed bytes and decoding scales are constants. Results are resident
//! F32 tensors, optionally rounded once to F16 or BF16 after accumulation.
use super::{ComputePipeline, Gpu, GpuTensor, Usage, grid_128, invalid, storage::Storage};
use std::sync::{Arc, OnceLock};
pub use xiyiml::nn::functional::{
    LowPrecisionFormat, QuantizeOptions, Scale, ScaleValues, ScalingType, SwizzleType,
};
use xiyiml::{DType, Error, Result};

#[derive(Debug, Default)]
pub(super) struct Programs {
    product: OnceLock<[ComputePipeline; 2]>,
    pack: OnceLock<[ComputePipeline; 1]>,
}

#[derive(Clone, Debug)]
struct Table {
    recipe: ScalingType,
    swizzle: SwizzleType,
    encoding: u32,
    len: usize,
    multiplier: f32,
}

fn swizzle_id(swizzle: SwizzleType) -> u32 {
    match swizzle {
        SwizzleType::NoSwizzle => 0,
        SwizzleType::Swizzle32_4_4 => 1,
        SwizzleType::Swizzle32_8 => 2,
    }
}

fn scale_count(rows: usize, cols: usize, swizzle: SwizzleType) -> Result<usize> {
    let (r, c, tile) = match swizzle {
        SwizzleType::NoSwizzle => (rows, cols, 1),
        SwizzleType::Swizzle32_4_4 => (rows.div_ceil(128), cols.div_ceil(4), 512),
        SwizzleType::Swizzle32_8 => (rows.div_ceil(32), cols.div_ceil(8), 256),
    };
    r.checked_mul(c)
        .and_then(|n| n.checked_mul(tile))
        .ok_or_else(|| Error::InvalidShape("FP8 scale layout overflows".into()))
}

impl Table {
    fn layout(&self, outer: usize, k: usize) -> Result<[u32; 4]> {
        use ScalingType::*;
        let (height, width) = match self.recipe {
            TensorWise => (outer, k),
            RowWise => (1, k),
            BlockWise1x16 => (1, 16),
            BlockWise1x32 => (1, 32),
            BlockWise1x128 => (1, 128),
            BlockWise128x128 => (128, 128),
        };
        if matches!(self.recipe, TensorWise | RowWise) && self.swizzle != SwizzleType::NoSwizzle {
            return Err(invalid("swizzles require block scales"));
        }
        let cols = k.div_ceil(width);
        if self.len != scale_count(outer.div_ceil(height), cols, self.swizzle)? {
            return Err(Error::InvalidShape(
                "scale table does not match matrix orientation".into(),
            ));
        }
        Ok([
            height as u32,
            width as u32,
            cols as u32,
            swizzle_id(self.swizzle),
        ])
    }
}

/// Device-resident, two-dimensional matrix. The transpose is a metadata view.
/// The scale table addresses rows of the left matrix or columns of the right
/// matrix, with blocks along the contraction axis.
#[derive(Clone, Debug)]
pub struct GpuScaledOperand {
    gpu: Gpu,
    shape: [usize; 2],
    transposed: bool,
    format: LowPrecisionFormat,
    data: Storage,
    scales: Storage,
    table: Table,
}

impl GpuScaledOperand {
    /// Upload packed row-major bytes and a scalar, row or block scale table.
    /// An optional second tensorwise multiplier supports two-level FP4 scales.
    /// The right operand can be uploaded as `[N,K]` and transposed.
    pub fn new(
        gpu: &Gpu,
        bytes: &[u8],
        shape: &[usize],
        format: LowPrecisionFormat,
        scales: &[Scale<'_>],
    ) -> Result<Self> {
        let &[m, n] = shape else {
            return Err(Error::InvalidShape(
                "scaled GPU matrix requires rank two".into(),
            ));
        };
        gpu.bytes(shape)?;
        let fp4 = format == LowPrecisionFormat::E2M1FnX2;
        if (fp4 && !n.is_multiple_of(2)) || bytes.len() != m * n / if fp4 { 2 } else { 1 } {
            return Err(Error::InvalidShape(
                "invalid packed GPU matrix length or width".into(),
            ));
        }
        let (scale, multiplier) = match scales {
            [scale] => (scale, 1.),
            [
                scale,
                Scale {
                    recipe: ScalingType::TensorWise,
                    swizzle: SwizzleType::NoSwizzle,
                    values: ScaleValues::Scalar(k),
                },
            ] => (scale, *k),
            _ => {
                return Err(invalid(
                    "expected a GPU scale table optionally followed by a tensorwise scalar",
                ));
            }
        };
        let (encoding, len) = match scale.values {
            ScaleValues::Scalar(_) => (0, 1),
            ScaleValues::F32(x) => (0, x.len()),
            ScaleValues::E8M0(x) => (1, x.len()),
            ScaleValues::E4M3Fn(x) => (2, x.len()),
        };
        let table = Table {
            recipe: scale.recipe,
            swizzle: scale.swizzle,
            encoding,
            len,
            multiplier,
        };
        gpu.bytes(&[len])?;
        if table.layout(m, n).is_err() {
            table.layout(n, m)?;
        }
        let words = bytes
            .chunks(4)
            .map(|part| {
                let mut word = [0; 4];
                word[..part.len()].copy_from_slice(part);
                u32::from_le_bytes(word)
            })
            .collect::<Vec<_>>();
        let usage = Usage::STORAGE | Usage::COPY_SRC;
        let scales = match scale.values {
            ScaleValues::Scalar(x) => gpu.init(&[x.to_bits()], usage),
            ScaleValues::F32(x) => gpu.init(bytemuck::cast_slice(x), usage),
            ScaleValues::E8M0(x) | ScaleValues::E4M3Fn(x) => {
                gpu.init(&x.iter().copied().map(u32::from).collect::<Vec<_>>(), usage)
            }
        };
        Ok(Self {
            gpu: gpu.clone(),
            shape: [m, n],
            transposed: false,
            format,
            table,
            data: gpu.init(&words, usage).into(),
            scales: scales.into(),
        })
    }

    pub fn transpose(mut self) -> Self {
        self.shape.swap(0, 1);
        self.transposed = !self.transposed;
        self
    }

    pub fn shape(&self) -> &[usize; 2] {
        &self.shape
    }

    fn config(&self, left: bool) -> Result<[u32; 8]> {
        let [outer, k] = if left {
            self.shape
        } else {
            [self.shape[1], self.shape[0]]
        };
        let format = match self.format {
            LowPrecisionFormat::E4M3Fn => 0,
            LowPrecisionFormat::E5M2 => 1,
            LowPrecisionFormat::E2M1FnX2 => 2,
        };
        let [h, w, cols, swizzle] = self.table.layout(outer, k)?;
        Ok([
            h,
            w,
            cols,
            swizzle,
            format,
            self.transposed as u32,
            self.table.encoding,
            self.table.multiplier.to_bits(),
        ])
    }

    fn kernels(&self) -> Result<&[ComputePipeline; 2]> {
        self.gpu.cached_program(
            &self.gpu.0.quantization.product,
            ["scaled_gemm", "decode_matrix"],
            &[],
            concat!(
                include_str!("rounding.wgsl"),
                include_str!("quantization/fp8.wgsl"),
                include_str!("quantization/product.wgsl")
            ),
        )
    }

    /// Decode on device. Set `left` to match the operand's position in scaled_mm.
    pub fn dequantize(&self, left: bool) -> Result<GpuTensor> {
        let mut p = [0; 28];
        p[..4].copy_from_slice(&[self.shape[0] as u32, self.shape[1] as u32, left as u32, 0]);
        p[8..16].copy_from_slice(&self.config(left)?);
        let out = self.gpu.allocate(&self.shape)?;
        self.gpu.record(|enc| {
            self.gpu.dispatch(
                enc,
                &self.kernels()?[1],
                &p,
                &[&self.data, &self.scales, &out.buffer],
                grid_128(out.numel()),
            )
        })?;
        Ok(out)
    }

    /// Explicitly synchronize and return the physical bytes and E8M0 table
    /// for inspection or serialization. Transposing a view does not repack it.
    pub fn download_mxfp8(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.format != LowPrecisionFormat::E4M3Fn
            || self.table.encoding != 1
            || self.table.multiplier != 1.
        {
            return Err(invalid("expected E4M3FN data and E8M0 scales"));
        }
        let n = self.data.size();
        let m = self.scales.size();
        if n + m > self.gpu.0.device.limits().max_buffer_size {
            return Err(invalid(
                "combined MXFP8 readback exceeds device staging limit",
            ));
        }
        self.gpu.readback(
            n + m,
            |enc, staging| {
                enc.copy_buffer_to_buffer(&self.data, 0, staging, 0, n);
                enc.copy_buffer_to_buffer(&self.scales, 0, staging, n, m);
            },
            |bytes| {
                Ok((
                    bytes[..self.shape[0] * self.shape[1]].to_vec(),
                    bytes[n as usize..]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|s| s[0])
                        .collect(),
                ))
            },
        )
    }
}

/// MXFP8 packing over the two axes of an F32 matrix. A reversed axis order
/// packs its transpose and returns a transposed view in the original shape.
pub fn quantize_tensor(input: &GpuTensor, options: QuantizeOptions) -> Result<GpuScaledOperand> {
    let &[rows, cols] = input.shape() else {
        return Err(Error::InvalidShape("GPU MXFP8 requires a matrix".into()));
    };
    if input.tokens.is_some() {
        return Err(invalid("cannot quantize token IDs"));
    }
    let transpose = match options.dim.map(|i| if i < 0 { i + 2 } else { i }) {
        [0, 1] => false,
        [1, 0] => true,
        _ => return Err(invalid("MXFP8 requires two different matrix axes")),
    };
    let (m, k) = if transpose {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let height = if options.scaling_type_use_square_block_size {
        32
    } else {
        1
    };
    let swizzle = options.swizzle_type;
    if !m.is_multiple_of(height) || !k.is_multiple_of(32) {
        return Err(Error::InvalidShape("MXFP8 requires complete blocks".into()));
    }
    if swizzle != SwizzleType::Swizzle32_4_4 && (swizzle != SwizzleType::NoSwizzle || height != 1) {
        return Err(invalid("unsupported MXFP8 scale layout"));
    }
    let gpu = &input.gpu;
    let len = scale_count(m, k / 32, swizzle)?;
    let data = gpu.allocate(&[m * k / 4])?.buffer;
    let scales = gpu.allocate(&[len])?.buffer;
    let program = gpu.cached_program(
        &gpu.0.quantization.pack,
        ["pack_mxfp8"],
        &[],
        concat!(
            include_str!("quantization/fp8.wgsl"),
            include_str!("quantization/pack.wgsl")
        ),
    )?;
    let p = [
        m as u32,
        k as u32,
        height as u32,
        swizzle_id(swizzle),
        transpose as u32,
        0,
        0,
        0,
    ];
    gpu.record(|enc| {
        gpu.dispatch(
            enc,
            &program[0],
            &p,
            &[&input.buffer, &data, &scales],
            grid_128(m * k / height),
        )
    })?;
    Ok(GpuScaledOperand {
        gpu: gpu.clone(),
        shape: [rows, cols],
        transposed: transpose,
        format: LowPrecisionFormat::E4M3Fn,
        data,
        scales,
        table: Table {
            recipe: ScalingType::BlockWise1x32,
            swizzle,
            encoding: 1,
            len,
            multiplier: 1.,
        },
    })
}

/// Quantize both orientations of a matrix with independent 1x32 block scales.
pub fn quantize_tensor_dual(
    input: &GpuTensor,
    mut options: QuantizeOptions,
) -> Result<(GpuScaledOperand, GpuScaledOperand)> {
    if options.swizzle_type != SwizzleType::Swizzle32_4_4
        || options.scaling_type_use_square_block_size
    {
        return Err(invalid("dual MXFP8 requires swizzled 1x32 blocks"));
    }
    input.gpu.segment(|| {
        let first = quantize_tensor(input, options)?;
        options.dim.reverse();
        Ok((first, quantize_tensor(input, options)?))
    })
}

enum Add<'a> {
    Bias(Option<&'a GpuTensor>),
    Matrix(&'a GpuTensor, f32),
}

fn product(
    a: &GpuScaledOperand,
    b: &GpuScaledOperand,
    add: Add<'_>,
    alpha: f32,
    dtype: DType,
    ends: Option<&[usize]>,
) -> Result<GpuTensor> {
    let gpu = &a.gpu;
    let [m, k] = a.shape;
    let [k2, n] = b.shape;
    if !Arc::ptr_eq(&gpu.0, &b.gpu.0) {
        return Err(invalid("scaled operands belong to different GPUs"));
    }
    if k != k2 {
        return Err(Error::InvalidShape(
            "scaled product contraction dimensions differ".into(),
        ));
    }
    let round = match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        _ => return Err(invalid("scaled product output must be F32, F16 or BF16")),
    };
    let (input, beta, mode) = match add {
        Add::Bias(None) => (None, 0.0f32, 0),
        Add::Bias(Some(x)) if x.shape() == [n] => (Some(x), 1., 1),
        Add::Matrix(x, beta) if x.shape() == [m, n] => (Some(x), beta, 2),
        _ => {
            return Err(Error::InvalidShape(
                "scaled product bias must be [N] and addend [M,N]".into(),
            ));
        }
    };
    if let Some(x) = input {
        gpu.check(x)?;
        if x.tokens.is_some() {
            return Err(invalid("scaled product requires a floating addend"));
        }
    }
    let mut p = [0; 28];
    p[..8].copy_from_slice(&[
        m as u32,
        n as u32,
        k as u32,
        mode,
        alpha.to_bits(),
        beta.to_bits(),
        round,
        0,
    ]);
    p[8..16].copy_from_slice(&a.config(true)?);
    p[16..24].copy_from_slice(&b.config(false)?);
    let out = match ends {
        Some(ends) if !ends.is_empty() && ends.is_sorted() && ends[ends.len() - 1] <= k => {
            gpu.allocate(&[ends.len(), m, n])?
        }
        Some(_) => {
            return Err(invalid(
                "expected nonempty, nondecreasing group boundaries within K",
            ));
        }
        None => gpu.allocate(&[m, n])?,
    };
    let tile_count = (m.div_ceil(16) * n.div_ceil(16)) as u32;
    let grid = [tile_count.min(65535), tile_count.div_ceil(65535)];
    let input = input.map_or(&gpu.0.dummy, |x| &*x.buffer);
    gpu.record(|enc| {
        let pipeline = &a.kernels()?[0];
        let mut start = 0;
        for (group, &end) in ends.unwrap_or(&[k]).iter().enumerate() {
            p[24..27].copy_from_slice(&[start, end as u32, (group * m * n) as u32]);
            gpu.dispatch(
                enc,
                pipeline,
                &p,
                &[&a.data, &a.scales, &out.buffer, &b.data, &b.scales, input],
                grid,
            )?;
            start = end as u32;
        }
        Ok(())
    })?;
    Ok(out)
}

/// Scaled matrix product with an optional `[N]` bias. Rounding affects the
/// values, not the resident F32 storage type.
pub fn scaled_mm(
    a: &GpuScaledOperand,
    b: &GpuScaledOperand,
    bias: Option<&GpuTensor>,
    dtype: DType,
) -> Result<GpuTensor> {
    product(a, b, Add::Bias(bias), 1., dtype, None)
}

/// Partition the contraction axis of two matrices at cumulative exclusive
/// ends. Scales index the full matrices. Repeated ends produce empty products.
/// Each `[M,N]` result includes the optional `[N]` bias.
pub fn scaled_grouped_mm(
    a: &GpuScaledOperand,
    b: &GpuScaledOperand,
    ends: &[usize],
    bias: Option<&GpuTensor>,
    dtype: DType,
) -> Result<GpuTensor> {
    product(a, b, Add::Bias(bias), 1., dtype, Some(ends))
}

/// Reduce an ordinary or grouped output adjoint to the shared bias.
pub fn scaled_mm_bias_vjp(grad: &GpuTensor) -> Result<GpuTensor> {
    if grad.tokens.is_some() || !(2..=3).contains(&grad.shape().len()) {
        return Err(invalid("expected a floating matrix or batch adjoint"));
    }
    let width = grad.shape()[grad.shape().len() - 1];
    grad.reshape(&[grad.numel() / width, width])?
        .sum_dim(0, false)
}

/// Fused beta * input + alpha * A @ B with F32 output.
pub fn scaled_addmm(
    input: &GpuTensor,
    a: &GpuScaledOperand,
    b: &GpuScaledOperand,
    beta: f32,
    alpha: f32,
) -> Result<GpuTensor> {
    product(a, b, Add::Matrix(input, beta), alpha, DType::F32, None)
}

/// VJP with respect to the F32 addend. A zero beta ignores the upstream
/// values, including any nonfinite entries.
pub fn scaled_addmm_input_vjp(grad: &GpuTensor, beta: f32) -> Result<GpuTensor> {
    if grad.tokens.is_some() || grad.shape().len() != 2 {
        return Err(invalid("expected a floating matrix adjoint"));
    }
    if beta == 0. {
        return grad.gpu.allocate(grad.shape());
    }
    grad.scale(beta)
}

/// In-place scaled addmm. The original input is read before writing through its aliases.
pub fn scaled_addmm_(
    input: &mut GpuTensor,
    a: &GpuScaledOperand,
    b: &GpuScaledOperand,
    beta: f32,
    alpha: f32,
) -> Result<()> {
    input.gpu.clone().segment(|| {
        let y = scaled_addmm(input, a, b, beta, alpha)?;
        input.copy_(&y)
    })
}
