use crate::{DType, Error, Result, Tensor};
use std::ops::Range;

/// Encoding of a scaled operand. FP4 stores the first element in the low nibble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowPrecisionFormat {
    E4M3Fn,
    E5M2,
    E2M1FnX2,
}

/// Axes refer to the output row (left operand) or column (right operand) and K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingType {
    TensorWise,
    RowWise,
    BlockWise1x16,
    BlockWise1x32,
    BlockWise1x128,
    BlockWise128x128,
}

/// Storage order of decoding factors, matching PyTorch 2.16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwizzleType {
    #[default]
    NoSwizzle,
    Swizzle32_4_4,
    Swizzle32_8,
}

/// Decoding factors, including raw exponent-only MX and NVFP4 block scales.
#[derive(Clone, Copy, Debug)]
pub enum ScaleValues<'a> {
    Scalar(f32),
    F32(&'a [f32]),
    E8M0(&'a [u8]),
    E4M3Fn(&'a [u8]),
}

impl ScaleValues<'_> {
    fn len(self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::F32(values) => values.len(),
            Self::E8M0(bytes) | Self::E4M3Fn(bytes) => bytes.len(),
        }
    }

    fn at(self, i: usize) -> f32 {
        match self {
            Self::Scalar(v) => v,
            Self::F32(values) => values[i],
            Self::E4M3Fn(bytes) => FP8_E4M3[usize::from(bytes[i])],
            Self::E8M0(bytes) => match bytes[i] {
                0 => f32::from_bits(1 << 22),
                255 => f32::NAN,
                exponent => f32::from_bits(u32::from(exponent) << 23),
            },
        }
    }
}

/// One scale table per matrix or a table shared across a batch. Multiple scale
/// descriptors multiply in slice order. Unswizzled tables use `[outer, K-block]`.
#[derive(Clone, Copy, Debug)]
pub struct Scale<'a> {
    pub recipe: ScalingType,
    pub swizzle: SwizzleType,
    pub values: ScaleValues<'a>,
}

impl Scale<'_> {
    pub fn tensor(value: f32) -> Self {
        Self {
            recipe: ScalingType::TensorWise,
            swizzle: SwizzleType::NoSwizzle,
            values: ScaleValues::Scalar(value),
        }
    }
}

const fn fp8_table(bits: u8, finite: bool) -> [f32; 256] {
    let mut result = [0.; 256];
    let mask = (1 << bits) - 1;
    let max_exp = 127 >> bits;
    let bias = (max_exp / 2) as i32;
    let mut i = 0;
    while i < 256 {
        let byte = i as u8;
        let exponent = (byte & 0x7f) >> bits;
        let mantissa = byte & mask;
        let positive = if exponent == max_exp && (!finite || mantissa == mask) {
            if mantissa == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        } else if exponent == 0 {
            (mantissa as f32) * f32::from_bits(((128 - bias - bits as i32) as u32) << 23)
        } else {
            f32::from_bits(
                (((exponent as i32 - bias + 127) as u32) << 23)
                    | ((mantissa as u32) << (23 - bits)),
            )
        };
        result[i] = if byte & 128 == 0 { positive } else { -positive };
        i += 1;
    }
    result
}

const FP8_E4M3: [f32; 256] = fp8_table(3, true);
const FP8_E5M2: [f32; 256] = fp8_table(2, false);
const FP4: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

fn extent(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |n, d| {
        n.checked_mul(*d)
            .filter(|&v| v <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("scaled matrix size overflow".into()))
    })
}

/// Borrowed, row-major low-precision matrix or batch. The shape uses logical
/// element counts, including the unpacked final dimension for FP4.
#[derive(Clone, Copy, Debug)]
pub struct ScaledOperand<'a> {
    bytes: &'a [u8],
    format: LowPrecisionFormat,
    scales: &'a [Scale<'a>],
    rows: usize,
    cols: usize,
    batch: Option<usize>,
    transposed: bool,
    group_scales: bool,
}

impl<'a> ScaledOperand<'a> {
    pub fn new(
        bytes: &'a [u8],
        shape: &[usize],
        format: LowPrecisionFormat,
        scales: &'a [Scale<'a>],
    ) -> Result<Self> {
        let (batch, rows, cols) = match *shape {
            [m, n] => (None, m, n),
            [g, m, n] => (Some(g), m, n),
            _ => {
                return Err(Error::InvalidShape(
                    "scaled operand requires rank 2 or 3".into(),
                ));
            }
        };
        if scales.is_empty() {
            return Err(Error::InvalidArgument(
                "supply at least one decoding scale".into(),
            ));
        }
        let elements = extent(&[rows, cols])?;
        let len = extent(&[batch.unwrap_or(1), elements])?;
        let expected = if format == LowPrecisionFormat::E2M1FnX2 {
            if !cols.is_multiple_of(2) {
                return Err(Error::InvalidShape(
                    "packed FP4 rows require an even length".into(),
                ));
            }
            len / 2
        } else {
            len
        };
        if bytes.len() != expected {
            return Err(Error::InvalidShape(
                "low-precision buffer length differs from shape".into(),
            ));
        }
        Ok(Self {
            bytes,
            format,
            scales,
            rows,
            cols,
            batch,
            transposed: false,
            group_scales: false,
        })
    }

    /// Transpose the last two axes without repacking bytes, e.g. a packed `[N, K]` weight.
    pub fn transpose(mut self) -> Self {
        std::mem::swap(&mut self.rows, &mut self.cols);
        self.transposed = !self.transposed;
        self
    }

    /// For a K-partitioned grouped product, read concatenated per-group scale tables.
    /// Block boundaries and swizzle padding restart in each group, matching packed
    /// PyTorch MX scales. Rowwise tables may contain rows for empty groups.
    pub fn with_grouped_scales(mut self) -> Self {
        self.group_scales = true;
        self
    }

    fn decode(&self, left: bool, needed: bool, ends: Option<&[usize]>) -> Result<Vec<f32>> {
        let (outer, k) = if left {
            (self.rows, self.cols)
        } else {
            (self.cols, self.rows)
        };
        let groups = self.batch.unwrap_or(1);
        let layouts = if self.group_scales {
            let ends = ends.ok_or_else(|| {
                Error::InvalidArgument(
                    "group-specific K scales require a K-partitioned grouped product".into(),
                )
            })?;
            segmented_scales(self.scales, outer, ends)?
        } else {
            vec![
                self.scales
                    .iter()
                    .map(|scale| ScaleLayout::new(*scale, outer, k, groups))
                    .collect::<Result<Vec<_>>>()?,
            ]
        };
        if !needed {
            return Ok(Vec::new());
        }
        let elements = extent(&[self.rows, self.cols])?;
        let total = extent(&[groups, elements])?;
        if !self.group_scales
            && total >= 256
            && let [scale] = self.scales
            && scale.recipe == ScalingType::TensorWise
            && scale.values.len() == 1
            && let Some(table) = match self.format {
                LowPrecisionFormat::E4M3Fn => Some(&FP8_E4M3),
                LowPrecisionFormat::E5M2 => Some(&FP8_E5M2),
                LowPrecisionFormat::E2M1FnX2 => None,
            }
        {
            let factor = scale.values.at(0);
            let table = table.map(|value| value * factor);
            if !self.transposed {
                return Ok(self
                    .bytes
                    .iter()
                    .map(|&byte| table[usize::from(byte)])
                    .collect());
            }
            let mut values = Vec::with_capacity(total);
            for matrix in self.bytes.chunks_exact(elements) {
                for row in 0..self.rows {
                    values.extend(
                        matrix[row..]
                            .iter()
                            .step_by(self.rows)
                            .map(|&byte| table[usize::from(byte)]),
                    );
                }
            }
            return Ok(values);
        }
        let mut k_groups = Vec::new();
        if self.group_scales {
            for (group, &end) in ends.unwrap_or_default().iter().enumerate() {
                k_groups.resize(end, (group, k_groups.len()));
            }
        }
        let mut decoded = Vec::with_capacity(total);
        for i in 0..total {
            let batch = i / elements;
            let row = (i % elements) / self.cols;
            let col = i % self.cols;
            let index = if self.transposed {
                batch * elements + col * self.rows + row
            } else {
                i
            };
            let mut value = match self.format {
                LowPrecisionFormat::E4M3Fn => FP8_E4M3[usize::from(self.bytes[index])],
                LowPrecisionFormat::E5M2 => FP8_E5M2[usize::from(self.bytes[index])],
                LowPrecisionFormat::E2M1FnX2 => {
                    let nibble = (self.bytes[index / 2] >> (4 * (index % 2))) & 15;
                    let value = FP4[usize::from(nibble & 7)];
                    if nibble < 8 { value } else { -value }
                }
            };
            let (outer, k) = if left { (row, col) } else { (col, row) };
            let (group, k) = if self.group_scales {
                let Some(&(group, start)) = k_groups.get(k) else {
                    decoded.push(0.);
                    continue;
                };
                (group, k - start)
            } else {
                (0, k)
            };
            for layout in &layouts[group] {
                value *= layout.at(batch, outer, k);
            }
            decoded.push(value);
        }
        Ok(decoded)
    }
}

struct ScaleLayout<'a> {
    scale: Scale<'a>,
    block: (usize, usize),
    columns: usize,
    batch_stride: usize,
    offset: usize,
}

impl<'a> ScaleLayout<'a> {
    fn geometry(scale: Scale<'a>, outer: usize, k: usize) -> Result<(Self, usize)> {
        use ScalingType::*;
        let block = match scale.recipe {
            TensorWise => (outer.max(1), k.max(1)),
            RowWise => (1, k.max(1)),
            BlockWise1x16 => (1, 16),
            BlockWise1x32 => (1, 32),
            BlockWise1x128 => (1, 128),
            BlockWise128x128 => (128, 128),
        };
        let rows = if scale.recipe == TensorWise {
            1
        } else {
            outer.div_ceil(block.0)
        };
        let columns = if matches!(scale.recipe, TensorWise | RowWise) {
            1
        } else {
            k.div_ceil(block.1)
        };
        let len = match scale.swizzle {
            SwizzleType::NoSwizzle => extent(&[rows, columns])?,
            _ if matches!(scale.recipe, TensorWise | RowWise) => {
                return Err(Error::InvalidArgument(
                    "swizzles apply to block scale tables".into(),
                ));
            }
            SwizzleType::Swizzle32_4_4 => extent(&[rows.div_ceil(128), columns.div_ceil(4), 512])?,
            SwizzleType::Swizzle32_8 => extent(&[rows.div_ceil(32), columns.div_ceil(8), 256])?,
        };
        Ok((
            Self {
                scale,
                block,
                columns,
                offset: 0,
                batch_stride: 0,
            },
            len,
        ))
    }

    fn new(scale: Scale<'a>, outer: usize, k: usize, groups: usize) -> Result<Self> {
        let (mut layout, len) = Self::geometry(scale, outer, k)?;
        layout.batch_stride = if scale.values.len() == len {
            0
        } else if scale.values.len() == extent(&[groups, len])? {
            len
        } else {
            return Err(Error::InvalidShape(format!(
                "scale buffer requires {len} values per matrix"
            )));
        };
        Ok(layout)
    }

    fn at(&self, batch: usize, outer: usize, k: usize) -> f32 {
        let (r, c) = (outer / self.block.0, k / self.block.1);
        let index = scale_index(self.scale.swizzle, self.columns, r, c);
        self.scale
            .values
            .at(self.offset + batch * self.batch_stride + index)
    }
}

pub(super) fn scale_index(swizzle: SwizzleType, columns: usize, r: usize, c: usize) -> usize {
    match swizzle {
        SwizzleType::NoSwizzle => r * columns + c,
        SwizzleType::Swizzle32_4_4 => {
            (r / 128 * columns.div_ceil(4) + c / 4) * 512
                + (r % 32) * 16
                + ((r % 128) / 32) * 4
                + c % 4
        }
        SwizzleType::Swizzle32_8 => {
            (r / 32 * columns.div_ceil(8) + c / 8) * 256
                + (c % 4) * 64
                + (r % 16) * 4
                + ((c % 8) / 4) * 2
                + (r % 32) / 16
        }
    }
}

fn segmented_scales<'a>(
    scales: &[Scale<'a>],
    outer: usize,
    ends: &[usize],
) -> Result<Vec<Vec<ScaleLayout<'a>>>> {
    let mut tables: Vec<Vec<_>> = (0..ends.len())
        .map(|_| Vec::with_capacity(scales.len()))
        .collect();
    for &scale in scales {
        let mut start = 0;
        let mut sizes = Vec::with_capacity(ends.len());
        let (mut full, mut occupied) = (0usize, 0usize);
        for (group, &end) in ends.iter().enumerate() {
            let (layout, size) = ScaleLayout::geometry(scale, outer, end - start)?;
            full = full
                .checked_add(size)
                .ok_or_else(|| Error::InvalidShape("scale table size overflow".into()))?;
            if end != start {
                occupied += size;
            }
            tables[group].push(layout);
            sizes.push((size, end != start));
            start = end;
        }
        let len = scale.values.len();
        let shared = match scale.recipe {
            ScalingType::TensorWise => len == 1,
            ScalingType::RowWise => len == outer,
            _ => false,
        };
        if !shared && len != full && len != occupied {
            return Err(Error::InvalidShape(
                "concatenated scale tables do not match the group boundaries".into(),
            ));
        }
        let mut cursor = 0;
        for (table, (size, nonempty)) in tables.iter_mut().zip(sizes) {
            table.last_mut().expect("scale appended above").offset = cursor;
            if !shared && (nonempty || len == full) {
                cursor += size;
            }
        }
    }
    Ok(tables)
}

fn output_type(dtype: DType) -> Result<()> {
    if matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "scaled product output must be F16, BF16 or F32".into(),
        ))
    }
}

fn with_bias(product: Tensor, bias: Option<&Tensor>, dtype: DType) -> Result<Tensor> {
    let value = if let Some(bias) = bias {
        if bias.shape().as_slice() != &product.shape()[product.ndim() - 1..]
            || bias.dtype() != dtype
        {
            return Err(Error::InvalidArgument(
                "scaled bias must be [N] with the output dtype".into(),
            ));
        }
        product.add(&bias.to_dtype(DType::F32)?)?
    } else {
        product
    };
    value.to_dtype(dtype)
}

#[derive(Clone, Copy)]
enum GroupAxis {
    Batch,
    Rows,
    Columns,
    Inner,
}

fn product(
    a: &ScaledOperand<'_>,
    b: &ScaledOperand<'_>,
    offsets: Option<&Tensor>,
    grouped: bool,
    alpha: f32,
) -> Result<Tensor> {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    if k != b.rows {
        return Err(Error::InvalidShape(
            "scaled product contraction dimensions differ".into(),
        ));
    }
    let (mode, extent_axis, expected_groups) = match (grouped, a.batch, b.batch) {
        (false, None, None) => (GroupAxis::Batch, 0, Some(1)),
        (true, Some(g), Some(h)) if g == h => (GroupAxis::Batch, 0, Some(g)),
        (true, None, Some(g)) => (GroupAxis::Rows, m, Some(g)),
        (true, Some(g), None) => (GroupAxis::Columns, n, Some(g)),
        (true, None, None) => (GroupAxis::Inner, k, None),
        _ => {
            return Err(Error::InvalidShape(
                "invalid scaled matrix batch dimensions".into(),
            ));
        }
    };
    let mut ends = Vec::new();
    let groups = if matches!(mode, GroupAxis::Batch) {
        if offsets.is_some() {
            return Err(Error::InvalidArgument(
                "batched matrices do not take offsets".into(),
            ));
        }
        expected_groups.unwrap_or(0)
    } else {
        let offsets = offsets
            .ok_or_else(|| Error::InvalidArgument("grouped matrices require I64 ends".into()))?;
        if offsets.ndim() != 1 || expected_groups.is_some_and(|g| offsets.numel() != g) {
            return Err(Error::InvalidShape(
                "expected one cumulative end per group".into(),
            ));
        }
        let mut previous = 0;
        for raw in offsets.data_i64()? {
            let end = usize::try_from(raw)
                .ok()
                .filter(|&v| (previous..=extent_axis).contains(&v))
                .ok_or_else(|| {
                    Error::InvalidArgument("group ends must be nondecreasing and in range".into())
                })?;
            ends.push(end);
            previous = end;
        }
        ends.len()
    };
    let stacked = grouped && matches!(mode, GroupAxis::Inner | GroupAxis::Batch);
    let shape = if stacked {
        vec![groups, m, n]
    } else {
        vec![m, n]
    };
    let count = extent(&shape)?;
    let compute = count != 0 && k != 0 && alpha != 0.;
    let inner_ends = matches!(mode, GroupAxis::Inner).then_some(ends.as_slice());
    let a_values = a.decode(true, compute, inner_ends)?;
    let b_values = b.decode(false, compute, inner_ends)?;
    let mut out = vec![0f32; count];
    if compute {
        let mut start = 0;
        for group in 0..groups {
            let end = ends.get(group).copied().unwrap_or(0);
            let (rows, columns, inner) = match mode {
                GroupAxis::Batch => (0..m, 0..n, 0..k),
                GroupAxis::Rows => (start..end, 0..n, 0..k),
                GroupAxis::Columns => (0..m, start..end, 0..k),
                GroupAxis::Inner => (0..m, 0..n, start..end),
            };
            let left = if a.batch.is_some() { group * m * k } else { 0 };
            let right = if b.batch.is_some() { group * k * n } else { 0 };
            let dest = if stacked { group * m * n } else { 0 };
            accumulate(
                &a_values[left..],
                &b_values[right..],
                &mut out[dest..],
                k,
                n,
                rows,
                columns,
                inner,
            );
            start = end;
        }
    }
    if alpha != 1. && alpha != 0. {
        for value in &mut out {
            *value *= alpha;
        }
    }
    Tensor::from_f32_values(out, shape)
}

#[allow(clippy::too_many_arguments)]
fn accumulate(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    k: usize,
    n: usize,
    rows: Range<usize>,
    cols: Range<usize>,
    inner: Range<usize>,
) {
    if rows.is_empty() || cols.is_empty() || inner.is_empty() {
        return;
    }
    let work_per_worker = 1_048_576usize.saturating_mul(n).div_ceil(cols.len());
    crate::cpu::row_groups(
        &mut out[rows.start * n..rows.end * n],
        inner.len(),
        n,
        1,
        work_per_worker,
        |start, values| {
            for (i, row) in values.chunks_exact_mut(n).enumerate() {
                let base = (rows.start + start + i) * k;
                let output = &mut row[cols.clone()];
                for p in inner.clone() {
                    let x = a[base + p];
                    let weights = &b[p * n + cols.start..p * n + cols.end];
                    for (y, w) in output.iter_mut().zip(weights) {
                        *y += x * w;
                    }
                }
            }
        },
    );
}

/// FP32 CPU accumulation with one output cast and optional differentiable `[N]` bias.
/// Raw operand bytes and scale metadata are constants. The right operand is `[K, N]`.
///
/// ```
/// use xiyiml::{DType, Result, nn::functional::{LowPrecisionFormat, Scale, ScaledOperand, scaled_mm}};
/// # fn main() -> Result<()> {
/// let scales = [Scale::tensor(0.5)];
/// let x = ScaledOperand::new(&[0x38, 0x40], &[1, 2], LowPrecisionFormat::E4M3Fn, &scales)?;
/// let weight = ScaledOperand::new(&[0x38, 0x40], &[1, 2], LowPrecisionFormat::E4M3Fn, &scales)?;
/// assert_eq!(scaled_mm(&x, &weight.transpose(), None, DType::BF16)?.item()?, 1.25);
/// # Ok(()) }
/// ```
pub fn scaled_mm(
    a: &ScaledOperand<'_>,
    b: &ScaledOperand<'_>,
    bias: Option<&Tensor>,
    dtype: DType,
) -> Result<Tensor> {
    output_type(dtype)?;
    with_bias(product(a, b, None, false, 1.)?, bias, dtype)
}

/// Compute beta * input + alpha * scaled product, rounding to input.dtype once.
pub fn scaled_addmm(
    input: &Tensor,
    a: &ScaledOperand<'_>,
    b: &ScaledOperand<'_>,
    beta: f32,
    alpha: f32,
) -> Result<Tensor> {
    output_type(input.dtype())?;
    if input.shape() != [a.rows, b.cols] {
        return Err(Error::InvalidShape(
            "scaled_addmm input must match the output matrix".into(),
        ));
    }
    let value = product(a, b, None, false, alpha)?;
    if beta == 0. && !(input.requires_grad() && crate::is_grad_enabled()) {
        return value.to_dtype(input.dtype());
    }
    let addend = if beta == 0. {
        input.narrow(0, 0, 0)?.to_dtype(DType::F32)?.sum()?
    } else {
        input.to_dtype(DType::F32)?.scale(f64::from(beta))?
    };
    value.add(&addend)?.to_dtype(input.dtype())
}

/// Write the fused result through the destination's storage.
pub fn scaled_addmm_(
    input: &mut Tensor,
    a: &ScaledOperand<'_>,
    b: &ScaledOperand<'_>,
    beta: f32,
    alpha: f32,
) -> Result<()> {
    input.inplace_update(|x| scaled_addmm(x, a, b, beta, alpha))
}

/// Scaled grouped GEMM with the same cumulative I64 end offsets as [super::grouped_mm].
/// For K partitions, scales address the full matrix by default. Use
/// [`ScaledOperand::with_grouped_scales`] for separately packed tables per group.
pub fn scaled_grouped_mm(
    a: &ScaledOperand<'_>,
    b: &ScaledOperand<'_>,
    offsets: Option<&Tensor>,
    bias: Option<&Tensor>,
    dtype: DType,
) -> Result<Tensor> {
    output_type(dtype)?;
    with_bias(product(a, b, offsets, true, 1.)?, bias, dtype)
}
