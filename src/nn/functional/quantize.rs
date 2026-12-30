//! CPU MXFP8 packing. Encoded data and scales are terminal values, with no
//! implicit straight-through derivative.
use super::{Scale, ScaleValues, ScalingType, SwizzleType, scaled::scale_index};
use crate::nn::checked_elements;
use crate::{DType, Error, Result, Tensor};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScalingAlgorithm {
    /// Round the E8M0 decoding scale up to a power of two.
    #[default]
    MxfpE8m0Ru,
}

/// MXFP8 (E4M3FN with E8M0 scales) over an ordered pair of axes.
/// By default each row has a separate scale for every 32 consecutive values.
#[derive(Clone, Copy, Debug)]
pub struct QuantizeOptions {
    pub dim: [isize; 2],
    pub scaling_algorithm: ScalingAlgorithm,
    pub swizzle_type: SwizzleType,
    pub scaling_type_use_square_block_size: bool,
}
impl Default for QuantizeOptions {
    fn default() -> Self {
        Self {
            dim: [-2, -1],
            scaling_algorithm: ScalingAlgorithm::MxfpE8m0Ru,
            swizzle_type: SwizzleType::NoSwizzle,
            scaling_type_use_square_block_size: false,
        }
    }
}

/// Raw byte buffers with logical shapes and byte strides in original axis order.
/// Physical storage is a batch of matrices, each contiguous along the inner axis.
#[derive(Clone, Debug)]
pub struct QuantizedTensor {
    pub data: Vec<u8>,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub scales: Vec<u8>,
    pub scale_shape: Vec<usize>,
    pub scale_strides: Vec<usize>,
    pub swizzle: SwizzleType,
}

impl QuantizedTensor {
    /// Borrow the encoded table for a `ScaledOperand` in physical matrix order.
    pub fn scale(&self) -> Scale<'_> {
        Scale {
            recipe: ScalingType::BlockWise1x32,
            swizzle: self.swizzle,
            values: ScaleValues::E8M0(&self.scales),
        }
    }
}

fn strides(shape: &[usize], order: &[usize]) -> Result<Vec<usize>> {
    let mut stride = 1usize;
    let mut out = vec![0; shape.len()];
    for &axis in order.iter().rev() {
        out[axis] = stride;
        stride = stride
            .checked_mul(shape[axis])
            .ok_or_else(|| Error::InvalidShape("MXFP8 layout overflows".into()))?;
    }
    Ok(out)
}

fn exponent(maximum: f32) -> u8 {
    if !maximum.is_finite() {
        return 255;
    }
    let bits = (maximum * (1.0 / 448.0)).to_bits();
    let high = (bits >> 23) as u8;
    let mantissa = bits & 0x7fffff;
    // Biased exponent zero represents 2^-127, including the subnormal boundary.
    high + u8::from(mantissa > if high == 0 { 0x400000 } else { 0 })
}

/// Saturating round-to-nearest-even for the finite values of a scaled block.
fn e4m3(value: f32) -> u8 {
    let sign = ((value.to_bits() >> 24) as u8) & 0x80;
    let v = value.abs();
    let magnitude = if v < 1.0 / 64.0 {
        (v * 512.0).round_ties_even() as u8
    } else {
        let n = v.to_bits() - (120 << 23);
        ((n + 0x7ffff + ((n >> 20) & 1)) >> 20).min(126) as u8
    };
    sign | magnitude
}

fn encode(input: &Tensor, options: QuantizeOptions) -> Result<QuantizedTensor> {
    let shape = input.shape();
    let n = shape.len();
    let [outer, inner] = options.dim.map(|d| {
        if d < 0 {
            (n as isize + d) as usize
        } else {
            d as usize
        }
    });
    if outer >= n || inner >= n || outer == inner {
        return Err(Error::InvalidShape(
            "MXFP8 expects two distinct in-range axes".into(),
        ));
    }
    let (m, k) = (shape[outer], shape[inner]);
    let height = if options.scaling_type_use_square_block_size {
        32
    } else {
        1
    };
    if !m.is_multiple_of(height) || !k.is_multiple_of(32) {
        return Err(Error::InvalidShape(
            "MXFP8 matrix must contain complete 1x32 or 32x32 blocks".into(),
        ));
    }
    let columns = k / 32;
    let swizzle = options.swizzle_type;
    let mut scale_shape = shape.clone();
    match swizzle {
        SwizzleType::NoSwizzle if height == 1 => scale_shape[inner] = columns,
        SwizzleType::Swizzle32_4_4 => {
            scale_shape[outer] = 1;
            scale_shape[inner] = checked_elements(&[m.div_ceil(128), k.div_ceil(128), 512])?;
        }
        _ => {
            return Err(Error::InvalidArgument(
                "unsupported MXFP8 scale layout".into(),
            ));
        }
    }
    let order: Vec<_> = (0..n)
        .filter(|&d| d != outer && d != inner)
        .chain([outer, inner])
        .collect();
    let mut output = QuantizedTensor {
        data: vec![0; input.numel()],
        strides: strides(&shape, &order)?,
        scales: vec![0; checked_elements(&scale_shape)?],
        scale_strides: strides(&scale_shape, &order)?,
        shape,
        scale_shape,
        swizzle,
    };
    if input.numel() == 0 {
        return Ok(output);
    }
    let scale_count = checked_elements(&[output.scale_shape[outer], output.scale_shape[inner]])?;
    let values = input.detach().permute(&order)?;
    let mut pack = |data: &[f32]| {
        for (batch, matrix) in data.chunks_exact(m * k).enumerate() {
            let base = batch * m * k;
            for row in (0..m).step_by(height) {
                for col in 0..columns {
                    let mut maximum = 0.0f32;
                    for r in row..row + height {
                        let start = r * k + 32 * col;
                        for &v in &matrix[start..start + 32] {
                            maximum = if v.is_finite() {
                                maximum.max(v.abs())
                            } else {
                                f32::INFINITY
                            };
                        }
                    }
                    let scale = match options.scaling_algorithm {
                        ScalingAlgorithm::MxfpE8m0Ru => exponent(maximum),
                    };
                    let inv = f32::from_bits(u32::from(254u8.saturating_sub(scale)) << 23);
                    for r in row..row + height {
                        let start = r * k + 32 * col;
                        let idx = scale_index(swizzle, columns, r, col);
                        output.scales[batch * scale_count + idx] = scale;
                        let dst = &mut output.data[base + start..base + start + 32];
                        if scale == 255 {
                            dst.fill(0x7f);
                        } else {
                            for (y, &v) in dst.iter_mut().zip(&matrix[start..start + 32]) {
                                *y = e4m3(v * inv);
                            }
                        }
                    }
                }
            }
        }
    };
    if values.with_contiguous_f32(&mut pack).is_none() {
        pack(
            &values
                .data()
                .into_iter()
                .map(|v| v as f32)
                .collect::<Vec<_>>(),
        );
    }
    Ok(output)
}

/// Encode F16, BF16 or F32 input into MXFP8 data and E8M0 scales.
pub fn quantize_tensor(input: &Tensor, options: QuantizeOptions) -> Result<QuantizedTensor> {
    if !matches!(input.dtype(), DType::F16 | DType::BF16 | DType::F32) {
        return Err(Error::InvalidArgument(
            "MXFP8 requires F16, BF16 or F32 input".into(),
        ));
    }
    encode(input, options)
}

/// Quantize independently in the requested and reversed axis orders.
/// Dual MXFP8 uses swizzled scales and 1x32 blocks in both directions.
pub fn quantize_tensor_dual(
    input: &Tensor,
    mut options: QuantizeOptions,
) -> Result<(QuantizedTensor, QuantizedTensor)> {
    if options.swizzle_type != SwizzleType::Swizzle32_4_4
        || options.scaling_type_use_square_block_size
    {
        return Err(Error::InvalidArgument(
            "dual MXFP8 requires swizzled 1x32 scales".into(),
        ));
    }
    let first = quantize_tensor(input, options)?;
    options.dim.reverse();
    Ok((first, encode(input, options)?))
}
