//! Safe binary16/bfloat16 conversion with the PyTorch CPU F32 narrowing step.
use super::DType;

fn round_shift(value: u64, shift: u32) -> u64 {
    if shift >= 64 {
        return 0;
    }
    if shift == 0 {
        return value;
    }
    let upper = value >> shift;
    let remainder = value & ((1u64 << shift) - 1);
    let midpoint = 1u64 << (shift - 1);
    upper + u64::from(remainder > midpoint || remainder == midpoint && upper & 1 != 0)
}
pub fn encode(value: f64, bfloat: bool) -> u16 {
    // Native CPU F64 -> half casts narrow through F32, including double-round
    // boundary behavior. The following integer conversion performs RNE.
    let bits = f64::from(value as f32).to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, bias, inf) = if bfloat {
        (7, 127, 0x7f80)
    } else {
        (10, 15, 0x7c00)
    };
    if exp == 0x7ff {
        let payload = (frac >> (52 - mantissa)) as u16;
        return sign | inf | if frac == 0 { 0 } else { payload.max(1) };
    }
    if exp == 0 {
        return sign;
    }
    let mut exponent = exp - 1023;
    let significand = (1u64 << 52) | frac;
    if exponent < 1 - bias {
        let shift = (52 - mantissa + 1 - bias - exponent) as u32;
        return sign | round_shift(significand, shift) as u16;
    }
    if exponent > bias {
        return sign | inf;
    }
    let mut rounded = round_shift(significand, (52 - mantissa) as u32);
    if rounded == 1 << (mantissa + 1) {
        rounded >>= 1;
        exponent += 1;
    }
    if exponent > bias {
        return sign | inf;
    }
    sign | (((exponent + bias) as u16) << mantissa) | (rounded - (1 << mantissa)) as u16
}
pub fn decode(bits: u16, bfloat: bool) -> f64 {
    let (mantissa, bias, expmask) = if bfloat {
        (7, 127, 0xff)
    } else {
        (10, 15, 0x1f)
    };
    let sign = u64::from(bits & 0x8000) << 48;
    let frac = u64::from(bits & ((1 << mantissa) - 1));
    let exponent = i32::from((bits >> mantissa) & expmask);
    if exponent == i32::from(expmask) {
        return f64::from_bits(sign | 0x7ff0_0000_0000_0000 | (frac << (52 - mantissa)));
    }
    let magnitude = if exponent == 0 {
        frac as f64 * 2.0f64.powi(1 - bias - mantissa)
    } else {
        (1. + frac as f64 / (1u64 << mantissa) as f64) * 2.0f64.powi(exponent - bias)
    };
    f64::from_bits(magnitude.to_bits() | sign)
}
impl DType {
    /// Smallest distance above one for a floating dtype.
    pub fn epsilon(self) -> Option<f64> {
        match self {
            Self::F16 => Some(2.0f64.powi(-10)),
            Self::BF16 => Some(2.0f64.powi(-7)),
            Self::F32 => Some(f32::EPSILON as f64),
            Self::F64 => Some(f64::EPSILON),
            _ => None,
        }
    }
    /// Smallest positive normal value (subnormals are also preserved).
    pub fn min_positive(self) -> Option<f64> {
        match self {
            Self::F16 => Some(2.0f64.powi(-14)),
            Self::BF16 => Some(2.0f64.powi(-126)),
            Self::F32 => Some(f32::MIN_POSITIVE as f64),
            Self::F64 => Some(f64::MIN_POSITIVE),
            _ => None,
        }
    }
    pub fn max_finite(self) -> Option<f64> {
        match self {
            Self::F16 => Some(65504.),
            Self::BF16 => Some(decode(0x7f7f, true)),
            Self::F32 => Some(f32::MAX as f64),
            Self::F64 => Some(f64::MAX),
            _ => None,
        }
    }
    /// Whether rounding to this floating storage keeps a finite value finite.
    pub fn can_represent_finite(self, value: f64) -> bool {
        value.is_finite()
            && match self {
                Self::F16 => encode(value, false) & 0x7c00 != 0x7c00,
                Self::BF16 => encode(value, true) & 0x7f80 != 0x7f80,
                Self::F32 => (value as f32).is_finite(),
                _ => true,
            }
    }
}
