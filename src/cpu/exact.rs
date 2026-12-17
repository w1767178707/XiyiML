use crate::Tensor;
use std::cell::Cell;

#[derive(Clone, Copy)]
struct Range {
    unit: i32,
    upper: i32,
}

// Each nonzero value is a multiple of 2^unit with magnitude below 2^upper.
fn scan(values: &[f32]) -> Option<Range> {
    let mut unit = 128;
    let mut upper = -126;
    for &v in values {
        let magnitude = v.to_bits() & 0x7fff_ffff;
        if magnitude == 0 {
            continue;
        }
        let exponent = (magnitude >> 23) as i32 - 127;
        if !(-126..=127).contains(&exponent) {
            return None;
        }
        let bits = (magnitude & 0x007f_ffff) | 0x0080_0000;
        unit = unit.min(exponent - 23 + bits.trailing_zeros() as i32);
        upper = upper.max(exponent + 1);
        if upper - unit >= 24 {
            return None;
        }
    }
    (unit < upper).then_some(Range { unit, upper })
}

fn range(values: &[f32]) -> Option<Range> {
    if values.len() < 1024 {
        return scan(values);
    }
    let Some(span) = scan(&values[..64]) else {
        return scan(values);
    };
    if span.unit <= 104 && span.upper <= 127 {
        // Adding this offset rounds to multiples of 2^unit. Check both the
        // magnitude and the exact round trip for every remaining element.
        let offset = f32::from_bits(((span.unit + 23 + 127) as u32) << 23);
        let upper = f32::from_bits(((span.upper + 127) as u32) << 23);
        if values[64..].iter().fold(true, |ok, x| {
            let magnitude = x.abs();
            let rounded = (magnitude + offset) - offset;
            ok & (magnitude < upper) & (rounded.to_bits() == magnitude.to_bits())
        }) {
            return Some(span);
        }
    }
    scan(values)
}

#[derive(Clone, Copy)]
struct Bound {
    id: u64,
    version: u64,
    range: Option<Range>,
}

thread_local! {
    static OPERANDS: [Cell<Option<Bound>>;2] = const { [Cell::new(None),Cell::new(None)] };
}

fn bound(t: &Tensor, side: usize) -> Option<Range> {
    let (id, version) = (t.cache_identity(), t.version());
    OPERANDS.with(|cache| {
        let slot = &cache[side];
        if let Some(b) = slot.get()
            && b.id == id
            && b.version == version
        {
            return b.range;
        }
        let range = t.with_f32_data(range);
        slot.set(Some(Bound { id, version, range }));
        range
    })
}

// Bound every partial sum, including cancellation. An exact F32 reduction
// then has the same result as the ordered F64 reduction rounded to F32.
pub(super) fn product(a: &Tensor, b: &Tensor, k: usize) -> bool {
    if k == 0 || !a.is_contiguous() || !b.is_contiguous() {
        return false;
    }
    let carry = (usize::BITS - (k - 1).leading_zeros()) as i32;
    let Some(left) = bound(a, 0) else {
        return false;
    };
    if left.upper - left.unit + carry >= 24 {
        return false;
    }
    let Some(right) = bound(b, 1) else {
        return false;
    };
    let unit = left.unit + right.unit;
    let upper = left.upper + right.upper + carry;
    unit >= -126 && upper <= 128 && upper - unit <= 24
}

#[cfg(test)]
mod tests {
    use super::*;
    fn vector(a: &[f32]) -> Tensor {
        Tensor::from_f32_values(a.to_vec(), vec![a.len()]).unwrap()
    }
    #[test]
    fn range_checks_every_lane_after_the_prefix() {
        let mut v = vec![1.; 1033];
        for n in [64, 159, 1024, 1032] {
            for x in [
                1.5,
                1024.,
                0.1,
                f32::NAN,
                f32::INFINITY,
                f32::from_bits(1),
                -0.0,
            ] {
                v[n] = x;
                let pair = |r: Range| (r.unit, r.upper);
                assert_eq!(range(&v).map(pair), scan(&v).map(pair));
            }
            v[n] = 1.;
        }
    }
    #[test]
    fn proves_exact_mantissas_and_rejects_out_of_range_sums() {
        let a = vector(&[0., -0., 1. / 8., -63. / 8.]);
        let b = vector(&[-63., 1., 0.]);
        assert!(product(&a, &b, 4096));
        assert!(!product(&a, &b, 4097));
        for v in [f32::NAN, f32::INFINITY, f32::from_bits(1), f32::MAX, 0.1] {
            assert!(!product(&a, &vector(&[v]), 256));
        }
        let small = vector(&[f32::MIN_POSITIVE]);
        assert!(!product(&small, &small, 2));
        let high = vector(&[2f32.powi(70)]);
        assert!(!product(&high, &high, 2));
    }
}
