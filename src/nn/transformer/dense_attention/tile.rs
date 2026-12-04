use super::Layout;

// Compute four adjacent query rows together. Each load from the packed keys
// feeds four independent accumulators, still reduced in feature order.
pub(super) fn four_dots<const D: usize>(
    queries: &[[f64; D]; 4],
    packed: &[f64],
    out: &mut [f64],
    keys: usize,
) {
    let [s0, s1, s2, s3] = four_rows_mut(out, keys);
    for ((((y0, y1), y2), y3), tile) in s0
        .chunks_mut(8)
        .zip(s1.chunks_mut(8))
        .zip(s2.chunks_mut(8))
        .zip(s3.chunks_mut(8))
        .zip(packed.as_chunks::<8>().0.as_chunks::<D>().0)
    {
        let mut sums = [[0.; 8]; 4];
        for (d, block) in tile.iter().enumerate() {
            for (s, row) in sums.iter_mut().zip(queries) {
                let factor = row[d];
                for (dest, &v) in s.iter_mut().zip(block) {
                    *dest += factor * v;
                }
            }
        }
        for (dest, sum) in [y0, y1, y2, y3].into_iter().zip(&sums) {
            dest.copy_from_slice(&sum[..dest.len()]);
        }
    }
}

/// Full eight-key groups can write a fixed vector directly to each score row.
/// Widened F32 operands have an exact F64 product. For those operands only,
/// an FMA gives the same rounded sum as multiplying then adding in F64.
pub(super) fn full_dots<const D: usize, const F32_PRODUCT: bool>(
    queries: &[[f64; D]; 4],
    packed: &[f64],
    out: &mut [f64],
    keys: usize,
) {
    let [s0, s1, s2, s3] = four_rows_mut(out, keys);
    let blocks = packed.as_chunks::<8>().0.as_chunks::<D>().0;
    for ((((a, b), c), d), tile) in s0
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(s1.as_chunks_mut::<8>().0)
        .zip(s2.as_chunks_mut::<8>().0)
        .zip(s3.as_chunks_mut::<8>().0)
        .zip(blocks)
    {
        let mut sums = [[0.; 8]; 4];
        for (k, block) in tile.iter().enumerate() {
            for (sum, query) in sums.iter_mut().zip(queries) {
                let v = query[k];
                for (dest, &x) in sum.iter_mut().zip(block) {
                    *dest = if F32_PRODUCT {
                        v.mul_add(x, *dest)
                    } else {
                        *dest + v * x
                    };
                }
            }
        }
        [*a, *b, *c, *d] = sums;
    }
}
fn four_rows_mut(slice: &mut [f64], width: usize) -> [&mut [f64]; 4] {
    let (a, rest) = slice.split_at_mut(width);
    let (b, rest) = rest.split_at_mut(width);
    let (c, d) = rest.split_at_mut(width);
    [a, b, c, d]
}

/// An unmasked causal F32 head with bounded logits and finite V. Each four
/// queries sees a growing prefix. Only its last eight-key tile needs masking.
/// Saved probability rows keep their original stride and zeroed suffix.
pub(super) fn causal_head(
    queries: &[f64],
    packed: &[f64],
    values: &[f64],
    output: &mut [f64],
    mut tape: &mut [f64],
    scale: f64,
) {
    let values = values.as_chunks::<8>().0;
    let keys = values.len();
    let mut scores = [0.; 4 * 256];
    let mut probs = [0.; 4 * 256];
    let round = |v: f64| f64::from(v as f32);
    for (i, (q, out)) in queries
        .as_chunks::<8>()
        .0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<8>().0.as_chunks_mut::<4>().0)
        .enumerate()
    {
        let used = 4 * (i + 1);
        let width = used.next_multiple_of(8);
        let scores = &mut scores[..4 * width];
        let probs = &mut probs[..4 * width];
        full_dots::<8, true>(q, &packed[..8 * width], scores, width);
        for (j, (s, p)) in scores
            .chunks_exact_mut(width)
            .zip(probs.chunks_exact_mut(width))
            .enumerate()
        {
            let valid = used - 3 + j;
            for x in &mut s[..valid] {
                *x = round(round(*x) * scale);
            }
            super::bounded_probabilities::<false>(&s[..valid], &mut p[..valid]);
            p[valid..].fill(0.);
            if !tape.is_empty() {
                tape.split_off_mut(..keys).unwrap()[..valid].copy_from_slice(&p[..valid]);
            }
        }
        four_weighted::<8, true>(probs, &values[..width], out, &round);
    }
}

pub(super) fn four_weighted<const D: usize, const F32_PRODUCT: bool>(
    probs: &[f64],
    values: &[[f64; D]],
    out: &mut [[f64; D]; 4],
    round: &impl Fn(f64) -> f64,
) {
    let mut sums = [[0.; D]; 4];
    let keys = values.len();
    let rows: [&[f64]; 4] = std::array::from_fn(|i| &probs[i * keys..(i + 1) * keys]);
    for (j, v) in values.iter().enumerate() {
        for (sums, row) in sums.iter_mut().zip(rows) {
            let p = round(row[j]);
            for (s, &x) in sums.iter_mut().zip(v) {
                *s = if F32_PRODUCT {
                    p.mul_add(x, *s)
                } else {
                    *s + p * x
                };
            }
        }
    }
    *out = sums;
}

// Accumulate gradients for four adjacent queries before writing each key or
// value gradient row back. Additions follow original query order.
fn four_outer<const D: usize>(dst: &mut [[f64; D]], coefficients: &[f64], rows: &[[f64; D]; 4]) {
    let keys = dst.len();
    let p: [&[f64]; 4] = std::array::from_fn(|i| &coefficients[i * keys..(i + 1) * keys]);
    for (j, dest) in dst.iter_mut().enumerate() {
        let mut accum = *dest;
        for (row, p) in rows.iter().zip(p) {
            for (x, &v) in accum.iter_mut().zip(row) {
                *x += p[j] * v;
            }
        }
        *dest = accum;
    }
}

// Four independent reductions can overlap without reassociating any dot product.
fn row_corrections(ds: &[f64], p: &[f64], keys: usize) -> [f64; 4] {
    let ds: [&[f64]; 4] = std::array::from_fn(|i| &ds[i * keys..(i + 1) * keys]);
    let p: [&[f64]; 4] = std::array::from_fn(|i| &p[i * keys..(i + 1) * keys]);
    let mut corrections = [0.; 4];
    for j in 0..keys {
        for r in 0..4 {
            corrections[r] += ds[r][j] * p[r][j];
        }
    }
    corrections
}

/// Future keys have zero probability and zero score derivative. The caller
/// bounds the operands so every omitted zero product in the VJP is finite.
pub(super) fn causal_backward(
    layout: Layout,
    [queries, keys, packed_v]: [&[f64]; 3],
    [probabilities, gradient]: [&[f64]; 2],
    [dq, dk, dv]: [&mut [f64]; 3],
    [ds, pv]: [&mut [f64]; 2],
) {
    let keys = keys.as_chunks::<8>().0;
    let dk = dk.as_chunks_mut::<8>().0;
    let dv = dv.as_chunks_mut::<8>().0;
    let blocks = queries
        .as_chunks::<8>()
        .0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(gradient.as_chunks::<8>().0.as_chunks::<4>().0)
        .zip(dq.as_chunks_mut::<8>().0.as_chunks_mut::<4>().0)
        .zip(probabilities.chunks_exact(4 * layout.keys));
    for (i, (((q, g), dq), saved)) in blocks.enumerate() {
        let width = (4 * (i + 1)).next_multiple_of(8);
        let ds = &mut ds[..4 * width];
        let pv = &mut pv[..4 * width];
        for (dst, src) in pv
            .chunks_exact_mut(width)
            .zip(saved.chunks_exact(layout.keys))
        {
            dst.copy_from_slice(&src[..width]);
        }
        full_dots::<8, false>(g, &packed_v[..width * 8], ds, width);
        let dots = row_corrections(ds, pv, width);
        for (j, ((d, p), dot)) in ds
            .chunks_exact_mut(width)
            .zip(pv.chunks_exact_mut(width))
            .zip(dots)
            .enumerate()
        {
            let keep = 4 * i + j + 1;
            for (d, p) in d[..keep].iter_mut().zip(&mut p[..keep]) {
                *d = *p * (*d - dot) * layout.scale;
                *p = f64::from(*p as f32);
            }
            d[keep..].fill(0.);
        }
        four_weighted::<8, false>(ds, &keys[..width], dq, &|x| x);
        four_outer(&mut dk[..width], ds, q);
        four_outer(&mut dv[..width], pv, g);
    }
}

pub(super) fn backward_four<const D: usize>(
    layout: Layout,
    [queries, keys, packed]: [&[f64]; 3],
    [p, grad]: [&[f64]; 2],
    [dq, dk, dv]: [&mut [f64]; 3],
    [ds, pv]: [&mut [f64]; 2],
    round: &impl Fn(f64) -> f64,
) {
    let input = queries.as_chunks::<D>().0.as_chunks::<4>().0;
    let upstream = grad.as_chunks::<D>().0.as_chunks::<4>().0;
    let keys = keys.as_chunks::<D>().0;
    let dk = dk.as_chunks_mut::<D>().0;
    let dv = dv.as_chunks_mut::<D>().0;
    let dq = dq.as_chunks_mut::<D>().0.as_chunks_mut::<4>().0;
    for (i, (((q, g), dq), probs)) in input
        .iter()
        .zip(upstream)
        .zip(dq)
        .zip(p.chunks_exact(4 * layout.keys))
        .enumerate()
    {
        if layout.full_tile() {
            // Upstream gradients can carry extra F64 precision.
            full_dots::<D, false>(g, packed, ds, layout.keys);
        } else {
            four_dots(g, packed, ds, layout.keys);
        }
        let corrections = layout
            .full_tile()
            .then(|| row_corrections(ds, probs, layout.keys));
        for (j, ((ds, pv), p)) in ds
            .chunks_exact_mut(layout.keys)
            .zip(pv.chunks_exact_mut(layout.keys))
            .zip(probs.chunks_exact(layout.keys))
            .enumerate()
        {
            let dot = corrections.map_or_else(
                || ds.iter().zip(p).map(|(&x, &y)| x * y).sum::<f64>(),
                |dots| dots[j],
            );
            for ((d, pr), &prob) in ds.iter_mut().zip(pv).zip(p) {
                *d = prob * (*d - dot) * layout.scale;
                *pr = round(prob);
            }
            ds[layout.allowed(4 * i + j)..].fill(0.);
        }
        four_weighted::<D, false>(ds, keys, dq, &|x| x);
        four_outer(dk, ds, q);
        four_outer(dv, pv, g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_f32_dots_preserve_extremes_subnormals_and_nonfinite_values() {
        let values = [
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -0.0,
            0.0,
            0.375,
            -0.9375,
        ]
        .map(f64::from);
        let mut queries = [values; 4];
        queries[1][0] = f64::INFINITY;
        queries[2][1] = f64::NEG_INFINITY;
        queries[3][2] = f64::NAN;
        let packed: Vec<_> = (0..8 * 128).map(|i| values[(i + i / 8) % 8]).collect();
        let mut actual = vec![0.; 4 * 128];
        let mut expected = actual.clone();
        full_dots::<8, true>(&queries, &packed, &mut actual, 128);
        four_dots(&queries, &packed, &mut expected, 128);
        for (a, b) in actual.into_iter().zip(expected) {
            assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
        }
    }
}
