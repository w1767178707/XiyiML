// Keep the same tap order, including zero-weight border taps.
#[inline(always)]
fn lerp_row(top: &[f32], bottom: &[f32], out: &mut [f32], y: f64) {
    let w = top.len();
    let mix = |a: f64, b: f64, c: f64, d: f64, x: f64| {
        (0.0 + (1. - x) * (1. - y) * a + x * (1. - y) * b + (1. - x) * y * c + x * y * d) as f32
    };
    let r = 1.min(w - 1);
    out[0] = mix(
        top[0].into(),
        top[r].into(),
        bottom[0].into(),
        bottom[r].into(),
        0.,
    );
    for ((pair, a), b) in out[1..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(top.windows(2))
        .zip(bottom.windows(2))
    {
        let (a, b, c, d) = (a[0].into(), a[1].into(), b[0].into(), b[1].into());
        pair[0] = mix(a, b, c, d, 0.25);
        pair[1] = mix(a, b, c, d, 0.75);
    }
    let (a, b) = (top[w - 1].into(), bottom[w - 1].into());
    out[2 * w - 1] = mix(a, a, b, b, 0.25);
}

pub(super) fn double(input: &[f32], h: usize, w: usize, bilinear: bool, result: &mut [f32]) {
    let size = h * w;
    crate::cpu::row_groups(
        result,
        if bilinear { 4 } else { 1 },
        4 * size,
        1,
        262_144,
        |first, out| {
            for (src, dst) in input[first * size..]
                .chunks_exact(size)
                .zip(out.chunks_exact_mut(4 * size))
            {
                for (j, rows) in dst.chunks_exact_mut(4 * w).enumerate() {
                    let (a, b) = rows.split_at_mut(2 * w);
                    let row = |i: usize| &src[i * w..(i + 1) * w];
                    let v = row(j);
                    if bilinear {
                        let next = row((j + 1).min(h - 1));
                        if j == 0 {
                            lerp_row(v, next, a, 0.);
                        } else {
                            lerp_row(row(j - 1), v, a, 0.75);
                        }
                        lerp_row(v, next, b, 0.25);
                    } else {
                        for (pair, &x) in a.as_chunks_mut::<2>().0.iter_mut().zip(v) {
                            pair.fill(x);
                        }
                        b.copy_from_slice(a);
                    }
                }
            }
        },
    );
}

pub(super) fn filter(
    input: &[f32],
    source: usize,
    stride: usize,
    filters: &[Vec<(usize, f64)>],
    result: &mut [f32],
) {
    let row = filters.len() * stride;
    if stride == 1 {
        let weights: Vec<_> = filters
            .iter()
            .map(|taps| {
                let contiguous = taps.windows(2).all(|p| p[1].0 == p[0].0 + 1);
                let start = taps.first().map_or(0, |p| p.0);
                (
                    contiguous,
                    start,
                    taps.iter().map(|t| t.1).collect::<Vec<_>>(),
                )
            })
            .collect();
        for (src, dst) in input.chunks_exact(source).zip(result.chunks_exact_mut(row)) {
            for ((v, (dense, start, w)), taps) in dst.iter_mut().zip(&weights).zip(filters) {
                *v = if *dense {
                    src[*start..]
                        .iter()
                        .zip(w)
                        .map(|(&x, &f)| x as f64 * f)
                        .sum::<f64>()
                } else {
                    taps.iter().map(|&(j, f)| src[j] as f64 * f).sum()
                } as f32;
            }
        }
    } else {
        let mut sums = vec![0.; stride];
        for (src, dst) in input
            .chunks_exact(source * stride)
            .zip(result.chunks_exact_mut(row))
        {
            for (out, taps) in dst.chunks_exact_mut(stride).zip(filters) {
                sums.fill(-0.0);
                for &(j, weight) in taps {
                    for (s, &x) in sums.iter_mut().zip(&src[j * stride..][..stride]) {
                        *s += x as f64 * weight;
                    }
                }
                for (v, &s) in out.iter_mut().zip(&sums) {
                    *v = s as f32;
                }
            }
        }
    }
}
