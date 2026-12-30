//! Stable last-axis softmax with typed contiguous reads and a strided fallback.
use super::{DType, Error, Result, Tensor, is_grad_enabled, softmax_row};
use crate::cpu::row_groups;

// Split ln(2) so the high product is exact. For |r| <= ln(2)/2
// the degree-13 Taylor remainder is below 6e-18. Evaluate even and
// odd pairs together so adjacent lanes can share the vector pipeline.
#[inline(always)]
fn exp_centered_f64(x: f64) -> f64 {
    const ROUND: f64 = 6_755_399_441_055_744.;
    let biased = x * std::f64::consts::LOG2_E + ROUND;
    let k = biased - ROUND;
    let r = (x - k * 0.693_147_180_369_123_8) - k * 1.908_214_929_270_587_7e-10;
    let u = r * r;
    let v = u * u;
    let lo = (1. + r) + u * (0.5 + r * (1. / 6.));
    let mid = (1. / 24. + r * (1. / 120.)) + u * (1. / 720. + r * (1. / 5040.));
    let hi = (1. / 40320. + r * (1. / 362880.)) + u * (1. / 3628800. + r * (1. / 39916800.));
    let end = 1. / 479001600. + r * (1. / 6227020800.);
    let scale = f64::from_bits((biased.to_bits() << 52).wrapping_add(1023 << 52));
    scale * ((lo + v * mid) + v * v * (hi + v * end))
}

pub(super) fn probabilities_f64(row: &[f64], out: &mut [f64], max: f64) {
    let (blocks, tail) = row.as_chunks::<4>();
    let (values, rest) = out.as_chunks_mut::<4>();
    for (x, y) in blocks.iter().zip(values) {
        let shifted = x.map(|v| v - max);
        // A subnormal result or nonfinite input needs the full exp path.
        *y = if shifted
            .iter()
            .fold(true, |ok, &v| ok & (-700.0..=0.0).contains(&v))
        {
            shifted.map(exp_centered_f64)
        } else {
            shifted.map(f64::exp)
        };
    }
    for (v, y) in tail.iter().zip(rest) {
        *y = (*v - max).exp();
    }
    let total: f64 = out.iter().sum();
    for y in out {
        *y /= total;
    }
}

// Shift by whole powers of two so the Taylor polynomial sees only
// [-ln(2)/2, ln(2)/2]. The split ln(2) keeps k * HI exact for |k| <= 116.
// Called only on bounded lanes; subnormals and infinities use the scalar path.
#[inline(always)]
fn exp_centered(x: f32) -> f32 {
    // At 1.5 * 2^23 the spacing is one, so addition rounds to an integer.
    let biased = x * std::f32::consts::LOG2_E + 12_582_912.;
    let k = biased - 12_582_912.;
    let r = (x - k * 0.693_359_4) + k * 0.000_212_194_44;
    let r2 = r * r;
    let p = (1. + r)
        + r2 * ((0.5 + r * (1. / 6.))
            + r2 * ((1. / 24. + r * (1. / 120.)) + r2 * (1. / 720. + r * (1. / 5040.))));
    let scale = f32::from_bits((biased.to_bits() << 23).wrapping_add(127 << 23));
    p * scale
}

#[inline]
fn exp_block(shifted: [f32; 8]) -> [f32; 8] {
    if shifted
        .iter()
        .fold(true, |ok, &v| ok & (-80.0..=0.0).contains(&v))
    {
        shifted.map(exp_centered)
    } else {
        shifted.map(f32::exp)
    }
}

fn row_f32(row: &[f32], output: &mut [f32], log: bool, probabilities: Option<&mut [f32]>) {
    let (blocks, tail) = row.as_chunks::<8>();
    let mut top = [f32::NEG_INFINITY; 8];
    for block in blocks {
        for i in 0..8 {
            top[i] = if block[i] > top[i] { block[i] } else { top[i] };
        }
    }
    let max = top
        .into_iter()
        .chain(tail.iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    let (out, rest) = output.as_chunks_mut::<8>();
    let mut sums = [0f64; 8];
    for (x, y) in blocks.iter().zip(out) {
        let shifted = x.map(|v| v - max);
        let exps = exp_block(shifted);
        if !log || probabilities.is_some() {
            *y = exps;
        }
        for i in 0..8 {
            sums[i] += f64::from(exps[i]);
        }
    }
    let mut total = sums.into_iter().sum::<f64>();
    for (&v, y) in tail.iter().zip(rest) {
        *y = (v - max).exp();
        total += f64::from(*y);
    }
    if log {
        let z = total.ln() as f32;
        // Save probabilities, not the log result. This reuses the forward
        // exponentials and removes a second range reduction from the VJP.
        if let Some(saved) = probabilities {
            let inv = total.recip() as f32;
            for (dst, &exp) in saved.iter_mut().zip(output.iter()) {
                *dst = exp * inv;
            }
        }
        for (y, &x) in output.iter_mut().zip(row) {
            *y = (x - max) - z;
        }
    } else {
        let inv = total.recip() as f32;
        for y in output {
            *y *= inv;
        }
    }
}

fn rows<T: Copy + Default + Send + Sync>(
    x: &[T],
    width: usize,
    apply: impl Fn(&[T], &mut [T]) + Sync,
) -> Vec<T> {
    let mut out = vec![T::default(); x.len()];
    row_groups(&mut out, 1, width, 1, 131_072, |start, chunk| {
        for (row, output) in x[start * width..]
            .chunks_exact(width)
            .zip(chunk.chunks_exact_mut(width))
        {
            apply(row, output);
        }
    });
    out
}

fn log_training(x: &[f32], width: usize) -> (Vec<f32>, Vec<f32>) {
    let mut output = vec![0.; x.len()];
    let mut saved = vec![0.; x.len()];
    let run = |x: &[f32], y: &mut [f32], p: &mut [f32]| {
        for ((row, out), prob) in x
            .chunks_exact(width)
            .zip(y.chunks_exact_mut(width))
            .zip(p.chunks_exact_mut(width))
        {
            row_f32(row, out, true, Some(prob));
        }
    };
    let workers = (x.len() / 131_072).min(32).min(x.len() / width);
    if workers < 2 || crate::cpu::num_threads() == 1 {
        run(x, &mut output, &mut saved);
    } else {
        let chunk = (x.len() / width).div_ceil(workers.min(crate::cpu::num_threads())) * width;
        std::thread::scope(|scope| {
            let mut parts = x
                .chunks(chunk)
                .zip(output.chunks_mut(chunk))
                .zip(saved.chunks_mut(chunk));
            let ((first, y), p) = parts.next().unwrap();
            for ((row, y), p) in parts {
                scope.spawn(move || run(row, y, p));
            }
            run(first, y, p);
        });
    }
    (output, saved)
}

fn backward_rows<T, G, U>(
    dx: &mut [U],
    saved: &[T],
    grad: &[G],
    width: usize,
    log: bool,
    cast: impl Fn(f64) -> U + Sync,
) where
    T: Copy + Into<f64> + Sync,
    G: Copy + Into<f64> + Sync,
    U: Send,
{
    row_groups(dx, 1, width, 1, 262_144, |start, chunk| {
        let offset = start * width;
        for ((row, g), out) in saved[offset..]
            .chunks_exact(width)
            .zip(grad[offset..].chunks_exact(width))
            .zip(chunk.chunks_exact_mut(width))
        {
            if log {
                let sum = if size_of::<T>() == size_of::<f32>() {
                    let (blocks, tail) = g.as_chunks::<4>();
                    let mut partial = [0.; 4];
                    for chunk in blocks {
                        for j in 0..4 {
                            partial[j] += chunk[j].into();
                        }
                    }
                    partial.into_iter().sum::<f64>()
                        + tail.iter().copied().map(Into::into).sum::<f64>()
                } else {
                    g.iter().copied().map(Into::into).sum()
                };
                for ((v, &u), &y) in out.iter_mut().zip(g).zip(row) {
                    let probability = if size_of::<T>() == size_of::<f32>() {
                        y.into()
                    } else {
                        y.into().exp()
                    };
                    *v = cast(u.into() - probability * sum);
                }
            } else {
                let sum = crate::cpu::row_dot(g, row);
                for ((v, &u), &y) in out.iter_mut().zip(g).zip(row) {
                    *v = cast((u.into() - sum) * y.into());
                }
            }
        }
    });
}

fn backward<T: Copy + Into<f64> + Sync>(
    saved: &[T],
    grad: &[f64],
    width: usize,
    log: bool,
) -> Vec<f64> {
    let mut dx = vec![0.; grad.len()];
    backward_rows(&mut dx, saved, grad, width, log, std::convert::identity);
    dx
}

impl Tensor {
    fn softmax_rows(&self, dim: usize, log: bool) -> Result<Self> {
        let track = is_grad_enabled() && self.requires_grad();
        if self.dtype() == DType::F32 {
            let (out, saved) = self.with_f32_data(|x| {
                if log && track {
                    return log_training(x, dim);
                }
                let out = rows(x, dim, |v, y| row_f32(v, y, log, None));
                let saved = if track { out.clone() } else { Vec::new() };
                (out, saved)
            });
            if !track {
                return Self::from_f32_values(out, self.shape());
            }
            let saved = std::rc::Rc::new(saved);
            let wide = saved.clone();
            Ok(Self::from_f32_values(out, self.shape())?
                .with_backward(vec![self.clone()], move |g| {
                    Ok(vec![backward(&wide, g, dim, log)])
                })
                .with_tensor_vjp(move |_, seed| {
                    let dx = Self::cpu_f32_destination(seed.shape(), |out| {
                        seed.with_f32_data(|g| {
                            backward_rows(out, &saved, g, dim, log, |v| v as f32);
                        })
                    })?;
                    Ok(vec![Some(dx)])
                }))
        } else {
            let out = self.with_f64_data(|x| rows(x, dim, |v, y| softmax_row(v, y, log, false)));
            if !track {
                return Self::new_with_dtype(out, self.shape(), self.dtype());
            }
            let saved = out.clone();
            Self::operation(out, self.shape(), vec![self.clone()], move |g| {
                Ok(vec![backward(&saved, g, dim, log)])
            })
        }
    }
    fn softmax_strided(&self, outer: usize, dim: usize, inner: usize, log: bool) -> Result<Self> {
        let mut out = vec![0.; self.numel()];
        self.with_f64_data(|data| {
            for o in 0..outer {
                for j in 0..inner {
                    let max = (0..dim)
                        .map(|d| data[(o * dim + d) * inner + j])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let z: f64 = (0..dim)
                        .map(|d| {
                            let i = (o * dim + d) * inner + j;
                            let centered = data[i] - max;
                            let exp = centered.exp();
                            out[i] = if log { centered } else { exp };
                            exp
                        })
                        .sum();
                    let normalizer = if log { z.ln() } else { z };
                    for d in 0..dim {
                        let i = (o * dim + d) * inner + j;
                        out[i] = if log {
                            out[i] - normalizer
                        } else {
                            out[i] / normalizer
                        };
                    }
                }
            }
        });
        if !is_grad_enabled() || !self.requires_grad() {
            return Self::new_with_dtype(out, self.shape(), self.dtype());
        }
        let saved = out.clone();
        Self::operation(out, self.shape(), vec![self.clone()], move |g| {
            let mut dx = vec![0.; saved.len()];
            for o in 0..outer {
                for j in 0..inner {
                    let s: f64 = (0..dim)
                        .map(|d| {
                            let i = (o * dim + d) * inner + j;
                            if log { g[i] } else { g[i] * saved[i] }
                        })
                        .sum();
                    for d in 0..dim {
                        let i = (o * dim + d) * inner + j;
                        dx[i] = if log {
                            g[i] - saved[i].exp() * s
                        } else {
                            saved[i] * (g[i] - s)
                        };
                    }
                }
            }
            Ok(vec![dx])
        })
    }

    pub(super) fn softmax_impl(&self, axis: usize, log: bool) -> Result<Self> {
        if !self.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "softmax requires floating dtype".into(),
            ));
        }
        if self.ndim() == 0 && axis == 0 {
            return self.reshape(&[1])?.softmax_impl(0, log)?.reshape(&[]);
        }
        let shape = self.shape_ref();
        let Some(&dim) = shape.get(axis) else {
            return Err(Error::InvalidShape("softmax axis out of range".into()));
        };
        // Do not multiply the remaining dimensions when any dimension is zero.
        let empty = self.numel() == 0;
        let inner = if empty {
            0
        } else {
            shape[axis + 1..].iter().product()
        };
        let out = if inner == 1 {
            self.softmax_rows(dim, log)?
        } else {
            let outer = if empty {
                0
            } else {
                shape[..axis].iter().product()
            };
            self.softmax_strided(outer, dim, inner, log)?
        };
        let input = self.clone();
        Ok(out.with_graph_backward(move |g| {
            if empty {
                return Ok(vec![g.mul(&input)?]);
            }
            let y = input.softmax(axis)?;
            let dx = if log {
                g.sub(&y.mul(&g.sum_axis(axis, true)?)?)?
            } else {
                let weighted = g.mul(&y)?;
                weighted.sub(&y.mul(&weighted.sum_axis(axis, true)?)?)?
            };
            Ok(vec![dx])
        }))
    }
}
