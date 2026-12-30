//! Fused row distances. Keep only one value per pair, even in training.
use crate::{
    DType, Error, Result, Tensor,
    nn::higher::replay_vjp,
    tensor::{broadcast_map, broadcast_shape, elements},
};

pub(super) fn supported(x: &Tensor, p: f64) -> bool {
    matches!(x.dtype(), DType::F32 | DType::F64)
        && x.shape_ref()[x.ndim() - 1] != 0
        && matches!(p, 0.0 | 1.0 | 2.0 | f64::INFINITY)
}

#[derive(Clone, Copy)]
struct Metric {
    p: f64,
    narrow: bool,
}

impl Metric {
    fn new(x: &Tensor, p: f64) -> Self {
        Self {
            p,
            narrow: x.dtype() == DType::F32,
        }
    }

    #[inline]
    fn delta(self, x: f64, y: f64) -> f64 {
        if self.narrow {
            f64::from((x - y) as f32)
        } else {
            x - y
        }
    }

    fn distance(self, x: &[f64], y: &[f64]) -> Result<f64> {
        // Unroll the reduction so LLVM can vectorize without fast-math.
        if self.p == 2.0 {
            let mut sums = [0.; 4];
            let (a, tail) = x.as_chunks::<4>();
            let (b, rest) = y.as_chunks::<4>();
            for (a, b) in a.iter().zip(b) {
                for k in 0..4 {
                    let t = self.delta(a[k], b[k]);
                    sums[k] += t * t;
                }
            }
            let mut sum = sums.into_iter().sum::<f64>();
            for (&u, &v) in tail.iter().zip(rest) {
                let t = self.delta(u, v);
                sum += t * t;
            }
            if sum.is_normal() || (sum == 0. && (self.narrow || x == y)) {
                return Ok(sum.sqrt());
            }
            // Avoid squaring extreme values in the original scale.
            let max = self.maximum(x, y)?;
            return Ok(max
                * x.iter()
                    .zip(y)
                    .map(|(&u, &v)| (self.delta(u, v) / max).powi(2))
                    .sum::<f64>()
                    .sqrt());
        }
        if self.p == f64::INFINITY {
            return self.maximum(x, y);
        }
        let mut sum = 0.;
        for (&u, &v) in x.iter().zip(y) {
            let d = self.delta(u, v);
            if !d.is_finite() {
                return Err(nonfinite());
            }
            sum += if self.p == 0. {
                f64::from(d != 0.)
            } else {
                d.abs()
            };
        }
        Ok(sum)
    }

    fn maximum(self, x: &[f64], y: &[f64]) -> Result<f64> {
        let mut max = 0.0_f64;
        for (&a, &b) in x.iter().zip(y) {
            let d = self.delta(a, b);
            if !d.is_finite() {
                return Err(nonfinite());
            }
            max = max.max(d.abs());
        }
        Ok(max)
    }

    #[inline]
    fn backward(
        self,
        x: &[f64],
        y: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        distance: f64,
        seed: f64,
    ) {
        if distance == 0. || self.p == 0. {
            return;
        }
        let entries = x.iter().zip(y).zip(dx).zip(dy);
        if self.p == 2. {
            let factor = seed / distance;
            if factor.is_normal() {
                for (((&a, &b), u), v) in entries {
                    let g = self.delta(a, b) * factor;
                    *u += g;
                    *v -= g;
                }
            } else {
                for (((&a, &b), u), v) in entries {
                    let g = self.delta(a, b) / distance * seed;
                    *u += g;
                    *v -= g;
                }
            }
        } else {
            for (((&a, &b), u), v) in entries {
                let t = self.delta(a, b);
                if t != 0. && (self.p == 1. || t.abs() == distance) {
                    let g = t.signum() * seed;
                    *u += g;
                    *v -= g;
                }
            }
        }
    }
}

fn nonfinite() -> Error {
    Error::InvalidArgument("distance requires finite differences".into())
}

pub(super) fn pdist(input: &Tensor, count: usize, p: f64) -> Result<Tensor> {
    let metric = Metric::new(input, p);
    let width = input.shape_ref()[1];
    let values = input.with_f64_data(|x| -> Result<_> {
        let mut out = Vec::with_capacity(count);
        for (i, row) in x.chunks_exact(width).enumerate() {
            for other in x[(i + 1) * width..].chunks_exact(width) {
                out.push(metric.distance(row, other)?);
            }
        }
        Ok(out)
    })?;
    if !crate::is_grad_enabled() || !input.requires_grad() {
        return Tensor::new_with_dtype(values, vec![count], input.dtype());
    }
    let parents = vec![input.clone()];
    let x = input.clone();
    let output = Tensor::new_with_dtype(values.clone(), vec![count], input.dtype())?;
    Ok(output.with_optional_vjp(
        parents.clone(),
        move |seed| {
            let mut dx = vec![0.; x.numel()];
            let mut k = 0;
            x.with_f64_data(|x| {
                for (i, row) in x.chunks_exact(width).enumerate() {
                    let end = (i + 1) * width;
                    let (left, right) = dx.split_at_mut(end);
                    let grad = &mut left[i * width..];
                    for (other, dother) in x[end..]
                        .chunks_exact(width)
                        .zip(right.chunks_exact_mut(width))
                    {
                        metric.backward(row, other, grad, dother, values[k], seed[k]);
                        k += 1;
                    }
                }
            });
            Ok(vec![Some(dx)])
        },
        move |g| replay_vjp(&parents, g, |xs| super::pdist_graph(&xs[0], count, p)),
    ))
}

pub(super) fn cdist(x: &Tensor, y: &Tensor, p: f64) -> Result<Tensor> {
    let metric = Metric::new(x, p);
    let (xb, xm) = x.shape_ref().split_at(x.ndim() - 2);
    let (yb, ym) = y.shape_ref().split_at(y.ndim() - 2);
    let (m, n, w) = (xm[0], ym[0], xm[1]);
    let mut shape = broadcast_shape(xb, yb)?;
    shape.extend([m, n]);
    let count = elements(&shape)?;
    if count == 0 {
        return super::cdist_graph(x, y, p);
    }
    let batch = &shape[..shape.len() - 2];
    let bx = broadcast_map(batch, xb);
    let by = broadcast_map(batch, yb);
    let values = x.with_f64_data(|a| {
        y.with_f64_data(|b| -> Result<_> {
            let mut out = Vec::with_capacity(count);
            for (&i, &j) in bx.iter().zip(&by) {
                for u in a[i * m * w..(i + 1) * m * w].chunks_exact(w) {
                    for v in b[j * n * w..(j + 1) * n * w].chunks_exact(w) {
                        out.push(metric.distance(u, v)?);
                    }
                }
            }
            Ok(out)
        })
    })?;
    if !crate::is_grad_enabled() || !(x.requires_grad() || y.requires_grad()) {
        return Tensor::new_with_dtype(values, shape, x.dtype());
    }
    let parents = vec![x.clone(), y.clone()];
    let output = Tensor::new_with_dtype(values.clone(), shape, x.dtype())?;
    let (x, y) = (x.clone(), y.clone());
    Ok(output.with_optional_vjp(
        parents.clone(),
        move |seed| {
            let mut dx = vec![0.; x.numel()];
            let mut dy = vec![0.; y.numel()];
            let mut k = 0;
            x.with_f64_data(|a| {
                y.with_f64_data(|b| {
                    for (&i, &j) in bx.iter().zip(&by) {
                        let xr = i * m * w..(i + 1) * m * w;
                        let yr = j * n * w..(j + 1) * n * w;
                        for (u, du) in a[xr.clone()]
                            .chunks_exact(w)
                            .zip(dx[xr].chunks_exact_mut(w))
                        {
                            for (v, dv) in b[yr.clone()]
                                .chunks_exact(w)
                                .zip(dy[yr.clone()].chunks_exact_mut(w))
                            {
                                metric.backward(u, v, du, dv, values[k], seed[k]);
                                k += 1;
                            }
                        }
                    }
                })
            });
            Ok(vec![Some(dx), Some(dy)])
        },
        move |g| replay_vjp(&parents, g, |xs| super::cdist_graph(&xs[0], &xs[1], p)),
    ))
}
