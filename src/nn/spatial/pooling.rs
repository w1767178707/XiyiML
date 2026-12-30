//! Per-axis pooling bounds shared across channels, batches and both VJPs.
//! A window needs no coordinate arrays or per-element autograd edges.
use super::{Error, PoolConfig, Result, Tensor};
use crate::nn::higher;
use std::rc::Rc;

#[derive(Clone, Copy)]
struct Axis {
    start: usize,
    end: usize,
    step: usize,
    padded: usize,
}
impl Axis {
    fn unit() -> Self {
        Self {
            start: 0,
            end: 1,
            step: 1,
            padded: 1,
        }
    }
    fn span(self) -> std::iter::StepBy<std::ops::Range<usize>> {
        (self.start..self.end).step_by(self.step)
    }
}

pub(super) struct Windows {
    dims: [usize; 3],
    axes: [Vec<Axis>; 3],
    divisor: Option<usize>,
}

impl Windows {
    pub(super) fn new(shape: &[usize], out: &[usize], cfg: Option<&PoolConfig>) -> Result<Self> {
        let d = shape.len() - 2;
        let mut dims = [1; 3];
        dims[3 - d..].copy_from_slice(&shape[2..]);
        let mut axes = std::array::from_fn(|_| Vec::new());
        for (a, axis) in axes.iter_mut().enumerate() {
            if a < 3 - d {
                axis.push(Axis::unit());
                continue;
            }
            let i = a + d - 3;
            let n = dims[a];
            let m = out[i + 2];
            axis.try_reserve_exact(m)
                .map_err(|_| Error::InvalidShape("pool axis size overflows".into()))?;
            if let Some(cfg) = cfg {
                let (pad, k, step) = (cfg.padding[i], cfg.kernel_size[i], cfg.dilation[i]);
                // Work in padded coordinates so that ceil mode excludes the
                // part of a trailing window beyond the requested padding.
                for j in 0..m {
                    let left = j as u128 * cfg.stride[i] as u128;
                    let count = |limit: u128| {
                        (limit.saturating_sub(left).div_ceil(step as u128)).min(k as u128) as usize
                    };
                    let first = count(pad as u128);
                    let last = count(n as u128 + pad as u128);
                    let start = if left < pad as u128 {
                        (step - (pad - left as usize) % step) % step
                    } else {
                        (left - pad as u128) as usize
                    };
                    let end = if last > first {
                        start + (last - first - 1) * step + 1
                    } else {
                        start
                    };
                    let padded = if cfg.count_include_pad {
                        count(n as u128 + 2 * pad as u128)
                    } else {
                        last - first
                    };
                    axis.push(Axis {
                        start,
                        end,
                        step,
                        padded,
                    });
                }
            } else {
                for j in 0..m {
                    let start = (j as u128 * n as u128 / m as u128) as usize;
                    let end = (((j + 1) as u128 * n as u128).div_ceil(m as u128)) as usize;
                    axis.push(Axis {
                        start,
                        end,
                        step: 1,
                        padded: end - start,
                    });
                }
            }
        }
        Ok(Self {
            dims,
            axes,
            divisor: cfg.and_then(|v| v.divisor_override),
        })
    }

    // Maximum ties prefer the first position. A NaN supersedes every
    // earlier winner, including earlier NaNs.
    fn winners<T: Copy + Into<f64>>(&self, x: &[T], count: usize) -> Vec<usize> {
        let [depth, h, w] = self.dims;
        let [zs, ys, xs] = &self.axes;
        let mut map = Vec::with_capacity(count);
        for base in (0..x.len()).step_by(depth * h * w) {
            for &z in zs {
                for &y in ys {
                    for &r in xs {
                        let mut best = usize::MAX;
                        let mut value = f64::NEG_INFINITY;
                        for plane in z.span() {
                            for row in y.span() {
                                let offset = base + (plane * h + row) * w;
                                for col in r.span() {
                                    let v = x[offset + col].into();
                                    if v > value || v.is_nan() || best == usize::MAX {
                                        best = offset + col;
                                        value = v;
                                    }
                                }
                            }
                        }
                        map.push(best);
                    }
                }
            }
        }
        map
    }

    pub(super) fn maximum(
        &self,
        input: &Tensor,
        shape: Vec<usize>,
        count: usize,
        indices: bool,
    ) -> Result<(Tensor, Vec<usize>)> {
        let map = input
            .with_contiguous_f32(|x| self.winners(x, count))
            .unwrap_or_else(|| input.with_f64_data(|x| self.winners(x, count)));
        let size = self.dims.iter().product::<usize>();
        let mut selected = if indices {
            map.iter().map(|i| i % size).collect()
        } else {
            Vec::new()
        };
        if !map.contains(&usize::MAX) {
            return Ok((input.take_map(map, shape)?, selected));
        }
        // A dilated stencil can skip every pixel. The returned offset
        // describes its first nonnegative coordinate, never a gather index.
        let mut out = vec![f64::NEG_INFINITY; count];
        let mut edges = vec![Vec::new(); count];
        input.with_f64_data(|x| -> Result<()> {
            for (i, pos) in map.into_iter().enumerate() {
                if pos != usize::MAX {
                    out[i] = x[pos];
                    edges[i].push((pos, 1.));
                } else if indices {
                    let mut flat = i;
                    let mut point = [0; 3];
                    for a in (0..3).rev() {
                        point[a] = self.axes[a][flat % self.axes[a].len()].start;
                        flat /= self.axes[a].len();
                    }
                    selected[i] = self
                        .dims
                        .iter()
                        .zip(point)
                        .try_fold(0usize, |v, (&n, j)| v.checked_mul(n)?.checked_add(j))
                        .ok_or_else(|| {
                            Error::InvalidShape("dilated pool index overflows".into())
                        })?;
                }
            }
            Ok(())
        })?;
        Ok((
            higher::linear_operation(input, out, shape, edges)?,
            selected,
        ))
    }

    #[inline]
    fn windows(&self, size: usize, mut visit: impl FnMut(usize, usize, Axis, Axis, Axis, f64)) {
        let [depth, h, w] = self.dims;
        let [zs, ys, xs] = &self.axes;
        let mut i = 0;
        for base in (0..size).step_by(depth * h * w) {
            for &z in zs {
                for &y in ys {
                    for &r in xs {
                        let divisor = self.divisor.unwrap_or(z.padded * y.padded * r.padded);
                        visit(i, base, z, y, r, divisor as f64);
                        i += 1;
                    }
                }
            }
        }
    }

    #[inline]
    fn rows(
        &self,
        base: usize,
        z: Axis,
        y: Axis,
        r: Axis,
        mut visit: impl FnMut(std::ops::Range<usize>),
    ) {
        let [_, h, w] = self.dims;
        for plane in z.start..z.end {
            for row in y.start..y.end {
                let offset = base + (plane * h + row) * w;
                visit(offset + r.start..offset + r.end);
            }
        }
    }

    fn means<T: Copy + Into<f64>>(&self, x: &[T], count: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(count);
        self.windows(x.len(), |_, base, z, y, r, divisor| {
            let mut sum = 0.;
            self.rows(base, z, y, r, |range| {
                for &value in &x[range] {
                    sum += value.into();
                }
            });
            out.push(sum / divisor);
        });
        out
    }

    pub(super) fn average(self, input: &Tensor, shape: Vec<usize>, count: usize) -> Result<Tensor> {
        let size = input.numel();
        let values = input
            .with_contiguous_f32(|x| self.means(x, count))
            .unwrap_or_else(|| input.with_f64_data(|x| self.means(x, count)));
        if !crate::is_grad_enabled() || !input.requires_grad() {
            return Tensor::new_with_dtype(values, shape, input.dtype());
        }
        let saved = Rc::new(self);
        let plan = saved.clone();
        let original = input.shape();
        Tensor::operation_with_graph(
            values,
            shape,
            vec![input.clone()],
            move |g| {
                let mut dx = vec![0.; size];
                plan.windows(size, |i, base, z, y, r, divisor| {
                    let value = g[i] * (1. / divisor);
                    plan.rows(base, z, y, r, |range| {
                        for dst in &mut dx[range] {
                            *dst += value;
                        }
                    });
                });
                Ok(vec![dx])
            },
            move |g| {
                // Materialize edges only for a differentiable adjoint.
                let mut edges = vec![Vec::new(); count];
                saved.windows(size, |i, base, z, y, r, divisor| {
                    saved.rows(base, z, y, r, |range| {
                        edges[i].extend(range.map(|j| (j, 1. / divisor)));
                    });
                });
                Ok(vec![higher::linear_adjoint(g, &edges, &original)?])
            },
        )
    }
}

/// The reference graph rounds at each power, reduction, and rescaling.
/// Keep those same rounding points in the direct F32 implementation.
pub(in crate::nn) fn lp(
    input: &Tensor,
    shape: Vec<usize>,
    config: &PoolConfig,
    p: f64,
    replay: impl Fn(&Tensor) -> Result<Tensor> + 'static,
) -> Result<Tensor> {
    let windows = Windows::new(input.shape_ref(), &shape, Some(config))?;
    let kernel = super::checked_elements(&config.kernel_size)? as f64;
    let count = shape.iter().product();
    let narrow = input.dtype() == crate::DType::F32;
    let round = move |v: f64| if narrow { f64::from(v as f32) } else { v };
    let track = crate::is_grad_enabled() && input.requires_grad();
    let mut slopes = Vec::with_capacity(if track { count } else { 0 });
    let mut values = Vec::with_capacity(count);
    let mut apply = |x: &[f64]| {
        windows.windows(x.len(), |_, base, z, y, r, n| {
            let factor = round(kernel / n);
            let mut sum = 0.;
            windows.rows(base, z, y, r, |range| {
                for &v in &x[range] {
                    sum += round(if p == 2. { v * v } else { v.powf(p) });
                }
            });
            let sum = round(round(sum) * factor);
            let value = if sum == 0. {
                0.
            } else if p == 2. {
                sum.sqrt()
            } else {
                sum.powf(1. / p)
            };
            values.push(value);
            if track {
                let slope = if sum == 0. {
                    0.
                } else if p == 2. {
                    factor / value
                } else {
                    factor * sum.powf(1. / p - 1.)
                };
                slopes.push(slope);
            }
        });
    };
    input.with_f64_data(&mut apply);
    // With an infinite sum the chain rule can include 0 * infinity. A
    // zero-slope shortcut would silently turn the resulting NaN into zero.
    if track && values.iter().any(|v| !v.is_finite()) {
        return replay(input);
    }
    let out = Tensor::new_with_dtype(values, shape, input.dtype())?;
    if !track {
        return Ok(out);
    }
    let x = input.clone();
    let parents = vec![input.clone()];
    Ok(out.with_optional_vjp(
        parents.clone(),
        move |g| {
            Ok(vec![Some(x.with_f64_data(|src| {
                let mut grad = vec![0.; src.len()];
                windows.windows(src.len(), |i, base, z, y, r, _| {
                    if slopes[i] == 0. {
                        return;
                    }
                    let scale = g[i] * slopes[i];
                    windows.rows(base, z, y, r, |range| {
                        for index in range {
                            let v = src[index];
                            grad[index] += scale * if p == 2. { v } else { v.powf(p - 1.) };
                        }
                    });
                });
                grad
            }))])
        },
        move |g| higher::replay_vjp(&parents, g, |xs| replay(&xs[0])),
    ))
}
