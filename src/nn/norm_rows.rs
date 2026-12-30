//! Shared contiguous-row kernels for trailing dimensions in LayerNorm and RMSNorm.
use super::{checked_elements, norm_state};
use crate::{DType, Error, Result, Tensor};

struct Rows {
    width: usize,
    eps: f64,
    centered: bool,
}

struct Saved {
    normalized: Vec<f64>,
    inv_std: Vec<f64>,
}

// Four independent sums allow vectorization without reassociating a scalar sum.
#[inline]
fn sum<T: Copy>(x: &[T], term: impl Fn(T) -> f64) -> f64 {
    let (blocks, tail) = x.as_chunks::<4>();
    let mut lanes = [0.; 4];
    for block in blocks {
        for i in 0..4 {
            lanes[i] += term(block[i]);
        }
    }
    lanes.into_iter().sum::<f64>() + tail.iter().copied().map(term).sum::<f64>()
}

impl Rows {
    fn forward<T: Copy + Default + Into<f64>>(
        &self,
        x: &[T],
        weight: Option<&[f64]>,
        bias: Option<&[f64]>,
        mut saved: Option<&mut Saved>,
        cast: impl Fn(f64) -> T,
    ) -> Vec<T> {
        let mut output = vec![T::default(); x.len()];
        let n = self.width as f64;
        for (row, out) in x
            .chunks_exact(self.width)
            .zip(output.chunks_exact_mut(self.width))
        {
            let mean = if self.centered {
                let total = sum(row, Into::into);
                if total.is_finite() {
                    total / n
                } else {
                    sum(row, |x| x.into() / n)
                }
            } else {
                0.
            };
            let variance = sum(row, |x| (x.into() - mean).powi(2)) / n;
            let inv = (variance + self.eps).sqrt().recip();
            let normalize = |x: T| (x.into() - mean) * inv;
            if let Some(state) = &mut saved {
                state.inv_std.push(inv);
                state.normalized.extend(row.iter().copied().map(normalize));
            }
            match (weight, bias) {
                (Some(w), Some(b)) => {
                    for (((y, &x), &w), &b) in out.iter_mut().zip(row).zip(w).zip(b) {
                        *y = cast(normalize(x) * w + b);
                    }
                }
                (Some(w), None) => {
                    for ((y, &x), &w) in out.iter_mut().zip(row).zip(w) {
                        *y = cast(normalize(x) * w);
                    }
                }
                (None, Some(b)) => {
                    for ((y, &x), &b) in out.iter_mut().zip(row).zip(b) {
                        *y = cast(normalize(x) + b);
                    }
                }
                (None, None) => {
                    for (y, &x) in out.iter_mut().zip(row) {
                        *y = cast(normalize(x));
                    }
                }
            }
        }
        output
    }

    // Use the original tensors in the graph rule so second derivatives include
    // the dependence of mean, variance and affine parameters on the inputs.
    fn graph(
        &self,
        x: &Tensor,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        g: &Tensor,
    ) -> Result<Vec<Option<Tensor>>> {
        let rows = [x.numel() / self.width, self.width];
        let input = x.reshape(&rows)?;
        let g = g.reshape(&rows)?;
        let centered = if self.centered {
            input.sub(&input.mean_axis(1, true)?)?
        } else {
            input
        };
        let std = centered
            .square()?
            .mean_axis(1, true)?
            .add_scalar(self.eps)?
            .sqrt()?;
        let y = centered.div(&std)?;
        let dy = match weight {
            Some(w) => g.mul(&w.reshape(&[self.width])?)?,
            None => g.clone(),
        };
        let proj = dy.mul(&y)?.mean_axis(1, true)?;
        let mut dx = dy.sub(&y.mul(&proj)?)?;
        if self.centered {
            dx = dx.sub(&dy.mean_axis(1, true)?)?;
        }
        let mut result = vec![Some(dx.div(&std)?.reshape(x.shape_ref())?)];
        if let Some(w) = weight {
            result.push(Some(g.mul(&y)?.sum_axis(0, false)?.reshape(w.shape_ref())?));
        }
        if let Some(b) = bias {
            result.push(Some(g.sum_axis(0, false)?.reshape(b.shape_ref())?));
        }
        Ok(result)
    }
}

impl Saved {
    fn backward(
        &self,
        rows: &Rows,
        weight: Option<&[f64]>,
        required: [bool; 3],
        bias: bool,
        g: &[f64],
    ) -> Vec<Option<Vec<f64>>> {
        let width = rows.width;
        let mut dx = required[0].then(|| vec![0.; g.len()]);
        let mut dw = required[1].then(|| vec![0.; width]);
        let mut db = required[2].then(|| vec![0.; width]);
        for (i, ((grad, y), &inv)) in g
            .chunks_exact(width)
            .zip(self.normalized.chunks_exact(width))
            .zip(&self.inv_std)
            .enumerate()
        {
            if let Some(dw) = &mut dw {
                for ((dst, &dy), &z) in dw.iter_mut().zip(grad).zip(y) {
                    *dst += dy * z;
                }
            }
            if let Some(db) = &mut db {
                for (a, &b) in db.iter_mut().zip(grad) {
                    *a += b;
                }
            }
            let Some(values) = dx.as_mut() else {
                continue;
            };
            let out = &mut values[i * width..(i + 1) * width];
            if let Some(w) = weight {
                for ((v, &dy), &scale) in out.iter_mut().zip(grad).zip(w) {
                    *v = dy * scale;
                }
            } else {
                out.copy_from_slice(grad)
            }
            let mean = if rows.centered {
                sum(out, |x| x) / width as f64
            } else {
                0.
            };
            let projection = crate::cpu::row_dot(out, y) / width as f64;
            for (v, &z) in out.iter_mut().zip(y) {
                *v = (*v - mean - z * projection) * inv;
            }
        }
        let mut result = vec![dx];
        if weight.is_some() {
            result.push(dw);
        }
        if bias {
            result.push(db);
        }
        result
    }
}

pub(super) fn apply(
    input: &Tensor,
    shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: Option<f64>,
    centered: bool,
) -> Result<Tensor> {
    if shape.is_empty() || shape.contains(&0) || !input.shape_ref().ends_with(shape) {
        return Err(Error::InvalidShape(
            "normalized shape must be nonempty, positive and match the input trailing axes".into(),
        ));
    }
    let work = norm_state(input, shape, &[weight, bias], eps.unwrap_or(0.))?;
    let rows = Rows {
        width: checked_elements(shape)?,
        eps: eps.unwrap_or_else(|| work.epsilon().expect("floating normalization dtype")),
        centered,
    };
    let x = input.to_dtype(work)?;
    let w = weight.map(|t| t.to_dtype(work)).transpose()?;
    let b = bias.map(|t| t.to_dtype(work)).transpose()?;
    let scale = w.as_ref().map(Tensor::data);
    let shift = b.as_ref().map(Tensor::data);
    let track = crate::is_grad_enabled()
        && (x.requires_grad() || w.iter().chain(&b).any(Tensor::requires_grad));
    let mut saved = track.then(|| Saved {
        normalized: Vec::with_capacity(x.numel()),
        inv_std: Vec::with_capacity(x.numel() / rows.width),
    });
    let output = if work == DType::F32 {
        let data = x.with_f32_data(|v| {
            rows.forward(v, scale.as_deref(), shift.as_deref(), saved.as_mut(), |a| {
                a as f32
            })
        });
        Tensor::from_f32_values(data, x.shape())?
    } else {
        let data = x.with_f64_data(|v| {
            rows.forward(v, scale.as_deref(), shift.as_deref(), saved.as_mut(), |a| a)
        });
        Tensor::new(data, x.shape())?
    };
    let Some(saved) = saved else {
        return output.to_dtype(input.dtype());
    };
    let mut parents = vec![x.clone()];
    parents.extend(w.iter().chain(&b).cloned());
    let required = [
        x.requires_grad(),
        w.as_ref().is_some_and(Tensor::requires_grad),
        b.as_ref().is_some_and(Tensor::requires_grad),
    ];
    let has_bias = b.is_some();
    let numeric_rows = Rows { ..rows };
    output
        .with_optional_vjp(
            parents,
            move |g| Ok(saved.backward(&numeric_rows, scale.as_deref(), required, has_bias, g)),
            move |g| rows.graph(&x, w.as_ref(), b.as_ref(), g),
        )
        .to_dtype(input.dtype())
}
