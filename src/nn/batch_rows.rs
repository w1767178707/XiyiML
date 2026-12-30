//! Training BatchNorm on [N, C]. Traverse contiguous rows for both channel
//! reductions, keeping one normalized buffer for the first-order VJP.
use super::{BatchNorm1d, ChannelState};
use crate::{DType, Result, Tensor};

fn channel_means(x: &[f64], width: usize, map: impl Fn(f64) -> f64 + Copy) -> Vec<f64> {
    let mut sums = vec![0.; width];
    let rows = x.chunks_exact(width);
    for row in rows.clone() {
        for (sum, &v) in sums.iter_mut().zip(row) {
            *sum += map(v);
        }
    }
    for (j, sum) in sums.iter_mut().enumerate() {
        *sum = if sum.is_finite() {
            *sum / rows.len() as f64
        } else {
            crate::tensor::mean_values(rows.clone().map(|r| map(r[j])), rows.len())
        };
    }
    sums
}

fn graph(x: &Tensor, weight: Option<&Tensor>, eps: f64, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
    // Match the numeric kernel's wide statistics even for F32 input. Rounding
    // a large mean before centering can otherwise change the entire VJP.
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F64)?;
    let g = g.to_dtype(DType::F64)?;
    let centered = x.sub(&x.mean_axis(0, true)?)?;
    let std = centered
        .square()?
        .mean_axis(0, true)?
        .add_scalar(eps)?
        .sqrt()?;
    let z = centered.div(&std)?;
    let projection = g.mul(&z)?;
    let dx = g
        .sub(&g.mean_axis(0, true)?)?
        .sub(&z.mul(&projection.mean_axis(0, true)?)?)?
        .div(&std)?;
    if let Some(w) = weight {
        Ok(vec![
            Some(dx.mul(&w.to_dtype(DType::F64)?)?.to_dtype(dtype)?),
            Some(projection.sum_axis(0, false)?.to_dtype(dtype)?),
            Some(g.sum_axis(0, false)?.to_dtype(dtype)?),
        ])
    } else {
        Ok(vec![Some(dx.to_dtype(dtype)?)])
    }
}

fn backward(
    z: &[f64],
    scale: &[f64],
    required: [bool; 3],
    affine: bool,
    g: &[f64],
) -> Vec<Option<Vec<f64>>> {
    let width = scale.len();
    let mut dw = vec![0.; width];
    let mut db = vec![0.; width];
    for (row, grad) in z.chunks_exact(width).zip(g.chunks_exact(width)) {
        for j in 0..width {
            dw[j] += grad[j] * row[j];
            db[j] += grad[j];
        }
    }
    let dx = required[0].then(|| {
        let inv_n = 1. / (g.len() / width) as f64;
        let mut dx = Vec::with_capacity(g.len());
        for (row, grad) in z.chunks_exact(width).zip(g.chunks_exact(width)) {
            dx.extend((0..width).map(|j| (grad[j] - (db[j] + row[j] * dw[j]) * inv_n) * scale[j]));
        }
        dx
    });
    let mut result = vec![dx];
    if affine {
        result.push(required[1].then_some(dw));
        result.push(required[2].then_some(db));
    }
    result
}

fn output_values<T>(
    z: &[f64],
    params: Option<&(Vec<f64>, Vec<f64>)>,
    cast: impl Fn(f64) -> T,
) -> Vec<T> {
    if let Some((w, b)) = params {
        let mut out = Vec::with_capacity(z.len());
        for row in z.chunks_exact(w.len()) {
            out.extend((0..w.len()).map(|j| cast(row[j] * w[j] + b[j])));
        }
        out
    } else {
        z.iter().copied().map(cast).collect()
    }
}

pub(super) fn apply(
    x: &Tensor,
    layer: &BatchNorm1d,
    state: ChannelState<'_>,
) -> Result<(Tensor, Vec<f64>, Vec<f64>)> {
    let width = layer.features;
    let eps = layer.eps;
    let affine = layer.affine;
    let mut z = x.data();
    let mean = channel_means(&z, width, |v| v);
    for row in z.chunks_exact_mut(width) {
        for (v, m) in row.iter_mut().zip(&mean) {
            *v -= m;
        }
    }
    let var = channel_means(&z, width, |v| v * v);
    let mut scale: Vec<_> = var.iter().map(|v| (v + eps).sqrt().recip()).collect();
    for row in z.chunks_exact_mut(width) {
        for (v, inv) in row.iter_mut().zip(&scale) {
            *v *= inv;
        }
    }
    let params = affine.then(|| (state.weight.data(), state.bias.data()));
    let output = if x.dtype() == DType::F32 {
        Tensor::from_f32_values(output_values(&z, params.as_ref(), |v| v as f32), x.shape())?
    } else {
        Tensor::new(output_values(&z, params.as_ref(), |v| v), x.shape())?
    };
    let required = [
        x.requires_grad(),
        affine && state.weight.requires_grad(),
        affine && state.bias.requires_grad(),
    ];
    if !crate::is_grad_enabled() || !required.contains(&true) {
        return Ok((output, mean, var));
    }
    let mut parents = vec![x.clone()];
    let weight = affine.then(|| state.weight.clone());
    if let Some((w, _)) = params {
        for (v, gamma) in scale.iter_mut().zip(w) {
            *v *= gamma;
        }
        parents.extend([state.weight.clone(), state.bias.clone()]);
    }
    let x = x.clone();
    let output = output.with_optional_vjp(
        parents,
        move |g| Ok(backward(&z, &scale, required, affine, g)),
        move |g| graph(&x, weight.as_ref(), eps, g),
    );
    Ok((output, mean, var))
}
