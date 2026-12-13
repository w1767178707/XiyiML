use super::{RnnKind, SpikingRnn, invalid};
use crate::{DType, Result, Tensor, func, is_grad_enabled};

pub(super) fn step(
    net: &SpikingRnn,
    x: &Tensor,
    u: &Tensor,
    h: &Tensor,
    c: Option<&Tensor>,
) -> Result<(Tensor, Option<Tensor>)> {
    let (kind, config, width) = (net.kind, net.config, net.hidden);
    let gates = match kind {
        RnnKind::Vanilla => 1,
        RnnKind::Gru => 3,
        RnnKind::Lstm => 4,
    };
    if x.numel() != h.numel() * gates || u.numel() != x.numel() {
        return Err(invalid());
    }
    if !matches!(x.dtype(), DType::F32 | DType::F64)
        || x.dtype() != u.dtype()
        || h.dtype() != x.dtype()
    {
        if x.data()
            .iter()
            .chain(u.data().iter())
            .any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        return SpikingRnn::graph_step(kind, config, width, x, u, h, c);
    }
    let lstm = kind == RnnKind::Lstm;
    if kind == RnnKind::Vanilla {
        let mut v = x.data();
        let dtype = x.dtype();
        for (a, b) in v.iter_mut().zip(u.data()) {
            *a = super::super::storage_scalar(*a + b, dtype);
            if !a.is_finite() {
                return Err(invalid());
            }
        }
        if !is_grad_enabled() || !(x.requires_grad() || u.requires_grad()) {
            for t in &mut v {
                *t = f64::from(*t >= 0.)
            }
            return Ok((Tensor::new_with_dtype(v, x.shape(), dtype)?, None));
        }
        let (left, right) = (x.clone(), u.clone());
        let y = Tensor::operation_with_graph(
            v.iter().map(|&v| f64::from(v >= 0.)).collect(),
            x.shape(),
            vec![x.clone(), u.clone()],
            move |g| {
                let dx = g
                    .iter()
                    .zip(&v)
                    .map(|(g, v)| g * config.gates.slope(*v))
                    .collect::<Vec<_>>();
                Ok(vec![dx.clone(), dx])
            },
            move |g| {
                let dx = g.mul(&config.gates.derivative(&left.add(&right)?)?)?;
                Ok(vec![dx.clone(), dx])
            },
        )?;
        return Ok((y, None));
    }
    let prev = if lstm { c.ok_or_else(invalid)? } else { h };
    let shape = prev.shape();
    let n = prev.numel();
    let dtype = x.dtype();
    let gate = config.gates;
    let candidate = config.candidate.unwrap_or(gate);
    let tracked =
        is_grad_enabled() && (x.requires_grad() || u.requires_grad() || prev.requires_grad());
    let (mut a, r, p) = (x.data(), u.data(), prev.data());
    let mut out = vec![0.; n * if lstm { 2 } else { 1 }];
    let round = move |v: f64| {
        if dtype == DType::F32 {
            f64::from(v as f32)
        } else {
            v
        }
    };
    let fire = |v: f64| f64::from(v >= 0.);
    let stride = if lstm { 4 * width } else { 3 * width };
    for (batch, (a, r)) in a
        .chunks_exact_mut(stride)
        .zip(r.chunks_exact(stride))
        .enumerate()
    {
        for i in 0..width {
            let j = batch * width + i;
            a[i] = round(a[i] + r[i]);
            a[i + width] = round(a[i + width] + r[i + width]);
            let (first, second) = (fire(a[i]), fire(a[i + width]));
            let k = i + 2 * width;
            if lstm {
                a[k] = round(a[k] + r[k]);
                a[k + width] = round(a[k + width] + r[k + width]);
                let cell = round(p[j] * second + first * fire(a[k]));
                if !cell.is_finite() {
                    return Err(invalid());
                }
                out[n + j] = cell.min(1.);
                out[j] = out[n + j] * fire(a[k + width]);
            } else {
                a[k] = round(a[k] + first * r[k]);
                out[j] = (1. - second) * fire(a[k]) + second * p[j];
            }
        }
    }
    if a.iter().any(|z| !z.is_finite()) {
        return Err(invalid());
    }
    if !tracked {
        let cell = if lstm {
            Some(Tensor::new_with_dtype(
                out.split_off(n),
                shape.clone(),
                dtype,
            )?)
        } else {
            None
        };
        return Ok((Tensor::new_with_dtype(out, shape, dtype)?, cell));
    }
    let inputs = vec![x.clone(), u.clone(), prev.clone()];
    let dims = if lstm {
        vec![2, shape[0], width]
    } else {
        shape
    };
    let packed = Tensor::operation_with_graph(
        out,
        dims,
        inputs.clone(),
        move |g| {
            let mut dx = vec![0.; a.len()];
            let mut du = vec![0.; a.len()];
            let mut dp = vec![0.; n];
            for b in 0..n / width {
                for i in 0..width {
                    let j = b * width + i;
                    let start = b * stride + i;
                    let [i, f, k, o] = [start, start + width, start + 2 * width, start + 3 * width];
                    let (first, second, third) = (fire(a[i]), fire(a[f]), fire(a[k]));
                    if lstm {
                        let dc = g[j] * fire(a[o]) + g[n + j];
                        let cell = round(p[j] * second + first * third).min(1.);
                        dx[o] = g[j] * cell * gate.slope(a[o]);
                        dx[k] = dc * first * candidate.slope(a[k]);
                        dx[i] = dc * third * gate.slope(a[i]);
                        dx[f] = dc * p[j] * gate.slope(a[f]);
                        dp[j] = dc * second;
                        du[o] = dx[o];
                        du[k] = dx[k];
                    } else {
                        dx[k] = g[j] * (1. - second) * candidate.slope(a[k]);
                        dx[i] = dx[k] * r[k] * gate.slope(a[i]);
                        dx[f] = (g[j] * p[j] - g[j] * third) * gate.slope(a[f]);
                        du[k] = dx[k] * first;
                        dp[j] = g[j] * second;
                    }
                    du[i] = dx[i];
                    du[f] = dx[f];
                }
            }
            Ok(vec![dx, du, dp])
        },
        move |g| {
            let (_, back) = func::vjp(
                |z| {
                    let (y, cell) = SpikingRnn::graph_step(
                        kind,
                        config,
                        width,
                        &z[0],
                        &z[1],
                        &z[2],
                        lstm.then_some(&z[2]),
                    )?;
                    Ok(vec![if let Some(cell) = cell {
                        Tensor::stack(&[y, cell], 0)?
                    } else {
                        y
                    }])
                },
                &inputs,
            )?;
            back.apply(std::slice::from_ref(g), true)
        },
    )?;
    if lstm {
        Ok((packed.select(0, 0)?, Some(packed.select(0, 1)?)))
    } else {
        Ok((packed, None))
    }
}
