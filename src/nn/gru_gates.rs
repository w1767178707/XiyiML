//! Pointwise GRU update after the two affine projections.
use crate::{DType, Result, Tensor, is_grad_enabled, tensor::gate_block};

fn gates(
    x: &Tensor,
    h: &Tensor,
    axis: usize,
    d: usize,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let r = x
        .narrow(axis, 0, d)?
        .add(&h.narrow(axis, 0, d)?)?
        .sigmoid()?;
    let z = x
        .narrow(axis, d, d)?
        .add(&h.narrow(axis, d, d)?)?
        .sigmoid()?;
    let hn = h.narrow(axis, 2 * d, d)?;
    let n = x.narrow(axis, 2 * d, d)?.add(&r.mul(&hn)?)?.tanh()?;
    Ok((r, z, n, hn))
}

struct SavedGate {
    reset: f64,
    update: f64,
    next: f64,
    keep_next: f64,
    hidden_next: f64,
    previous: f64,
    reset_slope: f64,
    update_slope: f64,
    next_slope: f64,
}

fn forward<const N: usize>(
    x: &[impl Copy + Into<f64>],
    h: &[f64],
    p: &[f64],
    d: usize,
    round: impl Fn(f64) -> f64,
    mut save: impl FnMut(SavedGate),
    output: &mut Vec<f64>,
) {
    for ((x, h), p) in x
        .chunks_exact(3 * d)
        .zip(h.chunks_exact(3 * d))
        .zip(p.chunks_exact(d))
    {
        // F32 uses independent gates in groups of eight. F64 retains the
        // scalar library functions. Round every intermediate at the same
        // boundaries as the corresponding sequence of Tensor operations.
        for first in (0..d).step_by(N) {
            let count = N.min(d - first);
            let load = |offset: usize| {
                std::array::from_fn(|j| {
                    if j >= count {
                        return 0.;
                    }
                    let i = first + j + offset;
                    round(x[i].into() + h[i])
                })
            };
            let sr = gate_block::<true, N>(load(0));
            let sz = gate_block::<true, N>(load(d));
            let tn = gate_block::<false, N>(std::array::from_fn(|j| {
                if j >= count {
                    return 0.;
                }
                let i = first + j + 2 * d;
                round(x[i].into() + round(round(sr[j]) * h[i]))
            }));
            for j in 0..count {
                let i = first + j;
                let (sr, sz, tn) = (sr[j], sz[j], tn[j]);
                let (reset, update) = (round(sr), round(sz));
                let hidden_next = h[2 * d + i];
                let next = round(tn);
                let keep_next = round(1.0 - update);
                output.push(round(round(keep_next * next) + round(update * p[i])));
                // Unary numeric backward uses its unrounded activation for the slope.
                save(SavedGate {
                    reset,
                    update,
                    next,
                    keep_next,
                    hidden_next,
                    previous: p[i],
                    reset_slope: sr * (1.0 - sr),
                    update_slope: sz * (1.0 - sz),
                    next_slope: 1.0 - tn * tn,
                });
            }
        }
    }
}

/// The input projection is [T,B,3H]. Write [B,T,H] directly instead of
/// allocating a tensor, two views and a stack entry for every time step.
pub(super) fn scan(
    projection: &Tensor,
    initial: &Tensor,
    reverse: bool,
    project: impl Fn(&[f64], &mut [f64]),
) -> Result<(Tensor, Tensor)> {
    let (batch, d) = (initial.shape_ref()[0], initial.shape_ref()[1]);
    let time = projection.shape_ref()[0];
    let mut state = initial.data();
    let mut hidden = vec![0.; 3 * state.len()];
    let mut next = Vec::with_capacity(state.len());
    let mut output = vec![0.; projection.numel() / 3];
    for i in 0..time {
        let t = if reverse { time - 1 - i } else { i };
        project(&state, &mut hidden);
        let range = t * hidden.len()..(t + 1) * hidden.len();
        next.clear();
        if projection.dtype() == DType::F32 {
            projection.with_f32_data(|x| {
                forward::<8>(
                    &x[range],
                    &hidden,
                    &state,
                    d,
                    |v| f64::from(v as f32),
                    |_| (),
                    &mut next,
                )
            });
        } else {
            projection.with_f64_data(|x| {
                forward::<1>(&x[range], &hidden, &state, d, |v| v, |_| (), &mut next)
            });
        }
        std::mem::swap(&mut state, &mut next);
        for (sample, row) in output.chunks_exact_mut(time * d).zip(state.chunks_exact(d)) {
            sample[t * d..(t + 1) * d].copy_from_slice(row);
        }
    }
    Ok((
        Tensor::new_with_dtype(output, [batch, time, d], initial.dtype())?,
        Tensor::new_with_dtype(state, [batch, d], initial.dtype())?,
    ))
}

pub(super) fn update(x: &Tensor, h: &Tensor, p: &Tensor, d: usize) -> Result<Tensor> {
    let dtype = x.dtype();
    let axis = p.ndim() - 1;
    let mut projection_shape = p.shape();
    projection_shape[axis] = 3 * d;
    if !matches!(dtype, DType::F32 | DType::F64)
        || dtype != h.dtype()
        || dtype != p.dtype()
        || x.shape() != projection_shape
        || h.shape() != projection_shape
    {
        let (_, z, n, _) = gates(x, h, axis, d)?;
        return z.neg()?.add_scalar(1.0)?.mul(&n)?.add(&z.mul(p)?);
    }
    let needs = [x.requires_grad(), h.requires_grad(), p.requires_grad()];
    let track = is_grad_enabled() && needs.iter().any(|&n| n);
    let mut saved = Vec::with_capacity(if track { p.numel() } else { 0 });
    let mut output = Vec::with_capacity(p.numel());
    x.with_f64_data(|x| {
        h.with_f64_data(|h| {
            p.with_f64_data(|p| match (dtype, track) {
                (DType::F32, true) => forward::<8>(
                    x,
                    h,
                    p,
                    d,
                    |v| f64::from(v as f32),
                    |s| saved.push(s),
                    &mut output,
                ),
                (DType::F32, false) => {
                    forward::<8>(x, h, p, d, |v| f64::from(v as f32), |_| (), &mut output)
                }
                (_, true) => forward::<1>(x, h, p, d, |v| v, |s| saved.push(s), &mut output),
                (_, false) => forward::<1>(x, h, p, d, |v| v, |_| (), &mut output),
            })
        })
    });
    if !track {
        return Tensor::new_with_dtype(output, p.shape(), dtype);
    }
    let (x, h, p) = (x.clone(), h.clone(), p.clone());
    Tensor::operation_with_optional_vjp(
        output,
        p.shape(),
        dtype,
        vec![x.clone(), h.clone(), p.clone()],
        move |g| {
            let mut dx = needs[0].then(|| vec![0.; 3 * g.len()]);
            let mut dh = needs[1].then(|| vec![0.; 3 * g.len()]);
            let mut dp = needs[2].then(|| vec![0.; g.len()]);
            for (i, (&v, s)) in g.iter().zip(&saved).enumerate() {
                let j = (i / d) * (3 * d) + i % d;
                let dn = (v * s.keep_next) * s.next_slope;
                let dr = (dn * s.hidden_next) * s.reset_slope;
                let dz = (v * s.previous - v * s.next) * s.update_slope;
                if let Some(a) = &mut dx {
                    a[j] = dr;
                    a[j + d] = dz;
                    a[j + 2 * d] = dn;
                }
                if let Some(b) = &mut dh {
                    b[j] = dr;
                    b[j + d] = dz;
                    b[j + 2 * d] = dn * s.reset;
                }
                if let Some(prev) = &mut dp {
                    prev[i] = v * s.update;
                }
            }
            Ok(vec![dx, dh, dp])
        },
        move |g| {
            let (r, z, n, hn) = gates(&x, &h, axis, d)?;
            let complement = |v: &Tensor| v.neg()?.add_scalar(1.0);
            let dn = g.mul(&complement(&z)?)?.mul(&complement(&n.square()?)?)?;
            let dr = dn.mul(&hn)?.mul(&r)?.mul(&complement(&r)?)?;
            let dz = g
                .mul(&p)?
                .sub(&g.mul(&n)?)?
                .mul(&z)?
                .mul(&complement(&z)?)?;
            let dx = needs[0]
                .then(|| Tensor::concat(&[dr.clone(), dz.clone(), dn.clone()], axis))
                .transpose()?;
            let dh = needs[1]
                .then(|| Tensor::concat(&[dr, dz, dn.mul(&r)?], axis))
                .transpose()?;
            let dp = needs[2].then(|| g.mul(&z)).transpose()?;
            Ok(vec![dx, dh, dp])
        },
    )
}
