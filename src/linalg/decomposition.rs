//! Scaled one-sided Jacobi SVD and rank-aware least-squares operators.
use super::*;
use std::rc::Rc;

#[derive(Debug)]
struct Factors {
    u: Vec<f64>,
    s: Vec<f64>,
    vh: Vec<f64>,
    batch: Vec<usize>,
    m: usize,
    n: usize,
}

fn tall_svd(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let scale = a.iter().fold(0.0f64, |x, v| x.max(v.abs()));
    let mut b = a
        .iter()
        .map(|x| if scale == 0.0 { 0.0 } else { x / scale })
        .collect::<Vec<_>>();
    let mut v = eye(n);
    let mut converged = n < 2 || scale == 0.0;
    let tolerance = 16.0 * f64::EPSILON * m.max(1) as f64;
    for _ in 0..128 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let np = (0..m).fold(0.0f64, |acc, i| acc.hypot(b[i * n + p]));
                let nq = (0..m).fold(0.0f64, |acc, i| acc.hypot(b[i * n + q]));
                if np == 0.0 || nq == 0.0 {
                    continue;
                }
                let corr = (0..m)
                    .map(|i| (b[i * n + p] / np) * (b[i * n + q] / nq))
                    .sum::<f64>();
                if corr.abs() <= tolerance {
                    continue;
                }
                let pair_scale = np.max(nq);
                let ap = np / pair_scale;
                let aq = nq / pair_scale;
                let gamma = corr * ap * aq;
                if gamma == 0.0 {
                    continue;
                }
                let delta = aq * aq - ap * ap;
                let t = if delta == 0.0 {
                    gamma.signum()
                } else {
                    2.0 * gamma / (delta + delta.signum() * delta.hypot(2.0 * gamma))
                };
                let c = 1.0 / 1.0f64.hypot(t);
                let s = t * c;
                for i in 0..m {
                    let (x, y) = (b[i * n + p], b[i * n + q]);
                    b[i * n + p] = c * x - s * y;
                    b[i * n + q] = s * x + c * y;
                }
                for i in 0..n {
                    let (x, y) = (v[i * n + p], v[i * n + q]);
                    v[i * n + p] = c * x - s * y;
                    v[i * n + q] = s * x + c * y;
                }
                rotated = true;
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(argument("Jacobi SVD did not converge within 128 sweeps"));
    }
    let norms = (0..n)
        .map(|j| (0..m).fold(0.0f64, |r, i| r.hypot(b[i * n + j])))
        .collect::<Vec<_>>();
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
    let mut u = vec![0.0; m * n];
    let mut vh = vec![0.0; n * n];
    let mut singular = vec![0.0; n];
    for (j, &source) in order.iter().enumerate() {
        singular[j] = norms[source] * scale;
        if norms[source] != 0.0 {
            for i in 0..m {
                u[i * n + j] = b[i * n + source] / norms[source];
            }
        } else {
            // Complete an orthonormal basis without a quadratic m-by-m buffer.
            let mut best = vec![0.0; m];
            let mut best_norm = 0.0;
            for seed in 0..m {
                let mut candidate = vec![0.0; m];
                candidate[seed] = 1.0;
                for _ in 0..2 {
                    for k in 0..j {
                        let dot = (0..m).map(|i| candidate[i] * u[i * n + k]).sum::<f64>();
                        for i in 0..m {
                            candidate[i] -= dot * u[i * n + k];
                        }
                    }
                }
                let norm = candidate.iter().fold(0.0f64, |r, x| r.hypot(*x));
                if norm > best_norm {
                    best_norm = norm;
                    best = candidate;
                }
                if best_norm > 0.5 {
                    break;
                }
            }
            if best_norm == 0.0 {
                return Err(argument("cannot complete SVD orthonormal basis"));
            }
            for i in 0..m {
                u[i * n + j] = best[i] / best_norm;
            }
        }
        for i in 0..n {
            vh[j * n + i] = v[i * n + source];
        }
    }
    finite(&singular)?;
    Ok((u, singular, vh))
}

fn factor(a: &Tensor) -> Result<Factors> {
    let (batch, m, n) = matrix_shape(a, false)?;
    checked_size(&[m, n])?;
    let count = checked_size(&batch)?;
    let k = m.min(n);
    let data = a.data();
    let mut u = Vec::with_capacity(count * m * k);
    let mut s = Vec::with_capacity(count * k);
    let mut vh = Vec::with_capacity(count * k * n);
    for b in 0..count {
        let input = &data[b * m * n..(b + 1) * m * n];
        let (mut ub, sb, mut vb) = if m >= n {
            tall_svd(input, m, n)?
        } else {
            let (ut, st, vht) = tall_svd(&transpose(input, m, n), n, m)?;
            (transpose(&vht, m, m), st, transpose(&ut, n, m))
        };
        // A deterministic local sign convention, shared by U and Vh.
        for j in 0..k {
            let pivot = (0..m)
                .max_by(|&i, &r| ub[i * k + j].abs().total_cmp(&ub[r * k + j].abs()))
                .expect("nonempty singular vector");
            if ub[pivot * k + j] < 0.0 {
                for i in 0..m {
                    ub[i * k + j] = -ub[i * k + j];
                }
                for i in 0..n {
                    vb[j * n + i] = -vb[j * n + i];
                }
            }
        }
        u.extend(ub);
        s.extend(sb);
        vh.extend(vb);
    }
    Ok(Factors {
        u,
        s,
        vh,
        batch,
        m,
        n,
    })
}

fn separated(f: &Factors, dtype: DType) -> Result<()> {
    let k = f.m.min(f.n);
    let eps = dtype.epsilon().expect("floating dtype");
    for singular in f.s.chunks(k.max(1)) {
        let largest = singular.first().copied().unwrap_or(0.0);
        if singular.iter().any(|&s| s <= 8.0 * eps * largest)
            || singular
                .windows(2)
                .any(|s| s[0] - s[1] <= 8.0 * eps * largest)
        {
            return Err(Error::Autograd(
                "singular-vector derivatives require nonzero, separated singular values".into(),
            ));
        }
    }
    Ok(())
}

// VJP of one output of the reduced decomposition; formulas use original factors,
// not perturbation differences or normal equations.
fn raw_vjp(f: &Factors, g: &[f64], which: u8, dtype: DType) -> Result<Vec<f64>> {
    let (m, n) = (f.m, f.n);
    let k = m.min(n);
    let count = checked_size(&f.batch)?;
    if which != 1 {
        separated(f, dtype)?;
    }
    let mut result = Vec::with_capacity(count * m * n);
    for b in 0..count {
        let u = &f.u[b * m * k..(b + 1) * m * k];
        let s = &f.s[b * k..(b + 1) * k];
        let vh = &f.vh[b * k * n..(b + 1) * k * n];
        let ut = transpose(u, m, k);
        let v = transpose(vh, k, n);
        if which == 1 {
            let mut scaled = u.to_vec();
            for i in 0..m {
                for j in 0..k {
                    scaled[i * k + j] *= g[b * k + j];
                }
            }
            result.extend(mm(&scaled, vh, m, k, n));
            continue;
        }
        let gu = if which == 0 {
            g[b * m * k..(b + 1) * m * k].to_vec()
        } else {
            vec![0.0; m * k]
        };
        let gv = if which == 2 {
            transpose(&g[b * k * n..(b + 1) * k * n], k, n)
        } else {
            vec![0.0; n * k]
        };
        let hu = mm(&ut, &gu, k, m, k);
        let hv = mm(vh, &gv, k, n, k);
        let mut core = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                if i != j {
                    let scale = s[0];
                    let (si, sj) = (s[i] / scale, s[j] / scale);
                    core[i * k + j] = ((hu[i * k + j] - hu[j * k + i]) * sj
                        + si * (hv[i * k + j] - hv[j * k + i]))
                        / (sj - si)
                        / (sj + si)
                        / scale;
                }
            }
        }
        let mut da = mm(&mm(u, &core, m, k, k), vh, m, k, n);
        if m > k {
            let projected = mm(u, &hu, m, k, k);
            let mut perp = gu;
            for i in 0..m {
                for j in 0..k {
                    perp[i * k + j] = (perp[i * k + j] - projected[i * k + j]) / s[j];
                }
            }
            for (d, x) in da.iter_mut().zip(mm(&perp, vh, m, k, n)) {
                *d += x;
            }
        }
        if n > k {
            let projected = mm(&v, &hv, n, k, k);
            let mut perp = gv;
            for i in 0..n {
                for j in 0..k {
                    perp[i * k + j] = (perp[i * k + j] - projected[i * k + j]) / s[j];
                }
            }
            for (d, x) in da.iter_mut().zip(mm(u, &transpose(&perp, n, k), m, k, n)) {
                *d += x;
            }
        }
        finite(&da)?;
        result.extend(da);
    }
    Ok(result)
}

fn graph_vjp(a: &Tensor, g: &Tensor, which: u8) -> Result<Vec<Tensor>> {
    if a.numel() == 0 {
        return Ok(vec![a.scale(0.0)?]);
    }
    let (u, s, vh) = svd(a)?;
    let (_, m, n) = matrix_shape(a, false)?;
    let k = m.min(n);
    if which == 1 {
        return Ok(vec![u.mul(&g.unsqueeze(-2)?)?.matmul(&vh)?]);
    }
    separated(&factor(a)?, a.dtype())?;
    let ut = u.transpose_dim(-2, -1)?;
    let v = vh.transpose_dim(-2, -1)?;
    let gu = if which == 0 {
        g.clone()
    } else {
        u.zeros_like()?
    };
    let gv = if which == 2 {
        g.transpose_dim(-2, -1)?
    } else {
        v.zeros_like()?
    };
    let hu = ut.matmul(&gu)?;
    let hv = vh.matmul(&gv)?;
    let identity = Tensor::eye(k, a.dtype())?;
    let scale = s.amax(-1, true)?.detach();
    let normalized = s.div(&scale)?;
    let gap = normalized
        .unsqueeze(-2)?
        .sub(&normalized.unsqueeze(-1)?)?
        .mul(&normalized.unsqueeze(-2)?.add(&normalized.unsqueeze(-1)?)?)?;
    let invgap = gap
        .add(&identity)?
        .reciprocal()?
        .mul(&identity.neg()?.add_scalar(1.0)?)?;
    let core = hu
        .sub(&hu.transpose_dim(-2, -1)?)?
        .mul(&normalized.unsqueeze(-2)?)?
        .add(
            &hv.sub(&hv.transpose_dim(-2, -1)?)?
                .mul(&normalized.unsqueeze(-1)?)?,
        )?
        .mul(&invgap)?
        .div(&scale.unsqueeze(-1)?)?;
    let mut da = u.matmul(&core)?.matmul(&vh)?;
    if m > k {
        da = da.add(
            &gu.sub(&u.matmul(&hu)?)?
                .div(&s.unsqueeze(-2)?)?
                .matmul(&vh)?,
        )?;
    }
    if n > k {
        da = da.add(
            &u.matmul(
                &gv.sub(&v.matmul(&hv)?)?
                    .div(&s.unsqueeze(-2)?)?
                    .transpose_dim(-2, -1)?,
            )?,
        )?;
    }
    Ok(vec![da])
}

/// Reduced real SVD, with descending singular values and deterministic vector
/// signs. Batches are supported. Singular-vector differentiation requires
/// nonzero separated values; singular-value first derivatives do not.
pub fn svd(a: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let f = Rc::new(factor(a)?);
    let k = f.m.min(f.n);
    let mut us = f.batch.clone();
    us.extend([f.m, k]);
    let mut ss = f.batch.clone();
    ss.push(k);
    let mut vs = f.batch.clone();
    vs.extend([k, f.n]);
    let mut outputs = Vec::new();
    for (which, data, shape) in [
        (0, f.u.clone(), us),
        (1, f.s.clone(), ss),
        (2, f.vh.clone(), vs),
    ] {
        let saved = f.clone();
        let ac = a.clone();
        let dtype = a.dtype();
        outputs.push(
            Tensor::operation_with_dtype(data, shape, dtype, vec![a.clone()], move |g| {
                Ok(vec![raw_vjp(&saved, g, which, dtype)?])
            })?
            .with_graph_backward(move |g| graph_vjp(&ac, g, which)),
        );
    }
    let vh = outputs.pop().unwrap();
    let s = outputs.pop().unwrap();
    let u = outputs.pop().unwrap();
    Ok((u, s, vh))
}
pub fn svdvals(a: &Tensor) -> Result<Tensor> {
    Ok(svd(a)?.1)
}

fn tolerances(a: &Tensor, atol: f64, rtol: Option<f64>) -> Result<(f64, f64)> {
    let (_, m, n) = matrix_shape(a, false)?;
    let eps = a.dtype().epsilon().expect("floating dtype");
    let rtol = rtol.unwrap_or(if atol > 0.0 {
        0.0
    } else {
        m.max(n) as f64 * eps
    });
    if !atol.is_finite() || atol < 0.0 || !rtol.is_finite() || rtol < 0.0 {
        return Err(argument("rank tolerances must be finite and nonnegative"));
    }
    Ok((atol, rtol))
}
fn ranks(f: &Factors, atol: f64, rtol: f64) -> Vec<i64> {
    let k = f.m.min(f.n);
    (0..checked_size(&f.batch).expect("validated batch size"))
        .map(|b| {
            let s = &f.s[b * k..(b + 1) * k];
            let threshold = atol.max(rtol * s.first().copied().unwrap_or(0.0));
            s.iter().filter(|&&v| v > threshold).count() as i64
        })
        .collect()
}
/// Numerical rank using the same scalar tolerance convention as `pinv`.
pub fn matrix_rank(a: &Tensor, rtol: Option<f64>) -> Result<Tensor> {
    matrix_rank_with_tolerance(a, 0.0, rtol)
}
pub fn matrix_rank_with_tolerance(a: &Tensor, atol: f64, rtol: Option<f64>) -> Result<Tensor> {
    let (atol, rtol) = tolerances(a, atol, rtol)?;
    let f = factor(a)?;
    Tensor::from_i64(ranks(&f, atol, rtol), f.batch)
}

fn pinv_graph(a: &Tensor, p: &Tensor, g: &Tensor) -> Result<Tensor> {
    if a.numel() == 0 {
        return a.scale(0.0);
    }
    let (_, m, n) = matrix_shape(a, false)?;
    let pt = p.transpose_dim(-2, -1)?;
    let gt = g.transpose_dim(-2, -1)?;
    let left = Tensor::eye(m, a.dtype())?.sub(&a.matmul(p)?)?;
    let right = Tensor::eye(n, a.dtype())?.sub(&p.matmul(a)?)?;
    pt.matmul(g)?
        .matmul(&pt)?
        .neg()?
        .add(&left.matmul(&gt)?.matmul(p)?.matmul(&pt)?)?
        .add(&pt.matmul(p)?.matmul(&gt)?.matmul(&right)?)
}

// Derivative of a thresholded reciprocal spectral map. This differs from the
// constant-rank Moore-Penrose rule if a deliberately discarded value is nonzero.
fn filtered_pinv_vjp(
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
    g: &Tensor,
    retained: &[bool],
) -> Result<Tensor> {
    let us = u.shape();
    let vs = vh.shape();
    let m = us[us.len() - 2];
    let k = us[us.len() - 1];
    let n = vs[vs.len() - 1];
    let mask = Tensor::from_bool(retained.to_vec(), s.shape())?;
    let safe_s = Tensor::where_cond(&mask, s, &s.ones_like()?)?;
    let d = Tensor::where_cond(&mask, &safe_s.reciprocal()?, &s.zeros_like()?)?;
    let v = vh.transpose_dim(-2, -1)?;
    let ut = u.transpose_dim(-2, -1)?;
    let gt = g.transpose_dim(-2, -1)?;
    let h = vh.matmul(g)?.matmul(u)?;
    let di = d.unsqueeze(-1)?;
    let dj = d.unsqueeze(-2)?;
    let si = s.unsqueeze(-1)?;
    let sj = s.unsqueeze(-2)?;
    let mixed = retained
        .chunks(k.max(1))
        .flat_map(|row| (0..k).flat_map(move |i| (0..k).map(move |j| row[i] != row[j])))
        .collect::<Vec<_>>();
    let mut pair_shape = s.shape();
    pair_shape.push(k);
    let mixed = Tensor::from_bool(mixed, pair_shape)?;
    let denominator = sj.sub(&si)?.mul(&sj.add(&si)?)?;
    let inverse =
        Tensor::where_cond(&mixed, &denominator, &denominator.ones_like()?)?.reciprocal()?;
    let cross = h
        .mul(&si.mul(&dj)?.sub(&sj.mul(&di)?)?)?
        .add(
            &h.transpose_dim(-2, -1)?
                .mul(&sj.mul(&dj)?.sub(&si.mul(&di)?)?)?,
        )?
        .mul(&inverse)?;
    let mut core = h.mul(&di)?.mul(&dj)?.neg()?;
    core = core.add(&Tensor::where_cond(&mixed, &cross, &cross.zeros_like()?)?)?;
    let mut da = u.matmul(&core)?.matmul(vh)?;
    let ratio = d.div(&safe_s)?;
    if m > k {
        let gu = gt.matmul(&v)?;
        da = da.add(
            &gu.sub(&u.matmul(&ut.matmul(&gu)?)?)?
                .mul(&ratio.unsqueeze(-2)?)?
                .matmul(vh)?,
        )?;
    }
    if n > k {
        let gv = g.matmul(u)?;
        da = da.add(
            &u.matmul(
                &gv.sub(&v.matmul(&vh.matmul(&gv)?)?)?
                    .mul(&ratio.unsqueeze(-2)?)?
                    .transpose_dim(-2, -1)?,
            )?,
        )?;
    }
    Ok(da)
}
/// Moore-Penrose pseudoinverse with default dtype-dependent relative tolerance.
/// Derivatives use the analytic constant-rank pseudoinverse rule. Crossing the
/// chosen rank threshold is nonsmooth and is not differentiated. If a larger
/// tolerance discards nonzero values, the exact fixed-partition spectral-filter
/// derivative is used instead of treating those values as exact zeros.
pub fn pinv(a: &Tensor, rtol: Option<f64>) -> Result<Tensor> {
    pinv_with_tolerance(a, 0.0, rtol)
}
pub fn pinv_with_tolerance(a: &Tensor, atol: f64, rtol: Option<f64>) -> Result<Tensor> {
    let (atol, relative) = tolerances(a, atol, rtol)?;
    let f = factor(a)?;
    let (m, n) = (f.m, f.n);
    let k = m.min(n);
    let count = checked_size(&f.batch)?;
    let mut retained = Vec::with_capacity(count * k);
    let mut thresholded = false;
    let eps = a.dtype().epsilon().expect("floating dtype");
    let mut output = vec![0.0; count * m * n];
    for b in 0..count {
        let s = &f.s[b * k..(b + 1) * k];
        let threshold = atol.max(relative * s.first().copied().unwrap_or(0.0));
        let numerical_zero = 8.0 * eps * m.max(n) as f64 * s.first().copied().unwrap_or(0.0);
        retained.extend(s.iter().map(|&v| v > threshold));
        thresholded |= s.iter().any(|&v| v <= threshold && v > numerical_zero);
        for i in 0..n {
            for j in 0..m {
                output[b * n * m + i * m + j] = (0..k)
                    .filter(|&r| s[r] > threshold)
                    .map(|r| f.vh[b * k * n + r * n + i] / s[r] * f.u[b * m * k + j * k + r])
                    .sum();
            }
        }
    }
    finite(&output)?;
    let mut shape = f.batch.clone();
    shape.extend([n, m]);
    let saved = Tensor::new_with_dtype(output.clone(), shape.clone(), a.dtype())?;
    let detached = a.detach().copy();
    let ac = a.clone();
    let dtype = a.dtype();
    let gs = shape.clone();
    let mut us = f.batch.clone();
    us.extend([m, k]);
    let mut ss = f.batch.clone();
    ss.push(k);
    let mut vs = f.batch.clone();
    vs.extend([k, n]);
    let uf = Tensor::new_with_dtype(f.u, us, dtype)?;
    let sf = Tensor::new_with_dtype(f.s, ss, dtype)?;
    let vf = Tensor::new_with_dtype(f.vh, vs, dtype)?;
    let graph_retained = retained.clone();
    Ok(
        Tensor::operation_with_dtype(output, shape, dtype, vec![a.clone()], move |g| {
            let gradient = Tensor::new_with_dtype(g.to_vec(), gs.clone(), dtype)?;
            Ok(vec![
                crate::no_grad(|| {
                    if thresholded {
                        filtered_pinv_vjp(&uf, &sf, &vf, &gradient, &retained)
                    } else {
                        pinv_graph(&detached, &saved, &gradient)
                    }
                })?
                .data(),
            ])
        })?
        .with_graph_backward(move |g| {
            if thresholded {
                let (u, s, vh) = svd(&ac)?;
                Ok(vec![filtered_pinv_vjp(&u, &s, &vh, g, &graph_retained)?])
            } else {
                let p = pinv_with_tolerance(&ac, atol, Some(relative))?;
                Ok(vec![pinv_graph(&ac, &p, g)?])
            }
        }),
    )
}

#[derive(Debug)]
pub struct LstsqResult {
    pub solution: Tensor,
    pub residuals: Tensor,
    pub rank: Tensor,
    pub singular_values: Tensor,
}
/// SVD-based minimum-norm least squares for rectangular/rank-deficient systems.
/// RHS vectors follow `solve` shape conventions. Residuals are empty unless
/// rows > columns and every input matrix has full column rank.
pub fn lstsq(a: &Tensor, b: &Tensor, rcond: Option<f64>) -> Result<LstsqResult> {
    let (abatch, m, n) = matrix_shape(a, false)?;
    if a.dtype() != b.dtype() || !b.dtype().is_floating() {
        return Err(argument("lstsq inputs must have equal floating dtype"));
    }
    finite(&b.data())?;
    let bs = b.shape();
    let ashape = a.shape();
    let vector = bs.len() == 1 || bs == ashape[..ashape.len() - 1];
    let (bbatch, columns) = if vector {
        if bs.last() != Some(&m) {
            return Err(Error::InvalidShape(
                "lstsq vector length must equal rows".into(),
            ));
        }
        (&bs[..bs.len() - 1], 1)
    } else {
        if bs.len() < 2 || bs[bs.len() - 2] != m {
            return Err(Error::InvalidShape(
                "lstsq RHS must have final dimensions [rows,k]".into(),
            ));
        }
        (&bs[..bs.len() - 2], bs[bs.len() - 1])
    };
    let batch = broadcast(&abatch, bbatch)?;
    let bm = if vector {
        let mut shape = bbatch.to_vec();
        shape.extend([m, 1]);
        b.reshape(&shape)?
    } else {
        b.clone()
    };
    let x = pinv(a, rcond)?.matmul(&bm)?;
    let rank = matrix_rank(a, rcond)?;
    let singular_values = svdvals(a)?;
    let residuals = if m > n && rank.data_i64()?.iter().all(|&r| r == n as i64) {
        let r = a.matmul(&x)?.sub(&bm)?.square()?.sum_dim(-2, false)?;
        if vector { r.squeeze(Some(-1))? } else { r }
    } else {
        Tensor::full(&[0], 0.0, a.dtype())?
    };
    let solution = if vector {
        let mut shape = batch;
        shape.push(n);
        x.reshape(&shape)?
    } else {
        x
    };
    debug_assert_eq!(columns, if vector { 1 } else { bs[bs.len() - 1] });
    Ok(LstsqResult {
        solution,
        residuals,
        rank,
        singular_values,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MatrixNorm {
    Frobenius,
    Nuclear,
    One,
    NegativeOne,
    Two,
    NegativeTwo,
    Infinity,
    NegativeInfinity,
}
/// Matrix norms over the final two axes. Singular-value norms support AD through
/// SVD; entrywise norms use a scale-normalized computation to avoid overflow.
pub fn matrix_norm(a: &Tensor, ord: MatrixNorm, keepdim: bool) -> Result<Tensor> {
    let (batch, m, n) = matrix_shape(a, false)?;
    let norm = match ord {
        MatrixNorm::Frobenius => {
            let mut flatshape = batch.clone();
            flatshape.push(m * n);
            vector_norm(&a.reshape(&flatshape)?, 2.0, -1, false)?
        }
        MatrixNorm::Nuclear => svdvals(a)?.sum_dim(-1, false)?,
        MatrixNorm::Two | MatrixNorm::NegativeTwo => {
            if m.min(n) == 0 {
                return Err(argument("spectral norm requires nonempty matrices"));
            }
            let values = svdvals(a)?;
            if ord == MatrixNorm::Two {
                values.amax(-1, false)?
            } else {
                values.amin(-1, false)?
            }
        }
        MatrixNorm::One | MatrixNorm::NegativeOne => {
            let sums = a.abs()?.sum_dim(-2, false)?;
            if ord == MatrixNorm::One {
                sums.amax(-1, false)?
            } else {
                sums.amin(-1, false)?
            }
        }
        MatrixNorm::Infinity | MatrixNorm::NegativeInfinity => {
            let sums = a.abs()?.sum_dim(-1, false)?;
            if ord == MatrixNorm::Infinity {
                sums.amax(-1, false)?
            } else {
                sums.amin(-1, false)?
            }
        }
    };
    if keepdim {
        let mut shape = batch;
        shape.extend([1, 1]);
        norm.reshape(&shape)
    } else {
        Ok(norm)
    }
}
/// General real vector norm over one axis, including zero and +/-infinity.
/// Negative orders assign zero to vectors containing zero, with zero subgradient.
/// Inputs must be finite. Higher derivatives at nonsmooth points are not defined.
pub fn vector_norm(a: &Tensor, p: f64, dim: isize, keepdim: bool) -> Result<Tensor> {
    if !a.dtype().is_floating() || p.is_nan() {
        return Err(argument(
            "vector norm requires floating input and non-NaN order",
        ));
    }
    finite(&a.data())?;
    if p == f64::INFINITY {
        return a.abs()?.amax(dim, keepdim);
    }
    if p == f64::NEG_INFINITY {
        return a.abs()?.amin(dim, keepdim);
    }
    if p == 0.0 {
        let nonzero = a.ne_tensor(&a.zeros_like()?)?.to_dtype(a.dtype())?;
        return a.scale(0.0)?.add(&nonzero)?.sum_dim(dim, keepdim);
    }
    let size = a.shape();
    let axis = if dim < 0 {
        size.len() as isize + dim
    } else {
        dim
    };
    if axis < 0 || axis as usize >= size.len() {
        return Err(Error::InvalidShape("norm dimension out of bounds".into()));
    }
    if size[axis as usize] == 0 && p < 0.0 {
        return Err(argument("negative order norm requires nonempty dimension"));
    }
    if size[axis as usize] == 0 {
        return a.sum_dim(dim, keepdim);
    }
    let abs = a.abs()?;
    let scale = if p > 0.0 {
        abs.amax(dim, true)?
    } else {
        abs.amin(dim, true)?
    }
    .detach();
    let safe = Tensor::where_cond(
        &scale.eq_tensor(&scale.zeros_like()?)?,
        &scale.ones_like()?,
        &scale,
    )?;
    let iszero = abs.eq_tensor(&abs.zeros_like()?)?;
    let normalized = Tensor::where_cond(&iszero, &abs.ones_like()?, &abs.div(&safe)?)?;
    let mut terms = normalized.powf(p)?;
    if p > 0.0 {
        terms = Tensor::where_cond(&iszero, &terms.zeros_like()?, &terms)?;
    }
    let sum = terms.sum_dim(dim, true)?;
    let safe_sum =
        Tensor::where_cond(&sum.eq_tensor(&sum.zeros_like()?)?, &sum.ones_like()?, &sum)?;
    let powered = safe_sum.powf(1.0 / p)?.mul(&safe)?;
    // Avoid 0*infinity and undefined gradients at zero vectors/negative orders.
    let value = Tensor::where_cond(
        &scale.eq_tensor(&scale.zeros_like()?)?,
        &powered.zeros_like()?,
        &powered,
    )?;
    if keepdim {
        Ok(value)
    } else {
        value.squeeze(Some(dim))
    }
}
/// Condition number; spectral orders also permit rectangular matrices. Singular
/// inverse-based orders return infinity; their derivative is undefined and errors.
/// Empty matrices follow PyTorch's zero convention (Frobenius/nuclear still
/// require square matrices).
pub fn cond(a: &Tensor, ord: MatrixNorm) -> Result<Tensor> {
    let (batch, m, n) = matrix_shape(a, false)?;
    if a.numel() == 0 {
        if matches!(ord, MatrixNorm::Frobenius | MatrixNorm::Nuclear) && m != n {
            return Err(Error::InvalidShape(
                "this condition-number order requires square matrices".into(),
            ));
        }
        let len = a.numel();
        let ac = a.clone();
        return Ok(Tensor::operation_with_dtype(
            vec![0.0; checked_size(&batch)?],
            batch,
            a.dtype(),
            vec![a.clone()],
            move |_| Ok(vec![vec![0.0; len]]),
        )?
        .with_graph_backward(move |_| Ok(vec![ac.scale(0.0)?])));
    }
    if matches!(ord, MatrixNorm::Two | MatrixNorm::NegativeTwo) {
        if m.min(n) == 0 {
            return Err(argument("condition number requires nonempty matrices"));
        }
        let s = svdvals(a)?;
        let largest = s.amax(-1, false)?;
        let smallest = s.amin(-1, false)?;
        return if ord == MatrixNorm::Two {
            largest.div(&smallest)
        } else {
            smallest.div(&largest)
        };
    }
    if m != n {
        return Err(Error::InvalidShape(
            "this condition-number order requires square matrices".into(),
        ));
    }
    let data = a.data();
    let count = checked_size(&batch)?;
    let singular = (0..count)
        .map(|b| match Lu::new(&data[b * n * n..(b + 1) * n * n], n) {
            Ok(_) => Ok(false),
            Err(Error::InvalidArgument(message)) if message == "matrix is singular" => Ok(true),
            Err(error) => Err(error),
        })
        .collect::<Result<Vec<_>>>()?;
    if singular.iter().any(|&s| s) {
        let matrices = a.reshape(&[count, n, n])?;
        let mut output = Vec::with_capacity(count);
        for (b, &singular) in singular.iter().enumerate() {
            let matrix = matrices.narrow(0, b, 1)?.reshape(&[n, n])?;
            if singular {
                let len = matrix.numel();
                let mc = matrix.clone();
                output.push(
                    Tensor::operation_with_dtype(
                        vec![f64::INFINITY],
                        vec![],
                        a.dtype(),
                        vec![matrix],
                        move |g| {
                            if g[0] != 0.0 {
                                return Err(Error::Autograd(
                                    "condition-number derivative is undefined at a singular matrix"
                                        .into(),
                                ));
                            }
                            Ok(vec![vec![0.0; len]])
                        },
                    )?
                    .with_graph_backward(move |g| {
                        if g.data().iter().any(|&v| v != 0.0) {
                            return Err(Error::Autograd(
                                "condition-number derivative is undefined at a singular matrix"
                                    .into(),
                            ));
                        }
                        Ok(vec![mc.scale(0.0)?])
                    }),
                );
            } else {
                output.push(matrix_norm(&matrix, ord, false)?.mul(&matrix_norm(
                    &inv(&matrix)?,
                    ord,
                    false,
                )?)?);
            }
        }
        return Tensor::stack(&output, 0)?.reshape(&batch);
    }
    matrix_norm(a, ord, false)?.mul(&matrix_norm(&inv(a)?, ord, false)?)
}
