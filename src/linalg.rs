//! Reference CPU linear algebra with pivoted LU, Cholesky, and Householder QR.
//!
//! Inputs use real floating dtypes. Matrix axes are the final two dimensions;
//! leading dimensions are batches. Solvers reject singular/nonfinite systems.
//! These safe Rust kernels favor clear numerical contracts over optimized BLAS.
use crate::{Error, Result, Tensor, tensor::DType};
mod decomposition;
mod functions;
mod householder;
pub use householder::{
    GeqrfResult, LinalgExResult, cholesky_ex, geqrf, householder_product, inv_ex, ormqr, solve_ex,
};
#[path = "linalg/lu.rs"]
mod lu_ops;
pub use decomposition::{
    LstsqResult, MatrixNorm, cond, lstsq, matrix_norm, matrix_rank, matrix_rank_with_tolerance,
    pinv, pinv_with_tolerance, svd, svdvals, vector_norm,
};
pub use functions::{cholesky_solve, matrix_exp, matrix_power, multi_dot, solve_triangular};
pub use lu_ops::{
    LuDecomposition, LuFactorization, LuFactorizationEx, lu, lu_factor, lu_factor_ex, lu_solve,
    lu_unpack,
};

fn argument(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn matrix_shape(a: &Tensor, square: bool) -> Result<(Vec<usize>, usize, usize)> {
    let s = a.shape();
    if s.len() < 2 || !a.dtype().is_floating() {
        return Err(argument(
            "linear algebra requires a floating tensor of rank at least two",
        ));
    }
    let (m, n) = (s[s.len() - 2], s[s.len() - 1]);
    if square && m != n {
        return Err(Error::InvalidShape("matrix must be square".into()));
    }
    if a.data().iter().any(|x| !x.is_finite()) {
        return Err(argument("matrix contains nonfinite values"));
    }
    Ok((s[..s.len() - 2].to_vec(), m, n))
}
fn checked_size(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("linear algebra output size overflows".into()))
    })
}
fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let d = a.len().max(b.len());
    let mut s = vec![1; d];
    for (i, out) in s.iter_mut().enumerate() {
        let x = i.checked_sub(d - a.len()).map_or(1, |i| a[i]);
        let y = i.checked_sub(d - b.len()).map_or(1, |i| b[i]);
        if x != y && x != 1 && y != 1 {
            return Err(Error::InvalidShape(
                "matrix batch dimensions cannot broadcast".into(),
            ));
        }
        *out = if x == 1 { y } else { x };
    }
    checked_size(&s)?;
    Ok(s)
}
fn batch_map(index: usize, output: &[usize], input: &[usize]) -> usize {
    let shift = output.len() - input.len();
    let mut remainder = index;
    let mut coords = vec![0; output.len()];
    for a in (0..output.len()).rev() {
        coords[a] = remainder % output[a];
        remainder /= output[a];
    }
    input.iter().enumerate().fold(0, |n, (a, &d)| {
        n * d + if d == 1 { 0 } else { coords[a + shift] }
    })
}
fn transpose(x: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for i in 0..m {
        for j in 0..n {
            y[j * m + i] = x[i * n + j];
        }
    }
    y
}
fn mm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                out[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    out
}
fn eye(n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    out
}
fn swap_rows(a: &mut [f64], columns: usize, p: usize, q: usize) {
    for j in 0..columns {
        a.swap(p * columns + j, q * columns + j);
    }
}
fn sum_to(mut g: Tensor, shape: &[usize]) -> Result<Tensor> {
    while g.ndim() > shape.len() {
        g = g.sum_axis(0, false)?;
    }
    for (a, &dim) in shape.iter().enumerate() {
        if dim == 1 && g.shape()[a] != 1 {
            g = g.sum_axis(a, true)?;
        }
    }
    g.reshape(shape)
}
fn finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|x| !x.is_finite()) {
        Err(argument(
            "linear algebra result overflowed or is not finite",
        ))
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Lu {
    values: Vec<f64>,
    permutation: Vec<usize>,
    n: usize,
    sign: f64,
}
impl Lu {
    fn new(a: &[f64], n: usize) -> Result<Self> {
        let mut values = a.to_vec();
        let mut permutation: Vec<_> = (0..n).collect();
        let mut sign = 1.0;
        for k in 0..n {
            let p = (k..n)
                .max_by(|&i, &j| values[i * n + k].abs().total_cmp(&values[j * n + k].abs()))
                .expect("nonempty pivot column");
            if values[p * n + k] == 0.0 {
                return Err(argument("matrix is singular"));
            }
            if p != k {
                swap_rows(&mut values, n, p, k);
                permutation.swap(p, k);
                sign = -sign;
            }
            for i in k + 1..n {
                values[i * n + k] /= values[k * n + k];
                for j in k + 1..n {
                    values[i * n + j] -= values[i * n + k] * values[k * n + j];
                }
            }
        }
        finite(&values)?;
        Ok(Self {
            values,
            permutation,
            n,
            sign,
        })
    }
    fn solve(&self, b: &[f64], columns: usize, transposed: bool) -> Result<Vec<f64>> {
        let n = self.n;
        let a = &self.values;
        let mut x = vec![0.0; b.len()];
        if !transposed {
            for i in 0..n {
                for j in 0..columns {
                    x[i * columns + j] = b[self.permutation[i] * columns + j];
                }
            }
            for i in 0..n {
                for k in 0..i {
                    for j in 0..columns {
                        x[i * columns + j] -= a[i * n + k] * x[k * columns + j];
                    }
                }
            }
            for i in (0..n).rev() {
                for k in i + 1..n {
                    for j in 0..columns {
                        x[i * columns + j] -= a[i * n + k] * x[k * columns + j];
                    }
                }
                for j in 0..columns {
                    x[i * columns + j] /= a[i * n + i];
                }
            }
        } else {
            let mut z = b.to_vec();
            for i in 0..n {
                for k in 0..i {
                    for j in 0..columns {
                        z[i * columns + j] -= a[k * n + i] * z[k * columns + j];
                    }
                }
                for j in 0..columns {
                    z[i * columns + j] /= a[i * n + i];
                }
            }
            for i in (0..n).rev() {
                for k in i + 1..n {
                    for j in 0..columns {
                        z[i * columns + j] -= a[k * n + i] * z[k * columns + j];
                    }
                }
            }
            for i in 0..n {
                for j in 0..columns {
                    x[self.permutation[i] * columns + j] = z[i * columns + j];
                }
            }
        }
        finite(&x)?;
        Ok(x)
    }
    fn slogdet(&self) -> (f64, f64) {
        let mut sign = self.sign;
        let mut log = 0.0;
        for i in 0..self.n {
            let d = self.values[i * self.n + i];
            sign *= d.signum();
            log += d.abs().ln();
        }
        (sign, log)
    }
}

/// Solve `A X = B` with partial-pivoted LU, broadcasting matrix batches.
/// A vector RHS has shape `[n]` or exactly `A.shape()[..rank-1]`; otherwise B
/// is a matrix with final dimensions `[n,k]`. Both inputs must have the same dtype.
/// First and higher-order derivatives are supported for nonsingular systems.
pub fn solve(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (abatch, n, _) = matrix_shape(a, true)?;
    if a.dtype() != b.dtype() || !b.dtype().is_floating() {
        return Err(argument("solve inputs must have equal floating dtype"));
    }
    finite(&b.data())?;
    let bs = b.shape();
    let ashape = a.shape();
    let vector = bs.len() == 1 || bs == ashape[..ashape.len() - 1];
    let (bbatch, columns) = if vector {
        if bs.last() != Some(&n) {
            return Err(Error::InvalidShape(
                "solve vector length differs from matrix order".into(),
            ));
        }
        (&bs[..bs.len() - 1], 1)
    } else {
        if bs.len() < 2 || bs[bs.len() - 2] != n {
            return Err(Error::InvalidShape(
                "solve RHS must have final matrix dimension [n,k]".into(),
            ));
        }
        (&bs[..bs.len() - 2], bs[bs.len() - 1])
    };
    let batch = broadcast(&abatch, bbatch)?;
    let batches = checked_size(&batch)?;
    let mut matrix_output = batch.clone();
    matrix_output.extend([n, columns]);
    let mut shape = batch.clone();
    shape.push(n);
    if !vector {
        shape.push(columns);
    }
    checked_size(&matrix_output)?;
    let adata = a.data();
    let bdata = b.data();
    let a_batches = checked_size(&abatch)?;
    let mut factors = Vec::with_capacity(a_batches);
    for i in 0..a_batches {
        factors.push(Lu::new(&adata[i * n * n..(i + 1) * n * n], n)?);
    }
    let mut output = vec![0.0; checked_size(&shape)?];
    let mut maps = Vec::with_capacity(batches);
    for i in 0..batches {
        let ai = batch_map(i, &batch, &abatch);
        let bi = batch_map(i, &batch, bbatch);
        output[i * n * columns..(i + 1) * n * columns].copy_from_slice(&factors[ai].solve(
            &bdata[bi * n * columns..(bi + 1) * n * columns],
            columns,
            false,
        )?);
        maps.push((ai, bi));
    }
    let saved = output.clone();
    let ga_len = adata.len();
    let gb_len = bdata.len();
    let ac = a.clone();
    let bc = b.clone();
    let batch_graph = batch.clone();
    let out = Tensor::operation(output, shape, vec![a.clone(), b.clone()], move |g| {
        let mut ga = vec![0.0; ga_len];
        let mut gb = vec![0.0; gb_len];
        for (i, &(ai, bi)) in maps.iter().enumerate() {
            let dx = &g[i * n * columns..(i + 1) * n * columns];
            let db = factors[ai].solve(dx, columns, true)?;
            let x = &saved[i * n * columns..(i + 1) * n * columns];
            for r in 0..n {
                for c in 0..columns {
                    gb[bi * n * columns + r * columns + c] += db[r * columns + c];
                }
                for c in 0..n {
                    ga[ai * n * n + r * n + c] -= (0..columns)
                        .map(|j| db[r * columns + j] * x[c * columns + j])
                        .sum::<f64>();
                }
            }
        }
        Ok(vec![ga, gb])
    })?;
    Ok(out.with_graph_backward(move |g| {
        let gm = if vector {
            g.reshape(&matrix_output)?
        } else {
            g.clone()
        };
        let at = ac.transpose(ac.ndim() - 2, ac.ndim() - 1)?;
        let db = solve(&at, &gm)?;
        let x = solve(&ac, &bc)?;
        let xm = if vector {
            x.reshape(&matrix_output)?
        } else {
            x
        };
        let da = db
            .matmul(&xm.transpose(xm.ndim() - 2, xm.ndim() - 1)?)?
            .neg()?;
        let db = if vector {
            let mut s = batch_graph.clone();
            s.push(n);
            db.reshape(&s)?
        } else {
            db
        };
        Ok(vec![sum_to(da, &ac.shape())?, sum_to(db, &bc.shape())?])
    }))
}

/// Matrix inverse, implemented as a solve against the identity; differentiable.
pub fn inv(a: &Tensor) -> Result<Tensor> {
    let (_, n, _) = matrix_shape(a, true)?;
    // An unbatched identity can be interpreted as a batched vector RHS when
    // the final batch dimension equals n. Give the RHS explicit matrix batches.
    solve(a, &Tensor::eye(n, a.dtype())?.expand(&a.shape())?)
}

fn cofactor(a: &[f64], n: usize) -> Vec<f64> {
    let mut result = vec![0.0; n * n];
    for row in 0..n {
        for col in 0..n {
            let mut minor = Vec::with_capacity((n - 1) * (n - 1));
            for i in 0..n {
                for j in 0..n {
                    if i != row && j != col {
                        minor.push(a[i * n + j]);
                    }
                }
            }
            let determinant = Lu::new(&minor, n - 1).map_or(0.0, |lu| {
                let (s, l) = lu.slogdet();
                s * l.exp()
            });
            result[row * n + col] = if (row + col) % 2 == 0 {
                determinant
            } else {
                -determinant
            };
        }
    }
    result
}

/// Determinants of square matrices. Singular matrices have a valid first
/// derivative via cofactors; higher derivatives currently require nonsingularity.
pub fn det(a: &Tensor) -> Result<Tensor> {
    let (batch, n, _) = matrix_shape(a, true)?;
    let batches = checked_size(&batch)?;
    let data = a.data();
    let mut values = Vec::with_capacity(batches);
    let mut derivatives = Vec::with_capacity(data.len());
    let mut nonsingular = true;
    for i in 0..batches {
        let matrix = &data[i * n * n..(i + 1) * n * n];
        if let Ok(lu) = Lu::new(matrix, n) {
            let (sign, log) = lu.slogdet();
            let determinant = sign * log.exp();
            values.push(determinant);
            if determinant.is_finite() {
                let inverse_t = lu.solve(&eye(n), n, true)?;
                derivatives.extend(inverse_t.into_iter().map(|x| x * determinant));
            } else {
                return Err(argument("determinant overflowed; use slogdet"));
            }
        } else {
            nonsingular = false;
            values.push(0.0);
            derivatives.extend(cofactor(matrix, n));
        }
    }
    let ac = a.clone();
    let out = Tensor::operation(values, batch, vec![a.clone()], move |g| {
        let mut da = derivatives.clone();
        for (i, v) in da.iter_mut().enumerate() {
            *v *= g[i / (n * n)];
        }
        Ok(vec![da])
    })?;
    Ok(out.with_graph_backward(move |g| {
        if !nonsingular {
            return Err(Error::Autograd(
                "higher-order determinant derivatives at singular matrices are not implemented"
                    .into(),
            ));
        }
        let invt = inv(&ac)?.transpose(ac.ndim() - 2, ac.ndim() - 1)?;
        let mut shape = ac.shape();
        shape[ac.ndim() - 2] = 1;
        shape[ac.ndim() - 1] = 1;
        Ok(vec![invt.mul(&det(&ac)?.mul(g)?.reshape(&shape)?)?])
    }))
}

/// `(sign, log(abs(det(A))))`. Singular matrices return `(0,-inf)`; differentiating
/// their log determinant returns an explicit error because it is undefined.
pub fn slogdet(a: &Tensor) -> Result<(Tensor, Tensor)> {
    let (batch, n, _) = matrix_shape(a, true)?;
    let count = checked_size(&batch)?;
    let data = a.data();
    let mut signs = Vec::with_capacity(count);
    let mut logs = Vec::with_capacity(count);
    let mut derivatives = Vec::with_capacity(data.len());
    let mut singular = false;
    for i in 0..count {
        match Lu::new(&data[i * n * n..(i + 1) * n * n], n) {
            Ok(lu) => {
                let (s, l) = lu.slogdet();
                signs.push(s);
                logs.push(l);
                derivatives.extend(lu.solve(&eye(n), n, true)?);
            }
            Err(_) => {
                singular = true;
                signs.push(0.0);
                logs.push(f64::NEG_INFINITY);
                derivatives.extend(vec![0.0; n * n]);
            }
        }
    }
    let length = a.numel();
    let ac = a.clone();
    let sign = Tensor::operation(signs, batch.clone(), vec![a.clone()], move |_| {
        Ok(vec![vec![0.0; length]])
    })?
    .with_graph_backward(move |_| Ok(vec![ac.scale(0.0)?]));
    let ac = a.clone();
    let log = Tensor::operation(logs, batch, vec![a.clone()], move |g| {
        if singular {
            return Err(Error::Autograd(
                "log determinant derivative is undefined for a singular matrix".into(),
            ));
        }
        let mut da = derivatives.clone();
        for (i, v) in da.iter_mut().enumerate() {
            *v *= g[i / (n * n)];
        }
        Ok(vec![da])
    })?
    .with_graph_backward(move |g| {
        if singular {
            return Err(Error::Autograd(
                "singular log determinant derivative".into(),
            ));
        }
        let mut shape = ac.shape();
        shape[ac.ndim() - 2] = 1;
        shape[ac.ndim() - 1] = 1;
        Ok(vec![
            inv(&ac)?
                .transpose(ac.ndim() - 2, ac.ndim() - 1)?
                .mul(&g.reshape(&shape)?)?,
        ])
    });
    Ok((sign, log))
}

fn symmetric(a: &[f64], n: usize, dtype: DType) -> Result<()> {
    let eps = match dtype {
        DType::F64 => 1e-12,
        DType::F32 => 1e-5,
        _ => 8. * dtype.epsilon().expect("floating"),
    };
    for i in 0..n {
        for j in 0..i {
            let x = a[i * n + j];
            let y = a[j * n + i];
            if (x - y).abs() > eps * (1.0 + x.abs().max(y.abs())) {
                return Err(argument("matrix must be symmetric"));
            }
        }
    }
    Ok(())
}

/// Cholesky factor of real symmetric positive-definite matrices. Both numerical
/// and differentiable VJPs treat the input as a symmetric matrix.
pub fn cholesky(a: &Tensor, upper: bool) -> Result<Tensor> {
    let (batch, n, _) = matrix_shape(a, true)?;
    let count = checked_size(&batch)?;
    let data = a.data();
    let mut lower = vec![0.0; data.len()];
    for b in 0..count {
        let x = &data[b * n * n..(b + 1) * n * n];
        symmetric(x, n, a.dtype())?;
        let l = &mut lower[b * n * n..(b + 1) * n * n];
        for i in 0..n {
            for j in 0..=i {
                let value = x[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
                if i == j {
                    if value <= 0.0 {
                        return Err(argument("matrix is not positive definite"));
                    }
                    l[i * n + j] = value.sqrt();
                } else {
                    l[i * n + j] = value / l[j * n + j];
                }
            }
        }
    }
    finite(&lower)?;
    let output = if upper {
        (0..count)
            .flat_map(|i| transpose(&lower[i * n * n..(i + 1) * n * n], n, n))
            .collect()
    } else {
        lower.clone()
    };
    let ac = a.clone();
    let out = Tensor::operation(output, a.shape(), vec![a.clone()], move |g| {
        let mut da = vec![0.0; lower.len()];
        for b in 0..count {
            let l = &lower[b * n * n..(b + 1) * n * n];
            let gradient = if upper {
                transpose(&g[b * n * n..(b + 1) * n * n], n, n)
            } else {
                g[b * n * n..(b + 1) * n * n].to_vec()
            };
            let mut p = mm(&transpose(l, n, n), &gradient, n, n, n);
            for i in 0..n {
                for j in 0..n {
                    if i < j {
                        p[i * n + j] = 0.0;
                    } else if i == j {
                        p[i * n + j] *= 0.5;
                    }
                }
            }
            let inverse = Lu::new(l, n)?.solve(&eye(n), n, false)?;
            let s = mm(
                &mm(&transpose(&inverse, n, n), &p, n, n, n),
                &inverse,
                n,
                n,
                n,
            );
            for i in 0..n {
                for j in 0..n {
                    da[b * n * n + i * n + j] = 0.5 * (s[i * n + j] + s[j * n + i]);
                }
            }
        }
        Ok(vec![da])
    })?;
    Ok(out.with_graph_backward(move |g| {
        let l = cholesky(&ac, false)?;
        let gradient = if upper {
            g.transpose(g.ndim() - 2, g.ndim() - 1)?
        } else {
            g.clone()
        };
        let lt = l.transpose(l.ndim() - 2, l.ndim() - 1)?;
        let p = lt.matmul(&gradient)?;
        let mask = Tensor::new_with_dtype(
            (0..n * n)
                .map(|i| {
                    if i / n > i % n {
                        1.0
                    } else if i / n == i % n {
                        0.5
                    } else {
                        0.0
                    }
                })
                .collect(),
            vec![n, n],
            ac.dtype(),
        )?;
        let il = inv(&l)?;
        let s = il
            .transpose(il.ndim() - 2, il.ndim() - 1)?
            .matmul(&p.mul(&mask)?)?
            .matmul(&il)?;
        Ok(vec![
            s.add(&s.transpose(s.ndim() - 2, s.ndim() - 1)?)?
                .scale(0.5)?,
        ])
    }))
}

fn householder(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let k = m.min(n);
    let mut r = a.to_vec();
    let mut reflectors = Vec::with_capacity(k);
    for col in 0..k {
        let norm = (col..m).fold(0.0f64, |v, i| v.hypot(r[i * n + col]));
        // A zero column needs no reflection. QR is still a valid factorization;
        // only its derivative at rank deficiency is undefined.
        if norm == 0.0 {
            continue;
        }
        let alpha = if r[col * n + col] >= 0.0 { -norm } else { norm };
        let mut v: Vec<_> = (col..m).map(|i| r[i * n + col]).collect();
        v[0] -= alpha;
        let vnorm = v.iter().fold(0.0f64, |n, &x| n.hypot(x));
        for x in &mut v {
            *x /= vnorm;
        }
        for j in col..n {
            let dot = (col..m).map(|i| v[i - col] * r[i * n + j]).sum::<f64>();
            for i in col..m {
                r[i * n + j] -= 2.0 * v[i - col] * dot;
            }
        }
        reflectors.push((col, v));
        for i in col + 1..m {
            r[i * n + col] = 0.0;
        }
    }
    let mut reduced_q = vec![0.0; m * k];
    let mut reduced_r = vec![0.0; k * n];
    // Construct only the requested thin Q. Materializing a full m-by-m Q would
    // make a tall, narrow matrix unnecessarily require quadratic workspace.
    for i in 0..k {
        reduced_q[i * k + i] = 1.0;
    }
    for (col, v) in reflectors.iter().rev() {
        for j in 0..k {
            let dot = (*col..m)
                .map(|i| v[i - col] * reduced_q[i * k + j])
                .sum::<f64>();
            for i in *col..m {
                reduced_q[i * k + j] -= 2.0 * v[i - col] * dot;
            }
        }
    }
    reduced_r.copy_from_slice(&r[..k * n]);
    for col in 0..k {
        if reduced_r[col * n + col] < 0.0 {
            for row in 0..m {
                reduced_q[row * k + col] = -reduced_q[row * k + col];
            }
            for j in 0..n {
                reduced_r[col * n + j] = -reduced_r[col * n + j];
            }
        }
    }
    finite(&reduced_q)?;
    finite(&reduced_r)?;
    Ok((reduced_q, reduced_r))
}

fn qr_vjp(q: &[f64], r: &[f64], dq: &[f64], dr: &[f64], m: usize, n: usize) -> Result<Vec<f64>> {
    let left = mm(r, &transpose(dr, n, n), n, n, n);
    let right = mm(&transpose(dq, m, n), q, n, m, n);
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let value = left[i * n + j] - right[i * n + j];
            s[i * n + j] = value;
            s[j * n + i] = value;
        }
    }
    let mut y = mm(q, &s, m, n, n);
    for (a, b) in y.iter_mut().zip(dq) {
        *a += b;
    }
    let yt = transpose(&y, m, n);
    Ok(transpose(&Lu::new(r, n)?.solve(&yt, m, false)?, n, m))
}
fn qr_graph(a: &Tensor, g: &Tensor, q_gradient: bool) -> Result<Vec<Tensor>> {
    let (q, r) = qr(a)?;
    let n = r.shape()[r.ndim() - 1];
    let (dq, dr) = if q_gradient {
        (g.clone(), r.zeros_like()?)
    } else {
        (q.zeros_like()?, g.clone())
    };
    let m = r
        .matmul(&dr.transpose(dr.ndim() - 2, dr.ndim() - 1)?)?
        .sub(&dq.transpose(dq.ndim() - 2, dq.ndim() - 1)?.matmul(&q)?)?;
    let mask = Tensor::new_with_dtype(
        (0..n * n)
            .map(|i| {
                if i / n > i % n {
                    1.0
                } else if i / n == i % n {
                    0.5
                } else {
                    0.0
                }
            })
            .collect(),
        vec![n, n],
        a.dtype(),
    )?;
    let lower = m.mul(&mask)?;
    let symmetric = lower.add(&lower.transpose(lower.ndim() - 2, lower.ndim() - 1)?)?;
    let y = dq.add(&q.matmul(&symmetric)?)?;
    Ok(vec![
        solve(&r, &y.transpose(y.ndim() - 2, y.ndim() - 1)?)?
            .transpose(y.ndim() - 2, y.ndim() - 1)?,
    ])
}

/// Reduced QR with a nonnegative R diagonal. Tall/square full-rank matrices
/// support first/higher-order differentiation. Wide matrices are inference-only;
/// requesting them with requires_grad returns an error instead of detaching.
pub fn qr(a: &Tensor) -> Result<(Tensor, Tensor)> {
    let (batch, m, n) = matrix_shape(a, false)?;
    if m < n && a.requires_grad() {
        return Err(Error::Autograd(
            "differentiable reduced QR requires rows >= columns".into(),
        ));
    }
    let count = checked_size(&batch)?;
    let k = m.min(n);
    let data = a.data();
    let mut qdata = Vec::new();
    let mut rdata = Vec::new();
    for b in 0..count {
        let (q, r) = householder(&data[b * m * n..(b + 1) * m * n], m, n)?;
        qdata.extend(q);
        rdata.extend(r);
    }
    let mut qs = batch.clone();
    qs.extend([m, k]);
    let mut rs = batch;
    rs.extend([k, n]);
    let ac = a.clone();
    let qc = qdata.clone();
    let rc = rdata.clone();
    let q = Tensor::operation(qdata.clone(), qs, vec![a.clone()], move |g| {
        let mut da = Vec::with_capacity(count * m * n);
        for b in 0..count {
            da.extend(qr_vjp(
                &qc[b * m * n..(b + 1) * m * n],
                &rc[b * n * n..(b + 1) * n * n],
                &g[b * m * n..(b + 1) * m * n],
                &vec![0.0; n * n],
                m,
                n,
            )?);
        }
        Ok(vec![da])
    })?
    .with_graph_backward(move |g| qr_graph(&ac, g, true));
    let ac = a.clone();
    let r = Tensor::operation(rdata.clone(), rs, vec![a.clone()], move |g| {
        let mut da = Vec::with_capacity(count * m * n);
        for b in 0..count {
            da.extend(qr_vjp(
                &qdata[b * m * n..(b + 1) * m * n],
                &rdata[b * n * n..(b + 1) * n * n],
                &vec![0.0; m * n],
                &g[b * n * n..(b + 1) * n * n],
                m,
                n,
            )?);
        }
        Ok(vec![da])
    })?
    .with_graph_backward(move |g| qr_graph(&ac, g, false));
    Ok((q, r))
}

fn jacobi_eigh(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut matrix = a.to_vec();
    let mut vectors = eye(n);
    let scale = a.iter().fold(0.0f64, |s, x| s.max(x.abs()));
    let tolerance = 16.0 * f64::EPSILON * scale;
    let iterations = n
        .checked_mul(n)
        .and_then(|s| s.checked_mul(100))
        .ok_or_else(|| argument("eigendecomposition iteration budget overflow"))?;
    let mut converged = n < 2;
    for _ in 0..iterations {
        let mut p = 0;
        let mut q = 0;
        let mut maximum = 0.0f64;
        for i in 0..n {
            for j in i + 1..n {
                if matrix[i * n + j].abs() > maximum {
                    maximum = matrix[i * n + j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if maximum <= tolerance {
            converged = true;
            break;
        }
        let off = matrix[p * n + q];
        let tau = (matrix[q * n + q] - matrix[p * n + p]) / (2.0 * off);
        let t = tau.signum() / (tau.abs() + 1.0f64.hypot(tau));
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        matrix[p * n + p] -= t * off;
        matrix[q * n + q] += t * off;
        matrix[p * n + q] = 0.0;
        matrix[q * n + p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let x = matrix[k * n + p];
                let y = matrix[k * n + q];
                matrix[k * n + p] = c * x - s * y;
                matrix[p * n + k] = matrix[k * n + p];
                matrix[k * n + q] = s * x + c * y;
                matrix[q * n + k] = matrix[k * n + q];
            }
            let x = vectors[k * n + p];
            let y = vectors[k * n + q];
            vectors[k * n + p] = c * x - s * y;
            vectors[k * n + q] = s * x + c * y;
        }
    }
    if !converged {
        return Err(argument("symmetric eigendecomposition did not converge"));
    }
    finite(&matrix)?;
    finite(&vectors)?;
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| matrix[i * n + i].total_cmp(&matrix[j * n + j]));
    let values = order.iter().map(|&i| matrix[i * n + i]).collect();
    let mut sorted = vec![0.0; n * n];
    for (j, &source) in order.iter().enumerate() {
        let largest = (0..n)
            .max_by(|&i, &k| {
                vectors[i * n + source]
                    .abs()
                    .total_cmp(&vectors[k * n + source].abs())
            })
            .expect("nonempty eigenvector");
        let sign = if vectors[largest * n + source] < 0.0 {
            -1.0
        } else {
            1.0
        };
        for i in 0..n {
            sorted[i * n + j] = sign * vectors[i * n + source];
        }
    }
    Ok((values, sorted))
}

fn eigengaps(values: &[f64], n: usize, dtype: DType) -> Result<()> {
    let eps = dtype.epsilon().expect("floating dtype");
    for b in values.chunks(n.max(1)) {
        let scale = b.iter().fold(0.0f64, |s, x| s.max(x.abs()));
        for i in 1..b.len() {
            if b[i] - b[i - 1] <= 8.0 * eps * scale {
                return Err(Error::Autograd(
                    "eigenvector derivatives require separated eigenvalues".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Real symmetric eigendecomposition with ascending eigenvalues and column
/// eigenvectors. The largest-magnitude component of each eigenvector is made
/// nonnegative; this deterministic sign convention may differ from LAPACK.
/// Eigenvector derivatives require separated eigenvalues. Both derivative rules
/// treat the input as symmetric; nonsymmetric inputs are rejected explicitly.
pub fn eigh(a: &Tensor) -> Result<(Tensor, Tensor)> {
    let (batch, n, _) = matrix_shape(a, true)?;
    let count = checked_size(&batch)?;
    let data = a.data();
    let mut values = Vec::with_capacity(count * n);
    let mut vectors = Vec::with_capacity(data.len());
    for b in 0..count {
        let matrix = &data[b * n * n..(b + 1) * n * n];
        symmetric(matrix, n, a.dtype())?;
        let (w, v) = jacobi_eigh(matrix, n)?;
        values.extend(w);
        vectors.extend(v);
    }
    let mut shape = batch;
    shape.push(n);
    let ac = a.clone();
    let saved_v = vectors.clone();
    let w = Tensor::operation(values.clone(), shape, vec![a.clone()], move |g| {
        let mut da = vec![0.0; saved_v.len()];
        for b in 0..count {
            for i in 0..n {
                for j in 0..n {
                    da[b * n * n + i * n + j] = (0..n)
                        .map(|k| {
                            saved_v[b * n * n + i * n + k]
                                * g[b * n + k]
                                * saved_v[b * n * n + j * n + k]
                        })
                        .sum();
                }
            }
        }
        Ok(vec![da])
    })?
    .with_graph_backward(move |g| {
        let (_, v) = eigh(&ac)?;
        Ok(vec![
            v.mul(&g.unsqueeze(-2)?)?
                .matmul(&v.transpose_dim(-2, -1)?)?,
        ])
    });
    let ac = a.clone();
    let dtype = a.dtype();
    let v = Tensor::operation(vectors.clone(), a.shape(), vec![a.clone()], move |g| {
        eigengaps(&values, n, dtype)?;
        let mut da = Vec::with_capacity(vectors.len());
        for b in 0..count {
            let v = &vectors[b * n * n..(b + 1) * n * n];
            let mut projected = mm(&transpose(v, n, n), &g[b * n * n..(b + 1) * n * n], n, n, n);
            for i in 0..n {
                for j in 0..n {
                    projected[i * n + j] = if i == j {
                        0.0
                    } else {
                        projected[i * n + j] / (values[b * n + j] - values[b * n + i])
                    };
                }
            }
            let raw = mm(&mm(v, &projected, n, n, n), &transpose(v, n, n), n, n, n);
            for i in 0..n {
                for j in 0..n {
                    da.push(0.5 * (raw[i * n + j] + raw[j * n + i]));
                }
            }
        }
        Ok(vec![da])
    })?
    .with_graph_backward(move |g| {
        let (w, v) = eigh(&ac)?;
        eigengaps(&w.data(), n, ac.dtype())?;
        let identity = Tensor::eye(n, ac.dtype())?;
        let inverse_gap = w
            .unsqueeze(-2)?
            .sub(&w.unsqueeze(-1)?)?
            .add(&identity)?
            .reciprocal()?
            .mul(&identity.neg()?.add_scalar(1.0)?)?;
        let vt = v.transpose_dim(-2, -1)?;
        let raw = v.matmul(&vt.matmul(g)?.mul(&inverse_gap)?)?.matmul(&vt)?;
        Ok(vec![raw.add(&raw.transpose_dim(-2, -1)?)?.scale(0.5)?])
    });
    Ok((w, v))
}

/// Eigenvalues of a real symmetric matrix, in ascending order.
pub fn eigvalsh(a: &Tensor) -> Result<Tensor> {
    Ok(eigh(a)?.0)
}
