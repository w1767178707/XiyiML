//! Packed Householder operators and checked linear-algebra diagnostics.
use super::*;

#[derive(Clone, Debug)]
pub struct GeqrfResult {
    pub reflectors: Tensor,
    pub tau: Tensor,
}

/// A numerical result and one-based I64 failure diagnostics (zero is success).
#[derive(Clone, Debug)]
pub struct LinalgExResult {
    pub result: Tensor,
    pub info: Tensor,
}

fn real_shape(a: &Tensor, square: bool) -> Result<(Vec<usize>, usize, usize)> {
    if !matches!(a.dtype(), DType::F32 | DType::F64) {
        return Err(argument(
            "Householder/diagnostic linear algebra requires F32 or F64",
        ));
    }
    matrix_shape(a, square)
}
fn unsupported(
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
    parents: Vec<Tensor>,
    message: &'static str,
) -> Result<Tensor> {
    Tensor::operation_with_dtype(data, shape, dtype, parents, move |_| {
        Err(Error::Autograd(message.into()))
    })
    .map(|x| x.with_graph_backward(move |_| Err(Error::Autograd(message.into()))))
}
fn anchored(data: Vec<f64>, shape: Vec<usize>, parents: &[Tensor]) -> Result<Tensor> {
    let numerical = parents.iter().map(Tensor::numel).collect::<Vec<_>>();
    let graph = parents.to_vec();
    Tensor::operation_with_dtype(
        data,
        shape,
        parents[0].dtype(),
        parents.to_vec(),
        move |_| Ok(numerical.iter().map(|&n| vec![0.; n]).collect()),
    )
    .map(|out| out.with_graph_backward(move |_| graph.iter().map(Tensor::zeros_like).collect()))
}
fn with_anchor(c: &Tensor, a: &Tensor, tau: &Tensor) -> Result<Tensor> {
    let sizes = [a.numel(), tau.numel()];
    let ac = a.clone();
    let tc = tau.clone();
    Tensor::operation_with_dtype(
        c.data(),
        c.shape(),
        c.dtype(),
        vec![a.clone(), tau.clone(), c.clone()],
        move |g| Ok(vec![vec![0.; sizes[0]], vec![0.; sizes[1]], g.to_vec()]),
    )
    .map(|out| {
        out.with_graph_backward(move |g| Ok(vec![ac.zeros_like()?, tc.zeros_like()?, g.clone()]))
    })
}

/// LAPACK-style packed real QR: upper triangle stores R, strict lower columns
/// store Householder tails with implicit unit diagonal. Like native geqrf,
/// packed-factor backward is explicitly unsupported; use qr for differentiable QR.
pub fn geqrf(a: &Tensor) -> Result<GeqrfResult> {
    let _profile = crate::profiler::record_operation("linalg::geqrf", &[a]);
    crate::amp::disabled(|| {
        let (batch, m, n) = real_shape(a, false)?;
        let k = m.min(n);
        let batches = checked_size(&batch)?;
        let mut tau_shape = batch;
        tau_shape.push(k);
        let mut values = a.data();
        let mut tau = vec![0.; checked_size(&tau_shape)?];
        if a.numel() != 0 {
            for b in 0..batches {
                let matrix = &mut values[b * m * n..(b + 1) * m * n];
                for j in 0..k {
                    let alpha = matrix[j * n + j];
                    let tail = (j + 1..m).fold(0_f64, |norm, i| norm.hypot(matrix[i * n + j]));
                    if tail == 0. {
                        continue;
                    }
                    let beta = -alpha.hypot(tail).copysign(alpha);
                    let ratio = alpha / beta;
                    let t = 1. - ratio;
                    tau[b * k + j] = t;
                    for i in j + 1..m {
                        matrix[i * n + j] = (matrix[i * n + j] / beta) / (ratio - 1.);
                    }
                    matrix[j * n + j] = beta;
                    for c in j + 1..n {
                        let mut w = matrix[j * n + c];
                        for i in j + 1..m {
                            w += matrix[i * n + j] * matrix[i * n + c];
                        }
                        w *= t;
                        matrix[j * n + c] -= w;
                        for i in j + 1..m {
                            matrix[i * n + c] -= matrix[i * n + j] * w;
                        }
                    }
                }
            }
        }
        finite(&values)?;
        finite(&tau)?;
        let message = "geqrf packed-factor backward is not implemented; use differentiable qr";
        let reflectors = unsupported(values, a.shape(), a.dtype(), vec![a.clone()], message)?;
        let tau = unsupported(tau, tau_shape, a.dtype(), vec![a.clone()], message)?;
        finite(&reflectors.data())?;
        finite(&tau.data())?;
        Ok(GeqrfResult { reflectors, tau })
    })
}

fn reflector_shape(a: &Tensor, tau: &Tensor) -> Result<(Vec<usize>, usize, usize, usize)> {
    let (batch, m, n) = real_shape(a, false)?;
    if tau.dtype() != a.dtype()
        || tau.ndim() != batch.len() + 1
        || tau.shape()[..batch.len()] != batch
    {
        return Err(argument(
            "Householder tau must have the same dtype and exact matrix batch shape",
        ));
    }
    finite(&tau.data())?;
    let k = tau.shape()[tau.ndim() - 1];
    if k > m.min(n) {
        return Err(argument("too many Householder coefficients"));
    }
    Ok((batch, m, n, k))
}
fn vector(a: &Tensor, m: usize, i: usize) -> Result<Tensor> {
    Tensor::concat(
        &[
            Tensor::full(&[i, 1], 0., a.dtype())?,
            Tensor::full(&[1, 1], 1., a.dtype())?,
            a.narrow(0, i + 1, m - i - 1)?
                .select(1, i as isize)?
                .unsqueeze(1)?,
        ],
        0,
    )
}
fn apply(a: &Tensor, tau: &Tensor, c: &Tensor, left: bool, transposed: bool) -> Result<Tensor> {
    let mut out = with_anchor(c, a, tau)?;
    let m = a.shape()[0];
    let k = tau.numel();
    for step in 0..k {
        let i = if left == transposed {
            step
        } else {
            k - 1 - step
        };
        let v = vector(a, m, i)?;
        let t = tau.select(0, i as isize)?;
        let update = if left {
            v.matmul(&v.transpose(0, 1)?.matmul(&out)?)?
        } else {
            out.matmul(&v)?.matmul(&v.transpose(0, 1)?)?
        };
        out = out.sub(&update.mul(&t)?)?;
    }
    finite(&out.data())?;
    Ok(out)
}

/// First n columns of H0*...*H(k-1), with H=I-tau*v*v^T. Requires m>=n>=k.
/// Parameters are independent: the explicit polynomial graph also supplies
/// derivatives where native's inverse-based formula is singular.
pub fn householder_product(a: &Tensor, tau: &Tensor) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("linalg::householder_product", &[a, tau]);
    crate::amp::disabled(|| {
        let (batch, m, n, k) = reflector_shape(a, tau)?;
        if m < n {
            return Err(argument("householder_product requires rows >= columns"));
        }
        let count = checked_size(&batch)?;
        if a.numel() == 0 {
            return anchored(vec![], a.shape(), &[a.clone(), tau.clone()]);
        }
        let mut identity = vec![0.; checked_size(&[m, n])?];
        for i in 0..n {
            identity[i * n + i] = 1.;
        }
        let identity = Tensor::new_with_dtype(identity, vec![m, n], a.dtype())?;
        let a = a.reshape(&[count, m, n])?;
        let tau = tau.reshape(&[count, k])?;
        let mut result = Vec::with_capacity(count);
        for b in 0..count {
            result.push(apply(
                &a.select(0, b as isize)?,
                &tau.select(0, b as isize)?,
                &identity,
                true,
                false,
            )?);
        }
        let mut output = batch;
        output.extend([m, n]);
        Tensor::stack(&result, 0)?.reshape(&output)
    })
}

/// Apply packed Householder matrices without constructing full square Q.
/// A/tau have the same batch; other may broadcast with that batch. Both packed
/// reflectors and tau are differentiable independently, including higher orders.
pub fn ormqr(
    a: &Tensor,
    tau: &Tensor,
    other: &Tensor,
    left: bool,
    transposed: bool,
) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("linalg::ormqr", &[a, tau, other]);
    crate::amp::disabled(|| {
        let (abatch, m, n, k) = reflector_shape(a, tau)?;
        let (bbatch, r, c) = real_shape(other, false)?;
        if other.dtype() != a.dtype() || (if left { r } else { c }) != m {
            return Err(argument("ormqr operand dtype or matrix dimension differs"));
        }
        let batch = broadcast(&abatch, &bbatch)?;
        let count = checked_size(&batch)?;
        let mut ashape = batch.clone();
        ashape.extend([m, n]);
        let mut tshape = batch.clone();
        tshape.push(k);
        let mut shape = batch.clone();
        shape.extend([r, c]);
        checked_size(&shape)?;
        let a = a.expand(&ashape)?;
        let tau = tau.expand(&tshape)?;
        let other = other.expand(&shape)?;
        if other.numel() == 0 {
            return with_anchor(&other, &a, &tau);
        }
        let a = a.reshape(&[count, m, n])?;
        let tau = tau.reshape(&[count, k])?;
        let other = other.reshape(&[count, r, c])?;
        let mut result = Vec::with_capacity(count);
        for b in 0..count {
            result.push(apply(
                &a.select(0, b as isize)?,
                &tau.select(0, b as isize)?,
                &other.select(0, b as isize)?,
                left,
                transposed,
            )?);
        }
        Tensor::stack(&result, 0)?.reshape(&shape)
    })
}

fn solve_ex_impl(a: &Tensor, b: &Tensor, left: bool, check_errors: bool) -> Result<LinalgExResult> {
    let (abatch, n, _) = real_shape(a, true)?;
    if b.dtype() != a.dtype() || b.ndim() == 0 {
        return Err(argument("solve_ex RHS dtype/rank differs"));
    }
    finite(&b.data())?;
    let bs = b.shape();
    let as_ = a.shape();
    let vector = bs.len() == 1 || bs == as_[..as_.len() - 1];
    if vector && !left {
        return Err(argument("right solve_ex requires a matrix RHS"));
    }
    let (bbatch, rows, cols) = if vector {
        if bs.last() != Some(&n) {
            return Err(argument("solve_ex vector length differs"));
        }
        (bs[..bs.len() - 1].to_vec(), n, 1)
    } else {
        if bs.len() < 2 || bs[bs.len() - if left { 2 } else { 1 }] != n {
            return Err(argument("solve_ex matrix dimensions differ"));
        }
        (
            bs[..bs.len() - 2].to_vec(),
            bs[bs.len() - 2],
            bs[bs.len() - 1],
        )
    };
    let batch = broadcast(&abatch, &bbatch)?;
    let count = checked_size(&batch)?;
    let mut ashape = batch.clone();
    ashape.extend([n, n]);
    let mut bshape = batch.clone();
    bshape.extend([rows, cols]);
    let mut output = batch.clone();
    output.push(rows);
    if !vector {
        output.push(cols);
    }
    checked_size(&output)?;
    let ae = a.expand(&ashape)?;
    let be = if vector {
        let mut s = batch.clone();
        s.push(n);
        b.expand(&s)?.reshape(&bshape)?
    } else {
        b.expand(&bshape)?
    };
    let diag = crate::no_grad(|| super::lu_factor_ex(a, false))?.info;
    let infos = diag.data_i64()?;
    if check_errors && infos.iter().any(|&x| x != 0) {
        return Err(argument("solve_ex encountered a zero LU pivot"));
    }
    let af = ae.reshape(&[count, n, n])?;
    let bf = be.reshape(&[count, rows, cols])?;
    let mut pieces = Vec::with_capacity(count);
    for index in 0..count {
        let info = infos[batch_map(index, &batch, &abatch)];
        let aa = af.select(0, index as isize)?;
        let bb = bf.select(0, index as isize)?;
        pieces.push(if info != 0 {
            Tensor::full(&[rows, cols], f64::NAN, a.dtype())?
        } else if left {
            super::solve(&aa, &bb)?
        } else {
            super::solve(&aa.transpose(0, 1)?, &bb.transpose(0, 1)?)?.transpose(0, 1)?
        });
    }
    let result = if count == 0 {
        anchored(vec![], output.clone(), &[a.clone(), b.clone()])?
    } else {
        Tensor::stack(&pieces, 0)?.reshape(&output)?
    };
    let result = if infos.iter().any(|&x| x != 0) {
        unsupported(
            result.data(),
            output,
            a.dtype(),
            vec![a.clone(), b.clone()],
            "solve_ex backward rejects batches with failed diagnostics",
        )?
    } else {
        result
    };
    Ok(LinalgExResult { result, info: diag })
}
/// Non-throwing singular-system diagnostics. info retains A's original batch
/// shape, while result broadcasts A and B, matching the CPU reference.
/// Failed systems return all-NaN placeholders; native's failure outputs are not
/// reproducible contracts. Any failed batch rejects backward. A vector RHS is
/// permitted only for left solving, using the existing solve vector convention.
pub fn solve_ex(a: &Tensor, b: &Tensor, left: bool, check_errors: bool) -> Result<LinalgExResult> {
    let _profile = crate::profiler::record_operation("linalg::solve_ex", &[a, b]);
    crate::amp::disabled(|| solve_ex_impl(a, b, left, check_errors))
}
pub fn inv_ex(a: &Tensor, check_errors: bool) -> Result<LinalgExResult> {
    let _profile = crate::profiler::record_operation("linalg::inv_ex", &[a]);
    let (batch, n, _) = real_shape(a, true)?;
    if a.numel() == 0 {
        return Ok(LinalgExResult {
            result: anchored(vec![], a.shape(), std::slice::from_ref(a))?,
            info: Tensor::from_i64(vec![0; checked_size(&batch)?], batch)?,
        });
    }
    let identity = Tensor::eye(n, a.dtype())?;
    // An explicit batch singleton prevents a square identity being interpreted
    // as the existing convenience API's batched vector RHS.
    let mut shape = vec![1; a.ndim() - 2];
    shape.extend([n, n]);
    solve_ex(a, &identity.reshape(&shape)?, true, check_errors)
}

fn selected_symmetric(a: &Tensor, upper: bool) -> Result<Tensor> {
    let off = if upper { a.triu(1)? } else { a.tril(-1)? };
    off.add(&off.transpose_dim(-2, -1)?)?
        .add(&a.diagonal(0, -2, -1)?.diag_embed(0, -2, -1)?)
}
fn cholesky_ex_impl(a: &Tensor, upper: bool, check_errors: bool) -> Result<LinalgExResult> {
    let (batch, n, _) = real_shape(a, true)?;
    let count = checked_size(&batch)?;
    let symmetric = selected_symmetric(a, upper)?;
    let values = symmetric.data();
    let mut lower = vec![0.; values.len()];
    let mut infos = vec![0; count];
    for (index, info) in infos.iter_mut().enumerate() {
        let input = &values[index * n * n..(index + 1) * n * n];
        let l = &mut lower[index * n * n..(index + 1) * n * n];
        'rows: for i in 0..n {
            for j in 0..=i {
                let value =
                    input[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
                if i == j {
                    if value <= 0. {
                        l[i * n + j] = value;
                        *info = i as i64 + 1;
                        break 'rows;
                    }
                    l[i * n + j] = value.sqrt();
                } else {
                    l[i * n + j] = value / l[j * n + j];
                }
            }
        }
    }
    finite(&lower)?;
    let failed = infos.iter().any(|&x| x != 0);
    if failed && check_errors {
        return Err(argument("cholesky_ex found a nonpositive leading minor"));
    }
    let result = if failed {
        let data = if upper {
            (0..count)
                .flat_map(|i| transpose(&lower[i * n * n..(i + 1) * n * n], n, n))
                .collect()
        } else {
            lower
        };
        unsupported(
            data,
            a.shape(),
            a.dtype(),
            vec![a.clone()],
            "cholesky_ex backward rejects batches with failed diagnostics",
        )?
    } else if a.numel() == 0 {
        anchored(vec![], a.shape(), std::slice::from_ref(a))?
    } else {
        super::cholesky(&symmetric, upper)?
    };
    Ok(LinalgExResult {
        result,
        info: Tensor::from_i64(infos, batch)?,
    })
}
/// Cholesky diagnostics based on the selected triangle. Successful derivatives
/// are the mathematical selected-triangle projection (ignored entries get zero),
/// unlike native's symmetric extension when an unconstrained leaf is supplied.
/// Failure returns our zero-filled partial factor, not unspecified LAPACK bytes.
pub fn cholesky_ex(a: &Tensor, upper: bool, check_errors: bool) -> Result<LinalgExResult> {
    let _profile = crate::profiler::record_operation("linalg::cholesky_ex", &[a]);
    crate::amp::disabled(|| cholesky_ex_impl(a, upper, check_errors))
}
