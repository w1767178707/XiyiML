//! Explicit partial-pivoted LU and factor reuse on the CPU.
use super::*;

/// Packed factors and one-based row-swap indices (`A = P L U`).
#[derive(Clone, Debug)]
pub struct LuFactorization {
    pub lu: Tensor,
    pub pivots: Tensor,
}

/// LU diagnostics. `info` is I64 with the matrix batch shape; a positive entry
/// identifies the first exactly zero U diagonal (one-based), and zero is success.
#[derive(Clone, Debug)]
pub struct LuFactorizationEx {
    pub lu: Tensor,
    pub pivots: Tensor,
    pub info: Tensor,
}

/// Unpacked factors satisfying `A = P.matmul(L).matmul(U)`.
#[derive(Clone, Debug)]
pub struct LuDecomposition {
    pub p: Tensor,
    pub l: Tensor,
    pub u: Tensor,
}

fn shape(a: &Tensor, square: bool) -> Result<(Vec<usize>, usize, usize)> {
    if !matches!(a.dtype(), DType::F32 | DType::F64) {
        return Err(argument("explicit LU requires F32 or F64"));
    }
    matrix_shape(a, square)
}

fn singular_backward() -> Error {
    Error::Autograd("LU factor backward is undefined at an exactly zero pivot".into())
}

fn factor_impl(a: &Tensor, check_errors: bool) -> Result<LuFactorizationEx> {
    let (batch, m, n) = shape(a, false)?;
    let count = checked_size(&batch)?;
    let k = m.min(n);
    let mut pivot_shape = batch.clone();
    pivot_shape.push(k);
    checked_size(&pivot_shape)?;
    let mut pivot_values = Vec::with_capacity(checked_size(&pivot_shape)?);
    let mut info_values = Vec::with_capacity(count);
    // Empty matrices have identity factorization and no row swaps. Do not
    // enumerate an enormous number of empty matrices merely to copy no data.
    if a.numel() == 0 {
        let lu = a.copy();
        return Ok(LuFactorizationEx {
            lu,
            pivots: Tensor::from_i64(vec![0; checked_size(&pivot_shape)?], pivot_shape)?,
            info: Tensor::from_i64(vec![0; count], batch)?,
        });
    }
    let flattened = a.reshape(&[count, m, n])?;
    let mut factors = Vec::with_capacity(count);
    for b in 0..count {
        let mut matrix = flattened.select(0, b as isize)?;
        let mut info = 0;
        for column in 0..k {
            let values = matrix.data();
            let mut pivot = column;
            for row in column + 1..m {
                if values[row * n + column].abs() > values[pivot * n + column].abs() {
                    pivot = row;
                }
            }
            pivot_values.push((pivot + 1) as i64);
            if pivot != column {
                let mut rows = (0..m).collect::<Vec<_>>();
                rows.swap(column, pivot);
                matrix = matrix.index_select(0, &rows)?;
            }
            if values[pivot * n + column] == 0. {
                if info == 0 {
                    info = column as i64 + 1;
                }
                continue;
            }
            let remaining = m - column - 1;
            if remaining == 0 {
                continue;
            }
            // Fixed-pivot elimination is built from Tensor operations, so its
            // exact analytic chain rule works for rectangular matrices too.
            let upper = matrix.narrow(0, 0, column + 1)?;
            let tail = matrix.narrow(0, column + 1, remaining)?;
            let diagonal = matrix
                .select(0, column as isize)?
                .select(0, column as isize)?;
            let multipliers = tail.narrow(1, column, 1)?.div(&diagonal)?;
            let right = tail.narrow(1, column + 1, n - column - 1)?.sub(
                &multipliers.matmul(&matrix.narrow(0, column, 1)?.narrow(
                    1,
                    column + 1,
                    n - column - 1,
                )?)?,
            )?;
            let tail = Tensor::concat(&[tail.narrow(1, 0, column)?, multipliers, right], 1)?;
            matrix = Tensor::concat(&[upper, tail], 0)?;
            finite(&matrix.data())?;
        }
        info_values.push(info);
        factors.push(matrix);
    }
    if check_errors && info_values.iter().any(|&i| i != 0) {
        return Err(argument(
            "LU factorization encountered an exactly zero pivot",
        ));
    }
    let mut lu = Tensor::stack(&factors, 0)?.reshape(&a.shape())?;
    if info_values.iter().any(|&i| i != 0) {
        // Skipping a zero-column division gives valid LAPACK-style diagnostic
        // factors, but it is not a derivative convention at rank loss.
        lu = Tensor::operation_with_dtype(
            lu.data(),
            lu.shape(),
            a.dtype(),
            vec![a.clone()],
            |_| Err(singular_backward()),
        )?
        .with_graph_backward(|_| Err(singular_backward()));
    }
    Ok(LuFactorizationEx {
        lu,
        pivots: Tensor::from_i64(pivot_values, pivot_shape)?,
        info: Tensor::from_i64(info_values, batch)?,
    })
}

/// Partial-pivoted LU of F32/F64 matrices, including rectangular and batched
/// inputs. Pivots are one-based I64 indices. Exactly zero pivots are errors.
/// First and higher derivatives follow the fixed-pivot elimination graph;
/// changing pivot choices is discrete. No unpivoted or complex CPU path exists.
/// The reference graph stores elimination intermediates, not a fused LAPACK tape.
pub fn lu_factor(a: &Tensor) -> Result<LuFactorization> {
    let result = lu_factor_ex(a, true)?;
    Ok(LuFactorization {
        lu: result.lu,
        pivots: result.pivots,
    })
}

/// Partial-pivoted LU with per-matrix I64 diagnostics. With `check_errors=false`,
/// exactly zero pivots are reported rather than rejected. Backward through any
/// such factorization explicitly errors; nonfinite inputs/results always error.
pub fn lu_factor_ex(a: &Tensor, check_errors: bool) -> Result<LuFactorizationEx> {
    let _profile = crate::profiler::record_operation("linalg::lu_factor", &[a]);
    crate::amp::disabled(|| factor_impl(a, check_errors))
}

fn permutations(pivots: &Tensor, batch: &[usize], m: usize, k: usize) -> Result<Vec<Vec<usize>>> {
    let mut expected = batch.to_vec();
    expected.push(k);
    if pivots.dtype() != DType::I64 || pivots.shape() != expected {
        return Err(argument(
            "LU pivots must be I64 with batch shape followed by min(m,n)",
        ));
    }
    let values = pivots.data_i64()?;
    let count = checked_size(batch)?;
    checked_size(&[count, m])?;
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut result = Vec::with_capacity(count);
    for b in 0..count {
        let mut permutation = (0..m).collect::<Vec<_>>();
        for i in 0..k {
            let pivot = values[b * k + i];
            if pivot <= i as i64 || pivot as u128 > m as u128 {
                return Err(argument(
                    "LU pivot must be a one-based row index at or below its step",
                ));
            }
            permutation.swap(i, pivot as usize - 1);
        }
        result.push(permutation);
    }
    Ok(result)
}

fn triangular_factors(lu: &Tensor, m: usize, n: usize) -> Result<(Tensor, Tensor)> {
    let k = m.min(n);
    if lu.numel() == 0 {
        return Ok((
            lu.narrow(lu.ndim() - 1, 0, k)?.tril(-1)?,
            lu.narrow(lu.ndim() - 2, 0, k)?.triu(0)?,
        ));
    }
    let mut unit = vec![0.; checked_size(&[m, k])?];
    for i in 0..k {
        unit[i * k + i] = 1.;
    }
    let l = lu
        .narrow(lu.ndim() - 1, 0, k)?
        .tril(-1)?
        .add(&Tensor::new_with_dtype(unit, vec![m, k], lu.dtype())?)?;
    let u = lu.narrow(lu.ndim() - 2, 0, k)?.triu(0)?;
    Ok((l, u))
}

/// Unpack packed factors into P (m*m), L (m*k), and U (k*n), where k=min(m,n).
/// P is constant metadata, while L/U preserve gradients into packed storage.
/// Inputs and pivot batches must match exactly; pivots are validated even when
/// no solve is requested. This always returns all three dense factors.
pub fn lu_unpack(lu: &Tensor, pivots: &Tensor) -> Result<LuDecomposition> {
    let _profile = crate::profiler::record_operation("linalg::lu_unpack", &[lu, pivots]);
    let (batch, m, n) = shape(lu, false)?;
    let mut pshape = batch.clone();
    pshape.extend([m, m]);
    let mut values = vec![0.; checked_size(&pshape)?];
    let permutations = permutations(pivots, &batch, m, m.min(n))?;
    for (b, permutation) in permutations.iter().enumerate() {
        for (row, &original) in permutation.iter().enumerate() {
            values[b * m * m + original * m + row] = 1.;
        }
    }
    let (l, u) = triangular_factors(lu, m, n)?;
    Ok(LuDecomposition {
        p: Tensor::new_with_dtype(values, pshape, lu.dtype())?,
        l,
        u,
    })
}

/// Compute explicit P, L, U with the same fixed-pivot derivatives as `lu_factor`.
pub fn lu(a: &Tensor) -> Result<LuDecomposition> {
    let packed = lu_factor(a)?;
    lu_unpack(&packed.lu, &packed.pivots)
}

fn permute_rhs(
    b: &Tensor,
    permutations: &[Vec<usize>],
    lu_batch: &[usize],
    batch: &[usize],
    inverse: bool,
) -> Result<Tensor> {
    let shape = b.shape();
    let n = shape[b.ndim() - 2];
    let columns = shape[b.ndim() - 1];
    let mut indices = Vec::with_capacity(b.numel());
    if b.numel() != 0 {
        for index in 0..checked_size(batch)? {
            let permutation = &permutations[batch_map(index, batch, lu_batch)];
            let mut rows = permutation.clone();
            if inverse {
                for (i, &row) in permutation.iter().enumerate() {
                    rows[row] = i;
                }
            }
            for row in rows.into_iter().take(n) {
                indices.extend(std::iter::repeat_n(row as i64, columns));
            }
        }
    }
    b.gather(-2, &Tensor::from_i64(indices, shape)?)
}

fn solve_impl(
    lu: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    left: bool,
    adjoint: bool,
) -> Result<Tensor> {
    let (abatch, n, _) = shape(lu, true)?;
    if b.ndim() < 2 || b.dtype() != lu.dtype() {
        return Err(argument(
            "LU solve requires a matrix RHS with the same F32/F64 dtype",
        ));
    }
    if b.shape()[b.ndim() - if left { 2 } else { 1 }] != n {
        return Err(Error::InvalidShape(
            "LU solve RHS matrix dimensions differ".into(),
        ));
    }
    finite(&b.data())?;
    if lu.diagonal(0, -2, -1)?.data().contains(&0.) {
        return Err(argument("LU solve has an exactly zero U diagonal"));
    }
    let permutations = permutations(pivots, &abatch, n, n)?;
    if !left {
        return solve_impl(lu, pivots, &b.transpose_dim(-2, -1)?, true, !adjoint)?
            .transpose_dim(-2, -1);
    }
    let bshape = b.shape();
    let batch = broadcast(&abatch, &bshape[..b.ndim() - 2])?;
    let mut expanded = batch.clone();
    expanded.extend([n, bshape[b.ndim() - 1]]);
    checked_size(&expanded)?;
    if checked_size(&expanded)? == 0 {
        let ac = lu.clone();
        let bc = b.clone();
        let alen = lu.numel();
        let blen = b.numel();
        return Tensor::operation_with_dtype(
            Vec::new(),
            expanded,
            lu.dtype(),
            vec![lu.clone(), b.clone()],
            move |_| Ok(vec![vec![0.; alen], vec![0.; blen]]),
        )
        .map(|out| out.with_graph_backward(move |_| Ok(vec![ac.scale(0.)?, bc.scale(0.)?])));
    }
    let b = b.expand(&expanded)?;
    let (l, u) = triangular_factors(lu, n, n)?;
    if adjoint {
        let intermediate = solve_triangular(&u.transpose_dim(-2, -1)?, &b, false, true, false)?;
        let result = solve_triangular(&l.transpose_dim(-2, -1)?, &intermediate, true, true, true)?;
        permute_rhs(&result, &permutations, &abatch, &batch, true)
    } else {
        let b = permute_rhs(&b, &permutations, &abatch, &batch, false)?;
        let intermediate = solve_triangular(&l, &b, false, true, true)?;
        solve_triangular(&u, &intermediate, true, true, false)
    }
}

/// Reuse square nonsingular packed LU for a matrix RHS, with batch broadcasting.
/// `left=false` solves X*A=B; `adjoint=true` replaces real A by its transpose.
/// The factors are used by triangular substitution, without reconstructing or
/// refactorizing A. Fixed pivots are metadata; LU and B have higher-order VJPs.
pub fn lu_solve(
    lu: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    left: bool,
    adjoint: bool,
) -> Result<Tensor> {
    let _profile = crate::profiler::record_operation("linalg::lu_solve", &[lu, pivots, b]);
    crate::amp::disabled(|| solve_impl(lu, pivots, b, left, adjoint))
}
