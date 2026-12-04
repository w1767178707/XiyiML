//! Differentiable real matrix functions and triangular systems.
use super::{
    argument, batch_map, broadcast, checked_size, finite, inv, matrix_shape, solve, sum_to,
};
use crate::{DType, Error, Result, Tensor};

fn transpose(a: &Tensor) -> Result<Tensor> {
    a.transpose_dim(-2, -1)
}

fn checked_output(a: Tensor, dtype: DType) -> Result<Tensor> {
    finite(&a.data())?;
    let a = a.to_dtype(dtype)?;
    finite(&a.data())?;
    Ok(a)
}

/// Matrix exponential of real square matrices, including broadcast-free batches.
/// Uses scaling and squaring with a degree-13 Padé approximant. F32 inputs use
/// F64 intermediates and are cast back at the end. The arithmetic graph supports
/// higher derivatives. Nonfinite inputs/results are rejected; extreme norms may
/// still suffer the usual scaling/squaring loss of accuracy.
pub fn matrix_exp(a: &Tensor) -> Result<Tensor> {
    let (batch, n, _) = matrix_shape(a, true)?;
    let dtype = a.dtype();
    let a = a.to_dtype(DType::F64)?;
    let identity = Tensor::eye(n, DType::F64)?.expand(&a.shape())?;
    if a.numel() == 0 {
        return a.add(&identity)?.to_dtype(dtype);
    }
    if !batch.is_empty() {
        // Independent scaling preserves small matrices in a batch containing a
        // large-norm member; a single maximum scale can erase their low bits.
        let batches = checked_size(&batch)?;
        let flat = a.reshape(&[batches, n, n])?;
        let mut results = Vec::with_capacity(batches);
        for i in 0..batches {
            results.push(matrix_exp(&flat.select(0, i as isize)?)?);
        }
        return checked_output(Tensor::stack(&results, 0)?.reshape(&a.shape())?, dtype);
    }
    // Evaluate the one-norm in log space to avoid overflowing its column sums.
    let data = a.data();
    let mut log_norm = f64::NEG_INFINITY;
    for matrix in data.chunks_exact(n * n) {
        for c in 0..n {
            let max = (0..n).map(|r| matrix[r * n + c].abs()).fold(0.0, f64::max);
            if max != 0.0 {
                let sum: f64 = (0..n).map(|r| matrix[r * n + c].abs() / max).sum();
                log_norm = log_norm.max(max.log2() + sum.log2());
            }
        }
    }
    let squarings = (log_norm - 5.371_920_351_148_152_f64.log2())
        .ceil()
        .max(0.0) as i32;
    if squarings > 1074 {
        return Err(argument(
            "matrix exponential scaling exceeds floating range",
        ));
    }
    let a = a.scale(2.0_f64.powi(-squarings))?;
    let a2 = a.matmul(&a)?;
    let a4 = a2.matmul(&a2)?;
    let a6 = a4.matmul(&a2)?;
    // Higham's [13/13] Padé coefficients, normalized to keep products moderate.
    let b = [
        64_764_752_532_480_000.0,
        32_382_376_266_240_000.0,
        7_771_770_303_897_600.0,
        1_187_353_796_428_800.0,
        129_060_195_264_000.0,
        10_559_470_521_600.0,
        670_442_572_800.0,
        33_522_128_640.0,
        1_323_241_920.0,
        40_840_800.0,
        960_960.0,
        16_380.0,
        182.0,
        1.0,
    ]
    .map(|v| v / 64_764_752_532_480_000.0);
    let u_inner = a6
        .scale(b[13])?
        .add(&a4.scale(b[11])?)?
        .add(&a2.scale(b[9])?)?;
    let u = a.matmul(
        &a6.matmul(&u_inner)?
            .add(&a6.scale(b[7])?)?
            .add(&a4.scale(b[5])?)?
            .add(&a2.scale(b[3])?)?
            .add(&identity.scale(b[1])?)?,
    )?;
    let v_inner = a6
        .scale(b[12])?
        .add(&a4.scale(b[10])?)?
        .add(&a2.scale(b[8])?)?;
    let v = a6
        .matmul(&v_inner)?
        .add(&a6.scale(b[6])?)?
        .add(&a4.scale(b[4])?)?
        .add(&a2.scale(b[2])?)?
        .add(&identity.scale(b[0])?)?;
    let mut result = solve(&v.sub(&u)?, &v.add(&u)?)?;
    for _ in 0..squarings {
        result = result.matmul(&result)?;
        finite(&result.data())?;
    }
    checked_output(result, dtype)
}

/// Integer matrix power, with exponentiation by squaring. Negative exponents
/// require nonsingular matrices; exponent zero keeps an explicit zero derivative.
pub fn matrix_power(a: &Tensor, exponent: i64) -> Result<Tensor> {
    let (_, n, _) = matrix_shape(a, true)?;
    let mut result = Tensor::eye(n, a.dtype())?
        .expand(&a.shape())?
        .add(&a.scale(0.0)?)?;
    if exponent == 0 {
        return Ok(result);
    }
    let mut base = if exponent < 0 { inv(a)? } else { a.clone() };
    let mut power = exponent.unsigned_abs();
    while power != 0 {
        if power & 1 != 0 {
            result = result.matmul(&base)?;
            finite(&result.data())?;
        }
        power >>= 1;
        if power != 0 {
            base = base.matmul(&base)?;
            finite(&base.data())?;
        }
    }
    Ok(result)
}

/// Multiply at least two matrices with a dynamic-programming parenthesization
/// minimizing scalar multiplications. Only the first/last input may be a vector;
/// batches are not supported. Shape/cost overflow is reported before evaluation.
pub fn multi_dot(inputs: &[Tensor]) -> Result<Tensor> {
    let count = inputs.len();
    if count < 2 {
        return Err(argument("multi_dot requires at least two tensors"));
    }
    let dtype = inputs[0].dtype();
    if !dtype.is_floating() {
        return Err(argument("multi_dot requires real floating inputs"));
    }
    let first_vector = inputs[0].ndim() == 1;
    let last_vector = inputs[count - 1].ndim() == 1;
    let mut matrices = Vec::with_capacity(count);
    let mut dimensions = Vec::with_capacity(count + 1);
    for (i, tensor) in inputs.iter().enumerate() {
        if tensor.dtype() != dtype {
            return Err(argument("multi_dot inputs need equal dtype"));
        }
        finite(&tensor.data())?;
        let shape = tensor.shape();
        let matrix = if shape.len() == 1 && i == 0 {
            tensor.reshape(&[1, shape[0]])?
        } else if shape.len() == 1 && i == count - 1 {
            tensor.reshape(&[shape[0], 1])?
        } else if shape.len() == 2 {
            tensor.clone()
        } else {
            return Err(Error::InvalidShape(
                "multi_dot expects matrices with optional endpoint vectors".into(),
            ));
        };
        let shape = matrix.shape();
        if i == 0 {
            dimensions.push(shape[0]);
        } else if dimensions[i] != shape[0] {
            return Err(Error::InvalidShape(
                "multi_dot adjacent dimensions differ".into(),
            ));
        }
        dimensions.push(shape[1]);
        matrices.push(matrix);
    }
    let cells = count
        .checked_mul(count)
        .ok_or_else(|| argument("multi_dot chain is too long"))?;
    let mut costs = vec![0u128; cells];
    let mut splits = vec![0; cells];
    for length in 2..=count {
        for i in 0..=count - length {
            let j = i + length - 1;
            let mut best = u128::MAX;
            for k in i..j {
                let product = (dimensions[i] as u128)
                    .checked_mul(dimensions[k + 1] as u128)
                    .and_then(|v| v.checked_mul(dimensions[j + 1] as u128));
                let cost = product
                    .and_then(|v| v.checked_add(costs[i * count + k]))
                    .and_then(|v| v.checked_add(costs[(k + 1) * count + j]));
                if let Some(cost) = cost
                    && cost < best
                {
                    best = cost;
                    splits[i * count + j] = k;
                }
            }
            if best == u128::MAX {
                return Err(argument("multi_dot multiplication cost overflows"));
            }
            costs[i * count + j] = best;
        }
    }
    // Explicit postorder avoids recursive stack overflow on long thin chains.
    let mut tasks = vec![(0, count - 1, false)];
    let mut values = Vec::new();
    while let Some((i, j, combine)) = tasks.pop() {
        if i == j {
            values.push(matrices[i].clone());
        } else if combine {
            let right = values.pop().expect("multi_dot right subtree");
            let left = values.pop().expect("multi_dot left subtree");
            values.push(left.matmul(&right)?);
        } else {
            let k = splits[i * count + j];
            tasks.push((i, j, true));
            tasks.push((k + 1, j, false));
            tasks.push((i, k, false));
        }
    }
    let out = values.pop().expect("nonempty multi_dot chain");
    let mut shape = Vec::new();
    if !first_vector {
        shape.push(dimensions[0]);
    }
    if !last_vector {
        shape.push(dimensions[count]);
    }
    checked_output(out.reshape(&shape)?, dtype)
}

fn triangular_values(
    a: &[f64],
    b: &[f64],
    n: usize,
    columns: usize,
    upper: bool,
    unit: bool,
    transposed: bool,
) -> Result<Vec<f64>> {
    let mut x = b.to_vec();
    for step in 0..n {
        let i = if upper != transposed {
            n - 1 - step
        } else {
            step
        };
        let range = if upper != transposed { i + 1..n } else { 0..i };
        for j in range {
            let coefficient = if transposed {
                a[j * n + i]
            } else {
                a[i * n + j]
            };
            for c in 0..columns {
                x[i * columns + c] -= coefficient * x[j * columns + c];
            }
        }
        if !unit {
            for c in 0..columns {
                x[i * columns + c] /= a[i * n + i];
            }
        }
    }
    finite(&x)?;
    Ok(x)
}

fn triangle_mask(a: &Tensor, upper: bool, unit: bool) -> Result<Tensor> {
    let n = a.shape()[a.ndim() - 1];
    Tensor::from_bool(
        (0..n)
            .flat_map(|i| {
                (0..n).map(move |j| (if upper { j >= i } else { j <= i }) && !(unit && i == j))
            })
            .collect(),
        vec![n, n],
    )
}

/// Solve `A X = B` (`left=true`) or `X A = B` using substitution and broadcasting.
/// B is always a matrix, never a vector. Only the requested triangular half is
/// read; unit diagonals are ignored, including nonfinite values there. Used
/// entries and B must be finite; zero diagonals and nonfinite results are errors.
/// First and higher derivatives respect the ignored triangle/unit diagonal.
pub fn solve_triangular(
    a: &Tensor,
    b: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> Result<Tensor> {
    let ashape = a.shape();
    let bshape = b.shape();
    if ashape.len() < 2 || bshape.len() < 2 || !a.dtype().is_floating() || a.dtype() != b.dtype() {
        return Err(argument(
            "triangular solve needs equal real floating matrix dtypes",
        ));
    }
    let n = ashape[a.ndim() - 1];
    if ashape[a.ndim() - 2] != n || bshape[b.ndim() - if left { 2 } else { 1 }] != n {
        return Err(Error::InvalidShape(
            "triangular solve matrix dimensions differ".into(),
        ));
    }
    if !left {
        return transpose(&solve_triangular(
            &transpose(a)?,
            &transpose(b)?,
            !upper,
            true,
            unitriangular,
        )?);
    }
    let abatch = &ashape[..a.ndim() - 2];
    let bbatch = &bshape[..b.ndim() - 2];
    let batch = broadcast(abatch, bbatch)?;
    let batches = checked_size(&batch)?;
    let columns = bshape[b.ndim() - 1];
    let mut shape = batch.clone();
    shape.extend([n, columns]);
    let output_len = checked_size(&shape)?;
    let av = a.data();
    let bv = b.data();
    finite(&bv)?;
    for ai in 0..checked_size(abatch)? {
        for r in 0..n {
            for c in 0..n {
                if (if upper { c >= r } else { c <= r }) && !(unitriangular && c == r) {
                    let value = av[ai * n * n + r * n + c];
                    if !value.is_finite() || c == r && value == 0.0 {
                        return Err(argument(
                            "triangular solve has a nonfinite entry or zero diagonal",
                        ));
                    }
                }
            }
        }
    }
    let mut values = vec![0.0; output_len];
    let mut maps = Vec::with_capacity(batches);
    for i in 0..batches {
        let ai = batch_map(i, &batch, abatch);
        let bi = batch_map(i, &batch, bbatch);
        values[i * n * columns..(i + 1) * n * columns].copy_from_slice(&triangular_values(
            &av[ai * n * n..(ai + 1) * n * n],
            &bv[bi * n * columns..(bi + 1) * n * columns],
            n,
            columns,
            upper,
            unitriangular,
            false,
        )?);
        maps.push((ai, bi));
    }
    let saved = values.clone();
    let ac = a.clone();
    let bc = b.clone();
    let mask = triangle_mask(a, upper, unitriangular)?;
    let result = Tensor::operation(values, shape, vec![a.clone(), b.clone()], move |g| {
        let mut da = vec![0.0; av.len()];
        let mut db = vec![0.0; bv.len()];
        for (i, &(ai, bi)) in maps.iter().enumerate() {
            let dx = &g[i * n * columns..(i + 1) * n * columns];
            let rhs = triangular_values(
                &av[ai * n * n..(ai + 1) * n * n],
                dx,
                n,
                columns,
                upper,
                unitriangular,
                true,
            )?;
            let x = &saved[i * n * columns..(i + 1) * n * columns];
            for r in 0..n {
                for j in 0..columns {
                    db[bi * n * columns + r * columns + j] += rhs[r * columns + j];
                }
                for c in 0..n {
                    if (if upper { c >= r } else { c <= r }) && !(unitriangular && c == r) {
                        da[ai * n * n + r * n + c] -= (0..columns)
                            .map(|j| rhs[r * columns + j] * x[c * columns + j])
                            .sum::<f64>();
                    }
                }
            }
        }
        Ok(vec![da, db])
    })?;
    finite(&result.data())?;
    Ok(result.with_graph_backward(move |g| {
        let db = solve_triangular(&transpose(&ac)?, g, !upper, true, unitriangular)?;
        let x = solve_triangular(&ac, &bc, upper, true, unitriangular)?;
        let da = db.matmul(&transpose(&x)?)?.neg()?;
        let da = Tensor::where_cond(&mask, &da, &da.zeros_like()?)?;
        Ok(vec![sum_to(da, &ac.shape())?, sum_to(db, &bc.shape())?])
    }))
}

/// Solve an SPD system from its Cholesky factor, preserving factor gradients.
/// The unused triangular half of the factor is ignored, with zero derivatives.
/// This matches differentiating `torch.cholesky_solve(B, tril/triu(factor))`;
/// PyTorch's unprojected factor backward can return nonzero ignored entries.
pub fn cholesky_solve(b: &Tensor, factor: &Tensor, upper: bool) -> Result<Tensor> {
    if upper {
        let y = solve_triangular(&transpose(factor)?, b, false, true, false)?;
        solve_triangular(factor, &y, true, true, false)
    } else {
        let y = solve_triangular(factor, b, false, true, false)?;
        solve_triangular(&transpose(factor)?, &y, true, true, false)
    }
}
