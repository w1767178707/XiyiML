use xiyiml::{
    DType, Result, Tensor,
    func::linear,
    nn::{Linear, Module},
    no_grad,
    random::Rng,
};

fn parameter(shape: &[usize], seed: usize, dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| (((i * 17 + seed) % 41) as f64 - 19.0) / 27.0)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn composed(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let ws = w.shape();
    let mut shape = x.shape();
    let rows = x.numel() / ws[1];
    *shape.last_mut().unwrap() = ws[0];
    x.reshape(&[rows, ws[1]])?
        .matmul(&w.transpose(0, 1)?)?
        .add(b)?
        .reshape(&shape)
}

#[test]
fn rows_panels_and_tails_match_unfused_values_and_joint_derivatives() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for (m, k, n) in [(1, 7, 1), (2, 4, 8), (3, 5, 13), (4, 9, 17)] {
            let x = parameter(&[k, m], 1, dtype)?
                .transpose(0, 1)?
                .reshape(&[1, m, k])?;
            let w = parameter(&[k, n], 2, dtype)?.transpose(0, 1)?;
            let b = parameter(&[n], 3, dtype)?;
            let tensors = [x.clone(), w.clone(), b.clone()];
            let y = linear(&x, &w, Some(&b))?;
            let baseline = composed(&x, &w, &b)?;
            assert_eq!(y.data(), baseline.data());
            let directions = [
                parameter(&x.shape(), 7, dtype)?,
                parameter(&w.shape(), 8, dtype)?,
                parameter(&b.shape(), 9, dtype)?,
            ];
            let ders = |out: &Tensor| -> Result<Vec<Vec<f64>>> {
                let obj = out.square()?.sum()?;
                let numeric = obj.gradients(&tensors, None, false)?;
                let gradients = obj.gradients(&tensors, None, true)?;
                let mut dot = Tensor::full(&[], 0.0, dtype)?;
                for (g, v) in gradients.iter().zip(&directions) {
                    dot = dot.add(&g.mul(v)?.sum()?)?;
                }
                Ok(numeric
                    .iter()
                    .chain(&gradients)
                    .chain(&dot.gradients(&tensors, None, false)?)
                    .map(Tensor::data)
                    .collect())
            };
            for (j, (a, b)) in ders(&y)?.into_iter().zip(ders(&baseline)?).enumerate() {
                assert_eq!(a.len(), b.len());
                for (i, (value, expected)) in a.into_iter().zip(b).enumerate() {
                    let tolerance = if j < 6 {
                        0.0
                    } else if dtype == DType::F32 {
                        2e-6
                    } else {
                        1e-13
                    };
                    assert!(
                        (value - expected).abs() <= tolerance * (1.0 + expected.abs()),
                        "{dtype:?} ({m},{k},{n}) derivative {j}[{i}]={value}, expected {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn packed_cache_follows_shared_writes_replacement_and_dtype_migration() -> Result<()> {
    let mut layer = Linear::new(5, 12, true, &mut Rng::new(173))?;
    let mut x = parameter(&[3, 5], 3, DType::F64)?;
    let check = |model: &Linear, input: &Tensor| -> Result<()> {
        let out = no_grad(|| model.forward(input))?;
        let baseline = no_grad(|| composed(input, &model.weight, model.bias.as_ref().unwrap()))?;
        assert_eq!(out.data(), baseline.data());
        Ok(())
    };
    check(&layer, &x)?;
    layer.weight.detach().assign(&[0.; 60])?;
    check(&layer, &x)?;
    layer.weight = parameter(&[12, 5], 33, DType::F64)?;
    check(&layer, &x)?;
    layer.to_dtype(DType::F32)?;
    x = x.to_dtype(DType::F32)?;
    check(&layer, &x)?;
    let y = layer.forward(&x)?;
    layer.weight.assign(&[1.; 60])?;
    assert!(y.sum()?.backward().is_err());
    check(&layer, &x)?;
    Ok(())
}

#[test]
fn f32_bias_observes_intermediate_rounding_and_mixed_bias_fallback() -> Result<()> {
    let mut l = Linear::new(2, 1, true, &mut Rng::new(4))?;
    l.to_dtype(DType::F32)?;
    l.weight.assign(&[1.0, 2_f64.powi(-24)])?;
    l.bias.as_ref().unwrap().assign(&[-1.0])?;
    let x = Tensor::ones(&[2])?.to_dtype(DType::F32)?;
    assert_eq!(l.forward(&x)?.data(), [0.0]);
    l.bias = Some(Tensor::new(vec![0.5], vec![1])?);
    let y = l.forward(&x)?;
    assert_eq!(y.dtype(), DType::F64);
    assert_eq!(y.data(), [1.5]);
    Ok(())
}

#[test]
fn empty_rows_and_frozen_weight_still_propagate_correct_vjps() -> Result<()> {
    let w = parameter(&[9, 3], 5, DType::F32)?;
    let b = parameter(&[9], 3, DType::F32)?;
    let x = parameter(&[2, 0, 3], 1, DType::F32)?;
    let y = linear(&x, &w, Some(&b))?;
    assert_eq!(y.shape(), [2, 0, 9]);
    y.backward_with_grad(&[])?;
    assert_eq!(w.grad().unwrap(), [0.; 27]);
    assert_eq!(b.grad().unwrap(), [0.; 9]);
    w.zero_grad();
    w.set_requires_grad(false)?;
    let x = parameter(&[1, 3], 2, DType::F32)?;
    let output = linear(&x, &w, None)?.sum()?;
    output.backward()?;
    assert!(w.grad().is_none());
    assert_eq!(x.grad().unwrap().len(), 3);
    Ok(())
}

#[test]
fn packed_backward_matches_composed_for_large_odd_dimensions() -> Result<()> {
    // Enough work to take the blocked numerical VJP. All generated numbers
    // have exact binary representations, including the accumulated products.
    let (rows, k, n) = (39, 87, 91);
    let tensor = |r: usize, c: usize, phase: usize| -> Result<Tensor> {
        Tensor::parameter(
            (0..r * c)
                .map(|i| (((i * 7 + phase) % 17) as f64 - 8.0) / 16.0)
                .collect(),
            vec![r, c],
        )
    };
    let x = tensor(rows, k, 1)?;
    let w = tensor(n, k, 2)?;
    let seed = tensor(rows, n, 3)?;
    let args = [x.clone(), w.clone()];
    let actual = linear(&x, &w, None)?;
    let expected = x.matmul(&w.transpose(0, 1)?)?;
    assert_eq!(actual.data(), expected.data());
    let a = actual.gradients(&args, Some(&seed), false)?;
    let b = expected.gradients(&args, Some(&seed), false)?;
    assert_eq!(a[0].data(), b[0].data());
    assert_eq!(a[1].data(), b[1].data());
    Ok(())
}

#[test]
fn large_offset_slices_and_partial_worker_tiles_match_matmul() -> Result<()> {
    // Odd dimensions leave both row and column tails. The product is large
    // enough to use multiple output groups when CPU workers are available.
    let (m, k, n) = (97, 197, 119);
    for dtype in [DType::F32, DType::F64] {
        let x = parameter(&[m + 2, k], 2, dtype)?.narrow(0, 1, m)?;
        let w = parameter(&[n + 2, k], 5, dtype)?.narrow(0, 2, n)?;
        let b = parameter(&[n + 1], 6, dtype)?.narrow(0, 1, n)?;
        let seed = parameter(&[m, n], 11, dtype)?;
        let actual = linear(&x, &w, Some(&b))?;
        let reference = composed(&x, &w, &b)?;
        assert_eq!(actual.data(), reference.data());
        let inputs = [x, w, b];
        let gradients = actual.gradients(&inputs, Some(&seed), false)?;
        let expected = reference.gradients(&inputs, Some(&seed), false)?;
        for (a, b) in gradients.iter().zip(expected) {
            assert_eq!(a.data(), b.data());
        }
    }
    Ok(())
}

#[test]
fn batched_matmul_keeps_scalar_summation_order_with_shared_or_distinct_rhs() -> Result<()> {
    // Cross the packing threshold with partial final row and column tiles.
    let (m, k, n) = (65, 131, 125);
    for shared in [false, true] {
        let batches = if shared { 1 } else { 2 };
        let a = parameter(&[2, m, k], 6, DType::F64)?;
        let b = parameter(&[batches, k, n], 3, DType::F64)?;
        let seed = parameter(&[2, m, n], 8, DType::F64)?;
        let (aa, bb, g) = (a.data(), b.data(), seed.data());
        let mut out = vec![0.; 2 * m * n];
        let mut da = vec![0.; aa.len()];
        let mut db = vec![0.; bb.len()];
        for batch in 0..2 {
            for i in 0..m {
                for p in 0..k {
                    let ai = (batch * m + i) * k + p;
                    let base = (batch % batches * k + p) * n;
                    let yi = (batch * m + i) * n;
                    for j in 0..n {
                        out[yi + j] += aa[ai] * bb[base + j];
                        da[ai] += g[yi + j] * bb[base + j];
                        db[base + j] += g[yi + j] * aa[ai];
                    }
                }
            }
        }
        let y = a.matmul(&b)?;
        assert_eq!(y.data(), out);
        let grad = y.gradients(&[a, b], Some(&seed), false)?;
        assert_eq!(grad[0].data(), da);
        assert_eq!(grad[1].data(), db);
    }
    Ok(())
}
