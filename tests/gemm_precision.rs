use xiyiml::{
    DType, Result, Tensor,
    cpu::{self, LinearPrecision},
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn batched_and_affine_gradients_preserve_non_f32_seeds_in_last_tile() -> Result<()> {
    let (m, k, n) = (97, 129, 97);
    let scale = 1. + 2f64.powi(-23);
    let precise = 1. + 2f64.powi(-42);
    let expected = precise * scale - scale;
    assert_ne!(expected, precise.mul_add(scale, -scale));
    let mut seed = vec![1.; 2 * m * n];
    for batch in 0..2 {
        let end = (batch + 1) * m * n - 1;
        seed[end - 1] = -((n - 1) as f64);
        seed[end - n] = -((m - 1) as f64);
        seed[end] = if batch == 0 { 1. } else { precise };
    }
    let a = Tensor::full(&[2, m, k], scale, DType::F32)?;
    let b = Tensor::full(&[2, k, n], scale, DType::F32)?;
    a.set_requires_grad(true)?;
    b.set_requires_grad(true)?;
    a.matmul(&b)?.backward_with_grad(&seed)?;
    let (da, db) = (a.grad().unwrap(), b.grad().unwrap());
    for (batch, value) in [0., expected].into_iter().enumerate() {
        for p in 0..k {
            assert_eq!(da[((batch + 1) * m - 1) * k + p], value);
            assert_eq!(db[(batch * k + p) * n + n - 1], value);
        }
        let x = Tensor::full(&[m, k], scale, DType::F32)?;
        x.set_requires_grad(true)?;
        let layer = Linear::new(k, n, false, &mut Rng::new(18))?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&vec![scale; k * n])?;
        layer
            .forward(&x)?
            .backward_with_grad(&seed[batch * m * n..(batch + 1) * m * n])?;
        assert_eq!(&x.grad().unwrap()[(m - 1) * k..], vec![value; k]);
        assert_eq!(&layer.weight.grad().unwrap()[(n - 1) * k..], vec![value; k]);
    }
    Ok(())
}

#[test]
fn f32_matmul_keeps_wide_accumulation_and_higher_order_gradients() -> Result<()> {
    let (m, k, n) = (65, 69, 73);
    let mut row = vec![0f32; k];
    row[..3].copy_from_slice(&[16_777_216., 1., -16_777_216.]);
    let a = Tensor::from_f32_values(row.repeat(m), vec![m, k])?;
    let b = Tensor::from_f32_values(vec![1.; n * k], vec![n, k])?.transpose(0, 1)?;
    a.set_requires_grad(true)?;
    b.set_requires_grad(true)?;
    let y = cpu::with_linear_precision(LinearPrecision::Float32, || a.matmul(&b))?;
    assert_eq!(y.data(), vec![1.; m * n]);
    let seed = vec![1.; m * n];
    y.backward_with_grad(&seed)?;
    assert_eq!(a.grad().unwrap(), vec![n as f64; m * k]);
    let expected = row
        .iter()
        .flat_map(|&v| std::iter::repeat_n(f64::from(v) * m as f64, n))
        .collect::<Vec<_>>();
    assert_eq!(b.grad().unwrap(), expected);
    let dx = y.sum()?.gradients(std::slice::from_ref(&a), None, true)?;
    let mixed = dx[0]
        .sum()?
        .gradients(std::slice::from_ref(&b), None, false)?;
    assert_eq!(mixed[0].data(), vec![m as f64; k * n]);
    Ok(())
}

#[test]
fn batched_strided_rhs_reuse_preserves_order_and_broadcast_gradients() -> Result<()> {
    let (batch, m, k, n) = (8, 33, 64, 67);
    for dtype in [DType::F32, DType::F64] {
        let a = Tensor::full(&[batch, 1, m, k], 1., dtype)?;
        let b = Tensor::new_with_dtype(
            (0..2 * n * k)
                .map(|i| if i < n * k { 2. } else { -3. })
                .collect(),
            vec![1, 2, n, k],
            dtype,
        )?
        .transpose(2, 3)?;
        a.set_requires_grad(true)?;
        b.set_requires_grad(true)?;
        let y = a.matmul(&b)?;
        for (i, part) in y.data().chunks_exact(m * n).enumerate() {
            let val = if i % 2 == 0 { 2. } else { -3. };
            assert!(part.iter().all(|&v| v == val * k as f64));
        }
        y.backward_with_grad(&vec![1.; y.numel()])?;
        assert_eq!(a.grad().unwrap(), vec![-(n as f64); a.numel()]);
        assert_eq!(b.grad().unwrap(), vec![(m * batch) as f64; b.numel()]);
    }
    Ok(())
}

#[test]
fn independent_batches_keep_both_gradients_in_matrix_order() -> Result<()> {
    let (batch, m, k, n) = (17, 63, 67, 69);
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..batch * m * k).map(|p| (1 + p / k % m) as f64).collect(),
            vec![batch, m, k],
            dtype,
        )?;
        let y = Tensor::new_with_dtype(
            (0..batch * n * k).map(|p| (1 + p / k % n) as f64).collect(),
            vec![batch, n, k],
            dtype,
        )?
        .transpose(1, 2)?;
        x.set_requires_grad(true)?;
        y.set_requires_grad(true)?;
        let z = x.matmul(&y)?;
        let seed = (0..batch * m * n)
            .map(|p| (p / (m * n)) as f64 - 8.)
            .collect::<Vec<_>>();
        z.backward_with_grad(&seed)?;
        for (g, size, width) in [(x.grad().unwrap(), m * k, n), (y.grad().unwrap(), k * n, m)] {
            assert_eq!(g.len(), batch * size);
            for (i, matrix) in g.chunks_exact(size).enumerate() {
                let expected = (i as f64 - 8.) * (width * (width + 1) / 2) as f64;
                assert!(matrix.iter().all(|&v| v == expected));
            }
        }
    }
    Ok(())
}

#[test]
fn cached_matmul_respects_views_storage_versions_and_saved_gradients() -> Result<()> {
    let values = (0..256 * 256).map(|i| (i / 256) as f64).collect::<Vec<_>>();
    let a = Tensor::full(&[17, 256], 1., DType::F32)?;
    let b = Tensor::new_with_dtype(values, vec![256, 256], DType::F32)?;
    a.set_requires_grad(true)?;
    let transposed = b.transpose(0, 1)?;
    let check = |x: &Tensor| {
        for row in x.data().as_chunks::<256>().0 {
            for (i, &v) in row.iter().enumerate() {
                assert_eq!(v, (256 * i) as f64);
            }
        }
    };
    check(&a.matmul(&transposed)?);
    check(&a.matmul(&transposed)?);
    assert!(a.matmul(&b)?.data().iter().all(|&v| v == 32640.));
    let saved = a.matmul(&transposed)?;
    b.assign(&vec![3.; b.numel()])?;
    assert!(saved.backward_with_grad(&vec![1.; saved.numel()]).is_err());
    let fresh = a.matmul(&transposed)?;
    assert!(fresh.data().iter().all(|&v| v == 768.));
    fresh.backward_with_grad(&vec![1.; fresh.numel()])?;
    assert!(a.grad().unwrap().iter().all(|&v| v == 768.));
    for i in 1..=4 {
        let other = Tensor::full(&[256, 256], i as f64, DType::F32)?;
        assert!(
            a.matmul(&other)?
                .data()
                .iter()
                .all(|&v| v == 256. * i as f64)
        );
    }
    Ok(())
}

#[test]
fn repeated_packed_broadcast_maps_every_rhs_matrix() -> Result<()> {
    let b = Tensor::new_with_dtype(
        (0..4 * 65536).map(|i| (i / 65536 + 1) as f64).collect(),
        vec![1, 4, 256, 256],
        DType::F32,
    )?;
    for count in [2, 3, 1] {
        let a = Tensor::full(&[count, 1, 33, 256], 1., DType::F32)?;
        let result = a.matmul(&b)?;
        assert_eq!(result.shape(), [count, 4, 33, 256]);
        for (i, row) in result
            .data()
            .as_chunks::<{ 33 * 256 }>()
            .0
            .iter()
            .enumerate()
        {
            assert!(row.iter().all(|&v| v == 256. * (i % 4 + 1) as f64));
        }
    }
    Ok(())
}

#[test]
fn blocked_affine_keeps_rounding_on_tail_rows_and_transposed_weight_vjp() -> Result<()> {
    let mut rng = Rng::new(533);
    let layer = Linear::new(512, 512, true, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::from_f32_values(
        (0..53 * 512).map(|_| rng.uniform() as f32 - 0.5).collect(),
        vec![53, 512],
    )?;
    let data = x.data();
    let w = layer.weight.data();
    let bias = layer.bias.as_ref().unwrap().data();
    let add = |a: f32, b: f32, s: f32| {
        if cfg!(target_feature = "fma") {
            a.mul_add(b, s)
        } else {
            s + a * b
        }
    };
    for policy in [LinearPrecision::Float64, LinearPrecision::Float32] {
        let y = cpu::with_linear_precision(policy, || layer.forward(&x))?.data();
        for i in [0, 17, 48, 52] {
            for j in [0, 97, 511] {
                let terms = data[512 * i..][..512].iter().zip(&w[512 * j..]);
                let dot = match policy {
                    LinearPrecision::Float32 => {
                        terms.fold(0f32, |s, (&a, &b)| add(a as f32, b as f32, s))
                    }
                    LinearPrecision::Float64 => terms.fold(0., |s, (&a, &b)| s + a * b) as f32,
                };
                assert_eq!(y[512 * i + j], f64::from(dot + bias[j] as f32));
            }
        }
    }
    let small = Linear::new(512, 53, false, &mut rng)?;
    small.to_dtype(DType::F32)?;
    let x = Tensor::from_f32_values(
        (0..512 * 512).map(|_| rng.uniform() as f32).collect(),
        vec![512, 512],
    )?;
    let dy = (0..512 * 53)
        .map(|_| rng.uniform() - 0.5)
        .collect::<Vec<_>>();
    cpu::with_linear_precision(LinearPrecision::Float32, || small.forward(&x))?
        .backward_with_grad(&dy)?;
    let dw = small.weight.grad().unwrap();
    let x = x.data();
    for i in [0, 31, 52] {
        for j in [0, 133, 511] {
            let expected = (0..512).fold(0f32, |s, k| {
                add(dy[k * 53 + i] as f32, x[k * 512 + j] as f32, s)
            });
            assert_eq!(dw[i * 512 + j], f64::from(expected));
        }
    }
    Ok(())
}

#[test]
fn sparse_spike_rows_preserve_f32_feature_order_and_invalidate_nonfinite_cache() -> Result<()> {
    let (m, k, n) = (64, 131, 67);
    let mut rng = Rng::new(8);
    let layer = Linear::new(k, n, false, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let mut x = vec![0f32; m * k];
    for row in x.chunks_exact_mut(k).skip(1) {
        for j in [17, 33, 66, 130] {
            row[j] = 1.;
        }
    }
    let input = Tensor::from_f32_values(x, vec![m, k])?;
    let w = layer.weight.data();
    let run = || cpu::with_linear_precision(LinearPrecision::Float32, || layer.forward(&input));
    let out = run()?;
    let values = out.data();
    for (i, row) in w.chunks_exact(k).enumerate() {
        let expected = [17, 33, 66, 130]
            .into_iter()
            .fold(0f32, |sum, j| sum + row[j] as f32);
        assert_eq!(values[i], 0.);
        assert_eq!(values[n + i], f64::from(expected));
    }
    let mut grad = vec![1.; out.numel()];
    grad[n..2 * n].fill(16_777_216.);
    grad[3 * n..4 * n].fill(-16_777_216.);
    out.backward_with_grad(&grad)?;
    for row in layer.weight.grad().unwrap().chunks_exact(k) {
        for (i, &v) in row.iter().enumerate() {
            assert_eq!(
                v,
                if [17, 33, 66, 130].contains(&i) {
                    60.
                } else {
                    0.
                }
            );
        }
    }
    let mut weight = w;
    weight[0] = f64::INFINITY;
    layer.weight.assign(&weight)?;
    assert!(run()?.data()[0].is_nan());
    let mut bad = vec![1.; m * n];
    bad[0] = f64::INFINITY;
    layer.weight.zero_grad();
    run()?.backward_with_grad(&bad)?;
    assert!(layer.weight.grad().unwrap()[0].is_nan());
    Ok(())
}
