use xiyiml::{
    DType, Result, Tensor,
    cpu::{self, LinearPrecision},
    nn::{Linear, Module},
    no_grad,
    random::Rng,
};

struct Reset(usize);
impl Drop for Reset {
    fn drop(&mut self) {
        cpu::set_num_threads(self.0).unwrap();
    }
}

fn values(shape: &[usize], rng: &mut Rng) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|_| rng.uniform() as f32 - 0.5)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
fn wide_accumulation_rounds_before_bias_in_partial_blocks() -> Result<()> {
    let mut rng = Rng::new(335);
    let (m, k, n) = (55, 512, 259);
    let layer = Linear::new(k, n, true, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let x = values(&[m, k], &mut rng)?;
    layer.bias.as_ref().unwrap().assign(&vec![0.1; n])?;
    let y = no_grad(|| layer.forward(&x))?.data_f32_bits()?;
    let w = layer.weight.data();
    let x = x.data();
    for i in [0, 5, 47, 48, 54] {
        for j in [0, 7, 8, 255, 256, 258] {
            let sum = (0..k).fold(0., |s, p| s + x[i * k + p] * w[j * k + p]);
            assert_eq!(y[i * n + j], (sum as f32 + 0.1f32).to_bits());
        }
    }
    Ok(())
}

#[test]
fn uneven_gemm_jobs_keep_order_across_batches_and_cached_broadcasts() -> Result<()> {
    let _restore = Reset(cpu::num_threads());
    let mut rng = Rng::new(531);
    let (m, k, n) = (137, 256, 320);
    let a = values(&[1, m, k], &mut rng)?;
    let w = values(&[3, k, n], &mut rng)?;
    cpu::set_num_threads(1)?;
    let first = a.matmul(&w)?;
    cpu::set_num_threads(4)?;
    let result = a.matmul(&w)?;
    assert_eq!(first.data_f32_bits()?, result.data_f32_bits()?);
    assert_eq!(result.shape(), [3, m, n]);
    let x = a.data();
    let b = w.data();
    let y = result.data();
    for i in 0..3 * m {
        for j in [0, 7, 8, n - 1] {
            let value: f64 = (0..k)
                .map(|p| x[(i % m) * k + p] * b[(i / m * k + p) * n + j])
                .sum();
            assert_eq!(y[i * n + j], f64::from(value as f32));
        }
    }

    let lhs = values(&[3, m, k], &mut rng)?;
    let shared = values(&[1, k, n], &mut rng)?;
    let cold = lhs.matmul(&shared)?;
    assert_eq!(cold.data_f32_bits()?, lhs.matmul(&shared)?.data_f32_bits()?);
    shared.assign(&vec![1.; k * n])?;
    let rebuilt = lhs.matmul(&shared)?;
    for (source, row) in lhs
        .data()
        .chunks_exact(k)
        .zip(rebuilt.data().chunks_exact(n))
    {
        let expected = f64::from(source.iter().sum::<f64>() as f32);
        assert!(row.iter().all(|&v| v == expected));
    }

    let layer = Linear::new(512, 256, true, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let input = values(&[257, 512], &mut rng)?;
    let apply = || {
        no_grad(|| cpu::with_linear_precision(LinearPrecision::Float32, || layer.forward(&input)))
    };
    cpu::set_num_threads(1)?;
    let one = apply()?;
    cpu::set_num_threads(4)?;
    let many = apply()?;
    assert_eq!(one.data_f32_bits()?, many.data_f32_bits()?);

    use cpu::{MatmulPrecision as P, with_matmul_precision as precision};
    let fast = || precision(P::Float32, || a.matmul(&w));
    let single = fast()?;
    let cached = fast()?;
    assert_eq!(single.data_f32_bits()?, cached.data_f32_bits()?);
    cpu::set_num_threads(1)?;
    assert_eq!(single.data_f32_bits()?, fast()?.data_f32_bits()?);
    assert_eq!(result.data_f32_bits()?, a.matmul(&w)?.data_f32_bits()?);
    let y32 = single.data();
    for i in [0, m - 1, m, m * 3 - 1] {
        for j in [0, 15, 16, n - 1] {
            let mut sum = 0f32;
            for p in 0..k {
                let lhs = x[(i % m) * k + p] as f32;
                let rhs = b[(i / m * k + p) * n + j] as f32;
                sum = if cfg!(target_feature = "fma") {
                    lhs.mul_add(rhs, sum)
                } else {
                    sum + lhs * rhs
                };
            }
            assert_eq!(y32[i * n + j], f64::from(sum));
        }
    }
    Ok(())
}

#[test]
fn matmul_precision_scope_rounding_and_gradients() -> Result<()> {
    use cpu::{MatmulPrecision as P, matmul_precision, with_matmul_precision as precision};
    let x = Tensor::full(&[37, 256], 1., DType::F32)?;
    x.set_requires_grad(true)?;
    for n in [31, 257] {
        let rhs = Tensor::from_f32_values(
            (0..256 * n)
                .map(|i| match i / n {
                    0 => 16777216.,
                    1 => 1.,
                    2 => -16777216.,
                    _ => 0.,
                })
                .collect(),
            vec![256, n],
        )?;
        let reference = x.matmul(&rhs)?;
        assert!(reference.data().iter().all(|&v| v == 1.));
        let y = precision(P::Float32, || {
            assert_eq!(cpu::linear_precision(), LinearPrecision::Float64);
            assert_eq!(precision(P::Float64, matmul_precision), P::Float64);
            assert_eq!(matmul_precision(), P::Float32);
            x.matmul(&rhs)
        })?;
        assert!(y.data().iter().all(|&v| v == 0.));
        assert_eq!(matmul_precision(), P::Float64);
        assert_eq!(x.matmul(&rhs)?.data(), reference.data());
        x.zero_grad();
        y.sum()?.backward()?;
        assert_eq!(x.grad().unwrap()[1], n as f64);
    }
    let _ = std::panic::catch_unwind(|| precision(P::Float32, || panic!("restore policy")));
    assert_eq!(matmul_precision(), P::Float64);
    Ok(())
}

#[test]
fn broadcast_weight_and_input_vjps_keep_batch_order_across_panel_tails() -> Result<()> {
    let (m, k, n) = (43, 99, 65);
    let mut rng = Rng::new(93);
    for dtype in [DType::F32, DType::F64] {
        for (a_heads, b_groups) in [(1, 2), (3, 1), (1, 1)] {
            let a = values(&[2, a_heads, m, k], &mut rng)?.to_dtype(dtype)?;
            let b = values(&[b_groups, 3, k, n], &mut rng)?.to_dtype(dtype)?;
            a.set_requires_grad(true)?;
            b.set_requires_grad(true)?;
            let upstream = values(&[2, 3, m, n], &mut rng)?.to_dtype(dtype)?;
            let (x, w, g) = (a.data(), b.data(), upstream.data());
            let mut dx = vec![0.; x.len()];
            let mut dw = vec![0.; w.len()];
            for batch in 0..6 {
                let left = (batch / 3 * a_heads + batch % 3 % a_heads) * m * k;
                let right = (batch % (3 * b_groups)) * k * n;
                for i in 0..m {
                    for p in 0..k {
                        for j in 0..n {
                            let v = g[(batch * m + i) * n + j];
                            dx[left + i * k + p] += v * w[right + p * n + j];
                            dw[right + p * n + j] += v * x[left + i * k + p];
                        }
                    }
                }
            }
            let grads = a.matmul(&b)?.gradients(&[a, b], Some(&upstream), false)?;
            for (actual, expected) in grads.iter().zip([dx, dw]) {
                for (v, reference) in actual.data().into_iter().zip(expected) {
                    let rounded = if dtype == DType::F32 {
                        f64::from(reference as f32)
                    } else {
                        reference
                    };
                    assert_eq!(v.to_bits(), rounded.to_bits());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn empty_broadcast_matmul_has_zero_gradients_for_the_shared_parameter() -> Result<()> {
    for (x_shape, w_shape) in [
        (vec![0, 65, 65], vec![65, 65]),
        (vec![65, 65], vec![0, 65, 65]),
    ] {
        let x = Tensor::ones(&x_shape)?;
        let w = Tensor::ones(&w_shape)?;
        x.set_requires_grad(true)?;
        w.set_requires_grad(true)?;
        let y = x.matmul(&w)?;
        let seed = Tensor::zeros(&y.shape())?;
        let grads = y.gradients(&[x, w], Some(&seed), false)?;
        for (gradient, shape) in grads.iter().zip([x_shape, w_shape]) {
            assert_eq!(gradient.shape(), shape);
            assert!(gradient.data().iter().all(|&x| x == 0.));
        }
    }
    Ok(())
}
