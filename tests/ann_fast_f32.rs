use xiyiml::{
    DType, Result, Tensor,
    cpu::{self, LinearPrecision},
    nn::functional as f,
};

#[test]
fn fast_scope_keeps_vjp_policy_and_orders_partial_tiles() -> Result<()> {
    let (m, k, n) = (33, 259, 131);
    let values = |count: usize| {
        (0..count)
            .map(|i| ((i as f32) * 0.13).sin() * 0.73)
            .collect::<Vec<_>>()
    };
    let (x, w, g) = (values(m * k), values(n * k), values(m * n));
    let t = |v: Vec<f32>, shape: [usize; 2]| -> Result<Tensor> {
        let t = Tensor::from_f32_values(v, shape.to_vec())?;
        t.set_requires_grad(true)?;
        Ok(t)
    };
    let a = t(x.clone(), [m, k])?;
    let b = t(w.clone(), [n, k])?;
    let upstream = t(g.clone(), [m, n])?;
    let y = cpu::with_fast_f32(|| {
        assert_eq!(cpu::linear_precision(), LinearPrecision::Float32);
        assert_eq!(cpu::matmul_precision(), LinearPrecision::Float32);
        cpu::with_matmul_precision(LinearPrecision::Float64, || {
            assert_eq!(cpu::linear_precision(), LinearPrecision::Float32)
        });
        f::linear(&a, &b, None)
    })?;
    assert_eq!(cpu::matmul_precision(), LinearPrecision::Float64);
    assert_eq!(cpu::linear_precision(), LinearPrecision::Float64);
    let grads = y.gradients(&[a, b], Some(&upstream), false)?;
    let (out, dx, dw) = (y.data(), grads[0].data(), grads[1].data());
    let acc = |s: f32, x: f32, w: f32| {
        if cfg!(target_feature = "fma") {
            x.mul_add(w, s)
        } else {
            s + x * w
        }
    };
    for i in [0, 1, m - 1] {
        for j in [0, 15, n - 1] {
            assert_eq!(
                out[i * n + j],
                f64::from((0..k).fold(0f32, |s, p| acc(s, x[i * k + p], w[j * k + p])))
            );
        }
        for p in [0, 17, k - 1] {
            assert_eq!(
                dx[i * k + p],
                f64::from((0..n).fold(0f32, |s, j| acc(s, g[i * n + j], w[j * k + p])))
            );
        }
    }
    for j in [0, 16, n - 1] {
        for p in [0, 16, k - 1] {
            assert_eq!(
                dw[j * k + p],
                f64::from((0..m).fold(0f32, |s, i| acc(s, g[i * n + j], x[i * k + p])))
            );
        }
    }
    Ok(())
}

#[test]
fn f32_softmax_handles_range_reduction_tails_and_special_values() -> Result<()> {
    for width in [7, 8, 9, 16, 31, 128, 257, 4097] {
        let mut x = (0..width * 3)
            .map(|i| -80. * ((i * 53) % 4097) as f32 / 4097.)
            .collect::<Vec<_>>();
        x[width] = -100.;
        x[2 * width] = -90.;
        let a = Tensor::from_f32_values(x, vec![3, width])?;
        a.set_requires_grad(true)?;
        let d = a.to_dtype(DType::F64)?;
        for log in [false, true] {
            let apply = |x: &Tensor| {
                if log {
                    x.log_softmax_dim(-1)
                } else {
                    x.softmax_dim(-1)
                }
            };
            let (y, z) = (apply(&a)?, apply(&d)?);
            for (i, j) in y.data().iter().zip(z.data()) {
                assert!(
                    (i - j).abs() < 1e-43 + 5e-6 * j.abs().max(if log { 1. } else { 0. }),
                    "{width}, {i} vs {j}"
                );
            }
            let grad = y
                .square()?
                .sum()?
                .gradients(std::slice::from_ref(&a), None, true)?;
            let h = grad[0]
                .sum()?
                .gradients(std::slice::from_ref(&a), None, false)?;
            assert!(h[0].data().iter().all(|v| v.is_finite()));
        }
    }
    for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut data = vec![special; 16];
        if special != f32::NEG_INFINITY {
            data[1] = 1.;
        }
        let z = Tensor::from_f32_values(data, vec![16])?;
        assert!(z.softmax(0)?.data().iter().all(|v| v.is_nan()));
        assert!(z.log_softmax(0)?.data().iter().all(|v| v.is_nan()));
    }
    Ok(())
}

#[test]
fn row_norm_frozen_parameters_and_input() -> Result<()> {
    for i in 0..3 {
        let x = Tensor::new_with_dtype(vec![1., -1., 2., -2.], [2, 2], DType::F32)?;
        let w = Tensor::full(&[2], 1., DType::F32)?;
        let b = Tensor::full(&[2], 0., DType::F32)?;
        let train = [&x, &w, &b][i];
        train.set_requires_grad(true)?;
        let z = f::layer_norm(&x, &[2], Some(&w), Some(&b), 1e-5)?
            .square()?
            .sum()?;
        let dx = z.gradients(std::slice::from_ref(train), None, false)?;
        let reference = z.gradients(std::slice::from_ref(train), None, true)?;
        for (a, b) in dx[0].data().iter().zip(reference[0].data()) {
            assert!((a - b).abs() < 3e-6);
        }
    }
    Ok(())
}

#[test]
fn scoped_matmul_vjp_handles_shared_rhs_and_non_square_tails() -> Result<()> {
    let (batch, m, k, n) = (3, 49, 209, 141);
    let values = |size, step| {
        (0..size)
            .map(|i: usize| (((i * step) % 43) as f32 - 21.) * 0.0031)
            .collect::<Vec<f32>>()
    };
    let (a, b, g) = (
        values(batch * m * k, 3usize),
        values(k * n, 7usize),
        values(batch * m * n, 17usize),
    );
    let x = Tensor::from_f32_values(a.clone(), vec![batch, m, k])?;
    let w = Tensor::from_f32_values(b.clone(), vec![k, n])?;
    x.set_requires_grad(true)?;
    w.set_requires_grad(true)?;
    let seed = Tensor::from_f32_values(g.clone(), vec![batch, m, n])?;
    let y = cpu::with_fast_f32(|| x.matmul(&w))?;
    let vjp = y.gradients(&[x, w], Some(&seed), false)?;
    let (da, db) = (vjp[0].data(), vjp[1].data());
    let acc = |s: f32, v: f32, w: f32| {
        if cfg!(target_feature = "fma") {
            v.mul_add(w, s)
        } else {
            s + v * w
        }
    };
    for i in [0, m, batch * m - 1] {
        for j in [0, k - 1] {
            let expected = (0..n).fold(0., |s, p| acc(s, g[i * n + p], b[j * n + p]));
            assert_eq!(da[i * k + j], f64::from(expected));
        }
    }
    for i in [0, 15, k - 1] {
        for j in [0, n - 1] {
            let expected = (0..batch * m).fold(0., |s, p| acc(s, a[p * k + i], g[p * n + j]));
            assert_eq!(db[i * n + j], f64::from(expected));
        }
    }
    Ok(())
}

#[test]
fn log_softmax_keeps_rows_and_gradient_seeds_aligned_across_workers() -> Result<()> {
    let (m, n) = (1031usize, 257usize);
    let shape = vec![m, n];
    let values: Vec<_> = (0..m * n)
        .map(|i| ((i * 13 % 181) as f32 - 90.) * 0.5)
        .collect();
    let seeds: Vec<_> = (0..m * n).map(|i| (i * 19 % 47) as f32 * 0.01).collect();
    let x = Tensor::from_f32_values(values.clone(), shape.clone())?;
    x.set_requires_grad(true)?;
    let g = Tensor::from_f32_values(seeds.clone(), shape)?;
    let y = x.log_softmax(1)?;
    let dx = y.gradients(&[x], Some(&g), false)?[0].data();
    for ((v, u), dx) in values
        .chunks_exact(n)
        .zip(seeds.chunks_exact(n))
        .zip(dx.chunks_exact(n))
    {
        let denom: f64 = v.iter().map(|&a| f64::from(a).exp()).sum();
        let sum: f64 = u.iter().copied().map(f64::from).sum();
        for ((&a, &b), &grad) in v.iter().zip(u).zip(dx) {
            let expected = f64::from(b) - sum * (f64::from(a).exp() / denom);
            assert!((grad - expected).abs() < 2e-6 * (1. + expected.abs()));
        }
    }
    Ok(())
}

#[test]
fn typed_activation_vjps_match_wide_seeds_on_strided_ports() -> Result<()> {
    let make = |freq: f32| {
        Tensor::from_f32_values(
            (0..7 * 257).map(|i| (i as f32 * freq).sin()).collect(),
            vec![257, 7],
        )?
        .transpose(0, 1)
    };
    let x = make(0.3)?;
    let seed = make(0.7)?;
    x.set_requires_grad(true)?;
    for y in [x.relu()?, x.softmax(1)?, x.log_softmax(1)?] {
        let result = y.gradients(std::slice::from_ref(&x), Some(&seed), false)?;
        y.backward_with_grad(&seed.data())?;
        let wide: Vec<_> = x
            .grad()
            .unwrap()
            .into_iter()
            .map(|v| f64::from(v as f32))
            .collect();
        assert_eq!(result[0].data(), wide);
        x.zero_grad();
    }
    Ok(())
}

#[test]
fn double_softmax_matches_reference_across_range_reductions_and_tails() -> Result<()> {
    for width in [31, 32, 33, 255, 256, 513] {
        let mut values: Vec<f64> = (0..width)
            .map(|i| -((i * 317 % 1047) as f64 + 0.5) * std::f64::consts::LN_2)
            .collect();
        values[0] = 0.;
        values[1] = -744.;
        values[2] = f64::NEG_INFINITY;
        let y = Tensor::new(values.clone(), vec![width])?.softmax(0)?;
        let sum = values.iter().map(|v| v.exp()).sum::<f64>();
        for (a, v) in y.data().iter().zip(values) {
            let expected = v.exp() / sum;
            assert!(
                (a - expected).abs() <= 3e-15 * expected + f64::from_bits(2),
                "{a} vs {expected}"
            );
        }
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let y = Tensor::full(&[2, 64], value, DType::F64)?.softmax(1)?;
        assert!(y.data().iter().all(|v| v.is_nan()));
    }
    Ok(())
}

#[test]
fn channel_broadcast_matches_expanded_forward_and_both_derivatives() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..90).map(|i| i as f64 / 17.).collect(),
            vec![2, 3, 5, 3],
            dtype,
        )?
        .transpose(2, 3)?;
        let y = Tensor::new_with_dtype(vec![1., -2., 3., 4., -5., 6.], vec![2, 3, 1, 1], dtype)?;
        x.set_requires_grad(true)?;
        y.set_requires_grad(true)?;
        let full = y.expand(&[2, 3, 3, 5])?;
        let seed = Tensor::full(&[2, 3, 3, 5], 0.25, dtype)?;
        for op in [Tensor::add, Tensor::sub, Tensor::mul, Tensor::div] {
            let a = op(&x, &y)?;
            let b = op(&x, &full)?;
            assert_eq!(a.data(), b.data());
            let inputs = [x.clone(), y.clone()];
            let grad = a.gradients(&inputs, Some(&seed), false)?;
            let reference = b.gradients(&inputs, Some(&seed), false)?;
            for (u, v) in grad.iter().zip(reference) {
                assert!(
                    u.data().iter().zip(v.data()).all(
                        |(a, b)| (a - b).abs() < if dtype == DType::F32 { 1e-5 } else { 1e-12 }
                    )
                );
            }
        }
    }
    Ok(())
}

#[test]
fn dense_vjp_reloads_aliased_inputs_seeds_and_weights() -> Result<()> {
    use xiyiml::{autograd::module_vjp, nn::Linear};
    let (m, k, n) = (65, 257, 259);
    let x = Tensor::full(&[m, k], 1., DType::F32)?;
    let weight = Tensor::full(&[n, k], 1., DType::F32)?;
    weight.set_requires_grad(true)?;
    let model = Linear::from_weights(weight.clone(), None)?;
    let seed = Tensor::full(&[m, n], 1., DType::F32)?;
    for (input, w, v) in [(1., 1., 1.), (2., 1., 1.), (2., -0.5, 1.), (2., -0.5, -2.)] {
        if x.data()[0] != input {
            x.detach().assign(&vec![input; m * k])?;
        }
        if weight.data()[0] != w {
            weight.detach().assign(&vec![w; k * n])?;
        }
        if seed.data()[0] != v {
            seed.detach().assign(&vec![v; m * n])?;
        }
        let result = module_vjp(&model, &[&x], &[&seed])?;
        let dx = result.inputs[0].as_ref().unwrap();
        let dw = result.parameters[&weight.id()].as_ref().unwrap();
        assert!(dx.data().iter().all(|&z| z == n as f64 * w * v));
        assert!(dw.data().iter().all(|&z| z == m as f64 * input * v));
        assert!(
            result.outputs[0]
                .data()
                .iter()
                .all(|&z| z == k as f64 * input * w)
        );
        assert!(!x.requires_grad() && weight.grad().is_none());
    }
    Ok(())
}
