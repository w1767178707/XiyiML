use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, functional as f},
};

fn close(x: &[f64], y: &[f64], dtype: DType) {
    assert_eq!(x.len(), y.len());
    let tol = if dtype == DType::F32 { 3e-5 } else { 2e-11 };
    for (i, (a, b)) in x.iter().zip(y).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}

fn leaf(shape: &[usize], dtype: DType, shift: f64) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i: usize| ((i * 17 + 5) % 31) as f64 / 10. - shift)
            .collect(),
        shape,
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

#[test]
fn fused_normalization_matches_decomposition_for_views_and_higher_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let input = leaf(&[2, 3, 2], dtype, 1.2)?;
        let x = input.transpose(1, 2)?;
        let w = leaf(&[2, 3], dtype, 0.2)?;
        let b = leaf(&[2, 3], dtype, 1.)?;
        let seed = leaf(&[2, 2, 3], dtype, 0.3)?;
        for (centered, weight, bias) in [
            (true, Some(&w), Some(&b)),
            (true, None, Some(&b)),
            (true, None, None),
            (false, Some(&w), None),
            (false, None, None),
        ] {
            let y = if centered {
                f::layer_norm(&x, &[2, 3], weight, bias, 0.03)?
            } else {
                f::rms_norm(&x, &[2, 3], weight, Some(0.03))?
            };
            let mut args = vec![input.clone()];
            let t = x.reshape(&[2, 6])?;
            let t = if centered {
                t.sub(&t.mean_axis(1, true)?)?
            } else {
                t
            };
            let mut z = t
                .div(&t.square()?.mean_axis(1, true)?.add_scalar(0.03)?.sqrt()?)?
                .reshape(&[2, 2, 3])?;
            if let Some(w) = weight {
                z = z.mul(w)?;
                args.push(w.clone());
            }
            if let Some(b) = bias {
                z = z.add(b)?;
                args.push(b.clone());
            }
            close(&y.data(), &z.data(), dtype);
            for graph in [false, true] {
                let dy = y.gradients(&args, Some(&seed), graph)?;
                let dz = z.gradients(&args, Some(&seed), graph)?;
                for (a, b) in dy.iter().zip(&dz) {
                    close(&a.data(), &b.data(), dtype);
                }
                if graph {
                    let hvp = |dx: &Tensor| {
                        dx.square()?
                            .sum()?
                            .gradients(&[input.clone(), seed.clone()], None, false)
                    };
                    for (a, b) in hvp(&dy[0])?.iter().zip(hvp(&dz[0])?) {
                        close(&a.data(), &b.data(), dtype);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn half_rms_default_uses_f32_epsilon_and_preserves_mixed_dtype_grads() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let x = Tensor::full(&[2, 2], 0.001, dtype)?;
        x.set_requires_grad(true)?;
        let w = Tensor::full(&[2], 1., DType::F32)?;
        w.set_requires_grad(true)?;
        let y = f::rms_norm(&x, &[2], Some(&w), None)?;
        let explicit = f::rms_norm(&x, &[2], Some(&w), Some(f64::from(f32::EPSILON)))?;
        assert_eq!(y.dtype(), dtype);
        assert_eq!(y.data(), explicit.data());
        assert_eq!(y.data(), [0.9453125; 4]);
        let layer = nn::RmsNorm::new(2, None)?;
        assert_eq!(layer.eps(), f64::EPSILON);
        layer.to_dtype(dtype)?;
        assert_eq!(layer.eps(), f64::from(f32::EPSILON));
        assert_eq!(layer.forward(&x)?.data(), y.data());
        let grad = y.sum()?.gradients(&[x, w], None, false)?;
        assert_eq!(grad[0].dtype(), dtype);
        assert_eq!(grad[1].dtype(), DType::F32);
        assert!(grad.iter().all(|t| t.data().iter().all(|v| v.is_finite())));
    }
    Ok(())
}

#[test]
fn batch_rows_matches_decomposition_for_views_running_stats_and_higher_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let input = leaf(&[5, 7], dtype, 1.3)?;
        let x = input.transpose(0, 1)?;
        let seed = leaf(&[7, 5], dtype, 0.7)?;
        let mean = x.mean_axis(0, true)?;
        let centered = x.sub(&mean)?;
        let var = centered.square()?.mean_axis(0, true)?;
        let z = centered.div(&var.add_scalar(0.03)?.sqrt()?)?;
        for affine in [false, true] {
            let layer = nn::BatchNorm1d::new(5, 0.03, 1.)?.affine(affine);
            layer.to_dtype(dtype)?;
            let mut args = vec![input.clone()];
            let expected = if affine {
                layer.weight.assign(&[1.1, -0.4, 0., 0.6, 1.2])?;
                layer.bias.assign(&[0.2, 0.1, -0.1, 0.1, -0.3])?;
                args.extend([layer.weight.clone(), layer.bias.clone()]);
                z.mul(&layer.weight)?.add(&layer.bias)?
            } else {
                z.clone()
            };
            let actual = layer.forward(&x)?;
            close(&actual.data(), &expected.data(), dtype);
            for graph in [false, true] {
                let dy = actual.gradients(&args, Some(&seed), graph)?;
                let dz = expected.gradients(&args, Some(&seed), graph)?;
                for (a, b) in dy.iter().zip(&dz) {
                    close(&a.data(), &b.data(), dtype);
                }
                if graph {
                    let mut higher = vec![input.clone(), seed.clone()];
                    if affine {
                        higher.push(layer.weight.clone());
                    }
                    let hvp = |dx: &Tensor| dx.square()?.sum()?.gradients(&higher, None, false);
                    for (a, b) in hvp(&dy[0])?.iter().zip(hvp(&dz[0])?) {
                        close(&a.data(), &b.data(), dtype);
                    }
                }
            }
            assert_eq!(layer.num_batches_tracked.data_i64()?, [1]);
            close(&layer.running_mean.data(), &mean.data(), dtype);
            close(
                &layer.running_var.data(),
                &var.data().iter().map(|v| v * 7. / 6.).collect::<Vec<_>>(),
                dtype,
            );
        }
    }
    Ok(())
}

#[test]
fn batch_rows_keeps_sub_ulp_means_across_backward_modes() -> Result<()> {
    // The mean of the two different values lies halfway between F32 numbers.
    let x = Tensor::new_with_dtype(vec![1e6, 1e6 + 0.0625], [2, 1], DType::F32)?;
    x.set_requires_grad(true)?;
    let layer = nn::BatchNorm1d::new(1, 1e-4, 0.25)?;
    layer.to_dtype(DType::F32)?;
    let y = layer.forward(&x)?;
    let seed = leaf(&[2, 1], DType::F32, 0.4)?;
    let args = [x, layer.weight.clone(), layer.bias.clone()];
    let first = y.gradients(&args, Some(&seed), false)?;
    let graph = y.gradients(&args, Some(&seed), true)?;
    for (a, b) in first.iter().zip(&graph) {
        close(&a.data(), &b.data(), DType::F32);
    }
    Ok(())
}

#[test]
fn mixed_batch_norm_outside_autocast_matches_explicit_casts_through_second_order() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let native = nn::BatchNorm1d::new(2, 1e-4, 0.25)?;
        let reference = nn::BatchNorm1d::new(2, 1e-4, 0.25)?;
        native.to_dtype(DType::F32)?;
        reference.to_dtype(DType::F32)?;
        let x = leaf(&[4, 2], dtype, 0.75)?;
        let y = native.forward(&x)?;
        let z = reference
            .forward(&x.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?;
        assert_eq!(y.dtype(), dtype);
        assert_eq!(y.data(), z.data());
        assert_eq!(native.running_mean.data(), reference.running_mean.data());
        assert_eq!(native.running_var.data(), reference.running_var.data());
        assert_eq!(native.num_batches_tracked.data_i64()?, [1]);
        let seed = leaf(&[4, 2], dtype, 0.3)?;
        let derivatives = |y: &Tensor, bn: &nn::BatchNorm1d| -> Result<Vec<Tensor>> {
            let args = [x.clone(), bn.weight.clone(), bn.bias.clone()];
            let mut g = y.gradients(&args, Some(&seed), true)?;
            let loss = g[0].to_dtype(DType::F32)?.square()?.sum()?;
            g.extend(loss.gradients(&args[..2], None, false)?);
            Ok(g)
        };
        for (a, b) in derivatives(&y, &native)?
            .iter()
            .zip(derivatives(&z, &reference)?)
        {
            assert_eq!(a.dtype(), b.dtype());
            assert_eq!(a.data(), b.data());
        }
        let mut eval = native;
        eval.eval();
        assert_eq!(eval.forward(&x)?.dtype(), dtype);
        assert_eq!(eval.num_batches_tracked.data_i64()?, [1]);
    }
    Ok(())
}

#[test]
fn group_norm_checks_batch_times_group_size_and_empty_batches() -> Result<()> {
    let layer = nn::GroupNorm::new(4, 4, 1e-5)?;
    assert!(layer.forward(&Tensor::ones(&[1, 4, 1, 1])?).is_err());
    let y = layer.forward(&Tensor::ones(&[2, 4, 1, 1])?)?;
    assert_eq!(y.data(), [0.; 8]);
    assert!(layer.forward(&Tensor::ones(&[2, 8, 1, 1])?).is_err());
    let x = Tensor::zeros(&[0, 4, 1])?;
    x.set_requires_grad(true)?;
    let y = layer.forward(&x)?;
    assert_eq!(y.shape(), x.shape());
    y.backward_with_grad(&[])?;
    assert_eq!(layer.weight.grad().unwrap(), [0.; 4]);
    Ok(())
}

#[test]
fn softmax_handles_scalars_empty_rows_and_strided_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let scalar = leaf(&[], dtype, 0.5)?;
        for dim in [-1, 0] {
            let y = f::softmax(&scalar, dim)?;
            assert!(y.shape().is_empty());
            assert_eq!(y.item()?, 1.);
            assert_eq!(f::log_softmax(&scalar, dim)?.item()?, 0.);
            assert_eq!(
                y.gradients(std::slice::from_ref(&scalar), None, true)?[0].item()?,
                0.
            );
        }
        assert!(f::softmax(&scalar, 1).is_err());
        assert!(f::softmax(&scalar, -2).is_err());
        assert!(
            Tensor::full(&[], f64::INFINITY, dtype)?
                .softmax(0)?
                .item()?
                .is_nan()
        );
        let empty = Tensor::full(&[0, usize::MAX, 2], 0., dtype)?;
        assert_eq!(empty.softmax(0)?.numel(), 0);
        let x = leaf(&[3, 257], dtype, 1.)?;
        let t = x.transpose(0, 1)?;
        let seed = leaf(&[3, 257], dtype, 0.5)?;
        for log in [false, true] {
            let y = if log {
                x.log_softmax(1)?
            } else {
                x.softmax(1)?
            };
            let z = if log {
                t.log_softmax(0)?
            } else {
                t.softmax(0)?
            }
            .transpose(0, 1)?;
            close(&y.data(), &z.data(), dtype);
            for graph in [false, true] {
                let vjp = |o: &Tensor| o.gradients(std::slice::from_ref(&x), Some(&seed), graph);
                close(&vjp(&y)?[0].data(), &vjp(&z)?[0].data(), dtype);
            }
        }
    }
    Ok(())
}

#[test]
fn hard_sigmoid_matches_cpu_double_backward_constant_without_changing_hardswish() -> Result<()> {
    let x = Tensor::parameter(vec![-3., -1., 2., 3.], [4])?;
    let g = Tensor::new(vec![2., -0.375, 1.25, 3.], [4])?;
    let slope = f64::from(1.0_f32 / 6.);
    for graph in [false, true] {
        let grad = |y: Tensor| y.gradients(std::slice::from_ref(&x), Some(&g), graph);
        assert_eq!(
            grad(f::hardsigmoid(&x)?)?[0].data(),
            [0., -0.375 * slope, 1.25 * slope, 0.]
        );
        close(
            &grad(f::hardswish(&x)?)?[0].data(),
            &[0., -0.375 / 6., 1.25 * 7. / 6., 3.],
            DType::F64,
        );
    }
    Ok(())
}
