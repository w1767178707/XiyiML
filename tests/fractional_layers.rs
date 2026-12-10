use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    autograd::CheckpointModule,
    checkpoint, loss,
    nn::{
        ChannelShuffle, Flatten, FractionalMaxPool2d, FractionalMaxPool3d, FractionalPoolOutput,
        Linear, Module, Sequential, functional as f,
    },
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/fractional_layers_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x == y || x.is_nan() && y.is_nan() || (x - y).abs() <= tol * (1. + y.abs()),
            "{i}: {x} != {y}"
        );
    }
}
fn tensor(values: &[f64], shape: &[usize], dtype: DType) -> Result<Tensor> {
    Tensor::new_with_dtype(values.to_vec(), shape.to_vec(), dtype)
}

#[test]
fn two_dimensional_native_forward_indices_vjp_hvp_and_unbatched() -> Result<()> {
    let refs = fixture();
    for (dtype, name, tol) in [(DType::F64, "f64", 1e-11), (DType::F32, "f32", 4e-5)] {
        for (label, shape, kernel, output, noncontiguous) in [
            (
                format!("2d.{name}"),
                vec![2, 2, 7, 8],
                [2, 3],
                [4, 4],
                false,
            ),
            (
                format!("2d_nc.{name}"),
                vec![1, 2, 8, 7],
                [3, 2],
                [4, 3],
                true,
            ),
        ] {
            let mut x = tensor(&refs[&*format!("{label}.input")], &shape, dtype)?;
            if noncontiguous {
                x = x.transpose(2, 3)?.copy().transpose(2, 3)?;
                assert!(!x.is_contiguous());
            }
            x.set_requires_grad(true)?;
            let samples = tensor(
                &refs[&*format!("{label}.samples")],
                &[shape[0] + 1, 2, 2],
                dtype,
            )?;
            let (y, indices) =
                f::fractional_max_pool2d(&x, kernel, FractionalPoolOutput::Size(output), &samples)?;
            close(&y.data(), &refs[&*format!("{label}.output")], 0.);
            assert_eq!(indices.dtype(), DType::I64);
            close(&indices.data(), &refs[&*format!("{label}.indices")], 0.);
            let seed = tensor(&refs[&*format!("{label}.seed")], &y.shape(), dtype)?;
            y.backward_with_grad(&seed.data())?;
            close(&x.grad().unwrap(), &refs[&*format!("{label}.grad")], tol);
            let objective = y.sin()?.add(&y.powf(3.)?.scale(0.2)?)?.mul(&seed)?.sum()?;
            let direction = tensor(&refs[&*format!("{label}.direction")], &shape, dtype)?;
            close(
                &objective.hvp(&x, &direction, false)?.data(),
                &refs[&*format!("{label}.hvp")],
                tol,
            );
            let unbatched = x.narrow(0, 0, 1)?.squeeze(Some(0))?;
            let (one, one_indices) = f::fractional_max_pool2d(
                &unbatched,
                kernel,
                FractionalPoolOutput::Size(output),
                &samples,
            )?;
            close(&one.data(), &y.data()[..one.numel()], 0.);
            close(&one_indices.data(), &indices.data()[..one.numel()], 0.);
        }
    }
    Ok(())
}

#[test]
fn three_dimensional_native_forward_indices_vjp_hvp() -> Result<()> {
    let refs = fixture();
    for (dtype, name, tol) in [(DType::F64, "f64", 1e-11), (DType::F32, "f32", 4e-5)] {
        let label = format!("3d.{name}");
        let x = tensor(&refs[&*format!("{label}.input")], &[1, 2, 6, 7, 8], dtype)?;
        x.set_requires_grad(true)?;
        let samples = tensor(&refs[&*format!("{label}.samples")], &[2, 2, 3], dtype)?;
        let (y, indices) = f::fractional_max_pool3d(
            &x,
            [2, 2, 3],
            FractionalPoolOutput::Size([3, 3, 3]),
            &samples,
        )?;
        close(&y.data(), &refs[&*format!("{label}.output")], 0.);
        close(&indices.data(), &refs[&*format!("{label}.indices")], 0.);
        let seed = tensor(&refs[&*format!("{label}.seed")], &y.shape(), dtype)?;
        y.backward_with_grad(&seed.data())?;
        close(&x.grad().unwrap(), &refs[&*format!("{label}.grad")], tol);
        let objective = y.sin()?.add(&y.powf(3.)?.scale(0.2)?)?.mul(&seed)?.sum()?;
        let direction = tensor(&refs[&*format!("{label}.direction")], &x.shape(), dtype)?;
        close(
            &objective.hvp(&x, &direction, false)?.data(),
            &refs[&*format!("{label}.hvp")],
            tol,
        );
        let (unbatched, ix) = f::fractional_max_pool3d(
            &x.squeeze(Some(0))?,
            [2, 2, 3],
            FractionalPoolOutput::Size([3, 3, 3]),
            &samples,
        )?;
        close(&unbatched.data(), &y.data(), 0.);
        close(&ix.data(), &indices.data(), 0.);
    }
    Ok(())
}

#[test]
fn half_pooling_native_intervals_output_and_reference_gradients() -> Result<()> {
    let refs = fixture();
    for (dtype, name, tol) in [(DType::F16, "f16", 0.003), (DType::BF16, "bf16", 0.03)] {
        for dim in [2, 3] {
            let label = format!("{dim}d.{name}");
            let shape = if dim == 2 {
                vec![1, 2, 9, 10]
            } else {
                vec![1, 1, 7, 8, 9]
            };
            let x = tensor(&refs[&*format!("{label}.input")], &shape, dtype)?;
            x.set_requires_grad(true)?;
            let samples = tensor(
                &refs[&*format!("{label}.samples")],
                &[2, shape[1], dim],
                dtype,
            )?;
            let (y, indices) = if dim == 2 {
                f::fractional_max_pool2d(&x, [2, 2], FractionalPoolOutput::Size([5, 5]), &samples)?
            } else {
                f::fractional_max_pool3d(
                    &x,
                    [2, 2, 2],
                    FractionalPoolOutput::Size([3, 4, 4]),
                    &samples,
                )?
            };
            assert_eq!(y.dtype(), dtype);
            close(&y.data(), &refs[&*format!("{label}.output")], 0.);
            close(&indices.data(), &refs[&*format!("{label}.indices")], 0.);
            let seed = tensor(&refs[&*format!("{label}.seed")], &y.shape(), dtype)?;
            y.backward_with_grad(&seed.data())?;
            close(&x.grad().unwrap(), &refs[&*format!("{label}.grad")], tol);
            // Numeric and graph VJPs use the same fixed-selection gather rule.
            let graph = y
                .gradients(std::slice::from_ref(&x), Some(&seed), true)?
                .remove(0);
            close(&graph.data(), &x.grad().unwrap(), tol);
        }
    }
    Ok(())
}

#[test]
fn maximum_selection_keeps_first_ties_and_last_nan() -> Result<()> {
    let refs = fixture();
    for dim in [2, 3] {
        let shape = if dim == 2 {
            vec![1, 1, 6, 6]
        } else {
            vec![1, 1, 6, 6, 6]
        };
        let samples = Tensor::full(&[1, 1, dim], 0.37, DType::F64)?;
        let call = |input: &Tensor| {
            if dim == 2 {
                f::fractional_max_pool2d(
                    input,
                    [2, 2],
                    FractionalPoolOutput::Size([2, 2]),
                    &samples,
                )
            } else {
                f::fractional_max_pool3d(
                    input,
                    [2, 2, 2],
                    FractionalPoolOutput::Size([2, 2, 2]),
                    &samples,
                )
            }
        };
        let x = Tensor::full(&shape, f64::NEG_INFINITY, DType::F64)?;
        let (_, indices) = call(&x)?;
        close(&indices.data(), &refs[&*format!("ties{dim}.indices")], 0.);
        let mut values = vec![1.; x.numel()];
        values[0] = f64::NAN;
        values[1] = f64::NAN;
        let x = Tensor::parameter(values, shape)?;
        let (y, indices) = call(&x)?;
        close(&y.data(), &refs[&*format!("nan{dim}.output")], 0.);
        close(&indices.data(), &refs[&*format!("nan{dim}.indices")], 0.);
        y.backward_with_grad(&vec![1.; y.numel()])?;
        assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(x.grad().unwrap()[0], 0.);
        assert_eq!(x.grad().unwrap()[1], 1.);
    }
    Ok(())
}

#[test]
fn ratios_single_outputs_empty_outputs_and_empty_batches() -> Result<()> {
    let x = Tensor::new((0..56).map(|v| v as f64).collect(), vec![1, 1, 7, 8])?;
    let samples = Tensor::full(&[1, 1, 2], 0.3, DType::F64)?;
    let size = f::fractional_max_pool2d(&x, [2, 2], FractionalPoolOutput::Size([3, 4]), &samples)?;
    let ratio = f::fractional_max_pool2d(
        &x,
        [2, 2],
        FractionalPoolOutput::Ratio([0.5, 0.5]),
        &samples,
    )?;
    close(&size.0.data(), &ratio.0.data(), 0.);
    close(&size.1.data(), &ratio.1.data(), 0.);
    let one = f::fractional_max_pool2d(&x, [2, 2], FractionalPoolOutput::Size([1, 1]), &samples)?;
    assert_eq!(one.0.data(), vec![55.]);
    let empty = f::fractional_max_pool2d(&x, [2, 2], FractionalPoolOutput::Size([0, 3]), &samples)?;
    assert_eq!(empty.0.shape(), vec![1, 1, 0, 3]);
    let empty_x = Tensor::new(vec![], vec![0, 1, 7, 8])?;
    let empty_samples = Tensor::new(vec![], vec![0, 1, 2])?;
    assert_eq!(
        f::fractional_max_pool2d(
            &empty_x,
            [2, 2],
            FractionalPoolOutput::Size([3, 4]),
            &empty_samples
        )?
        .0
        .shape(),
        vec![0, 1, 3, 4]
    );
    let unbatched = Tensor::new(vec![], vec![0, 7, 8])?;
    let empty_samples = Tensor::new(vec![], vec![1, 0, 2])?;
    assert_eq!(
        f::fractional_max_pool2d(
            &unbatched,
            [2, 2],
            FractionalPoolOutput::Size([3, 4]),
            &empty_samples
        )?
        .0
        .numel(),
        0
    );
    Ok(())
}

#[test]
fn invalid_geometry_samples_and_rng_state_fail_without_mutation() -> Result<()> {
    assert!(FractionalMaxPool2d::new([0, 2], FractionalPoolOutput::Size([2, 2]), 1).is_err());
    for ratio in [0., 1., f64::NAN, f64::INFINITY, -0.5] {
        assert!(
            FractionalMaxPool3d::new([2; 3], FractionalPoolOutput::Ratio([ratio; 3]), 1).is_err()
        );
    }
    let module = FractionalMaxPool2d::new([2, 2], FractionalPoolOutput::Size([3, 3]), 4)?;
    let initial = module.rng_states();
    assert!(module.forward(&Tensor::zeros(&[1, 1, 2, 2])?).is_err());
    assert_eq!(module.rng_states(), initial);
    let x = Tensor::zeros(&[1, 1, 7, 8])?;
    for value in [-0.1, 1., f64::NAN, f64::INFINITY] {
        assert!(
            module
                .forward_with_samples(&x, &Tensor::full(&[1, 1, 2], value, DType::F64)?)
                .is_err()
        );
    }
    assert!(
        module
            .forward_with_samples(&x, &Tensor::zeros(&[1, 1, 3])?)
            .is_err()
    );
    assert!(
        module
            .forward_with_samples(&x, &Tensor::full(&[1, 1, 2], 0.5, DType::F32)?)
            .is_err()
    );
    assert_eq!(module.rng_states(), initial);
    let mut bad = initial.clone();
    bad[0].1.spare = Some(f64::NAN);
    assert!(module.load_rng_states(&bad).is_err());
    assert_eq!(module.rng_states(), initial);
    let x3 = Tensor::zeros(&[1, 1, 6, 6, 6])?;
    let samples = Tensor::full(&[1, 1, 3], 0.5, DType::F64)?;
    assert!(
        f::fractional_max_pool3d(&x3, [2; 3], FractionalPoolOutput::Size([5; 3]), &samples)
            .is_err()
    );
    assert!(
        f::fractional_max_pool2d(
            &Tensor::from_i64(vec![0; 56], vec![1, 1, 7, 8])?,
            [2, 2],
            FractionalPoolOutput::Size([3, 3]),
            &Tensor::from_i64(vec![0; 2], vec![1, 1, 2])?
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn channel_shuffle_preserves_exact_integer_bool_and_arbitrary_rank_views() -> Result<()> {
    let base = i64::MAX - 50;
    let x = Tensor::from_i64((0..12).map(|i| base + i).collect(), vec![1, 6, 2])?;
    let expected = [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11].map(|i| base + i);
    assert_eq!(ChannelShuffle::new(2)?.forward(&x)?.data_i64()?, expected);
    let b = Tensor::from_bool((0..12).map(|i| i % 3 == 0).collect(), vec![1, 6, 2])?;
    assert_eq!(
        f::channel_shuffle(&b, 2)?.data_bool()?,
        [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11].map(|i| i % 3 == 0)
    );
    let mut rank32 = vec![1; 32];
    rank32[1] = 6;
    rank32[2] = 2;
    assert_eq!(
        f::channel_shuffle(&x.reshape(&rank32)?, 2)?.data_i64()?,
        expected
    );
    let noncontiguous = x.transpose(1, 2)?;
    assert_eq!(
        f::channel_shuffle(&noncontiguous, 2)?.shape(),
        vec![1, 2, 6]
    );
    assert_eq!(
        f::channel_shuffle(&Tensor::zeros(&[0, 6, 7])?, 3)?.shape(),
        vec![0, 6, 7]
    );
    assert!(ChannelShuffle::new(0).is_err());
    assert!(f::channel_shuffle(&x, 4).is_err());
    assert!(f::channel_shuffle(&Tensor::zeros(&[1, 6])?, 2).is_err());
    Ok(())
}

#[test]
fn channel_shuffle_gradient_hvp_and_function_transform_composition() -> Result<()> {
    let x = Tensor::parameter(
        (0..24).map(|i| i as f64 * 0.07 - 0.5).collect(),
        vec![2, 6, 2],
    )?;
    let y = f::channel_shuffle(&x, 2)?;
    let objective = y.powf(3.)?.sum()?;
    let direction = x.ones_like()?;
    close(
        &objective.hvp(&x, &direction, false)?.data(),
        &x.data().iter().map(|v| 6. * v).collect::<Vec<_>>(),
        1e-12,
    );
    let gradient = objective
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    close(
        &gradient.data(),
        &x.data().iter().map(|v| 3. * v * v).collect::<Vec<_>>(),
        1e-12,
    );
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let input = x.detach().to_dtype(dtype)?;
        assert_eq!(f::channel_shuffle(&input, 2)?.dtype(), dtype);
    }
    Ok(())
}

fn stochastic_model() -> Result<Sequential> {
    Ok(Sequential::new()
        .add(FractionalMaxPool2d::new(
            [2, 2],
            FractionalPoolOutput::Size([3, 3]),
            34,
        )?)
        .add(Flatten::new(1))
        .add(Linear::new(9, 1, true, &mut Rng::new(5))?))
}

#[test]
fn rng_replay_and_module_checkpoint_preserve_outputs_gradients_and_modes() -> Result<()> {
    let x = Tensor::parameter(
        (0..112).map(|i| (i as f64 * 0.7).sin()).collect(),
        vec![2, 1, 7, 8],
    )?;
    let mut direct = stochastic_model()?;
    let mut recompute = CheckpointModule::new(stochastic_model()?);
    direct.eval();
    recompute.eval();
    let before = direct.rng_states();
    let a = direct.forward(&x)?;
    let after = direct.rng_states();
    assert_ne!(before, after);
    let b = recompute.forward(&x)?;
    close(&a.data(), &b.data(), 0.);
    let ga = a
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    let gb = b
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&ga.data(), &gb.data(), 1e-12);
    assert_eq!(direct.rng_states(), after);
    assert_eq!(recompute.rng_states(), after);
    assert!(!recompute.is_training());
    direct.load_rng_states(&before)?;
    close(&direct.forward(&x)?.data(), &a.data(), 0.);
    // Fixed explicit samples do not advance a layer's stream.
    let pool = FractionalMaxPool3d::new([2; 3], FractionalPoolOutput::Size([2; 3]), 78)?;
    let state = pool.rng_states();
    pool.forward_with_samples(
        &Tensor::zeros(&[1, 1, 6, 6, 6])?,
        &Tensor::full(&[1, 1, 3], 0.5, DType::F64)?,
    )?;
    assert_eq!(pool.rng_states(), state);
    Ok(())
}

#[test]
fn stochastic_training_checkpoint_restores_the_exact_next_update() -> Result<()> {
    let model = stochastic_model()?;
    let x = Tensor::new(
        (0..112).map(|i| (i as f64 * 0.63).sin()).collect(),
        vec![2, 1, 7, 8],
    )?;
    let target = Tensor::new(vec![0.2, -0.4], vec![2, 1])?;
    let mut optimizer = Adam::new(model.parameters(), 0.01)?;
    for _ in 0..4 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &target)?.backward()?;
        optimizer.step()?;
    }
    let path = std::env::temp_dir().join(format!("fractional-training-{}.nfg", std::process::id()));
    let result = (|| -> Result<()> {
        checkpoint::save_training_checkpoint(&path, &model, &optimizer)?;
        let resumed = stochastic_model()?;
        let mut resumed_optimizer = Adam::new(resumed.parameters(), 0.01)?;
        checkpoint::load_training_checkpoint(&path, &resumed, &mut resumed_optimizer)?;
        optimizer.zero_grad();
        resumed_optimizer.zero_grad();
        let a = model.forward(&x)?;
        let b = resumed.forward(&x)?;
        close(&a.data(), &b.data(), 0.);
        loss::mse(&a, &target)?.backward()?;
        loss::mse(&b, &target)?.backward()?;
        optimizer.step()?;
        resumed_optimizer.step()?;
        assert_eq!(optimizer.state_dict(), resumed_optimizer.state_dict());
        for (a, b) in model.parameters().iter().zip(resumed.parameters()) {
            assert_eq!(a.data(), b.data());
        }
        assert_eq!(model.rng_states(), resumed.rng_states());
        assert!(!no_grad(|| model.forward(&x))?.requires_grad());
        Ok(())
    })();
    let _ = std::fs::remove_file(path);
    result
}

#[test]
fn fixed_samples_support_gradcheck_and_vmap_without_rng_effects() -> Result<()> {
    let x = Tensor::parameter((0..30).map(|i| i as f64 * 0.2).collect(), vec![1, 1, 5, 6])?;
    let samples = Tensor::new(vec![0.23, 0.71], vec![1, 1, 2])?;
    let options = FractionalPoolOutput::Size([2, 2]);
    let report = xiyiml::autograd::gradcheck(
        || {
            f::fractional_max_pool2d(&x, [2, 2], options, &samples)?
                .0
                .tanh()
        },
        std::slice::from_ref(&x),
        xiyiml::autograd::GradcheckOptions::default(),
    )?;
    assert!(report.passed(), "{:?}", report.mismatches);
    let batch = Tensor::parameter(
        (0..60).map(|i| (i as f64 * 0.37).sin()).collect(),
        vec![2, 1, 5, 6],
    )?;
    let vectorized = xiyiml::func::vmap(
        |args| Ok(f::fractional_max_pool2d(&args[0], [2, 2], options, &samples)?.0),
        std::slice::from_ref(&batch),
        &[Some(0)],
        0,
    )?;
    let direct = f::fractional_max_pool2d(&batch, [2, 2], options, &samples.expand(&[2, 1, 2])?)?.0;
    close(&vectorized.data(), &direct.data(), 0.);
    let a = vectorized
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&batch), None, false)?
        .remove(0);
    let b = direct
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&batch), None, false)?
        .remove(0);
    close(&a.data(), &b.data(), 0.);
    Ok(())
}
