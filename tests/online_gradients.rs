use xiyiml::{
    DType, Result, Tensor,
    optim::Sgd,
    snn::online::{Fptt, Pass},
};

#[test]
fn transient_cotangent_rounds_before_joins_and_preserves_requested_values() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::full(&[5], 0.75, dtype)?;
        x.set_requires_grad(true)?;
        let left = x.scale(2.)?;
        let right = x.scale(-3.)?;
        let joined = left.add(&right)?.add(&left)?.add(&right)?;
        let loss = joined.scale(1. / 3.)?.sum()?;
        let raw = loss.gradients(std::slice::from_ref(&x), None, false)?;
        let requested = loss.gradients(&[x.clone(), left, right, joined], None, false)?;
        let with_graph = loss.gradients(&[x], None, true)?;
        assert_eq!(raw[0].data(), requested[0].data());
        assert_eq!(raw[0].data(), with_graph[0].data());
    }
    Ok(())
}

#[test]
fn exact_scales_match_separate_f32_regularizer_operations() -> Result<()> {
    let p = Tensor::from_f32_values((1..=32).map(|i| i as f32 / 17.).collect(), vec![32])?;
    let mut expected = p.copy();
    let mut avg = p.copy();
    let mut prev = p.scale(0.)?;
    p.set_requires_grad(true)?;
    let mut optimizer = Sgd::new(vec![p.clone()], 0.125)?;
    let mut online = Fptt::new(&optimizer, 0.25)?;
    let input = Tensor::from_f32_values(vec![0.3, -0.9, 0.17, 0.25], vec![4, 1])?;
    online.train(
        &mut optimizer,
        &input,
        &input,
        &mut None,
        |x, _, _, pass| {
            let scale = if pass == Pass::Probe { -2. } else { 1. };
            Ok((p.scale(x.item()? * scale)?.sum()?, ()))
        },
    )?;
    for (i, value) in input.data().into_iter().enumerate() {
        let center = avg.add(&prev.scale(2.)?)?;
        let penalty = expected.sub(&center)?.scale(0.25 / 32.)?;
        let grad = Tensor::full(&[32], value, DType::F32)?.add(&penalty)?;
        expected = expected.sub(&grad.scale(0.125)?)?;
        if i < 3 {
            prev = Tensor::full(&[32], -2. * value, DType::F32)?;
            avg = expected.add(&avg)?.scale(0.5)?.sub(&prev.scale(2.)?)?;
        }
    }
    assert_eq!(p.data(), expected.data());
    assert_eq!(online.running_average()[0].data(), avg.data());
    Ok(())
}

#[test]
fn wide_online_updates_preserve_non_tile_aligned_weights_and_means() -> Result<()> {
    use xiyiml::{
        cpu, loss,
        nn::{Linear, Module},
        random::Rng,
    };
    let run = |threads| -> Result<Vec<f64>> {
        cpu::set_num_threads(threads)?;
        let mut rng = Rng::new(597);
        let layer = Linear::new(251, 129, true, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let mut frames = |width| {
            Tensor::from_f32_values(
                (0..2 * 117 * width)
                    .map(|_| rng.uniform() as f32 - 0.5)
                    .collect(),
                vec![2, 117, width],
            )
        };
        let input = frames(251)?;
        let target = frames(129)?;
        let mut optimizer = Sgd::new(layer.parameters(), 0.0625)?;
        let mut fptt = Fptt::new(&optimizer, 0.3)?;
        let mut history =
            fptt.train(&mut optimizer, &input, &target, &mut None, |x, y, _, _| {
                Ok((loss::mse(&layer.forward(x)?, y)?, ()))
            })?;
        for param in layer.parameters().iter().chain(&fptt.running_average()) {
            history.extend(param.data());
        }
        Ok(history)
    };
    let threads = cpu::num_threads();
    let a = run(1)?;
    let b = run(4)?;
    cpu::set_num_threads(threads)?;
    assert_eq!(a, b);
    Ok(())
}

#[test]
fn frame_panels_follow_identity_version_and_trimmed_rows() -> Result<()> {
    use xiyiml::{
        cpu,
        nn::{Linear, Module},
        random::Rng,
    };
    let layer = Linear::new(96, 64, false, &mut Rng::new(59))?;
    layer.to_dtype(DType::F32)?;
    let x = Tensor::full(&[96, 96], 1., DType::F32)?;
    let other = Tensor::full(&[96, 96], 2., DType::F32)?;
    let check = |x: &Tensor, valid: usize, expected: f64| -> Result<()> {
        let value = layer.forward(x)?;
        let mut data = vec![1f32; 96 * 64];
        data[valid * 64..].fill(0.);
        let seed = Tensor::from_f32_values(data, vec![96, 64])?;
        let grad = value.gradients(&layer.parameters(), Some(&seed), false)?;
        assert!(grad[0].data().iter().all(|&v| v == expected));
        Ok(())
    };
    let _frame = cpu::cache_online_input(&x);
    check(&x, 96, 96.)?;
    check(&x, 76, 76.)?;
    check(&other, 96, 192.)?;
    {
        let _inner = cpu::cache_online_input(&other);
        check(&other, 96, 192.)?;
        check(&x, 96, 96.)?;
    }
    check(&x, 96, 96.)?;
    x.assign(&vec![3.; x.numel()])?;
    check(&x, 96, 288.)
}

#[test]
fn repeated_weight_vjps_leave_earlier_gradients_and_views_intact() -> Result<()> {
    use xiyiml::{
        cpu::{self, LinearPrecision},
        nn::{Linear, Module},
        random::Rng,
    };
    let mut rng = Rng::new(11);
    for (rows, inputs, outputs) in [(128, 256, 128), (33, 131, 129)] {
        let layer = Linear::new(inputs, outputs, false, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let x = Tensor::full(&[rows, inputs], 0.5, DType::F32)?;
        let _frame = cpu::cache_online_input(&x);
        let mut retained = Vec::new();
        for precision in [LinearPrecision::Float64, LinearPrecision::Float32] {
            let output = cpu::with_linear_precision(precision, || layer.forward(&x))?;
            for seed in [2., -0.5, 0., 0.25] {
                let upstream = Tensor::full(&[rows, outputs], seed, DType::F32)?;
                let grad = output.gradients(&layer.parameters(), Some(&upstream), false)?;
                let expected = seed * 0.5 * rows as f64;
                assert!(grad[0].data().iter().all(|&v| v == expected));
                retained.push((grad[0].select(0, -1)?, expected));
            }
        }
        for (row, expected) in retained {
            assert_eq!(row.data(), vec![expected; inputs]);
        }
    }
    Ok(())
}
