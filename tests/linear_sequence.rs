use xiyiml::{
    DType, Result, Tensor, amp, cpu,
    nn::{Linear, Module, Relu, Sequential, Tanh},
    no_grad, profiler,
    random::Rng,
};

#[test]
fn consecutive_projections_match_individual_layers_after_updates() -> Result<()> {
    let (rows, inputs, hidden, classes) = (65, 97, 131, 75);
    let mut rng = Rng::new(826);
    let network = Sequential::new()
        .add(Linear::new(inputs, hidden, true, &mut rng)?)
        .add(Relu)
        .add(Linear::new(hidden, classes, false, &mut rng)?)
        .add(Tanh);
    network.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        (0..rows * inputs)
            .map(|i| (i % 19) as f64 / 29. - 0.3)
            .collect(),
        [inputs, rows],
        DType::F32,
    )?
    .transpose(0, 1)?;
    let layer_by_layer = || {
        network
            .iter_named()
            .try_fold(x.clone(), |t, (_, layer)| layer.forward(&t))
    };
    let parameters = network.parameters();
    for i in [0, 2] {
        let w = &parameters[i];
        let next = w.data().iter().map(|v| -1.1 * v).collect::<Vec<_>>();
        w.detach().assign(&next)?;
        for precision in [cpu::LinearPrecision::Float64, cpu::LinearPrecision::Float32] {
            cpu::with_linear_precision(precision, || -> Result<()> {
                cpu::set_num_threads(1)?;
                let expected = no_grad(layer_by_layer)?.data_f32_bits()?;
                for threads in [2, 4] {
                    cpu::set_num_threads(threads)?;
                    let out = no_grad(|| network.forward(&x))?;
                    assert!(!out.requires_grad());
                    assert_eq!(out.data_f32_bits()?, expected);
                }
                Ok(())
            })?;
        }
    }
    let seed = Tensor::ones(&[rows, classes])?.to_dtype(DType::F32)?;
    let result = network.forward(&x)?;
    let gradients = result.gradients(&parameters, Some(&seed), false)?;
    let expected = layer_by_layer()?;
    let reference = expected.gradients(&parameters, Some(&seed), false)?;
    for (a, b) in gradients.iter().zip(reference) {
        assert_eq!(a.data_f32_bits()?, b.data_f32_bits()?);
    }
    Ok(())
}

#[test]
fn sequence_keeps_leading_axes_and_respects_profiler_and_autocast() -> Result<()> {
    let mut rng = Rng::new(99);
    let model = Sequential::new()
        .add(Linear::new(64, 128, false, &mut rng)?)
        .add(Relu)
        .add(Linear::new(128, 64, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        (0..64 * 64).map(|i| (i % 11) as f64 / 7. - 0.5).collect(),
        [8, 8, 64],
        DType::F32,
    )?;
    no_grad(|| -> Result<()> {
        let eager = || {
            model
                .iter_named()
                .try_fold(x.clone(), |t, (_, layer)| layer.forward(&t))
        };
        let expected = eager()?.data_f32_bits()?;
        let actual = model.forward(&x)?;
        assert_eq!(actual.shape(), [8, 8, 64]);
        assert_eq!(actual.data_f32_bits()?, expected);
        let (profiled, report) = profiler::profile(Default::default(), || model.forward(&x))?;
        assert_eq!(profiled.data_f32_bits()?, expected);
        let ops = report.key_averages(false);
        for (op, calls) in [("nn::linear", 2), ("tensor::relu", 1)] {
            assert_eq!(ops.iter().find(|v| v.name == op).unwrap().calls, calls);
        }
        amp::autocast(Default::default(), || {
            let actual = model.forward(&x)?;
            assert_eq!(actual.dtype(), DType::BF16);
            assert_eq!(actual.data(), eager()?.data());
            Ok(())
        })
    })
}

#[test]
fn smaller_batches_keep_ordered_affine_products_and_adjoints() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for (rows, k, n) in [(16, 32, 64), (27, 77, 45), (32, 64, 95)] {
            let model = Linear::new(k, n, true, &mut Rng::new(8))?;
            model.to_dtype(dtype)?;
            let x = Tensor::new_with_dtype(
                (0..k * rows)
                    .map(|i| ((i * 7 % 59) as f64 - 25.) / 12.)
                    .collect(),
                [k, rows],
                dtype,
            )?
            .transpose(0, 1)?
            .detach();
            x.set_requires_grad(true)?;
            let output = model.forward(&x)?;
            let upstream: Vec<_> = (0..rows * n)
                .map(|i| {
                    if i % 3 == 0 {
                        (i % 37) as f64 / 11.
                    } else {
                        0.
                    }
                })
                .collect();
            output.backward_with_grad(&upstream)?;
            let input = x.data();
            let weight = model.weight.data();
            let bias = model.bias.as_ref().unwrap().data();
            let cast = |v: f64| {
                if dtype == DType::F32 {
                    f64::from(v as f32)
                } else {
                    v
                }
            };
            let mut dx = vec![0.; rows * k];
            let mut dw = vec![0.; n * k];
            let mut y = vec![0.; rows * n];
            for r in 0..rows {
                for j in 0..n {
                    let mut dot = 0.;
                    let g = upstream[r * n + j];
                    for c in 0..k {
                        dot += input[r * k + c] * weight[j * k + c];
                        dx[r * k + c] += g * weight[j * k + c];
                        dw[j * k + c] += g * input[r * k + c];
                    }
                    y[r * n + j] = cast(cast(dot) + bias[j]);
                }
            }
            assert_eq!(output.data(), y);
            assert_eq!(x.grad().unwrap(), dx);
            assert_eq!(model.weight.grad().unwrap(), dw);
        }
    }
    Ok(())
}
