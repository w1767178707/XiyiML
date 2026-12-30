use std::{env, path::PathBuf};

use xiyiml::{DType, Result, Tensor, nn};
use xiyiml_gpu::{NativeBf16Activation, NativeBf16Layer, NativeBf16Linear, NativeBf16Model};

fn executable() -> PathBuf {
    env::var_os("XIYIML_BF16_WORKER")
        .expect("set XIYIML_BF16_WORKER to the executable built by tools/build_native_bf16.py")
        .into()
}

fn fixture(size: usize, seed: usize) -> Vec<f32> {
    (0..size)
        .map(|i| {
            let v = ((i * i * seed + 3 * i + seed) % 31 + 1) as f32 / 32.;
            if i % 3 == 0 { -v } else { v }
        })
        .collect()
}

fn bf(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

fn check(t: &Tensor, expected: &[f32]) {
    assert_eq!(t.dtype(), DType::BF16);
    let actual = t.data();
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a, f64::from(b), "element {i}");
    }
}

#[test]
fn invalid_weights_are_rejected_before_launch() -> Result<()> {
    for (t, reason) in [
        (Tensor::full(&[3], 1., DType::F32)?, "expected weight"),
        (Tensor::full(&[2, 3], 1., DType::F64)?, "F32 or BF16"),
        (
            Tensor::full(&[2, 3], f64::NAN, DType::BF16)?,
            "finite values",
        ),
        (
            Tensor::full(&[2, 3], f32::MAX as f64, DType::F32)?,
            "finite values",
        ),
    ] {
        let err = NativeBf16Linear::new("missing-worker", &t).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA BF16 device and XIYIML_BF16_WORKER"]
fn tiled_linear_gradients_and_repeated_sgd_match_scalar_reference() -> Result<()> {
    let (m, n, k) = (34, 19, 31);
    let x = fixture(m * k, 5);
    let t = fixture(m * n, 7);
    let mut w = fixture(n * k, 3);
    let initial = Tensor::from_f32_values(w.clone(), vec![n, k])?;
    let mut net = NativeBf16Linear::new(executable(), &initial)?;
    println!("device {} M={m} N={n} K={k}", net.device_name());
    assert!(net.step(0.125).is_err());
    assert!(net.gradients().is_err());
    check(&net.weight()?, &w);
    let input = Tensor::from_f32_values(x.clone(), vec![2, 17, k])?.to_dtype(DType::BF16)?;
    let target = Tensor::from_f32_values(t.clone(), vec![2, 17, n])?;
    net.bind(&input, &target)?;
    assert!(
        net.bind(&input, &Tensor::full(&[m, n], 0., DType::F32)?)
            .is_err()
    );
    assert!(net.bind(&target, &input).is_err());
    assert!(net.train_steps(0, 1.).is_err());
    for lr in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(net.step(lr).is_err());
    }

    let mut loss = 0.;
    for pass in 0..3 {
        let mut y = vec![0.; m * n];
        let mut dy = vec![0.; m * n];
        loss = 0.;
        for i in 0..m {
            for j in 0..n {
                let p = i * n + j;
                y[p] = bf((0..k).map(|d| x[i * k + d] * w[j * k + d]).sum());
                let error = y[p] - t[p];
                loss += f64::from(error).powi(2);
                dy[p] = bf(error * (2. / (m * n) as f32));
            }
        }
        loss /= (m * n) as f64;
        let mut dw = vec![0.; n * k];
        for j in 0..n {
            for d in 0..k {
                dw[j * k + d] = bf((0..m).map(|i| dy[i * n + j] * x[i * k + d]).sum());
            }
        }
        if pass == 0 {
            let mut dx = vec![0.; m * k];
            for i in 0..m {
                for d in 0..k {
                    dx[i * k + d] = bf((0..n).map(|j| dy[i * n + j] * w[j * k + d]).sum());
                }
            }
            let grads = net.gradients()?;
            assert_eq!(grads.output.shape(), target.shape());
            assert_eq!(grads.input_gradient.shape(), input.shape());
            assert_eq!(grads.weight_gradient.shape(), initial.shape());
            check(&grads.output, &y);
            check(&net.forward()?, &y);
            check(&grads.weight_gradient, &dw);
            check(&grads.input_gradient, &dx);
            check(&net.weight()?, &w);
            assert!((f64::from(grads.loss) - loss).abs() < 2e-5);
            println!("initial MSE {} reference {loss}", grads.loss);
        }
        for (a, b) in w.iter_mut().zip(dw) {
            *a = bf(*a - 0.125 * b);
        }
    }
    let measured = net.train_steps(3, 0.125)?;
    println!("third MSE {measured} reference {loss}");
    assert!((f64::from(measured) - loss).abs() < 2e-5);
    check(&net.weight()?, &w);

    // Rebind to a vector, then reuse a much larger input than the pipe buffer.
    for leading in [vec![], vec![1100]] {
        let shape = |width| leading.iter().copied().chain([width]).collect::<Vec<_>>();
        let x = Tensor::full(&shape(k), 0., DType::F32)?;
        let t = Tensor::full(&shape(n), 1., DType::BF16)?;
        net.bind(&x, &t)?;
        assert_eq!(net.forward()?.shape(), t.shape());
        assert_eq!(net.step(0.125)?, 1.);
        check(&net.weight()?, &w);
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA BF16 device and XIYIML_BF16_WORKER"]
fn a_later_nonfinite_step_rolls_back_the_entire_call() -> Result<()> {
    let w = Tensor::full(&[1, 1], 0., DType::BF16)?;
    let x = Tensor::full(&[1, 1], 1., DType::F32)?;
    let mut net = NativeBf16Linear::new(executable(), &w)?;
    net.bind(&x, &x)?;
    // The first update is finite. The next squared residual overflows F32.
    for steps in [2, 8, 9] {
        assert!(net.train_steps(steps, 1e20).is_err());
        check(&net.weight()?, &[0.]);
    }
    assert_eq!(net.step(0.25)?, 1.);
    check(&net.weight()?, &[0.5]);
    Ok(())
}

#[derive(Debug)]
struct Custom {
    first: nn::Linear,
    second: nn::Linear,
}

impl nn::Module for Custom {
    fn parameters(&self) -> Vec<Tensor> {
        let mut parameters = self.first.parameters();
        parameters.extend(self.second.parameters());
        parameters
    }
    fn forward_graph(&self) -> Result<Option<nn::ForwardGraph<'_>>> {
        nn::ForwardGraph::build(|g, x| {
            let h = g.apply(x, &self.first)?;
            let h = g.apply(h, &nn::Relu)?;
            g.apply(h, &self.second)
        })
        .map(Some)
    }
}

#[test]
fn unsupported_models_do_not_launch_a_worker() -> Result<()> {
    let a = NativeBf16Layer::new(Tensor::full(&[3, 2], 1., DType::F32)?, None);
    let b = NativeBf16Layer::new(Tensor::full(&[1, 2], 1., DType::F32)?, None);
    let c = NativeBf16Layer::new(Tensor::full(&[2, 3], 1., DType::F32)?, None);
    for (layers, reason) in [
        (vec![], "at least one"),
        (vec![a.clone(), b.clone()], "incompatible"),
        (
            vec![
                a.clone(),
                c,
                NativeBf16Layer {
                    train_weight: false,
                    ..a
                },
            ],
            "shared",
        ),
        (
            vec![NativeBf16Layer::new(
                b.weight,
                Some(Tensor::full(&[2], 0., DType::F32)?),
            )],
            "bias",
        ),
    ] {
        let error = NativeBf16Model::from_layers("missing", &layers).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
    let unsupported = nn::Sequential::new().add(nn::Relu);
    let error = NativeBf16Model::new("missing", &unsupported).unwrap_err();
    assert!(error.to_string().contains("activation"));
    Ok(())
}

#[test]
#[ignore = "requires a CUDA BF16 device and XIYIML_BF16_WORKER"]
fn custom_graph_gradients_updates_rollback_and_restore() -> Result<()> {
    let model = Custom {
        first: nn::Linear::from_weights(
            Tensor::from_f32_values(vec![1., 0., 0., 2., 1., 1.], vec![3, 2])?,
            Some(Tensor::from_f32_values(vec![0., 0.5, -1.], vec![3])?),
        )?,
        second: nn::Linear::from_weights(
            Tensor::from_f32_values(vec![1., -2., 0.5], vec![1, 3])?,
            Some(Tensor::full(&[1], 0.25, DType::F32)?),
        )?,
    };
    let x = Tensor::from_f32_values(vec![2., -1., -1., 1.], vec![1, 2, 2])?;
    let target = Tensor::from_f32_values(vec![1.25, -3.75], vec![1, 2, 1])?;
    for parameter in nn::Module::parameters(&model) {
        parameter.set_requires_grad(true)?;
    }
    let mut net = NativeBf16Model::new(executable(), &model)?;
    net.bind(&x, &target)?;
    let pass = net.gradients()?;
    assert_eq!(pass.loss, 1.);
    check(&pass.output, &[2.25, -4.75]);
    check(&pass.input_gradient, &[1., 0., 0., 4.]);
    let g = pass.parameter_gradients;
    assert_eq!(g.len(), 2);
    check(&g[0].weight, &[2., -1., -2., 2., 0., 0.]);
    check(g[0].bias.as_ref().unwrap(), &[1., 2., 0.]);
    check(&g[1].weight, &[2., -2.5, 0.]);
    check(g[1].bias.as_ref().unwrap(), &[0.]);

    for steps in [2, 8, 9] {
        assert!(net.train_steps(steps, 1e20).is_err());
        assert_eq!(net.forward()?.data(), pass.output.data());
    }
    assert_eq!(net.step(0.125)?, 1.);
    let state = net.snapshot()?;
    assert_eq!(state[0].activation, NativeBf16Activation::Relu);
    check(&state[0].weight, &[0.75, 0.125, 0.25, 1.75, 1., 1.]);
    check(state[0].bias.as_ref().unwrap(), &[-0.125, 0.25, -1.]);
    check(&state[1].weight, &[0.75, -1.6875, 0.5]);
    check(state[1].bias.as_ref().unwrap(), &[0.25]);
    assert_eq!(model.first.weight.data()[0], 1.);
    let expected = net.train_steps(3, 0.015625)?;
    let y = net.forward()?;
    drop(net);
    let mut resumed = NativeBf16Model::from_layers(executable(), &state)?;
    resumed.bind(&x, &target)?;
    assert_eq!(resumed.train_steps(3, 0.015625)?, expected);
    assert_eq!(resumed.forward()?.data(), y.data());
    Ok(())
}

#[test]
#[ignore = "requires a CUDA BF16 device and XIYIML_BF16_WORKER"]
fn nested_sequential_sigmoid_and_tanh_keep_padding_out_of_loss_and_bias() -> Result<()> {
    let first = nn::Linear::from_weights(Tensor::full(&[17, 1], 0., DType::F32)?, None)?;
    let mut w = vec![0.; 17];
    w[0] = 1.;
    let second = nn::Linear::from_weights(
        Tensor::from_f32_values(w, vec![1, 17])?,
        Some(Tensor::full(&[1], -0.5, DType::F32)?),
    )?;
    let net = nn::Sequential::new()
        .add(nn::Sequential::new().add(first).add(nn::Sigmoid))
        .add(second)
        .add(nn::Tanh);
    let mut model = NativeBf16Model::new(executable(), &net)?;
    let x = Tensor::full(&[1], 1., DType::F32)?;
    model.bind(&x, &x)?;
    let pass = model.gradients()?;
    assert_eq!(pass.loss, 1.);
    check(&pass.output, &[0.]);
    let mut dw = vec![0.; 17];
    dw[0] = -0.5;
    check(&pass.parameter_gradients[0].weight, &dw);
    check(&pass.parameter_gradients[1].weight, &[-1.; 17]);
    check(pass.parameter_gradients[1].bias.as_ref().unwrap(), &[-2.]);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA BF16 device and XIYIML_BF16_WORKER"]
fn frozen_parameters_pass_adjoints_and_preserve_masks_across_restore() -> Result<()> {
    let linear = || {
        nn::Linear::from_weights(
            Tensor::full(&[1, 1], 1., DType::F32)?,
            Some(Tensor::full(&[1], 0., DType::F32)?),
        )
    };
    let first = linear()?;
    let second = linear()?;
    // Frozen output weight must still send dX upstream to the first weight.
    first.weight.set_requires_grad(true)?;
    second.bias.as_ref().unwrap().set_requires_grad(true)?;
    let model = nn::Sequential::new().add(first).add(second);
    let x = Tensor::full(&[1], 1., DType::F32)?;
    let y = Tensor::full(&[1], 0., DType::F32)?;
    let mut net = NativeBf16Model::new(executable(), &model)?;
    net.bind(&x, &y)?;
    assert_eq!(net.step(0.125)?, 1.);
    let state = net.snapshot()?;
    assert!(state[0].train_weight && !state[0].train_bias);
    assert!(!state[1].train_weight && state[1].train_bias);
    check(&state[0].weight, &[0.75]);
    check(state[0].bias.as_ref().unwrap(), &[0.]);
    check(&state[1].weight, &[1.]);
    check(state[1].bias.as_ref().unwrap(), &[-0.25]);
    drop(net);
    let mut resumed = NativeBf16Model::from_layers(executable(), &state)?;
    resumed.bind(&x, &y)?;
    assert_eq!(resumed.step(0.125)?, 0.25);
    let state = resumed.snapshot()?;
    check(&state[0].weight, &[0.625]);
    check(state[0].bias.as_ref().unwrap(), &[0.]);
    check(&state[1].weight, &[1.]);
    check(state[1].bias.as_ref().unwrap(), &[-0.375]);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA BF16 device and XIYIML_BF16_WORKER"]
fn captured_updates_follow_learning_rate_and_batch_changes() -> Result<()> {
    let layer = NativeBf16Layer::new(Tensor::full(&[1, 1], 0., DType::BF16)?, None);
    let create = || NativeBf16Model::from_layers(executable(), std::slice::from_ref(&layer));
    let mut captured = create()?;
    let mut direct = create()?;
    for (rows, target, steps, rate) in [
        (3, 1., 8, 0.125),
        (3, -1., 9, 0.125),
        (3, 0., 2, 0.25),
        (3, 1., 17, 0.0625),
        (9, -1., 8, 0.0625),
        (1, 0.5, 1, 0.25),
    ] {
        let x = Tensor::full(&[rows, 1], 1., DType::F32)?;
        let y = Tensor::full(&[rows, 1], target, DType::F32)?;
        direct.bind(&x, &y)?;
        let mut expected = 0.;
        for _ in 0..steps {
            expected = direct.step(rate)?;
        }
        let loss = if steps == 1 {
            captured.train_batch(&x, &y, rate)?
        } else {
            captured.bind(&x, &y)?;
            captured.train_steps(steps, rate)?
        };
        assert_eq!(loss, expected);
        assert_eq!(
            captured.snapshot()?[0].weight.data(),
            direct.snapshot()?[0].weight.data()
        );
        assert!(captured.train_batch(&y, &x, f32::NAN).is_err());
        assert_eq!(captured.forward()?.data(), direct.forward()?.data());
    }
    Ok(())
}
