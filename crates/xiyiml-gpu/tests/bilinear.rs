use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Bilinear, ForwardGraph, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn data(shape: &[usize], rng: &mut Rng) -> Result<Tensor> {
    let values = (0..shape.iter().product::<usize>())
        .map(|_| rng.uniform() as f32 - 0.5)
        .collect();
    Tensor::from_f32_values(values, shape.to_vec())
}

fn close(actual: &Tensor, expected: &[f64]) {
    assert_eq!(actual.numel(), expected.len());
    for (i, (a, b)) in actual.data().into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5 * (1. + b.abs()), "{i}: {a} != {b}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pair_forward_and_vjp_match_einsum() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(811);
    for (prefix, a, b, out, bias) in [
        (&[][..], 3, 7, 2, false),
        (&[2, 3], 4, 5, 7, true),
        (&[17], 5, 9, 3, true),
        (&[1], 2, 1, 1, false),
    ] {
        let layer = Bilinear::new(a, b, out, bias, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let x = data(&[prefix, &[a]].concat(), &mut rng)?;
        let y = data(&[prefix, &[b]].concat(), &mut rng)?;
        x.set_requires_grad(true)?;
        y.set_requires_grad(true)?;
        let z = layer.forward_pair(&x, &y)?;
        let dz = data(&z.shape(), &mut rng)?;
        z.backward_with_grad(&dz.data())?;
        let left = gpu.upload(&x)?;
        let right = gpu.upload(&y)?;
        let w = gpu.upload(&layer.weight)?;
        let b = layer.bias.as_ref().map(|t| gpu.upload(t)).transpose()?;
        let grad = gpu.upload(&dz)?;
        let start = gpu.transfer_stats();
        let result = left.bilinear(&right, &w, b.as_ref())?;
        let g = left.bilinear_vjp(&right, &w, b.as_ref(), &grad)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        assert_eq!(result.shape(), z.shape());
        close(&result.to_cpu()?, &z.data());
        for (actual, src) in [
            (&g.grad_left, &x),
            (&g.grad_right, &y),
            (&g.grad_weight, &layer.weight),
        ] {
            assert_eq!(actual.shape(), src.shape());
            close(&actual.to_cpu()?, &src.grad().unwrap());
        }
        assert_eq!(g.grad_bias.is_some(), bias);
        if let Some(db) = g.grad_bias {
            close(&db.to_cpu()?, &layer.bias.unwrap().grad().unwrap());
        }
        assert!(left.bilinear(&right, &left, None).is_err());
        assert!(left.bilinear(&right, &w, Some(&w)).is_err());
        assert!(left.bilinear_vjp(&right, &w, None, &w).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn self_bilinear_without_bias_supports_replay_and_direct_sgd() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(515);
    let layer = Bilinear::new(4, 4, 2, false, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    let x = data(&[5, 4], &mut rng)?;
    let input = gpu.upload(&x)?;
    let weight = gpu.upload(&layer.weight)?;
    assert!(
        input
            .bilinear(&input.reshape(&[1, 5, 4])?, &weight, None)
            .is_err()
    );
    let mut net = gpu.accelerate(&layer)?;
    let labels = [0, 1, 1, 0, 1];
    let ids = gpu.class_labels(&labels)?;
    let mut opt = Sgd::new(layer.parameters(), 0.02)?;
    for _ in 0..2 {
        opt.zero_grad();
        let y = layer.forward(&x)?;
        let loss = loss::cross_entropy(&y, &labels)?;
        loss.backward()?;
        opt.step()?;
        close(
            &net.step(&input, Target::Resident(&ids), 0.02)?.to_cpu()?,
            &loss.data(),
        );
    }
    let reference = layer.weight.data();
    net.sync_to_cpu()?;
    close(&layer.weight, &reference);
    let asymmetric = Bilinear::new(4, 3, 2, false, &mut rng)?;
    asymmetric.to_dtype(DType::F32)?;
    assert!(gpu.accelerate(&asymmetric)?.forward(&input).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_bilinear_updates_once_and_backpropagates_both_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(71);
    let x = data(&[11, 4], &mut rng)?;
    let labels = (0..11).map(|i| i % 3).collect::<Vec<_>>();
    let input = gpu.upload(&x)?;
    let ids = gpu.class_labels(&labels)?;
    for out in [3, 6] {
        let linear = Linear::new(4, 5, true, &mut rng)?;
        let layer = Bilinear::new(5, 5, out, true, &mut rng)?;
        let mut g = ForwardGraph::new();
        let h = g.apply(g.input(), &linear)?;
        let a = g.apply(h, &layer)?;
        let b = g.apply(h, &layer)?;
        g.add(a, b)?;
        g.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate_graph(&g)?;
        assert!(net.cpu_layers().is_empty() && net.supports_training());
        let mut opt = Sgd::new(g.parameters(), 0.03)?;
        for _ in 0..3 {
            opt.zero_grad();
            let expected = g.forward(&x)?;
            close(&net.forward(&input)?.to_cpu()?, &expected.data());
            let loss = loss::cross_entropy(&expected, &labels)?;
            loss.backward()?;
            opt.step()?;
            let before = gpu.transfer_stats();
            let actual = net.step(&input, Target::Resident(&ids), 0.03)?;
            assert_eq!(
                gpu.transfer_stats().since(before),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&actual.to_cpu()?, &loss.data());
        }
        let reference: Vec<_> = g.parameters().iter().map(Tensor::data).collect();
        net.sync_to_cpu()?;
        for (p, values) in g.parameters().iter().zip(reference) {
            close(p, &values);
        }
    }
    Ok(())
}
