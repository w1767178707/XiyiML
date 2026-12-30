use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Linear, Module, PaddingMode},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn data(shape: &[usize], shift: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 23 + shift) % 71) as f32 / 47. - 0.6)
            .collect(),
        shape.to_vec(),
    )
}

fn close(y: &Tensor, expected: &[f64]) {
    assert_eq!(y.numel(), expected.len());
    for (a, b) in y.data().iter().zip(expected) {
        assert!((a - b).abs() <= 3e-5 * (1. + b.abs()), "{a} != {b}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pad_and_crop_border_adjoints() -> Result<()> {
    let gpu = Gpu::new()?;
    for mode in [
        PaddingMode::Reflect,
        PaddingMode::Replicate,
        PaddingMode::Circular,
        PaddingMode::Constant(-0.5),
    ] {
        for p in [
            &[-1, 2, 1, -1][..],
            &[2, 1, 1, 2],
            &[3, 3, 2, 2],
            &[1, -2, 0, 1],
            &[-2, 0, 1, -1],
            &[0, 0],
            &[-2, 0, 0, 1],
            &[1, 0, 0, 1, 1, 1],
            &[3, 1, 1, 2, 1, 0],
            &[0, 2, 2, 0, 0, 1],
            &[1, -1, 0, 1, 1, 0],
            &[0, 0, 1, 0, 0, 1, 1, 0],
        ] {
            let x = data(&[2, 2, 3, 4], 7)?;
            x.set_requires_grad(true)?;
            let y = nn::pad(&x, p, mode)?;
            let grad = data(&y.shape(), 2)?;
            y.backward_with_grad(&grad.data())?;
            let gx = gpu.upload(&x)?;
            let gy = gx.pad(p, mode)?;
            let dx = gx.pad_vjp(p, mode, &gpu.upload(&grad)?)?;
            assert_eq!(gy.shape(), y.shape());
            close(&gy.to_cpu()?, &y.data());
            close(&dx.to_cpu()?, &x.grad().unwrap());
        }
    }
    let singleton = data(&[2, 1, 1], 29)?;
    singleton.set_requires_grad(true)?;
    let padding = [3, 2, 1, 4];
    let mode = PaddingMode::Replicate;
    let padded = nn::pad(&singleton, &padding, mode)?;
    let grad = data(&padded.shape(), 5)?;
    padded.backward_with_grad(&grad.data())?;
    let x = gpu.upload(&singleton)?;
    close(&x.pad(&padding, mode)?.to_cpu()?, &padded.data());
    close(
        &x.pad_vjp(&padding, mode, &gpu.upload(&grad)?)?.to_cpu()?,
        &singleton.grad().unwrap(),
    );
    let x = gpu.upload(&data(&[2, 1], 3)?)?;
    for mode in [PaddingMode::Replicate, PaddingMode::Constant(2.)] {
        let padding = if matches!(mode, PaddingMode::Replicate) {
            [4, 3]
        } else {
            [-1, 8]
        };
        let grad = gpu.upload(&Tensor::full(&[2, 8], 1., DType::F32)?)?;
        let dx = x.pad_vjp(&padding, mode, &grad)?.to_cpu()?;
        let v = if padding[0] > 0 { 8. } else { 0. };
        close(&dx, &[v, v]);
    }
    assert!(x.pad(&[0, 1], PaddingMode::Reflect).is_err());
    assert!(x.pad(&[0, isize::MAX], PaddingMode::Constant(0.)).is_err());
    assert!(x.pad(&[0, -1], PaddingMode::Circular).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fused_chain_training_preserves_shared_values_and_adjoint_order() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(195);
    let layer = Linear::new(6, 5, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let v = g.apply(g.input(), &layer)?;
    let v = g.square(v)?;
    let shared = g.affine(v, 0.5, 0.2)?;
    let v = g.sqrt(shared)?;
    let v = g.apply(v, &nn::Silu)?;
    let v = g.log1p(v)?;
    let v = g.sin(v)?;
    let v = g.exp(v)?;
    let v = g.clamp(v, 0.03, 1.6)?;
    let v = g.neg(v)?;
    let v = g.cos(v)?;
    let v = g.apply(v, &nn::Sigmoid)?;
    let v = g.add(v, shared)?;
    g.pad(v, &[1, 1], PaddingMode::Reflect)?;
    g.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&g)?;
    assert_eq!(net.fusion_report().pointwise_eliminated, 8);
    let mut opt = Sgd::new(g.parameters(), 0.02)?;
    let x = data(&[5, 6], 31)?;
    let gx = gpu.upload(&x)?;
    let labels = [1, 5, 6, 0, 3];
    let target = gpu.class_labels(&labels)?;
    let start = gpu.transfer_stats();
    let history = net.step_many(&gx, Target::Resident(&target), 0.02, 5)?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            submissions: 1,
            ..Default::default()
        }
    );
    let mut expected = Vec::new();
    for _ in 0..5 {
        opt.zero_grad();
        let l = loss::cross_entropy(&g.forward(&x)?, &labels)?;
        expected.push(l.item()?);
        l.backward()?;
        opt.step()?;
    }
    close(&history.to_cpu()?, &expected);
    let p = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    net.sync_to_cpu()?;
    for (a, b) in g.parameters().iter().zip(&p) {
        close(a, &b.data());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn repeated_adam_and_changing_targets_preserve_resident_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(13);
    let layer = Linear::new(6, 4, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let v = graph.apply(graph.input(), &layer)?;
    graph.apply(v, &nn::Tanh)?;
    graph.to_dtype(DType::F32)?;
    let x = data(&[5, 6], 0)?;
    let a = gpu.upload(&x)?;
    let b = gpu.upload(&data(&[5, 6], 37)?)?;
    let y = data(&[5, 4], 9)?;
    let t = gpu.upload(&y)?;
    let t2 = gpu.upload(&data(&[5, 4], 31)?)?;
    for fast in [false, true] {
        let build = || {
            if fast {
                gpu.accelerate(&layer)
            } else {
                gpu.accelerate_graph(&graph)
            }
        };
        let mut net = build()?;
        let mut reference = build()?;
        let mut fused = net.adam(Default::default())?;
        let mut single = reference.adam(Default::default())?;
        assert!(fused.step_many(&a, Target::Mse(&b), 4).is_err());
        assert!(fused.step_many(&a, Target::Mse(&t), 0).is_err());
        assert_eq!(fused.steps(), 0);
        for (input, target, n) in [(&a, &t, 17), (&a, &t2, 3), (&b, &t, 1)] {
            let history = fused.step_many(input, Target::Mse(target), n)?;
            let mut expected = Vec::new();
            for _ in 0..n {
                expected.push(single.step(input, Target::Mse(target))?.to_cpu()?.item()?);
            }
            close(&history.to_cpu()?, &expected);
        }
        assert_eq!(fused.steps(), 21);
        drop(fused);
        drop(single);
        let labels = gpu.class_labels(&[0, 1, 2, 3, 1])?;
        let first = net.forward(&a)?;
        let expected = first.to_cpu()?;
        net.forward(&b)?;
        net.step_many(&a, Target::Resident(&labels), 0.01, 2)?;
        let batches = gpu
            .samples(&data(&[5, 6], 25)?, &[3, 1, 0, 2, 2])?
            .sequential_batches(5)?;
        batches.train_epochs(&mut net, 1, 0.01)?;
        close(&a.to_cpu()?, &x.data());
        close(&t.to_cpu()?, &y.data());
        close(&first.to_cpu()?, &expected.data());
    }
    Ok(())
}
