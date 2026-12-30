use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn input(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 29 % 103) as f32 - 51.) / 31.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(got: &Tensor, reference: &[f64]) {
    assert_eq!(got.numel(), reference.len());
    for (i, (a, b)) in got.data().iter().zip(reference).enumerate() {
        assert!(
            (a - b).abs() < 4e-5 * (1. + b.abs()),
            "index {i}: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn channel_slopes_and_even_response_windows_match_autograd() -> Result<()> {
    let gpu = Gpu::new()?;
    for size in [1, 2, 5, 14] {
        let x = input(&[3, 7, 23, 2])?;
        x.set_requires_grad(true)?;
        let g = input(&x.shape())?;
        let gx = gpu.upload(&x)?;
        let dy = gpu.upload(&g)?;
        let layer = nn::LocalResponseNorm::new(size, 0.73, 0.53, 0.95)?;
        let y = layer.forward(&x)?;
        y.backward_with_grad(&g.data())?;
        let out = gpu.accelerate(&layer)?.forward(&gx)?;
        close(&out.to_cpu()?, &y.data());
        close(
            &gx.local_response_norm_vjp(&layer, &out, &dy)?.to_cpu()?,
            &x.grad().unwrap(),
        );
    }
    for channels in [1, 7] {
        let x = input(&[3, 7, 1437])?;
        x.set_requires_grad(true)?;
        let layer = nn::PRelu::new(channels, -0.2)?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(
            &(0..channels)
                .map(|v| 0.1 * v as f64 - 0.2)
                .collect::<Vec<_>>(),
        )?;
        let g = Tensor::full(&x.shape(), 0.7, DType::F32)?;
        let y = layer.forward(&x)?;
        y.backward_with_grad(&g.data())?;
        let gx = gpu.upload(&x)?;
        let w = gpu.upload(&layer.weight)?;
        let (dx, dw) = gx.prelu_vjp(&w, &gpu.upload(&g)?)?;
        close(&gpu.accelerate(&layer)?.forward(&gx)?.to_cpu()?, &y.data());
        close(&dx.to_cpu()?, &x.grad().unwrap());
        close(&dw.to_cpu()?, &layer.weight.grad().unwrap());
        assert!(gx.prelu(&gpu.upload(&input(&[2])?)?).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn strided_glu_and_softmin_validate_axes_and_reverse() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[3, 6, 19])?;
    x.set_requires_grad(true)?;
    let gx = gpu.upload(&x)?;
    let y = nn::Glu { axis: -2 }.forward(&x)?;
    let g = input(&y.shape())?;
    y.backward_with_grad(&g.data())?;
    close(&gx.glu(-2)?.to_cpu()?, &y.data());
    close(
        &gx.glu_vjp(-2, &gpu.upload(&g)?)?.to_cpu()?,
        &x.grad().unwrap(),
    );
    let extreme = Tensor::from_f32_values(vec![1e35, -90.], vec![1, 2])?;
    let actual = gpu.upload(&extreme)?.glu(-1)?.to_cpu()?.item()?;
    let reference = nn::Glu::default().forward(&extreme)?.item()?;
    assert!((actual - reference).abs() < 1e-7, "{actual} vs {reference}");
    assert!(gx.glu(-1).is_err());
    assert!(gx.glu(-4).is_err());
    assert!(gx.glu_vjp(1, &gx).is_err());
    assert!(gx.softmin(3).is_err());
    let x = x.scale(70.)?;
    for dim in [0, -2, -1] {
        let layer = nn::Softmin::new(dim);
        close(
            &gpu.accelerate(&layer)?.predict(&x)?,
            &layer.forward(&x)?.data(),
        );
    }
    close(
        &gpu.accelerate(&nn::Tanhshrink)?.predict(&x)?,
        &nn::Tanhshrink.forward(&x)?.data(),
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn random_slopes_consume_only_nonpositive_draws_across_replays() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = nn::RRelu::new(0.1, 0.6, u64::MAX - 5)?;
    let x = input(&[257, 259])?;
    let net = gpu.accelerate(&layer)?;
    let mut bound = net.bind_host(&x)?;
    for data in [&x, &Tensor::full(&x.shape(), 1., DType::F32)?, &x] {
        bound.write_input(data)?;
        close(&bound.predict()?, &layer.forward(data)?.data());
    }
    let resident = gpu.upload(&x)?;
    for _ in 0..3 {
        let y = net.forward_multi(&[&resident])?.remove(0);
        close(&y.to_cpu()?, &layer.forward(&x)?.data());
    }
    let rng = layer.rng_states();
    net.sync_to_cpu()?;
    assert_eq!(rng, layer.rng_states());
    layer.eval();
    close(
        &gpu.accelerate(&layer)?.predict(&x)?,
        &layer.forward(&x)?.data(),
    );
    assert_eq!(rng, layer.rng_states());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn nonlinear_graph_reuses_random_layer_and_accumulates_shared_slopes() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[41, 7])?;
    let labels: Vec<_> = (0..41).map(|i| i % 4).collect();
    let p = Linear::new(7, 8, true, &mut Rng::new(444))?;
    let slope = nn::PRelu::new(8, 0.6)?;
    let random = nn::RRelu::new(0.31, 0.75, 217)?;
    let mut g = ForwardGraph::new();
    let h = g.apply(g.input(), &p)?;
    let a = g.apply(h, &slope)?;
    let b = g.apply(a, &random)?;
    let c = g.apply(h, &random)?;
    let d = g.apply(c, &slope)?;
    let h = g.add(b, d)?;
    let h = g.glu(h, -1)?;
    let h = g.tanhshrink(h)?;
    g.softmin(h, -1)?;
    g.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&g)?;
    assert!(net.cpu_layers().is_empty() && net.supports_training());
    let mut opt = Sgd::new(g.parameters(), 0.13)?;
    let dx = gpu.upload(&x)?;
    let ids = gpu.class_labels(&labels)?;
    let initial = slope.weight.data();
    for _ in 0..4 {
        opt.zero_grad();
        let y = g.forward(&x)?;
        let l = loss::cross_entropy(&y, &labels)?;
        l.backward()?;
        opt.step()?;
        let before = gpu.transfer_stats();
        let loss = net.step(&dx, Target::Resident(&ids), 0.13)?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&loss.to_cpu()?, &l.data());
    }
    assert_ne!(initial, slope.weight.data());
    let rng = random.rng_states();
    let expected: Vec<_> = g.parameters().iter().map(Tensor::data).collect();
    net.sync_to_cpu()?;
    assert_eq!(rng, random.rng_states());
    for (got, reference) in g.parameters().iter().zip(expected) {
        close(got, &reference);
    }
    Ok(())
}
