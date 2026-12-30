use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module, Sequential, StepMode},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{
        SpikingLayer, Surrogate,
        layer::{Delay, NeuNorm, SynapseFilter, VotingLayer},
        temporal::Psn,
    },
};
use xiyiml_gpu::{Accelerate, Gpu, GpuTemporal};

fn tensor(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 13 + seed) % 31) as f32 / 20. - 0.28)
            .collect(),
        shape.to_vec(),
    )
}

fn close(got: &Tensor, expected: &[f64]) {
    assert_eq!(got.numel(), expected.len());
    for (i, (a, b)) in got.data().iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 4e-5 * (1. + b.abs()), "{i}: {a} vs {b}");
    }
}

fn check<M: Module + 'static>(
    gpu: &Gpu,
    mut layer: M,
    mode: StepMode,
    shape: &[usize],
) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    if layer.step_mode().is_some() {
        layer.set_step_mode(mode);
    }
    let device = GpuTemporal::from_cpu(gpu, &layer)?;
    let x = tensor(shape, 3)?;
    x.set_requires_grad(true)?;
    let y = layer.forward(&x)?;
    let dy = tensor(&y.shape(), 7)?;
    y.mul(&dy)?.sum()?.backward()?;
    let gx = gpu.upload(&x)?;
    let gseed = gpu.upload(&dy)?;
    let before = gpu.transfer_stats();
    let gy = device.forward(&gx)?;
    let g = device.vjp(&gx, &gseed)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.waits,
            stats.submissions
        ),
        (0, 0, 0, 2)
    );
    assert_eq!(gy.shape(), y.shape());
    close(&gy.to_cpu()?, &y.data());
    close(
        &g.grad_input.to_cpu()?,
        &x.grad().unwrap_or_else(|| vec![0.; x.numel()]),
    );
    let params = layer.parameters();
    assert_eq!(params.len(), g.grad_parameters.len());
    for (p, dw) in params.iter().zip(g.grad_parameters) {
        assert_eq!(p.shape(), dw.shape());
        close(&dw.to_cpu()?, &p.grad().unwrap());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn synaptic_temporal_layers_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(72);
    for (m, s) in [
        (StepMode::BatchFirst, [2, 7, 3, 2, 5]),
        (StepMode::TimeMajor, [7, 2, 3, 2, 5]),
        (StepMode::TimeLast, [2, 3, 2, 5, 7]),
    ] {
        check(&gpu, Delay::new(3), m, &s)?;
        check(&gpu, SynapseFilter::new(2.5)?, m, &s)?;
        check(&gpu, SynapseFilter::learnable(3.8, DType::F32)?, m, &s)?;
        for shared in [false, true] {
            check(&gpu, NeuNorm::new(3, 2, 5, 0.7, shared, &mut rng)?, m, &s)?;
        }
    }
    check(
        &gpu,
        VotingLayer::new(3)?,
        StepMode::BatchFirst,
        &[5, 7, 11],
    )?;
    check(&gpu, Delay::new(20), StepMode::BatchFirst, &[5, 4, 2])?;
    let vote = GpuTemporal::from_cpu(&gpu, &VotingLayer::new(4)?)?;
    let x = gpu.upload(&tensor(&[2, 3], 8)?)?;
    assert!(vote.forward(&x).is_err());
    let mut syn = SynapseFilter::new(2.)?;
    let filter = GpuTemporal::from_cpu(&gpu, &syn)?;
    assert!(filter.vjp(&x, &x.transpose(0, 1)?).is_err());
    syn.set_step_mode(StepMode::Single);
    let one = GpuTemporal::from_cpu(&gpu, &syn)?;
    close(&one.forward(&x)?.to_cpu()?, &x.to_cpu()?.data());
    close(&one.vjp(&x, &x)?.grad_input.to_cpu()?, &x.to_cpu()?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn psn_projections_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(103);
    let s = Surrogate::ATan { alpha: 2. };
    for (m, shape) in [
        (StepMode::TimeMajor, [7, 2, 11]),
        (StepMode::BatchFirst, [2, 7, 11]),
        (StepMode::TimeLast, [2, 11, 7]),
    ] {
        check(&gpu, Psn::new(7, s, &mut rng)?, m, &shape)?;
        check(&gpu, Psn::masked(7, 3, 0.6, s, &mut rng)?, m, &shape)?;
        check(&gpu, Psn::masked(10, 3, 1., s, &mut rng)?, m, &shape)?;
        check(&gpu, Psn::sliding(10, s)?, m, &shape)?;
        check(&gpu, SpikingLayer::rate(Psn::sliding(3, s)?), m, &shape)?;
    }
    let psn = Psn::new(4, s, &mut rng)?;
    psn.to_dtype(DType::F32)?;
    let bad = gpu.upload(&tensor(&[4, 3, 1], 8)?)?;
    assert!(GpuTemporal::from_cpu(&gpu, &psn)?.forward(&bad).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn temporal_graph_and_sequential_train() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(55);
    let linear = Linear::new(3, 7, true, &mut rng)?;
    let syn = SynapseFilter::learnable(2.7, DType::F32)?;
    let delay = Delay::new(2);
    let vote = VotingLayer::new(2)?;
    let psn = SpikingLayer::rate(Psn::sliding(3, Surrogate::Sigmoid { alpha: 3. })?);
    let input = tensor(&[4, 9, 3], 7)?;
    let y = [0, 1, 2, 1];
    let mut graph = ForwardGraph::new();
    let h = graph.apply_named(graph.input(), "linear", &linear)?;
    let h = graph.apply_named(h, "syn", &syn)?;
    let h = graph.apply_named(h, "delay", &delay)?;
    let h = graph.apply_named(h, "psn", &psn)?;
    graph.apply_named(h, "vote", &vote)?;
    graph.to_dtype(DType::F32)?;
    let mut device = gpu.accelerate_graph(&graph)?;
    assert!(device.supports_training());
    let mut opt = Sgd::new(graph.parameters(), 0.01)?;
    for _ in 0..3 {
        opt.zero_grad();
        let obj = loss::cross_entropy(&graph.forward(&input)?, &y)?;
        obj.backward()?;
        opt.step()?;
        let actual = device.train_batch(&input, &y, 0.01)?;
        assert!((actual - obj.item()?).abs() < 2e-5);
    }
    let expected: Vec<_> = graph.parameters().iter().map(Tensor::data).collect();
    device.sync_to_cpu()?;
    for (p, v) in graph.parameters().iter().zip(expected) {
        close(p, &v);
    }
    let expected = device.predict(&input)?;
    drop(device);
    drop(graph);
    let net = Sequential::new()
        .add(linear)
        .add(syn)
        .add(delay)
        .add(psn)
        .add(vote);
    let mut fast = net.accelerate(&gpu)?;
    close(&fast.predict(&input)?, &expected.data());
    assert!(fast.train_batch(&input, &y, 0.01)?.is_finite());
    Ok(())
}
