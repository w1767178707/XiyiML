use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module, StepMode},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{
        SpikingLayer, Surrogate,
        coding::{
            DsrConfig, DsrNeuron, FewSpikeNode, FewSpikeTable, HgNode, OutlierAwareThresholdNode,
        },
        conversion::ChannelVoltageScaler,
        quantize::AffineKBit,
        timing::GaussianTuning,
    },
};
use xiyiml_gpu::{Gpu, GpuFewSpike, Target, TransferStats};

fn values(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 47 + 3) % 135) as f32 / 53. - 0.75)
            .collect(),
        shape.to_vec(),
    )
}
fn compare(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.data().into_iter().zip(y.data()) {
        assert!(
            a == b || ((a - b).abs() <= 4e-5 * (1. + b.abs()) && b.is_finite()),
            "{a} vs {b}"
        );
    }
}
fn train(gpu: &Gpu, layer: impl Module + 'static, width: usize) -> Result<()> {
    let mut rng = Rng::new(832);
    let proj = Linear::new(2, 2, true, &mut rng)?;
    let head = Linear::new(width, 3, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let p = g.apply(g.input(), &proj)?;
    let y = g.apply(p, &layer)?;
    let y = g.reshape(y, &[-1, width as isize])?;
    g.apply(y, &head)?;
    g.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(&g)?;
    assert!(model.cpu_layers().is_empty() && model.supports_training());
    let mut cpu = Sgd::new(g.parameters(), 0.01)?;
    let x = values(&[5, 4, 2])?;
    let input = gpu.upload(&x)?;
    let labels = [0, 2, 1, 0, 2];
    let target = gpu.class_labels(&labels)?;
    for _ in 0..3 {
        cpu.zero_grad();
        let cost = loss::cross_entropy(&g.forward(&x)?, &labels)?;
        cost.backward()?;
        cpu.step()?;
        let before = gpu.transfer_stats();
        let device_cost = model.step(&input, Target::Resident(&target), 0.01)?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        compare(&device_cost.to_cpu()?, &cost);
    }
    let expected = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    model.sync_to_cpu()?;
    for (a, b) in g.parameters().iter().zip(expected) {
        compare(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn few_spike_single_and_sequence_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let table = FewSpikeTable::new([0.5, 0.25, 0.125], [0.5, 0.25, 0.125], [1., 0.5, 0.25])?;
    let alt = FewSpikeTable::new([0.25, 0.125, 0.], [0.5, 0.5, 0.], [2., 1., 0.5])?;
    let plain = FewSpikeNode::new(table.clone())?;
    let gated = HgNode::new(&[table.clone(), alt.clone(), table.clone()], &[-0.5, 0.5])?
        .with_surrogate(Surrogate::ATan { alpha: 2. })?;
    let signed = OutlierAwareThresholdNode::new(table.clone(), alt, 0.5, Some(1.))?
        .with_surrogate(Surrogate::DeterministicPass)?;
    // Include routing ties, exact reset thresholds, both saturation endpoints and zero.
    let drive = [
        -1.25, -1., -0.75, -0.5, 0., 0.125, 0.25, 0.5, 0.75, 1., 1.25,
    ];
    let x = Tensor::from_f32_values(drive.to_vec(), vec![1, drive.len()])?;
    let mut frames = drive.to_vec();
    frames.extend([0.25; 11]);
    frames.extend([-0.25; 11]);
    let seq = Tensor::from_f32_values(frames, vec![3, drive.len()])?;
    let input = gpu.upload(&seq)?;
    let seed = values(&seq.shape())?;
    let dy = gpu.upload(&seed)?;
    seq.set_requires_grad(true)?;
    for (device, reference) in [
        (
            GpuFewSpike::from_cpu(&gpu, &plain)?,
            plain.multi_step(&seq)?,
        ),
        (GpuFewSpike::from_hg(&gpu, &gated)?, gated.multi_step(&seq)?),
        (
            GpuFewSpike::from_outlier_aware(&gpu, &signed)?,
            signed.multi_step(&seq)?,
        ),
    ] {
        let before = gpu.transfer_stats();
        let y = device.multi_step(&input)?;
        let dx = device.multi_step_vjp(&input, &dy)?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        compare(&y.to_cpu()?, &reference);
        seq.zero_grad();
        reference.backward_with_grad(&seed.data())?;
        compare(
            &dx.to_cpu()?,
            &Tensor::new(seq.grad().unwrap(), seq.shape())?,
        );
        let wrong = gpu.upload(&x)?;
        assert!(device.multi_step(&wrong).is_err());
        assert!(device.single_step_vjp(&input, &wrong).is_err());
    }
    compare(&gpu.accelerate(&plain)?.predict(&x)?, &plain.forward(&x)?);
    compare(&gpu.accelerate(&gated)?.predict(&x)?, &gated.forward(&x)?);
    compare(&gpu.accelerate(&signed)?.predict(&x)?, &signed.forward(&x)?);
    train(&gpu, plain, 8)?;
    train(&gpu, gated, 8)?;
    train(&gpu, signed, 8)?;
    let collapsed = HgNode::new(&[table.clone(), table.clone(), table], &[1., 1. + 1e-9])?;
    assert!(gpu.accelerate(&collapsed).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn affine_ste_and_voltage_scale() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = values(&[5, 4, 2])?;
    for shape in [&[][..], &[2], &[4, 1], &[1, 4, 2]] {
        let q = AffineKBit::new(4, shape, DType::F32)?;
        q.weight.assign_tensor(&values(shape)?)?;
        q.bias.assign_tensor(&values(shape)?)?;
        compare(&gpu.accelerate(&q)?.predict(&x)?, &q.forward(&x)?);
        train(&gpu, q, 8)?;
    }
    let q = AffineKBit::new(2, &[], DType::F32)?;
    let y = Tensor::from_f32_values(vec![-1.5, -0.5, 0.5, 1.5], vec![1, 4])?;
    compare(&gpu.accelerate(&q)?.predict(&y)?, &q.forward(&y)?);
    for (s, dim) in [(vec![], 0), (vec![4], 1), (vec![2], -1)] {
        let scale = ChannelVoltageScaler::new(&Tensor::full(&s, 0.75, DType::F64)?, dim)?;
        compare(&gpu.accelerate(&scale)?.predict(&x)?, &scale.forward(&x)?);
        train(&gpu, scale, 8)?;
    }
    let bad = ChannelVoltageScaler::new(&Tensor::full(&[3], 2., DType::F32)?, -1)?;
    assert!(gpu.accelerate(&bad)?.predict(&x).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn gaussian_times_preserve_silence_and_input_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let min = Tensor::full(&[4], -2., DType::F32)?;
    let max = Tensor::full(&[4], 2., DType::F32)?;
    let layer = GaussianTuning::new(&min, &max, 4, 2.)?;
    let fast = gpu.accelerate(&layer)?;
    let x = values(&[5, 4, 2])?;
    compare(&fast.predict(&x)?, &layer.forward(&x)?);
    let silent = fast.predict(&Tensor::full(&[1, 4, 3], 100., DType::F32)?)?;
    assert!(silent.data().iter().all(|&v| v == f64::INFINITY));
    assert!(fast.predict(&values(&[3, 4])?).is_err());
    train(&gpu, layer, 32)?;
    Ok(())
}

fn neuron(lif: bool) -> Result<DsrNeuron> {
    let c = DsrConfig {
        steps: 4,
        threshold: 0.6,
        alpha: 0.53,
        threshold_grad_scale: 0.7,
        ..Default::default()
    };
    if lif {
        DsrNeuron::lif(2.1, 0.75, c, DType::F32)
    } else {
        DsrNeuron::integrate_and_fire(c, DType::F32)
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn dsr_if_lif_sequence_rate_and_threshold_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    for lif in [false, true] {
        let n = neuron(lif)?;
        let x = values(&[4, 7, 3])?;
        compare(&gpu.accelerate(&n)?.predict(&x)?, &n.forward(&x)?);
        assert!(gpu.accelerate(&n)?.predict(&values(&[3, 7, 3])?).is_err());
        for rate in [false, true] {
            let make = || -> Result<_> {
                Ok(if rate {
                    SpikingLayer::rate(neuron(lif)?)
                } else {
                    SpikingLayer::sequence(neuron(lif)?)
                })
            };
            for (mode, shape) in [
                (StepMode::TimeMajor, [4, 7, 3]),
                (StepMode::BatchFirst, [7, 4, 3]),
                (StepMode::TimeLast, [7, 3, 4]),
            ] {
                let mut layer = make()?;
                layer.set_step_mode(mode);
                let x = values(&shape)?;
                compare(&gpu.accelerate(&layer)?.predict(&x)?, &layer.forward(&x)?);
            }
            train(&gpu, make()?, if rate { 2 } else { 8 })?;
        }
    }
    Ok(())
}
