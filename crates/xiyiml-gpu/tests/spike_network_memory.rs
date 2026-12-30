use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, StepMode},
    optim::RmspropConfig,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Gpu, GpuTensor};

fn values(gpu: &Gpu, shape: &[usize]) -> Result<GpuTensor> {
    let x = (0..shape.iter().product())
        .map(|i| ((i * 7 + 1) % 31) as f32 / 16. - 0.3)
        .collect();
    gpu.upload(&Tensor::from_f32_values(x, shape.to_vec())?)
}

fn close(x: &GpuTensor, y: &GpuTensor) -> Result<()> {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.to_cpu()?.data().iter().zip(y.to_cpu()?.data()) {
        assert!((a - b).abs() < 2e-4 * (1. + b.abs()), "{a} vs {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn checkpointed_branches_match_full_shared_parameter_bptt_across_lengths() -> Result<()> {
    let gpu = Gpu::new()?;
    for (mode, mean) in [(StepMode::BatchFirst, false), (StepMode::TimeMajor, true)] {
        let mut rng = Rng::new(11);
        let projection = Linear::new(4, 6, true, &mut rng)?;
        let mut cell = SpikingLayer::sequence(Neuron::parametric_lif(
            2.5,
            true,
            Default::default(),
            DType::F32,
        )?);
        cell.set_step_mode(mode);
        let mut graph = ForwardGraph::new();
        let a = graph.apply(graph.input(), &projection)?;
        let b = graph.apply(a, &cell)?;
        let c = graph.add(a, b)?;
        let d = graph.apply(c, &cell)?;
        let out = graph.add(d, b)?;
        if mean {
            graph.mean_dim(out, 0, false)?;
        }
        graph.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate_graph(&graph)?;
        let mut optimizer = net.optimizer(RmspropConfig::default())?;
        let shape = |steps| if mean { [steps, 2, 4] } else { [2, steps, 4] };
        let sample = values(&gpu, &shape(13))?;
        let mut trainer = net.spike_trainer(&sample)?;
        for steps in [37, 59] {
            let x = values(&gpu, &shape(steps))?;
            let target = if mean {
                values(&gpu, &[2, 6])?
            } else {
                values(&gpu, &[2, steps, 6])?
            };
            let objective = |y: &GpuTensor| -> Result<_> {
                let diff = y.sub(&target)?;
                Ok((
                    diff.square()?
                        .reshape(&[diff.numel()])?
                        .mean_dim(0, false)?,
                    diff.scale(2. / diff.numel() as f32)?,
                ))
            };
            let plan = trainer.plan(&x, None)?;
            assert!(plan.chunks > 1 && plan.boundary_bytes > 0 && plan.nodes >= 5);
            assert!(plan.estimated_peak_bytes < plan.unchunked_bytes);
            assert!(
                trainer
                    .plan(&x, Some(plan.estimated_peak_bytes - 1))
                    .is_err()
            );
            assert_eq!(trainer.plan(&x, Some(plan.unchunked_bytes))?.chunks, 1);
            let (loss, full) =
                trainer.gradients_with_loss(&x, Some(plan.unchunked_bytes), objective)?;
            let before = gpu.transfer_stats();
            let (replayed, grads) = trainer.gradients_with_loss(&x, None, objective)?;
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
            close(&loss, &replayed)?;
            assert_eq!(grads.len(), full.len());
            for (actual, reference) in grads.into_iter().zip(full) {
                close(&actual.unwrap(), &reference.unwrap())?;
            }
            let value = trainer.optimize_with_loss(&mut optimizer, &x, None, objective)?;
            close(&value, &loss)?;
        }
        assert_eq!(optimizer.steps(), 2);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn terminal_rate_preserves_global_loss_and_rejects_time_softmax() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(12);
    let layer = Linear::new(4, 6, true, &mut rng)?;
    let cell = SpikingLayer::rate(Neuron::lif(2., false, Default::default())?);
    let head = Linear::new(6, 3, true, &mut rng)?;
    let mut graph = ForwardGraph::new();
    let x = graph.apply(graph.input(), &layer)?;
    let y = graph.apply(x, &cell)?;
    graph.apply(y, &head)?;
    graph.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&graph)?;
    let input = values(&gpu, &[3, 43, 4])?;
    let target = values(&gpu, &[3, 3])?;
    let before = net.forward(&input)?;
    let expected = before.regression_loss(&target, xiyiml::nn::RegressionLoss::Mse)?;
    let mut trainer = net.spike_trainer(&input)?;
    assert!(trainer.plan(&input, None)?.chunks > 1);
    assert!(trainer.plan(&values(&gpu, &[2, 43, 4])?, None).is_err());
    assert!(trainer.step_mse(&input, &target, 0.01, Some(0)).is_err());
    let actual = trainer.step_mse(&input, &target, 0.01, None)?;
    close(&actual, &expected)?;
    assert_ne!(
        before.to_cpu()?.data(),
        net.forward(&input)?.to_cpu()?.data()
    );
    let mut bad = ForwardGraph::new();
    let x = bad.apply(bad.input(), &layer)?;
    let y = bad.softmax(x, 1)?;
    bad.apply(y, &cell)?;
    assert!(gpu.accelerate_graph(&bad)?.spike_trainer(&input).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn calibrated_replicas_share_partition_without_touching_weights() -> Result<()> {
    let first = Gpu::new()?;
    let devices = Gpu::available_devices()?;
    let second = if let Some(name) = devices.get(1) {
        Gpu::matching(name)?
    } else {
        first.clone()
    };
    let layer = Linear::new(4, 6, true, &mut Rng::new(83))?;
    let cell = SpikingLayer::sequence(Neuron::lif(2., false, Default::default())?);
    let mut graph = ForwardGraph::new();
    let slot = graph.apply(graph.input(), &layer)?;
    graph.apply(slot, &cell)?;
    graph.to_dtype(DType::F32)?;
    let mut a = first.accelerate_graph(&graph)?;
    let mut b = second.accelerate_graph(&graph)?;
    let x = values(&first, &[3, 97, 4])?;
    let y = values(&second, &[3, 97, 4])?;
    let before = a.forward(&x)?;
    let mut ta = a.spike_trainer(&x)?;
    let mut tb = b.spike_trainer(&y)?;
    let budget = ta.plan(&x, None)?.unchunked_bytes * 3 / 4;
    let result = xiyiml_gpu::SpikeTrainer::calibrate_replicas(&mut [
        (&mut ta, &x, budget),
        (&mut tb, &y, u64::MAX),
    ])?;
    eprintln!("Replicas {devices:?} {result:?}");
    assert!(result[0].plan.chunks > 1);
    assert_eq!(
        ta.plan(&x, Some(budget))?.chunk,
        tb.plan(&y, Some(u64::MAX))?.chunk
    );
    assert!(result[0].sampled_peak_bytes.is_none_or(|n| n <= budget));
    assert!(ta.calibrate(&x, 0).is_err());
    assert_eq!(ta.plan(&x, Some(budget))?, result[0].plan);
    let full = ta.calibrate(&x, u64::MAX)?;
    assert_eq!(full.plan.chunks, 1);
    close(&before, &a.forward(&x)?)
}

#[test]
#[ignore = "requires Vulkan"]
fn calibration_rejects_fractional_pool_before_recording() -> Result<()> {
    use xiyiml::nn::{FractionalMaxPool2d, FractionalPoolOutput};
    let gpu = Gpu::new()?;
    let cell = SpikingLayer::sequence(Neuron::parametric_lif(
        2.,
        true,
        Default::default(),
        DType::F32,
    )?);
    let pool = FractionalMaxPool2d::new([3, 3], FractionalPoolOutput::Size([3, 4]), 19)?;
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &cell)?;
    let flat = g.flatten_range(a, 0, 1)?;
    let pooled = g.apply(flat, &pool)?;
    g.restore_frames(pooled, a)?;
    let mut model = gpu.accelerate_graph(&g)?;
    let sample = values(&gpu, &[2, 5, 1, 7, 8])?;
    let before = gpu.transfer_stats();
    let err = model.spike_trainer(&sample).unwrap_err();
    assert!(err.to_string().contains("fractional pooling"), "{err}");
    assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
    Ok(())
}
