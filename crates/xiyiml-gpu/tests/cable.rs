use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module, StepMode},
    optim::AdamConfig,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Gpu, GpuHhCable, GpuTensor, GpuTrainingState, Target};

fn network(independent: bool) -> Result<HhCable> {
    let config = HhConfig {
        threshold: -63.6,
        ..Default::default()
    };
    let model = if independent {
        HhCable::population(5, config, DType::F32)?
    } else {
        let mut m = HhMorphology::new();
        let soma = m.soma(19.)?;
        let tip = m.dendrite(soma, 60., 1.3, 150.)?;
        m.dendrite(tip, 42., 0.95, 130.)?;
        m.dendrite(tip, 46., 1.2, 100.)?;
        m.soma(15.)?;
        HhCable::new(m, config, DType::F32)?.with_synapses(vec![
            HhSynapse {
                v_half: -62.,
                slope: 3.,
                tau: 0.47,
                ..HhSynapse::excitatory(0, 4, 0.22)
            },
            HhSynapse {
                v_half: -66.,
                slope: 1.5,
                tau: 0.28,
                ..HhSynapse::inhibitory(4, 2, 0.12)
            },
            HhSynapse::inhibitory(3, 3, 0.27),
        ])?
    };
    model.edit_membranes(|i, m| {
        let a = 1. + i as f64 * 0.05;
        m.g_na *= a;
        m.g_k /= a;
        m.g_leak *= a;
        m.e_na += i as f64;
        m.e_k -= i as f64 * 0.5;
        m.e_leak += a;
        m.capacitance *= a;
        m.rate_m *= a;
        m.rate_h /= a;
        m.rate_n += 0.5;
    })?;
    if let Some(s) = model.synapse_log_gains() {
        s.assign(&[0.15, -0.2, 0.03])?;
    }
    Ok(model)
}

fn data(shape: &[usize], bias: f32) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i: usize| bias + ((i * 13 % 17) as f32 - 8.) * 0.0625)
            .collect(),
        shape.to_vec(),
    )
}

fn close(gpu: &GpuTensor, reference: &[f64], name: &str) -> Result<()> {
    let actual = gpu.to_cpu()?.data();
    assert_eq!(actual.len(), reference.len());
    for (index, (a, b)) in actual.iter().zip(reference).enumerate() {
        assert!(
            (a - b).abs() <= 4e-4 * (1. + b.abs()),
            "{name}[{index}] {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cable_bptt_matches_cpu_and_reuses_history() -> Result<()> {
    let gpu = Gpu::new()?;
    for independent in [false, true] {
        for solver in [HhSolver::RushLarsen, HhSolver::BackwardEuler] {
            for readout in [HhReadout::Voltage, HhReadout::Spikes] {
                let cell = network(independent)?
                    .with_solver(solver, 3)?
                    .with_readout(readout);
                let x = data(&[14, 67, 5], 7.)?;
                let initial = cell.initial_state(&[67])?;
                let mut values = initial.data();
                for row in values.chunks_mut(cell.state_width()) {
                    if !independent {
                        row[20..].fill(0.18);
                    }
                    row[0] = -63.9;
                }
                initial.assign(&values)?;
                x.set_requires_grad(true)?;
                initial.set_requires_grad(true)?;
                let (out, state) = cell.multi_step_with_state(&x, Some(&initial))?;
                let dy = data(&out.shape(), 0.025)?;
                let ds = data(&state.shape(), -0.015)?;
                out.mul(&dy)?
                    .sum()?
                    .add(&state.mul(&ds)?.sum()?)?
                    .backward()?;
                let fast = GpuHhCable::from_cpu(&gpu, &cell)?;
                let (gx, init) = (gpu.upload(&x)?, gpu.upload(&initial)?);
                let (gy, gs) = (gpu.upload(&dy)?, gpu.upload(&ds)?);
                let before = gpu.transfer_stats();
                let pass = fast.training(&gx, Some(&init))?;
                let grad = pass.backward(&gy, Some(&gs))?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!((stats.submissions, stats.downloaded_bytes), (2, 0));
                assert_eq!(pass.output().shape(), out.shape());
                assert_eq!(pass.state().shape(), state.shape());
                close(pass.output(), &out.data(), "output")?;
                close(pass.state(), &state.data(), "state")?;
                close(&grad.grad_input, &x.grad().unwrap(), "dx")?;
                close(
                    &grad.grad_initial,
                    &initial.grad().unwrap(),
                    "initial gradient",
                )?;
                close(
                    &grad.grad_channels,
                    &cell.channels().grad().unwrap(),
                    "channels",
                )?;
                if let Some(g) = cell.synapse_log_gains() {
                    close(
                        grad.grad_synapse_log_gains.as_ref().unwrap(),
                        &g.grad().unwrap(),
                        "synapses",
                    )?;
                } else {
                    assert!(grad.grad_synapse_log_gains.is_none());
                }
                let (inferred, tail) = fast.multi_step_with_state(&gx, Some(&init))?;
                close(&inferred, &out.data(), "inference")?;
                close(&tail, &state.data(), "ping-pong")?;
                let frame = gx.narrow(0, 0, 1)?.squeeze(Some(0))?;
                let (first, end) = fast.single_step_with_state(&frame, Some(&init))?;
                assert_eq!(first.shape(), frame.shape());
                close(&first, &out.narrow(0, 0, 1)?.data(), "first frame")?;
                let (_, continued) =
                    fast.multi_step_with_state(&gx.narrow(0, 1, 13)?, Some(&end))?;
                close(&continued, &state.data(), "stream")?;
                close(
                    &pass.backward(&gy, Some(&gs))?.grad_channels,
                    &grad.grad_channels.to_cpu()?.data(),
                    "repeat",
                )?;
                assert!(pass.backward(&gy, Some(&gx)).is_err());
                assert!(fast.training(&gx, Some(&gy)).is_err());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn long_population_scan_matches_double_precision_through_spikes() -> Result<()> {
    let gpu = Gpu::new()?;
    let model = network(true)?;
    let reference = HhCable::population(5, *model.base(), DType::F64)?;
    reference.channels().assign(&model.channels().data())?;
    let shape = [128, 32, 5];
    let x = Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i: usize| 3. + ((i / 5) % 32) as f32 * 0.5 + (i % 7) as f32 * 0.1)
            .collect(),
        shape.to_vec(),
    )?;
    let dy = data(&shape, 0.02)?;
    let input = Tensor::parameter(x.data(), shape)?;
    let (voltage, _) = reference.multi_step_with_state(&input, None)?;
    voltage.backward_with_grad(&dy.data())?;
    let pass = GpuHhCable::from_cpu(&gpu, &model)?.training(&gpu.upload(&x)?, None)?;
    let grads = pass.backward(&gpu.upload(&dy)?, None)?;
    let y = voltage.data();
    assert!(y.iter().any(|&v| v > 0.));
    for (a, b) in y.iter().zip(pass.output().to_cpu()?.data()) {
        assert!((a - b).abs() < 0.005, "voltage {a} vs {b}");
    }
    // Gradients can cancel almost completely on individual trajectories.
    // Compare the full input gradient and the actual batch-reduced weights.
    for (a, b) in [
        (input.grad().unwrap(), grads.grad_input),
        (reference.channels().grad().unwrap(), grads.grad_channels),
    ] {
        let error: f64 = a
            .iter()
            .zip(b.to_cpu()?.data())
            .map(|(x, y)| (x - y).powi(2))
            .sum();
        let norm: f64 = a.iter().map(|x| x * x).sum();
        assert!(
            (error / norm).sqrt() < 5e-5,
            "relative L2 {}",
            (error / norm).sqrt()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn layer_reuse_and_time_last_mean() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cell = SpikingLayer::rate(network(false)?);
    cell.set_step_mode(StepMode::Single);
    assert!(cell.accelerate(&gpu).is_err());
    cell.set_step_mode(StepMode::TimeLast);
    let graph = ForwardGraph::build(|g, x| {
        let a = g.apply(x, &cell)?;
        let double = g.add(x, x)?;
        let b = g.apply(double, &cell)?;
        g.add(a, b)
    })?;
    let x = data(&[3, 5, 17], 6.)?;
    x.set_requires_grad(true)?;
    let y = graph.forward(&x)?;
    let seed = data(&y.shape(), 0.3)?;
    y.backward_with_grad(&seed.data())?;
    let model = gpu.accelerate_graph(&graph)?;
    let result = model.vjp(&[&gpu.upload(&x)?], &[&gpu.upload(&seed)?])?;
    close(&result.outputs[0], &y.data(), "mean")?;
    close(
        result.inputs[0].as_ref().unwrap(),
        &x.grad().unwrap(),
        "mean input",
    )?;
    assert_eq!(result.parameters.len(), 2);
    for (t, grad) in cell.parameters().iter().zip(result.parameters) {
        close(grad.as_ref().unwrap(), &t.grad().unwrap(), "shared weight")?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sequence_mse_cache_validation_and_adam_resume() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = SpikingLayer::sequence(network(false)?);
    let mut model = layer.accelerate(&gpu)?;
    assert!(model.cpu_layers().is_empty() && model.supports_training());
    let x = gpu.upload(&data(&[8, 16, 5], 8.)?)?;
    let target = gpu.upload(&data(&[8, 16, 5], -62.)?)?;
    let wrong = target.reshape(&[8, 80])?;
    assert!(model.step(&x, Target::Mse(&wrong), 0.0001).is_err());
    let first = model
        .step(&x, Target::Mse(&target), 0.0001)?
        .to_cpu()?
        .item()?;
    assert!(model.step(&x, Target::Mse(&wrong), 0.0001).is_err());
    let staged = gpu.upload(&data(&[8, 16, 5], -62.)?)?;
    let next = model
        .step(&x, Target::Mse(&staged), 0.0001)?
        .to_cpu()?
        .item()?;
    assert!(next < first);
    assert!(model.step(&x, Target::Mse(&wrong), 0.0001).is_err());
    let mut opt = model.adam(AdamConfig {
        learning_rate: 0.002,
        ..Default::default()
    })?;
    let before = gpu.transfer_stats();
    let loss = opt.step_many(&x, Target::Mse(&target), 4)?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    let values = loss.to_cpu()?.data();
    assert!(values[3] < values[0]);
    let path = std::env::temp_dir().join(format!(
        "xiyiml-hh-cable-{}.safetensors",
        std::process::id()
    ));
    opt.save_checkpoint(&path, &GpuTrainingState::default())?;
    let expected = opt.step(&x, Target::Mse(&target))?.to_cpu()?.data();
    opt.model().sync_to_cpu()?;
    let second = SpikingLayer::sequence(network(false)?);
    let mut restored = second.accelerate(&gpu)?;
    let mut resume = restored.adam(Default::default())?;
    let state = resume.load_checkpoint(&path);
    std::fs::remove_file(path).unwrap();
    let _ = state?;
    assert_eq!(resume.steps(), 4);
    assert_eq!(
        resume.step(&x, Target::Mse(&target))?.to_cpu()?.data(),
        expected
    );
    resume.model().sync_to_cpu()?;
    for (a, b) in layer.parameters().iter().zip(second.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}
