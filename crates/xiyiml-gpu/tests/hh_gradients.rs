use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module, StepMode},
    optim::AdamConfig,
    snn::{HhConfig, HhReadout, Neuron, Solver, SpikingLayer, StatefulNeuron, TrainableHh},
};
use xiyiml_gpu::{Accelerate, Gpu, GpuStatefulNeuron, GpuTensor, GpuTrainingState, Target};

fn data(values: Vec<f64>, shape: &[usize]) -> Result<Tensor> {
    Tensor::new_with_dtype(values, shape.to_vec(), DType::F32)
}

fn close(actual: &GpuTensor, expected: &[f64], name: &str) -> Result<()> {
    let values = actual.to_cpu()?.data();
    assert_eq!(values.len(), expected.len());
    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 2e-4 * (1. + b.abs()),
            "{name}[{i}] {a} != {b}"
        );
    }
    Ok(())
}

fn compare(
    gpu: &Gpu,
    cell: &StatefulNeuron<HhConfig, 4>,
    fast: &GpuStatefulNeuron,
    readout: HhReadout,
    trace: bool,
) -> Result<()> {
    // One partially occupied workgroup, with both removable singularities in
    // the first integration stage. Only the -55 mV lanes cross the threshold.
    let (t, w) = (6, 129);
    let x = data(
        (0..t * w).map(|i| 18.5 + (i % 5) as f64 / 16.).collect(),
        &[t, w],
    )?;
    let init = [
        data(
            (0..w)
                .map(|i| if i % 2 == 0 { -55. } else { -40. })
                .collect(),
            &[w],
        )?,
        Tensor::full(&[w], 0.07, DType::F32)?,
        Tensor::full(&[w], 0.55, DType::F32)?,
        Tensor::full(&[w], 0.32, DType::F32)?,
    ];
    let gains = data(vec![0.13, -0.08, 0.19], &[3])?;
    for v in [&x, &gains].into_iter().chain(&init) {
        v.set_requires_grad(true)?;
    }
    let (spikes, states) = cell.hh_trace_with_log_gains(&x, Some(&init), &gains)?;
    let cpu_output = match readout {
        HhReadout::Voltage => &states[0],
        HhReadout::Spikes => &spikes,
    };
    let mut cpu_state = Tensor::stack(&states, 0)?;
    if !trace {
        cpu_state = cpu_state.select(1, -1)?;
    }
    let dy = data(
        (0..t * w).map(|i| ((i % 9) as f64 - 2.) / 16.).collect(),
        &[t, w],
    )?;
    let ds = data(
        (0..cpu_state.numel())
            .map(|i| ((i % 7) + 1) as f64 / 64.)
            .collect(),
        &cpu_state.shape(),
    )?;
    cpu_output
        .mul(&dy)?
        .sum()?
        .add(&cpu_state.mul(&ds)?.sum()?)?
        .backward()?;

    let current = gpu.upload(&x)?;
    let initial = gpu.upload(&Tensor::stack(&init, 0)?)?;
    let log_gains = gpu.upload(&gains)?;
    let pass = if trace {
        fast.hh_trace_training(&current, Some(&initial), &log_gains, readout)?
    } else {
        fast.hh_training(&current, Some(&initial), &log_gains, readout)?
    };
    assert_eq!(pass.state().shape(), cpu_state.shape());
    assert_eq!(pass.output().shape(), [t, w]);
    if readout == HhReadout::Spikes {
        assert_eq!(spikes.sum()?.item()?, w.div_ceil(2) as f64);
        assert_eq!(pass.output().to_cpu()?.data(), spikes.data());
    } else {
        close(pass.output(), &cpu_output.data(), "voltage")?;
    }
    close(pass.state(), &cpu_state.data(), "state")?;
    let grad = pass.backward(&gpu.upload(&dy)?, Some(&gpu.upload(&ds)?))?;
    let steps = t * cell.substeps();
    assert_eq!(pass.history_bytes(), (steps * w * 16) as u64);
    if !trace {
        let compact = fast.clone().with_hh_checkpointing()?.hh_training(
            &current,
            Some(&initial),
            &log_gains,
            readout,
        )?;
        assert_eq!(compact.history_bytes(), (steps.div_ceil(8) * w * 16) as u64);
        assert_eq!(
            compact.output().to_cpu()?.data(),
            pass.output().to_cpu()?.data()
        );
        let recomputed = compact.backward(&gpu.upload(&dy)?, Some(&gpu.upload(&ds)?))?;
        close(
            &recomputed.grad_input,
            &grad.grad_input.to_cpu()?.data(),
            "checkpoint current",
        )?;
        close(
            &recomputed.grad_initial,
            &grad.grad_initial.to_cpu()?.data(),
            "checkpoint state",
        )?;
        close(
            &recomputed.grad_log_gains,
            &grad.grad_log_gains.to_cpu()?.data(),
            "checkpoint channels",
        )?;
    }
    let initial_grad = init
        .iter()
        .flat_map(|s| s.grad().unwrap())
        .collect::<Vec<_>>();
    close(&grad.grad_initial, &initial_grad, "initial state gradient")?;
    close(&grad.grad_input, &x.grad().unwrap(), "current gradient")?;
    assert_eq!(grad.grad_log_gains.shape(), [3]);
    let dg = gains.grad().unwrap();
    assert!(dg.iter().all(|v| v.abs() > 1e-4));
    close(&grad.grad_log_gains, &dg, "Na, K and leak gradients")
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn hh_solver_readouts_and_shared_channel_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for (solver, substeps) in [(Solver::Euler, 1), (Solver::Midpoint, 2), (Solver::Rk4, 3)] {
        let cell = Neuron::hodgkin_huxley(HhConfig {
            threshold: -54.58,
            capacitance: 1.1,
            ..Default::default()
        })?
        .with_solver(solver, substeps)?;
        let fast = GpuStatefulNeuron::from_cpu(&gpu, &cell)?;
        for readout in [HhReadout::Voltage, HhReadout::Spikes] {
            for trace in [false, true] {
                compare(&gpu, &cell, &fast, readout, trace)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn hh_optional_seeds_shapes_and_invalid_device_values() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::hodgkin_huxley(HhConfig::default())?;
    let hh = GpuStatefulNeuron::from_cpu(&gpu, &cell)?;
    let other = GpuStatefulNeuron::from_cpu(&gpu, &Neuron::adex(Default::default())?)?;
    let x = gpu.upload(&Tensor::full(&[8], 10., DType::F32)?)?;
    let z = gpu.upload(&Tensor::full(&[3], 0., DType::F32)?)?;
    let voltage = HhReadout::Voltage;
    assert!(other.hh_training(&x, None, &z, voltage).is_err());
    assert!(hh.hh_training(&x, None, &x, voltage).is_err());
    assert!(hh.hh_training(&x, Some(&z), &z, voltage).is_err());
    let short = hh.hh_training(&x, None, &z, voltage)?;
    let trace = hh.hh_trace_training(&x, None, &z, voltage)?;
    assert!(trace.backward(&z, None).is_err());
    assert!(trace.backward(&x, Some(short.state())).is_err());
    let a = short.backward(&x, None)?;
    let b = trace.backward(&x, None)?;
    close(
        &b.grad_input,
        &a.grad_input.to_cpu()?.data(),
        "unseeded trace",
    )?;
    close(
        &b.grad_log_gains,
        &a.grad_log_gains.to_cpu()?.data(),
        "unseeded gains",
    )?;
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 100.] {
        let bad = gpu.upload(&data(vec![invalid, 0., 0.], &[3])?)?;
        let pass = hh.hh_training(&x, None, &bad, voltage)?;
        assert!(pass.output().to_cpu()?.data().iter().all(|v| v.is_nan()));
    }
    Ok(())
}

fn layer(readout: HhReadout) -> Result<TrainableHh> {
    TrainableHh::new(
        Neuron::hodgkin_huxley(HhConfig {
            threshold: -63.,
            ..Default::default()
        })?,
        readout,
        DType::F32,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn hh_shared_layer_layouts_and_mean_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    for (readout, mode, rate) in [
        (HhReadout::Voltage, StepMode::TimeLast, false),
        (HhReadout::Spikes, StepMode::BatchFirst, false),
        (HhReadout::Voltage, StepMode::TimeMajor, true),
        (HhReadout::Spikes, StepMode::TimeLast, true),
    ] {
        let mut cell = if rate {
            SpikingLayer::rate(layer(readout)?)
        } else {
            SpikingLayer::sequence(layer(readout)?)
        };
        cell.set_step_mode(mode);
        cell.cell().log_gains().assign(&[0.02, -0.03, 0.01])?;
        let graph = ForwardGraph::build(|g, x| {
            let a = g.apply(x, &cell)?;
            let double = g.add(x, x)?;
            let b = g.apply(double, &cell)?;
            g.add(a, b)
        })?;
        let shape = match mode {
            StepMode::TimeLast => [3, 2, 16],
            StepMode::TimeMajor => [16, 3, 2],
            _ => [3, 16, 2],
        };
        let x = Tensor::full(&shape, 8., DType::F32)?;
        x.set_requires_grad(true)?;
        let y = graph.forward(&x)?;
        let seed = Tensor::full(&y.shape(), 0.1, DType::F32)?;
        y.backward_with_grad(&seed.data())?;
        let model = gpu.accelerate_graph(&graph)?;
        let (gx, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
        let before = gpu.transfer_stats();
        let result = model.vjp(&[&gx], &[&dy])?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!((stats.submissions, stats.downloaded_bytes), (1, 0));
        assert_eq!(result.parameters.len(), 1);
        close(&result.outputs[0], &y.data(), "readout")?;
        close(
            result.inputs[0].as_ref().unwrap(),
            &x.grad().unwrap(),
            "input",
        )?;
        close(
            result.parameters[0].as_ref().unwrap(),
            &cell.cell().log_gains().grad().unwrap(),
            "shared gains",
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn voltage_adam_stays_resident_and_resumes_exactly() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = SpikingLayer::sequence(layer(HhReadout::Voltage)?);
    let x = Tensor::full(&[8, 32], 9., DType::F32)?;
    let target = Tensor::full(&[8, 32], -60., DType::F32)?;
    let (gx, gy) = (gpu.upload(&x)?, gpu.upload(&target)?);
    let config = AdamConfig {
        learning_rate: 0.005,
        ..Default::default()
    };
    let mut model = cell.accelerate(&gpu)?;
    assert!(model.supports_training() && model.cpu_layers().is_empty());
    let mut opt = model.adam(config.clone())?;
    let before = gpu.transfer_stats();
    let losses = opt.step_many(&gx, Target::Mse(&gy), 6)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(stats.downloaded_bytes, 0);
    let values = losses.to_cpu()?.data();
    assert!(values[5] < values[0], "{values:?}");
    let file = std::env::temp_dir().join(format!("xiyiml-hh-{}.safetensors", std::process::id()));
    opt.save_checkpoint(&file, &GpuTrainingState::default())?;
    let reference = opt.step(&gx, Target::Mse(&gy))?.to_cpu()?;
    opt.model().sync_to_cpu()?;
    let expected = cell.cell().log_gains().data();
    assert!(expected.iter().all(|x| x.is_finite() && *x != 0.));
    let fresh = SpikingLayer::sequence(layer(HhReadout::Voltage)?);
    let mut restored = fresh.accelerate(&gpu)?;
    let mut resumed = restored.adam(config)?;
    let state = resumed.load_checkpoint(&file);
    std::fs::remove_file(file).unwrap();
    let _ = state?;
    assert_eq!(resumed.steps(), 6);
    assert_eq!(
        resumed.step(&gx, Target::Mse(&gy))?.to_cpu()?.data(),
        reference.data()
    );
    resumed.model().sync_to_cpu()?;
    assert_eq!(fresh.cell().log_gains().data(), expected);
    Ok(())
}
