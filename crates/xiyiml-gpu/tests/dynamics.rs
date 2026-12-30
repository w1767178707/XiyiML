use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module, Sequential},
    random::Rng,
    snn::{
        AdExConfig, ConductanceConfig, HhConfig, HindmarshRoseConfig, IfbConfig, IzhikevichConfig,
        Model, MorrisLecarConfig, MorrisLecarFullConfig, Neuron, PifConfig, Solver, SpikingLayer,
        StatefulNeuron, Surrogate, WangBuzsakiConfig,
    },
};
use xiyiml_gpu::{Accelerate, Gpu, GpuStatefulNeuron};

fn data(values: Vec<f64>, shape: &[usize]) -> Result<Tensor> {
    Tensor::new_with_dtype(values, shape.to_vec(), DType::F32)
}

fn close(a: &Tensor, b: &[f64], name: &str) {
    let actual = a.data();
    assert_eq!(actual.len(), b.len());
    for (i, (x, y)) in actual.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= 2e-4 * (1. + y.abs()),
            "{name}[{i}] {x} != {y}"
        );
    }
}

fn compare<M: Model<N>, const N: usize>(
    gpu: &Gpu,
    cell: StatefulNeuron<M, N>,
    current: f64,
) -> Result<()> {
    let fast = GpuStatefulNeuron::from_cpu(gpu, &cell)?;
    assert_eq!(fast.channels(), M::CHANNELS);
    assert_eq!(fast.state_names(), cell.state_names());
    let (t, w) = (8, 131);
    let mut shape = vec![t, w];
    let mut values = Vec::new();
    for i in 0..t * w {
        values.push(current * (1. + (i % 7) as f64 / 256.));
        if M::CHANNELS > 1 {
            values.extend([0.7, 0.25]);
        }
    }
    if M::CHANNELS > 1 {
        shape.push(3);
    }
    let x = data(values, &shape)?;
    x.set_requires_grad(true)?;
    let init = cell
        .model()
        .initial()
        .map(|v| data(vec![v; w], &[w]).unwrap());
    for v in &init {
        v.set_requires_grad(true)?;
    }
    let seed = data(
        (0..t * w).map(|i| ((i % 19) as f64 - 8.) / 16.).collect(),
        &[t, w],
    )?;
    let terminal = data(
        (0..N * w).map(|i| ((i % 13) as f64 - 6.) / 8.).collect(),
        &[N, w],
    )?;
    let (s, y) = cell.multi_step_with_state(&x, Some(&init))?;
    let tail = Tensor::stack(&y, 0)?;
    s.mul(&seed)?
        .sum()?
        .add(&tail.mul(&terminal)?.sum()?)?
        .backward()?;
    let gx = gpu.upload(&x)?;
    let initial = gpu.upload(&Tensor::stack(&init, 0)?)?;
    let r = fast.spikes_vjp(
        &gx,
        Some(&initial),
        &gpu.upload(&seed)?,
        Some(&gpu.upload(&terminal)?),
    )?;
    assert_eq!(s.data(), r.spikes.to_cpu()?.data());
    close(&r.state.to_cpu()?, &tail.data(), "state");
    close(&r.grad_input.to_cpu()?, &x.grad().unwrap(), "input grad");
    let di = init
        .iter()
        .flat_map(|v| v.grad().unwrap())
        .collect::<Vec<_>>();
    close(&r.grad_initial.to_cpu()?, &di, "state grad");
    x.zero_grad();
    let (events, trace) = cell.multi_step_trace(&x, None)?;
    let (spikes, trajectory) = fast.multi_step_trace(&gx, None)?;
    assert_eq!(spikes.to_cpu()?.data(), s.data());
    let trace = Tensor::stack(&trace, 0)?;
    close(&trajectory.to_cpu()?, &trace.data(), "trace");
    let trajectory_seed = data(
        (0..t * N * w)
            .map(|i| ((i % 7) as f64 - 3.) / 32.)
            .collect(),
        &[N, t, w],
    )?;
    trace
        .mul(&trajectory_seed)?
        .sum()?
        .add(&events.mul(&seed)?.sum()?)?
        .backward()?;
    let r = fast.trajectory_vjp(
        &gx,
        None,
        &gpu.upload(&seed)?,
        &gpu.upload(&trajectory_seed)?,
    )?;
    close(
        &r.grad_input.to_cpu()?,
        &x.grad().unwrap(),
        "trajectory gradient",
    );
    assert_eq!(r.grad_initial.shape(), [N, w]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn izhikevich_midpoint_rate_matches_explicit_spike_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::izhikevich(IzhikevichConfig::default())?
        .with_solver(Solver::Midpoint, 2)?
        .with_detach_reset(true);
    let device = GpuStatefulNeuron::from_cpu(&gpu, &cell)?;
    let (steps, width) = (31, 5);
    let x = data(vec![35.; steps * width], &[steps, width])?;
    let seed = data(vec![0.25, -1., 0., 1., -0.5], &[width])?;
    x.set_requires_grad(true)?;
    let (events, _) = cell.multi_step_with_state(&x, None)?;
    let seeds: Vec<_> = seed
        .data()
        .repeat(steps)
        .iter()
        .map(|v| v / steps as f64)
        .collect();
    events.backward_with_grad(&seeds)?;
    let pass = device.spike_rate_vjp(&gpu.upload(&x)?, None, &gpu.upload(&seed)?, None)?;
    close(
        &pass.grad_input.to_cpu()?,
        &x.grad().unwrap(),
        "rate gradient",
    );
    compare(&gpu, cell, 100.)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn izhikevich_long_traces_match_cpu_after_repeated_resets() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::izhikevich(IzhikevichConfig::default())?
        .with_surrogate(Surrogate::ATan { alpha: 0.05 })?;
    let device = GpuStatefulNeuron::from_cpu(&gpu, &cell)?;
    for (steps, lanes) in [(128, 256), (512, 32), (2048, 32)] {
        let count = steps * lanes;
        let x = data(
            (0..count)
                .map(|i| 35. * (1. + (i % 7) as f64 / 256.))
                .collect(),
            &[steps, lanes],
        )?;
        let seed = data(
            (0..count).map(|i| (i % 17) as f64 / 8. - 1.).collect(),
            &[steps, lanes],
        )?;
        x.set_requires_grad(true)?;
        let (spikes, state) = cell.multi_step_with_state(&x, None)?;
        spikes.backward_with_grad(&seed.data())?;
        let gx = gpu.upload(&x)?;
        let (events, terminal) = device.multi_step_with_state(&gx, None)?;
        let pass = device.spikes_vjp(&gx, None, &gpu.upload(&seed)?, None)?;
        let expected = spikes.data();
        assert!(expected.iter().sum::<f64>() > 2. * lanes as f64);
        assert_eq!(events.to_cpu()?.data(), expected);
        assert_eq!(pass.spikes.to_cpu()?.data(), expected);
        let end = terminal.to_cpu()?;
        let saved = pass.state.to_cpu()?;
        let dx = pass.grad_input.to_cpu()?;
        close(&saved, &end.data(), "forward and training state");
        assert!(dx.data().iter().all(|v| v.is_finite()));
        // The portable FP32 integrator is covered by the short reference
        // traces. Its per-stage rounding can compound over hundreds of steps.
        if gpu.supports_f64() {
            let cpu = Tensor::stack(&state, 0)?.data();
            close(&end, &cpu, "Izhikevich final state");
            close(&saved, &cpu, "Izhikevich training state");
            close(&dx, &x.grad().unwrap(), "Izhikevich input gradient");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn ionic_and_reset_dynamics() -> Result<()> {
    let g = Gpu::new()?;
    compare(&g, Neuron::adex(AdExConfig::default())?, 1400.)?;
    compare(&g, Neuron::izhikevich(IzhikevichConfig::default())?, 35.)?;
    compare(&g, Neuron::ifb(IfbConfig::default())?, 25.)?;
    compare(&g, Neuron::conductance(ConductanceConfig::default())?, 500.)?;
    compare(
        &g,
        Neuron::pif(PifConfig {
            refractory: 1.25,
            ..Default::default()
        })?,
        0.8,
    )?;
    compare(&g, Neuron::hodgkin_huxley(HhConfig::default())?, 10.)?;
    compare(&g, Neuron::wang_buzsaki(WangBuzsakiConfig::default())?, 3.)?;
    compare(
        &g,
        Neuron::hindmarsh_rose(HindmarshRoseConfig::default())?,
        3.,
    )?;
    compare(&g, Neuron::morris_lecar(MorrisLecarConfig::default())?, 95.)?;
    compare(
        &g,
        Neuron::morris_lecar_full(MorrisLecarFullConfig::default())?,
        95.,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn solvers_resets_and_crossings() -> Result<()> {
    let g = Gpu::new()?;
    compare(
        &g,
        Neuron::izhikevich(IzhikevichConfig {
            dt: 0.2,
            recovery_after_voltage: true,
            threshold: -61.,
            soft_reset: true,
            ..Default::default()
        })?
        .with_solver(Solver::Euler, 3)?
        .with_surrogate(Surrogate::ATan { alpha: 2. })?,
        15.,
    )?;
    compare(
        &g,
        Neuron::adex(AdExConfig {
            e_leak: -51.,
            threshold: -49.,
            v_reset: -52.,
            ..Default::default()
        })?
        .with_solver(Solver::Midpoint, 2)?
        .with_detach_reset(true),
        1750.,
    )?;
    compare(
        &g,
        Neuron::conductance(ConductanceConfig {
            threshold: -69.5,
            soft_reset: true,
            ..Default::default()
        })?
        .with_solver(Solver::Rk4, 2)?,
        580.,
    )?;
    compare(
        &g,
        Neuron::ifb(IfbConfig {
            threshold: -59.,
            v_reset: -63.,
            ..Default::default()
        })?,
        50.,
    )?;
    compare(
        &g,
        Neuron::hodgkin_huxley(HhConfig {
            v_init: -55.,
            threshold: -54.6,
            ..Default::default()
        })?,
        8.,
    )?;
    compare(
        &g,
        Neuron::wang_buzsaki(WangBuzsakiConfig {
            v_init: -35.,
            threshold: -34.9,
            ..Default::default()
        })?,
        8.,
    )?;
    compare(
        &g,
        Neuron::morris_lecar(MorrisLecarConfig {
            threshold: -59.6,
            ..Default::default()
        })?,
        95.,
    )?;
    compare(
        &g,
        Neuron::hindmarsh_rose(HindmarshRoseConfig {
            threshold: -1.45,
            ..Default::default()
        })?,
        3.,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn streamed_gradients_and_rate() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::pif(PifConfig {
        refractory: 0.0625,
        ..Default::default()
    })?
    .with_solver(Solver::Euler, 4)?;
    let fast = GpuStatefulNeuron::from_cpu(&gpu, &cell)?;
    let x = data(vec![8., 4.5, 1., 0.1, 2., 2.1], &[3, 2])?;
    let chunk = gpu.upload(&x)?;
    let full = gpu.upload(&data(x.data().repeat(2), &[6, 2])?)?;
    let reference = fast.spikes_vjp(&full, None, &full, None)?;
    let head = fast.spikes_vjp(&chunk, None, &chunk, None)?;
    let tail = fast.spikes_vjp(&chunk, Some(&head.state), &chunk, None)?;
    let joined = fast.spikes_vjp(&chunk, None, &chunk, Some(&tail.grad_initial))?;
    close(
        &reference.state.to_cpu()?,
        &tail.state.to_cpu()?.data(),
        "terminal",
    );
    close(
        &reference.grad_initial.to_cpu()?,
        &joined.grad_initial.to_cpu()?.data(),
        "BPTT",
    );
    close(
        &reference.grad_input.to_cpu()?,
        &[
            joined.grad_input.to_cpu()?.data(),
            tail.grad_input.to_cpu()?.data(),
        ]
        .concat(),
        "chunk",
    );
    assert!(head.spikes.to_cpu()?.data().iter().any(|&v| v > 1.));
    let mut state = None;
    for (seq, expected) in x
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .zip(head.spikes.to_cpu()?.data().as_chunks::<2>().0)
    {
        let frame = gpu.upload(&data(seq.to_vec(), &[2])?)?;
        let (spike, after) = fast.single_step_with_state(&frame, state.as_ref())?;
        assert_eq!(spike.to_cpu()?.data(), &expected[..]);
        state = Some(after);
    }
    close(
        &head.state.to_cpu()?,
        &state.unwrap().to_cpu()?.data(),
        "single",
    );
    let dy = gpu.upload(&data(vec![0.25, -0.5], &[2])?)?;
    let rate = fast.spike_rate_vjp(&full, None, &dy, None)?;
    let seed = gpu.upload(&data([1. / 24., -1. / 12.].repeat(6), &[6, 2])?)?;
    let seq = fast.spikes_vjp(&full, None, &seed, None)?;
    close(
        &rate.grad_input.to_cpu()?,
        &seq.grad_input.to_cpu()?.data(),
        "rate",
    );
    close(
        &rate.spikes.to_cpu()?,
        &seq.spikes.to_cpu()?.mean_dim(0, false)?.data(),
        "firing rate",
    );
    assert!(fast.spike_rate_vjp(&full, None, &full, None).is_err());
    assert!(fast.multi_step_with_state(&full, Some(&full)).is_err());
    assert!(fast.spikes_vjp(&full, None, &full, Some(&dy)).is_err());
    let conductance = GpuStatefulNeuron::from_cpu(&gpu, &Neuron::conductance(Default::default())?)?;
    assert!(conductance.multi_step_with_state(&full, None).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn train_spiking_network() -> Result<()> {
    use xiyiml::{
        cpu, loss,
        optim::{Optimizer, Sgd},
    };
    let gpu = Gpu::new()?;
    let x = data(
        (0..96).map(|i| (i % 21) as f64 * 0.03 - 0.25).collect(),
        &[4, 8, 3],
    )?;
    let labels = [0, 1, 0, 1];
    cpu::with_linear_precision(cpu::LinearPrecision::Float32, || {
        let mut rng = Rng::new(64);
        for rate in [true, false] {
            let cell = Neuron::pif(PifConfig {
                bias: 0.375,
                refractory: 0.5,
                ..Default::default()
            })?;
            let layer = if rate {
                SpikingLayer::rate(cell)
            } else {
                SpikingLayer::sequence(cell)
            };
            let net = Sequential::new()
                .add(Linear::new(3, 4, true, &mut rng)?)
                .add(layer)
                .add(xiyiml::nn::Flatten::default())
                .add(Linear::new(if rate { 4 } else { 32 }, 2, true, &mut rng)?);
            net.to_dtype(DType::F32)?;
            let mut plan = net.accelerate(&gpu)?;
            assert!(plan.supports_training() && plan.cpu_layers().is_empty());
            let mut opt = Sgd::new(net.trainable_parameters()?, 0.01)?;
            let before = net.parameters()[0].data();
            let cost = loss::cross_entropy(&net.forward(&x)?, &labels)?;
            cost.backward()?;
            opt.step()?;
            let value = plan.train_batch(&x, &labels, 0.01)?;
            assert!((value - cost.item()?).abs() < 1e-5);
            let expected = net
                .parameters()
                .iter()
                .map(Tensor::data)
                .collect::<Vec<_>>();
            assert_ne!(expected[0], before);
            plan.sync_to_cpu()?;
            for (p, y) in net.parameters().iter().zip(&expected) {
                close(p, y, "trained");
            }
        }
        Ok(())
    })
}
