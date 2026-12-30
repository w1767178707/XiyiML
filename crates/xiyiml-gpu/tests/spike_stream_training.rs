use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, StepMode},
    optim::RmspropConfig,
    snn::{Neuron, NeuronConfig, SpikingLayer},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor};

fn data(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 5 + offset) % 23) as f32 / 16. - 0.25)
            .collect(),
        shape.to_vec(),
    )
}
fn close(a: &GpuTensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.to_cpu()?.data().into_iter().zip(b.data()) {
        assert!((x - y).abs() < 4e-5 * (1. + y.abs()), "{x} != {y}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tied_plif_and_linear_match_full_graph_sgd() -> Result<()> {
    let gpu = Gpu::new()?;
    let shared = SpikingLayer::sequence(Neuron::parametric_lif(
        2.,
        false,
        Default::default(),
        DType::F32,
    )?);
    let affine = nn::Linear::from_weights(
        Tensor::from_f32_values(vec![1., 0.25, -0.125, 0.5, 0.25, 0.75], vec![2, 3])?,
        Some(Tensor::from_f32_values(vec![0.15, -0.125], vec![2])?),
    )?;
    for parameter in affine.parameters() {
        parameter.set_requires_grad(true)?;
    }
    let graph = nn::ForwardGraph::build(|g, x| {
        let current = g.apply_named(x, "drive", &affine)?;
        let first = g.apply(current, &shared)?;
        let second = g.affine(first, 0.625, 0.25)?;
        let second = g.apply(second, &shared)?;
        g.add(first, second)
    })?;
    let mut model = gpu.accelerate_graph(&graph)?;
    let x = data(&[2, 11, 3], 1)?;
    let seed = data(&[2, 11, 2], 4)?;
    let full = model.vjp(&[&gpu.upload(&x)?], &[&gpu.upload(&seed)?])?;
    let chunks = [(0, 3), (3, 1), (4, 7)];
    let split = |t: &Tensor| {
        chunks
            .iter()
            .map(|&(start, len)| gpu.upload(&t.narrow(1, start, len)?))
            .collect::<Result<Vec<_>>>()
    };
    let inputs = split(&x)?;
    let seeds = split(&seed)?;
    let mut tape = model.spike_tape()?;
    let before = gpu.transfer_stats();
    let ys = inputs
        .iter()
        .map(|v| tape.forward(v))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(tape.len(), 3);
    assert_eq!(tape.voltages().len(), 2);
    assert!(tape.set_voltages(&[]).is_err());
    let gradients = tape.backward(&seeds.iter().collect::<Vec<_>>(), &[])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.waits, stats.submissions),
        (0, 0, 4)
    );
    assert!(tape.is_empty());
    assert_eq!(gradients.initial.len(), 2);
    assert!(gradients.initial.iter().all(Option::is_some));
    drop(tape);
    let expected_y = full.outputs[0].to_cpu()?;
    let expected_dx = full.inputs[0].as_ref().unwrap().to_cpu()?;
    for (i, (start, len)) in chunks.into_iter().enumerate() {
        close(&ys[i], &expected_y.narrow(1, start, len)?)?;
        close(
            gradients.inputs[i].as_ref().unwrap(),
            &expected_dx.narrow(1, start, len)?,
        )?;
    }
    assert_eq!(gradients.parameters.len(), full.parameters.len());
    for (a, b) in gradients.parameters.iter().zip(&full.parameters) {
        close(a.as_ref().unwrap(), &b.as_ref().unwrap().to_cpu()?)?;
    }
    let ids = model.parameter_ids();
    let host = graph.parameters();
    let before: Vec<_> = host.iter().map(Tensor::data).collect();
    model.apply_gradients(&gradients.parameters, 0.03125)?;
    model.sync_to_cpu()?;
    for (p, old) in host.iter().zip(before) {
        let i = ids.iter().position(|&id| id == p.id()).unwrap();
        let dw = full.parameters[i].as_ref().unwrap().to_cpu()?.data();
        for ((a, b), g) in p.data().into_iter().zip(old).zip(dw) {
            assert!((a - b + 0.03125 * g).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn rate_boundary_retries_truncation_and_external_optimizer() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::rate(Neuron::parametric_lif(
        2.,
        true,
        NeuronConfig::default(),
        DType::F32,
    )?);
    layer.set_step_mode(StepMode::TimeMajor);
    let cell = GpuNeuron::from_cpu(&gpu, layer.cell())?;
    let mut net = gpu.accelerate(&layer)?;
    let init = gpu.upload(&data(&[2, 3], 6)?)?;
    let terminal = gpu.upload(&data(&[2, 3], 3)?)?;
    let x = data(&[8, 2, 3], 7)?;
    let head = gpu.upload(&x.narrow(0, 0, 3)?)?;
    let tail = gpu.upload(&x.narrow(0, 3, 5)?)?;
    let seed = gpu.upload(&data(&[2, 3], 1)?)?;
    let full = cell.spike_rate_vjp(&gpu.upload(&x)?, Some(&init), &seed, Some(&terminal))?;
    let mut tape = net.spike_tape()?;
    tape.set_voltages(std::slice::from_ref(&init))?;
    let _ = tape.forward(&head)?;
    let split = tape.voltages()[0].clone();
    assert!(tape.forward(&gpu.upload(&data(&[2, 1, 3], 1)?)?).is_err());
    let _ = tape.forward(&tail)?;
    let a = seed.scale(3. / 8.)?;
    let b = seed.scale(5. / 8.)?;
    assert!(tape.backward(&[&seed], &[]).is_err());
    assert!(tape.backward(&[&head, &b], &[]).is_err());
    assert!(tape.backward(&[&a, &b], &[Some(head.clone())]).is_err());
    assert_eq!(tape.len(), 2);
    let g = tape.backward(&[&a, &b], &[Some(terminal.clone())])?;
    close(g.initial[0].as_ref().unwrap(), &full.grad_initial.to_cpu()?)?;
    close(&g.voltages[0], &full.voltage.to_cpu()?)?;
    close(
        g.parameters[0].as_ref().unwrap(),
        &full.grad_w.unwrap().to_cpu()?,
    )?;
    close(
        g.inputs[1].as_ref().unwrap(),
        &full.grad_input.to_cpu()?.narrow(0, 3, 5)?,
    )?;
    tape.set_voltages(&[init])?;
    let _ = tape.forward(&head)?;
    tape.detach();
    let _ = tape.forward(&tail)?;
    let only = tape.backward(&[&b], &[Some(terminal.clone())])?;
    assert_eq!(only.inputs.len(), 1);
    let expected = cell.spike_rate_vjp(&tail, Some(&split), &b, Some(&terminal))?;
    close(
        only.initial[0].as_ref().unwrap(),
        &expected.grad_initial.to_cpu()?,
    )?;
    tape.reset();
    assert!(tape.voltages().is_empty());
    drop(tape);
    let mut optimizer = net.optimizer(RmspropConfig::default())?;
    net.apply_optimizer_gradients(&mut optimizer, &g.parameters)?;
    assert_eq!(optimizer.steps(), 1);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn detached_spikes_still_receive_terminal_voltage_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::sequence(Neuron::integrate_and_fire(Default::default())?);
    layer.set_step_mode(StepMode::TimeLast);
    let cell = GpuNeuron::from_cpu(&gpu, layer.cell())?;
    let graph = nn::ForwardGraph::build(|g, x| {
        let y = g.apply(x, &layer)?;
        g.detach(y)
    })?;
    let net = gpu.accelerate_graph(&graph)?;
    let tm = data(&[32, 2, 3], 3)?;
    let input = gpu.upload(&tm.movedim(&[0], &[-1])?)?;
    let seed = gpu.upload(&Tensor::full(&tm.shape(), 0., DType::F32)?)?;
    let final_seed = gpu.upload(&data(&[2, 3], 2)?)?;
    let expected = cell.spikes_vjp(&gpu.upload(&tm)?, None, &seed, Some(&final_seed))?;
    let mut tape = net.spike_tape()?;
    let _ = tape.forward(&input)?;
    let g = tape.backward(&[&input], &[Some(final_seed)])?;
    close(
        g.initial[0].as_ref().unwrap(),
        &expected.grad_initial.to_cpu()?,
    )?;
    close(
        g.inputs[0].as_ref().unwrap(),
        &expected.grad_input.to_cpu()?.movedim(&[0], &[-1])?,
    )?;
    Ok(())
}
