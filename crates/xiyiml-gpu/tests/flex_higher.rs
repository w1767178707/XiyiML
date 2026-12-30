use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module, StepMode},
    snn::{SpikingLayer, Surrogate, flex::FlexSn},
};
use xiyiml_gpu::{Gpu, GpuTensor, GraphDirection};

fn signal(shape: &[usize], phase: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 7 + phase) % 19) as f32 / 16. - 0.375)
            .collect(),
        shape.to_vec(),
    )
}

#[track_caller]
fn close(actual: &GpuTensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (a, b)) in actual
        .to_cpu()?
        .data()
        .into_iter()
        .zip(expected.data())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 8e-5 * (1. + b.abs()),
            "element {i}: {a} vs {b}"
        );
    }
    Ok(())
}

// For L = <seed, f(p)> the gradient of <dL/dp, direction> with respect
// to p is the HVP, and its gradient with respect to seed is the JVP.
// Both use the CPU surrogate graph, including across reset boundaries.
fn compare(
    gpu: &Gpu,
    graph: &ForwardGraph<'_>,
    inputs: &[Tensor],
    params: &[Tensor],
) -> Result<()> {
    let model = gpu.accelerate_graph(graph)?;
    assert_eq!(
        model.parameter_ids(),
        params.iter().map(Tensor::id).collect::<Vec<_>>()
    );
    for x in inputs {
        x.set_requires_grad(true)?;
    }
    let y = graph.forward_multi(&inputs.iter().collect::<Vec<_>>())?;
    let mut loss = Tensor::full(&[], 0., DType::F32)?;
    let mut seeds = Vec::new();
    for (i, out) in y.iter().enumerate() {
        let seed = signal(&out.shape(), i + 9)?;
        seed.set_requires_grad(true)?;
        loss = loss.add(&out.mul(&seed)?.sum()?)?;
        seeds.push(seed);
    }
    let mut parents = [inputs, params].concat();
    let gradients = loss.gradients(&parents, None, true)?;
    let mut dot = Tensor::full(&[], 0., DType::F32)?;
    let mut directions = Vec::new();
    for (i, g) in gradients.iter().enumerate() {
        let v = signal(&g.shape(), i + 11)?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
        directions.push(gpu.upload(&v)?);
    }
    let n = parents.len();
    parents.extend_from_slice(&seeds);
    let expected = dot.gradients(&parents, None, false)?;
    let (hvp, jvp) = expected.split_at(n);
    let device_inputs = inputs
        .iter()
        .map(|x| gpu.upload(x))
        .collect::<Result<Vec<_>>>()?;
    let device_seeds = seeds
        .iter()
        .map(|x| gpu.upload(x))
        .collect::<Result<Vec<_>>>()?;
    let dirs = directions.iter().map(Some).collect::<Vec<_>>();
    let (dx, dp) = dirs.split_at(inputs.len());
    let direction = GraphDirection {
        inputs: dx,
        parameters: dp,
    };
    let args = device_inputs.iter().collect::<Vec<_>>();
    let before = gpu.transfer_stats();
    let (outputs, tangents) = model.forward_jvp(&args, &direction)?;
    let hv = model.hessian_vector_product(
        &args,
        &direction,
        &device_seeds.iter().collect::<Vec<_>>(),
    )?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    assert_eq!(outputs.len(), y.len());
    assert_eq!(tangents.len(), y.len());
    assert_eq!(hv.outputs.len(), y.len());
    assert_eq!(hv.inputs.len(), inputs.len());
    assert_eq!(hv.parameters.len(), params.len());
    for i in 0..y.len() {
        close(&outputs[i], &y[i])?;
        close(&hv.outputs[i], &y[i])?;
        close(&tangents[i], &jvp[i])?;
    }
    for (got, want) in hv.inputs.iter().chain(&hv.parameters).zip(hvp) {
        close(got.as_ref().expect("connected FlexSn parent"), want)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn continuous_joint_input_scalar_and_channel_curvature() -> Result<()> {
    let gpu = Gpu::new()?;
    let decay = Tensor::full(&[], 0.375, DType::F32)?;
    let gain = Tensor::from_f32_slice(&[0.5, 0.75, 1.125], &[3])?;
    decay.set_requires_grad(true)?;
    gain.set_requires_grad(true)?;
    let cell = FlexSn::portable(
        [0.125],
        [("decay", decay), ("gain", gain)],
        |x, [v], [a, g]| {
            let h = (x * g + v * a).tanh();
            (h.square() + h.sigmoid(), [h])
        },
    )?;
    let graph = ForwardGraph::build(|g, x| g.apply(x, &cell))?;
    compare(&gpu, &graph, &[signal(&[2, 4, 3], 1)?], &cell.parameters())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn time_last_multiple_ports_and_graph_outputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cell = FlexSn::portable_core([0.125], [], |[x, y], [v], []| {
        let h = (v * 0.25 + x * y).tanh();
        ([h + x.square(), (h + y).sigmoid()], [h])
    })?;
    cell.set_step_mode(StepMode::TimeLast);
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let drives = g.add(x[0], x[1])?;
        let y = g.apply(drives, &cell)?;
        let z = g.mul(y, x[1])?;
        Ok(vec![y, z])
    })?;
    let shape = &[2, 3, 2, 4];
    compare(&gpu, &graph, &[signal(shape, 2)?, signal(shape, 5)?], &[])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn hard_spikes_use_surrogate_curvature_through_reset_and_rate() -> Result<()> {
    let gpu = Gpu::new()?;
    for (surrogate, mode, rate, shape) in [
        (
            Some(Surrogate::Sigmoid { alpha: 3. }),
            StepMode::BatchFirst,
            false,
            [2, 4, 3],
        ),
        (
            Some(Surrogate::ATan { alpha: 2. }),
            StepMode::TimeMajor,
            true,
            [4, 2, 3],
        ),
        (None, StepMode::TimeLast, false, [2, 3, 4]),
    ] {
        let gain = Tensor::full(&[], 1.125, DType::F32)?;
        gain.set_requires_grad(true)?;
        let cell = FlexSn::portable([0.125], [("gain", gain)], |x, [v], [g]| {
            let h = v * 0.5 + x * g;
            let z = h - 0.375;
            let s = match surrogate {
                Some(rule) => z.spike(rule),
                None => z.spike_with(|a| (a * g).tanh() * 0.5 + 0.5),
            };
            (s, [h - s * 0.375])
        })?;
        let mut layer = if rate {
            SpikingLayer::rate(cell)
        } else {
            SpikingLayer::sequence(cell)
        };
        layer.set_step_mode(mode);
        let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
        compare(&gpu, &graph, &[signal(&shape, 3)?], &layer.parameters())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn standard_cells_use_the_same_graph_hvp_rules() -> Result<()> {
    use xiyiml::snn::{Neuron, NeuronConfig, Reset};
    let gpu = Gpu::new()?;
    let cfg = NeuronConfig {
        reset: Reset::Soft,
        ..Default::default()
    };
    for cell in [
        Neuron::integrate_and_fire(cfg)?,
        Neuron::parametric_if(0.75, cfg, DType::F32)?,
        Neuron::qif(Default::default())?,
        Neuron::eif(Default::default())?,
        Neuron::lif(2.5, false, cfg)?,
        Neuron::parametric_lif(2.5, true, cfg, DType::F32)?,
    ] {
        let layer = SpikingLayer::sequence(cell);
        let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
        compare(&gpu, &graph, &[signal(&[2, 4, 3], 3)?], &layer.parameters())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn plif_tape_hessian_includes_all_state_losses_and_directions() -> Result<()> {
    use xiyiml::snn::{Neuron, NeuronConfig, Reset};
    let gpu = Gpu::new()?;
    let cell = Neuron::parametric_lif(
        2.5,
        false,
        NeuronConfig {
            reset: Reset::Hard(0.125),
            ..Default::default()
        },
        DType::F32,
    )?;
    let x = signal(&[5, 2], 4)?;
    let v = signal(&[2], 2)?;
    x.set_requires_grad(true)?;
    v.set_requires_grad(true)?;
    let (y, volts) = cell.multi_step_trace(&x, Some(&v))?;
    let dy = signal(&[5, 2], 1)?;
    let dv = signal(&[5, 2], 8)?;
    let end = signal(&[2], 10)?;
    let loss = y
        .mul(&dy)?
        .sum()?
        .add(&volts.mul(&dv)?.sum()?)?
        .add(&volts.select(0, 4)?.mul(&end)?.sum()?)?;
    let vars = [x.clone(), v.clone(), cell.w().unwrap().clone()];
    let first = loss.gradients(&vars, None, true)?;
    let dx = signal(&[5, 2], 11)?;
    let d0 = signal(&[2], 13)?;
    let dw = Tensor::full(&[], 0.375, DType::F32)?;
    let dot = first[0]
        .mul(&dx)?
        .sum()?
        .add(&first[1].mul(&d0)?.sum()?)?
        .add(&first[2].mul(&dw)?)?;
    let expected = dot.gradients(&vars, None, false)?;
    let mut layer = SpikingLayer::sequence(cell);
    layer.set_step_mode(StepMode::TimeMajor);
    let model = gpu.accelerate(&layer)?;
    let mut tape = model.spike_tape()?;
    tape.set_voltages(&[gpu.upload(&v)?])?;
    let mut dirs = Vec::new();
    let mut seeds = Vec::new();
    let mut traces = Vec::new();
    let blocks = [(0, 2), (2, 3)];
    for (i, n) in blocks {
        let _ = tape.forward_traced(&gpu.upload(&x.narrow(0, i, n)?)?)?;
        dirs.push(gpu.upload(&dx.narrow(0, i, n)?)?);
        seeds.push(gpu.upload(&dy.narrow(0, i, n)?)?);
        traces.push([Some(gpu.upload(&dv.narrow(0, i, n)?)?)]);
    }
    let terminal = [Some(gpu.upload(&end)?)];
    let directions = GraphDirection {
        inputs: &[Some(&dirs[0]), Some(&dirs[1])],
        parameters: &[Some(&gpu.upload(&dw)?)],
    };
    let d0 = gpu.upload(&d0)?;
    let seeds = seeds.iter().collect::<Vec<_>>();
    let traces = traces.iter().map(|t| t.as_slice()).collect::<Vec<_>>();
    assert!(
        tape.hessian_vector_product(&seeds, &traces, &terminal, &directions, &[Some(&dirs[0])])
            .is_err()
    );
    let before = gpu.transfer_stats();
    let g = tape.hessian_vector_product(&seeds, &traces, &terminal, &directions, &[Some(&d0)])?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    assert_eq!(tape.len(), 2);
    for ((i, n), p) in blocks.into_iter().zip(&g.inputs) {
        close(p.as_ref().unwrap(), &expected[0].narrow(0, i, n)?)?;
    }
    close(g.initial[0].as_ref().unwrap(), &expected[1])?;
    close(g.parameters[0].as_ref().unwrap(), &expected[2])?;
    let ordinary = tape.backward_traced(&seeds, &traces, &terminal)?;
    close(ordinary.parameters[0].as_ref().unwrap(), &first[2])?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn callback_tape_differentiates_detached_readout_via_history() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Tensor::from_f32_slice(&[0.5, 0.75], &[2])?;
    let decay = Tensor::full(&[], 0.25, DType::F32)?;
    let x = signal(&[4, 2], 1)?;
    let start = signal(&[2, 2], 7)?;
    let vars = [x.clone(), start.clone(), gain.clone()];
    for var in &vars {
        var.set_requires_grad(true)?;
    }
    let cell = FlexSn::callback(
        [0., 0.],
        [("decay", decay.clone()), ("gain", gain.clone())],
        |x, [u, v], [d, g]| {
            let a = x.mul(g)?.add(&u.mul(d)?)?.tanh()?;
            let b = v.scale(0.5)?.add(&a)?;
            Ok((b.clone(), [a, b]))
        },
    )?;
    let mut layer = SpikingLayer::rate(cell);
    layer.set_step_mode(StepMode::TimeLast);
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &layer)?;
        g.detach(y)
    })?;
    let model = gpu.accelerate_graph(&graph)?;
    let mut tape = model.spike_tape()?;
    tape.set_voltages(&[gpu.upload(&start)?])?;
    let mut u = start.select(0, 0)?;
    let mut v = start.select(0, 1)?;
    let mut history = vec![];
    for i in 0..4 {
        u = x.select(0, i)?.mul(&gain)?.add(&u.mul(&decay)?)?.tanh()?;
        v = v.scale(0.5)?.add(&u)?;
        history.push(Tensor::stack(&[u.clone(), v.clone()], 0)?);
    }
    let dv = signal(&[4, 2, 2], 4)?;
    let loss = Tensor::stack(&history, 0)?.mul(&dv)?.sum()?;
    let first = loss.gradients(&vars, None, true)?;
    let dw = signal(&[2], 2)?;
    let expected = first[2].mul(&dw)?.sum()?.gradients(&vars, None, false)?;
    let mut seeds = vec![];
    let mut traces = vec![];
    let chunks = [(0, 1), (1, 3)];
    for (i, n) in chunks {
        let input = gpu.upload(&x.narrow(0, i, n)?.transpose(0, 1)?)?;
        seeds.push(tape.forward(&input)?);
        traces.push([Some(gpu.upload(&dv.narrow(0, i, n)?)?)]);
    }
    let directions = GraphDirection {
        inputs: &[],
        parameters: &[Some(&gpu.upload(&dw)?)],
    };
    let g = tape.hessian_vector_product(
        &[&seeds[0], &seeds[1]],
        &[&traces[0], &traces[1]],
        &[],
        &directions,
        &[],
    )?;
    for ((i, n), p) in chunks.into_iter().zip(&g.inputs) {
        close(
            p.as_ref().unwrap(),
            &expected[0].narrow(0, i, n)?.transpose(0, 1)?,
        )?;
    }
    close(g.initial[0].as_ref().unwrap(), &expected[1])?;
    close(g.parameters[0].as_ref().unwrap(), &expected[2])
}
