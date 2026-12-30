use xiyiml::{
    DType, Result, Tensor,
    amp::StepOutcome,
    nn::{self, Module, StepMode},
    optim::AdamConfig,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor16};

fn data(shape: &[usize], phase: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 17 + phase) % 29) as f32 / 16. - 0.25)
            .collect(),
        shape.to_vec(),
    )
}
fn half(gpu: &Gpu, x: &Tensor) -> Result<GpuTensor16> {
    gpu.upload16(&x.to_dtype(DType::F16)?)
}
fn close(x: &GpuTensor16, y: &Tensor, tolerance: f64) -> Result<()> {
    assert_eq!(x.dtype(), DType::F16);
    assert_eq!(x.shape(), y.shape());
    for (i, (a, b)) in x.to_cpu()?.data().iter().zip(y.data()).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1. + b.abs()),
            "element {i}: {a} != {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn shared_plif_linear_matches_unsplit_graph_and_updates_once() -> Result<()> {
    let gpu = Gpu::new()?;
    let shared = SpikingLayer::sequence(Neuron::parametric_lif(
        2.,
        false,
        Default::default(),
        DType::F32,
    )?);
    let affine = nn::Linear::from_weights(
        Tensor::from_f32_slice(&[1., 0.25, -0.125, 0.5, 0.25, 0.75], &[2, 3])?,
        Some(Tensor::from_f32_slice(&[0.125, -0.125], &[2])?),
    )?;
    for p in affine.parameters() {
        p.set_requires_grad(true)?;
    }
    let graph = nn::ForwardGraph::build(|g, x| {
        let x = g.apply(x, &affine)?;
        let a = g.apply(x, &shared)?;
        let b = g.affine(a, 0.625, 0.25)?;
        let b = g.apply(b, &shared)?;
        g.add(a, b)
    })?;
    let mut model = gpu.accelerate_graph16(&graph, DType::F16)?;
    model.set_f16_accumulation(true)?;
    let x = data(&[2, 11, 3], 1)?;
    let seed = data(&[2, 11, 2], 4)?;
    let full = model.vjp(&[&half(&gpu, &x)?], &[&half(&gpu, &seed)?])?;
    let parts = [(0, 3), (3, 1), (4, 7)];
    let split = |x: &Tensor| {
        parts
            .iter()
            .map(|&(i, n)| half(&gpu, &x.narrow(1, i, n)?))
            .collect::<Result<Vec<_>>>()
    };
    let inputs = split(&x)?;
    let seeds = split(&seed)?;
    let mut tape = model.spike_tape()?;
    assert_eq!(tape.state_slots().len(), 2);
    let before = gpu.transfer_stats();
    let outputs = inputs
        .iter()
        .map(|x| tape.forward(x))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(tape.voltages().len(), 2);
    assert!(tape.widened_slots().is_empty());
    assert!(
        tape.backward(&[&seeds[1], &seeds[1], &seeds[2]], &[])
            .is_err()
    );
    assert!(tape.set_voltages(&[]).is_err());
    assert_eq!(tape.len(), 3);
    let grads = tape.backward(&seeds.iter().collect::<Vec<_>>(), &[])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.waits, stats.submissions),
        (0, 0, 4)
    );
    assert!(tape.is_empty());
    assert!(grads.initial.iter().all(Option::is_some));
    drop(tape);
    let y = full.outputs[0].to_cpu()?;
    let dx = full.inputs[0].as_ref().unwrap().to_cpu()?;
    for (j, (i, n)) in parts.into_iter().enumerate() {
        close(&outputs[j], &y.narrow(1, i, n)?, 0.)?;
        close(grads.inputs[j].as_ref().unwrap(), &dx.narrow(1, i, n)?, 0.)?;
    }
    assert_eq!(grads.parameters.len(), 3);
    for (a, b) in grads.parameters.iter().zip(full.parameters) {
        close(a.as_ref().unwrap(), &b.unwrap().to_cpu()?, 0.006)?;
    }
    let old = model.parameters()[0].clone();
    assert!(model.apply_gradients(&grads.parameters[1..], 0.01).is_err());
    assert_eq!(
        model.apply_gradients(&grads.parameters, 0.03125)?,
        StepOutcome::Applied
    );
    let expected = old.sub(&grads.parameters[0].as_ref().unwrap().scale(0.03125)?)?;
    close(&model.parameters()[0], &expected.to_cpu()?, 0.001)?;
    let mut adam = model.adam(AdamConfig::default())?;
    let mut bad = grads.parameters.clone();
    bad[0] = Some(bad[0].as_ref().unwrap().scale(1e9)?);
    assert_eq!(adam.apply_gradients(&bad)?, StepOutcome::SkippedNonFinite);
    assert_eq!(adam.steps(), 0);
    assert_eq!(
        adam.apply_gradients(&grads.parameters)?,
        StepOutcome::Applied
    );
    assert_eq!(adam.steps(), 1);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_rate_and_single_call_boundaries_match_whole_scan() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = data(&[4, 1, 5], 7)?;
    let seed = data(&[1, 5], 9)?;
    let v = half(&gpu, &data(&[1, 5], 11)?)?;
    let dv = half(&gpu, &data(&[1, 5], 13)?)?;
    let raw = GpuNeuron::parametric_lif(&gpu, 2., true, Default::default())?.native_f16()?;
    let full_seed = Tensor::from_f32_values(
        seed.data()
            .into_iter()
            .map(|v| v as f32)
            .collect::<Vec<_>>()
            .repeat(4),
        vec![4, 1, 5],
    )?;
    let reference = raw.spikes_vjp(
        &half(&gpu, &x)?,
        Some(&v),
        &half(&gpu, &full_seed)?,
        Some(&dv),
    )?;
    for mode in [
        StepMode::Single,
        StepMode::TimeMajor,
        StepMode::TimeLast,
        StepMode::BatchFirst,
    ] {
        let cell = Neuron::parametric_lif(2., true, Default::default(), DType::F32)?;
        let mut layer = if mode == StepMode::Single {
            SpikingLayer::sequence(cell)
        } else {
            SpikingLayer::rate(cell)
        };
        layer.set_step_mode(mode);
        let model = gpu.accelerate16(&layer, DType::F16)?;
        let mut tape = model.spike_tape()?;
        tape.set_voltages(std::slice::from_ref(&v))?;
        let steps = if mode == StepMode::Single { 1 } else { 2 };
        let mut xs = Vec::new();
        let dy = half(&gpu, &seed)?.scale(steps as f32)?;
        for i in (0..4).step_by(steps) {
            let part = x.narrow(0, i, steps)?;
            let part = match mode {
                StepMode::Single => part.reshape(&[1, 5])?,
                StepMode::TimeMajor => part,
                StepMode::BatchFirst => part.reshape(&[1, steps, 5])?,
                StepMode::TimeLast => part.transpose(0, 2)?.reshape(&[1, 5, steps])?,
            };
            let input = half(&gpu, &part)?;
            let y = tape.forward(&input)?;
            assert_eq!(y.shape(), &[1, 5]);
            xs.push(input);
        }
        let seeds = vec![&dy; xs.len()];
        assert!(
            tape.backward(&seeds, &[Some(xs[0].reshape(&[xs[0].numel()])?)])
                .is_err()
        );
        let grads = tape.backward(&seeds, &[Some(dv.clone())])?;
        close(&grads.voltages[0], &reference.voltage.to_cpu()?, 0.)?;
        close(
            grads.initial[0].as_ref().unwrap(),
            &reference.grad_initial.to_cpu()?,
            0.,
        )?;
        close(
            grads.parameters[0].as_ref().unwrap(),
            &reference.grad_w.as_ref().unwrap().to_cpu()?,
            0.004,
        )?;
        let dx = reference.grad_input.to_cpu()?.to_dtype(DType::F32)?;
        for (i, g) in grads.inputs.iter().enumerate() {
            let part = dx.narrow(0, i * steps, steps)?;
            let part = if mode == StepMode::TimeLast {
                part.transpose(0, 2)?
            } else {
                part
            };
            close(g.as_ref().unwrap(), &part.reshape(xs[i].shape())?, 0.)?;
        }
        let mut stream = model.spike_stream()?;
        stream.set_voltages(&grads.voltages)?;
        let y = stream.forward(&xs[0])?;
        tape.forward(&xs[0])?;
        tape.detach();
        assert!(tape.is_empty());
        close(&tape.voltages()[0], &stream.voltages()[0].to_cpu()?, 0.)?;
        stream.reset();
        tape.reset();
        close(
            &tape.forward(&xs[0])?,
            &stream.forward(&xs[0])?.to_cpu()?,
            0.,
        )?;
        assert_eq!(y.shape(), dy.shape());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn terminal_adjoint_crosses_detached_output_but_not_detached_input() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::sequence(Neuron::lif(2., false, Default::default())?);
    layer.set_step_mode(StepMode::TimeMajor);
    let graph = nn::ForwardGraph::build(|g, x| {
        let x = g.detach(x)?;
        let y = g.apply(x, &layer)?;
        g.detach(y)
    })?;
    let model = gpu.accelerate_graph16(&graph, DType::F16)?;
    let x = half(&gpu, &data(&[3, 1, 5], 2)?)?;
    let zero = x.scale(0.)?;
    let end = half(&gpu, &data(&[1, 5], 3)?)?;
    let expected = GpuNeuron::lif(&gpu, 2., false, Default::default())?
        .native_f16()?
        .spikes_vjp(&x, None, &zero, Some(&end))?;
    let mut tape = model.spike_tape()?;
    tape.forward(&x)?;
    let grads = tape.backward(&[&x], &[Some(end)])?;
    assert!(grads.inputs[0].is_none());
    close(
        grads.initial[0].as_ref().unwrap(),
        &expected.grad_initial.to_cpu()?,
        0.,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn mixed_graph_reports_only_widened_operand_slots() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = SpikingLayer::sequence(Neuron::integrate_and_fire(Default::default())?);
    let norm = nn::LocalResponseNorm::new(3, 0.25, 0.75, 1.)?;
    let shuffle = nn::ChannelShuffle::new(3)?;
    let bind = |mixed| {
        let graph = nn::ForwardGraph::build(|g, x| {
            let spikes = g.apply(x, &cell)?;
            let gated = g.glu(spikes, -1)?;
            let normalized = g.apply(gated, &norm)?;
            let shuffled = g.apply(normalized, &shuffle)?;
            if mixed {
                g.narrow(shuffled, 2, 1, 2)
            } else {
                Ok(shuffled)
            }
        })?;
        gpu.accelerate_graph16(&graph, DType::F16)
    };
    let model = bind(true)?;
    let x = half(&gpu, &data(&[1, 3, 6], 5)?)?;
    let bad = gpu.upload16(&data(&[1, 3], 7)?.to_dtype(DType::BF16)?)?;
    let mut tape = model.spike_tape()?;
    assert!(tape.set_voltages(&[bad]).is_err());
    let y = tape.forward(&x)?;
    assert_eq!(y.shape(), &[1, 3, 2]);
    assert_eq!(tape.widened_slots().len(), 1);
    assert_eq!(tape.widened_slots()[0], tape.state_slots()[0] + 4);
    let before = gpu.transfer_stats();
    let grads = tape.backward(&[&y], &[])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!((stats.downloaded_bytes, stats.waits), (0, 0));
    assert_eq!(grads.inputs[0].as_ref().unwrap().dtype(), DType::F16);
    let compact = bind(false)?;
    let mut native = compact.spike_tape()?;
    let y = native.forward(&x)?;
    assert!(native.widened_slots().is_empty());
    assert_eq!(
        native.backward(&[&y], &[])?.inputs[0]
            .as_ref()
            .unwrap()
            .shape(),
        x.shape()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compact_glu_mixed_axes_and_odd_words() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F16, DType::BF16] {
        for (shape, axis) in [([3, 6, 5], -2), ([3, 5, 6], 2), ([6, 3, 5], 0)] {
            let host = data(&shape, 4)?.to_dtype(dtype)?;
            let x = gpu.upload16(&host)?;
            let reference = gpu.upload(&host.to_dtype(DType::F32)?)?;
            let y = reference.glu(axis)?;
            let upstream = data(y.shape(), 16)?.to_dtype(dtype)?;
            let gradient =
                reference.glu_vjp(axis, &gpu.upload(&upstream.to_dtype(DType::F32)?)?)?;
            let dy = gpu.upload16(&upstream)?;
            let layer = nn::Glu { axis };
            let model = gpu.accelerate16(&layer, dtype)?;
            let before = gpu.transfer_stats();
            let out = model.forward(&x)?;
            let reverse = x.glu_vjp(axis, &dy)?;
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
            for (a, b) in [(out, y), (reverse, gradient)] {
                assert_eq!(a.dtype(), dtype);
                assert_eq!(a.shape(), b.shape());
                let rounded = b.to_cpu()?.to_dtype(dtype)?;
                for (u, v) in a.to_cpu()?.data().iter().zip(rounded.data()) {
                    let eps = if dtype == DType::F16 { 0.001 } else { 0.008 };
                    assert!((u - v).abs() <= eps * (1. + v.abs()));
                }
            }
            assert!(x.glu_vjp(axis, &x).is_err());
            assert!(dy.glu(axis).is_err());
        }
    }
    Ok(())
}
