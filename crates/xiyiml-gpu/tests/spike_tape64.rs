use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer, flex::FlexSn},
};
use xiyiml_gpu::{Device, Gpu, GpuTensor64, SpikeDirection64};

fn sample(shape: &[usize], phase: usize) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 7 + phase) % 19) as f64 * 0.0625 - 0.375 + 3e-10)
            .collect(),
        shape.to_vec(),
    )
}
#[track_caller]
fn close(x: &GpuTensor64, y: &Tensor) -> Result<()> {
    assert_eq!(x.shape(), y.shape());
    for (a, b) in x.to_cpu()?.data().into_iter().zip(y.data()) {
        assert!((a - b).abs() <= 2e-11 * (1. + b.abs()), "{a} vs {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn f64_plif_joint_state_losses_reuse_tape_and_update() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = Neuron::parametric_lif(
        2.312345678912,
        false,
        NeuronConfig {
            threshold: 0.812345678902,
            reset: Reset::Hard(0.125000000044),
            ..Default::default()
        },
        DType::F64,
    )?;
    let x = sample(&[5, 2], 4)?;
    let start = sample(&[2], 2)?;
    let w = cell.w().unwrap().clone();
    let vars = [x.clone(), start.clone(), w.clone()];
    for v in &vars {
        v.set_requires_grad(true)?;
    }
    let (out, v) = cell.multi_step_trace(&x, Some(&start))?;
    let dy = sample(&[5, 2], 1)?;
    let dv = sample(&[5, 2], 8)?;
    let end = sample(&[2], 10)?;
    let loss = out
        .mul(&dy)?
        .sum()?
        .add(&v.mul(&dv)?.sum()?)?
        .add(&v.select(0, 4)?.mul(&end)?.sum()?)?;
    let first = loss.gradients(&vars, None, true)?;
    let dx = sample(&[5, 2], 11)?;
    let d0 = sample(&[2], 13)?;
    let dw = Tensor::full(&[], 0.375000000017, DType::F64)?;
    let dot = first[0]
        .mul(&dx)?
        .sum()?
        .add(&first[1].mul(&d0)?.sum()?)?
        .add(&first[2].mul(&dw)?)?;
    let second = dot.gradients(&vars, None, false)?;
    let mut layer = SpikingLayer::sequence(cell);
    layer.set_step_mode(StepMode::TimeMajor);
    let mut model = Device::Gpu(&gpu).bind_f64(&layer)?;
    let mut tape = model.spike_tape_f64()?;
    tape.set_voltage(&gpu.upload_f64(&start)?)?;
    let chunks = [(0, 2), (2, 3)];
    let mut dirs = vec![];
    let mut seeds = vec![];
    let mut traces = vec![];
    for (i, n) in chunks {
        let (mut y, state) = tape.forward_traced(&gpu.upload_f64(&x.narrow(0, i, n)?)?)?;
        close(&y, &out.narrow(0, i, n)?)?;
        close(&state, &v.narrow(0, i, n)?)?;
        // A terminal spike output can be overwritten before both the HVP
        // and the VJP. Neither may use its values as saved activations.
        y.copy_(&gpu.upload_f64(&Tensor::full(&[n, 2], 7., DType::F64)?)?)?;
        dirs.push(gpu.upload_f64(&dx.narrow(0, i, n)?)?);
        seeds.push(gpu.upload_f64(&dy.narrow(0, i, n)?)?);
        traces.push(Some(gpu.upload_f64(&dv.narrow(0, i, n)?)?));
    }
    let terminal = gpu.upload_f64(&end)?;
    let seeds = seeds.iter().collect::<Vec<_>>();
    let d = SpikeDirection64 {
        inputs: &[Some(&dirs[0]), Some(&dirs[1])],
        parameters: &[Some(&gpu.upload_f64(&dw)?)],
        initial: Some(&gpu.upload_f64(&d0)?),
    };
    assert!(tape.backward_traced(&seeds, &traces[..1], None).is_err());
    assert!(
        tape.hessian_vector_product(&seeds, &traces, Some(&dirs[0]), &d)
            .is_err()
    );
    let before = gpu.transfer_stats();
    let h = tape.hessian_vector_product(&seeds, &traces, Some(&terminal), &d)?;
    assert_eq!(tape.len(), 2);
    let g = tape.backward_traced(&seeds, &traces, Some(&terminal))?;
    let cost = gpu.transfer_stats().since(before);
    assert_eq!((cost.downloaded_bytes, cost.waits), (0, 0));
    assert!(tape.is_empty());
    for (result, want) in [(&g, &first), (&h, &second)] {
        for (p, (i, n)) in result.inputs.iter().zip(chunks) {
            close(p, &want[0].narrow(0, i, n)?)?;
        }
        close(&result.initial, &want[1])?;
        close(result.parameters[0].as_ref().unwrap(), &want[2])?;
        close(&result.voltage, &v.select(0, 4)?)?;
    }
    tape.reset();
    assert!(tape.voltage().is_none());
    let lr = 0.012345678976;
    let expected = w.item()? - lr * first[2].item()?;
    model.apply_gradients_f64(&g.parameters, lr)?;
    model.sync_to_cpu()?;
    assert!((w.item()? - expected).abs() < 1e-12);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn two_state_last_time_history_only_and_adam() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = sample(&[4, 2], 1)?;
    let start = sample(&[2, 2], 7)?;
    let gain = Tensor::new(vec![0.5, 0.75 + 1e-11], [2])?;
    let vars = [x.clone(), start.clone(), gain.clone()];
    for var in &vars {
        var.set_requires_grad(true)?;
    }
    let cell = FlexSn::portable([0., 0.], [("gain", gain.clone())], |x, [u, v], [g]| {
        let a = (x * g + u * 0.25).tanh();
        let b = v * 0.5 + a;
        (b, [a, b])
    })?;
    let mut layer = SpikingLayer::rate(cell);
    layer.set_step_mode(StepMode::TimeLast);
    let mut model = Device::Gpu(&gpu).bind_f64(&layer)?;
    let mut adam = model.adam(Default::default())?;
    let mut tape = adam.spike_tape_f64()?;
    tape.set_voltage(&gpu.upload_f64(&start)?)?;
    let mut u = start.select(0, 0)?;
    let mut v = start.select(0, 1)?;
    let mut history = vec![];
    for i in 0..4 {
        u = x.select(0, i)?.mul(&gain)?.add(&u.scale(0.25)?)?.tanh()?;
        v = v.scale(0.5)?.add(&u)?;
        history.push(Tensor::stack(&[u.clone(), v.clone()], 0)?);
    }
    let dv = sample(&[4, 2, 2], 4)?;
    let loss = Tensor::stack(&history, 0)?.mul(&dv)?.sum()?;
    let first = loss.gradients(&vars, None, true)?;
    let dw = sample(&[2], 2)?;
    let second = first[2].mul(&dw)?.sum()?.gradients(&vars, None, false)?;
    let mut traces = vec![];
    let chunks = [(0, 1), (1, 3)];
    for (i, n) in chunks {
        let input = gpu.upload_f64(&x.narrow(0, i, n)?.transpose(0, 1)?)?;
        let _ = tape.forward(&input)?;
        traces.push(Some(gpu.upload_f64(&dv.narrow(0, i, n)?)?));
    }
    let zero = gpu.upload_f64(&Tensor::full(&[2], 0., DType::F64)?)?;
    let seeds = [&zero, &zero];
    let d = SpikeDirection64 {
        parameters: &[Some(&gpu.upload_f64(&dw)?)],
        ..Default::default()
    };
    let h = tape.hessian_vector_product(&seeds, &traces, None, &d)?;
    let g = tape.backward_traced(&seeds, &traces, None)?;
    for (res, want) in [(&g, &first), (&h, &second)] {
        for (p, (i, n)) in res.inputs.iter().zip(chunks) {
            close(p, &want[0].narrow(0, i, n)?.transpose(0, 1)?)?;
        }
        close(&res.initial, &want[1])?;
        close(res.parameters[0].as_ref().unwrap(), &want[2])?;
    }
    assert!(
        adam.apply_gradients_f64(&[Some(gpu.upload_f64(&Tensor::full(
            &[2],
            f64::NAN,
            DType::F64
        )?)?)])
        .is_err()
    );
    assert_eq!(adam.steps(), 0);
    adam.apply_gradients_f64(&g.parameters)?;
    assert_eq!(adam.steps(), 1);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn shared_spike_graph_stream_matches_unrolled_cpu_with_two_ports() -> Result<()> {
    use xiyiml::nn::ForwardGraph;
    use xiyiml_gpu::SpikeGraphDirection64;
    let gpu = Gpu::new()?;
    let x = sample(&[5, 2], 1)?;
    let z = sample(&[5, 2], 5)?;
    let u0 = sample(&[1, 2], 3)?;
    let v0 = sample(&[1, 2], 6)?;
    let w = sample(&[2], 10)?;
    let vars = [x.clone(), z.clone(), u0.clone(), v0.clone(), w.clone()];
    for v in &vars {
        v.set_requires_grad(true)?;
    }
    let cell = FlexSn::portable([0.], [("gain", w.clone())], |x, [v], [g]| {
        let y = (x * g + v * 0.25).tanh();
        (y, [y])
    })?;
    let mut spike = SpikingLayer::sequence(cell);
    spike.set_step_mode(StepMode::TimeMajor);
    let net = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply(x[0], &spike)?;
        let a2 = g.tanh(a)?;
        let h = g.add(a2, x[1])?;
        let b = g.apply(h, &spike)?;
        Ok(vec![g.mul(a, b)?, g.tanh(b)?])
    })?;
    let dy = sample(&[5, 2], 7)?;
    let dy2 = sample(&[5, 2], 9)?;
    let du = sample(&[5, 2], 11)?;
    let dv = sample(&[5, 2], 14)?;
    let eu = sample(&[1, 2], 7)?;
    let ev = sample(&[1, 2], 8)?;
    let mut u = u0.select(0, 0)?;
    let mut v = v0.select(0, 0)?;
    let (mut us, mut vs) = (vec![], vec![]);
    for t in 0..5 {
        u = x.select(0, t)?.mul(&w)?.add(&u.scale(0.25)?)?.tanh()?;
        v = u
            .tanh()?
            .add(&z.select(0, t)?)?
            .mul(&w)?
            .add(&v.scale(0.25)?)?
            .tanh()?;
        us.push(u.clone());
        vs.push(v.clone());
    }
    let a = Tensor::stack(&us, 0)?;
    let b = Tensor::stack(&vs, 0)?;
    let y = a.mul(&b)?;
    let y2 = b.tanh()?;
    let loss = y
        .mul(&dy)?
        .sum()?
        .add(&y2.mul(&dy2)?.sum()?)?
        .add(&a.mul(&du)?.sum()?)?
        .add(&b.mul(&dv)?.sum()?)?
        .add(&u.mul(&eu.select(0, 0)?)?.sum()?)?
        .add(&v.mul(&ev.select(0, 0)?)?.sum()?)?;
    let first = loss.gradients(&vars, None, true)?;
    let dirs = vars
        .iter()
        .enumerate()
        .map(|(i, t)| sample(&t.shape(), i + 11))
        .collect::<Result<Vec<_>>>()?;
    let mut dot = first[0].mul(&dirs[0])?.sum()?;
    for (g, d) in first[1..].iter().zip(&dirs[1..]) {
        dot = dot.add(&g.mul(d)?.sum()?)?;
    }
    let second = dot.gradients(&vars, None, false)?;

    let mut model = Device::Gpu(&gpu).bind_graph_f64(&net)?;
    assert!(model.spike_tape_f64().is_err());
    let mut adam = model.adam(Default::default())?;
    let mut tape = adam.spike_graph_tape_f64()?;
    assert_eq!(tape.sites(), [0, 3]);
    tape.set_voltages(&[gpu.upload_f64(&u0)?, gpu.upload_f64(&v0)?])?;
    let (mut seeds, mut traces, mut inputs) = (vec![], vec![], vec![]);
    let chunks = [(0, 2), (2, 3)];
    for (i, n) in chunks {
        let dev = |t: &Tensor| gpu.upload_f64(&t.narrow(0, i, n)?);
        let (out, trace) = tape.forward_many_traced(&[dev(&x)?, dev(&z)?])?;
        for (o, r) in out.iter().chain(&trace).zip([&y, &y2, &a, &b]) {
            close(o, &r.narrow(0, i, n)?.reshape(o.shape())?)?;
        }
        seeds.extend([dev(&dy)?, dev(&dy2)?]);
        traces.extend([
            Some(gpu.upload_f64(&du.narrow(0, i, n)?.reshape(&[n, 1, 2])?)?),
            Some(gpu.upload_f64(&dv.narrow(0, i, n)?.reshape(&[n, 1, 2])?)?),
        ]);
        inputs.extend([dev(&dirs[0])?, dev(&dirs[1])?]);
    }
    let out = seeds.iter().collect::<Vec<_>>();
    let inputs = inputs.iter().map(Some).collect::<Vec<_>>();
    let terminal = [Some(&gpu.upload_f64(&eu)?), Some(&gpu.upload_f64(&ev)?)];
    let d = SpikeGraphDirection64 {
        inputs: &inputs,
        parameters: &[Some(&gpu.upload_f64(&dirs[4])?)],
        initial: &[
            Some(&gpu.upload_f64(&dirs[2])?),
            Some(&gpu.upload_f64(&dirs[3])?),
        ],
    };
    assert!(tape.backward_traced(&out, &traces[..3], &terminal).is_err());
    let mut bad = traces.clone();
    bad[0] = Some(seeds[0].clone());
    assert!(tape.backward_traced(&out, &bad, &terminal).is_err());
    assert_eq!(tape.len(), 2);
    let before = gpu.transfer_stats();
    let h = tape.hessian_vector_product(&out, &traces, &terminal, &d)?;
    let g = tape.backward_traced(&out, &traces, &terminal)?;
    let cost = gpu.transfer_stats().since(before);
    assert_eq!((cost.downloaded_bytes, cost.waits), (0, 0));
    for (result, want) in [(&g, &first), (&h, &second)] {
        for (p, (i, n)) in result.inputs.as_chunks::<2>().0.iter().zip(chunks) {
            close(&p[0], &want[0].narrow(0, i, n)?)?;
            close(&p[1], &want[1].narrow(0, i, n)?)?;
        }
        close(&result.initial[0], &want[2])?;
        close(&result.initial[1], &want[3])?;
        assert_eq!(result.parameters.len(), 1);
        close(result.parameters[0].as_ref().unwrap(), &want[4])?;
    }
    assert!(tape.is_empty());
    close(&tape.voltages()[1], &v.reshape(&[1, 2])?)?;
    adam.apply_gradients_f64(&g.parameters)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn one_site_in_a_composition_replays_the_original_dropout_draws() -> Result<()> {
    use xiyiml::{
        nn::{Dropout, Linear, Sequential},
        random::Rng,
    };
    let gpu = Gpu::new()?;
    let cell = Neuron::parametric_lif(2.312345678912, false, Default::default(), DType::F64)?;
    let mut layer = SpikingLayer::sequence(cell);
    layer.set_step_mode(StepMode::TimeMajor);
    let mut rng = Rng::new(77);
    let net = Sequential::new()
        .add(Linear::new(3, 4, true, &mut rng)?)
        .add(Dropout::new(0.25, 912)?)
        .add(layer)
        .add(Linear::new(4, 2, true, &mut rng)?);
    net.to_dtype(DType::F64)?;
    let mut runner = Device::Gpu(&gpu).bind_f64(&net)?;
    let mut tape = runner.spike_tape_f64()?;
    let x = gpu.upload_f64(&sample(&[2, 3, 3], 7)?)?;
    let y = tape.forward(&x)?;
    let z = tape.forward(&x)?;
    let seeds = [
        &gpu.upload_f64(&sample(y.shape(), 2)?)?,
        &gpu.upload_f64(&sample(z.shape(), 4)?)?,
    ];
    let d = SpikeDirection64 {
        inputs: &[Some(&x), None],
        ..Default::default()
    };
    let a = tape.hessian_vector_product(&seeds, &[], None, &d)?;
    let b = tape.hessian_vector_product(&seeds, &[], None, &d)?;
    let g = tape.backward(&seeds, None)?;
    assert_eq!(g.initial.shape(), [3, 4]);
    assert_eq!(g.parameters.len(), 5);
    for (x, y) in a.inputs.iter().zip(&b.inputs) {
        close(x, &y.to_cpu()?)?;
    }
    let mut nonzero = false;
    for (x, y) in a.parameters.iter().zip(&b.parameters) {
        if let Some(y) = y {
            let y = y.to_cpu()?;
            close(x.as_ref().unwrap(), &y)?;
            nonzero |= y.data().iter().any(|v| v.abs() > 1e-12);
        } else {
            assert!(x.is_none());
        }
    }
    assert!(nonzero);
    runner.apply_gradients_f64(&g.parameters, 0.002)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn recycling_shared_inputs_outputs_and_one_frame_traces_preserves_history() -> Result<()> {
    use xiyiml::nn::ForwardGraph;
    use xiyiml_gpu::InplaceMode;
    let gpu = Gpu::new()?.with_inplace_mode(InplaceMode::Shared);
    let mut spike = SpikingLayer::sequence(Neuron::parametric_lif(
        2.25,
        false,
        Default::default(),
        DType::F64,
    )?);
    spike.set_step_mode(StepMode::TimeMajor);
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &spike)?;
        g.tanh(y)
    })?;
    let model = Device::Gpu(&gpu).bind_graph_f64(&graph)?;
    let run = |overwrite: bool| -> Result<_> {
        let mut t = model.spike_tape_f64()?;
        let mut v = gpu.upload_f64(&sample(&[2], 4)?)?;
        let mut x = gpu.upload_f64(&sample(&[1, 2], 5)?)?;
        let other = gpu.upload_f64(&Tensor::full(&[1, 2], 7.5, DType::F64)?)?;
        t.set_voltage(&v)?;
        if overwrite {
            v.fill_(3.)?;
        }
        let (mut y, mut history) = t.forward_traced(&x)?;
        if overwrite {
            x.copy_(&other)?;
            y.fill_(5.)?;
            history.copy_(&other)?;
        }
        let mut prior = t.voltage().unwrap().clone();
        let _ = t.forward(&other)?;
        if overwrite {
            prior.fill_(-2.)?;
        }
        let seed = gpu.upload_f64(&sample(&[1, 2], 1)?)?;
        let gradient = t.backward(&[&seed, &seed], None)?;
        Ok(gradient)
    };
    let a = run(false)?;
    let b = run(true)?;
    for (x, y) in a.inputs.iter().zip(&b.inputs) {
        close(x, &y.to_cpu()?)?;
    }
    close(&a.initial, &b.initial.to_cpu()?)?;
    close(&a.voltage, &b.voltage.to_cpu()?)?;
    close(
        a.parameters[0].as_ref().unwrap(),
        &b.parameters[0].as_ref().unwrap().to_cpu()?,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn grouped_optimizer_waits_for_all_recorded_histories() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut spike = SpikingLayer::sequence(Neuron::parametric_lif(
        2.25,
        false,
        Default::default(),
        DType::F64,
    )?);
    spike.set_step_mode(StepMode::TimeMajor);
    let runner = Device::Gpu(&gpu).bind_f64(&spike)?;
    let mut opt = runner.optimizer_f64(xiyiml::optim::AdamConfig::default())?;
    let mut left = runner.spike_tape_f64()?;
    let mut right = runner.spike_graph_tape_f64()?;
    let x = gpu.upload_f64(&sample(&[3, 2], 4)?)?;
    let _ = left.forward(&x)?;
    let _ = right.forward(&x)?;
    let mut g = left.backward(&[&x], None)?;
    let state = left.voltage().unwrap().to_cpu()?;
    g.voltage.copy_(&gpu.upload_f64(&sample(&[2], 9)?)?)?;
    close(left.voltage().unwrap(), &state)?;
    assert!(opt.step_checked(&g.parameters).is_err());
    assert_eq!(opt.steps(), 0);
    right.detach();
    opt.step_checked(&g.parameters)?;
    assert_eq!(opt.steps(), 1);
    let _ = left.forward(&x)?;
    assert!(opt.step(&g.parameters).is_err());
    drop(left);
    opt.step(&g.parameters)?;
    assert_eq!(opt.steps(), 2);
    Ok(())
}
