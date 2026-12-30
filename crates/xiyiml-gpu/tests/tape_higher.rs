use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, Module, StepMode},
    random::Rng,
    snn::{
        SpikingLayer, Surrogate,
        layer::{Delay, MultiStep, NeuNorm, SynapseFilter},
        temporal::Psn,
    },
};
use xiyiml_gpu::{Gpu, GpuTensor, GraphDirection};

fn data(shape: &[usize], phase: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 13 + phase) % 43) as f32 / 51. - 0.45)
            .collect(),
        shape.to_vec(),
    )
}

#[track_caller]
fn close(v: &GpuTensor, y: &Tensor) -> Result<()> {
    assert_eq!(v.shape(), y.shape());
    for (i, (a, b)) in v.to_cpu()?.data().iter().zip(y.data()).enumerate() {
        assert!(
            (a - b).abs() < 2e-4 * (1. + b.abs()),
            "item {i}: {a} vs {b}"
        );
    }
    Ok(())
}

fn cpu(loss: &Tensor, vars: &[Tensor], dirs: &[Tensor]) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
    let first = loss.gradients(vars, None, true)?;
    let mut dot = Tensor::full(&[], 0., DType::F32)?;
    for (g, v) in first.iter().zip(dirs) {
        dot = dot.add(&g.mul(v)?.sum()?)?;
    }
    Ok((first, dot.gradients(vars, None, false)?))
}

fn upload(gpu: &Gpu, dirs: &[Tensor]) -> Result<Vec<GpuTensor>> {
    dirs.iter().map(|v| gpu.upload(v)).collect()
}

fn temporal<M: Module + 'static>(gpu: &Gpu, mut layer: M, mode: StepMode) -> Result<()> {
    layer.to_dtype(DType::F32)?;
    layer.set_step_mode(StepMode::TimeMajor);
    let x = data(&[6, 2, 3, 2, 2], 1)?;
    x.set_requires_grad(true)?;
    let y = layer.forward(&x)?.tanh()?;
    let dy = data(&y.shape(), 4)?;
    let vars = [vec![x.clone()], layer.parameters()].concat();
    let dirs = vars
        .iter()
        .enumerate()
        .map(|(i, v)| data(&v.shape(), i + 9))
        .collect::<Result<Vec<_>>>()?;
    let (first, second) = cpu(&y.mul(&dy)?.sum()?, &vars, &dirs)?;
    layer.set_step_mode(mode);
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &layer)?;
        g.tanh(y)
    })?;
    let model = gpu.accelerate_graph(&graph)?;
    let mut tape = model.spike_tape()?;
    let chunks = if mode == StepMode::Single {
        (0..6).map(|i| (i, 1)).collect::<Vec<_>>()
    } else {
        vec![(0, 1), (1, 3), (4, 2)]
    };
    let part = |t: &Tensor, i, n| {
        let a = t.narrow(0, i, n)?;
        match mode {
            StepMode::TimeMajor => Ok(a),
            StepMode::Single => a.select(0, 0),
            StepMode::BatchFirst => a.transpose(0, 1),
            StepMode::TimeLast => a.movedim(&[0], &[-1]),
        }
    };
    let mut dx = vec![];
    let mut seeds = vec![];
    for &(i, n) in &chunks {
        close(
            &tape.forward(&gpu.upload(&part(&x, i, n)?)?)?,
            &part(&y, i, n)?,
        )?;
        dx.push(gpu.upload(&part(&dirs[0], i, n)?)?);
        seeds.push(gpu.upload(&part(&dy, i, n)?)?);
    }
    let seeds = seeds.iter().collect::<Vec<_>>();
    let dw = upload(gpu, &dirs[1..])?;
    let direction = GraphDirection {
        inputs: &dx.iter().map(Some).collect::<Vec<_>>(),
        parameters: &dw.iter().map(Some).collect::<Vec<_>>(),
    };
    let before = gpu.transfer_stats();
    let hv = tape.hessian_vector_product(&seeds, &[], &[], &direction, &[])?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    let grad = tape.backward(&seeds, &[])?;
    for (g, expected) in [(hv, second), (grad, first)] {
        for (j, &(i, n)) in chunks.iter().enumerate() {
            close(g.inputs[j].as_ref().unwrap(), &part(&expected[0], i, n)?)?;
        }
        assert_eq!(g.parameters.len(), expected.len() - 1);
        for (p, w) in g.parameters.iter().zip(&expected[1..]) {
            close(p.as_ref().unwrap(), w)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn mixed_causal_hessians_match_cpu_autograd() -> Result<()> {
    let gpu = Gpu::new()?;
    for mode in [
        StepMode::TimeLast,
        StepMode::BatchFirst,
        StepMode::TimeMajor,
        StepMode::Single,
    ] {
        temporal(&gpu, Delay::new(3), mode)?;
        temporal(&gpu, SynapseFilter::learnable(2.5, DType::F32)?, mode)?;
        temporal(
            &gpu,
            NeuNorm::new(3, 2, 2, 0.7, true, &mut Rng::new(3))?,
            mode,
        )?;
        temporal(&gpu, Psn::sliding(4, Surrogate::ATan { alpha: 2. })?, mode)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn whole_graph_psn_rate_keeps_its_bias_and_readout_curvature() -> Result<()> {
    let gpu = Gpu::new()?;
    let rule = Surrogate::Sigmoid { alpha: 3. };
    for cell in [
        Psn::new(4, rule, &mut Rng::new(73))?,
        Psn::sliding(3, rule)?,
    ] {
        let mut layer = SpikingLayer::rate(cell);
        layer.set_step_mode(StepMode::BatchFirst);
        layer.to_dtype(DType::F32)?;
        let x = data(&[2, 4, 3], 2)?;
        x.set_requires_grad(true)?;
        let y = layer.forward(&x)?;
        let seed = data(&y.shape(), 6)?;
        let vars = [vec![x.clone()], layer.parameters()].concat();
        let dirs = vars
            .iter()
            .enumerate()
            .map(|(i, v)| data(&v.shape(), i + 10))
            .collect::<Result<Vec<_>>>()?;
        let (_, expected) = cpu(&y.mul(&seed)?.sum()?, &vars, &dirs)?;
        let model = gpu.accelerate(&layer)?;
        let vectors = upload(&gpu, &dirs)?;
        let d = vectors.iter().map(Some).collect::<Vec<_>>();
        let direction = GraphDirection {
            inputs: &d[..1],
            parameters: &d[1..],
        };
        let hv = model.hessian_vector_product(
            &[&gpu.upload(&x)?],
            &direction,
            &[&gpu.upload(&seed)?],
        )?;
        close(&hv.outputs[0], &y)?;
        for (v, w) in hv.inputs.iter().chain(&hv.parameters).zip(expected) {
            close(v.as_ref().unwrap(), &w)?;
        }
    }
    Ok(())
}

fn retained<M: Module + 'static>(gpu: &Gpu, random: M, shape: &[usize]) -> Result<()> {
    random.to_dtype(DType::F32)?;
    let mut filter = SynapseFilter::new(2.)?;
    filter.set_step_mode(StepMode::TimeMajor);
    let graph = ForwardGraph::build(|g, x| {
        let x = g.apply(x, &random)?;
        let x = g.apply(x, &filter)?;
        g.tanh(x)
    })?;
    let model = gpu.accelerate_graph(&graph)?;
    let x = [data(shape, 3)?, data(shape, 8)?];
    let mut vals = Vec::new();
    for z in &x {
        z.set_requires_grad(true)?;
        vals.push(random.forward(z)?);
    }
    let expected_rng = random.rng_states();
    let expected_buffers = random
        .named_buffers()
        .into_iter()
        .map(|(_, v)| v.data())
        .collect::<Vec<_>>();
    let y = filter.forward(&Tensor::concat(&vals, 0)?)?.tanh()?;
    let dy = data(&y.shape(), 5)?;
    let vars = [x.to_vec(), random.parameters()].concat();
    let dirs = vars
        .iter()
        .enumerate()
        .map(|(i, v)| data(&v.shape(), i + 11))
        .collect::<Result<Vec<_>>>()?;
    let (first, second) = cpu(&y.mul(&dy)?.sum()?, &vars, &dirs)?;
    let mut tape = model.spike_tape()?;
    let mut seeds = Vec::new();
    for (j, z) in x.iter().enumerate() {
        let output = tape.forward(&gpu.upload(z)?)?;
        close(&output, &y.narrow(0, j * shape[0], shape[0])?)?;
        seeds.push(gpu.upload(&dy.narrow(0, j * shape[0], shape[0])?)?);
    }
    let seeds = seeds.iter().collect::<Vec<_>>();
    let vectors = upload(gpu, &dirs)?;
    let d = vectors.iter().map(Some).collect::<Vec<_>>();
    let direction = GraphDirection {
        inputs: &d[..2],
        parameters: &d[2..],
    };
    assert!(
        tape.hessian_vector_product(
            &[&vectors[0].narrow(0, 0, 1)?, seeds[1]],
            &[],
            &[],
            &direction,
            &[]
        )
        .is_err()
    );
    for _ in 0..2 {
        let hv = tape.hessian_vector_product(&seeds, &[], &[], &direction, &[])?;
        for (p, w) in hv.inputs.iter().chain(&hv.parameters).zip(&second) {
            close(p.as_ref().unwrap(), w)?;
        }
    }
    let grad = tape.backward(&seeds, &[])?;
    for (p, w) in grad.inputs.iter().chain(&grad.parameters).zip(&first) {
        close(p.as_ref().unwrap(), w)?;
    }
    model.sync_to_cpu()?;
    assert_eq!(random.rng_states(), expected_rng);
    for ((_, v), want) in random.named_buffers().iter().zip(&expected_buffers) {
        for (a, b) in v.data().iter().zip(want) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn recorded_random_draws_and_statistics_survive_repeated_hvps() -> Result<()> {
    let gpu = Gpu::new()?;
    let shape = &[3, 2, 5, 6];
    retained(&gpu, nn::Dropout::new(0.3, 52)?, shape)?;
    retained(&gpu, nn::AlphaDropout::new(0.2, 9)?, shape)?;
    retained(&gpu, nn::RRelu::new(0.1, 0.4, 51)?, shape)?;
    retained(
        &gpu,
        nn::FractionalMaxPool2d::new([2, 2], nn::FractionalPoolOutput::Size([3, 4]), 16)?,
        shape,
    )?;
    retained(&gpu, nn::BatchNorm1d::new(2, 1e-5, 0.1)?, &[3, 2, 4])?;
    retained(
        &gpu,
        MultiStep::new(nn::BatchNorm2d::new(2, 1e-5, 0.1)?),
        &[2, 3, 2, 2, 2],
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn delayed_filter_hvp_includes_nonzero_initial_and_trajectory_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut delay = Delay::new(2);
    let mut filter = SynapseFilter::new(2.)?;
    delay.set_step_mode(StepMode::TimeMajor);
    filter.set_step_mode(StepMode::TimeMajor);
    let vars = [data(&[4, 2], 3)?, data(&[2, 2], 5)?, data(&[2], 7)?];
    for v in &vars {
        v.set_requires_grad(true)?;
    }
    let [x, queue, start] = &vars;
    let (delayed, _) = delay.multi_step_with_state(x, Some(queue))?;
    let (y, end) = filter.multi_step_with_state(&delayed, Some(start))?;
    let dv = data(&[4, 2], 12)?;
    let terminal = data(&[2], 10)?;
    let loss = y.mul(&dv)?.sum()?.add(&end.mul(&terminal)?.sum()?)?;
    let dirs = [data(&[4, 2], 18)?, data(&[2, 2], 13)?, data(&[2], 14)?];
    let (first, second) = cpu(&loss, &vars, &dirs)?;
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &delay)?;
        let y = g.apply(y, &filter)?;
        g.detach(y)
    })?;
    let model = gpu.accelerate_graph(&graph)?;
    let mut tape = model.spike_tape()?;
    tape.set_voltages(&upload(&gpu, &vars[1..])?)?;
    let chunks = [(0, 1), (1, 3)];
    let mut outputs = vec![];
    let mut dx = vec![];
    let mut history = vec![];
    for (i, n) in chunks {
        outputs.push(tape.forward(&gpu.upload(&x.narrow(0, i, n)?)?)?);
        dx.push(gpu.upload(&dirs[0].narrow(0, i, n)?)?);
        history.push([None, Some(gpu.upload(&dv.narrow(0, i, n)?)?)]);
    }
    let direction = GraphDirection {
        inputs: &[Some(&dx[0]), Some(&dx[1])],
        parameters: &[],
    };
    let seeds = outputs.iter().collect::<Vec<_>>();
    let traces = history.iter().map(|v| v.as_slice()).collect::<Vec<_>>();
    let end = [None, Some(gpu.upload(&terminal)?)];
    let init = upload(&gpu, &dirs[1..])?;
    let hv = tape.hessian_vector_product(
        &seeds,
        &traces,
        &end,
        &direction,
        &[Some(&init[0]), Some(&init[1])],
    )?;
    let grad = tape.backward_traced(&seeds, &traces, &end)?;
    for (actual, expected) in [(hv, second), (grad, first)] {
        for ((i, n), p) in chunks.into_iter().zip(actual.inputs) {
            close(p.as_ref().unwrap(), &expected[0].narrow(0, i, n)?)?;
        }
        for (p, w) in actual.initial.iter().zip(&expected[1..]) {
            close(p.as_ref().unwrap(), w)?;
        }
    }
    Ok(())
}
