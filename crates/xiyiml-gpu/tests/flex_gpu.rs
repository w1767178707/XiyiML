use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    snn::{
        SpikingLayer, Surrogate,
        flex::{FlexSn, PortableFlex},
    },
};
use xiyiml_gpu::{Accelerate, Gpu, GpuTensor};

#[test]
#[ignore = "requires Vulkan"]
fn rust_step_uses_device_selection_and_transcendental_derivatives() -> Result<()> {
    use xiyiml::snn::flex::FlexValue;
    fn step<V: FlexValue>(x: V, v: V, gain: V) -> (V, [V; 1]) {
        let r = x + v * 0.25 - 0.375;
        let h = (r.abs() + 1.25).ln().sqrt().atan();
        let next = r
            .where_positive(h + r.sin() / 4., r.cos() - 0.8)
            .clamp(-0.2, 0.7);
        let clipped = next.maximum(r).minimum(gain.softplus());
        let spike = (clipped - 0.4).spike_with(|z| (z * gain).atan() / 2. + 0.5);
        (spike + clipped, [next * gain])
    }
    let gain = Tensor::full(&[], 0.5, DType::F32)?;
    gain.set_requires_grad(true)?;
    let model = FlexSn::portable([0.125], [("gain", gain)], |x, [v], [gain]| step(x, v, gain))?;
    check(&Gpu::new()?, &model, &input(&[2, 9, 3])?)
}

fn close(g: &GpuTensor, expected: &[f64]) -> Result<()> {
    let values = g.to_cpu()?.data();
    assert_eq!(values.len(), expected.len());
    for (a, &b) in values.into_iter().zip(expected) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} != {b}");
    }
    Ok(())
}

fn adaptive() -> Result<PortableFlex> {
    let decay = Tensor::from_f32_values(vec![0.5, 0.625, 0.375], vec![3])?;
    let gain = Tensor::full(&[], 0.875, DType::F32)?;
    let threshold = Tensor::full(&[], 0.75, DType::F32)?;
    decay.set_requires_grad(true)?;
    gain.set_requires_grad(true)?;
    FlexSn::portable(
        [0.125, 0.],
        [("decay", decay), ("threshold", threshold), ("gain", gain)],
        |x, [v, a], [decay, threshold, gain]| {
            let drive = x * gain + v * decay;
            let spike = (drive - (threshold + a)).spike(Surrogate::Sigmoid { alpha: 4. });
            (spike, [drive - spike, a * 0.5 + spike * 0.25])
        },
    )
}

fn input(shape: &[usize]) -> Result<Tensor> {
    let x = Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i: usize| ((i * 5) % 13) as f32 * 0.0625)
            .collect(),
        shape.to_vec(),
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn check(gpu: &Gpu, layer: &(impl Module + 'static), x: &Tensor) -> Result<()> {
    let y = layer.forward(x)?;
    let seed = Tensor::from_f32_values(
        (0..y.numel())
            .map(|i| ((i * 7 % 11) as f32 - 3.) * 0.125)
            .collect(),
        y.shape(),
    )?;
    y.backward_with_grad(&seed.data())?;
    let mut model = layer.accelerate(gpu)?;
    assert!(layer.parameters().is_empty() || model.supports_training());
    assert!(model.cpu_layers().is_empty());
    let (gx, dy) = (gpu.upload(x)?, gpu.upload(&seed)?);
    let before = gpu.transfer_stats();
    let prediction = model.forward(&gx)?;
    let grads = model.vjp(&[&gx], &[&dy])?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    assert_eq!(prediction.shape(), y.shape());
    close(&prediction, &y.data())?;
    close(&grads.outputs[0], &y.data())?;
    close(grads.inputs[0].as_ref().unwrap(), &x.grad().unwrap())?;
    let params = layer.parameters();
    assert_eq!(grads.parameters.len(), params.len());
    for (g, p) in grads.parameters.iter().zip(&params) {
        close(g.as_ref().unwrap(), &p.grad().unwrap())?;
    }
    if !params.is_empty() {
        let old: Vec<_> = params.iter().map(Tensor::data).collect();
        model.step_gradients(&[&gx], &[&dy], 0.0625)?;
        model.sync_to_cpu()?;
        for (p, before) in params.iter().zip(old) {
            for ((value, prior), gradient) in
                p.data().into_iter().zip(before).zip(p.grad().unwrap())
            {
                assert!((value - prior + gradient * 0.0625).abs() < 1e-5);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn automatic_device_training_with_states_buffers_and_rate() -> Result<()> {
    let gpu = Gpu::new()?;
    check(&gpu, &adaptive()?, &input(&[2, 7, 3])?)?;
    let mut rate = SpikingLayer::rate(adaptive()?);
    rate.set_step_mode(StepMode::TimeMajor);
    check(&gpu, &rate, &input(&[9, 2, 3])?)?;
    let cell = adaptive()?;
    let bound = cell.accelerate(&gpu)?;
    for t in [1, 5, 17] {
        let x = input(&[2, t, 3])?;
        close(&bound.forward(&gpu.upload(&x)?)?, &cell.forward(&x)?.data())?;
    }
    assert!(bound.forward(&gpu.upload(&input(&[2, 4, 2])?)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn multiple_channels_last_time_and_stateless_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cell = FlexSn::portable_core([0.125], [], |[x, y], [h], []| {
        let v = (x + h * y - 0.2).tanh();
        let q = (v * 0.25).sigmoid();
        (
            [q + v.square(), (x + y).relu() / (v + 2.)],
            [v - q.detach()],
        )
    })?;
    cell.set_step_mode(StepMode::TimeLast);
    check(&gpu, &cell, &input(&[3, 4, 2, 5])?)?;
    let plain = FlexSn::portable([], [], |x, [], []| {
        ((-x).exp() + x.spike(Surrogate::DeterministicPass), [])
    })?;
    check(&gpu, &plain, &input(&[1, 3, 4])?)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn many_live_parameters_can_share_bindings() -> Result<()> {
    let gpu = Gpu::new()?;
    let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let mut leaves = Vec::new();
    for name in names {
        let t = Tensor::full(&[], 0.125, DType::F32)?;
        t.set_requires_grad(true)?;
        leaves.push((name, t));
    }
    let cell = FlexSn::<1, 8>::portable([0.], leaves.try_into().unwrap(), |x, [h], weights| {
        let gain = weights.into_iter().reduce(|a, b| a + b).unwrap();
        let y = x * gain + h * 0.5;
        (y, [y])
    })?;
    check(&gpu, &cell, &input(&[2, 5, 4])?)
}

#[test]
#[ignore = "requires Vulkan"]
fn user_defined_spike_primitive_with_trainable_slope() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Tensor::full(&[], 1.75, DType::F32)?;
    gain.set_requires_grad(true)?;
    let layer = FlexSn::portable([0.], [("gain", gain)], |x, [v], [gain]| {
        let drive = v * 0.5 + x;
        let spike = (drive - 0.5).spike_with(|z| (z * gain).tanh() * 0.5 + 0.5);
        (spike, [drive - spike])
    })?;
    check(&gpu, &layer, &input(&[2, 7, 3])?)
}

#[test]
#[ignore = "requires Vulkan"]
fn portable_single_and_chunked_gradients_include_terminal_states() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&input(&[2, 11, 3])?)?;
    let seed = x.scale(0.3)?;
    let initial = gpu.upload(&input(&[2, 2, 3])?)?;
    let terminal = initial.scale(-0.75)?;
    let cell = adaptive()?;
    let model = cell.accelerate(&gpu)?;
    let mut full = model.spike_tape()?;
    full.set_voltages(std::slice::from_ref(&initial))?;
    let output = full.forward(&x)?;
    let end = full.voltages()[0].clone();
    let gradients = full.backward(&[&seed], &[Some(terminal.clone())])?;
    let mut one = adaptive()?;
    one.set_step_mode(StepMode::Single);
    let single = one.accelerate(&gpu)?;
    for (net, step) in [(&model, 4), (&single, 1)] {
        let mut tape = net.spike_tape()?;
        tape.set_voltages(std::slice::from_ref(&initial))?;
        let mut dy = Vec::new();
        let mut spans = Vec::new();
        let part = |v: &GpuTensor, start, len| {
            let y = v.narrow(1, start, len)?;
            if step == 1 { y.reshape(&[2, 3]) } else { Ok(y) }
        };
        for start in (0..11).step_by(step) {
            let len = step.min(11 - start);
            let y = tape.forward(&part(&x, start, len)?)?;
            close(&y, &part(&output, start, len)?.to_cpu()?.data())?;
            dy.push(part(&seed, start, len)?);
            spans.push((start, len));
        }
        close(&tape.voltages()[0], &end.to_cpu()?.data())?;
        let seeds = dy.iter().collect::<Vec<_>>();
        assert!(tape.backward(&seeds, &[Some(seed.clone())]).is_err());
        let g = tape.backward(&seeds, &[Some(terminal.clone())])?;
        for (dx, (start, len)) in g.inputs.iter().zip(spans) {
            close(
                dx.as_ref().unwrap(),
                &part(gradients.inputs[0].as_ref().unwrap(), start, len)?
                    .to_cpu()?
                    .data(),
            )?;
        }
        for (a, b) in g
            .initial
            .iter()
            .chain(&g.parameters)
            .zip(gradients.initial.iter().chain(&gradients.parameters))
        {
            close(a.as_ref().unwrap(), &b.as_ref().unwrap().to_cpu()?.data())?;
        }
    }
    check(&gpu, &one, &input(&[2, 3])?)
}

#[test]
#[ignore = "requires Vulkan"]
fn explicit_frame_local_kernel_and_shared_flex_recompute() -> Result<()> {
    use xiyiml::nn::ForwardGraph;
    use xiyiml_gpu::{GpuOperator, GpuRegistry};
    #[derive(Debug)]
    struct MyScale(bool);
    impl Module for MyScale {
        fn parameters(&self) -> Vec<Tensor> {
            vec![]
        }
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            x.scale(0.75)
        }
    }
    impl GpuOperator for MyScale {
        fn forward(&self, x: &GpuTensor, _: &[GpuTensor]) -> Result<GpuTensor> {
            x.scale(0.75)
        }
        fn backward(
            &self,
            _: &GpuTensor,
            _: &GpuTensor,
            dy: &GpuTensor,
            _: &[GpuTensor],
        ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
            Ok((dy.scale(0.75)?, vec![]))
        }
        fn frame_local(&self) -> bool {
            self.0
        }
    }
    let gpu = Gpu::new()?;
    let x = gpu.upload(&input(&[2, 35, 3])?)?;
    let cell = adaptive()?;
    let custom = MyScale(true);
    let mut graph = ForwardGraph::new();
    let a = graph.apply(graph.input(), &cell)?;
    let b = graph.apply(a, &custom)?;
    graph.apply(b, &cell)?;
    for local in [false, true] {
        let mut registry = GpuRegistry::default();
        registry.register(move |_: &MyScale| Ok(MyScale(local)))?;
        let mut model = gpu.accelerate_graph_with(&graph, &registry)?;
        if !local {
            assert!(model.spike_trainer(&x).is_err());
            continue;
        }
        let reference = model.vjp(&[&x], &[&x])?;
        let trainer = model.spike_trainer(&x)?;
        let plan = trainer.plan(&x, None)?;
        assert!(plan.chunks > 1);
        assert_eq!(
            plan.boundary_bytes,
            (plan.chunks - 1) as u64 * 2 * 2 * 2 * 3 * 4
        );
        let (_, gradients) = trainer.gradients_with_loss(&x, None, |y| {
            Ok((y.reshape(&[y.numel()])?.mean_dim(0, false)?, x.clone()))
        })?;
        for (a, b) in gradients.iter().zip(&reference.parameters) {
            close(a.as_ref().unwrap(), &b.as_ref().unwrap().to_cpu()?.data())?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn non_contiguous_static_broadcast_and_parameter_vjp() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Tensor::from_f32_values(vec![0.25, 0.375, 0.5, 0.125, 0.75, 0.625], vec![2, 1, 3])?;
    let bias = Tensor::from_f32_values(vec![0.25, 0.125, 0.5, 0.375], vec![1, 4, 1])?;
    gain.set_requires_grad(true)?;
    bias.set_requires_grad(true)?;
    let cell = FlexSn::portable([0.], [("gain", gain), ("bias", bias)], |x, [v], [g, b]| {
        let next = x * g + v * 0.125 + b;
        (next, [next])
    })?;
    let mut layer = SpikingLayer::sequence(cell);
    layer.set_step_mode(StepMode::BatchFirst);
    check(&gpu, &layer, &input(&[2, 5, 4, 3])?)?;
    for p in layer.parameters() {
        p.zero_grad();
    }
    layer.set_step_mode(StepMode::TimeLast);
    check(&gpu, &layer, &input(&[2, 4, 3, 5])?)?;
    let model = layer.accelerate(&gpu)?;
    assert!(model.forward(&gpu.upload(&input(&[2, 4, 2, 5])?)?).is_err());
    Ok(())
}
