//! Compare time-major membrane losses with SpikingJelly, independently
//! of the layout of the graph input and the spiking readout.
#[path = "../../../tests/support/snn_stream.rs"]
mod reference;
use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    snn::{Neuron, SpikingLayer, flex::FlexSn},
};
use xiyiml_gpu::{Gpu, GpuTensor};

fn layout(x: &Tensor, mode: StepMode) -> Result<Tensor> {
    match mode {
        StepMode::TimeMajor => Ok(x.clone()),
        StepMode::BatchFirst => x.transpose(0, 1),
        StepMode::TimeLast => x.movedim(&[0], &[-1]),
        StepMode::Single => x.select(0, 0),
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spikingjelly_state_and_spike_losses_across_calls() -> Result<()> {
    let gpu = Gpu::new()?;
    let default = include_str!("../../../tests/fixtures/snn_stream.tsv");
    let cuda = std::env::var_os("XIYIML_SNN_STREAM_REFERENCE")
        .map(|p| std::fs::read_to_string(p).unwrap());
    for case in reference::cases(cuda.as_deref().unwrap_or(default))? {
        for mode in [
            StepMode::TimeMajor,
            StepMode::BatchFirst,
            StepMode::TimeLast,
            StepMode::Single,
        ] {
            let mut layer = SpikingLayer::sequence(case.cell()?);
            layer.set_step_mode(mode);
            let model = gpu.accelerate(&layer)?;
            assert!(model.cpu_layers().is_empty());
            let mut tape = model.spike_tape()?;
            assert_eq!(tape.state_slots().len(), 1);
            tape.set_voltages(&[gpu.upload(&case.v0)?])?;
            let chunks = if mode == StepMode::Single {
                vec![(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]
            } else {
                vec![(0, 2), (2, 3)]
            };
            let mut spikes = vec![];
            let mut traces = vec![];
            for &(i, n) in &chunks {
                let frame = |x: &Tensor| layout(&x.narrow(0, i, n)?, mode);
                let (y, trace) = tape.forward_traced(&gpu.upload(&frame(&case.x)?)?)?;
                assert_eq!(y.to_cpu()?.data(), frame(&case.y)?.data(), "{}", case.name);
                assert_eq!(trace[0].shape(), [n, 2]);
                case.check(&trace[0].to_cpu()?.data(), &case.v.narrow(0, i, n)?);
                spikes.push(gpu.upload(&frame(&case.dy)?)?);
                traces.push([Some(gpu.upload(&case.dv.narrow(0, i, n)?)?)]);
            }
            let dy = spikes.iter().collect::<Vec<_>>();
            let dv = traces.iter().map(|v| v.as_slice()).collect::<Vec<_>>();
            let grads = tape.backward_traced(&dy, &dv, &[Some(gpu.upload(&case.end)?)])?;
            for ((i, n), dx) in chunks.into_iter().zip(grads.inputs) {
                case.check(
                    &dx.unwrap().to_cpu()?.data(),
                    &layout(&case.dx.narrow(0, i, n)?, mode)?,
                );
            }
            case.check(
                &grads.initial[0].as_ref().unwrap().to_cpu()?.data(),
                &case.initial,
            );
            if let Some(expected) = &case.dw {
                case.check(
                    &grads.parameters[0].as_ref().unwrap().to_cpu()?.data(),
                    expected,
                );
            }
        }
    }
    Ok(())
}

fn close(v: &GpuTensor, expected: &[f64]) -> Result<()> {
    assert_eq!(v.numel(), expected.len());
    for (a, b) in v.to_cpu()?.data().into_iter().zip(expected) {
        assert!((a - b).abs() < 2e-5 * (1. + b.abs()), "{a} != {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn two_state_rate_with_trace_only_loss_and_retry() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Tensor::full(&[], 0.75, DType::F32)?;
    gain.set_requires_grad(true)?;
    let cell = FlexSn::portable([0., 0.], [("gain", gain.clone())], |x, [u, v], [w]| {
        let a = x * w + u * 0.5;
        let b = v * 0.25 + a;
        (b, [a, b])
    })?;
    let mut layer = SpikingLayer::rate(cell);
    layer.set_step_mode(StepMode::TimeLast);
    let graph = xiyiml::nn::ForwardGraph::build(|g, x| {
        let y = g.apply(x, &layer)?;
        g.detach(y)
    })?;
    let net = gpu.accelerate_graph(&graph)?;
    let mut tape = net.spike_tape()?;
    let case = reference::cases(include_str!("../../../tests/fixtures/snn_stream.tsv"))?
        .pop()
        .unwrap();
    let x = case.x;
    x.set_requires_grad(true)?;
    let mut u = case.v0;
    let mut v = case.end;
    let init = Tensor::stack(&[u.clone(), v.clone()], 0)?;
    init.set_requires_grad(true)?;
    u = init.select(0, 0)?;
    v = init.select(0, 1)?;
    let mut history = vec![];
    for i in 0..5 {
        u = x.select(0, i)?.mul(&gain)?.add(&u.scale(0.5)?)?;
        v = v.scale(0.25)?.add(&u)?;
        history.push(Tensor::stack(&[u.clone(), v.clone()], 0)?);
    }
    let expected = Tensor::stack(&history, 0)?;
    let dv = Tensor::stack(&[case.dy, case.dv], 1)?;
    expected.mul(&dv)?.sum()?.backward()?;
    tape.set_voltages(&[gpu.upload(&init)?])?;
    let mut seeds = vec![];
    let mut history_seeds = vec![];
    for (i, n) in [(0, 3), (3, 2)] {
        let input = gpu.upload(&x.narrow(0, i, n)?.transpose(0, 1)?)?;
        let (out, state) = tape.forward_traced(&input)?;
        let chunk = expected.narrow(0, i, n)?;
        assert_eq!(state[0].shape(), [n, 2, 2]);
        close(&out, &chunk.select(1, 1)?.mean_dim(0, false)?.data())?;
        close(&state[0], &chunk.data())?;
        seeds.push(out);
        history_seeds.push([Some(gpu.upload(&dv.narrow(0, i, n)?)?)]);
    }
    let dy = [&seeds[0], &seeds[1]];
    let a = history_seeds[0].as_slice();
    let b = history_seeds[1].as_slice();
    assert!(tape.backward_traced(&dy, &[a], &[]).is_err());
    assert!(tape.backward_traced(&dy, &[b, b], &[]).is_err());
    assert_eq!(tape.len(), 2);
    let g = tape.backward_traced(&dy, &[a, b], &[])?;
    assert!(tape.is_empty());
    close(g.initial[0].as_ref().unwrap(), &init.grad().unwrap())?;
    close(g.parameters[0].as_ref().unwrap(), &gain.grad().unwrap())?;
    let dx = Tensor::new(x.grad().unwrap(), [5, 2])?;
    for (grad, (i, n)) in g.inputs.into_iter().zip([(0, 3), (3, 2)]) {
        close(&grad.unwrap(), &dx.narrow(0, i, n)?.transpose(0, 1)?.data())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn rate_trace_matches_spike_trace_and_reset() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = SpikingLayer::rate(Neuron::lif(2., true, Default::default())?);
    let net = gpu.accelerate(&layer)?;
    let mut stream = net.spike_stream()?;
    let case = reference::cases(include_str!("../../../tests/fixtures/snn_stream.tsv"))?
        .pop()
        .unwrap();
    let (s, v) = layer.cell().multi_step_trace(&case.x, None)?;
    let x = gpu.upload(&case.x.transpose(0, 1)?)?;
    let (y, trace) = stream.forward_traced(&x)?;
    close(&y, &s.mean_dim(0, false)?.data())?;
    close(&trace[0], &v.data())?;
    close(&stream.voltages()[0], &v.select(0, 4)?.data())?;
    stream.reset();
    close(&stream.forward(&x)?, &y.to_cpu()?.data())?;
    let mut tape = net.spike_tape()?;
    let _ = tape.forward(&x)?;
    let g = tape.backward_traced(&[&y], &[&[Some(gpu.upload(&case.dv)?)]], &[])?;
    let cell = xiyiml_gpu::GpuNeuron::from_cpu(&gpu, layer.cell())?;
    let expected = cell.trajectory_vjp(
        &gpu.upload(&case.x)?,
        None,
        &y.unsqueeze(0)?.broadcast_to(&[5, 2])?.scale(0.2)?,
        &gpu.upload(&case.dv)?,
    )?;
    close(
        g.inputs[0].as_ref().unwrap(),
        &expected.grad_input.to_cpu()?.transpose(0, 1)?.data(),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn voting_is_frame_local_and_delay_preserves_its_queue() -> Result<()> {
    use xiyiml::snn::layer::{Delay, VotingLayer};
    let gpu = Gpu::new()?;
    let cell = SpikingLayer::sequence(Neuron::integrate_and_fire(Default::default())?);
    let vote = VotingLayer::new(2)?;
    let graph = xiyiml::nn::ForwardGraph::build(|g, x| {
        let y = g.apply(x, &cell)?;
        g.apply(y, &vote)
    })?;
    let net = gpu.accelerate_graph(&graph)?;
    let x = gpu.upload(&Tensor::full(&[1, 1, 2], 0.5, DType::F32)?)?;
    let mut tape = net.spike_tape()?;
    let a = tape.forward(&x)?;
    let b = tape.forward(&x)?;
    close(&a, &[0.])?;
    close(&b, &[1.])?;
    let grad = tape.backward(&[&a, &b], &[])?;
    assert!(grad.inputs[0].as_ref().unwrap().to_cpu()?.data()[0] > 0.);
    let delay = Delay::new(1);
    let graph = xiyiml::nn::ForwardGraph::build(|g, x| {
        let y = g.apply(x, &cell)?;
        g.apply(y, &delay)
    })?;
    let net = gpu.accelerate_graph(&graph)?;
    let mut tape = net.spike_tape()?;
    let a = tape.forward(&x)?;
    let b = tape.forward(&x)?;
    let c = tape.forward(&x)?;
    close(&a, &[0., 0.])?;
    close(&b, &[0., 0.])?;
    close(&c, &[1., 1.])?;
    assert_eq!(tape.state_slots().len(), 2);
    let grad = tape.backward(&[&a, &b, &c], &[])?;
    assert!(grad.inputs[0].as_ref().unwrap().to_cpu()?.data()[0] > 0.);
    Ok(())
}
