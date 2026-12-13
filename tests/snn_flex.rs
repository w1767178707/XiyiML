use xiyiml::{
    DType, Error, Result, Tensor, func,
    nn::{Module, ModuleExt},
    no_grad,
    optim::{Optimizer, Sgd},
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate, flex::FlexSn, layer::Recurrent},
};

fn adaptive(decay: f64, threshold: f64) -> Result<FlexSn<2, 2>> {
    FlexSn::new(
        [0., 0.],
        [
            ("decay", Tensor::parameter(vec![decay], [])?),
            ("threshold", Tensor::scalar(threshold)),
        ],
        |x, [v, adaptation], [decay, threshold]| {
            let drive = v.mul(decay)?.add(x)?;
            let margin = drive.sub(&threshold.add(adaptation)?)?;
            let spike = Surrogate::Sigmoid { alpha: 4. }.spike(&margin)?;
            let next_v = drive.sub(&spike)?;
            let next_a = adaptation.scale(0.5)?.add(&spike.scale(0.25)?)?;
            Ok((spike, [next_v, next_a]))
        },
    )
}

#[test]
fn two_state_trace_matches_streaming_and_fresh_minibatch_forward() -> Result<()> {
    let cell = adaptive(0.5, 1.)?;
    let input = Tensor::parameter(vec![1., 1., 0.5, 1., 0.75], [5, 1])?;
    let (output, [v, a]) = cell.multi_step_trace(&input, None)?;
    assert_eq!(output.data(), [1., 0., 0., 1., 0.]);
    assert_eq!(v.data(), [0., 1., 1., 0.5, 1.]);
    assert_eq!(a.data(), [0.25, 0.125, 0.0625, 0.28125, 0.140625]);
    assert!(cell.state().is_none());
    let y0 = cell.single_step(&input.select(0, 0)?)?;
    let y1 = cell.multi_step(&input.narrow(0, 1, 4)?)?;
    assert_eq!(
        Tensor::concat(&[y0.unsqueeze(0)?, y1], 0)?.data(),
        output.data()
    );
    let prior = cell.state().unwrap();
    assert!(prior.iter().all(Tensor::requires_grad));
    assert_eq!(prior[1].data(), [0.140625]);
    assert_eq!(cell.forward(&input.transpose(0, 1)?)?.data(), output.data());
    assert_eq!(cell.state().unwrap()[1].id(), prior[1].id());
    cell.detach_state();
    assert!(cell.state().unwrap().iter().all(|v| !v.requires_grad()));
    cell.reset();
    assert!(cell.state().is_none());
    let (first, init) = cell.single_step_with_state(&input.select(0, 0)?, None)?;
    assert_eq!(first.data(), [1.]);
    assert_eq!(
        cell.multi_step_with_state(&input.narrow(0, 1, 4)?, Some(&init))?
            .0
            .data(),
        [0., 0., 1., 0.]
    );
    assert!(cell.state().is_none());
    Ok(())
}

#[test]
fn surrogate_and_reset_match_builtin_soft_if_in_forward_and_backward() -> Result<()> {
    let custom = FlexSn::new([0.], [], |x, [v], []| {
        let u = x.add(v)?;
        let spike = Surrogate::Sigmoid { alpha: 4. }.spike(&u.add_scalar(-1.)?)?;
        let post = u.sub(&spike)?;
        Ok((spike, [post]))
    })?;
    let builtin = Neuron::integrate_and_fire(NeuronConfig {
        reset: Reset::Soft,
        ..Default::default()
    })?;
    let x = Tensor::parameter(vec![0.3, 0.7, 0.4, 0.2, 0.6, 0.5, 0.1, 0.9], [4, 2])?;
    let z = Tensor::parameter(x.data(), x.shape())?;
    let (y, [v]) = custom.multi_step_with_state(&x, None)?;
    let (reference, voltage) = builtin.multi_step_with_state(&z, None)?;
    assert_eq!(y.data(), reference.data());
    assert_eq!(v.data(), voltage.data());
    y.sum()?.add(&v.sum()?)?.backward()?;
    reference.sum()?.add(&voltage.sum()?)?.backward()?;
    for (a, b) in x.grad().unwrap().iter().zip(z.grad().unwrap()) {
        assert!((a - b).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn chunked_bptt_preserves_or_cuts_exactly_at_boundaries() -> Result<()> {
    for truncate in [false, true] {
        let gain = Tensor::parameter(vec![0.5], [])?;
        let cell = FlexSn::new([0.], [("gain", gain.clone())], |x, [v], [gain]| {
            let y = x.add(&v.mul(gain)?)?;
            Ok((y.clone(), [y]))
        })?;
        let input = Tensor::parameter(vec![1., 2., 3., 4.], [4, 1])?;
        let initial = [Tensor::parameter(vec![2.], [1])?];
        let (y, [last]) = cell.chunked(&input, Some(&initial), 2, truncate)?;
        assert_eq!(y.data(), [2., 3., 4.5, 6.25]);
        assert_eq!(last.data(), [6.25]);
        let final_step = y.select(0, 3)?.sum()?;
        if !truncate {
            let gradient = final_step.gradients(std::slice::from_ref(&gain), None, true)?;
            let second = gradient[0].gradients(std::slice::from_ref(&gain), None, false)?;
            assert_eq!(second[0].data(), [13.]);
        }
        final_step.backward()?;
        if truncate {
            assert_eq!(input.grad().unwrap(), [0., 0., 0.5, 1.]);
            assert_eq!(gain.grad().unwrap(), [6.]);
            assert_eq!(
                initial[0].grad().unwrap_or_default().iter().sum::<f64>(),
                0.
            );
        } else {
            assert_eq!(input.grad().unwrap(), [0.125, 0.25, 0.5, 1.]);
            assert_eq!(gain.grad().unwrap(), [6.75]);
            assert_eq!(initial[0].grad().unwrap(), [0.0625]);
        }
        assert!(cell.chunked(&input, None, 0, false).is_err());
    }
    Ok(())
}

#[test]
fn long_uneven_sequences_preserve_cross_window_gradients_and_traces() -> Result<()> {
    let cell = FlexSn::<1, 0, 2, 1>::from_core([0.], [], |[x, u], [v], []| {
        let next = v.add(&x.mul(u)?)?;
        Ok(([next.clone()], [next]))
    })?;
    for len in [8, 9, 16, 17, 73] {
        let x = Tensor::parameter([1., 2.].repeat(len), [len, 1, 2])?;
        let (y, [trace]) = cell.multi_step_trace(&x, None)?;
        assert_eq!(y.data(), trace.data());
        assert_eq!(
            y.data(),
            no_grad(|| cell.multi_step_with_state(&x, None))?.0.data()
        );
        y.sum()?.backward()?;
        for (t, &row) in x.grad().unwrap().as_chunks::<2>().0.iter().enumerate() {
            let remaining = (len - t) as f64;
            assert_eq!(row, [2. * remaining, remaining]);
        }
    }
    Ok(())
}

#[test]
fn multiple_inputs_outputs_and_gradients_use_last_axis() -> Result<()> {
    let gain = Tensor::parameter(vec![2.], [])?;
    let cell =
        FlexSn::<1, 1, 2, 2>::from_core([0.], [("gain", gain.clone())], |[x, u], [v], [gain]| {
            let next = x.mul(gain)?.add(u)?.add(v)?;
            Ok(([next.clone(), x.sub(u)?], [next]))
        })?;
    let x = Tensor::parameter(vec![1., 2., 3., 4.], [2, 1, 2])?;
    let (y, [v]) = cell.multi_step_with_state(&x, None)?;
    assert_eq!(y.shape(), [2, 1, 2]);
    assert_eq!(y.data(), [4., -1., 14., -1.]);
    assert_eq!(v.data(), [14.]);
    assert_eq!(cell.forward(&x.transpose(0, 1)?)?.data(), y.data());
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [5., 1., 3., 0.]);
    assert_eq!(gain.grad().unwrap(), [5.]);
    assert!(cell.multi_step(&Tensor::ones(&[2, 1, 3])?).is_err());
    assert!(cell.forward(&Tensor::ones(&[1, 2])?).is_err());
    Ok(())
}

#[test]
fn parameters_and_buffers_survive_training_functional_replacement_and_safetensors() -> Result<()> {
    let source = SpikingLayer::sequence(adaptive(0.5, 1.)?);
    let mut dest = SpikingLayer::sequence(adaptive(0.1, 0.3)?);
    let x = Tensor::ones(&[2, 5, 1])?;
    let params = source.trainable_parameters()?;
    assert_eq!(params.len(), 1);
    assert_eq!(source.named_buffers()[0].0, "threshold");
    let mut state = source.state_dict();
    state.insert("threshold".into(), Tensor::scalar(100.));
    assert_eq!(
        func::functional_call(&source, &state, &x, true)?.data(),
        [0.; 10]
    );
    assert_eq!(source.named_buffers()[0].1.data(), [1.]);
    let replacement = Tensor::parameter(vec![0.7], [])?;
    state.insert("threshold".into(), Tensor::scalar(1.));
    state.insert("decay".into(), replacement.clone());
    func::functional_call(&source, &state, &x, true)?
        .sum()?
        .backward()?;
    assert_ne!(replacement.grad().unwrap(), [0.]);
    assert!(params[0].grad().is_none());
    let mut optimizer = Sgd::new(params.clone(), 0.01)?;
    source.forward(&x)?.sum()?.backward()?;
    optimizer.step()?;
    assert_ne!(params[0].data(), [0.5]);
    let path = std::env::temp_dir().join(format!("xiyi-flex-{}.safetensors", std::process::id()));
    source.save_weights(&path)?;
    let loaded = dest.load_for_inference(&path);
    std::fs::remove_file(path).unwrap();
    loaded?;
    assert_eq!(dest.named_buffers()[0].1.data(), [1.]);
    assert_eq!(dest.parameters()[0].data(), params[0].data());
    assert_eq!(
        no_grad(|| source.forward(&x))?.data(),
        no_grad(|| dest.forward(&x))?.data()
    );
    Ok(())
}

#[test]
fn feedback_uses_full_cell_state_and_buffer_overrides() -> Result<()> {
    let cell = FlexSn::new([0.], [("d", Tensor::scalar(0.5))], |x, [v], [d]| {
        let next = x.add(&v.mul(d)?)?;
        Ok((next.clone(), [next]))
    })?;
    let net = Recurrent::element_wise_spiking(cell, Tensor::add);
    let input = Tensor::ones(&[1, 3, 1])?;
    assert_eq!(net.forward(&input)?.data(), [1., 2.5, 4.75]);
    let mut state = net.state_dict();
    assert!(state.contains_key("cell.d"));
    state.insert("cell.d".into(), Tensor::scalar(0.));
    assert_eq!(
        func::functional_call(&net, &state, &input, true)?.data(),
        [1., 2., 3.]
    );
    Ok(())
}

#[test]
fn validation_and_callback_failures_leave_managed_state_intact() -> Result<()> {
    assert!(FlexSn::new([f64::NAN], [], |x, [v], []| Ok((x.clone(), [v.clone()]))).is_err());
    assert!(
        FlexSn::new(
            [],
            [("x", Tensor::scalar(1.)), ("x", Tensor::scalar(2.))],
            |x, [], _| Ok((x.clone(), []))
        )
        .is_err()
    );
    let nonleaf = Tensor::parameter(vec![1.], [])?.square()?;
    assert!(FlexSn::new([], [("gain", nonleaf)], |x, [], _| Ok((x.clone(), []))).is_err());
    let cell = FlexSn::new([0.], [], |x, [v], []| {
        if x.data()[0] < 0. {
            return Err(Error::InvalidArgument("negative current".into()));
        }
        Ok((x.clone(), [v.add(x)?]))
    })?;
    cell.single_step(&Tensor::ones(&[1])?)?;
    let before = cell.state().unwrap()[0].id();
    assert!(
        cell.multi_step(&Tensor::new(vec![1., -1.], [2, 1])?)
            .is_err()
    );
    assert!(cell.multi_step(&Tensor::ones(&[3, 2])?).is_err());
    assert!(
        cell.multi_step(&Tensor::ones(&[3, 1])?.to_dtype(DType::F32)?)
            .is_err()
    );
    assert!(cell.multi_step(&Tensor::zeros(&[0, 1])?).is_err());
    assert_eq!(cell.state().unwrap()[0].id(), before);
    assert_eq!(cell.state().unwrap()[0].data(), [1.]);
    let malformed = FlexSn::new([0.], [], |x, [v], []| Ok((x.sum()?, [v.clone()])))?;
    assert!(malformed.multi_step(&Tensor::ones(&[2, 2])?).is_err());
    assert!(malformed.state().is_none());
    let stateless = FlexSn::new([], [], |x, [], []| Ok((x.square()?, [])))?;
    assert_eq!(
        stateless
            .multi_step(&Tensor::new(vec![2., 3.], [2])?)?
            .data(),
        [4., 9.]
    );
    Ok(())
}
