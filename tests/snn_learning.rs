use xiyiml::{
    DType, Result, Tensor, func,
    nn::{self, Module},
    optim::Sgd,
    random::Rng,
    snn::{
        NeuronConfig, Reset,
        online::{OnlineLif, OtttSequential, replace_for_grad},
        plasticity::{LearningRule, Stdp, StdpConfig, StdpLearner, StepMode, functional::*},
        quantize as q,
    },
};

fn sample(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product::<usize>())
            .map(|i| (((i * 7 + seed * 3) % 17) as f64 - 8.) / 8.)
            .collect(),
        shape.to_vec(),
    )
}

fn check(name: &str, values: &[Vec<f64>]) {
    let row = include_str!("fixtures/snn_learning.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&format!("{name}\t")))
        .unwrap();
    assert_eq!(row.split('\t').count(), values.len());
    for (i, (column, actual)) in row.split('\t').zip(values).enumerate() {
        assert_eq!(column.split(',').count(), actual.len(), "{name}.{i}");
        for (v, a) in column.split(',').zip(actual) {
            let expected: f64 = v.parse().unwrap();
            assert!(
                (expected - a).abs() < 2e-11,
                "{name}.{i}: {expected} vs {a}"
            );
        }
    }
}

#[test]
fn differentiable_plasticity_matches_spikingjelly() -> Result<()> {
    let rule = TraceRule {
        tau_pre: 2.5,
        tau_post: 3.75,
        f_pre: |t| t.square()?.add_scalar(0.125),
        f_post: |t| t.neg()?.add_scalar(1.),
    };
    for (name, xs, ys, ws) in [
        ("stdp", vec![2, 3], vec![2, 2], vec![2, 3]),
        ("mstdp", vec![2, 3], vec![2, 2], vec![2, 3]),
        ("mstdpet", vec![3], vec![2], vec![2, 3]),
        ("conv1d", vec![2, 2, 7], vec![2, 3, 3], vec![3, 2, 3]),
        (
            "conv2d",
            vec![2, 2, 4, 5],
            vec![2, 2, 2, 3],
            vec![2, 2, 2, 3],
        ),
    ] {
        let (x, y, p, q, w) = (
            sample(&xs, 0)?,
            sample(&ys, 1)?,
            sample(&xs, 2)?,
            sample(&ys, 3)?,
            sample(&ws, 4)?,
        );
        let (delta, (a, b)) = match name {
            "stdp" => stdp_linear_step(&x, &y, (&p, &q), &w, rule)?,
            "mstdp" => mstdp_linear_step(&x, &y, (&p, &q), &w, rule)?,
            "mstdpet" => mstdpet_linear_step(&x, &y, (&p, &q), &w, rule)?,
            "conv1d" => stdp_conv1d_step(&x, &y, (&p, &q), &w, [2], rule)?,
            _ => stdp_conv2d_step(&x, &y, (&p, &q), &w, [2, 1], rule)?,
        };
        delta
            .square()?
            .sum()?
            .add(&a.sum()?.scale(0.3)?)?
            .add(&b.sum()?.scale(0.2)?)?
            .backward()?;
        check(
            name,
            &[
                delta.data(),
                a.data(),
                b.data(),
                x.grad().unwrap(),
                y.grad().unwrap(),
                p.grad().unwrap(),
                q.grad().unwrap(),
                w.grad().unwrap(),
            ],
        );
    }
    let (r, e, h) = (
        sample(&[2, 1], 0)?,
        sample(&[2, 3], 1)?,
        sample(&[2, 3], 2)?,
    );
    let (dw, state) = mstdpet_reward_step(&r, &e, &h, 2.75)?;
    dw.square()?.sum()?.backward()?;
    check(
        "reward",
        &[
            dw.data(),
            state.data(),
            r.grad().unwrap(),
            e.grad().unwrap(),
            h.grad().unwrap(),
        ],
    );
    Ok(())
}

#[test]
fn affine_quantization_matches_spikingjelly() -> Result<()> {
    let layer = q::AffineKBit::new(3, &[4], DType::F64)?;
    layer.weight.assign(&sample(&[4], 1)?.data())?;
    layer.bias.assign(&sample(&[4], 2)?.data())?;
    let x = sample(&[3, 4], 0)?;
    let y = layer.forward(&x)?;
    assert_eq!(
        func::functional_call(&layer, &layer.state_dict(), &x, true)?.data(),
        y.data()
    );
    y.square()?.sum()?.backward()?;
    check(
        "quant",
        &[
            y.data(),
            x.grad().unwrap(),
            layer.weight.grad().unwrap(),
            layer.bias.grad().unwrap(),
        ],
    );
    x.zero_grad();
    let z = q::clamp_by_linear(&x, 1e-5)?;
    z.square()?.sum()?.backward()?;
    check("scale", &[z.data(), x.grad().unwrap()]);
    assert!(q::AffineKBit::new(0, &[], DType::F32).is_err());
    assert!(q::clamp_by_linear(&x, f64::NAN).is_err());
    Ok(())
}

#[test]
fn online_and_accumulated_training_match_spikingjelly() -> Result<()> {
    let x = sample(&[2, 4, 3], 0)?.detach();
    let target = sample(&[2, 4, 2], 1)?.detach();
    let cfg = NeuronConfig {
        threshold: 0.4,
        reset: Reset::Soft,
        detach_reset: true,
        ..Default::default()
    };
    for (track, online, name) in [
        (true, true, "ottt1"),
        (false, true, "sltt1"),
        (true, false, "ottt0"),
        (false, false, "sltt0"),
    ] {
        let mut rng = Rng::new(1);
        let cell = if track {
            OnlineLif::ottt(2.5, false, cfg)?
        } else {
            OnlineLif::sltt(2.5, false, cfg)?
        };
        let mut net = OtttSequential::new()
            .add(nn::Linear::new(3, 2, false, &mut rng)?)
            .add(cell)
            .add(nn::Identity)
            .add(nn::Linear::new(2, 2, false, &mut rng)?);
        for (i, p) in net.parameters().iter().enumerate() {
            p.assign(&sample(&p.shape(), i + 1)?.data())?;
        }
        let mut opt = Sgd::new(net.trainable_parameters()?, 0.05)?;
        let mut state = None;
        let (total, out) =
            net.train_batch(&mut opt, &x, &target, &mut state, online, xiyiml::loss::mse)?;
        let mut values = vec![out.data(), vec![total]];
        values.extend(net.parameters().iter().map(Tensor::data));
        let state = state.unwrap();
        values.push(state.cells[0].voltage.data());
        assert_eq!(state.cells[0].trace.is_some(), track);
        if let Some(t) = &state.cells[0].trace {
            values.push(t.data());
        }
        check(name, &values);
        net.eval();
        let y = net.forward(&x)?;
        let (z, state) = net.multi_step_with_state(&x.transpose(0, 1)?, None)?;
        assert_eq!(z.transpose(0, 1)?.data(), y.data());
        assert!(state.cells[0].trace.is_none());
        assert_eq!(
            func::functional_call(&net, &net.state_dict(), &x, true)?.data(),
            y.data()
        );
        assert!(
            net.train_batch(&mut opt, &x, &target, &mut None, online, xiyiml::loss::mse)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn monitor_pairs_survive_failed_step_and_add_to_existing_gradients() -> Result<()> {
    let mut rng = Rng::new(5);
    let layer = nn::Linear::new(1, 1, false, &mut rng)?;
    layer.weight.assign(&[1.])?;
    let mut learner = StdpLearner::new(
        Stdp::linear(&layer.weight, StdpConfig::default())?,
        StepMode::Single,
    )?;
    assert!(
        learner
            .wrap_input(nn::Linear::new(1, 1, false, &mut rng)?)
            .is_err()
    );
    let pre = learner.wrap_input(layer)?;
    let post = learner.wrap_output(nn::Identity)?;
    let (one, zero) = (Tensor::ones(&[1, 1])?, Tensor::zeros(&[1, 1])?);
    learner.weight().square()?.sum()?.backward()?;
    pre.forward(&one)?;
    assert!(learner.step(None, true, 0.5).is_err());
    assert_eq!(learner.pending(), (1, 0));
    post.forward(&zero)?;
    pre.forward(&zero)?;
    post.forward(&one)?;
    assert!(learner.step(None, true, f64::NAN).is_err());
    assert_eq!(learner.pending(), (2, 2));
    assert!(learner.state().is_none());
    assert!(learner.step(None, true, 0.5)?.is_none());
    assert_eq!(learner.weight().grad().unwrap(), [1.75]);
    assert_eq!(learner.pending(), (0, 0));
    assert_eq!(learner.state().unwrap().trace_pre.data(), [0.5]);
    learner.reset();
    learner.disable();
    learner.observe(&zero, &one)?;
    assert_eq!(learner.pending(), (0, 0));
    learner.enable()?;
    learner.observe(&one, &zero)?;
    learner.observe(&zero, &one)?;
    assert_eq!(learner.step(None, false, 1.)?.unwrap().data(), [0.5]);
    learner.close();
    assert!(learner.enable().is_err());
    pre.forward(&one)?;
    assert_eq!(learner.pending(), (0, 0));
    Ok(())
}

#[test]
fn reward_credit_and_monitor_layouts_match_sequence_updates() -> Result<()> {
    let x = Tensor::new(vec![1., 0., 0.], [3, 1, 1])?;
    let y = Tensor::new(vec![0., 1., 0.], [3, 1, 1])?;
    let w = Tensor::parameter(vec![1.], [1, 1])?;
    let r = Tensor::new(vec![1.], [])?;
    for rule in [
        LearningRule::Mstdp,
        LearningRule::Mstdpet { tau_trace: 2.5 },
    ] {
        let cfg = StdpConfig {
            rule,
            ..Default::default()
        };
        let expected = Stdp::linear(&w, cfg)?.multi_step(&x, &y, Some(&r))?;
        assert!(expected.item()? > 0.);
        for mode in [StepMode::TimeMajor, StepMode::BatchFirst, StepMode::Single] {
            let mut learner = StdpLearner::new(Stdp::linear(&w, cfg)?, mode)?;
            if mode == StepMode::Single {
                for i in 0..3 {
                    let mut a = x.select(0, i)?;
                    let mut b = y.select(0, i)?;
                    if matches!(rule, LearningRule::Mstdpet { .. }) {
                        a = a.reshape(&[1])?;
                        b = b.reshape(&[1])?;
                    }
                    learner.observe(&a, &b)?;
                    assert_eq!(
                        learner.step(Some(&r), false, 1.)?.unwrap().data(),
                        if i == 2 { expected.data() } else { vec![0.] }
                    );
                }
            } else {
                if mode == StepMode::BatchFirst {
                    learner.observe(&x.transpose(0, 1)?, &y.transpose(0, 1)?)?;
                } else {
                    learner.observe(&x, &y)?;
                }
                assert!(learner.step(None, false, 1.).is_err());
                assert_eq!(learner.pending(), (1, 1));
                assert_eq!(
                    learner.step(Some(&r), false, 1.)?.unwrap().data(),
                    expected.data()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn replace_for_grad_propagates_both_arguments() -> Result<()> {
    let x = sample(&[4], 1)?;
    let y = sample(&[4], 2)?;
    let out = replace_for_grad(&x, &y)?;
    assert_eq!(out.data(), y.data());
    out.square()?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), y.scale(2.)?.data());
    assert_eq!(x.grad(), y.grad());
    assert!(replace_for_grad(&x, &y.reshape(&[2, 2])?).is_err());
    Ok(())
}

#[test]
fn train_eval_transitions_freeze_or_initialize_the_trace() -> Result<()> {
    let mut net = OtttSequential::new().add(OnlineLif::ottt(2., false, NeuronConfig::default())?);
    let x = Tensor::ones(&[1, 2])?;
    let (_, active) = net.single_step_with_state(&x, None)?;
    net.eval();
    let (out, frozen) = net.single_step_with_state(&x, Some(&active))?;
    assert!(out.trace.is_none());
    assert_eq!(frozen.cells[0].trace.as_ref().unwrap().data(), [1., 1.]);
    let (_, cold) = net.single_step_with_state(&x, None)?;
    assert!(cold.cells[0].trace.is_none());
    net.train();
    let (out, _) = net.single_step_with_state(&x, Some(&frozen))?;
    assert_eq!(out.trace.unwrap().data(), [1.5, 1.5]);
    let (out, _) = net.single_step_with_state(&x, Some(&cold))?;
    assert_eq!(out.trace.unwrap().data(), [1., 1.]);
    Ok(())
}

#[test]
fn three_dimensional_trace_step_agrees_with_local_kernel_and_validates_strides() -> Result<()> {
    let w = sample(&[2, 2, 2, 2, 3], 1)?;
    let x = sample(&[2, 2, 4, 4, 5], 2)?;
    let y = sample(&[2, 2, 2, 3, 2], 3)?;
    let p = sample(&x.shape(), 4)?;
    let q = sample(&y.shape(), 5)?;
    let stride = [2, 1, 2];
    let mut local = Stdp::conv(
        &w,
        nn::ConfiguredConvOptions {
            stride,
            ..Default::default()
        },
        StdpConfig::default(),
    )?;
    local.single_step(&p, &q, None)?;
    let expected = local.single_step(&x, &y, None)?;
    let (delta, (a, b)) = stdp_conv_step(&x, &y, (&p, &q), &w, stride, TraceRule::default())?;
    assert_eq!(expected.data(), delta.data());
    assert_eq!(a.data(), local.state().unwrap().trace_pre.data());
    assert_eq!(b.data(), local.state().unwrap().trace_post.data());
    delta.sum()?.backward()?;
    assert!(w.grad().is_some());
    assert!(stdp_conv_step(&x, &y, (&p, &q), &w, [2, 0, 2], TraceRule::default()).is_err());
    assert!(
        stdp_conv_step(
            &x,
            &y,
            (&p, &q),
            &w,
            stride,
            TraceRule {
                tau_post: 0.7,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        Stdp::linear(
            &sample(&[1, 1], 1)?,
            StdpConfig {
                tau_pre: 0.5,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}
