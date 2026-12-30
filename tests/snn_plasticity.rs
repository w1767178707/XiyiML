use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ConfiguredConvOptions, ConvPadding, ConvPaddingMode},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::plasticity::{LearningRule, Stdp, StdpConfig},
};

fn reference(key: &str, i: usize) -> Vec<f64> {
    let prefix = format!("{key}.{i}\t");
    include_str!("fixtures/snn_plasticity.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn check(key: &str, i: usize, y: &Tensor) {
    let x = reference(key, i);
    assert_eq!(x.len(), y.numel());
    for (a, b) in x.iter().zip(y.data()) {
        assert!((a - b).abs() < 2e-12, "{key}.{i}: {a} vs {b}");
    }
    assert!(!y.requires_grad());
}
fn config(rule: LearningRule) -> StdpConfig {
    StdpConfig {
        rule,
        tau_pre: 2.5,
        tau_post: 3.75,
        f_pre: |u| u * u + 0.1,
        f_post: |u| 1. - u,
    }
}

#[test]
fn local_updates_match_spikingjelly_linear_and_convolutions() -> Result<()> {
    let cfg = config(LearningRule::Stdp);
    for (name, a, b) in [
        ("linear", vec![5, 2, 3], vec![5, 2, 2]),
        ("conv1d", vec![5, 2, 2, 6], vec![5, 2, 3, 3]),
        ("conv2d", vec![5, 2, 2, 3, 4], vec![5, 2, 2, 2, 4]),
    ] {
        let mut rng = Rng::new(12);
        let mut learner = match name {
            "linear" => Stdp::linear(&nn::Linear::new(3, 2, false, &mut rng)?.weight, cfg)?,
            "conv1d" => {
                let mut c = nn::ConvNdConfig::new(2, 3, [3]);
                c.stride = vec![2];
                c.padding = vec![1];
                Stdp::from_conv_nd(&nn::Conv1d::new(c, &mut rng)?, cfg)?
            }
            _ => {
                let layer = nn::ConfiguredConv2d::new(
                    2,
                    2,
                    [2, 3],
                    ConfiguredConvOptions {
                        stride: [2, 1],
                        padding: ConvPadding::Symmetric([1, 1]),
                        padding_mode: ConvPaddingMode::Reflect,
                        ..Default::default()
                    },
                    false,
                    &mut rng,
                )?;
                Stdp::from_configured_conv(&layer, cfg)?
            }
        };
        let w = learner.weight().clone();
        w.assign(&reference(name, 0))?;
        let x = Tensor::parameter(reference(name, 1), a)?;
        let y = Tensor::parameter(reference(name, 2), b)?;
        let (delta, state) = learner.multi_step_with_state(&x, &y, None, None)?;
        assert!(learner.state().is_none());
        check(name, 3, &state.trace_pre);
        check(name, 4, &state.trace_post);
        check(name, 5, &delta);
        assert!(state.eligibility.is_none() && state.trace_e.is_none());
        let mut split = Tensor::zeros(&w.shape())?;
        for t in 0..5 {
            split = split.add(&learner.single_step(&x.select(0, t)?, &y.select(0, t)?, None)?)?;
        }
        check(name, 5, &split);
        learner.reset();
        let before = w.data();
        check(name, 5, &learner.train_sequence(&x, &y, None, 0.125)?);
        for ((old, new), v) in before.iter().zip(w.data()).zip(delta.data()) {
            assert_eq!(new, old + 0.125 * v);
        }
        assert!(x.grad().is_none() && y.grad().is_none() && w.grad().is_none());
    }
    Ok(())
}

#[test]
fn delayed_reward_and_per_example_eligibility_match_spikingjelly() -> Result<()> {
    let w = Tensor::parameter(reference("linear", 0), [2, 3])?;
    let x = Tensor::new(reference("linear", 1), [5, 2, 3])?;
    let y = Tensor::new(reference("linear", 2), [5, 2, 2])?;
    for (name, rule) in [
        ("mstdp", LearningRule::Mstdp),
        ("mstdpet", LearningRule::Mstdpet { tau_trace: 4. }),
    ] {
        let mut learner = Stdp::linear(&w, config(rule))?;
        let r = Tensor::new(reference(name, 0), [5, 2])?;
        let (dw, state) = learner.multi_step_with_state(&x, &y, Some(&r), None)?;
        check(name, 1, &dw);
        check(name, 2, &state.trace_pre);
        check(name, 3, &state.trace_post);
        check(name, 4, state.eligibility.as_ref().unwrap());
        if let Some(history) = state.trace_e {
            check(name, 5, &history);
        } else {
            assert_eq!(name, "mstdp");
        }
        let mut total = Tensor::zeros(&w.shape())?;
        for t in 0..5 {
            let step =
                learner.single_step(&x.select(0, t)?, &y.select(0, t)?, Some(&r.select(0, t)?))?;
            if t == 0 {
                assert_eq!(step.data(), [0.; 6]);
            }
            total = total.add(&step)?;
        }
        check(name, 1, &total);
        learner.reset();
        assert_eq!(
            learner
                .single_step(
                    &x.select(0, 0)?,
                    &y.select(0, 0)?,
                    Some(&Tensor::scalar(1.))
                )?
                .data(),
            [0.; 6]
        );
        let (head, carry) = learner.multi_step_with_state(
            &x.narrow(0, 0, 2)?,
            &y.narrow(0, 0, 2)?,
            Some(&r.narrow(0, 0, 2)?),
            None,
        )?;
        let (tail, _) = learner.multi_step_with_state(
            &x.narrow(0, 2, 3)?,
            &y.narrow(0, 2, 3)?,
            Some(&r.narrow(0, 2, 3)?),
            Some(&carry),
        )?;
        check(name, 1, &head.add(&tail)?);
    }
    Ok(())
}

#[test]
fn grouped_dilated_3d_reward_matches_per_channel_patch_learning() -> Result<()> {
    let w = Tensor::parameter(vec![1.; 4], [2, 1, 2, 1, 1])?;
    let mut conv = Stdp::conv(
        &w,
        ConfiguredConvOptions {
            groups: 2,
            dilation: [2, 1, 1],
            ..Default::default()
        },
        config(LearningRule::Mstdpet { tau_trace: 3. }),
    )?;
    let x = Tensor::new(
        (0..4 * 2 * 2 * 4 * 2)
            .map(|i| ((i * 5 + i / 3) % 7 < 3) as u8 as f64)
            .collect(),
        [4, 2, 2, 4, 2, 1],
    )?;
    let y = Tensor::new(
        (0..4 * 2 * 2 * 2 * 2)
            .map(|i| ((i * 3 + i / 5) % 5 < 2) as u8 as f64)
            .collect(),
        [4, 2, 2, 2, 2, 1],
    )?;
    let reward = Tensor::new(vec![1., -0.25, 0.5, 1.5], [4, 1])?;
    let dw = conv.multi_step(&x, &y, Some(&reward))?.data();
    let pre = x.data();
    let post = y.data();
    for group in 0..2 {
        let mut flat = Stdp::linear(
            &Tensor::ones(&[1, 2])?,
            config(LearningRule::Mstdpet { tau_trace: 3. }),
        )?;
        let mut a = vec![];
        let mut b = vec![];
        for batch in 0..8 {
            for k in 0..4 {
                let i = (2 * batch + group) * 8 + k;
                a.extend_from_slice(&[pre[i], pre[i + 4]]);
                b.push(post[(2 * batch + group) * 4 + k]);
            }
        }
        let check = flat.multi_step(
            &Tensor::new(a, [4, 8, 2])?,
            &Tensor::new(b, [4, 8, 1])?,
            Some(&reward),
        )?;
        for (obs, expected) in dw[2 * group..2 * group + 2].iter().zip(check.data()) {
            assert!((obs - expected).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn local_credit_combines_with_backprop_and_optimizer() -> Result<()> {
    let w = Tensor::parameter(vec![1.], [1, 1])?;
    let mut learner = Stdp::linear(&w, StdpConfig::default())?;
    let pre = Tensor::new(vec![1., 0.], [2, 1, 1])?;
    let post = Tensor::new(vec![0., 1.], [2, 1, 1])?;
    let delta = learner.multi_step(&pre, &post, None)?;
    assert_eq!(delta.item()?, 0.5);
    let mut opt = Sgd::new(vec![w.clone()], 0.1)?;
    w.square()?.sum()?.backward()?;
    learner.accumulate_grad(&delta, 0.5)?;
    assert_eq!(w.grad().unwrap(), [1.75]);
    opt.step()?;
    assert_eq!(w.item()?, 0.825);
    Ok(())
}

#[test]
fn invalid_streams_and_overflow_leave_history_and_parameters_intact() -> Result<()> {
    let w = Tensor::full(&[1, 1], 60000., DType::F16)?;
    let mut learner = Stdp::linear(&w, StdpConfig::default())?;
    let x = Tensor::ones(&[1, 1])?;
    let z = Tensor::zeros(&[1, 1])?;
    learner.single_step(&x, &z, None)?;
    let before = learner.state().unwrap();
    assert!(learner.train_step(&z, &x, None, 2.).is_err());
    assert!(learner.single_step(&x, &z, Some(&x)).is_err());
    assert!(
        learner
            .single_step(&Tensor::ones(&[2, 1])?, &Tensor::ones(&[2, 1])?, None)
            .is_err()
    );
    assert!(
        learner
            .single_step(&Tensor::new(vec![f64::NAN], [1, 1])?, &x, None)
            .is_err()
    );
    assert!(
        learner
            .multi_step(
                &Tensor::zeros(&[0, 1, 1])?,
                &Tensor::zeros(&[0, 1, 1])?,
                None
            )
            .is_err()
    );
    assert_eq!(
        before.trace_pre.data(),
        learner.state().unwrap().trace_pre.data()
    );
    assert_eq!(
        before.trace_post.data(),
        learner.state().unwrap().trace_post.data()
    );
    assert_eq!(w.item()?, 60000.);
    assert!(
        Stdp::linear(
            &w,
            config(LearningRule::Mstdpet {
                tau_trace: f64::NAN
            })
        )
        .is_err()
    );
    let mut credit = Stdp::linear(&w, config(LearningRule::Mstdp))?;
    assert!(credit.single_step(&x, &x, None).is_err());
    assert!(
        credit
            .single_step(&x, &x, Some(&Tensor::zeros(&[2])?))
            .is_err()
    );
    assert!(
        credit
            .single_step_with_state(&x, &x, Some(&x), Some(&before))
            .is_err()
    );
    assert!(credit.state().is_none());
    assert!(
        Stdp::conv(
            &Tensor::ones(&[1, 1, 2])?,
            ConfiguredConvOptions {
                stride: [0],
                ..Default::default()
            },
            StdpConfig::default()
        )
        .is_err()
    );
    let mut conv = Stdp::conv(
        &Tensor::ones(&[1, 1, 2])?,
        ConfiguredConvOptions {
            padding: ConvPadding::Symmetric([usize::MAX]),
            ..Default::default()
        },
        StdpConfig::default(),
    )?;
    assert!(
        conv.multi_step(&Tensor::ones(&[1; 4])?, &Tensor::ones(&[1; 4])?, None)
            .is_err()
    );
    Ok(())
}

#[test]
fn tensor_modulation_broadcasts_channels_and_rejects_invalid_outputs() -> Result<()> {
    let weights = Tensor::parameter(vec![0.25, 0.5, 0.75, 1.], [2, 2])?;
    let x = Tensor::new(vec![1., 0., 0., 1.], [2, 1, 2])?;
    let y = Tensor::new(vec![0., 1., 1., 0.], [2, 1, 2])?;
    let mut local = Stdp::linear(&weights, StdpConfig::default())?
        .with_modulation(|w| Ok((w.square()?, w.mean_dim(1, true)?)));
    let delta = local.multi_step(&x, &y, None)?;
    assert!(!delta.requires_grad());
    let mut expected = Stdp::linear(
        &weights,
        StdpConfig {
            f_pre: |v| v * v,
            f_post: |v| if v <= 0.5 { 0.375 } else { 0.875 },
            ..Default::default()
        },
    )?;
    assert_eq!(delta.data(), expected.multi_step(&x, &y, None)?.data());
    let mut bad = Stdp::linear(&weights, StdpConfig::default())?
        .with_modulation(|w| Ok((w.clone(), Tensor::zeros(&[3])?)));
    assert!(bad.train_sequence(&x, &y, None, 0.1).is_err());
    assert!(bad.state().is_none());
    assert_eq!(weights.data(), [0.25, 0.5, 0.75, 1.]);
    Ok(())
}
