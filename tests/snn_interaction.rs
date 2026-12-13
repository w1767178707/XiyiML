use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::interaction::*,
};
fn check(key: &str, y: Tensor, inputs: &[Tensor]) -> Result<()> {
    let line = include_str!("fixtures/snn_interaction.tsv")
        .lines()
        .find(|l| l.split('\t').next() == Some(key))
        .unwrap();
    let grads = y.square()?.sum()?.gradients(inputs, None, false)?;
    assert_eq!(line.split('\t').count(), 2 + grads.len());
    for (v, s) in std::iter::once(&y)
        .chain(&grads)
        .zip(line.split('\t').skip(1))
    {
        let expected: Vec<f64> = s.split(',').map(|w| w.parse().unwrap()).collect();
        assert_eq!(v.numel(), expected.len());
        for (a, b) in v.data().iter().zip(expected) {
            assert!((a - b).abs() < 1e-11, "{key}: {a} != {b}");
        }
    }
    Ok(())
}
#[test]
fn grouped_feedback_and_noisy_recurrence_match_torch() -> Result<()> {
    let x = Tensor::parameter(
        (0..40).map(|i| ((i * 7 % 15) as f64 - 4.) / 10.).collect(),
        [5, 2, 4],
    )?;
    let noise = Tensor::new(
        (0..80).map(|i| ((i * 13 % 17) as f64 - 8.) / 7.).collect(),
        [2, 5, 8],
    )?;
    let before = x.data();
    for (kind, key) in [
        (IlcKind::If, "if"),
        (IlcKind::Lif { v_decay: 0.75 }, "lif"),
        (
            IlcKind::CubaLif {
                c_decay: 0.5,
                v_decay: 0.75,
            },
            "cuba",
        ),
    ] {
        let model = Interaction::ilc(2, 2, kind, Default::default(), DType::F64, &mut Rng::new(2))?;
        let parameters = model.parameters();
        parameters[0].assign(&[0.4, -0.25, 0.6, 0.3, -0.7, 0.45, 0.2, 0.8])?;
        parameters[1].assign(&[0.11, -0.22, 0.13, -0.04])?;
        let mut inputs = vec![x.clone()];
        inputs.extend(parameters);
        let y = model.multi_step(&x)?;
        check(key, y.clone(), &inputs)?;
        let mut model = model.with_noise(Default::default())?;
        model.load_colored_noise(&noise)?;
        let noisy = model.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
        check(&format!("noisy_{key}"), noisy.clone(), &inputs)?;
        let mut sgd = Sgd::new(model.trainable_parameters()?, 0.01)?;
        sgd.zero_grad();
        noisy.square()?.mean()?.backward()?;
        model.eval();
        assert_eq!(model.multi_step(&x)?.data(), y.data());
        let old = inputs[1].data();
        sgd.step()?;
        assert_ne!(old, inputs[1].data());
    }
    let model = Interaction::noisy_cuba(
        4,
        0.5,
        0.75,
        Default::default(),
        Default::default(),
        DType::F64,
    )?;
    model.load_colored_noise(&noise)?;
    check(
        "plain_cuba",
        model.multi_step(&x)?,
        std::slice::from_ref(&x),
    )?;
    assert_eq!(x.data(), before);
    Ok(())
}

#[test]
fn noisy_if_decoders_match_membrane_and_sigma_derivatives() -> Result<()> {
    let x = Tensor::parameter(
        (0..40).map(|i| ((i * 7 % 15) as f64 - 4.) / 10.).collect(),
        [5, 2, 4],
    )?;
    let noise = Tensor::new(
        (0..80).map(|i| ((i * 13 % 17) as f64 - 8.) / 7.).collect(),
        [2, 5, 8],
    )?
    .narrow(2, 0, 4)?;
    for (kind, key) in [
        (Decode::Sequence, "sequence"),
        (Decode::Max, "max"),
        (Decode::MaxAbs, "abs"),
        (Decode::Mean, "mean"),
        (Decode::Last, "last"),
    ] {
        let model = Interaction::noisy_non_spiking_if(4, kind, Default::default(), DType::F64)?;
        model.load_colored_noise(&noise)?;
        check(
            key,
            model.multi_step(&x)?,
            &[x.clone(), model.parameters()[0].clone()],
        )?;
    }
    Ok(())
}

#[test]
fn colored_noise_is_replayable_and_failed_calls_do_not_consume_segments() -> Result<()> {
    let mut model = Interaction::noisy_non_spiking_if(
        4,
        Decode::Sequence,
        NoiseConfig {
            beta: 1.5,
            seed: 4,
            ..Default::default()
        },
        DType::F32,
    )?;
    let x = Tensor::full(&[5, 2, 4], 0., DType::F32)?;
    model.reset_noise(2, 5)?;
    assert!(model.multi_step(&x.narrow(0, 0, 4)?).is_err());
    let y = model.multi_step(&x)?;
    let noise = model.get_colored_noise().unwrap();
    model.load_colored_noise(&noise)?;
    assert_eq!(y.data(), model.multi_step(&x)?.data());
    model.cancel_load();
    model.eval();
    assert_eq!(model.multi_step(&x)?.data(), x.data());
    model.train();
    assert_ne!(model.multi_step(&x)?.data(), y.data());
    assert!(model.multi_step(&x).is_err());
    let mut rng = Rng::new(7);
    for n in [1, 5, 8, 127] {
        let mut copy = rng.clone();
        let a = powerlaw_psd_gaussian(1., 3, n, 0., &mut rng)?;
        assert_eq!(
            a.data(),
            powerlaw_psd_gaussian(1., 3, n, 0., &mut copy)?.data()
        );
        assert_eq!(a.shape(), [3, n]);
    }
    let old = rng.snapshot();
    assert!(powerlaw_psd_gaussian(1., 4, 8, 0.6, &mut rng).is_err());
    assert_eq!(old, rng.snapshot());
    Ok(())
}
