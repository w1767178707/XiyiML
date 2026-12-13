use xiyiml::{
    DType, Result, Tensor,
    func::{self, FunctionalState},
    nn::{Module, StepMode},
    random::Rng,
    snn::{NeuronConfig, Reset, base::*, interaction::Decode, normalization::MpbnLif},
};
fn check(key: &str, y: Tensor, inputs: &[Tensor]) -> Result<()> {
    let line = include_str!("fixtures/snn_base.tsv")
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

fn input() -> Result<Tensor> {
    Tensor::parameter(
        (0..40).map(|i| ((i * 7 % 15) as f64 - 4.) / 10.).collect(),
        [5, 2, 4],
    )
}

#[test]
fn simple_adaptive_and_readouts_match_spikingjelly() -> Result<()> {
    let x = input()?;
    let config = NeuronConfig {
        reset: Reset::Hard(-0.2),
        ..Default::default()
    };
    let simple = BaseNode::simple(Integrate, config)?;
    check("simple", simple.multi_step(&x)?, std::slice::from_ref(&x))?;
    for (kind, key) in [
        (Decode::Mean, "mean-mem"),
        (Decode::Max, "max-mem"),
        (Decode::MaxAbs, "max-abs-mem"),
        (Decode::Last, "last-mem"),
    ] {
        let analog = BaseNode::non_spiking(Integrate, kind)?;
        check(
            key,
            analog.forward(&x.transpose(0, 1)?)?,
            std::slice::from_ref(&x),
        )?;
    }
    let mut node = BaseNode::adaptive(
        Integrate,
        Default::default(),
        AdaptiveConfig {
            a: 0.3,
            b: 0.12,
            ..Default::default()
        },
    )?;
    node.store_v_seq(true);
    let r = node.multi_step_with_state(&x, None)?;
    assert!(node.state().is_none());
    check(
        "adaptive",
        Tensor::stack(
            &[
                r.output.clone(),
                r.voltage_sequence.unwrap(),
                r.recovery_sequence.unwrap(),
            ],
            0,
        )?,
        std::slice::from_ref(&x),
    )?;
    let a = node.multi_step(&x.narrow(0, 0, 3)?)?;
    let b = node.multi_step(&x.narrow(0, 3, 2)?)?;
    assert_eq!(Tensor::concat(&[a, b], 0)?.data(), r.output.data());
    let saved = node.state().unwrap().voltage;
    assert!(node.single_step(&Tensor::new(vec![0.], [1])?).is_err());
    assert_eq!(node.state().unwrap().voltage.data(), saved.data());
    assert_eq!(node.v_seq()?.unwrap().shape(), [2, 2, 4]);
    node.detach_state();
    assert!(!node.state().unwrap().recovery.unwrap().requires_grad());
    node.reset();
    assert!(node.v_seq()?.is_none());
    Ok(())
}

#[test]
fn noisy_feedback_and_sigma_match_spikingjelly() -> Result<()> {
    let x = input()?;
    let noise = Tensor::new(
        (0..80).map(|i| ((i * 13 % 17) as f64 - 8.) / 7.).collect(),
        [2, 5, 8],
    )?;
    let mut rng = Rng::new(8);
    let cfg = NeuronConfig::default();
    let n = PopulationNode::noisy(
        Integrate,
        4,
        NeuronConfig {
            threshold: 0.5,
            ..cfg
        },
        Default::default(),
        DType::F64,
    )?;
    n.load_colored_noise(&noise)?;
    check("noisy", n.multi_step(&x)?, std::slice::from_ref(&x))?;
    let d = PopulationNode::noisy_non_spiking(
        Integrate,
        4,
        Decode::Mean,
        Default::default(),
        DType::F64,
    )?;
    d.load_colored_noise(&noise.narrow(2, 0, 4)?)?;
    check(
        "noisy_readout",
        d.multi_step(&x)?,
        &[x.clone(), d.parameters()[0].clone()],
    )?;
    for (key, n) in [
        (
            "ilc",
            PopulationNode::ilc(Integrate, 2, 2, cfg, DType::F64, &mut rng)?,
        ),
        (
            "noisy_ilc",
            PopulationNode::noisy_ilc(
                Integrate,
                [2, 2],
                cfg,
                Default::default(),
                DType::F64,
                &mut rng,
            )?,
        ),
    ] {
        let mut params = vec![x.clone()];
        params.extend(n.parameters());
        params[1].assign(&[0.4, -0.25, 0.6, 0.3, -0.7, 0.45, 0.2, 0.8])?;
        params[2].assign(&[0.11, -0.22, 0.13, -0.04])?;
        if key == "noisy_ilc" {
            n.load_colored_noise(&noise)?;
        }
        check(key, n.multi_step(&x)?, &params)?;
    }
    Ok(())
}

#[test]
fn functional_noise_does_not_advance_live_rng_or_queue() -> Result<()> {
    let x = input()?.transpose(0, 1)?;
    let n = PopulationNode::noisy_non_spiking(
        Integrate,
        4,
        Decode::Sequence,
        Default::default(),
        DType::F64,
    )?;
    let saved = n.rng_states();
    assert!(func::functional_call(&n, &Default::default(), &x, false).is_err());
    let r = func::functional_call_with_rng(&n, &Default::default(), &x, false, &saved)?;
    assert_eq!(saved, n.rng_states());
    assert!(n.get_colored_noise().is_none());
    assert_eq!(r.output.data(), n.forward(&x)?.data());
    assert_eq!(r.rng_states, n.rng_states());
    n.reset_noise(2, 5)?;
    let (y, b) = func::functional_call_with_buffers(&n, &Default::default(), &x, false)?;
    assert_eq!(b["noise_position"].data(), [1.]);
    assert_eq!(y.data(), n.forward(&x)?.data());
    n.forward(&x)?;
    assert!(n.forward(&x).is_err());
    Ok(())
}

#[test]
fn trainable_charge_with_functional_parameter_and_layouts() -> Result<()> {
    let x = input()?;
    let mut node = BaseNode::non_spiking(
        LeakyCharge::new(2., true, 0., DType::F64)?,
        Decode::Sequence,
    )?;
    let y = node.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
    node.set_step_mode(StepMode::TimeLast);
    assert_eq!(
        y.data(),
        node.forward(&x.movedim(&[0], &[-1])?)?
            .movedim(&[-1], &[0])?
            .data()
    );
    node.set_step_mode(StepMode::TimeMajor);
    let p = Tensor::parameter(vec![0.6], [])?;
    let out = func::functional_call(
        &node,
        &[("charge.logit".into(), p.clone())].into(),
        &x,
        true,
    )?;
    assert_ne!(out.data(), y.data());
    assert_ne!(
        out.square()?.sum()?.gradients(&[p], None, false)?[0].data(),
        [0.]
    );
    assert_eq!(node.parameters()[0].data(), [0.]);
    Ok(())
}

#[derive(Debug)]
struct Half;
impl Charge for Half {
    fn charge(
        &self,
        x: &Tensor,
        v: &Tensor,
        _: Option<&Tensor>,
        _: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        v.scale(0.5)?.add(x)
    }
}
#[test]
fn custom_mpbn_charge_matches_lif_before_and_after_folding() -> Result<()> {
    let x = input()?;
    let mut a = MpbnBaseNode::new(Half, 4, Default::default())?;
    let mut b = MpbnLif::new(4, Default::default())?;
    let (ya, va) = a.multi_step_trace(&x, None)?;
    let (yb, vb) = b.multi_step_trace(&x, None)?;
    assert_eq!(ya.data(), yb.data());
    assert_eq!(va.data(), vb.data());
    a.eval();
    b.eval();
    a.fold_threshold(false, false)?;
    b.fold_threshold(false, false)?;
    assert_eq!(a.multi_step(&x)?.data(), b.multi_step(&x)?.data());
    Ok(())
}
