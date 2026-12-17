use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    random::Rng,
    snn::{
        DiscreteNeuron, Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate,
        encoding::{PopulationEncoder, PopulationMode},
        functional::multi_level_spike_count,
        temporal::{GateConfig, GatedLif, Psn},
    },
};

fn row(name: &str) -> Vec<Vec<f64>> {
    let line = include_str!("fixtures/snn_discrete.tsv")
        .lines()
        .find(|l| l.split_once('\t').unwrap().0 == name)
        .unwrap();
    line.split('\t')
        .skip(1)
        .map(|v| v.split(',').map(|z| z.parse().unwrap()).collect())
        .collect()
}
fn close(a: &[f64], b: &[f64], name: &str) {
    assert_eq!(a.len(), b.len(), "{name}");
    for (j, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() < 1e-9 * (1. + b.abs()),
            "{name}[{j}] {a} vs {b}"
        )
    }
}
fn weighted(x: &Tensor) -> Result<Tensor> {
    x.mul(&Tensor::new(
        (1..=x.numel()).map(|i| i as f64).collect(),
        x.shape(),
    )?)?
    .sum()
}
fn trajectory<const N: usize>(name: &str, cell: DiscreteNeuron<N>) -> Result<()> {
    let r = row(name);
    let x = Tensor::parameter(r[0].clone(), [6, 2])?;
    let (y, v) = cell.multi_step_trace(&x, None)?;
    close(&y.data(), &r[1], name);
    close(&v[0].data(), &r[2], name);
    let mut loss = weighted(&y)?.add(&weighted(&v[0])?.scale(0.125)?)?;
    if let Some(aux) = v.get(1) {
        close(&aux.data(), &r[3], name);
        loss = loss.add(&weighted(aux)?.scale(0.25)?)?;
    }
    loss.backward()?;
    close(&x.grad().unwrap(), &r[4], name);
    for (i, p) in cell.parameters().iter().enumerate() {
        close(&p.grad().unwrap(), &r[5 + i], name)
    }
    assert!(cell.state().is_none());
    let ys = cell.single_step(&x.select(0, 0)?)?.unsqueeze(0)?;
    let zs = cell.multi_step(&x.narrow(0, 1, 5)?)?;
    close(&Tensor::concat(&[ys, zs], 0)?.data(), &r[1], name);
    let prev = cell.voltage().unwrap().data();
    assert!(cell.single_step(&Tensor::zeros(&[3])?).is_err());
    assert!(
        cell.single_step(&Tensor::new(vec![0., f64::NAN], [2])?)
            .is_err()
    );
    assert_eq!(cell.voltage().unwrap().data(), prev);
    cell.detach_state();
    assert!(cell.state().unwrap().iter().all(|z| !z.requires_grad()));
    cell.reset();
    let layer = SpikingLayer::sequence(cell);
    close(
        &layer.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?.data(),
        &r[1],
        name,
    );
    Ok(())
}
#[test]
fn discrete_firing_reset_and_gradients_match_reference() -> Result<()> {
    let cfg = NeuronConfig::default();
    let soft = NeuronConfig {
        reset: Reset::Soft,
        ..cfg
    };
    trajectory(
        "ternary_if",
        Neuron::ternary_if(NeuronConfig {
            reset: Reset::Hard(0.125),
            ..cfg
        })?,
    )?;
    trajectory(
        "ternary_lif",
        Neuron::ternary_lif(
            2.5,
            true,
            NeuronConfig {
                detach_reset: true,
                ..soft
            },
        )?,
    )?;
    trajectory("half", Neuron::half_threshold_if(1., cfg.surrogate, false)?)?;
    trajectory("nonspiking_if", Neuron::non_spiking_if()?)?;
    trajectory("nonspiking_lif", Neuron::non_spiking_lif(2.5)?)?;
    trajectory(
        "aware",
        Neuron::activation_aware_if(
            Tensor::parameter(vec![0.9, 0.85], [2])?,
            Tensor::parameter(vec![0.15, -0.2], [2])?,
            -1,
            Reset::Soft,
            cfg.surrogate,
            false,
        )?,
    )?;
    trajectory("ilif", Neuron::ilif(2.5, 1., 3, None, false)?)
}
#[test]
fn coupled_membrane_states_gradients_and_chunking_match_reference() -> Result<()> {
    let cfg = NeuronConfig::default();
    let soft = NeuronConfig {
        reset: Reset::Soft,
        ..cfg
    };
    trajectory("cuba", Neuron::cuba_lif(0.5, 0.75, cfg)?)?;
    trajectory("clif", Neuron::clif(2., 1., Surrogate::Rect { alpha: 1. })?)?;
    trajectory("raf", Neuron::raf(-0.2, 1.1, 0.7, soft)?)?;
    trajectory("alif", Neuron::alif(2.5, false, 0.8, 0.4, soft)?)
}
#[test]
fn signed_counts_surrogates_and_invalid_coefficients() -> Result<()> {
    for (name, sg) in [
        ("super", Surrogate::SuperSpike { alpha: 2. }),
        ("rect", Surrogate::Rect { alpha: 1. }),
        ("pass", Surrogate::DeterministicPass),
    ] {
        let r = row(name);
        let x = Tensor::parameter(r[0].clone(), [7])?;
        let y = sg.spike(&x)?;
        close(&y.data(), &r[1], name);
        weighted(&y)?.backward()?;
        close(&x.grad().unwrap(), &r[2], name);
        assert!(sg.primitive(&x)?.data().iter().all(|v| v.is_finite()));
        close(
            &sg.derivative(&x)?
                .mul(&Tensor::new((1..=7).map(f64::from).collect(), [7])?)?
                .data(),
            &r[2],
            name,
        );
    }
    let x = Tensor::parameter(vec![-1., -0.25, 0., 0.5, 1.5, 2.5, 3.5, 4.], [8])?;
    let y = multi_level_spike_count(&x, 3, Some((-0.25, 3.5)))?;
    assert_eq!(y.data(), [0., 0., 0., 0., 2., 2., 3., 3.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0., 1., 1., 1., 1., 1., 1., 0.]);
    assert!(Neuron::cuba_lif(-1., 0., Default::default()).is_err());
    assert!(Neuron::raf(0., 1., 0.1, Default::default()).is_err());
    assert!(Neuron::ilif(1., 1., 0, None, false).is_err());
    assert!(multi_level_spike_count(&x.to_dtype(DType::F16)?, 2049, None).is_err());
    Ok(())
}

#[test]
fn detached_f32_counts_match_tracked_rounding_and_reject_nonfinite_lanes() -> Result<()> {
    let mut values = (0..35).map(|i| i as f32 * 0.5 - 1.).collect::<Vec<_>>();
    values[16] = -0.;
    values[17] = 16_777_215.;
    let input = Tensor::from_f32_values(values.clone(), vec![5, 7])?;
    input.set_requires_grad(true)?;
    for maximum in [4, 1 << 24] {
        let counts = multi_level_spike_count(&input.detach(), maximum, None)?;
        let tracked = multi_level_spike_count(&input, maximum, None)?;
        assert_eq!(counts.dtype(), DType::F32);
        assert_eq!(counts.data_f32_bits()?, tracked.data_f32_bits()?);
    }
    for (index, value) in [(0, f32::NAN), (31, f32::INFINITY), (34, f32::NEG_INFINITY)] {
        let mut corrupt = values.clone();
        corrupt[index] = value;
        let x = Tensor::from_f32_values(corrupt, vec![5, 7])?;
        assert!(multi_level_spike_count(&x, 4, None).is_err());
    }
    Ok(())
}

fn parameters(name: &str, net: &dyn Module) -> Result<Tensor> {
    let r = row(name);
    let x = Tensor::parameter(r[0].clone(), [1, 6, 2])?;
    let ps = net.parameters();
    for (p, v) in ps.iter().zip(&r[3..]) {
        p.assign(v)?;
    }
    let y = net.forward(&x)?;
    close(&y.data(), &r[1], name);
    weighted(&y)?.backward()?;
    close(&x.grad().unwrap(), &r[2], name);
    for (p, v) in ps.iter().zip(&r[3 + ps.len()..]) {
        close(&p.grad().unwrap(), v, name)
    }
    x.transpose(0, 1)
}

#[test]
fn temporal_projections_match_cpu_and_only_stream_when_causal() -> Result<()> {
    let mut rng = Rng::new(8);
    let sg = Surrogate::ATan { alpha: 2. };
    for (name, model, causal) in [
        ("psn", Psn::new(6, sg, &mut rng)?, false),
        ("masked", Psn::masked(6, 3, 1., sg, &mut rng)?, true),
        ("relaxed", Psn::masked(6, 3, 0.4, sg, &mut rng)?, false),
        ("sliding", Psn::sliding(3, sg)?, true),
    ] {
        let x = parameters(name, &model)?;
        if causal {
            let a = model.multi_step(&x.narrow(0, 0, 2)?)?;
            let b = model.single_step(&x.select(0, 2)?)?.unsqueeze(0)?;
            let c = model.multi_step(&x.narrow(0, 3, 3)?)?;
            close(&Tensor::concat(&[a, b, c], 0)?.data(), &row(name)[1], name);
            model.detach_state();
            assert!(!model.state().unwrap().history.unwrap().requires_grad());
            if name == "masked" {
                assert!(model.single_step(&x.select(0, 0)?).is_err());
            }
            assert_eq!(model.state().unwrap().position, 6);
            model.reset();
        } else {
            assert!(model.single_step(&x.select(0, 0)?).is_err());
            assert!(model.state().is_none());
        }
    }
    Ok(())
}
#[test]
fn gated_lif_matches_cpu_and_channel_axes() -> Result<()> {
    let cfg = GateConfig {
        channels: Some(2),
        ..Default::default()
    };
    let model = GatedLif::new(6, cfg, &mut Rng::new(1))?;
    let x = parameters("gated", &model)?;
    let x = x.unsqueeze(3)?.expand(&[6, 1, 2, 3])?;
    let (y, state) = model.multi_step_with_state(&x.narrow(0, 0, 2)?, None)?;
    let (z, state) = model.multi_step_with_state(&x.narrow(0, 2, 4)?, Some(&state))?;
    close(
        &Tensor::concat(&[y, z], 0)?.select(3, 1)?.data(),
        &row("gated")[1],
        "split",
    );
    assert!(model.multi_step_with_state(&x, Some(&state)).is_err());
    Ok(())
}
#[test]
fn population_codes_parameters_and_rng_are_reproducible() -> Result<()> {
    let mk = |mode| PopulationEncoder::new(2, 3, 5, (-1., 1.), 0.55, mode, 13);
    for (name, mode) in [
        ("pop", PopulationMode::Analog),
        ("det", PopulationMode::Deterministic),
    ] {
        let r = row(name);
        let x = Tensor::parameter(r[0].clone(), [2, 2])?;
        let enc = mk(mode)?;
        let y = enc.encode(&x)?;
        close(&y.data(), &r[1], name);
        weighted(&y)?.backward()?;
        for (p, v) in [&x, &enc.mean, &enc.std].into_iter().zip(&r[2..]) {
            close(&p.grad().unwrap(), v, name)
        }
    }
    let enc = mk(PopulationMode::Poisson)?;
    let x = Tensor::parameter(row("pop")[0].clone(), [2, 2])?;
    let state = enc.rng_states();
    let y = enc.encode(&x)?;
    enc.load_rng_states(&state)?;
    assert_eq!(y.data(), enc.encode(&x)?.data());
    weighted(&y)?.backward()?;
    close(&x.grad().unwrap(), &row("pop")[2], "poisson pass");
    Ok(())
}

#[test]
fn count_slots_preserve_values_and_mean_gradient() -> Result<()> {
    use xiyiml::snn::functional::{spike_count_to_binary, temporal_bin_sum};
    let x = Tensor::parameter(vec![0., 2., 3., 1.], [2, 2])?;
    let bits = spike_count_to_binary(&x, 3)?;
    assert_eq!(bits.shape(), [6, 2]);
    assert_eq!(
        bits.data(),
        [0., 1., 0., 1., 0., 0., 1., 1., 1., 0., 1., 0.]
    );
    assert_eq!(temporal_bin_sum(&bits, 3)?.data(), x.data());
    assert_eq!(temporal_bin_sum(&bits, 4)?.data(), [1., 3., 2., 0.]);
    assert!(temporal_bin_sum(&bits, 0).is_err());
    weighted(&bits)?.backward()?;
    assert_eq!(x.grad().unwrap(), [3., 4., 9., 10.]);
    Ok(())
}
#[test]
fn online_lif_traces_drive_gradients_and_commit_once_or_each_step() -> Result<()> {
    use xiyiml::{
        nn::Linear,
        optim::Sgd,
        snn::online::{OnlineLif, ottt},
    };
    for online in [true, false] {
        let cell = OnlineLif::ottt(
            2.,
            false,
            NeuronConfig {
                reset: Reset::Soft,
                detach_reset: true,
                ..Default::default()
            },
        )?;
        let layer = Linear::new(1, 1, false, &mut Rng::new(3))?;
        layer.weight.assign(&[1.])?;
        let mut opt = Sgd::new(layer.parameters(), 0.1)?;
        let x = Tensor::parameter(vec![1., 0., 1.], [3, 1, 1])?;
        let target = Tensor::zeros(&[3, 1, 1])?;
        let mut s = None;
        let (loss, out) = ottt(
            &mut opt,
            &x,
            &target,
            &mut s,
            online,
            |x, target, previous| {
                let (pair, next) = cell.step(x, previous)?;
                let y = pair.project(&layer)?;
                Ok((y.sub(target)?.sum()?, y, next))
            },
        )?;
        let last = if online { 0.85 } else { 1. };
        close(&out.data(), &[1., 0., last], "online voltage");
        close(&[loss], &[1. + last], "online loss");
        close(&layer.weight.data(), &[0.725], "online update");
        let h = s.unwrap();
        assert_eq!(h.trace.unwrap().data(), [1.25]);
        assert!(!h.voltage.requires_grad() && !out.requires_grad());
    }
    let cell = OnlineLif::sltt(2., false, Default::default())?;
    let x = Tensor::parameter(vec![1.1], [1, 1])?;
    let y = Tensor::parameter(vec![0.25], [1, 1])?;
    let (_, v) = cell.step(&x, None)?;
    let (spikes, v) = cell.step(&y, Some(&v))?;
    assert!(v.trace.is_none());
    spikes.spike.sum()?.backward()?;
    assert!(x.grad().is_none());
    assert!(y.grad().unwrap()[0] > 0.);
    Ok(())
}
#[test]
fn fused_rnn_first_and_higher_derivatives_agree_with_tape() -> Result<()> {
    use xiyiml::snn::rnn::{RnnConfig, RnnKind, SpikingRnn};
    for kind in [RnnKind::Vanilla, RnnKind::Gru, RnnKind::Lstm] {
        let net = SpikingRnn::new(
            kind,
            2,
            3,
            RnnConfig {
                candidate: Some(Surrogate::ATan { alpha: 1.2 }),
                ..Default::default()
            },
            &mut Rng::new(18),
        )?;
        let x = Tensor::parameter(row("half")[0].clone(), [2, 3, 2])?;
        let cost = weighted(&net.forward(&x)?)?;
        let mut ps = net.parameters();
        ps.push(x.clone());
        let direct = cost.gradients(&ps, None, false)?;
        let tape = cost.gradients(&ps, None, true)?;
        for (a, b) in direct.iter().zip(&tape) {
            close(&a.data(), &b.data(), "gate vjp")
        }
        let curvature = tape.last().unwrap().sum()?.gradients(&[x], None, false)?;
        assert!(curvature[0].data().iter().all(|v| v.is_finite()));
        assert!(curvature[0].data().iter().any(|v| v.abs() > 1e-12));
    }
    Ok(())
}

#[test]
fn detached_slot_coding_matches_tracked_counts() -> Result<()> {
    use xiyiml::snn::functional::SpikeCoding;
    let levels = SpikeCoding::MultiLevel {
        maximum: 4,
        window: Some((-0.25, 3.75)),
    };
    let binary = SpikeCoding::ToBinary { slots: 3 };
    let x = Tensor::from_f32_values(
        vec![-1., -0., 0.5, 1.5, 2.5, 3.5, 4., 5., -0.5, 0.25],
        vec![2, 5],
    )?
    .transpose(0, 1)?;
    assert_eq!(
        levels.forward(&x)?.data(),
        [0., 4., 0., 4., 0., 4., 2., 0., 2., 0.]
    );
    for transform in [
        levels,
        binary,
        SpikeCoding::BinSum { slots: 3 },
        SpikeCoding::BinSum { slots: usize::MAX },
    ] {
        let fast = transform.forward(&x)?;
        x.set_requires_grad(true)?;
        let tracked = transform.forward(&x)?;
        assert_eq!(fast.shape(), tracked.shape());
        assert_eq!(fast.data(), tracked.data());
        x.set_requires_grad(false)?;
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad = Tensor::from_f32_values(vec![value], vec![1])?;
        assert!(levels.forward(&bad).is_err());
        assert!(binary.forward(&bad).is_err());
    }
    Ok(())
}
