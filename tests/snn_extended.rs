use xiyiml::{
    DType, Result, Tensor, func,
    nn::{Criterion, Module},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    snn::{
        AnalogActivation, Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate,
        TemporalCrossEntropy, encoding::*, functional::*, rnn::*,
    },
};
fn row(name: &str) -> Vec<Vec<f64>> {
    let line = include_str!("fixtures/snn_extended.tsv")
        .lines()
        .find(|l| l.split('\t').next() == Some(name))
        .unwrap();
    line.split('\t')
        .skip(1)
        .map(|f| f.split(',').map(|x| x.parse().unwrap()).collect())
        .collect()
}
fn close(y: &Tensor, values: &[f64]) {
    assert_eq!(y.numel(), values.len());
    for (i, (&a, &b)) in y.data().iter().zip(values).enumerate() {
        assert!((a - b).abs() < 1e-10 * (1. + b.abs()), "{i}: {a} vs {b}");
    }
}

#[test]
fn encoders_match_cpu_reference_and_resume() -> Result<()> {
    for (name, encoder) in [
        ("latency_linear", Latency::Linear),
        ("latency_log", Latency::Logarithmic),
    ] {
        let r = row(name);
        let x = Tensor::new(r[0].clone(), [7])?;
        let spikes = encoder.encode(&x, 7)?;
        close(&spikes, &r[1]);
        close(&spikes.sum_dim(0, false)?, &[1.; 7]);
        assert_eq!(encoder.encode(&x, 1)?.data(), vec![1.; 7]);
    }
    let binary = row("phase");
    let phase = weighted_phase(&Tensor::new(binary[0].clone(), [6])?, 3)?;
    close(&phase, &binary[1]);
    close(&decode_phase(&phase)?, &[0., 0., 0.25, 0.5, 0.75, 0.875]);
    assert!(weighted_phase(&Tensor::scalar(1.), 3).is_err());
    assert!(
        Latency::Linear
            .encode(&Tensor::scalar(f64::NAN), 4)
            .is_err()
    );
    let x = Tensor::new(vec![0., 0.25, 1.], [3])?;
    let mut rng = PoissonEncoder::new(2026);
    let start = rng.state();
    assert!(rng.encode(&Tensor::scalar(3.), 1).is_err());
    assert_eq!(start, rng.state());
    let all = rng.encode(&x, 17)?;
    rng.restore(&start)?;
    let chunks = Tensor::concat(&[rng.encode(&x, 4)?, rng.encode(&x, 13)?], 0)?;
    assert_eq!(chunks.data(), all.data());
    close(&all.select(1, 0)?, &[0.; 17]);
    close(&all.select(1, 2)?, &[1.; 17]);
    close(&rng.rates(&Tensor::scalar(0.), 1e-3, 3)?, &[0.; 3]);
    let pulse = Tensor::parameter(vec![1., 0., 0.], [3])?;
    let mut source = PeriodicEncoder::new(pulse.clone())?;
    assert_eq!(source.single_step()?.item()?, 1.);
    let y = source.multi_step(5)?;
    close(&y, &[0., 0., 1., 0., 0.]);
    y.sum()?.backward()?;
    assert_eq!(pulse.grad().unwrap(), [1., 2., 2.]);
    let x = Tensor::new(vec![0.7, 0.7, -0.2, -2.8, 0.75], [5])?;
    let (a, r) = sigma_delta(&x.narrow(0, 0, 2)?, 1., None)?;
    let (b, last) = sigma_delta(&x.narrow(0, 2, 3)?, 1., Some(&r))?;
    let full = sigma_delta(&x, 1., None)?;
    assert_eq!(Tensor::concat(&[a, b], 0)?.data(), full.0.data());
    assert_eq!(last.data(), full.1.data());
    Ok(())
}

#[test]
fn every_surrogate_supports_analytic_and_graph_gradients() -> Result<()> {
    use Surrogate::*;
    let rules = [
        Sigmoid { alpha: 2. },
        ATan { alpha: 2. },
        PiecewiseQuadratic { alpha: 2. },
        PiecewiseExp { alpha: 2. },
        SoftSign { alpha: 2. },
        NonzeroSignLogAbs { alpha: 2. },
        Erf { alpha: 2. },
        PiecewiseLeakyRelu {
            width: 0.8,
            leak: 0.05,
        },
        SquarewaveFourier {
            terms: 3,
            period: 8.,
        },
        S2nn {
            alpha: 2.,
            beta: 0.9,
        },
        QPseudoSpike { alpha: 2. },
        LeakyKRelu { leak: 0.1, k: 1.3 },
        FakeNumericalGradient { alpha: 0.7 },
        LogTailedRelu { alpha: 0.1 },
    ];
    for (i, rule) in rules.into_iter().enumerate() {
        let r = row(&format!("slope{i}"));
        let x = Tensor::parameter(r[0].clone(), [8])?;
        let y = rule.spike(&x)?;
        close(&y, &r[1]);
        let g = y.sum()?.gradients(std::slice::from_ref(&x), None, true)?;
        close(&g[0], &r[2]);
        y.sum()?.backward()?;
        close(&Tensor::new(x.grad().unwrap(), [8])?, &r[2]);
        let gg = g[0]
            .sum()?
            .gradients_with_zeros(std::slice::from_ref(&x), None, false)?;
        assert!(gg[0].data().iter().all(|x| x.is_finite()), "{rule:?}");
        let y = rule.primitive(&x)?;
        assert!(y.data().iter().all(|x| x.is_finite()));
        let soft = y.sum()?.gradients(std::slice::from_ref(&x), None, false)?;
        assert!(soft[0].data().iter().all(|x| x.is_finite()));
    }
    assert!(
        QPseudoSpike { alpha: 1. }
            .spike(&Tensor::scalar(1.))
            .is_err()
    );
    assert!(
        SquarewaveFourier {
            terms: 0,
            period: 1.
        }
        .derivative(&Tensor::scalar(1.))
        .is_err()
    );
    Ok(())
}

#[test]
fn extended_lif_matches_trajectory_membrane_and_synaptic_gradients() -> Result<()> {
    for name in ["klif", "liaf"] {
        for decay in [false, true] {
            for mode in [false, true] {
                let r = row(&format!("{name}{}{}", decay as usize, mode as usize));
                let cfg = NeuronConfig {
                    threshold: 0.9,
                    reset: Reset::Hard(0.1),
                    surrogate: Surrogate::ATan { alpha: 2. },
                    ..Default::default()
                };
                let cell = if name == "klif" {
                    let cell = Neuron::klif(2.5, decay, mode, cfg, DType::F64)?;
                    cell.k().unwrap().assign(&[1.25])?;
                    cell
                } else {
                    Neuron::liaf(2.5, decay, mode, AnalogActivation::Tanh, cfg)?
                };
                let x = Tensor::parameter(r[0].clone(), [5, 2])?;
                let (y, trace) = cell.multi_step_trace(&x, None)?;
                close(&y, &r[1]);
                close(&trace, &r[2]);
                let seed = Tensor::new((1..=10).map(f64::from).collect(), [5, 2])?;
                y.mul(&seed)?
                    .sum()?
                    .add(&trace.square()?.sum()?.scale(0.125)?)?
                    .backward()?;
                close(&Tensor::new(x.grad().unwrap(), [5, 2])?, &r[3]);
                if let Some(w) = cell.k() {
                    close(&Tensor::new(w.grad().unwrap(), [])?, &r[4]);
                }
                let frame = cell.single_step(&x.select(0, 0)?)?.unsqueeze(0)?;
                let rest = cell.multi_step(&x.narrow(0, 1, 4)?)?;
                close(&Tensor::concat(&[frame, rest], 0)?, &r[1]);
                cell.detach_state();
                assert!(!cell.voltage().unwrap().requires_grad());
                cell.reset();
                close(
                    &SpikingLayer::sequence(cell)
                        .forward(&x.transpose(0, 1)?)?
                        .transpose(0, 1)?,
                    &r[1],
                );
            }
        }
    }
    Ok(())
}

#[test]
fn spiking_recurrence_matches_three_spikingjelly_cells() -> Result<()> {
    for (i, kind) in [RnnKind::Vanilla, RnnKind::Gru, RnnKind::Lstm]
        .into_iter()
        .enumerate()
    {
        let mut r = row(&format!("rnn{i}")).into_iter();
        let model = SpikingRnn::new(kind, 3, 2, Default::default(), &mut Rng::new(1))?;
        let x = Tensor::parameter(r.next().unwrap(), [5, 2, 3])?;
        let h = Tensor::parameter(r.next().unwrap(), [1, 2, 2])?;
        let mut args = vec![x.clone(), h.clone()];
        let c = if kind == RnnKind::Lstm {
            let v = Tensor::parameter(r.next().unwrap(), [1, 2, 2])?;
            args.push(v.clone());
            Some(v)
        } else {
            None
        };
        let initial = RnnState { hidden: h, cell: c };
        for p in model.parameters() {
            p.assign(&r.next().unwrap())?;
            args.push(p);
        }
        let (y, state) = model.multi_step_with_state(&x, Some(&initial))?;
        close(&y, &r.next().unwrap());
        close(&state.hidden, &r.next().unwrap());
        let mut loss = y
            .mul(&Tensor::new((1..=20).map(f64::from).collect(), [5, 2, 2])?)?
            .sum()?;
        if let Some(c) = state.cell {
            close(&c, &r.next().unwrap());
            loss = loss.add(&c.sum()?.scale(0.25)?)?;
        }
        for g in loss.gradients(&args, None, false)? {
            close(&g, &r.next().unwrap());
        }
        assert!(r.next().is_none());
        let stream = Tensor::concat(
            &[
                model.multi_step(&x.narrow(0, 0, 2)?)?,
                model.multi_step(&x.narrow(0, 2, 3)?)?,
            ],
            0,
        )?;
        close(&stream, &model.multi_step_with_state(&x, None)?.0.data());
        model.detach_state();
        assert!(!model.state().unwrap().hidden.requires_grad());
        model.reset();
    }
    Ok(())
}

#[test]
fn stacked_bidirectional_spiking_rnn_trains_with_functional_state() -> Result<()> {
    let model = SpikingRnn::new(
        RnnKind::Lstm,
        3,
        4,
        RnnConfig {
            layers: 2,
            bidirectional: true,
            candidate: Some(Surrogate::ATan { alpha: 2. }),
            ..Default::default()
        },
        &mut Rng::new(19),
    )?;
    let x = Tensor::ones(&[2, 5, 3])?;
    let (y, state) = model.multi_step_with_state(&x.transpose(0, 1)?, None)?;
    assert_eq!(y.shape(), [5, 2, 8]);
    assert_eq!(state.hidden.shape(), [4, 2, 4]);
    assert!(model.multi_step(&x).is_err());
    let params = model.named_parameters().into_iter().collect();
    let out = func::functional_call(&model, &params, &x, true)?;
    close(&out, &y.transpose(0, 1)?.data());
    let mut opt = Adam::new(model.trainable_parameters()?, 0.001)?;
    let before = model.parameters()[0].data();
    out.sum()?.backward()?;
    opt.step()?;
    assert_ne!(before, model.parameters()[0].data());
    Ok(())
}

#[test]
fn first_event_rate_and_similarity_match_references() -> Result<()> {
    let equal = Tensor::full(&[1, 2], 1., DType::F32)?;
    assert!(
        spike_similar_loss(
            &equal,
            &Tensor::ones(&[1, 1])?,
            Kernel::Linear,
            SimilarityLoss::Bce
        )?
        .item()?
        .is_finite()
    );
    let x = Tensor::new(vec![1., 0., 1., 0., 0., 0., 0., 1., 1.], [3, 3])?;
    assert_eq!(first_spike_time(&x, -1, -1)?.data_i64()?, [0, -1, 1]);
    assert_eq!(first_spike_time(&x, 0, -1)?.data_i64()?, [0, 2, 0]);
    assert_eq!(
        first_spike_index(&x, -1)?
            .data_bool()?
            .iter()
            .filter(|&&x| x)
            .count(),
        2
    );
    let labels = Tensor::from_i64(vec![0, 1], [2])?;
    let codes = redundant_one_hot(&labels, 2, 2)?;
    close(&codes, &[1., 1., 0., 0., 0., 0., 1., 1.]);
    close(
        &threshold_margin(&codes, true, 1., 0.5, 1.25)?,
        &[1.25, 1.25, 0.5, 0.5, 0.5, 0.5, 1.25, 1.25],
    );
    let rate = RateMse {
        layout: TemporalCrossEntropy::BatchFirst,
        on: 1.,
        off: 0.,
    };
    assert_eq!(
        rate.forward(&codes.reshape(&[2, 2, 2])?.transpose(1, 2)?, &labels)?
            .item()?,
        0.
    );
    for (name, kernel) in [
        ("linear", Kernel::Linear),
        ("polynomial", Kernel::Polynomial(2)),
        ("sigmoid", Kernel::Sigmoid(0.8)),
        ("gaussian", Kernel::Gaussian(1.4)),
    ] {
        let r = row(name);
        let x = Tensor::parameter(r[0].clone(), [3, 2, 2])?;
        let y = spike_similar_loss(
            &x,
            &Tensor::new(r[1].clone(), [3, 2])?,
            kernel,
            SimilarityLoss::Mse,
        )?;
        close(&y, &r[2]);
        y.backward()?;
        close(&Tensor::new(x.grad().unwrap(), [3, 4])?, &r[3]);
    }
    let cell = Neuron::lif(2., true, Default::default())?;
    let (y, v) = chunk_forward(&x, 2, None, |f, s| cell.multi_step_with_state(f, s), |s| s)?;
    let (all, trace) = no_grad(|| cell.multi_step_trace(&x, None))?;
    close(&y, &all.data());
    close(&v, &trace.select(0, 2)?.data());
    Ok(())
}

#[test]
fn traces_and_streams_reject_malformed_state_without_mutation() -> Result<()> {
    let cell = Neuron::parametric_if(2., NeuronConfig::default(), DType::F64)?;
    let x = Tensor::new(vec![0.6, 0.15], [2])?;
    let (out, trace) = cell.multi_step_trace(&x, None)?;
    let (spikes, v) = cell.multi_step_with_state(&x, None)?;
    close(&out, &spikes.data());
    close(&trace.select(0, 1)?, &v.data());
    out.sum()?.backward()?;
    assert!(cell.w().unwrap().grad().unwrap()[0].abs() > 0.);
    assert!(
        cell.multi_step_trace(&Tensor::zeros(&[2, 0])?, None)
            .is_err()
    );
    let rnn = SpikingRnn::new(RnnKind::Lstm, 2, 2, Default::default(), &mut Rng::new(3))?;
    let x = Tensor::ones(&[1, 2])?;
    rnn.single_step(&x)?;
    let before = rnn.state().unwrap();
    assert!(
        rnn.single_step(&Tensor::full(&[1, 2], f64::NAN, DType::F64)?)
            .is_err()
    );
    close(&rnn.state().unwrap().hidden, &before.hidden.data());
    let invalid = RnnState {
        cell: None,
        hidden: before.hidden,
    };
    assert!(rnn.single_step_with_state(&x, Some(&invalid)).is_err());
    Ok(())
}

#[test]
fn normalized_piecewise_and_fourier_match_spikingjelly_2_1() -> Result<()> {
    let rule = Surrogate::NormalizedPiecewiseLeakyRelu {
        width: 0.25,
        leak: -0.125,
    };
    let x = Tensor::parameter(vec![-0.5, -0.25, -0.125, 0., 0.125, 0.25, 0.5], [7])?;
    let slopes = [-0.125, -0.125, 2., 2., 2., -0.125, -0.125];
    close(&rule.derivative(&x)?, &slopes);
    rule.spike(&x)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap().as_slice(), slopes);
    close(
        &rule.primitive(&x)?,
        &[0.03125, 0., 0.25, 0.5, 0.75, 1., 0.96875],
    );
    assert_eq!(
        Surrogate::squarewave_fourier_series(4, 4.)?,
        Surrogate::SquarewaveFourier {
            terms: 3,
            period: 4.
        }
    );
    assert!(Surrogate::squarewave_fourier_series(1, 4.).is_err());
    assert!(Surrogate::squarewave_fourier_series(4, 0.).is_err());
    Ok(())
}
