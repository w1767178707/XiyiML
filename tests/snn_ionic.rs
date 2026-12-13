use xiyiml::{
    DType, Result, Tensor, no_grad,
    optim::{Optimizer, Sgd},
    snn::{
        HhConfig, HindmarshRoseConfig, Model, MorrisLecarConfig, MorrisLecarFullConfig, Neuron,
        Solver, StatefulNeuron, Surrogate, WangBuzsakiConfig,
    },
};

#[path = "support/snn.rs"]
mod support;

fn close(case: &str, actual: &[f64], reference: &[f64], tol: f64) {
    assert_eq!(actual.len(), reference.len());
    for (i, (&x, &target)) in actual.iter().zip(reference).enumerate() {
        assert!(
            (x - target).abs() <= tol * (1. + target.abs()),
            "{case}[{i}] {x} vs {target}"
        );
    }
}

fn check_model<M: Model<N>, const N: usize>(
    name: &str,
    neuron: StatefulNeuron<M, N>,
    names: [&str; N],
) -> Result<()> {
    let fixture = support::fixture(include_str!("fixtures/snn_ionic.tsv"));
    let trace = &fixture[name];
    let len = trace[0][0] as usize;
    let period = trace[0][2] as usize;
    let active = trace[0][3] as usize;
    let input = Tensor::new(
        (0..len)
            .map(|i| if i % period < active { trace[0][1] } else { 0. })
            .collect(),
        [len],
    )?;
    let (spikes, states) = neuron.multi_step_trace(&input, None)?;
    assert_eq!(neuron.state_names(), names);
    let mut expected = vec![0.; len];
    for &index in &trace[1] {
        expected[index as usize] = 1.;
    }
    assert_eq!(spikes.data(), expected, "{name} firing frames");
    let states = states.map(|v| v.data());
    for (&step, snapshot) in trace[2].iter().zip(trace[3].as_chunks::<N>().0) {
        let index = step as usize - 1;
        let values: [f64; N] = std::array::from_fn(|j| states[j][index]);
        close(name, &values, snapshot, 1e-9);
    }
    assert_eq!(trace[2].len() * N, trace[3].len());
    assert!(neuron.state().is_none());
    let split = trace[1][0] as usize + 1;
    let first = neuron.multi_step(&input.narrow(0, 0, split)?)?;
    assert!(neuron.voltage().unwrap().item()? >= 0.);
    let second = neuron.multi_step(&input.narrow(0, split, len - split)?)?;
    assert_eq!([first.data(), second.data()].concat(), expected);
    for (final_state, history) in neuron.state().unwrap().iter().zip(states) {
        assert_eq!(final_state.item()?, history[len - 1]);
    }
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let drive = Tensor::full(&[2, 10], trace[0][1], dtype)?.transpose(0, 1)?;
        drive.set_requires_grad(true)?;
        let (s, end) = neuron.multi_step_with_state(&drive, None)?;
        let (events, expected) = no_grad(|| neuron.multi_step_with_state(&drive, None))?;
        assert_eq!(s.data(), events.data());
        for (actual, reference) in end.iter().zip(expected) {
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(actual.data(), reference.data());
        }
        end[0].sum()?.backward()?;
        let dx = drive.grad().unwrap();
        assert!(dx.iter().all(|v| v.is_finite()));
        assert!(dx.iter().any(|&v| v != 0.));
    }

    for (suffix, solver, substeps) in [
        ("euler", Solver::Euler, 3),
        ("midpoint", Solver::Midpoint, 2),
        ("rk4", Solver::Rk4, 1),
    ] {
        let key = format!("{name}/{suffix}");
        let row = &fixture[key.as_str()];
        let alpha = if name == "hr" { 1.7 } else { 0.3 };
        let cell = StatefulNeuron::new(*neuron.model())?
            .with_solver(solver, substeps)?
            .with_surrogate(Surrogate::Sigmoid { alpha })?;
        let x = support::tensor(&row[0], &[12, 2], DType::F64, true)?;
        let w = Tensor::parameter(vec![0.875, 1.125], [2])?;
        let initial: [Tensor; N] = row[1]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| Tensor::parameter(v.to_vec(), [2]))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .unwrap();
        let drive = x.mul(&w)?;
        let (events, end) = cell.multi_step_with_state(&drive, Some(&initial))?;
        assert_eq!(events.data(), row[4], "{key} events");
        let mut objective = events.mul(&Tensor::new(row[2].clone(), [12, 2])?)?.sum()?;
        for (j, y) in end.iter().enumerate() {
            close(&key, &y.data(), &row[5][j * 2..j * 2 + 2], 2e-11);
            let seed = Tensor::from_slice(&row[3][j * 2..j * 2 + 2], &[2])?;
            objective = objective.add(&y.mul(&seed)?.sum()?)?;
        }
        objective.backward()?;
        close(&key, &x.grad().unwrap(), &row[6], 3e-10);
        for (j, y0) in initial.iter().enumerate() {
            close(&key, &y0.grad().unwrap(), &row[7][j * 2..j * 2 + 2], 3e-10);
        }
        close(&key, &w.grad().unwrap(), &row[8], 3e-10);
        Sgd::new(vec![w.clone()], 0.125)?.step()?;
        close(&key, &w.data(), &row[9], 3e-10);
    }
    Ok(())
}

#[test]
fn full_ionic_and_bursting_trajectories_gradients_and_sgd_match_torch() -> Result<()> {
    check_model(
        "hh",
        Neuron::hodgkin_huxley(HhConfig::default())?,
        ["v", "m", "h", "n"],
    )?;
    check_model(
        "wb",
        Neuron::wang_buzsaki(WangBuzsakiConfig::default())?,
        ["v", "h", "n"],
    )?;
    check_model(
        "ml",
        Neuron::morris_lecar(MorrisLecarConfig::default())?,
        ["v", "w"],
    )?;
    check_model(
        "ml_full",
        Neuron::morris_lecar_full(MorrisLecarFullConfig::default())?,
        ["v", "m", "n"],
    )?;
    check_model(
        "hr",
        Neuron::hindmarsh_rose(HindmarshRoseConfig::default())?,
        ["x", "y", "z"],
    )
}

fn singularity<M: Model<N>, const N: usize>(
    cell: StatefulNeuron<M, N>,
    voltage: f64,
    measured: usize,
) -> Result<()> {
    let input = Tensor::scalar(1.5);
    let eval = |v| {
        let mut initial = cell.model().initial().map(Tensor::scalar);
        initial[0] = Tensor::parameter(vec![v], [])?;
        let (_, next) = cell.single_step_with_state(&input, Some(&initial))?;
        Ok::<_, xiyiml::Error>((initial[0].clone(), next[measured].clone()))
    };
    let (v, result) = eval(voltage)?;
    let seed = std::slice::from_ref(&v);
    let first = result.gradients(seed, None, true)?.remove(0);
    let second = first.gradients(seed, None, false)?.remove(0).item()?;
    let h = 0.005;
    let plus = no_grad(|| eval(voltage + h))?.1.item()?;
    let minus = no_grad(|| eval(voltage - h))?.1.item()?;
    let plus_two = no_grad(|| eval(voltage + 2. * h))?.1.item()?;
    let minus_two = no_grad(|| eval(voltage - 2. * h))?.1.item()?;
    let d1 = (8. * (plus - minus) - (plus_two - minus_two)) / (12. * h);
    let d2 = (16. * (plus + minus) - 30. * result.item()? - (plus_two + minus_two)) / (12. * h * h);
    close("gate slope", &[first.item()?], &[d1], 3e-9);
    close("gate curvature", &[second], &[d2], 1e-8);
    Ok(())
}

#[test]
fn hindmarsh_rose_slow_adaptation_separates_spike_bursts() -> Result<()> {
    let cell = Neuron::hindmarsh_rose(HindmarshRoseConfig {
        r: 0.001,
        y_init: -12.,
        z_init: 2.,
        ..Default::default()
    })?;
    let spikes = cell.multi_step(&Tensor::full(&[39_000], 2., DType::F64)?)?;
    let frames: Vec<_> = spikes
        .data()
        .iter()
        .enumerate()
        .filter_map(|(frame, &s)| (s == 1.).then_some(frame))
        .collect();
    assert_eq!(frames.len(), 18);
    assert!(frames[9] - frames[8] > 15_000);
    for burst in frames.as_chunks::<9>().0 {
        assert!(burst.windows(2).all(|pair| pair[1] - pair[0] < 1_300));
    }
    Ok(())
}

#[test]
fn removable_rate_singularities_have_finite_values_slopes_and_curvature() -> Result<()> {
    singularity(Neuron::hodgkin_huxley(HhConfig::default())?, -40., 1)?;
    singularity(Neuron::hodgkin_huxley(HhConfig::default())?, -55., 3)?;
    singularity(Neuron::wang_buzsaki(WangBuzsakiConfig::default())?, -35., 0)?;
    singularity(Neuron::wang_buzsaki(WangBuzsakiConfig::default())?, -34., 2)
}

#[test]
fn ionic_parameters_and_gate_domains_are_checked() -> Result<()> {
    for invalid in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            Neuron::hodgkin_huxley(HhConfig {
                capacitance: invalid,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            Neuron::wang_buzsaki(WangBuzsakiConfig {
                phi: invalid,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            Neuron::morris_lecar(MorrisLecarConfig {
                v4: invalid,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            Neuron::hindmarsh_rose(HindmarshRoseConfig {
                r: invalid,
                ..Default::default()
            })
            .is_err()
        );
    }
    assert!(
        Neuron::hodgkin_huxley(HhConfig {
            g_na: -1.,
            ..Default::default()
        })
        .is_err()
    );
    let cell = Neuron::wang_buzsaki(WangBuzsakiConfig::default())?;
    let bad_gate = [-65., 1.03, 0.2].map(Tensor::scalar);
    assert!(
        cell.single_step_with_state(&Tensor::scalar(2.), Some(&bad_gate))
            .is_err()
    );
    Ok(())
}
