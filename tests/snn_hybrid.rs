use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    no_grad,
    optim::{Optimizer, Sgd},
    snn::{
        AdExConfig, ConductanceConfig, IfbConfig, IzhikevichConfig, Model, Neuron, Solver,
        SpikingLayer, StatefulNeuron, Surrogate,
    },
};
#[path = "support/snn.rs"]
mod support;
use support::tensor;

fn compare(name: &str, observed: &Tensor, expected: &[f64]) {
    assert_eq!(observed.numel(), expected.len());
    for (i, (v, e)) in observed.data().into_iter().zip(expected).enumerate() {
        assert!(
            (v - e).abs() <= 2e-10 * (1. + e.abs()),
            "{name}[{i}] {v} != {e}"
        );
    }
}

fn reference<M: Model<N>, const N: usize>(
    name: &str,
    row: &[Vec<f64>],
    cell: StatefulNeuron<M, N>,
    solver: Solver,
) -> Result<()> {
    let soft = solver == Solver::Midpoint;
    let cell = cell
        .with_solver(solver, if soft { 2 } else { 1 })?
        .with_surrogate(Surrogate::ATan { alpha: 0.25 })?
        .with_detach_reset(soft);
    let input_shape: &[usize] = if M::CHANNELS == 3 {
        &[7, 2, 3]
    } else {
        &[7, 2]
    };
    let mut fields = row.iter();
    let x = tensor(fields.next().unwrap(), input_shape, DType::F64, true)?;
    let initial: [Tensor; N] = fields
        .by_ref()
        .take(N)
        .map(|v| tensor(v, &[2], DType::F64, true))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .unwrap();
    let gain = Tensor::parameter(vec![1.], [])?;
    let drive = x.mul(&gain)?;
    let (spikes, history) = cell.multi_step_trace(&drive, Some(&initial))?;
    assert_eq!(spikes.data(), *fields.next().unwrap(), "{name}");
    assert!(spikes.sum()?.item()? > 0., "{name} did not fire");
    let mut loss = spikes.sum()?;
    for (j, y) in history.iter().enumerate() {
        compare(name, y, fields.next().unwrap());
        loss = loss.add(&y.sum()?.scale((j + 1) as f64 * 0.001)?)?;
    }
    let mut leaves = vec![x];
    leaves.extend_from_slice(&initial);
    leaves.push(gain.clone());
    let curvature = name.ends_with("/euler");
    let g = loss.gradients(&leaves, None, curvature)?;
    for grad in &g {
        compare(name, grad, fields.next().unwrap());
    }
    let updated = fields.next().unwrap();
    if curvature {
        let mut direction = Tensor::scalar(0.);
        for (i, grad) in g.iter().enumerate() {
            direction = direction.add(&grad.sum()?.scale(0.125 * (i + 1) as f64)?)?;
        }
        for h in direction.gradients(&leaves, None, false)? {
            compare(name, &h, fields.next().unwrap());
        }
    }
    assert!(fields.next().is_none());
    no_grad(|| -> Result<()> {
        let mut state = initial.clone();
        for (t, frame) in drive.unbind(0)?.iter().enumerate() {
            let (events, next) = cell.single_step_with_state(frame, Some(&state))?;
            assert_eq!(events.data(), spikes.select(0, t as isize)?.data());
            for (v, y) in next.iter().zip(&history) {
                compare(name, v, &y.select(0, t as isize)?.data());
            }
            state = next;
        }
        Ok(())
    })?;
    loss.backward()?;
    Sgd::new(vec![gain.clone()], 0.01)?.step()?;
    compare(name, &gain, updated);
    assert_ne!(gain.item()?, 1.);
    Ok(())
}

#[test]
fn trajectories_bptt_curvature_and_synaptic_updates_match_cpu_references() -> Result<()> {
    let fixtures = support::fixture(include_str!("fixtures/snn_hybrid.tsv"));
    assert_eq!(fixtures.len(), 13);
    for (name, row) in fixtures {
        let (family, method) = name.split_once('/').unwrap();
        let solver = match method {
            "euler" | "spikingjelly" => Solver::Euler,
            "midpoint" => Solver::Midpoint,
            "rk4" => Solver::Rk4,
            _ => unreachable!(),
        };
        let soft_reset = solver == Solver::Midpoint;
        match family {
            "adex" => reference(
                name,
                &row,
                Neuron::adex(AdExConfig {
                    soft_reset,
                    ..Default::default()
                })?,
                solver,
            )?,
            "izhikevich" => reference(
                name,
                &row,
                Neuron::izhikevich(IzhikevichConfig {
                    soft_reset,
                    recovery_after_voltage: method == "spikingjelly",
                    ..Default::default()
                })?,
                solver,
            )?,
            "ifb" => reference(
                name,
                &row,
                Neuron::ifb(IfbConfig {
                    soft_reset,
                    ..Default::default()
                })?,
                solver,
            )?,
            "conductance" => reference(
                name,
                &row,
                Neuron::conductance(ConductanceConfig {
                    soft_reset,
                    ..Default::default()
                })?,
                solver,
            )?,
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[test]
fn izhikevich_negative_recovery_rate_reproduces_inhibition_induced_bursting() -> Result<()> {
    // Izhikevich (2004), Fig. 1T, https://www.izhikevich.org/publications/figure1.m
    let cell = Neuron::izhikevich(IzhikevichConfig {
        dt: 0.5,
        a: -0.026,
        b: -1.,
        c: -45.,
        d: -2.,
        v_initial: -63.8,
        recovery_after_voltage: true,
        ..Default::default()
    })?
    .with_solver(Solver::Euler, 1)?;
    let mut current = vec![80.; 701];
    current[100..=500].fill(75.);
    let events = cell.multi_step(&Tensor::new(current, [701])?)?;
    let indices: Vec<_> = events
        .data()
        .into_iter()
        .enumerate()
        .filter_map(|(i, x)| (x == 1.).then_some(i))
        .collect();
    assert_eq!(
        indices,
        [173, 177, 181, 186, 191, 197, 206, 383, 388, 393, 399, 408]
    );
    Ok(())
}

#[test]
fn ifb_deinactivation_during_hyperpolarization_recruits_rebound_bursts() -> Result<()> {
    let count = |g_t: f64| -> Result<f64> {
        let cell = Neuron::ifb(IfbConfig {
            g_t,
            ..Default::default()
        })?;
        let initial = [Tensor::scalar(-55.), Tensor::scalar(0.)];
        let (_, held) =
            cell.multi_step_with_state(&Tensor::full(&[2000], -0.4, DType::F64)?, Some(&initial))?;
        assert!(held[0].item()? < -60. && held[1].item()? > 0.8);
        let (spikes, state) =
            cell.multi_step_with_state(&Tensor::full(&[1200], 0.6, DType::F64)?, Some(&held))?;
        assert!(state[1].item()? < 0.1);
        spikes.sum()?.item()
    };
    assert_eq!(count(0.)?, 0.);
    assert!(count(0.07)? >= 3.);
    Ok(())
}

#[test]
fn conductance_jumps_are_applied_once_and_invalid_frames_preserve_stream() -> Result<()> {
    let model = Neuron::conductance(ConductanceConfig::default())?.with_solver(Solver::Rk4, 12)?;
    let event = Tensor::from_slice(&[0., 20., 6.], &[1, 3])?;
    model.single_step(&event)?;
    let state = model.state().unwrap();
    assert!((state[1].item()? - 20. * (-0.5_f64).exp()).abs() < 3e-7);
    assert!((state[2].item()? - 6. * (-0.05_f64).exp()).abs() < 1e-10);
    for invalid in [
        Tensor::zeros(&[2, 1, 2])?,
        Tensor::new(vec![0., 20., 6., 0., 0., -1.], [2, 1, 3])?,
    ] {
        assert!(model.multi_step(&invalid).is_err());
        for (a, b) in state.iter().zip(model.state().unwrap()) {
            assert_eq!(a.data(), b.data());
        }
    }
    let inputs = Tensor::new_with_dtype(
        vec![0., 20., 0., 0., 0., 6., 0., 0., 0.],
        [1, 3, 1, 3],
        DType::F32,
    )?;
    inputs.set_requires_grad(true)?;
    let y = SpikingLayer::sequence(model).forward(&inputs)?;
    assert_eq!(y.shape(), [1, 3, 1]);
    assert_eq!(y.dtype(), DType::F32);
    y.sum()?.backward()?;
    let grad = inputs.grad().unwrap();
    assert!(grad[0] > 0. && grad[1] > 0. && grad[2] < 0.);
    let unstable = Neuron::conductance(ConductanceConfig {
        dt: 0.3,
        ..Default::default()
    })?
    .with_solver(Solver::Euler, 1)?;
    assert!(unstable.single_step(&event).is_err());
    assert!(unstable.state().is_none());
    Ok(())
}

#[test]
fn malformed_hybrid_parameters_and_gates_are_rejected() -> Result<()> {
    assert!(
        Neuron::adex(AdExConfig {
            delta_t: 0.,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Neuron::adex(AdExConfig {
            threshold: -55.,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Neuron::izhikevich(IzhikevichConfig {
            c: 30.,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Neuron::ifb(IfbConfig {
            tau_recovery: f64::NAN,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Neuron::conductance(ConductanceConfig {
            tau_exc: -0.5,
            ..Default::default()
        })
        .is_err()
    );
    let initial = [Tensor::scalar(-60.), Tensor::scalar(1.1)];
    assert!(
        Neuron::ifb(Default::default())?
            .single_step_with_state(&Tensor::scalar(0.), Some(&initial))
            .is_err()
    );
    Ok(())
}
