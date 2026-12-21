use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse},
};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} != {b}");
}

fn passive() -> HhConfig {
    HhConfig {
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        dt: 0.1,
        ..HhConfig::default()
    }
}

#[test]
fn branched_solver_conserves_current_on_unequal_areas() -> Result<()> {
    let mut tree = HhMorphology::new();
    let soma = tree.add_compartment(None, 1e-5, 0.)?;
    let first = tree.add_compartment(Some(soma), 2e-5, 0.02)?;
    tree.add_compartment(Some(soma), 0.7e-5, 0.003)?;
    tree.add_compartment(None, 1e-5, 0.)?;
    tree.add_compartment(Some(first), 3e-5, 0.001)?;
    let model = HhCable::new(tree, passive(), DType::F64)?;
    let currents = [0., 4., -7., 20., 10.];
    let x = Tensor::new(currents.to_vec(), [1, 5])?;
    let (voltage, _) = model.multi_step_with_state(&x, None)?;
    let v = voltage.data();
    let nodes = model.morphology().nodes();
    let mut residual = [0.; 5];
    for (i, c) in nodes.iter().enumerate() {
        residual[i] += c.area_cm2 * ((v[i] + 65.) / 0.1 - currents[i]);
        if let Some(p) = c.parent {
            let axial = c.axial_ms * (v[i] - v[p]);
            residual[i] += axial;
            residual[p] -= axial;
        }
    }
    for r in residual {
        close(r, 0., 1e-14);
    }
    close(v[3], -63., 1e-14);
    Ok(())
}

#[test]
fn gates_have_the_exact_frozen_voltage_relaxation() -> Result<()> {
    for solver in [
        HhSolver::BackwardEuler,
        HhSolver::RushLarsen,
        HhSolver::Implicit,
    ] {
        let cell = HhCable::population(2, passive(), DType::F64)?.with_solver(solver, 1)?;
        let mut p = cell.channels().data();
        p[7] = 2.0_f64.ln();
        p[19] = 0.5_f64.ln();
        cell.channels().assign(&p)?;
        let init = Tensor::new(vec![-40., 0., 0., 0., -55., 1., 1., 1.], [8])?;
        let (_, end) = cell.multi_step_with_state(&Tensor::zeros(&[1, 2])?, Some(&init))?;
        let y = end.data();
        let gate = |open: f64, close: f64, old: f64, rate: f64| {
            let z = rate * 0.1 * (open + close);
            let decay = match solver {
                HhSolver::BackwardEuler | HhSolver::Implicit => 1. / (1. + z),
                HhSolver::RushLarsen => (-z).exp(),
            };
            decay * old + (1. - decay) * open / (open + close)
        };
        close(y[1], gate(1., 4. * (-25.0_f64 / 18.).exp(), 0., 2.), 1e-14);
        close(
            y[7],
            gate(0.1, 0.125 * (-10.0_f64 / 80.).exp(), 1., 0.5),
            1e-14,
        );
    }
    Ok(())
}

fn recurrent(solver: HhSolver) -> Result<HhCable> {
    let mut m = HhMorphology::new();
    let soma = m.soma(20.)?;
    m.dendrite(soma, 20., 2., 105.)?;
    m.dendrite(soma, 40., 1., 105.)?;
    m.soma(12.)?;
    let synapses = vec![
        HhSynapse {
            v_half: -55.,
            tau: 0.2,
            ..HhSynapse::excitatory(1, 3, 0.6)
        },
        HhSynapse {
            v_half: -57.,
            tau: 0.3,
            ..HhSynapse::inhibitory(3, 0, 0.5)
        },
        HhSynapse {
            v_half: -52.,
            tau: 0.25,
            ..HhSynapse::inhibitory(3, 3, 0.4)
        },
    ];
    let cell = HhCable::new(
        m,
        HhConfig {
            dt: 0.06,
            ..Default::default()
        },
        DType::F64,
    )?
    .with_solver(solver, 2)?
    .with_synapses(synapses)?;
    let mut channels = cell.channels().data();
    for (i, p) in channels.iter_mut().enumerate() {
        *p += (i as f64 - 20.) / 100.;
    }
    cell.channels().assign(&channels)?;
    cell.synapse_log_gains()
        .unwrap()
        .assign(&[0.03, -0.05, 0.2])?;
    Ok(cell)
}

#[test]
fn both_solvers_differentiate_every_parameter_input_and_state() -> Result<()> {
    for solver in [HhSolver::RushLarsen, HhSolver::BackwardEuler] {
        let cell = recurrent(solver)?;
        let state = Tensor::parameter(
            vec![
                -56., 0.2, 0.7, 0.32, -40., 0.25, 0.6, 0.35, -60., 0.1, 0.55, 0.25, -55., 0.19,
                0.8, 0.4, 0.4, 0.21, 0.14,
            ],
            [19],
        )?;
        let x = Tensor::parameter((0..12).map(|i| (i + 1) as f64).collect(), [3, 4])?;
        let seed = Tensor::new(
            (0..12).map(|i| ((i * 3) % 7) as f64 / 8. - 0.5).collect(),
            [3, 4],
        )?;
        let tail_seed = Tensor::new((0..19).map(|i| (i + 2) as f64 / 20.).collect(), [19])?;
        let objective = || -> Result<_> {
            let (y, tail) = cell.multi_step_with_state(&x, Some(&state))?;
            y.mul(&seed)?.sum()?.add(&tail.mul(&tail_seed)?.sum()?)
        };
        let parents = [
            x.clone(),
            state.clone(),
            cell.channels().clone(),
            cell.synapse_log_gains().unwrap().clone(),
        ];
        let analytic = objective()?.gradients(&parents, None, false)?;
        for (parent, grad) in parents.iter().zip(analytic) {
            let values = parent.data();
            for (i, actual) in grad.data().into_iter().enumerate() {
                let eps = 1e-5;
                let shifted = |step: f64| -> Result<f64> {
                    let mut q = values.clone();
                    q[i] += step;
                    parent.assign(&q)?;
                    no_grad(objective)?.item()
                };
                let expected = (shifted(eps)? - shifted(-eps)?) / (2. * eps);
                close(actual, expected, 2e-7);
            }
            parent.assign(&values)?;
        }
    }
    Ok(())
}

#[test]
fn bptt_and_recurrent_state_survive_frame_splits() -> Result<()> {
    let model = recurrent(HhSolver::RushLarsen)?;
    let x = Tensor::parameter((0..48).map(|i| (i % 17) as f64).collect(), [6, 2, 4])?;
    let parents = [
        x.clone(),
        model.channels().clone(),
        model.synapse_log_gains().unwrap().clone(),
    ];
    let (y, end) = model.multi_step_with_state(&x, None)?;
    let full = y
        .sum()?
        .add(&end.sum()?)?
        .gradients(&parents, None, false)?;
    let (early, state) = model.multi_step_with_state(&x.narrow(0, 0, 2)?, None)?;
    let (late, tail) = model.multi_step_with_state(&x.narrow(0, 2, 4)?, Some(&state))?;
    assert_eq!(end.data(), tail.data());
    assert_eq!(y.narrow(0, 2, 4)?.data(), late.data());
    let segmented = early
        .sum()?
        .add(&late.sum()?)?
        .add(&tail.sum()?)?
        .gradients(&parents, None, false)?;
    for (whole, parts) in full.iter().zip(segmented) {
        for (a, b) in whole.data().into_iter().zip(parts.data()) {
            close(a, b, 1e-12);
        }
    }
    Ok(())
}

#[test]
fn spike_crossing_has_both_surrogate_terms() -> Result<()> {
    let cell = HhCable::population(1, passive(), DType::F64)?
        .with_readout(HhReadout::Spikes)
        .with_surrogate_alpha(0.5)?;
    let x = Tensor::parameter(vec![10.], [1, 1])?;
    let initial = Tensor::parameter(vec![-0.2, 0.25, 0.5, 0.3], [4])?;
    let (spikes, _) = cell.multi_step_with_state(&x, Some(&initial))?;
    assert_eq!(spikes.data(), [1.]);
    spikes.sum()?.backward()?;
    let slope = |x: f64| 0.25 / (1. + (x * std::f64::consts::PI * 0.25).powi(2));
    close(x.grad().unwrap()[0], slope(0.8) * 0.1, 1e-12);
    close(initial.grad().unwrap()[0], slope(0.8) - slope(-0.2), 1e-12);
    Ok(())
}

#[test]
fn invalid_values_are_rejected() -> Result<()> {
    assert!(HhCable::population(usize::MAX, passive(), DType::F32).is_err());
    let cell = HhCable::population(1, passive(), DType::F64)?;
    let x = Tensor::zeros(&[1, 1])?;
    let initial = Tensor::new(vec![-65., 0., 1.01, 0.], [4])?;
    assert!(cell.multi_step_with_state(&x, Some(&initial)).is_err());
    let extreme = Tensor::new(vec![-1e6, 0., 1., 0.], [4])?;
    assert!(cell.multi_step_with_state(&x, Some(&extreme)).is_err());
    assert!(
        cell.multi_step_with_state(&Tensor::new(vec![f64::NAN], [1, 1])?, None)
            .is_err()
    );
    let mut p = cell.channels().data();
    p[6] = -1000.;
    cell.channels().assign(&p)?;
    assert!(cell.multi_step_with_state(&x, None).is_err());
    Ok(())
}

#[test]
fn f32_parallel_batch_and_single_trajectories_agree() -> Result<()> {
    let net = HhCable::population(3, HhConfig::default(), DType::F32)?
        .with_solver(HhSolver::RushLarsen, 2)?
        .with_synapses(vec![HhSynapse {
            v_half: -59.,
            ..HhSynapse::excitatory(2, 0, 0.1)
        }])?;
    let (batch, steps) = (67, 32);
    // Deliberately non-contiguous, with an uneven last worker partition.
    let inputs = Tensor::from_f32_values(
        (0..batch * steps * 3)
            .map(|j| 5. + (j % 11) as f32)
            .collect(),
        vec![batch, steps, 3],
    )?
    .transpose(0, 1)?;
    let run = |x: &Tensor| -> Result<_> {
        let x = x.detach();
        x.set_requires_grad(true)?;
        let (y, state) = net.multi_step_with_state(&x, None)?;
        assert_eq!(y.dtype(), DType::F32);
        assert_eq!(state.dtype(), DType::F32);
        let grads = y.sum()?.add(&state.sum()?)?.gradients(
            &[
                x,
                net.channels().clone(),
                net.synapse_log_gains().unwrap().clone(),
            ],
            None,
            false,
        )?;
        Ok((y, state, grads))
    };
    let (y, state, grads) = run(&inputs)?;
    let (plain, tail) = no_grad(|| net.multi_step_with_state(&inputs, None))?;
    assert_eq!(plain.data(), y.data());
    assert_eq!(tail.data(), state.data());
    let mut channels = [0.; 30];
    let mut total = 0.;
    for b in 0..batch as isize {
        let (output, final_state, g) = run(&inputs.select(1, b)?)?;
        assert_eq!(output.data(), y.select(1, b)?.data());
        assert_eq!(final_state.data(), state.select(0, b)?.data());
        assert_eq!(g[0].data(), grads[0].select(1, b)?.data());
        for (acc, gradient) in channels.iter_mut().zip(g[1].data()) {
            *acc += gradient;
        }
        total += g[2].item()?;
    }
    for (sum, x) in channels.into_iter().zip(grads[1].data()) {
        close(sum, x, 2e-6);
    }
    close(total, grads[2].item()?, 2e-6);
    Ok(())
}

#[test]
fn uncoupled_population_matches_individual_cells_across_worker_boundaries() -> Result<()> {
    for (batch, n, dtype) in [(1, 256, DType::F32), (3, 257, DType::F64)] {
        let make = |count| {
            HhCable::population(count, HhConfig::default(), dtype)?
                .with_solver(HhSolver::BackwardEuler, 2)
        };
        let run = |cell: &HhCable, x: Tensor, initial: Tensor| -> Result<_> {
            x.set_requires_grad(true)?;
            initial.set_requires_grad(true)?;
            let (y, tail) = cell.multi_step_with_state(&x, Some(&initial))?;
            let grads = y.sum()?.add(&tail.sum()?)?.gradients(
                &[x, initial, cell.channels().clone()],
                None,
                false,
            )?;
            Ok((y, tail, grads))
        };
        let net = make(n)?;
        let mut p = net.channels().data();
        for (i, row) in p.as_chunks_mut::<10>().0.iter_mut().enumerate() {
            row[0] = (i % 17) as f64 / 40.;
            row[3] += (i % 13) as f64;
            row[8] = -(i as f64) / 500.;
        }
        net.channels().assign(&p)?;
        let x = Tensor::new_with_dtype(
            (0..32 * batch * n).map(|i| (i % 11) as f64).collect(),
            [32, batch, n],
            dtype,
        )?;
        let initial = Tensor::new_with_dtype(
            (0..batch * n)
                .flat_map(|i| [-65. + (i % 7) as f64, 0.1, 0.6, 0.3])
                .collect(),
            [batch, 4 * n],
            dtype,
        )?;
        let (y, tail, g) = run(&net, x.clone(), initial.clone())?;
        let single = make(1)?;
        for i in [0, 1, 63, 96, 97, 128, n - 2, n - 1] {
            single.channels().assign(&p[10 * i..10 * i + 10])?;
            let (out, state, grad) = run(
                &single,
                x.narrow(2, i, 1)?.detach(),
                initial.narrow(1, 4 * i, 4)?.detach(),
            )?;
            assert_eq!(y.narrow(2, i, 1)?.data(), out.data());
            assert_eq!(tail.narrow(1, 4 * i, 4)?.data(), state.data());
            assert_eq!(g[0].narrow(2, i, 1)?.data(), grad[0].data());
            assert_eq!(g[1].narrow(1, 4 * i, 4)?.data(), grad[1].data());
            for (a, b) in g[2].narrow(0, i, 1)?.data().into_iter().zip(grad[2].data()) {
                close(a, b, 1e-11);
            }
        }
    }
    Ok(())
}

#[test]
fn named_physical_edits_are_atomic_and_states_have_batch_axes() -> Result<()> {
    let cell = HhCable::population(3, HhConfig::default(), DType::F32)?
        .with_synapses(vec![HhSynapse::excitatory(0, 2, 0.4)])?;
    let original = cell.membranes();
    cell.edit_membranes(|i, m| {
        if i == 1 {
            m.g_na = 92.;
            m.e_k = -82.;
            m.capacitance = 1.25;
            m.rate_m = 1.5;
            m.rate_n = 0.75;
        }
    })?;
    let updated = cell.membranes();
    assert_eq!(updated[0], original[0]);
    assert_eq!(updated[2], original[2]);
    close(updated[1].g_na, 92., 1e-6);
    close(updated[1].e_k, -82., 1e-6);
    close(updated[1].capacitance, 1.25, 1e-6);
    close(updated[1].rate_m, 1.5, 1e-6);
    close(updated[1].rate_n, 0.75, 1e-6);
    assert!(
        cell.edit_membranes(|i, m| {
            m.rate_h = 2.;
            if i == 2 {
                m.capacitance = 0.;
            }
        })
        .is_err()
    );
    assert_eq!(cell.membranes(), updated);
    let x = Tensor::full(&[4, 2, 3, 3], 8., DType::F32)?;
    let state = cell.initial_state(&[2, 3])?;
    assert_eq!(state.shape(), [2, 3, 13]);
    assert_eq!(cell.initial_state(&[])?.shape(), [13]);
    assert!(cell.initial_state(&[0]).is_err());
    let a = cell.multi_step_with_state(&x, None)?;
    let version = cell.channels().version();
    cell.edit_membranes(|_, _| {})?;
    assert_eq!(cell.channels().version(), version);
    let b = cell.multi_step_with_state(&x, Some(&state))?;
    assert_eq!(a.0.data(), b.0.data());
    assert_eq!(a.1.data(), b.1.data());
    let mut stream = state;
    for t in 0..4 {
        let frame = x.narrow(0, t, 1)?.squeeze(Some(0))?;
        let (out, next) = cell.single_step_with_state(&frame, Some(&stream))?;
        assert_eq!(out.shape(), frame.shape());
        assert_eq!(out.data(), a.0.narrow(0, t, 1)?.data());
        stream = next;
    }
    assert_eq!(stream.data(), a.1.data());
    Ok(())
}
