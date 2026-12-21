use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse},
};

fn ionic(c: HhConfig, x: &[f64]) -> f64 {
    c.g_na * x[1].powi(3) * x[2] * (x[0] - c.e_na)
        + c.g_k * x[3].powi(4) * (x[0] - c.e_k)
        + c.g_leak * (x[0] - c.e_leak)
}

#[test]
fn implicit_state_satisfies_all_backward_euler_equations() -> Result<()> {
    let c = HhConfig {
        dt: 0.1,
        ..Default::default()
    };
    let mut tree = HhMorphology::new();
    let root = tree.add_compartment(None, 1.2e-5, 0.)?;
    tree.add_compartment(Some(root), 0.8e-5, 3.0e-5)?;
    let syn = HhSynapse {
        tau: 0.15,
        v_half: -60.,
        ..HhSynapse::excitatory(0, 1, 0.8)
    };
    let cell = HhCable::new(tree, c, DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(64, 1e-12)?
        .with_synapses(vec![syn])?;
    let input = Tensor::new(vec![28., -6.], [1, 2])?;
    let init = cell.initial_state(&[])?;
    let old = init.data();
    let (y, state) = cell.multi_step_with_state(&input, Some(&init))?;
    let next = state.data();
    assert_eq!(y.data(), [next[0], next[4]]);

    let release = 1. / (1. + ((syn.v_half - next[0]) / syn.slope).exp());
    let s = next[8];
    assert!((s - old[8] - c.dt * (release - s) / syn.tau).abs() < 1e-12);
    for (i, node) in cell.morphology().nodes().iter().enumerate() {
        let x = &next[4 * i..];
        let v = x[0];
        let last = &old[4 * i..];
        let rates = [
            (
                (v + 40.) / 10. / -(-(v + 40.) / 10.).exp_m1(),
                4. * (-(v + 65.) / 18.).exp(),
            ),
            (
                0.07 * (-(v + 65.) / 20.).exp(),
                1. / (1. + (-(v + 35.) / 10.).exp()),
            ),
            (
                (v + 55.) / 100. / -(-(v + 55.) / 10.).exp_m1(),
                0.125 * (-(v + 65.) / 80.).exp(),
            ),
        ];
        for (j, (open, shut)) in rates.into_iter().enumerate() {
            let gate = x[j + 1];
            let change = c.dt * (open * (1. - gate) - shut * gate);
            assert!((gate - last[j + 1] - change).abs() < 1e-12);
        }
        let axial = 3.0e-5 * (v - next[4 * (1 - i)]) / node.area_cm2;
        let chemical = if i == syn.post {
            syn.g_max * s * (v - syn.e_rev)
        } else {
            0.
        };
        let total = c.capacitance * (v - last[0]) / c.dt + ionic(c, x) + axial + chemical;
        assert!((input.data()[i] - total).abs() < 1e-10);
    }
    Ok(())
}

fn branched(solver: HhSolver) -> Result<HhCable> {
    let mut m = HhMorphology::new();
    let root = m.soma(20.)?;
    let branch = m.dendrite(root, 60., 1.3, 120.)?;
    let tip = m.dendrite(branch, 40., 1.7, 85.)?;
    m.dendrite(branch, 80., 1.1, 90.)?;
    m.add_compartment(Some(tip), 1.0e-5, 5.0e-5)?;
    m.soma(15.)?;
    HhCable::new(
        m,
        HhConfig {
            dt: 0.08,
            ..Default::default()
        },
        DType::F64,
    )?
    .with_solver(solver, 2)?
    .with_iterations(64, 1e-12)?
    .with_synapses(vec![
        HhSynapse {
            tau: 0.1,
            v_half: -53.,
            ..HhSynapse::excitatory(tip, 5, 1.2)
        },
        HhSynapse {
            tau: 0.2,
            v_half: -59.,
            ..HhSynapse::inhibitory(5, root, 0.7)
        },
        HhSynapse {
            tau: 0.3,
            v_half: -54.,
            ..HhSynapse::inhibitory(branch, branch, 0.6)
        },
    ])?
    .with_trainable_geometry()
}

#[test]
fn geometry_channels_synapses_and_initial_state_match_finite_differences() -> Result<()> {
    for solver in [
        HhSolver::Implicit,
        HhSolver::RushLarsen,
        HhSolver::BackwardEuler,
    ] {
        let cell = branched(solver)?;
        let geometry = cell.geometry_log_gains().unwrap();
        let synapses = cell.synapse_log_gains().unwrap();
        assert_eq!(geometry.shape(), [21]);
        for p in [cell.channels(), geometry, synapses] {
            let mut data = p.data();
            for (i, v) in data.iter_mut().enumerate() {
                *v += ((7 * i % 13) as f64 - 6.) * 0.03;
            }
            p.assign(&data)?;
        }
        let x = Tensor::parameter((0..18).map(|i| (i % 13) as f64).collect(), [3, 6])?;
        let mut initial: Vec<_> = (0..6)
            .flat_map(|i| [-58. + (3 * i % 7) as f64, 0.16, 0.6, 0.35])
            .collect();
        initial.extend([0.2, 0.4, 0.1]);
        let initial = Tensor::parameter(initial, [27])?;
        let weights = |n| (0..n).map(|i| ((i * 5 % 11) as f64 - 5.) / 10.).collect();
        let seed = Tensor::new(weights(18), [3, 6])?;
        let state_seed = Tensor::new(weights(27), [27])?;
        let loss = || -> Result<Tensor> {
            let (y, state) = cell.multi_step_with_state(&x, Some(&initial))?;
            y.mul(&seed)?.sum()?.add(&state.mul(&state_seed)?.sum()?)
        };
        let parents = [
            x.clone(),
            cell.channels().clone(),
            synapses.clone(),
            geometry.clone(),
            initial.clone(),
        ];
        let analytic = loss()?.gradients(&parents, None, false)?;
        for (k, (parent, grad)) in parents.iter().zip(analytic).enumerate() {
            let mut data = parent.data();
            for (i, actual) in grad.data().into_iter().enumerate() {
                let value = data[i];
                let eps = 1e-5;
                let mut eval = |offset: f64| -> Result<f64> {
                    data[i] = value + offset;
                    parent.assign(&data)?;
                    no_grad(loss)?.item()
                };
                let expected = (eval(eps)? - eval(-eps)?) / (2. * eps);
                assert!(
                    (actual - expected).abs() < 2e-7 * (1. + expected.abs()),
                    "{solver:?}, tensor {k}, index {i}: {actual} != {expected}"
                );
                data[i] = value;
            }
            parent.assign(&data)?;
        }
    }
    Ok(())
}

#[test]
fn failed_forward_or_adjoint_convergence_reports_an_error() -> Result<()> {
    let c = HhConfig::default();
    let cell = HhCable::population(1, c, DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(1, 1e-12)?;
    let x = Tensor::new(vec![30.], [1, 1])?;
    let err = cell.multi_step_with_state(&x, None).unwrap_err();
    assert!(err.to_string().contains("converge"));

    // At equilibrium the first primal iterate is stationary. Its linearized
    // response to a perturbation still needs the gate feedback term.
    let balance = ionic(c, &cell.initial_state(&[])?.data());
    let x = Tensor::new(vec![balance], [1, 1])?;
    let (y, _) = cell.multi_step_with_state(&x, None)?;
    let err = y.sum()?.backward().unwrap_err();
    assert!(err.to_string().contains("adjoint"));
    Ok(())
}

#[test]
fn isolated_cells_have_zero_shape_gradients_across_partitions() -> Result<()> {
    let net = HhCable::population(128, HhConfig::default(), DType::F32)?
        .with_solver(HhSolver::Implicit, 2)?
        .with_trainable_geometry()?;
    let x = Tensor::full(&[32, 128], 12., DType::F32)?;
    let (y, _) = net.multi_step_with_state(&x, None)?;
    y.sum()?.backward()?;
    assert_eq!(
        net.geometry_log_gains().unwrap().grad().unwrap(),
        vec![0.; 384]
    );
    Ok(())
}

#[test]
fn f32_frame_overflow_is_rejected_even_for_spike_readout() -> Result<()> {
    let c = HhConfig {
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        dt: 2.,
        ..Default::default()
    };
    let x = Tensor::from_f32_values(vec![f32::MAX], vec![1, 1])?;
    for readout in [HhReadout::Voltage, HhReadout::Spikes] {
        let net = HhCable::population(1, c, DType::F32)?.with_readout(readout);
        assert!(net.multi_step_with_state(&x, None).is_err());
    }
    Ok(())
}
