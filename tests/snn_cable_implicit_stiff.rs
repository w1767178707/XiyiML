use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhSolver, HhSynapse},
};

fn passive() -> HhConfig {
    HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..HhConfig::default()
    }
}

fn inhibition(pre: usize, post: usize) -> HhSynapse {
    HhSynapse {
        v_half: -65.,
        slope: 1.,
        tau: 1.,
        ..HhSynapse::inhibitory(pre, post, 4.)
    }
}

#[test]
fn potassium_feedback_outside_the_picard_stability_region() -> Result<()> {
    let c = HhConfig {
        g_na: 0.,
        dt: 2.,
        ..Default::default()
    };
    let cell = HhCable::population(1, c, DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(32, 1e-11)?;
    let x = Tensor::parameter(vec![100.], [1, 1])?;
    let (y, tail) = cell.multi_step_with_state(&x, None)?;
    let v = y.item()?;
    // The fixed-gate voltage iteration has slope -1.41 here. Check
    // the root independently against the original implicit equations.
    let n0 = cell.initial_state(&[])?.data()[3];
    let a = -(v + 55.) / 100. / (-(v + 55.) / 10.).exp_m1();
    let b = 0.125 * (-(v + 65.) / 80.).exp();
    let n = (n0 + c.dt * a) / (1. + c.dt * (a + b));
    assert!((n - tail.data()[3]).abs() < 1e-11);
    let current =
        (v - c.v_init) / c.dt + c.g_k * n.powi(4) * (v - c.e_k) + c.g_leak * (v - c.e_leak);
    assert!((current - 100.).abs() < 1e-9, "residual {}", current - 100.);
    y.sum()?.backward()?;
    let eval = |i| {
        no_grad(|| {
            cell.multi_step_with_state(&Tensor::new(vec![i], [1, 1])?, None)?
                .0
                .item()
        })
    };
    let expected = (eval(100.0001)? - eval(99.9999)?) / 0.0002;
    assert!((x.grad().unwrap()[0] - expected).abs() < 1e-8);
    Ok(())
}

#[test]
fn steep_self_inhibition_has_the_analytic_gradient_even_at_equilibrium() -> Result<()> {
    let net = HhCable::population(1, passive(), DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(32, 1e-12)?
        .with_synapses(vec![inhibition(0, 0)])?;
    for drive in [15., 17., 30.] {
        let x = Tensor::parameter(vec![drive], [1, 1])?;
        let (y, state) = net.multi_step_with_state(&x, None)?;
        let v = y.item()?;
        let release = 1. / (1. + (-65. - v).exp());
        assert!((state.data()[4] - 0.5 * release).abs() < 1e-12);
        assert!((v + 65. + 2. * release * (v + 80.) - drive).abs() < 1e-10);
        let slope = 1. + 2. * release * (1. + (1. - release) * (v + 80.));
        y.sum()?.backward()?;
        assert!((x.grad().unwrap()[0] - 1. / slope).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn directed_feedback_and_axial_coupling_match_finite_differences() -> Result<()> {
    let mut tree = HhMorphology::new();
    tree.add_compartment(None, 1e-5, 0.)?;
    tree.add_compartment(Some(0), 1.4e-5, 8e-6)?;
    let net = HhCable::new(tree, passive(), DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(32, 1e-12)?
        .with_synapses(vec![
            inhibition(0, 1),
            HhSynapse {
                e_rev: 0.,
                g_max: 0.9,
                ..inhibition(1, 0)
            },
        ])?
        .with_trainable_geometry()?;
    let x = Tensor::parameter(vec![-13.625, 14.], [1, 2])?;
    let initial = Tensor::parameter(
        vec![-65., 0.1, 0.6, 0.3, -65., 0.2, 0.55, 0.33, 0.02, 0.04],
        [10],
    )?;
    let seed = Tensor::new(vec![0.7, -1.2], [1, 2])?;
    let loss = || -> Result<_> {
        let (y, tail) = net.multi_step_with_state(&x, Some(&initial))?;
        y.mul(&seed)?.sum()?.add(&tail.sum()?)
    };
    let params = [
        &x,
        &initial,
        net.geometry_log_gains().unwrap(),
        net.synapse_log_gains().unwrap(),
    ];
    let g = loss()?.gradients(&params.map(Clone::clone), None, false)?;
    for (p, gradient) in params.into_iter().zip(g) {
        let mut data = p.data();
        for (i, actual) in gradient.data().into_iter().enumerate() {
            let v = data[i];
            let mut trial = |offset| -> Result<_> {
                data[i] = v + offset;
                p.assign(&data)?;
                no_grad(loss)?.item()
            };
            let expected = (trial(1e-5)? - trial(-1e-5)?) / 2e-5;
            assert!(
                (expected - actual).abs() < 1e-7 * (1. + expected.abs()),
                "index {i}, {expected} != {actual}"
            );
            data[i] = v;
        }
        p.assign(&data)?;
    }
    Ok(())
}

#[test]
fn singular_adjoint_is_rejected() -> Result<()> {
    // At equilibrium g=0.5, d(g(E-v))/dv + g = 1.5. Therefore
    // M-D=0 exactly. Small changes of the current do not have a finite
    // linear response even though the unperturbed voltage is stationary.
    let net = HhCable::population(1, passive(), DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_synapses(vec![HhSynapse {
            e_rev: -59.,
            g_max: 2.,
            ..inhibition(0, 0)
        }])?;
    let x = Tensor::parameter(vec![-3.], [1, 1])?;
    let (y, _) = net.multi_step_with_state(&x, None)?;
    assert_eq!(y.item()?, -65.);
    assert!(y.sum()?.backward().is_err());
    Ok(())
}

#[test]
fn rapidly_relaxing_gate_retains_its_small_initial_state_gradient() -> Result<()> {
    let net = HhCable::population(
        1,
        HhConfig {
            dt: 10.,
            ..passive()
        },
        DType::F64,
    )?;
    let initial = Tensor::parameter(vec![-65., 0., 0.5, 0.3], [4])?;
    let (_, end) = net.multi_step_with_state(&Tensor::zeros(&[1, 1])?, Some(&initial))?;
    end.select(0, 1)?.backward()?;
    let z = 10. * (2.5 / 2.5_f64.exp_m1() + 4.);
    let expected = (-z).exp();
    assert!(expected > 0. && 1. - expected == 1.);
    assert!((initial.grad().unwrap()[1] / expected - 1.).abs() < 1e-12);
    Ok(())
}

#[test]
fn steep_directed_feedback_ring_retains_the_full_krylov_cycle() -> Result<()> {
    // Each sigmoid drives the next compartment, closing a feedback loop.
    // The 31-compartment case needs more than the old eight-vector restart
    // and loses accuracy if the adjoint spends its budget on Picard first.
    for (n, g, slope) in [(9, 16., 0.05), (31, 1., 0.01)] {
        let mut tree = HhMorphology::new();
        tree.add_compartment(None, 1e-5, 0.)?;
        for i in 1..n {
            tree.add_compartment(Some((i - 1) / 2), 1e-5, 1e-5)?;
        }
        let synapses = (0..n)
            .map(|i| HhSynapse {
                g_max: g,
                slope,
                ..inhibition((i + 1) % n, i)
            })
            .collect();
        let model = HhCable::new(tree, passive(), DType::F64)?
            .with_solver(HhSolver::Implicit, 1)?
            .with_iterations(32, 1e-10)?
            .with_synapses(synapses)?;
        let drive: Vec<_> = (0..n).map(|i| 0.75 * g + 0.01 * (i % 3) as f64).collect();
        let x = Tensor::parameter(drive.clone(), [1, n])?;
        let (y, state) = model.multi_step_with_state(&x, None)?;
        let voltage = y.data();
        let tail = state.data();
        let mut residual = vec![0.; n];
        for i in 0..n {
            let v = voltage[i];
            let open = 0.5 / (1. + ((-65. - voltage[(i + 1) % n]) / slope).exp());
            assert!((open - tail[4 * n + i]).abs() < 2e-8);
            residual[i] += v + 65. + g * open * (v + 80.) - drive[i];
            if i > 0 {
                let parent = (i - 1) / 2;
                let flux = v - voltage[parent];
                residual[i] += flux;
                residual[parent] -= flux;
            }
        }
        assert!(residual.iter().all(|r| r.abs() < 1e-7), "{residual:?}");
        y.sum()?.backward()?;
        let dx = x.grad().unwrap();
        let evaluate = |j: usize, step: f64| -> Result<f64> {
            let mut sample = drive.clone();
            sample[j] += step;
            no_grad(|| {
                model
                    .multi_step_with_state(&Tensor::new(sample, [1, n])?, None)?
                    .0
                    .sum()?
                    .item()
            })
        };
        for j in [0, n / 2, n - 1] {
            let diff = (evaluate(j, 1e-4)? - evaluate(j, -1e-4)?) / 2e-4;
            assert!(
                (diff - dx[j]).abs() < 1e-7,
                "n={n} index={j} {diff} vs {}",
                dx[j]
            );
        }
    }
    Ok(())
}
