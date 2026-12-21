use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhRefinement, HhSolver, HhSynapse},
};

fn passive() -> HhConfig {
    HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..Default::default()
    }
}

fn edge(pre: usize, post: usize, g_max: f64) -> HhSynapse {
    HhSynapse {
        v_half: -65.,
        slope: 1.,
        tau: 1.,
        e_rev: -59.,
        g_max,
        pre,
        post,
    }
}

fn autapse(g: f64) -> Result<HhCable> {
    HhCable::population(1, passive(), DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(32, 1e-11)?
        .with_synapses(vec![edge(0, 0, g)])
}

#[test]
fn singular_zero_seed_and_refined_gradient() -> Result<()> {
    // At v=-65 and release=1/4, d=1.5 and positive feedback=1.5.
    // The primal is stationary but its scalar derivative is singular.
    let model = autapse(2.)?;
    let x = Tensor::parameter(vec![-3.], [1, 1])?;
    let (y, _) = model.multi_step_with_state(&x, None)?;
    assert_eq!(y.item()?, -65.);
    assert!(y.mul(&Tensor::zeros(&[1, 1])?)?.sum()?.backward().is_err());
    let check = model.implicit_diagnostics(&x, None)?;
    assert_eq!(check.min_margin, 0.);
    assert!(check.max_voltage_error > 0.1);
    let (fine, report) = model.calibrate_implicit(&x, None, HhRefinement::default())?;
    assert_eq!(model.substeps(), 1);
    assert_eq!(fine.substeps(), report.substeps);
    assert!(report.min_margin > 0. && report.max_voltage_error < 0.05);
    x.zero_grad();
    fine.multi_step_with_state(&x, None)?.0.sum()?.backward()?;
    let evaluate = |current| {
        no_grad(|| {
            fine.multi_step_with_state(&Tensor::new(vec![current], [1, 1])?, None)?
                .0
                .item()
        })
    };
    let fd = (evaluate(-3. + 1e-4)? - evaluate(-3. - 1e-4)?) / 2e-4;
    assert!((fd - x.grad().unwrap()[0]).abs() < 1e-6);
    assert!(model.synapse_log_gains().unwrap().grad().unwrap()[0].is_finite());
    Ok(())
}

#[test]
fn unstable_coarse_root_switches_to_the_resolved_trajectory() -> Result<()> {
    // The coarse equilibrium is a middle root. Its reduced current
    // derivative is -1 and the two outer voltage roots bracket it.
    let model = autapse(4.)?;
    let x = Tensor::parameter(vec![-6.], [1, 1])?;
    let (y, _) = model.multi_step_with_state(&x, None)?;
    assert_eq!(y.item()?, -65.);
    y.sum()?.backward()?;
    assert!((x.grad().unwrap()[0] + 1.).abs() < 1e-12);
    let check = model.implicit_diagnostics(&x, None)?;
    assert!(check.min_margin <= -0.5);
    let (fine, report) = model.calibrate_implicit(&x, None, HhRefinement::default())?;
    let v = fine.multi_step_with_state(&x, None)?.0.item()?;
    let reference = autapse(4.)?.with_solver(HhSolver::Implicit, 4096)?;
    let resolved = no_grad(|| reference.multi_step_with_state(&x, None)?.0.item())?;
    assert!((resolved - v).abs() < 0.05, "{v} {resolved} {report:?}");
    assert!((v + 65.).abs() > 1.);
    Ok(())
}

#[test]
fn axial_currents_do_not_hide_a_directed_singularity() -> Result<()> {
    let mut tree = HhMorphology::new();
    tree.add_compartment(None, 1e-5, 0.)?;
    tree.add_compartment(Some(0), 1e-5, 1e-4)?;
    let model = HhCable::new(tree, passive(), DType::F64)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_synapses(vec![edge(0, 1, 2.), edge(1, 0, 2.)])?;
    let x = Tensor::full(&[1, 2, 2, 2], -3., DType::F64)?;
    let initial = model.initial_state(&[2, 2])?;
    let report = model.implicit_diagnostics(&x, Some(&initial))?;
    assert!(report.min_margin.abs() < 1e-14);
    let limits = HhRefinement {
        max_substeps: 4,
        ..Default::default()
    };
    assert!(
        model
            .calibrate_implicit(&x, Some(&initial), limits)
            .is_err()
    );
    assert!(model.channels().grad().is_none());
    // This antisymmetric loss is in the range of the singular transpose.
    // A residual-only stopping rule can give an arbitrary gradient.
    let (y, _) = model.multi_step_with_state(&x, Some(&initial))?;
    let seed = Tensor::new(vec![1., -1.], [2])?;
    assert!(y.mul(&seed)?.sum()?.backward().is_err());
    Ok(())
}

#[test]
fn explicit_state_and_f32_spike_count_checks() -> Result<()> {
    // Passive leak raises the voltage above threshold on the fine mesh
    // only, even though both meshes converge to small residuals.
    let base = HhConfig {
        threshold: -59.75,
        g_leak: 1.,
        e_leak: -55.,
        ..passive()
    };
    let model = HhCable::population(1, base, DType::F32)?.with_readout(HhReadout::Spikes);
    let x = Tensor::full(&[1, 1], 0., DType::F32)?;
    assert!(model.implicit_diagnostics(&x, None).is_err());
    let model = model.with_solver(HhSolver::Implicit, 1)?;
    let state = model.initial_state(&[])?;
    let report = model.implicit_diagnostics(&x, Some(&state))?;
    assert_eq!(report.spike_mismatches, 1);
    let limits = HhRefinement {
        max_substeps: 4,
        gate_tolerance: 1.,
        voltage_tolerance: 20.,
        max_voltage_step: 20.,
        ..Default::default()
    };
    assert!(model.calibrate_implicit(&x, Some(&state), limits).is_err());
    let invalid = HhRefinement {
        min_margin: f64::NAN,
        ..Default::default()
    };
    assert!(model.calibrate_implicit(&x, None, invalid).is_err());
    assert!(model.implicit_diagnostics(&x, Some(&x)).is_err());
    Ok(())
}

#[test]
fn directed_nullspace_with_nonuniform_mode_and_detached_population() -> Result<()> {
    // At the stationary root J=[1.5,0.75;3,1.5]. The invisible mode
    // (1,-2) is neither the common mode nor a checkerboard. The unrelated
    // cells make any global constant-direction test inconclusive.
    for n in [2, 17, 130] {
        let cell = HhCable::population(n, passive(), DType::F64)?
            .with_solver(HhSolver::Implicit, 1)?
            .with_synapses(vec![
                HhSynapse {
                    e_rev: -68.,
                    ..edge(n - 1, 0, 2.)
                },
                HhSynapse {
                    e_rev: -77.,
                    ..edge(0, n - 1, 2.)
                },
            ])?;
        let mut input = vec![0.; n];
        input[0] = 1.5;
        input[n - 1] = 6.;
        let x = Tensor::parameter(input, [1, n])?;
        let error = cell
            .check_implicit_jacobian(&x, None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("sample 0, frame 0, substep 0") && error.contains("compartment"),
            "{error}"
        );
        assert!(x.grad().is_none() && cell.channels().grad().is_none());
        for scale in [0., 1.] {
            let mut seed = vec![0.; n];
            seed[0] = 2. * scale;
            seed[n - 1] = scale;
            let (y, _) = cell.multi_step_with_state(&x, None)?;
            let err = y
                .mul(&Tensor::new(seed, [1, n])?)?
                .sum()?
                .backward()
                .unwrap_err();
            assert!(err.to_string().contains("singular implicit HH"), "{err}");
        }
    }
    Ok(())
}

#[test]
fn indefinite_tree_distinguishes_a_zero_pivot_from_a_singular_mode() -> Result<()> {
    let mut tree = HhMorphology::new();
    tree.add_compartment(None, 1e-5, 0.)?;
    tree.add_compartment(Some(0), 1e-5, 1e-5)?;
    for gain in [4., 6.] {
        let cell = HhCable::new(tree.clone(), passive(), DType::F64)?
            .with_solver(HhSolver::Implicit, 1)?
            .with_synapses(vec![edge(0, 0, gain), edge(1, 1, gain)])?;
        let x = Tensor::parameter(vec![-1.5 * gain; 2], [1, 2])?;
        let (y, _) = cell.multi_step_with_state(&x, None)?;
        if gain == 4. {
            cell.check_implicit_jacobian(&x, None)?;
            // J=[0,-1;-1,0]. Both diagonal entries vanish but the
            // derivative exists and exchanges the two loss seeds.
            y.mul(&Tensor::new(vec![2., 3.], [1, 2])?)?
                .sum()?
                .backward()?;
            for (a, b) in x.grad().unwrap().iter().zip([-3., -2.]) {
                assert!((a - b).abs() < 1e-11);
            }
        } else {
            // J=[-1,-1;-1,-1]. The compatible all-ones seed must fail.
            assert!(y.sum()?.backward().is_err());
        }
    }
    Ok(())
}
