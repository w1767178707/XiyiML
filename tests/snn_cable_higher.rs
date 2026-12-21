use xiyiml::{
    DType, Result, Tensor, no_grad,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse},
};

fn close(x: f64, y: f64, tol: f64) {
    assert!(
        (x - y).abs() <= tol * (1. + y.abs()),
        "{x} != {y} (tol {tol})"
    );
}

fn direction(i: usize, j: usize) -> f64 {
    ((i * 19 + j * 7 + 1) as f64).sin() * 0.15
}

// A direction through every parameter family exercises mixed Hessian
// blocks, including the shared resistance between neighboring cylinders.
fn objective(solver: HhSolver, higher: bool, offset: f64) -> Result<(Tensor, Vec<Tensor>)> {
    let mut tree = HhMorphology::new();
    let root = tree.soma(18.)?;
    let a = tree.dendrite(root, 50., 2., 110.)?;
    let b = tree.dendrite(a, 70., 1.7, 120.)?;
    let synapse = HhSynapse {
        v_half: -62.,
        tau: 0.5,
        ..HhSynapse::excitatory(b, root, 0.8)
    };
    let cell = HhCable::new(
        tree,
        HhConfig {
            dt: 0.04,
            ..HhConfig::default()
        },
        DType::F64,
    )?
    .with_solver(solver, 1)?
    .with_iterations(64, 1e-12)?
    .with_synapses(vec![synapse])?
    .with_trainable_geometry()?
    .with_higher_order(higher);
    cell.set_compartment_scale(a, 1.1, 0.9, 1.3)?;
    cell.set_synapse_tau(0, 0.7)?;
    let x = Tensor::parameter(vec![1., 2., 6., -1., 3., 5.], [2, 3])?;
    let mut initial = cell.initial_state(&[])?.data();
    initial[0] = -59.;
    initial[4] = -62.;
    initial[12] = 0.24;
    let init = Tensor::parameter(initial, [13])?;
    let parents = vec![
        x,
        init,
        cell.channels().clone(),
        cell.synapse_log_gains().unwrap().clone(),
        cell.geometry_log_gains().unwrap().clone(),
    ];
    for (i, p) in parents.iter().enumerate() {
        let mut values = p.data();
        for (j, v) in values.iter_mut().enumerate() {
            *v += offset * direction(i, j);
        }
        p.assign(&values)?;
    }
    let (y, end) = cell.multi_step_with_state(&parents[0], Some(&parents[1]))?;
    let loss = y.mul(&y)?.mean()?.add(&end.sum()?)?;
    Ok((loss, parents))
}

fn first(solver: HhSolver, step: f64) -> Result<Vec<Tensor>> {
    let (loss, parents) = objective(solver, false, step)?;
    loss.gradients(&parents, None, false)
}

#[test]
fn double_backward_matches_directional_derivative_of_fused_adjoint() -> Result<()> {
    for solver in [
        HhSolver::RushLarsen,
        HhSolver::BackwardEuler,
        HhSolver::Implicit,
    ] {
        let (loss, parents) = objective(solver, true, 0.)?;
        let g = loss.gradients(&parents, None, true)?;
        let baseline = first(solver, 0.)?;
        let mut dot = Tensor::scalar(0.);
        for (i, grad) in g.iter().enumerate() {
            for (a, b) in grad.data().into_iter().zip(baseline[i].data()) {
                close(a, b, 2e-8);
            }
            let v = Tensor::new(
                (0..grad.numel()).map(|j| direction(i, j)).collect(),
                grad.shape(),
            )?;
            dot = dot.add(&grad.mul(&v)?.sum()?)?;
        }
        let hv = dot.gradients(&parents, None, false)?;
        let eps = 2e-5;
        let plus = first(solver, eps)?;
        let minus = first(solver, -eps)?;
        for (i, h) in hv.iter().enumerate() {
            for (a, (b, c)) in h
                .data()
                .into_iter()
                .zip(plus[i].data().into_iter().zip(minus[i].data()))
            {
                close(a, (b - c) / (2. * eps), 2e-6);
            }
        }
    }
    Ok(())
}

#[test]
fn implicit_hessian_survives_a_stationary_primal_and_window_boundary() -> Result<()> {
    let config = HhConfig {
        dt: 0.08,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        v_init: -40.,
        ..HhConfig::default()
    };
    let cell = HhCable::population(1, config, DType::F64)?
        .with_solver(HhSolver::Implicit, 2)?
        .with_iterations(1, 1e-12)?
        .with_higher_order(true);
    let x = Tensor::parameter(vec![0., 0.], [2, 1])?;
    let (_, state) = cell.single_step_with_state(&x.select(0, 0)?, None)?;
    let (v, end) = cell.single_step_with_state(&x.select(0, 1)?, Some(&state))?;
    let loss = v.mul(&v)?.sum()?.add(&end.select(0, 1)?)?;
    let h = loss.hessian(&x)?;
    let p = Tensor::new(vec![2., -3.], [2, 1])?;
    let hp = loss.hvp(&x, &p, false)?.data();
    assert_eq!(h.shape(), [2, 1, 2, 1]);
    let h = h.data();
    close(h[1], h[2], 1e-11);
    for i in 0..2 {
        close(hp[i], 2. * h[2 * i] - 3. * h[2 * i + 1], 1e-10);
    }
    // The voltage term alone contributes 2*dt² to each matrix entry.
    assert!((h[3] - 2. * config.dt * config.dt).abs() > 1e-10);
    assert!(
        cell.single_step_with_state(&Tensor::ones(&[1])?, None)
            .is_err()
    );
    Ok(())
}

#[test]
fn f32_spikes_preserve_batch_layout_and_surrogate_pullback() -> Result<()> {
    let cfg = HhConfig {
        threshold: -64.9,
        ..HhConfig::default()
    };
    let base = HhCable::population(1, cfg, DType::F32)?
        .with_solver(HhSolver::RushLarsen, 2)?
        .with_readout(HhReadout::Spikes);
    let x = Tensor::new_with_dtype(vec![20., -2., 30., 12.], vec![2, 2, 1], DType::F32)?;
    x.set_requires_grad(true)?;
    let (y, state) = base.multi_step_with_state(&x, None)?;
    let g = y.sum()?.gradients(std::slice::from_ref(&x), None, false)?;
    let cell = base.with_higher_order(true);
    let (z, end) = cell.multi_step_with_state(&x, None)?;
    assert_eq!(z.shape(), x.shape());
    assert_eq!(z.data(), y.data());
    assert_eq!(end.data(), state.data());
    let loss = z.sum()?;
    let dg = loss.gradients(std::slice::from_ref(&x), None, true)?;
    for (a, b) in dg[0].data().into_iter().zip(g[0].data()) {
        close(a, b, 1e-6);
    }
    let h = loss.hvp(&x, &x.detach(), false)?;
    assert!(h.data().iter().all(|x| x.is_finite()));
    let (y0, s0) = no_grad(|| cell.multi_step_with_state(&x, None))?;
    assert_eq!(y0.data(), y.data());
    assert_eq!(s0.data(), state.data());
    assert!(!s0.requires_grad());
    Ok(())
}
