use xiyiml::{
    DType, Result, Tensor, loss,
    nn::Module,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Gpu, GpuHhCable, GpuTensor, Target};

fn forest(solver: HhSolver) -> Result<HhCable> {
    let mut tree = HhMorphology::new();
    let soma = tree.soma(18.)?;
    let trunk = tree.dendrite(soma, 53., 1.8, 120.)?;
    let tip = tree.dendrite(trunk, 75., 1.1, 125.)?;
    tree.dendrite(trunk, 37., 1.3, 105.)?;
    let second = tree.soma(20.)?;
    tree.add_compartment(Some(second), 7e-6, 0.00013)?;
    let config = HhConfig {
        threshold: -63.8,
        ..Default::default()
    };
    let cell = HhCable::new(tree, config, DType::F32)?
        .with_solver(solver, 2)?
        .with_iterations(32, 1e-5)?
        .with_synapses(vec![
            HhSynapse {
                v_half: -64.,
                slope: 1.7,
                ..HhSynapse::excitatory(tip, second, 0.52)
            },
            HhSynapse {
                v_half: -63.,
                slope: 2.2,
                ..HhSynapse::inhibitory(second, tip, 0.36)
            },
        ])?
        .with_trainable_geometry()?;
    cell.set_compartment_scale(soma, 1.13, 1., 1.)?;
    cell.set_compartment_scale(trunk, 0.85, 1.21, 1.16)?;
    cell.set_compartment_scale(tip, 1.4, 0.94, 0.83)?;
    cell.set_compartment_scale(5, 0.91, 1., 1.3)?;
    cell.set_synapse_tau(0, 0.37)?;
    cell.set_synapse_tau(1, 0.61)?;
    cell.synapse_log_gains().unwrap().assign(&[0.08, -0.14])?;
    cell.edit_membranes(|i, m| {
        m.rate_m += i as f64 * 0.08;
        m.capacitance += i as f64 * 0.04;
        m.e_leak -= i as f64 * 0.35;
    })?;
    Ok(cell)
}

fn signal(shape: &[usize], base: f32, scale: f32) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i: usize| base + scale * ((i * 7 % 19) as f32 - 9.))
            .collect(),
        shape.to_vec(),
    )
}

fn check(name: &str, actual: &GpuTensor, reference: &[f64]) -> Result<()> {
    let values = actual.to_cpu()?.data();
    assert_eq!(values.len(), reference.len());
    for (j, (&x, &y)) in values.iter().zip(reference).enumerate() {
        assert!(
            (x - y).abs() <= 4e-4 * (1. + y.abs()),
            "{name}[{j}] GPU {x} CPU {y}"
        );
    }
    Ok(())
}

fn compare(gpu: &Gpu, cell: HhCable) -> Result<()> {
    let n = cell.morphology().len();
    let x = signal(&[9, 7, n], 8., 0.53)?;
    let init = cell.initial_state(&[7])?;
    let mut initial = init.data();
    for row in initial.chunks_exact_mut(cell.state_width()) {
        row[0] = -64.2;
        row[4] = -65.6;
        row[4 * n..].fill(0.21);
    }
    init.assign(&initial)?;
    x.set_requires_grad(true)?;
    init.set_requires_grad(true)?;
    let (y, end) = cell.multi_step_with_state(&x, Some(&init))?;
    let dy = signal(&y.shape(), 0.04, 0.023)?;
    let ds = signal(&end.shape(), -0.01, 0.018)?;
    y.mul(&dy)?.sum()?.add(&end.mul(&ds)?.sum()?)?.backward()?;
    let model = GpuHhCable::from_cpu(gpu, &cell)?;
    let (input, start) = (gpu.upload(&x)?, gpu.upload(&init)?);
    let (gy, gs) = (gpu.upload(&dy)?, gpu.upload(&ds)?);
    let before = gpu.transfer_stats();
    let pass = model.training(&input, Some(&start))?;
    let grad = pass.backward(&gy, Some(&gs))?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    pass.check_convergence()?;
    grad.check_convergence()?;
    let (inferred, tail) = model.multi_step_with_state(&input, Some(&start))?;
    if cell.readout() == HhReadout::Spikes {
        assert!(y.data().iter().any(|&x| x > 0.));
        assert_eq!(pass.output().to_cpu()?.data(), y.data());
    }
    check("output", pass.output(), &y.data())?;
    check("terminal", pass.state(), &end.data())?;
    check("inference", &inferred, &y.data())?;
    check("inference terminal", &tail, &end.data())?;
    check("current", &grad.grad_input, &x.grad().unwrap())?;
    check("initial", &grad.grad_initial, &init.grad().unwrap())?;
    check(
        "channels",
        &grad.grad_channels,
        &cell.channels().grad().unwrap(),
    )?;
    let physical = cell.geometry_log_gains().unwrap().grad().unwrap();
    check(
        "geometry",
        grad.grad_geometry_log_gains.as_ref().unwrap(),
        &physical,
    )?;
    if let Some(gains) = cell.synapse_log_gains() {
        check(
            "synapses",
            grad.grad_synapse_log_gains.as_ref().unwrap(),
            &gains.grad().unwrap(),
        )?;
        assert!(physical[3 * n..].iter().all(|x| x.abs() > 1e-5));
        assert!(physical[3..6].iter().all(|x| x.abs() > 1e-5));
    } else {
        assert!(grad.grad_synapse_log_gains.is_none());
        assert!(physical.iter().all(|&x| x == 0.));
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn branched_reciprocal_synapses_match_cpu_with_geometry() -> Result<()> {
    let gpu = Gpu::new()?;
    for solver in [
        HhSolver::RushLarsen,
        HhSolver::BackwardEuler,
        HhSolver::Implicit,
    ] {
        for readout in [HhReadout::Voltage, HhReadout::Spikes] {
            eprintln!("checking {solver:?} {readout:?}");
            compare(&gpu, forest(solver)?.with_readout(readout))?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn implicit_population_and_nonconvergence() -> Result<()> {
    let gpu = Gpu::new()?;
    let population = || {
        let cells = HhCable::population(11, HhConfig::default(), DType::F32)?;
        cells.edit_membranes(|i, m| {
            m.rate_n *= 1. + i as f64 * 0.07;
            m.e_na -= i as f64 * 1.1;
            m.g_k *= 1. + i as f64 * 0.04;
        })?;
        cells.with_solver(HhSolver::Implicit, 2)
    };
    compare(
        &gpu,
        population()?
            .with_iterations(32, 1e-5)?
            .with_trainable_geometry()?,
    )?;
    for cell in [population()?, forest(HhSolver::Implicit)?] {
        let cell = cell.with_iterations(1, 1e-7)?;
        let x = signal(&[1, 2, cell.morphology().len()], 30., 0.2)?;
        assert!(cell.multi_step_with_state(&x, None).is_err());
        let fast = GpuHhCable::from_cpu(&gpu, &cell)?;
        let input = gpu.upload(&x)?;
        let pass = fast.training(&input, None)?;
        assert!(pass.check_convergence().is_err());
        assert!(pass.output().to_cpu()?.data().iter().all(|x| x.is_nan()));
        let (out, _) = fast.multi_step_with_state(&input, None)?;
        assert!(out.to_cpu()?.data().iter().all(|x| x.is_nan()));
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sgd_updates_cylinder_scales_and_synaptic_time_constants() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = SpikingLayer::sequence(forest(HhSolver::Implicit)?);
    let x = signal(&[5, 11, 6], 8., 0.71)?;
    let target = signal(&x.shape(), -61., 0.37)?;
    let p = layer.cell().geometry_log_gains().unwrap();
    let mut model = layer.accelerate(&gpu)?;
    assert!(model.cpu_layers().is_empty());
    let lr = 0.01;
    let (input, labels) = (gpu.upload(&x)?, gpu.upload(&target)?);
    // Reuse the same device model. The second pass must see the newly
    // scaled areas, axial links and synaptic relaxation coefficients.
    for _ in 0..2 {
        let before = p.data();
        let loss = loss::mse(&layer.forward(&x)?, &target)?;
        let gradient = loss.gradients(std::slice::from_ref(p), None, false)?[0].data();
        let observed = model.step(&input, Target::Mse(&labels), lr)?;
        check("SGD loss", &observed, &loss.data())?;
        model.sync_to_cpu()?;
        let after = p.data();
        for (i, (&a, &b)) in before.iter().zip(&after).enumerate() {
            let expected = a - lr as f64 * gradient[i];
            assert!(
                (b - expected).abs() < 2e-6,
                "SGD geometry[{i}] {b} vs {expected}"
            );
        }
        for i in [3, 4, 5, 18, 19] {
            assert_ne!(after[i], before[i], "unchanged parameter {i}");
        }
    }
    Ok(())
}
