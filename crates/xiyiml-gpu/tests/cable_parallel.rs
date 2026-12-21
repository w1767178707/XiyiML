use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse},
};
use xiyiml_gpu::{Gpu, GpuHhCable, GpuHhCable64, GpuTensor};

fn values(shape: &[usize], bias: f32) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i: usize| bias + ((i * 13 % 31) as f32 - 15.) / 128.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &GpuTensor, expected: &[f64], name: &str) -> Result<()> {
    let data = actual.to_cpu()?.data();
    assert_eq!(data.len(), expected.len());
    for (i, (&a, &b)) in data.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 4e-4 * (1. + b.abs()),
            "{name}[{i}] {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn branched_forests_match_cpu_training_and_inference() -> Result<()> {
    let gpu = Gpu::new()?;
    for (n, solver, readout) in [
        (127, HhSolver::RushLarsen, HhReadout::Voltage),
        (1024, HhSolver::BackwardEuler, HhReadout::Spikes),
    ] {
        let mut morphology = HhMorphology::new();
        // A broad tree, followed by a long dendrite and a multi-way fork.
        // Both the leaf level and the dendrite can exceed the workgroup.
        morphology.soma(18.)?;
        for i in 1..n.min(511) {
            morphology.dendrite((i - 1) / 2, 41., 1.15, 120.)?;
        }
        if n > 511 {
            let soma = morphology.soma(20.)?;
            morphology.branch(soma, 4096., 1.1, 150., 256)?;
            for _ in 0..256 {
                morphology.dendrite(soma, 30., 1., 100.)?;
            }
        }
        let config = HhConfig {
            threshold: -64.69,
            ..Default::default()
        };
        let cell = HhCable::new(morphology, config, DType::F32)?
            .with_solver(solver, 2)?
            .with_readout(readout);
        cell.edit_membranes(|i, c| {
            c.rate_h *= 1. + (i % 5) as f64 * 0.01;
            c.capacitance *= 1. + (i % 7) as f64 * 0.005;
        })?;
        compare(&gpu, cell)?;
    }
    Ok(())
}

fn compare(gpu: &Gpu, cell: HhCable) -> Result<()> {
    let n = cell.morphology().len();
    let x = values(&[5, 3, n], 10.)?;
    let initial = cell.initial_state(&[3])?;
    let mut v = initial.data();
    for lane in v.chunks_exact_mut(cell.state_width()) {
        for (i, row) in lane[..4 * n].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            row[0] += (i % 3) as f64 * 0.01;
        }
        lane[4 * n..].fill(0.17);
    }
    initial.assign(&v)?;
    x.set_requires_grad(true)?;
    initial.set_requires_grad(true)?;
    let (out, state) = cell.multi_step_with_state(&x, Some(&initial))?;
    let dy = values(&out.shape(), 0.015)?;
    let ds = values(&state.shape(), -0.02)?;
    out.mul(&dy)?
        .sum()?
        .add(&state.mul(&ds)?.sum()?)?
        .backward()?;

    let fast = GpuHhCable::from_cpu(gpu, &cell)?;
    assert!(fast.uses_parallel_tree(3));
    assert!(!fast.uses_parallel_tree(4096));
    let gx = gpu.upload(&x)?;
    let init = gpu.upload(&initial)?;
    let pass = fast.training(&gx, Some(&init))?;
    pass.check_convergence()?;
    if n <= 32 {
        // The small-tree solver keeps the Hines rows in workgroup memory.
        let tape = (5 * cell.substeps() + 1) * cell.state_width();
        let adjoint = if cell.solver() == HhSolver::Implicit {
            6 * n + cell.synapses().len()
        } else {
            0
        };
        let bytes = if cell.gpu_f64() { 8 } else { 4 };
        assert_eq!(
            pass.workspace_bytes(),
            (3 * (tape + adjoint) * bytes) as u64
        );
    }
    let grad = pass.backward(&gpu.upload(&dy)?, Some(&gpu.upload(&ds)?))?;
    grad.check_convergence()?;
    close(pass.output(), &out.data(), "output")?;
    close(pass.state(), &state.data(), "terminal")?;
    close(&grad.grad_input, &x.grad().unwrap(), "input gradient")?;
    close(
        &grad.grad_initial,
        &initial.grad().unwrap(),
        "initial gradient",
    )?;
    close(
        &grad.grad_channels,
        &cell.channels().grad().unwrap(),
        "channels",
    )?;
    if let Some(params) = cell.synapse_log_gains() {
        close(
            grad.grad_synapse_log_gains.as_ref().unwrap(),
            &params.grad().unwrap(),
            "synapse",
        )?;
    }
    if let Some(params) = cell.geometry_log_gains() {
        close(
            grad.grad_geometry_log_gains.as_ref().unwrap(),
            &params.grad().unwrap(),
            "geometry",
        )?;
    }
    let (y, tail) = fast.multi_step_with_state(&gx, None)?;
    let (expected, end) = cell.multi_step_with_state(&x, None)?;
    close(&y, &expected.data(), "inference")?;
    close(&tail, &end.data(), "ping-pong terminal")?;
    Ok(())
}

fn coupled_tree(n: usize, dtype: DType) -> Result<HhCable> {
    let mut tree = HhMorphology::new();
    tree.soma(20.1357913579)?;
    for i in 1..n {
        tree.dendrite((i - 1) / 2, 37.259, 1.365, 107.5)?;
    }
    let edges = (0..n)
        .step_by(5)
        .map(|i| HhSynapse {
            v_half: -64.825,
            slope: 1.71,
            tau: 0.34567890,
            ..HhSynapse::excitatory(i, (i * 17 + 3) % n, 0.17)
        })
        .collect();
    let cell = HhCable::new(tree, HhConfig::default(), dtype)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(48, if dtype == DType::F64 { 1e-12 } else { 1e-5 })?
        .with_synapses(edges)?
        .with_trainable_geometry()?;
    cell.set_compartment_scale(n / 3, 1.02456789, 1.03456789, 0.95123456789)?;
    cell.set_synapse_tau(0, 0.7789123456789)?;
    Ok(cell)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn large_trees_use_storage_rows_for_training_and_inference() -> Result<()> {
    let gpu = Gpu::new()?;
    compare(&gpu, coupled_tree(3071, DType::F32)?)?;
    if gpu.supports_cable_f64() {
        for n in [5, 95, 1535] {
            compare(&gpu, coupled_tree(n, DType::F32)?.with_gpu_f64(true))?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn native_double_trees_preserve_gradients_across_batch_and_row_limits() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for (n, batch) in [(5, 128), (95, 257), (1535, 3)] {
        let model = coupled_tree(n, DType::F64)?;
        let x = Tensor::parameter(
            (0..3 * batch * n)
                .map(|j| 9. + (j as f64 * 0.27).sin())
                .collect(),
            [3, batch, n],
        )?;
        let initial = model.initial_state(&[batch])?;
        initial.set_requires_grad(true)?;
        let (out, state) = model.multi_step_with_state(&x, Some(&initial))?;
        let dy = Tensor::full(&out.shape(), 0.097534695, DType::F64)?;
        let ds = Tensor::full(&state.shape(), -0.031567895, DType::F64)?;
        out.mul(&dy)?
            .sum()?
            .add(&state.mul(&ds)?.sum()?)?
            .backward()?;
        let fast = GpuHhCable64::from_cpu_f64(&gpu, &model)?;
        assert!(fast.uses_parallel_tree(batch));
        let gx = gpu.upload_cable_f64(&x)?;
        let init = gpu.upload_cable_f64(&initial)?;
        let gy = gpu.upload_cable_f64(&dy)?;
        let gs = gpu.upload_cable_f64(&ds)?;
        let before = gpu.transfer_stats();
        let pass = fast.training(&gx, Some(&init))?;
        let grad = pass.backward(&gy, Some(&gs))?;
        let (_, tail) = fast.multi_step_with_state(&gx, Some(&init))?;
        assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
        pass.check_convergence()?;
        grad.check_convergence()?;
        for (name, actual, expected) in [
            ("output", pass.output(), out.data()),
            ("terminal", pass.state(), state.data()),
            ("inferred terminal", &tail, state.data()),
            ("dx", &grad.grad_input, x.grad().unwrap()),
            ("initial", &grad.grad_initial, initial.grad().unwrap()),
            (
                "channels",
                &grad.grad_channels,
                model.channels().grad().unwrap(),
            ),
            (
                "synapses",
                grad.grad_synapse_log_gains.as_ref().unwrap(),
                model.synapse_log_gains().unwrap().grad().unwrap(),
            ),
            (
                "geometry",
                grad.grad_geometry_log_gains.as_ref().unwrap(),
                model.geometry_log_gains().unwrap().grad().unwrap(),
            ),
        ] {
            let actual = actual.to_cpu()?.data();
            assert_eq!(actual.len(), expected.len());
            for (j, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 2e-10 * (1. + b.abs()),
                    "{name} n={n} index={j} {a} vs {b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn small_tree_levels_and_masks_match_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    // Cross the word-size boundary, and exercise the highest child bit
    // in a chain, a wide fork and a forest with chemical feedback.
    for n in [5, 6, 9, 16, 31, 32, 33] {
        for chain in [true, false] {
            let mut tree = HhMorphology::new();
            tree.soma(19.)?;
            for i in 1..n {
                tree.dendrite(if chain { i - 1 } else { 0 }, 35., 1.3, 120.)?;
            }
            let cell = HhCable::new(tree, HhConfig::default(), DType::F32)?;
            if chain {
                compare(&gpu, cell.with_solver(HhSolver::BackwardEuler, 2)?)?;
            } else {
                let cell = cell
                    .with_synapses(vec![
                        HhSynapse::inhibitory(n - 1, 0, 0.23),
                        HhSynapse::excitatory(0, n - 1, 0.14),
                    ])?
                    .with_trainable_geometry()?;
                compare(&gpu, cell)?;
            }
        }
    }
    let mut tree = HhMorphology::new();
    let soma = tree.soma(18.)?;
    let branch = tree.dendrite(soma, 40., 2., 120.)?;
    tree.dendrite(branch, 50., 1.5, 120.)?;
    tree.dendrite(branch, 60., 1.2, 120.)?;
    let post = tree.soma(16.)?;
    let cell = HhCable::new(tree, HhConfig::default(), DType::F32)?
        .with_synapses(vec![HhSynapse::excitatory(soma, post, 0.15)])?;
    let model = GpuHhCable::from_cpu(&gpu, &cell)?;
    assert!(model.uses_parallel_tree(128));
    assert!(!model.uses_parallel_tree(512));
    compare(&gpu, cell)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn parallel_coupling_matches_cpu_across_solver_variants() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut tree = HhMorphology::new();
    for _ in 0..2 {
        let root = tree.soma(19.)?;
        for i in 1..73 {
            tree.dendrite(root + (i - 1) / 2, 35., 1.2, 120.)?;
        }
        tree.add_compartment(Some(root), 9e-6, 0.00013)?;
    }
    let n = tree.len();
    let mut edges = Vec::new();
    // Overlapping fan-in/out, reciprocal, duplicate and self connections
    // across wave boundaries, including both trees.
    for i in 0..n {
        let j = (i * 7 + 31) % n;
        for edge in [
            HhSynapse::excitatory(i, j, 0.12),
            HhSynapse::inhibitory(j, i, 0.08),
            HhSynapse::excitatory(i, i, 0.04),
            HhSynapse::inhibitory(i, 7, 0.002),
            HhSynapse::excitatory(7, i, 0.03),
        ] {
            edges.push(HhSynapse {
                v_half: -64.,
                slope: 1.8,
                tau: 0.31,
                ..edge
            });
        }
    }
    for (solver, geometry, synapses) in [
        (HhSolver::BackwardEuler, true, false),
        (HhSolver::RushLarsen, false, true),
        (HhSolver::RushLarsen, true, true),
        (HhSolver::Implicit, false, false),
        (HhSolver::Implicit, true, false),
        (HhSolver::Implicit, false, true),
        (HhSolver::Implicit, true, true),
    ] {
        let mut cell = HhCable::new(tree.clone(), HhConfig::default(), DType::F32)?
            .with_solver(solver, 2)?
            .with_iterations(24, 1e-5)?;
        if synapses {
            cell = cell.with_synapses(edges.clone())?;
            let log = (0..edges.len())
                .map(|i| (i % 17) as f64 * 0.01 - 0.08)
                .collect::<Vec<_>>();
            cell.synapse_log_gains().unwrap().assign(&log)?;
        }
        if geometry {
            cell = cell.with_trainable_geometry()?;
            cell.set_compartment_scale(0, 1.08, 1., 1.)?;
            cell.set_compartment_scale(1, 0.8, 1.2, 1.1)?;
            cell.set_compartment_scale(73, 1.15, 1., 0.9)?;
            if synapses {
                cell.set_synapse_tau(4, 0.55)?;
            }
        }
        compare(&gpu, cell)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn parallel_tree_preserves_other_solver_paths_and_reports_failure() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut small = HhMorphology::new();
    let soma = small.soma(16.)?;
    small.branch(soma, 60., 1., 125., 3)?;
    let tiny = HhCable::new(small, HhConfig::default(), DType::F32)?;
    assert!(!GpuHhCable::from_cpu(&gpu, &tiny)?.uses_parallel_tree(1));
    let mut tree = HhMorphology::new();
    let root = tree.soma(20.)?;
    tree.branch(root, 300., 1.5, 120., 31)?;
    let new_cell = || HhCable::new(tree.clone(), HhConfig::default(), DType::F32);
    assert!(GpuHhCable::from_cpu(&gpu, &new_cell()?)?.uses_parallel_tree(1));
    let independent = HhCable::population(32, HhConfig::default(), DType::F32)?;
    assert!(!GpuHhCable::from_cpu(&gpu, &independent)?.uses_parallel_tree(1));
    let failing = new_cell()?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(1, 1e-9)?;
    let parallel = GpuHhCable::from_cpu(&gpu, &failing)?;
    assert!(parallel.uses_parallel_tree(1));
    let x = gpu.upload(&values(&[3, 1, 32], 10.)?)?;
    let pass = parallel.training(&x, None)?;
    assert!(pass.check_convergence().is_err());
    assert!(pass.backward(&x, None)?.check_convergence().is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn parallel_damping_handles_oscillatory_voltage_and_adjoint() -> Result<()> {
    let gpu = Gpu::new()?;
    let n = 137;
    let passive = HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..Default::default()
    };
    let cell = HhCable::population(n, passive, DType::F32)?
        .with_synapses(
            (0..n)
                .map(|i| HhSynapse {
                    e_rev: -80.,
                    v_half: -65.,
                    slope: 1.,
                    tau: 1.,
                    ..HhSynapse::inhibitory(i, i, 4.)
                })
                .collect(),
        )?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(32, 1e-5)?;
    let parallel = GpuHhCable::from_cpu(&gpu, &cell)?;
    assert!(parallel.uses_parallel_tree(2));
    let shape = vec![1, 2, n];
    let currents = [vec![15.; n], vec![17.; n]].concat();
    let x = gpu.upload(&Tensor::from_f32_values(currents, shape.clone())?)?;
    let dy = gpu.upload(&Tensor::from_f32_values(vec![1.; 2 * n], shape)?)?;
    let pass = parallel.training(&x, None)?;
    pass.check_convergence()?;
    let grad = pass.backward(&dy, None)?;
    grad.check_convergence()?;
    let dx = grad.grad_input.to_cpu()?.data();
    for (i, v) in pass.output().to_cpu()?.data().iter().enumerate() {
        // In these cells u=V+65 satisfies u+2*sigmoid(u)*(u+15)=I.
        // At I=15 the voltage is stationary, yet the raw adjoint diverges.
        let u = v + 65.;
        let a = 1. / (1. + (-u).exp());
        let current = if i < n { 15. } else { 17. };
        let derivative = 1. / (1. + 2. * a * (1. + (1. - a) * (u + 15.)));
        assert!(
            (u + 2. * a * (u + 15.) - current).abs() < 1e-4,
            "voltage {v}"
        );
        assert!((dx[i] - derivative).abs() < 1e-5, "derivative {}", dx[i]);
    }

    // Identical voltages cancel every axial current. A full Picard step
    // on the potassium gate oscillates around this single-compartment root.
    let mut tree = HhMorphology::new();
    tree.add_compartment(None, 1e-5, 0.)?;
    for i in 1..n {
        tree.add_compartment(Some((i - 1) / 2), 1e-5, 1e-5)?;
    }
    let config = HhConfig {
        dt: 2.,
        g_na: 0.,
        ..Default::default()
    };
    let cable = HhCable::new(tree, config, DType::F32)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(48, 2e-5)?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![100.; n], vec![1, 1, n])?)?;
    let pass = GpuHhCable::from_cpu(&gpu, &cable)?.training(&x, None)?;
    pass.check_convergence()?;
    for v in pass.output().to_cpu()?.data() {
        assert!((v + 34.90022582609508).abs() < 1e-4, "voltage {v}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn double_precision_damping_preserves_a_stiff_adjoint() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let n = 1537;
    let shape = [1, 2, n];
    let config = HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..Default::default()
    };
    let edges = (0..n)
        .map(|i| HhSynapse {
            e_rev: -80.,
            v_half: -65.,
            slope: 1.,
            tau: 1.,
            ..HhSynapse::inhibitory(i, i, 4.)
        })
        .collect();
    let model = HhCable::population(n, config, DType::F64)?
        .with_synapses(edges)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_iterations(48, 1e-12)?;
    let cell = GpuHhCable64::from_cpu_f64(&gpu, &model)?;
    assert!(cell.uses_parallel_tree(2));
    let currents = [vec![15.; n], vec![17.; n]].concat();
    let x = gpu.upload_cable_f64(&Tensor::new(currents.clone(), shape)?)?;
    let dy = gpu.upload_cable_f64(&Tensor::full(&shape, 1., DType::F64)?)?;
    let pass = cell.training(&x, None)?;
    pass.check_convergence()?;
    let grad = pass.backward(&dy, None)?;
    grad.check_convergence()?;
    let dx = grad.grad_input.to_cpu()?.data();
    for (i, v) in pass.output().to_cpu()?.data().iter().enumerate() {
        let u = v + 65.;
        let a = 1. / (1. + (-u).exp());
        let derivative = 1. / (1. + 2. * a * (1. + (1. - a) * (u + 15.)));
        assert!((u + 2. * a * (u + 15.) - currents[i]).abs() < 1e-10);
        assert!((dx[i] - derivative).abs() < 1e-11);
    }
    Ok(())
}
