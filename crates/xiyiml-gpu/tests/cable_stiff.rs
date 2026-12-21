use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhSolver, HhSynapse},
};
use xiyiml_gpu::{Gpu, GpuCableDirection, GpuHhCable, GpuHhCable64};

fn passive() -> HhConfig {
    HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..Default::default()
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn population_tape_scales_once_with_cell_count() -> Result<()> {
    let gpu = Gpu::new()?;
    let n = 129;
    let shape = [4, 3, n];
    let input = Tensor::full(&shape, 4., DType::F32)?;
    let x = gpu.upload(&input)?;
    let seed = gpu.upload(&Tensor::full(&shape, 1., DType::F32)?)?;
    for solver in [
        HhSolver::RushLarsen,
        HhSolver::BackwardEuler,
        HhSolver::Implicit,
    ] {
        let model =
            HhCable::population(n, HhConfig::default(), DType::F32)?.with_solver(solver, 2)?;
        model.edit_membranes(|i, m| m.g_k *= 1. + 0.001 * i as f64)?;
        let cell = GpuHhCable::from_cpu(&gpu, &model)?;
        let pass = cell.training(&x, None)?;
        assert_eq!(
            pass.workspace_bytes(),
            ((2 * shape[0] + 1) * shape[1] * n * 4 * 4) as u64
        );
        let (y, state) = cell.multi_step_with_state(&x, None)?;
        assert_eq!(pass.output().to_cpu()?.data(), y.to_cpu()?.data());
        assert_eq!(pass.state().to_cpu()?.data(), state.to_cpu()?.data());
        pass.backward(&seed, None)?.check_convergence()?;
        let jvp = pass.jvp(&GpuCableDirection {
            input: Some(&seed),
            ..Default::default()
        })?;
        assert!(jvp.to_cpu()?.data().iter().all(|x| x.is_finite()));
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn steep_autapses_and_singular_adjoint_are_distinguished() -> Result<()> {
    let gpu = Gpu::new()?;
    for n in [1, 9] {
        let build = |reversal: f64, strength: f64, slope: f64| -> Result<_> {
            let cell = HhCable::population(n, passive(), DType::F32)?
                .with_solver(HhSolver::Implicit, 1)?
                .with_iterations(32, 1e-5)?
                .with_synapses(
                    (0..n)
                        .map(|i| HhSynapse {
                            v_half: -65.,
                            tau: 1.,
                            e_rev: reversal,
                            slope,
                            ..HhSynapse::inhibitory(i, i, strength)
                        })
                        .collect(),
                )?;
            GpuHhCable::from_cpu(&gpu, &cell)
        };
        let model = build(-80., 4., 0.025)?;
        let x = Tensor::from_f32_values(
            [15., 17., 28.]
                .into_iter()
                .flat_map(|v| std::iter::repeat_n(v, n))
                .collect(),
            vec![1, 3, n],
        )?;
        let seed = gpu.upload(&Tensor::full(&[1, 3, n], 1., DType::F32)?)?;
        let pass = model.training(&gpu.upload(&x)?, None)?;
        pass.check_convergence()?;
        let gradient = pass.backward(&seed, None)?;
        gradient.check_convergence()?;
        for ((v, current), grad) in pass
            .output()
            .to_cpu()?
            .data()
            .into_iter()
            .zip(x.data())
            .zip(gradient.grad_input.to_cpu()?.data())
        {
            let q = 1. / (1. + ((-65. - v) / 0.025).exp());
            let residual = v + 65. + 2. * q * (v + 80.) - current;
            let expected = 1. / (1. + 2. * q * (1. + (1. - q) * (v + 80.) / 0.025));
            // A single F32 ulp at -65mV is amplified by up to 301.
            assert!(residual.abs() < 0.002, "residual {residual}");
            assert!((grad - expected).abs() < 1e-6, "{grad} vs {expected}");
        }
        let singular = build(-59., 2., 1.)?;
        let x = gpu.upload(&Tensor::full(&[1, 3, n], -3., DType::F32)?)?;
        let pass = singular.training(&x, None)?;
        pass.check_convergence()?;
        assert!(pass.backward(&seed, None)?.check_convergence().is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fast_gate_retains_decayed_gradient_and_stiff_voltage_matches_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let cell = HhCable::population(
        1,
        HhConfig {
            dt: 10.,
            ..passive()
        },
        DType::F64,
    )?;
    let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
    let x = gpu.upload_cable_f64(&Tensor::zeros(&[1, 1])?)?;
    let seed = gpu.upload_cable_f64(&Tensor::new(vec![0., 1., 0., 0.], [4])?)?;
    let g = model.training(&x, None)?.backward(&x, Some(&seed))?;
    let z = 10. * (2.5 / 2.5_f64.exp_m1() + 4.);
    let expected = (-z).exp();
    assert!(expected > 0. && 1. - expected == 1.);
    assert!((g.grad_initial.to_cpu()?.data()[1] / expected - 1.).abs() < 1e-12);

    let cell = HhCable::population(
        1,
        HhConfig {
            g_na: 0.,
            dt: 2.,
            ..Default::default()
        },
        DType::F64,
    )?
    .with_solver(HhSolver::Implicit, 1)?
    .with_iterations(32, 1e-11)?;
    let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
    let x = Tensor::parameter(vec![100., 10., 30.], [1, 3, 1])?;
    let y = cell.multi_step_with_state(&x, None)?.0;
    y.sum()?.backward()?;
    let pass = model.training(&gpu.upload_cable_f64(&x)?, None)?;
    let seed = gpu.upload_cable_f64(&Tensor::full(&x.shape(), 1., DType::F64)?)?;
    let g = pass.backward(&seed, None)?;
    for (a, b) in pass.output().to_cpu()?.data().into_iter().zip(y.data()) {
        assert!((a - b).abs() < 1e-10);
    }
    for (a, b) in g
        .grad_input
        .to_cpu()?
        .data()
        .into_iter()
        .zip(x.grad().unwrap())
    {
        assert!((a - b).abs() < 1e-10);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compatible_rhs_cannot_hide_a_singular_voltage_mode() -> Result<()> {
    let gpu = Gpu::new()?;
    // A pair of reciprocal synapses makes the common voltage direction
    // singular. Even zero cotangents cannot certify a valid inverse.
    for n in [2, 16, 64] {
        let mut tree = HhMorphology::new();
        for i in 0..n {
            tree.add_compartment(
                if i == 0 { None } else { Some(0) },
                1e-5,
                if i == 0 { 0. } else { 1e-4 },
            )?;
        }
        let edges = (0..n)
            .map(|i| HhSynapse {
                v_half: -65.,
                slope: 1.,
                tau: 1.,
                e_rev: -59.,
                g_max: 2.,
                pre: i ^ 1,
                post: i,
            })
            .collect::<Vec<_>>();
        for dtype in [DType::F32, DType::F64] {
            if dtype == DType::F64 && !gpu.supports_cable_f64() {
                continue;
            }
            let cell = HhCable::new(tree.clone(), passive(), dtype)?
                .with_solver(HhSolver::Implicit, 1)?
                .with_synapses(edges.clone())?;
            let x = Tensor::full(&[1, 1, n], -3., dtype)?;
            let seed = Tensor::full(&[1, 1, n], 0., dtype)?;
            if dtype == DType::F64 {
                let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
                let pass = model.training(&gpu.upload_cable_f64(&x)?, None)?;
                pass.check_convergence()?;
                assert!(
                    pass.backward(&gpu.upload_cable_f64(&seed)?, None)?
                        .check_convergence()
                        .is_err(),
                    "double, n={n}"
                );
            } else {
                let model = GpuHhCable::from_cpu(&gpu, &cell)?;
                let pass = model.training(&gpu.upload(&x)?, None)?;
                pass.check_convergence()?;
                assert!(
                    pass.backward(&gpu.upload(&seed)?, None)?
                        .check_convergence()
                        .is_err(),
                    "single, n={n}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn nonuniform_singular_mode_in_disconnected_feedback_is_rejected() -> Result<()> {
    let gpu = Gpu::new()?;
    for n in [2, 17, 130] {
        for dtype in [DType::F32, DType::F64] {
            if dtype == DType::F64 && !gpu.supports_cable_f64() {
                continue;
            }
            let edge = |pre, post, e_rev| HhSynapse {
                pre,
                post,
                e_rev,
                g_max: 2.,
                v_half: -65.,
                tau: 1.,
                slope: 1.,
            };
            let cell = HhCable::population(n, passive(), dtype)?
                .with_solver(HhSolver::Implicit, 1)?
                .with_synapses(vec![edge(n - 1, 0, -68.), edge(0, n - 1, -77.)])?
                .with_trainable_geometry()?;
            let mut v = vec![0.; n];
            v[0] = 1.5;
            v[n - 1] = 6.;
            let x = Tensor::new_with_dtype(v, [1, 1, n], dtype)?;
            let dy = Tensor::full(&[1, 1, n], 0., dtype)?;
            if dtype == DType::F64 {
                let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
                let pass = model.training(&gpu.upload_cable_f64(&x)?, None)?;
                pass.check_convergence()?;
                assert!(
                    pass.backward(&gpu.upload_cable_f64(&dy)?, None)?
                        .check_convergence()
                        .is_err(),
                    "n={n} F64"
                );
            } else {
                let model = GpuHhCable::from_cpu(&gpu, &cell)?;
                let pass = model.training(&gpu.upload(&x)?, None)?;
                pass.check_convergence()?;
                assert!(
                    pass.backward(&gpu.upload(&dy)?, None)?
                        .check_convergence()
                        .is_err(),
                    "n={n} F32"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tree_rank_distinguishes_zero_diagonal_and_antisymmetric_null_mode() -> Result<()> {
    let gpu = Gpu::new()?;
    for n in [2, 16, 130] {
        let mut tree = HhMorphology::new();
        tree.add_compartment(None, 1e-5, 0.)?;
        tree.add_compartment(Some(0), 1e-5, 1e-5)?;
        for _ in 2..n {
            tree.add_compartment(None, 1e-5, 0.)?;
        }
        for gain in [4., 6.] {
            let syn = (0..2)
                .map(|i| HhSynapse {
                    pre: i,
                    post: i,
                    e_rev: -59.,
                    g_max: gain,
                    v_half: -65.,
                    tau: 1.,
                    slope: 1.,
                })
                .collect();
            let cell = HhCable::new(tree.clone(), passive(), DType::F32)?
                .with_solver(HhSolver::Implicit, 1)?
                .with_synapses(syn)?;
            let mut v = vec![0.; n];
            v[..2].fill(-1.5 * gain);
            let x = gpu.upload(&Tensor::new_with_dtype(v, [1, 1, n], DType::F32)?)?;
            let dy = gpu.upload(&Tensor::full(&[1, 1, n], 0., DType::F32)?)?;
            let model = GpuHhCable::from_cpu(&gpu, &cell)?;
            let pass = model.training(&x, None)?;
            pass.check_convergence()?;
            assert_eq!(
                pass.backward(&dy, None)?.check_convergence().is_err(),
                gain == 6.,
                "n={n}, gain={gain}"
            );
        }
    }
    Ok(())
}
