use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse},
};
use xiyiml_gpu::{Gpu, GpuCableDirection, GpuHhCable, GpuHhCable64};

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn jvp_matches_each_cpu_jacobian_row_for_every_direction() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let upload = |x: &Tensor| gpu.upload_cable_f64(x);
    for solver in [
        HhSolver::RushLarsen,
        HhSolver::BackwardEuler,
        HhSolver::Implicit,
    ] {
        for readout in [HhReadout::Voltage, HhReadout::Spikes] {
            let mut tree = HhMorphology::new();
            tree.soma(18.)?;
            tree.dendrite(0, 34., 1.5, 100.)?;
            tree.dendrite(1, 40., 1.3, 105.)?;
            let cell = HhCable::new(
                tree,
                HhConfig {
                    threshold: -64.8,
                    ..Default::default()
                },
                DType::F64,
            )?
            .with_solver(solver, 2)?
            .with_iterations(64, 1e-12)?
            .with_readout(readout)
            .with_synapses(vec![HhSynapse {
                tau: 0.15,
                v_half: -62.,
                ..HhSynapse::excitatory(2, 0, 0.4)
            }])?
            .with_trainable_geometry()?;
            cell.set_compartment_scale(1, 0.9, 1.3, 1.1)?;
            cell.set_synapse_tau(0, 0.21)?;
            let x = Tensor::parameter([4., 8., 10., 13., 17., -4.].repeat(3), [3, 2, 3])?;
            let initial = Tensor::parameter(cell.initial_state(&[2])?.data(), [2, 13])?;
            let params = [
                x.clone(),
                initial.clone(),
                cell.channels().clone(),
                cell.synapse_log_gains().unwrap().clone(),
                cell.geometry_log_gains().unwrap().clone(),
            ];
            let directions = params
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    Tensor::new(
                        (0..t.numel())
                            .map(|j| 0.05 * ((j * 3 + i + 1) as f64).sin())
                            .collect(),
                        t.shape(),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let y = cell.multi_step_with_state(&x, Some(&initial))?.0;
            if readout == HhReadout::Spikes {
                assert!(y.data().iter().any(|v| *v > 0.));
            }
            let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
            let pass = model.training(&upload(&x)?, Some(&upload(&initial)?))?;
            let v = directions.iter().map(upload).collect::<Result<Vec<_>>>()?;
            let d = GpuCableDirection {
                input: Some(&v[0]),
                initial: Some(&v[1]),
                channels: Some(&v[2]),
                synapse_log_gains: Some(&v[3]),
                geometry_log_gains: Some(&v[4]),
            };
            let before = gpu.transfer_stats();
            let jvp = pass.jvp(&d)?;
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
            assert_eq!(jvp.shape(), x.shape());
            let flat = y.flatten()?;
            for (i, actual) in jvp.to_cpu()?.data().into_iter().enumerate() {
                let row = flat
                    .select(0, i as isize)?
                    .gradients(&params, None, false)?;
                let mut expected = 0.;
                for (g, dir) in row.iter().zip(&directions) {
                    expected += g.mul(dir)?.sum()?.item()?;
                }
                assert!(
                    (actual - expected).abs() < 1e-8 * (1. + expected.abs()),
                    "{solver:?} {readout:?} index {i}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn independent_jvp_handles_partial_workgroups_optional_geometry_and_bad_directions() -> Result<()> {
    let gpu = Gpu::new()?;
    let config = HhConfig {
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        dt: 0.25,
        ..Default::default()
    };
    let shape = [4, 67, 3];
    let input = gpu.upload(&Tensor::full(&shape, 7., DType::F32)?)?;
    let values: Vec<_> = (0..input.numel()).map(|i| (i % 13) as f32).collect();
    let tangent = gpu.upload(&Tensor::from_f32_values(values.clone(), shape.to_vec())?)?;
    for geometry in [true, false] {
        let cell = HhCable::population(3, config, DType::F32)?;
        let cell = if geometry {
            cell.with_trainable_geometry()?
        } else {
            cell
        };
        let model = GpuHhCable::from_cpu(&gpu, &cell)?;
        let pass = model.training(&input, None)?;
        let d = GpuCableDirection {
            input: Some(&tangent),
            ..Default::default()
        };
        let y = pass.jvp(&d)?.to_cpu()?;
        let mut running = vec![0.; 67 * 3];
        for (i, actual) in y.data().into_iter().enumerate() {
            let j = i % running.len();
            running[j] += 0.25 * f64::from(values[i]);
            assert!((actual - running[j]).abs() < 1e-5);
        }
        let zeros = pass.jvp(&GpuCableDirection::default())?.to_cpu()?;
        assert!(zeros.data().iter().all(|&x| x == 0.));
        assert!(
            pass.jvp(&GpuCableDirection {
                channels: Some(&tangent),
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            pass.jvp(&GpuCableDirection {
                synapse_log_gains: Some(&tangent),
                ..Default::default()
            })
            .is_err()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn failing_implicit_solve_marks_only_its_jvp_lane_nan() -> Result<()> {
    let gpu = Gpu::new()?;
    let config = HhConfig {
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..Default::default()
    };
    let x = gpu.upload(&Tensor::from_f32_values(
        vec![0., 0., 0., 40.],
        vec![2, 1, 2],
    )?)?;
    for readout in [HhReadout::Voltage, HhReadout::Spikes] {
        let cell = HhCable::population(2, config, DType::F32)?
            .with_solver(HhSolver::Implicit, 1)?
            .with_iterations(1, 1e-6)?
            .with_readout(readout);
        let model = GpuHhCable::from_cpu(&gpu, &cell)?;
        let pass = model.training(&x, None)?;
        assert!(pass.check_convergence().is_err());
        let output = pass.jvp(&GpuCableDirection::default())?.to_cpu()?.data();
        assert_eq!(output[0], 0.);
        assert_eq!(output[2], 0.);
        assert!(output[1].is_nan() && output[3].is_nan(), "{output:?}");
    }
    Ok(())
}
