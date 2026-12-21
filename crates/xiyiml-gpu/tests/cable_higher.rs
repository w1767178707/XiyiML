use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSolver, HhSynapse},
};
use xiyiml_gpu::{Gpu, GpuCableDirection, GpuHhCable, GpuHhCable64};

fn direction(p: &Tensor, k: usize) -> Result<Tensor> {
    Tensor::new(
        (0..p.numel())
            .map(|j| 0.1 * ((j * 7 + k * 19 + 1) as f64).sin())
            .collect(),
        p.shape(),
    )
}
fn error(a: &Tensor, b: &Tensor) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.data()
        .into_iter()
        .zip(b.data())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs() / (1. + y.abs())
        })
        .fold(0., f64::max)
}
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn native_hvp_matches_cpu_double_backward() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for readout in [HhReadout::Voltage, HhReadout::Spikes] {
        for solver in [
            HhSolver::RushLarsen,
            HhSolver::BackwardEuler,
            HhSolver::Implicit,
        ] {
            let mut tree = HhMorphology::new();
            let soma = tree.soma(18.)?;
            let a = tree.dendrite(soma, 50., 2., 110.)?;
            let b = tree.dendrite(a, 70., 1.7, 120.)?;
            let cell = HhCable::new(
                tree,
                HhConfig {
                    dt: 0.04,
                    threshold: -64.95,
                    ..Default::default()
                },
                DType::F64,
            )?
            .with_solver(solver, 2)?
            .with_readout(readout)
            .with_iterations(64, 1e-12)?
            .with_synapses(vec![HhSynapse {
                v_half: -62.,
                tau: 0.5,
                ..HhSynapse::excitatory(b, soma, 0.8)
            }])?
            .with_trainable_geometry()?
            .with_higher_order(true);
            cell.set_compartment_scale(a, 1.1, 0.9, 1.3)?;
            cell.set_synapse_tau(0, 0.7)?;
            let x = Tensor::parameter(
                vec![1., 2., 6., -1., 3., 5., 2., 3., 4., 7., 1., 6.],
                [2, 2, 3],
            )?;
            let mut init = cell.initial_state(&[2])?.data();
            init[0] = -59.;
            init[4] = -62.;
            init[12] = 0.24;
            let state = Tensor::parameter(init, [2, 13])?;
            let parents = vec![
                x.clone(),
                state.clone(),
                cell.channels().clone(),
                cell.synapse_log_gains().unwrap().clone(),
                cell.geometry_log_gains().unwrap().clone(),
            ];
            let directions = parents
                .iter()
                .enumerate()
                .map(|(i, t)| direction(t, i))
                .collect::<Result<Vec<_>>>()?;
            let (y, end) = cell.multi_step_with_state(&x, Some(&state))?;
            if readout == HhReadout::Spikes {
                assert!(y.data().iter().any(|&v| v > 0.));
            }
            let reference = |loss: Tensor| -> Result<_> {
                let grad = loss.gradients(&parents, None, true)?;
                let mut dot = Tensor::scalar(0.);
                for (g, v) in grad.iter().zip(&directions) {
                    dot = dot.add(&v.mul(g)?.sum()?)?;
                }
                dot.gradients(&parents, None, false)
            };
            let upload = |t: &Tensor| gpu.upload_cable_f64(t);
            let model = GpuHhCable64::from_cpu_f64(&gpu, &cell)?;
            let pass = model.training(&upload(&x)?, Some(&upload(&state)?))?;
            let v = directions.iter().map(upload).collect::<Result<Vec<_>>>()?;
            let d = GpuCableDirection {
                input: Some(&v[0]),
                initial: Some(&v[1]),
                channels: Some(&v[2]),
                synapse_log_gains: Some(&v[3]),
                geometry_log_gains: Some(&v[4]),
            };
            let seed = direction(&x, 9)?;
            let final_seed = direction(&state, 6)?;
            let sy = upload(&seed)?;
            let ss = upload(&final_seed)?;
            for mse in [true, false] {
                let loss = if mse {
                    let diff = y.sub(&seed)?;
                    diff.mul(&diff)?.mean()?
                } else {
                    y.mul(&seed)?.sum()?.add(&end.mul(&final_seed)?.sum()?)?
                };
                let hv = reference(loss)?;
                let before = gpu.transfer_stats();
                let device = if mse {
                    pass.mse_hessian_vector_product(&d, &sy)?
                } else {
                    pass.hessian_vector_product(&d, &sy, Some(&ss))?
                };
                assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
                let actual = [
                    device.grad_input,
                    device.grad_initial,
                    device.grad_channels,
                    device.grad_synapse_log_gains.unwrap(),
                    device.grad_geometry_log_gains.unwrap(),
                ];
                for (i, (got, want)) in actual.iter().zip(&hv).enumerate() {
                    let err = error(&got.to_cpu()?, want);
                    println!("{readout:?} {solver:?} mse={mse} parent={i} error={err:e}");
                    assert!(err < 2e-7);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn f32_independent_input_hessian_and_zero_geometry() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = HhCable::population(2, HhConfig::default(), DType::F32)?
        .with_trainable_geometry()?
        .with_higher_order(true);
    let x = Tensor::full(&[3, 2, 2], 8., DType::F32)?;
    x.set_requires_grad(true)?;
    let v = direction(&x, 1)?.to_dtype(DType::F32)?;
    let (y, _) = cell.multi_step_with_state(&x, None)?;
    let loss = y.mul(&y)?.mean()?;
    let inputs = std::slice::from_ref(&x);
    let grad = loss.gradients(inputs, None, true)?;
    let hv = grad[0].mul(&v)?.sum()?.gradients(inputs, None, false)?;
    let target = gpu.upload(&Tensor::full(&x.shape(), 0., DType::F32)?)?;
    let model = GpuHhCable::from_cpu(&gpu, &cell)?;
    let pass = model.training(&gpu.upload(&x)?, None)?;
    let dir = GpuCableDirection {
        input: Some(&gpu.upload(&v)?),
        ..Default::default()
    };
    let actual = pass.mse_hessian_vector_product(&dir, &target)?;
    assert!(error(&actual.grad_input.to_cpu()?, &hv[0]) < 2e-7);
    assert!(
        actual
            .grad_geometry_log_gains
            .unwrap()
            .to_cpu()?
            .data()
            .iter()
            .all(|&a| a == 0.)
    );
    assert!(
        pass.hessian_vector_product(&dir, &gpu.upload(&v.narrow(0, 0, 1)?)?, None)
            .is_err()
    );
    Ok(())
}
