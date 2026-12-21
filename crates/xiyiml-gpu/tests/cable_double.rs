use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhSolver, HhSynapse},
};
use xiyiml_gpu::{Gpu, GpuHhCable, GpuHhCable64};

fn close(x: &[f64], y: &[f64], tol: f64) {
    assert_eq!(x.len(), y.len());
    for (&a, &b) in x.iter().zip(y) {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} != {b}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn native_double_boundaries_windows_and_reduction() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let upload = |x: &Tensor| gpu.upload_cable_f64(x);
    let mut m = HhMorphology::new();
    let root = m.soma(18.123456789)?;
    let j = m.dendrite(root, 52., 2.1, 100.)?;
    let k = m.dendrite(j, 50., 1.3, 125.)?;
    let mut model = HhCable::new(m, HhConfig::default(), DType::F64)?
        .with_synapses(vec![HhSynapse {
            v_half: -64.,
            ..HhSynapse::excitatory(k, root, 0.72)
        }])?
        .with_trainable_geometry()?
        .with_solver(HhSolver::Implicit, 2)?
        .with_iterations(64, 1e-12)?;
    model.set_compartment_scale(j, 1.02123456789, 0.97654321, 1.11)?;
    model.set_synapse_tau(0, 1.23456789)?;
    model.reparent(j, None)?;
    let shape = [6, 67, 3];
    let data: Vec<_> = (0..shape.iter().product())
        .map(|i: usize| 8. + (i as f64 * 0.37).cos())
        .collect();
    let x = Tensor::parameter(data, shape)?;
    let init = Tensor::parameter(model.initial_state(&[67])?.data(), [67, 13])?;
    let dy = Tensor::new(
        (0..x.numel()).map(|i| (0.1 * i as f64).sin()).collect(),
        shape,
    )?;
    let (y, end) = model.multi_step_with_state(&x, Some(&init))?;
    let ds = Tensor::full(&end.shape(), 0.01234567891, DType::F64)?;
    y.mul(&dy)?.sum()?.add(&end.mul(&ds)?.sum()?)?.backward()?;
    let cell = GpuHhCable64::from_cpu_f64(&gpu, &model)?;
    let (initial, x64, dy64, ds64) = (upload(&init)?, upload(&x)?, upload(&dy)?, upload(&ds)?);
    assert!(upload(&x.to_dtype(DType::F32)?).is_err());
    assert_eq!(x64.to_cpu()?.data(), x.data());
    let first = upload(&x.narrow(0, 0, 3)?)?;
    let second = upload(&x.narrow(0, 3, 3)?)?;
    let before = gpu.transfer_stats();
    let pass = cell.training(&x64, Some(&initial))?;
    let grad = pass.backward(&dy64, Some(&ds64))?;
    let (_, mid) = cell.multi_step_with_state(&first, Some(&initial))?;
    let (_, tail) = cell.multi_step_with_state(&second, Some(&mid))?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    assert_eq!(tail.to_cpu()?.data(), pass.state().to_cpu()?.data());
    close(&pass.output().to_cpu()?.data(), &y.data(), 1e-11);
    close(&tail.to_cpu()?.data(), &end.data(), 1e-11);
    for (actual, ref_param) in [
        (&grad.grad_input, &x),
        (&grad.grad_initial, &init),
        (&grad.grad_channels, model.channels()),
        (
            grad.grad_geometry_log_gains.as_ref().unwrap(),
            model.geometry_log_gains().unwrap(),
        ),
        (
            grad.grad_synapse_log_gains.as_ref().unwrap(),
            model.synapse_log_gains().unwrap(),
        ),
    ] {
        close(&actual.to_cpu()?.data(), &ref_param.grad().unwrap(), 2e-9);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn implicit_recovers_oscillating_voltage_and_adjoint() -> Result<()> {
    let gpu = Gpu::new()?;
    let base = HhConfig {
        dt: 1.,
        g_na: 0.,
        g_k: 0.,
        g_leak: 0.,
        ..Default::default()
    };
    let model = HhCable::population(1, base, DType::F32)?
        .with_solver(HhSolver::Implicit, 1)?
        .with_synapses(vec![HhSynapse {
            pre: 0,
            post: 0,
            g_max: 4.,
            e_rev: -80.,
            tau: 1.,
            v_half: -65.,
            slope: 1.,
        }])?
        .with_iterations(64, 1e-5)?;
    let x = Tensor::from_f32_values(vec![15., 17.], vec![1, 2, 1])?;
    x.set_requires_grad(true)?;
    let y = model.multi_step_with_state(&x, None)?.0;
    y.sum()?.backward()?;
    let pass = GpuHhCable::from_cpu(&gpu, &model)?.training(&gpu.upload(&x)?, None)?;
    pass.check_convergence()?;
    let grad = pass.backward(
        &gpu.upload(&Tensor::full(&x.shape(), 1., DType::F32)?)?,
        None,
    )?;
    grad.check_convergence()?;
    close(&pass.output().to_cpu()?.data(), &y.data(), 1e-6);
    close(&grad.grad_input.to_cpu()?.data(), &x.grad().unwrap(), 1e-5);
    close(&grad.grad_input.to_cpu()?.data()[..1], &[1. / 9.5], 1e-5);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn f64_loss_and_sgd_keep_tapes_immutable() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let model = HhCable::population(2, HhConfig::default(), DType::F64)?
        .with_synapses(vec![HhSynapse::excitatory(0, 1, 0.17)])?
        .with_trainable_geometry()?;
    let x = Tensor::full(&[5, 37, 2], 7.97123456789, DType::F64)?;
    let y = Tensor::full(&x.shape(), -63.80987654321, DType::F64)?;
    let diff = model.multi_step_with_state(&x, None)?.0.sub(&y)?;
    let reference = diff.mul(&diff)?.mean()?;
    reference.backward()?;
    let mut cell = GpuHhCable64::from_cpu_f64(&gpu, &model)?;
    let input = gpu.upload_cable_f64(&x)?;
    let target = gpu.upload_cable_f64(&y)?;
    let before = gpu.transfer_stats();
    let tape = cell.training(&input, None)?;
    let (loss, g) = tape.mse_backward(&target)?;
    let rate = 0.0001;
    cell.sgd_step(&g, rate)?;
    let (_, replay) = tape.mse_backward(&target)?;
    let (updated, _) = cell.training(&input, None)?.mse_backward(&target)?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    close(&loss.to_cpu()?.data(), &reference.data(), 1e-11);
    assert!(updated.to_cpu()?.item()? < loss.to_cpu()?.item()?);
    assert_eq!(
        replay.grad_channels.to_cpu()?.data(),
        g.grad_channels.to_cpu()?.data()
    );
    for (updated, initial) in [
        (cell.channels(), model.channels()),
        (
            cell.synapse_log_gains().unwrap(),
            model.synapse_log_gains().unwrap(),
        ),
        (
            cell.geometry_log_gains().unwrap(),
            model.geometry_log_gains().unwrap(),
        ),
    ] {
        let expected = initial
            .data()
            .into_iter()
            .zip(initial.grad().unwrap())
            .map(|(p, d)| p - rate * d)
            .collect::<Vec<_>>();
        close(&updated.to_cpu()?.data(), &expected, 1e-12);
    }
    assert!(cell.sgd_step(&g, f64::NAN).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mixed_precision_reduces_before_rounding_to_f32() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let cell = HhCable::population(1, HhConfig::default(), DType::F32)?.with_gpu_f64(true);
    let model = GpuHhCable::from_cpu(&gpu, &cell)?;
    let x = gpu.upload(&Tensor::full(&[1, 3, 1], 8., DType::F32)?)?;
    let p = model.training(&x, None)?;
    let vjp = |seeds: Vec<f32>| -> Result<Vec<f64>> {
        let dy = gpu.upload(&Tensor::from_f32_values(seeds, vec![1, 3, 1])?)?;
        Ok(p.backward(&dy, None)?.grad_channels.to_cpu()?.data())
    };
    let tiny = vjp(vec![0., 1., 0.])?;
    let actual = vjp(vec![1e8, 1., -1e8])?;
    assert!(tiny.iter().any(|v| v.abs() > 1e-3));
    close(&actual, &tiny, 1e-7);
    Ok(())
}
