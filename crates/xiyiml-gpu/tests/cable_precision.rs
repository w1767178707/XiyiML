use xiyiml::{
    DType, Result, Tensor,
    snn::{HhCable, HhConfig, HhMorphology, HhSolver, HhSynapse},
};
use xiyiml_gpu::{Gpu, GpuHhCable};

fn error(reference: &[f64], other: &[f64]) -> f64 {
    assert_eq!(reference.len(), other.len());
    reference
        .iter()
        .zip(other)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs() / (1. + a.abs())
        })
        .fold(0., f64::max)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn double_precision_history_and_initial_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let f32_model = HhCable::population(48, HhConfig::default(), DType::F32)?;
    let wide = f32_model.with_gpu_f64(true);
    if !gpu.supports_cable_f64() {
        assert!(GpuHhCable::from_cpu(&gpu, &wide).is_err());
        return Ok(());
    }
    let exact = HhCable::population(48, HhConfig::default(), DType::F64)?;
    exact.channels().assign(&wide.channels().data())?;
    let plain = HhCable::population(48, HhConfig::default(), DType::F32)?;
    let shape = [192, 3, 48];
    let x = Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|j: usize| 5. + (j % 48) as f32 * 0.25 + (j % 7) as f32 * 0.05)
            .collect(),
        shape.to_vec(),
    )?;
    let dy = Tensor::from_f32_values(
        (0..x.numel())
            .map(|i| ((i * 19 % 101) as f32 - 50.) / 80.)
            .collect(),
        shape.to_vec(),
    )?;
    let initial = wide.initial_state(&[3])?;
    let init64 = Tensor::parameter(initial.data(), initial.shape())?;
    let (y, _) = exact.multi_step_with_state(&x.to_dtype(DType::F64)?, Some(&init64))?;
    y.backward_with_grad(&dy.data())?;
    let (x, initial, dy) = (gpu.upload(&x)?, gpu.upload(&initial)?, gpu.upload(&dy)?);
    let run = |model: &HhCable| -> Result<_> {
        let device = GpuHhCable::from_cpu(&gpu, model)?;
        let tape = device.training(&x, Some(&initial))?;
        let grad = tape.backward(&dy, None)?;
        let (inference, _) = device.multi_step_with_state(&x, Some(&initial))?;
        let out = tape.output().to_cpu()?.data();
        assert_eq!(inference.to_cpu()?.data(), out);
        Ok((
            error(&y.data(), &out),
            error(&init64.grad().unwrap(), &grad.grad_initial.to_cpu()?.data()),
            tape.workspace_bytes(),
        ))
    };
    let fast = run(&plain)?;
    let precise = run(&wide)?;
    println!(
        "F32 and F64 maximum scaled voltage, initial gradient errors and history bytes {fast:?} {precise:?}"
    );
    assert_eq!(precise.2, fast.2 * 2);
    assert!(precise.0 < 2e-6 && precise.1 < 2e-6);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wide_coupled_solver_and_learned_geometry() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut morphology = HhMorphology::new();
    let root = morphology.soma(20.)?;
    morphology.branch(root, 80., 2., 100., 3)?;
    let post = morphology.soma(16.)?;
    let model = HhCable::new(morphology, HhConfig::default(), DType::F32)?
        .with_synapses(vec![HhSynapse {
            v_half: -62.,
            ..HhSynapse::excitatory(root, post, 0.3)
        }])?
        .with_trainable_geometry()?
        .with_solver(HhSolver::Implicit, 2)?
        .with_gpu_f64(true);
    model.set_compartment_scale(1, 0.96, 1.1, 0.9)?;
    let x = Tensor::full(&[14, 3, 5], 8., DType::F32)?;
    let y = model.multi_step_with_state(&x, None)?.0;
    y.sum()?.backward()?;
    let pass = GpuHhCable::from_cpu(&gpu, &model)?.training(&gpu.upload(&x)?, None)?;
    let g = pass.backward(
        &gpu.upload(&Tensor::full(&x.shape(), 1., DType::F32)?)?,
        None,
    )?;
    assert!(error(&y.data(), &pass.output().to_cpu()?.data()) < 2e-5);
    assert!(
        error(
            &model.geometry_log_gains().unwrap().grad().unwrap(),
            &g.grad_geometry_log_gains.unwrap().to_cpu()?.data()
        ) < 3e-4
    );
    Ok(())
}
