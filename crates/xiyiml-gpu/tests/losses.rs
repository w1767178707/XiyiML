//! Recreate the CUDA reference with python -B tools/generate_gpu_losses.py.
use xiyiml::{Result, Tensor};
use xiyiml_gpu::{Gpu, GpuTensor, losses::*};

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn classifier_step_updates_parameters_without_host_synchronization() -> Result<()> {
    use xiyiml::{
        DType,
        nn::{Linear, Module},
        random::Rng,
    };
    let gpu = Gpu::new()?;
    let classifier = Linear::new(2, 3, false, &mut Rng::new(1))?;
    classifier.to_dtype(DType::F32)?;
    classifier.weight.assign(&[0.; 6])?;
    let mut model = gpu.accelerate(&classifier)?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?)?;
    let labels = ClassTargets::new(&gpu, &[2, 0], 3, None)?;
    let before = gpu.transfer_stats();
    let value = model.step_with_loss(&[&x], 0.3, |out| {
        cross_entropy(&out[0], &labels, &ClassOptions::default())
    })?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.downloaded_bytes, stats.uploaded_bytes, stats.waits),
        (0, 0, 0)
    );
    assert!((value.to_cpu()?.data()[0] - 3.0_f64.ln()).abs() < 1e-6);
    model.sync_to_cpu()?;
    for (v, expected) in classifier
        .weight
        .data()
        .into_iter()
        .zip([-0.05, 0.10, -0.05, -0.05, 0.10, -0.05])
    {
        assert!((v - expected).abs() < 1e-6);
    }
    Ok(())
}

mod single {
    use super::*;
    type Real = f32;
    const TOL: f64 = 2e-5;
    const DATA: &str = include_str!("fixtures/losses.tsv");
    fn widen(x: Real) -> f64 {
        f64::from(x)
    }
    fn upload(gpu: &Gpu, data: Vec<Real>, shape: Vec<usize>) -> Result<GpuTensor> {
        gpu.upload(&Tensor::from_f32_values(data, shape)?)
    }
    include!("losses/cuda.rs");
    include!("losses/structured.rs");
}
use single::{check, reference};

mod double {
    use xiyiml::{Result, Tensor};
    use xiyiml_gpu::{Gpu, GpuTensor64 as GpuTensor, losses::double::*};
    type Real = f64;
    const TOL: f64 = 1e-11;
    const DATA: &str = include_str!("fixtures/losses64.tsv");
    fn widen(x: Real) -> f64 {
        x
    }
    fn upload(gpu: &Gpu, data: Vec<Real>, shape: Vec<usize>) -> Result<GpuTensor> {
        gpu.upload_f64(&Tensor::new(data, shape)?)
    }
    include!("losses/cuda.rs");
    include!("losses/structured.rs");

    #[test]
    #[ignore = "requires hardware Vulkan compute with shader_float64"]
    fn cuda_update_steps_with_device_loss() -> Result<()> {
        use xiyiml::{
            nn::{Linear, Module},
            optim::AdamConfig,
            random::Rng,
        };
        use xiyiml_gpu::Device;
        let gpu = Gpu::new()?;
        let input = |key: &str| {
            let (s, d) = reference(key);
            upload(&gpu, d, s)
        };
        let x = input("update_x")?;
        let y = input("update_y")?;
        for kind in ["sgd", "adam", "ams"] {
            let model = Linear::new(2, 2, false, &mut Rng::new(14))?;
            model.to_dtype(xiyiml::DType::F64)?;
            model.weight.assign(&reference("update_w").1)?;
            let mut runner = Device::Gpu(&gpu).bind_f64(&model)?;
            let objective = |values: &[GpuTensor]| {
                binary_cross_entropy_with_logits(&values[0], &y, None, None, Reduction::Mean)
            };
            let verify = |i: usize, loss: f64| {
                let value = reference(&format!("{kind}_loss_{i}")).1[0];
                assert!(
                    (loss - value).abs() < TOL,
                    "{kind} step {i} {loss} != {value}"
                );
            };
            if kind == "sgd" {
                for i in 0..4 {
                    verify(i, runner.step_with_loss_f64(&[&x], 0.013, objective)?);
                    runner.sync_to_cpu()?;
                    check(&format!("sgd_w_{i}"), &gpu.upload_f64(&model.weight)?)?;
                }
            } else {
                let mut adam = runner.adam(AdamConfig {
                    learning_rate: 0.013,
                    amsgrad: kind == "ams",
                    decoupled_weight_decay: kind == "ams",
                    weight_decay: if kind == "ams" { 0.01 } else { 0.0 },
                    ..Default::default()
                })?;
                assert!(
                    adam.step_with_loss_f64(&[&x], |out| Ok((out[0].clone(), vec![])))
                        .is_err()
                );
                assert_eq!(adam.steps(), 0);
                for i in 0..4 {
                    verify(i, adam.step_with_loss_f64(&[&x], objective)?);
                    assert_eq!(adam.steps(), (i + 1) as u64);
                    let w = input(&format!("{kind}_w_{i}"))?;
                    let expect = x.matmul_transposed(&w)?.to_cpu()?;
                    let got = adam.predict(&x.to_cpu()?)?;
                    for (a, b) in expect.data().iter().zip(got.data()) {
                        assert!((a - b).abs() < TOL, "{kind} step {i} {a} != {b}");
                    }
                }
                drop(adam);
                runner.sync_to_cpu()?;
                check(&format!("{kind}_w_3"), &gpu.upload_f64(&model.weight)?)?;
            }
        }
        Ok(())
    }
}
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn legacy_targets_match_cuda_on_spatial_logits_and_large_mse_gradients() -> Result<()> {
    use xiyiml::{
        DType,
        nn::{ForwardGraph, Linear, Module, RegressionLoss},
        random::Rng,
    };
    use xiyiml_gpu::Target;
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(17);
    let (shape, values) = reference("z");
    let z = gpu.upload(&Tensor::from_f32_values(values, shape)?)?;
    let labels = gpu.class_labels(&[2, 1, 1, 0])?;
    for target in [Target::Classes(&[2, 1, 1, 0]), Target::Resident(&labels)] {
        let layer = Linear::new(2, 2, false, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let initial = [1., 0., 0., 1.];
        layer.weight.assign(&initial)?;
        let mut model = gpu.accelerate(&layer)?;
        let value = model.step(&z, target, 0.1)?;
        check("spatial_ce", &value)?;
        model.sync_to_cpu()?;
        let (_, grad) = reference("spatial_ce.0");
        for ((a, b), g) in layer.weight.data().into_iter().zip(initial).zip(grad) {
            assert!((a - (b - 0.1 * f64::from(g))).abs() < 2e-5);
        }
        assert!(model.step(&z, Target::Classes(&[0, 1]), 0.1).is_err());
    }
    let (shape, data) = reference("huge");
    let huge = gpu.upload(&Tensor::from_f32_values(data, shape)?)?;
    let zeros = huge.scale(0.)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        Ok(vec![g.regression_loss(x[0], x[1], RegressionLoss::Mse)?])
    })?;
    let one = gpu.upload(&Tensor::from_f32_values(vec![1.], vec![])?)?;
    let model = gpu.accelerate_graph(&graph)?;
    let pass = model.vjp(&[&huge, &zeros], &[&one])?;
    check("mse_overflow.0", pass.inputs[0].as_ref().unwrap())?;
    for width in [4, 256] {
        let layer = Linear::new(1, width, false, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&vec![0.; width])?;
        let mut model = gpu.accelerate(&layer)?;
        let target = gpu.upload(&Tensor::from_f32_values(
            vec![-2e38; width],
            vec![1, width],
        )?)?;
        model.step(&one.reshape(&[1, 1])?, Target::Mse(&target), 0.1)?;
        model.sync_to_cpu()?;
        for a in layer.weight.data() {
            let expected = -0.1 * 4e38 / width as f64;
            assert!((a / expected - 1.).abs() < 1e-5);
        }
    }
    Ok(())
}
