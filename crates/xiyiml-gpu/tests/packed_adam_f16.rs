use xiyiml::{
    DType, Result, Tensor,
    amp::StepOutcome,
    checkpoint,
    nn::{ForwardGraph, Linear, Module},
    optim::{AdamConfig, ParameterGroupState},
};
use xiyiml_gpu::{AcceleratedAdam16, Gpu, GpuTensor16};

fn layer() -> Result<Linear> {
    let layer = Linear::from_weights(
        Tensor::from_f32_slice(&[0.; 3], &[1, 3])?,
        Some(Tensor::from_f32_slice(&[0.], &[1])?),
    )?;
    for p in layer.parameters() {
        p.set_requires_grad(true)?;
    }
    Ok(layer)
}
fn half(gpu: &Gpu, x: &[f32], shape: &[usize]) -> Result<GpuTensor16> {
    gpu.upload16(&Tensor::from_f32_slice(x, shape)?.to_dtype(DType::F16)?)
}
fn weights(opt: &AcceleratedAdam16<'_>) -> Result<Vec<Vec<f64>>> {
    opt.model()
        .parameters()
        .iter()
        .map(|p| Ok(p.to_cpu()?.data()))
        .collect()
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn rms_moments_cover_both_ends_of_half_range_and_restore_exactly() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    let path = std::env::temp_dir().join(format!(
        "xiyi-native-adam-{}.safetensors",
        std::process::id()
    ));
    let g = [
        Some(half(&gpu, &[1. / 1024., 0., 512.], &[1, 3])?),
        Some(half(&gpu, &[-0.5], &[1])?),
    ];
    let groups = [0, 1].map(|index| ParameterGroupState {
        parameter_indices: vec![index],
        learning_rate: 0.5 / (index + 1) as f64,
        weight_decay: 0.125,
    });
    for amsgrad in [false, true] {
        let mut model = gpu.accelerate16(&layer, DType::F16)?;
        let mut opt = model.adam_f16_with_groups(
            &groups,
            AdamConfig {
                beta1: 0.5,
                beta2: 0.75,
                amsgrad,
                decoupled_weight_decay: amsgrad,
                ..Default::default()
            },
        )?;
        assert_eq!(opt.moment_dtype(), DType::F16);
        assert_eq!(opt.state_bytes(), if amsgrad { 28 } else { 16 });
        assert_eq!(opt.apply_gradients(&g)?, StepOutcome::Applied);
        assert_eq!(weights(&opt)?, [vec![-0.5, 0., -0.5], vec![0.25]]);
        let bad = [g[0].clone(), Some(half(&gpu, &[f32::NAN], &[1])?)];
        assert_eq!(opt.apply_gradients(&bad)?, StepOutcome::SkippedNonFinite);
        assert_eq!(opt.steps(), 1);
        assert_eq!(opt.parameter_steps(), [1, 1]);
        opt.save_checkpoint(&path, &Default::default(), None)?;
        let mut records = checkpoint::load_named_tensors(&path)?;
        let h = &mut records
            .iter_mut()
            .find(|(k, _)| k == "packed/history/0")
            .unwrap()
            .1;
        assert_eq!(h.dtype(), DType::F16);
        let width = 2 + usize::from(amsgrad);
        for (row, want) in h.data().chunks_exact(width).zip([1. / 2048., 0., 256.]) {
            assert_eq!(row[0], want);
            assert_eq!(row[1], want);
            if amsgrad {
                assert_eq!(row[2], want);
            }
        }
        let mut net = gpu.accelerate16(&layer, DType::F16)?;
        let (mut restored, _, _) = net.resume_adam(&path)?;
        assert_eq!(restored.moment_dtype(), DType::F16);
        assert_eq!(restored.parameter_groups(), groups);
        *h = h.to_dtype(DType::BF16)?;
        checkpoint::save_named_tensors(&path, &records)?;
        assert!(restored.load_checkpoint(&path).is_err());
        // Negative RMS cannot be produced by a valid update.
        let invalid = Tensor::full(&[3, width], -0.25, DType::F16)?;
        records
            .iter_mut()
            .find(|(name, _)| name == "packed/history/0")
            .unwrap()
            .1 = invalid;
        checkpoint::save_named_tensors(&path, &records)?;
        assert!(restored.load_checkpoint(&path).is_err());
        assert_eq!(restored.steps(), 1);
        assert_eq!(weights(&restored)?, weights(&opt)?);
        for _ in 0..4 {
            assert_eq!(restored.apply_gradients(&g)?, StepOutcome::Applied);
            assert_eq!(opt.apply_gradients(&g)?, StepOutcome::Applied);
            assert_eq!(weights(&restored)?, weights(&opt)?);
        }
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn native_adam_rejects_bf16_and_skips_entire_overflowing_update() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    assert!(
        gpu.accelerate16(&layer, DType::BF16)?
            .adam_f16(Default::default())
            .is_err()
    );
    let mut model = gpu.accelerate16(&layer, DType::F16)?;
    let mut opt = model.adam_f16(AdamConfig {
        learning_rate: 1e6,
        ..Default::default()
    })?;
    let g = [Some(half(&gpu, &[1.; 3], &[1, 3])?), None];
    assert_eq!(opt.apply_gradients(&g)?, StepOutcome::SkippedNonFinite);
    assert_eq!(opt.steps(), 0);
    assert_eq!(weights(&opt)?, [vec![0.; 3], vec![0.]]);
    opt.set_learning_rate(0.01)?;
    assert_eq!(opt.apply_gradients(&g)?, StepOutcome::Applied);
    assert_eq!(opt.parameter_steps(), [1, 0]);
    assert!((weights(&opt)?[0][0] + 0.01).abs() < 0.00003);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn half_logsoftmax_reduces_exp_and_reverse_seed_in_half() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = ForwardGraph::build(|g, x| g.log_softmax(x, 1))?;
    let mut graph = gpu.accelerate_graph16(&net, DType::F16)?;
    let x = half(&gpu, &[0., -100., -8., -100.], &[1, 4])?;
    let flat = half(&gpu, &[0.; 4], &[1, 4])?;
    // In the tree, lanes 0 and 2 combine first. 2048 + 1 rounds back to 2048.
    let dy = half(&gpu, &[2048., -2048., 1., 0.], &[1, 4])?;
    for narrow in [false, true, false] {
        graph.set_f16_reductions(narrow)?;
        let y = graph.forward(&x)?.to_cpu()?.data()[0];
        assert_eq!(y == 0., narrow);
        let vjp = graph.vjp(&[&flat], &[&dy])?;
        let dx = vjp.inputs[0].as_ref().unwrap().to_cpu()?.data()[3];
        if narrow {
            assert_eq!(dx, 0.);
        } else {
            assert!((dx + 0.25).abs() < 0.001);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn adamw_graph_mse_matches_wide_history_for_moderate_gradients() -> Result<()> {
    use xiyiml::amp::{GradScaler, GradScalerConfig};
    use xiyiml_gpu::Target;
    let gpu = Gpu::new()?;
    let layer = layer()?;
    let mut narrow = gpu.accelerate16(&layer, DType::F16)?;
    let mut reference = gpu.accelerate16(&layer, DType::F16)?;
    let cfg = AdamConfig {
        learning_rate: 0.01,
        decoupled_weight_decay: true,
        weight_decay: 0.125,
        amsgrad: true,
        ..Default::default()
    };
    let mut opt = narrow.adam_f16(cfg.clone())?;
    let mut wide = reference.adam(cfg)?;
    let scaler = || {
        GradScaler::new(GradScalerConfig {
            init_scale: 128.,
            ..Default::default()
        })
    };
    let (mut a, mut b) = (scaler()?, scaler()?);
    let x = half(&gpu, &[0.25, 0.5, 1.0, -0.5, 1.0, -0.75], &[2, 3])?;
    let y = gpu.upload(&Tensor::from_f32_slice(&[0.75, -0.25], &[2, 1])?)?;
    for _ in 0..8 {
        let (loss, status) = opt.step(&x, Target::Mse(&y), &mut a)?;
        let (expected, reference) = wide.step(&x, Target::Mse(&y), &mut b)?;
        assert_eq!(status, StepOutcome::Applied);
        assert_eq!(reference, StepOutcome::Applied);
        assert!((loss.to_cpu()?.item()? - expected.to_cpu()?.item()?).abs() < 0.002);
    }
    for (value, expected) in weights(&opt)?
        .into_iter()
        .flatten()
        .zip(weights(&wide)?.into_iter().flatten())
    {
        assert!((value - expected).abs() < 0.0005, "{value} vs {expected}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn subnormal_rms_does_not_amplify_a_tiny_gradient_or_the_next_zero_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    let tiny = 2f32.powi(-21);
    let g = [Some(half(&gpu, &[tiny, -tiny, 0.], &[1, 3])?), None];
    let zero = [Some(half(&gpu, &[0.; 3], &[1, 3])?), None];
    for amsgrad in [false, true] {
        let mut model = gpu.accelerate16(&layer, DType::F16)?;
        let mut opt = model.adam_f16(AdamConfig {
            amsgrad,
            learning_rate: 0.001,
            ..Default::default()
        })?;
        assert_eq!(opt.apply_gradients(&g)?, StepOutcome::Applied);
        let first = weights(&opt)?;
        let expected = 0.001 * f64::from(tiny) / (f64::from(tiny) + 1e-8);
        assert!((first[0][0] + expected).abs() < 1e-6, "{:?}", first[0]);
        assert_eq!(first[0][1], -first[0][0]);
        assert_eq!(first[0][2], 0.);
        assert_eq!(opt.apply_gradients(&zero)?, StepOutcome::Applied);
        assert_eq!(weights(&opt)?, first);
        assert_eq!(opt.parameter_steps(), [2, 0]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn native_adam_corrects_tiny_coupled_decay_before_half_storage() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    layer.weight.assign(&[1., -1., 0.])?;
    let zero = [Some(half(&gpu, &[0.; 3], &[1, 3])?), None];
    let near_one = 1. - 2f64.powi(-24);
    for (exp, beta1, beta2) in [(-90, 0.5, 0.75), (-126, near_one, near_one)] {
        let tiny = 2f64.powi(exp);
        let mut model = gpu.accelerate16(&layer, DType::F16)?;
        let mut opt = model.adam_f16(AdamConfig {
            beta1,
            beta2,
            learning_rate: 0.5,
            epsilon: tiny,
            weight_decay: tiny,
            decoupled_weight_decay: false,
            amsgrad: true,
        })?;
        // For |w|=1, decay alone gives |m_hat|=sqrt(v_hat)=epsilon.
        // Squaring the gradient loses v in F32. The second case loses m too.
        assert_eq!(opt.apply_gradients(&zero)?, StepOutcome::Applied);
        assert_eq!(weights(&opt)?[0], [0.75, -0.75, 0.]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn tiny_first_moment_gets_corrected_before_storage_even_when_rms_is_normal() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    for beta1 in [1. - 2f64.powi(-24), 0.9995] {
        let mut model = gpu.accelerate16(&layer, DType::F16)?;
        let mut opt = model.adam_f16(AdamConfig {
            beta1,
            beta2: 0.75,
            learning_rate: 0.125,
            ..Default::default()
        })?;
        // The first pair has a normal RMS (2^-14) but its momentum can
        // round to zero. The final lane reaches the largest finite F16.
        let g = 2f32.powi(-13);
        let gradients = [Some(half(&gpu, &[g, -g, 65504.], &[1, 3])?), None];
        assert_eq!(opt.apply_gradients(&gradients)?, StepOutcome::Applied);
        assert_eq!(weights(&opt)?[0], [-0.125, 0.125, -0.125]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn shared_adamw_coefficients_follow_local_steps_and_rate_changes() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    let all = [
        Some(half(&gpu, &[1.; 3], &[1, 3])?),
        Some(half(&gpu, &[1.], &[1])?),
    ];
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let mut model = gpu.accelerate16(&layer, DType::F16)?;
        let cfg = AdamConfig {
            beta1: 0.5,
            beta2: 0.75,
            learning_rate: 0.125,
            weight_decay: 0.5,
            decoupled_weight_decay: true,
            ..Default::default()
        };
        let mut opt = if dtype == DType::F16 {
            model.adam_f16(cfg)?
        } else {
            model.adam_with_moments(cfg, dtype)?
        };
        assert_eq!(
            opt.apply_gradients(&[all[0].clone(), None])?,
            StepOutcome::Applied
        );
        opt.set_learning_rate(0.25)?;
        assert_eq!(opt.apply_gradients(&all)?, StepOutcome::Applied);
        assert_eq!(opt.parameter_steps(), [2, 1]);
        let after = weights(&opt)?;
        // For unit gradients the ideal bias-corrected ratio stays one
        // regardless of how many updates each parameter has seen.
        for w in &after[0] {
            assert!((w + 0.359375).abs() < 0.0005, "{dtype:?} {after:?}");
        }
        assert_eq!(after[1], [-0.25]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan SHADER_F16"]
fn zero_second_decay_keeps_finite_scaled_momentum_when_gradient_vanishes() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = layer()?;
    let mut model = gpu.accelerate16(&layer, DType::F16)?;
    let mut opt = model.adam_f16(AdamConfig {
        beta1: 0.5,
        beta2: 0.,
        epsilon: 1e-35,
        learning_rate: 1e-35,
        ..Default::default()
    })?;
    for g in [65504., 0.] {
        let gradients = [Some(half(&gpu, &[g; 3], &[1, 3])?), None];
        assert_eq!(opt.apply_gradients(&gradients)?, StepOutcome::Applied);
    }
    // m_hat / epsilon exceeds F32, but lr * m_hat / epsilon is finite.
    assert!((weights(&opt)?[0][0] + 65504. / 3.).abs() <= 8.);
    Ok(())
}
