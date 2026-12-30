use xiyiml::{
    DType, Result, Tensor,
    amp::StepOutcome,
    checkpoint,
    nn::{Linear, Module},
    optim::{AdamConfig, ParameterGroupState},
    random::Rng,
};
use xiyiml_gpu::{AcceleratedAdam16, Gpu, GpuTrainingState};

fn weights(opt: &AcceleratedAdam16<'_>) -> Result<Vec<Vec<f64>>> {
    opt.model()
        .parameters()
        .iter()
        .map(|p| Ok(p.to_cpu()?.data()))
        .collect()
}
fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compact_moments_with_odd_amsgrad_lanes_resume_exactly() -> Result<()> {
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!(
        "xiyi-bf16-moments-{}.safetensors",
        std::process::id()
    ));
    for dt in [DType::F16, DType::BF16] {
        for amsgrad in [true, false] {
            let layer = Linear::new(3, 1, true, &mut Rng::new(123))?;
            layer.to_dtype(DType::F32)?;
            let mut model = gpu.accelerate16(&layer, dt)?;
            let config = AdamConfig {
                beta1: 0.75,
                beta2: 0.875,
                amsgrad,
                decoupled_weight_decay: amsgrad,
                ..Default::default()
            };
            let groups = [0, 1].map(|i| ParameterGroupState {
                parameter_indices: vec![i],
                learning_rate: 0.0125 / (1 + i) as f64,
                weight_decay: 0.,
            });
            assert!(model.adam_with_moments(config.clone(), DType::F16).is_err());
            let mut opt = model.adam_with_group_moments(&groups, config.clone(), DType::BF16)?;
            assert_eq!(opt.moment_dtype(), DType::BF16);
            assert_eq!(opt.state_bytes(), if amsgrad { 28 } else { 16 });
            let compact = |values: &[f32], shape: &[usize]| {
                gpu.upload16(&Tensor::from_f32_slice(values, shape)?.to_dtype(dt)?)
            };
            let mut state = [[0f32; 3]; 4];
            let mut last = vec![];
            for j in 0..6 {
                let grad = [0.75, -0.46875, 0.0390625, 0.203125].map(|v| v * (6 - j) as f32);
                for (row, g) in state.iter_mut().zip(grad) {
                    row[0] = round_bf16(row[0] * 0.75 + g * 0.25);
                    row[1] = round_bf16(row[1] * 0.875 + g * 0.125 * g);
                    row[2] = row[1].max(row[2]);
                }
                last = vec![
                    Some(compact(&grad[..3], &[1, 3])?),
                    Some(compact(&grad[3..], &[1])?),
                ];
                assert_eq!(opt.apply_gradients(&last)?, StepOutcome::Applied);
            }
            let old = weights(&opt)?;
            assert_eq!(
                opt.apply_gradients(&[last[0].clone(), Some(compact(&[f32::NAN], &[1])?)])?,
                StepOutcome::SkippedNonFinite
            );
            assert_eq!(opt.steps(), 6);
            assert_eq!(old, weights(&opt)?);
            opt.save_checkpoint(&path, &GpuTrainingState::default(), None)?;
            let mut records = checkpoint::load_named_tensors(&path)?;
            let lanes = if amsgrad { 3 } else { 2 };
            for (idx, rows) in [&state[..3], &state[3..]].iter().enumerate() {
                let h = &records
                    .iter()
                    .find(|(k, _)| *k == format!("packed/history/{idx}"))
                    .unwrap()
                    .1;
                assert_eq!(h.dtype(), DType::BF16);
                assert_eq!(h.shape(), [rows.len(), lanes]);
                let expected: Vec<_> = rows
                    .iter()
                    .flat_map(|r| r[..lanes].iter().map(|x| f64::from(*x)))
                    .collect();
                assert_eq!(h.data(), expected);
            }
            let mut fresh = gpu.accelerate16(&layer, dt)?;
            let (mut restored, _, _) = fresh.resume_adam(&path)?;
            assert_eq!(restored.moment_dtype(), DType::BF16);
            assert_eq!(restored.state_bytes(), opt.state_bytes());
            assert_eq!(restored.parameter_groups(), opt.parameter_groups());
            assert_eq!(restored.parameter_steps(), opt.parameter_steps());
            let h = &mut records
                .iter_mut()
                .find(|(k, _)| k == "packed/history/1")
                .unwrap()
                .1;
            *h = h.to_dtype(DType::F32)?;
            checkpoint::save_named_tensors(&path, &records)?;
            assert!(restored.load_checkpoint(&path).is_err());
            assert_eq!(restored.steps(), 6);
            for _ in 0..3 {
                assert_eq!(restored.apply_gradients(&last)?, StepOutcome::Applied);
                assert_eq!(opt.apply_gradients(&last)?, StepOutcome::Applied);
                assert_eq!(weights(&restored)?, weights(&opt)?);
            }
        }
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bf16_adam_normalizes_a_gradient_whose_square_underflows_f32() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(2, 1, false, &mut Rng::new(7))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[0., 0.])?;
    // With g=2^-74 and beta2=11/16, (1-beta2)*g^2 is 0.625 units of
    // the least F32 subnormal. Even a nonzero rounded v distorts the step.
    for (exp, beta2) in [(-90, 0.75), (-74, 0.6875), (-126, 1. - 2f64.powi(-24))] {
        let g = 2f64.powi(exp);
        let gradients = [Some(gpu.upload16(&Tensor::new_with_dtype(
            vec![g, -g],
            [1, 2],
            DType::BF16,
        )?)?)];
        for history in [DType::F32, DType::BF16] {
            for amsgrad in [false, true] {
                let mut model = gpu.accelerate16(&layer, DType::BF16)?;
                let mut opt = model.adam_with_moments(
                    AdamConfig {
                        learning_rate: 0.5,
                        epsilon: g,
                        beta1: 0.5,
                        beta2,
                        amsgrad,
                        ..Default::default()
                    },
                    history,
                )?;
                assert_eq!(opt.apply_gradients(&gradients)?, StepOutcome::Applied);
                // The corrected RMS is |g|, even if the raw moment loses precision.
                assert_eq!(
                    weights(&opt)?[0],
                    [-0.25, 0.25],
                    "exp {exp}, {history:?}, amsgrad {amsgrad}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bf16_amsgrad_keeps_the_previous_peak_when_the_gradient_square_underflows() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(1, 1, false, &mut Rng::new(7))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[0.])?;
    let tiny = 2f64.powi(-126);
    for history in [DType::F32, DType::BF16] {
        let mut model = gpu.accelerate16(&layer, DType::BF16)?;
        let mut opt = model.adam_with_moments(
            AdamConfig {
                learning_rate: 0.5,
                epsilon: tiny,
                beta1: 0.,
                beta2: 0.,
                amsgrad: true,
                ..Default::default()
            },
            history,
        )?;
        // With beta2=0 only the AMSGrad peak retains the first large seed.
        // Ignoring it would erroneously take another step of size 0.25.
        for g in [1., tiny] {
            let grad = gpu.upload16(&Tensor::full(&[1, 1], g, DType::BF16)?)?;
            assert_eq!(opt.apply_gradients(&[Some(grad)])?, StepOutcome::Applied);
            assert_eq!(weights(&opt)?[0], [-0.5]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn bf16_adam_first_moment_underflow_preserves_the_corrected_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(2, 1, false, &mut Rng::new(7))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[0., 0.])?;
    // The gradient and epsilon are normal. The first moment is 2^-150,
    // which rounds to zero in F32 before bias correction.
    let g = 2f64.powi(-126);
    let gradients = [Some(gpu.upload16(&Tensor::new_with_dtype(
        vec![g, -g],
        [1, 2],
        DType::BF16,
    )?)?)];
    for history in [DType::F32, DType::BF16] {
        let mut model = gpu.accelerate16(&layer, DType::BF16)?;
        let mut opt = model.adam_with_moments(
            AdamConfig {
                learning_rate: 0.5,
                beta1: 1. - 2f64.powi(-24),
                beta2: 0.,
                epsilon: g,
                ..Default::default()
            },
            history,
        )?;
        assert_eq!(opt.apply_gradients(&gradients)?, StepOutcome::Applied);
        assert_eq!(weights(&opt)?[0], [-0.25, 0.25]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn large_adam_epsilon_does_not_erase_a_representable_bf16_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(1, 1, false, &mut Rng::new(7))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[0.])?;
    let g = 2f64.powi(-50);
    let gradients = [Some(gpu.upload16(&Tensor::full(
        &[1, 1],
        g,
        DType::BF16,
    )?)?)];
    for history in [DType::F32, DType::BF16] {
        let mut model = gpu.accelerate16(&layer, DType::BF16)?;
        // g / epsilon is below F32's smallest subnormal. The corrected
        // update is still exactly g at BF16 precision because lr=epsilon.
        let mut opt = model.adam_with_moments(
            AdamConfig {
                learning_rate: 2f64.powi(110),
                epsilon: 2f64.powi(110),
                beta1: 0.,
                beta2: 0.,
                ..Default::default()
            },
            history,
        )?;
        assert_eq!(opt.apply_gradients(&gradients)?, StepOutcome::Applied);
        assert_eq!(weights(&opt)?[0], [-g]);
    }
    Ok(())
}
