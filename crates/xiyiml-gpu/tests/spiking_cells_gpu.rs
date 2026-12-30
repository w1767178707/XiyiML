use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    snn::{AnalogActivation, Neuron, NeuronConfig, Reset, SpikingCell, SpikingLayer, Surrogate},
};
use xiyiml_gpu::{Accelerate, Gpu, GpuTensor};

fn close(t: &GpuTensor, expected: &[f64]) -> Result<()> {
    let values = t.to_cpu()?.data();
    assert_eq!(values.len(), expected.len());
    for (index, (v, w)) in values.into_iter().zip(expected).enumerate() {
        assert!(
            (v - w).abs() < 5e-5 * (1. + w.abs()),
            "element {index}: {v} vs {w}"
        );
    }
    Ok(())
}

fn compare(gpu: &Gpu, cell: impl SpikingCell + 'static, mode: StepMode, rate: bool) -> Result<()> {
    let mut layer = if rate {
        SpikingLayer::rate(cell)
    } else {
        SpikingLayer::sequence(cell)
    };
    layer.set_step_mode(mode);
    let shape = match mode {
        StepMode::BatchFirst => vec![2, 7, 3, 5],
        StepMode::TimeMajor => vec![7, 2, 3, 5],
        StepMode::TimeLast => vec![2, 3, 5, 7],
        StepMode::Single => vec![2, 3, 5],
    };
    let x = Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i: usize| ((i * 13 + i / 7 * 5 + 17) % 49) as f32 / 16. - 1.25)
            .collect(),
        shape,
    )?;
    x.set_requires_grad(true)?;
    let mut bound = layer.accelerate(gpu)?;
    assert!(bound.cpu_layers().is_empty());
    let y = layer.forward(&x)?;
    let seed = Tensor::from_f32_values(
        (0..y.numel())
            .map(|i| (i * 7 % 13) as f32 / 16. - 0.375)
            .collect(),
        y.shape(),
    )?;
    y.backward_with_grad(&seed.data())?;
    let (gx, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
    let start = gpu.transfer_stats();
    let prediction = bound.forward(&gx)?;
    let vjp = bound.vjp(&[&gx], &[&dy])?;
    let delta = gpu.transfer_stats().since(start);
    assert_eq!(
        (delta.uploaded_bytes, delta.downloaded_bytes, delta.waits),
        (0, 0, 0)
    );
    assert_eq!(prediction.shape(), y.shape());
    close(&prediction, &y.data())?;
    close(&vjp.outputs[0], &y.data())?;
    close(vjp.inputs[0].as_ref().unwrap(), &x.grad().unwrap())?;
    let params = layer.parameters();
    assert_eq!(vjp.parameters.len(), params.len());
    for (grad, param) in vjp.parameters.iter().zip(&params) {
        if param.requires_grad() {
            close(grad.as_ref().unwrap(), &param.grad().unwrap())?;
        }
    }
    if params.iter().any(Tensor::requires_grad) {
        let expected: Vec<_> = params
            .iter()
            .map(|p| {
                let mut data = p.data();
                if let Some(grad) = p.grad() {
                    for (value, d) in data.iter_mut().zip(grad) {
                        *value -= d / 1024.;
                    }
                }
                data
            })
            .collect();
        bound.step_gradients(&[&gx], &[&dy], 1. / 1024.)?;
        bound.sync_to_cpu()?;
        for (param, want) in params.iter().zip(expected) {
            for (v, w) in param.data().iter().zip(want) {
                assert!((v - w).abs() < 1e-5, "updated parameter {v} != {w}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn multi_level_ternary_and_auxiliary_states_match_cpu() -> Result<()> {
    use StepMode::*;
    let gpu = Gpu::new()?;
    let cfg = NeuronConfig {
        threshold: 0.75,
        reset: Reset::Hard(-0.25),
        surrogate: Surrogate::ATan { alpha: 2. },
        detach_reset: false,
    };
    let soft = NeuronConfig {
        reset: Reset::Soft,
        detach_reset: true,
        ..cfg
    };
    compare(
        &gpu,
        Neuron::ilif(2., 0.5, 3, None, false)?,
        BatchFirst,
        false,
    )?;
    compare(
        &gpu,
        Neuron::ilif(2., 0.5, 3, Some((-0.5, 1.5)), true)?,
        TimeMajor,
        true,
    )?;
    compare(&gpu, Neuron::ternary_if(cfg)?, TimeLast, false)?;
    compare(
        &gpu,
        Neuron::ternary_lif(2., false, soft)?,
        BatchFirst,
        true,
    )?;
    compare(&gpu, Neuron::cuba_lif(0.5, 0.75, cfg)?, TimeMajor, false)?;
    compare(&gpu, Neuron::clif(2., 0.75, cfg.surrogate)?, TimeLast, true)?;
    compare(&gpu, Neuron::izhikevich_node()?, TimeMajor, false)?;
    compare(
        &gpu,
        Neuron::adaptive_qif(
            xiyiml::snn::QifConfig {
                tau: 2.5,
                v_rest: -0.25,
                neuron: soft,
                ..Default::default()
            },
            3.,
            0.25,
            0.125,
            0.25,
        )?,
        BatchFirst,
        true,
    )?;
    compare(
        &gpu,
        Neuron::alif(2., true, 0.5, 0.125, soft)?,
        TimeMajor,
        false,
    )?;
    compare(
        &gpu,
        Neuron::half_threshold_if(1., cfg.surrogate, true)?,
        Single,
        false,
    )?;
    compare(&gpu, Neuron::raf(-0.5, 1., 0.125, cfg)?, BatchFirst, false)?;
    compare(&gpu, Neuron::non_spiking_if()?, TimeMajor, false)?;
    compare(&gpu, Neuron::non_spiking_lif(2.)?, TimeLast, true)
}

#[test]
#[ignore = "requires Vulkan"]
fn clif_binds_the_current_training_mode() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::sequence(Neuron::clif(2., 1., Surrogate::Rect { alpha: 1. })?);
    let x = Tensor::from_f32_values(vec![0.25, 1., 0.75, 0.25, 0.5, 1.], vec![1, 3, 2])?;
    x.set_requires_grad(true)?;
    let gx = gpu.upload(&x)?;
    let dy = gpu.upload(&Tensor::full(&x.shape(), 1., DType::F32)?)?;
    for training in [false, true] {
        layer.set_training(training);
        let expected = layer.forward(&x)?;
        assert_eq!(expected.requires_grad(), training);
        let bound = layer.accelerate(&gpu)?;
        assert!(bound.cpu_layers().is_empty());
        let vjp = bound.vjp(&[&gx], &[&dy])?;
        close(&vjp.outputs[0], &expected.data())?;
        if training {
            expected.sum()?.backward()?;
            let dx = x.grad().unwrap();
            assert!(dx.iter().any(|v| *v != 0.));
            close(vjp.inputs[0].as_ref().unwrap(), &dx)?;
        } else if let Some(dx) = &vjp.inputs[0] {
            close(dx, &[0.; 6])?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn activation_aware_arbitrary_channel_axis_and_frozen_parameters() -> Result<()> {
    let gpu = Gpu::new()?;
    for (mode, axis, scalar, freeze) in [
        (StepMode::TimeMajor, 1, false, false),
        (StepMode::TimeLast, -2, true, false),
        (StepMode::BatchFirst, 1, false, true),
    ] {
        let th = Tensor::from_f32_values(vec![0.75, 1., 1.25], vec![3])?;
        th.set_requires_grad(true)?;
        let offset = if scalar {
            Tensor::full(&[], 0.125, DType::F32)?
        } else {
            Tensor::from_f32_values(vec![-0.125, 0., 0.125], vec![3])?
        };
        offset.set_requires_grad(!freeze)?;
        let cell = Neuron::activation_aware_if(
            th,
            offset,
            axis,
            if scalar { Reset::Hard(0.) } else { Reset::Soft },
            Surrogate::Sigmoid { alpha: 4. },
            false,
        )?;
        compare(&gpu, cell, mode, scalar)?;
    }
    let bad = SpikingLayer::sequence(Neuron::activation_aware_if(
        Tensor::full(&[3], 1., DType::F32)?,
        Tensor::full(&[], 0., DType::F32)?,
        1,
        Reset::Soft,
        Surrogate::DeterministicPass,
        false,
    )?);
    let model = bad.accelerate(&gpu)?;
    assert!(
        model
            .forward(&gpu.upload(&Tensor::full(&[2, 3, 4, 3], 1., DType::F32)?)?)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn klif_gain_analog_activations_and_reset_modes() -> Result<()> {
    let gpu = Gpu::new()?;
    for reset in [Reset::Soft, Reset::Hard(-0.125)] {
        let cfg = NeuronConfig {
            reset,
            ..Default::default()
        };
        for scaled in [false, true] {
            let cell = Neuron::klif(2., true, scaled, cfg, DType::F32)?;
            cell.k().unwrap().assign(&[1.25])?;
            compare(&gpu, cell, StepMode::BatchFirst, scaled)?;
        }
        for act in [
            AnalogActivation::Identity,
            AnalogActivation::Relu,
            AnalogActivation::Sigmoid,
            AnalogActivation::Tanh,
        ] {
            compare(
                &gpu,
                Neuron::liaf(2., false, reset == Reset::Soft, act, cfg)?,
                StepMode::TimeMajor,
                false,
            )?;
        }
    }
    Ok(())
}
