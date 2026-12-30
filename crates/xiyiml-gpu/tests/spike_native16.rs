use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    nn::{Linear, Module, Sequential, StepMode},
    optim::AdamConfig,
    random::Rng,
    snn::{Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor16, Target};

fn half(gpu: &Gpu, x: &Tensor) -> Result<GpuTensor16> {
    gpu.upload16(&x.to_dtype(DType::F16)?)
}

fn close(got: &GpuTensor16, want: &[f64], tol: f64) -> Result<()> {
    assert_eq!(got.dtype(), DType::F16);
    assert_eq!(got.storage_bytes(), want.len().div_ceil(2) as u64 * 4);
    let values = got.to_cpu()?.data();
    assert_eq!(values.len(), want.len());
    for (i, (a, b)) in values.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
    Ok(())
}

fn values(shape: &[usize], shift: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 29 + shift) % 17) as f32 / 8. - 0.5)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn plif_weight_gradient_with_cancelling_time_and_channel_terms() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = GpuNeuron::parametric_lif(&gpu, 2., true, NeuronConfig::default())?;
    let native = cell.native_f16()?;
    // SpikingJelly 2.1.0 native CUDA and independent PyTorch eager, both
    // with FP16 input and logit. See the PLIF fixtures in tools/compare_snn.py.
    for (shape, reference, torch) in [
        ([32, 64, 256], 0.682_128_906_25, 0.646_484_375),
        ([129, 8, 257], -0.678_222_656_25, -0.639_648_437_5),
    ] {
        let n: usize = shape.iter().product();
        let x = Tensor::from_f32_values(
            (0..n)
                .map(|i| ((i * 37 + i / 19 * 17 + 11) % 177) as f32 / 64. - 0.5)
                .collect(),
            shape.to_vec(),
        )?;
        let seed = Tensor::from_f32_values(
            (0..n)
                .map(|i| ((i * 13 + 7) % 23) as f32 / 32. - 0.34375)
                .collect(),
            shape.to_vec(),
        )?;
        let full = cell.spikes_vjp(&gpu.upload(&x)?, None, &gpu.upload(&seed)?, None)?;
        let pass = native.spikes_vjp(&half(&gpu, &x)?, None, &half(&gpu, &seed)?, None)?;
        let eager = native.clone().with_torch_rounding(true)?;
        let (gx, dy) = (half(&gpu, &x)?, half(&gpu, &seed)?);
        let before = gpu.transfer_stats();
        let compat = eager.spikes_vjp(&gx, None, &dy, None)?;
        let io = gpu.transfer_stats().since(before);
        assert_eq!((io.downloaded_bytes, io.waits), (0, 0));
        let result = compat.grad_w.unwrap();
        close(&result, &[torch], 0.001)?;
        close(&compat.spikes, &pass.spikes.to_cpu()?.data(), 0.)?;
        close(&compat.grad_input, &full.grad_input.to_cpu()?.data(), 0.002)?;
        let dw = pass.grad_w.unwrap();
        close(&dw, &[reference], 0.01)?;
        close(&dw, &full.grad_w.unwrap().to_cpu()?.data(), 0.01)?;
        close(&pass.spikes, &full.spikes.to_cpu()?.data(), 0.)?;
        close(&pass.grad_input, &full.grad_input.to_cpu()?.data(), 0.001)?;

        // Keep the next forward policy identical. A difference in the scalar
        // reduction can change the following spike boundary even when the
        // original spikes agree. A power-of-two step is exact at these scales.
        let mut standard_step = native.clone();
        let mut eager_step = eager;
        standard_step.step(&dw, 0.25)?;
        eager_step.step(&result, 0.25)?;
        let restored = eager_step.with_torch_rounding(false)?;
        close(native.w().unwrap(), &[0.], 0.)?;
        close(
            standard_step.w().unwrap(),
            &[-dw.to_cpu()?.item()? / 4.],
            0.,
        )?;
        close(restored.w().unwrap(), &[-result.to_cpu()?.item()? / 4.], 0.)?;

        let probe = Tensor::from_f32_values(
            (0..=512).map(|i| 1.5 + i as f32 / 512.).collect(),
            vec![1, 513],
        )?;
        let probe = half(&gpu, &probe)?;
        let a = standard_step.multi_step_with_state(&probe, None)?.0;
        let b = restored.multi_step_with_state(&probe, None)?.0;
        let count_a: f64 = a.to_cpu()?.data().iter().sum();
        let count_b: f64 = b.to_cpu()?.data().iter().sum();
        assert!((count_b - count_a) * (reference - torch) > 0.);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn scalar_reduction_at_workgroup_boundary_and_rounding_policy() -> Result<()> {
    let gpu = Gpu::new()?;
    let fixed = GpuNeuron::integrate_and_fire(&gpu, Default::default())?.native_f16()?;
    assert!(fixed.with_torch_rounding(true).is_err());
    let other = GpuNeuron::parametric_lif(
        &gpu,
        2.,
        true,
        NeuronConfig {
            surrogate: Surrogate::DeterministicPass,
            ..Default::default()
        },
    )?
    .native_f16()?;
    assert!(other.with_torch_rounding(true).is_err());
    for width in [1, 127, 128, 129, 257] {
        let cell = GpuNeuron::parametric_lif(&gpu, 2., true, NeuronConfig::default())?;
        let native = cell.native_f16()?;
        let x = Tensor::full(&[1, width], 0.5, DType::F16)?;
        let dy = Tensor::full(&[1, width], 1., DType::F16)?;
        let (gx, gd) = (gpu.upload16(&x)?, gpu.upload16(&dy)?);
        let before = gpu.transfer_stats();
        let out = native.spikes_vjp(&gx, None, &gd, None)?;
        let delta = gpu.transfer_stats().since(before);
        assert_eq!(delta.waits, 0);
        let s = 1. / (1. + 3_f64.exp());
        let expected = 0.5 * s * (1. - s) * (width as f64);
        close(&out.grad_w.unwrap(), &[expected], 0.002)?;
        let rounded = native
            .with_torch_rounding(true)?
            .spikes_vjp(&gx, None, &gd, None)?;
        close(&rounded.grad_w.unwrap(), &[expected], 0.002)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn piecewise_leaky_relu_preserves_both_width_conventions() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = half(
        &gpu,
        &Tensor::from_f32_slice(&[0.5, 0.75, 1., 1.25, 1.5], &[1, 5])?,
    )?;
    let seed = half(&gpu, &Tensor::from_f32_slice(&[1.; 5], &[1, 5])?)?;
    let (width, leak) = (0.5, -0.125);
    for (surrogate, slope) in [
        (Surrogate::PiecewiseLeakyRelu { width, leak }, 2.),
        (Surrogate::NormalizedPiecewiseLeakyRelu { width, leak }, 1.),
    ] {
        let cell = GpuNeuron::integrate_and_fire(
            &gpu,
            NeuronConfig {
                surrogate,
                ..Default::default()
            },
        )?
        .native_f16()?;
        let pass = cell.spikes_vjp(&x, None, &seed, None)?;
        close(&pass.grad_input, &[leak, slope, slope, slope, leak], 0.)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_trajectory_and_gradients_match_unrolled_cpu() -> Result<()> {
    let gpu = Gpu::new()?;
    assert!(gpu.supports_f16());
    // Odd stride and multiple workgroups exercise half-index writes and
    // the second-stage reduction for scalar parameter gradients.
    let x = values(&[4, 129], 1)?;
    let initial = values(&[129], 2)?;
    let dy = values(&x.shape(), 4)?.scale(0.25)?;
    let dv = values(&x.shape(), 8)?.scale(0.125)?;
    x.set_requires_grad(true)?;
    initial.set_requires_grad(true)?;
    let (gx, gv) = (half(&gpu, &x)?, half(&gpu, &initial)?);
    let (gy, gd) = (half(&gpu, &dy)?, half(&gpu, &dv)?);
    for (reset, detach_reset) in [(Reset::Hard(-0.25), false), (Reset::Soft, true)] {
        let cfg = NeuronConfig {
            reset,
            detach_reset,
            surrogate: Surrogate::DeterministicPass,
            ..Default::default()
        };
        for cell in [
            Neuron::integrate_and_fire(cfg)?,
            Neuron::lif(2., true, cfg)?,
            Neuron::lif(2., false, cfg)?,
            Neuron::parametric_lif(2., true, cfg, DType::F32)?,
            Neuron::parametric_lif(2., false, cfg, DType::F32)?,
        ] {
            let native = GpuNeuron::from_cpu(&gpu, &cell)?.native_f16()?;
            x.zero_grad();
            initial.zero_grad();
            let mut v = initial.clone();
            let mut spikes = Vec::new();
            let mut states = Vec::new();
            for t in 0..4 {
                let (s, next) = cell.multi_step_with_state(&x.narrow(0, t, 1)?, Some(&v))?;
                v = next;
                spikes.push(s.squeeze(Some(0))?);
                states.push(v.clone());
            }
            let s = Tensor::stack(&spikes, 0)?;
            let trace = Tensor::stack(&states, 0)?;
            s.mul(&dy)?
                .sum()?
                .add(&trace.mul(&dv)?.sum()?)?
                .backward()?;
            let before = gpu.transfer_stats();
            let pass = native.trajectory_vjp(&gx, Some(&gv), &gy, &gd)?;
            let delta = gpu.transfer_stats().since(before);
            assert_eq!(
                (
                    delta.uploaded_bytes,
                    delta.downloaded_bytes,
                    delta.waits,
                    delta.submissions
                ),
                (0, 0, 0, 1)
            );
            close(&pass.spikes, &s.data(), 0.)?;
            close(&pass.voltage, &trace.data(), 0.)?;
            close(&pass.grad_input, &x.grad().unwrap(), 0.003)?;
            close(&pass.grad_initial, &initial.grad().unwrap(), 0.003)?;
            if let Some(w) = cell.w() {
                close(pass.grad_w.as_ref().unwrap(), &w.grad().unwrap(), 0.003)?;
            } else {
                assert!(pass.grad_w.is_none());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn chunks_carry_half_gradients_and_update_the_device_logit() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = GpuNeuron::parametric_lif(&gpu, 2., true, NeuronConfig::default())?;
    let mut native = cell.native_f16()?;
    let x = values(&[6, 3], 6)?;
    let seed = values(&[6, 3], 1)?;
    let gx = half(&gpu, &x)?;
    let dy = half(&gpu, &seed)?;
    let init = half(&gpu, &values(&[3], 3)?)?;
    let df = half(&gpu, &values(&[3], 2)?)?;
    let full = native.spikes_vjp(&gx, Some(&init), &dy, Some(&df))?;
    let first = half(&gpu, &x.narrow(0, 0, 2)?)?;
    let last = half(&gpu, &x.narrow(0, 2, 4)?)?;
    let (_, middle) = native.multi_step_with_state(&first, Some(&init))?;
    let b = native.spikes_vjp(
        &last,
        Some(&middle),
        &half(&gpu, &seed.narrow(0, 2, 4)?)?,
        Some(&df),
    )?;
    let a = native.spikes_vjp(
        &first,
        Some(&init),
        &half(&gpu, &seed.narrow(0, 0, 2)?)?,
        Some(&b.grad_initial),
    )?;
    let dx = full.grad_input.to_cpu()?.data();
    close(&a.grad_input, &dx[..6], 0.)?;
    close(&b.grad_input, &dx[6..], 0.)?;
    close(&full.grad_initial, &a.grad_initial.to_cpu()?.data(), 0.)?;
    close(&full.voltage, &b.voltage.to_cpu()?.data(), 0.)?;
    let dw = full.grad_w.as_ref().unwrap();
    let combined = a.grad_w.unwrap().to_cpu()?.item()? + b.grad_w.unwrap().to_cpu()?.item()?;
    close(dw, &[combined], 0.003)?;
    assert!(dw.to_cpu()?.item()?.abs() > 1e-5);
    let old = native.w().unwrap().clone();
    native.step(dw, 0.125)?;
    close(native.w().unwrap(), &[-0.125 * dw.to_cpu()?.item()?], 0.001)?;
    close(&old, &[0.], 0.)?;
    assert!(native.step(dw, 0.).is_err());
    assert!(native.spikes_vjp(&gx, None, &df, None).is_err());
    let bf = gpu.upload16(&x.to_dtype(DType::BF16)?)?;
    assert!(native.multi_step_with_state(&bf, None).is_err());
    assert!(native.multi_step_with_state(&gx, Some(&gx)).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn graph_preserves_all_time_layouts_and_rate_vjps() -> Result<()> {
    let gpu = Gpu::new()?;
    for mode in [
        StepMode::TimeMajor,
        StepMode::BatchFirst,
        StepMode::TimeLast,
    ] {
        for rate in [false, true] {
            let n = Neuron::parametric_lif(
                2.,
                true,
                NeuronConfig {
                    surrogate: Surrogate::ATan { alpha: 2. },
                    ..Default::default()
                },
                DType::F32,
            )?;
            let mut layer = if rate {
                SpikingLayer::rate(n)
            } else {
                SpikingLayer::sequence(n)
            };
            layer.set_step_mode(mode);
            let x = values(&[2, 3, 4], 7)?;
            x.set_requires_grad(true)?;
            let out = layer.forward(&x)?;
            let seed = values(&out.shape(), 2)?;
            out.mul(&seed)?.sum()?.backward()?;
            let graph = gpu.accelerate16(&layer, DType::F16)?;
            let got = graph.vjp(&[&half(&gpu, &x)?], &[&half(&gpu, &seed)?])?;
            close(&got.outputs[0], &out.data(), 0.001)?;
            close(got.inputs[0].as_ref().unwrap(), &x.grad().unwrap(), 0.003)?;
            close(
                got.parameters[0].as_ref().unwrap(),
                &layer.parameters()[0].grad().unwrap(),
                0.004,
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn compact_linear_plif_trains_with_adam_and_sgd() -> Result<()> {
    let gpu = Gpu::new()?;
    let rng = &mut Rng::new(12);
    let net = Sequential::new()
        .add(Linear::new(1, 1, false, rng)?)
        .add(SpikingLayer::rate(Neuron::parametric_lif(
            2.,
            true,
            Default::default(),
            DType::F32,
        )?))
        .add(Linear::new(1, 1, false, rng)?);
    net.to_dtype(DType::F32)?;
    let params = net.parameters();
    params[0].assign(&[1.])?;
    params[2].assign(&[1.])?;
    assert!(gpu.accelerate16(&net, DType::BF16).is_err());
    let mut graph = gpu.accelerate16(&net, DType::F16)?;
    graph.set_f16_accumulation(true)?;
    let x = half(&gpu, &Tensor::from_f32_slice(&[1.5; 4], &[1, 4, 1])?)?;
    let y = gpu.upload(&Tensor::from_f32_slice(&[0.], &[1, 1])?)?;
    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 4.,
        ..Default::default()
    })?;
    let (loss, status) = graph.step(&x, Target::Mse(&y), 0.05, &mut scaler)?;
    assert_eq!(status, StepOutcome::Applied);
    assert_eq!(loss.to_cpu()?.item()?, 0.25);
    let logit = graph.parameters()[1].to_cpu()?.item()?;
    assert_ne!(logit, 0.);
    let mut adam = graph.adam(AdamConfig::default())?;
    let (_, status) = adam.step(&x, Target::Mse(&y), &mut scaler)?;
    assert_eq!(status, StepOutcome::Applied);
    assert_eq!(adam.steps(), 1);
    assert_ne!(adam.model().parameters()[1].to_cpu()?.item()?, logit);
    adam.model().sync_to_cpu()?;
    assert_ne!(params[0].item()?, 1.);
    assert_ne!(params[1].item()?, 0.);
    assert_ne!(params[2].item()?, 1.);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn eager_plif_chunk_boundaries_and_voltage_seed_contract() -> Result<()> {
    let gpu = Gpu::new()?;
    for (decay, width) in [(true, 127), (false, 129)] {
        let cell =
            GpuNeuron::parametric_lif(&gpu, 2., decay, NeuronConfig::default())?.native_f16()?;
        let eager = cell.clone().with_torch_rounding(true)?;
        let x = values(&[3, width], 6)?;
        let dy = values(&[3, width], 4)?;
        let gx = half(&gpu, &x)?;
        let gy = half(&gpu, &dy)?;
        let state = half(&gpu, &values(&[width], 3)?)?;
        let final_seed = half(&gpu, &values(&[width], 2)?)?;
        let full = eager.spikes_vjp(&gx, Some(&state), &gy, Some(&final_seed))?;
        let mut trace_seed = vec![0.; 2 * width];
        trace_seed.extend(final_seed.to_cpu()?.data());
        let trace_seed = half(
            &gpu,
            &Tensor::new_with_dtype(trace_seed, [3, width], DType::F16)?,
        )?;
        let trace = eager.trajectory_vjp(&gx, Some(&state), &gy, &trace_seed)?;
        close(&trace.grad_input, &full.grad_input.to_cpu()?.data(), 0.)?;
        close(
            &trace.grad_w.unwrap(),
            &full.grad_w.unwrap().to_cpu()?.data(),
            0.,
        )?;
        let left = half(&gpu, &x.narrow(0, 0, 1)?)?;
        let right = half(&gpu, &x.narrow(0, 1, 2)?)?;
        let (_, middle) = eager.multi_step_with_state(&left, Some(&state))?;
        let b = eager.spikes_vjp(
            &right,
            Some(&middle),
            &half(&gpu, &dy.narrow(0, 1, 2)?)?,
            Some(&final_seed),
        )?;
        let a = eager.spikes_vjp(
            &left,
            Some(&state),
            &half(&gpu, &dy.narrow(0, 0, 1)?)?,
            Some(&b.grad_initial),
        )?;
        let dx = full.grad_input.to_cpu()?.data();
        close(&a.grad_input, &dx[..width], 0.)?;
        close(&b.grad_input, &dx[width..], 0.)?;
        close(&a.grad_initial, &full.grad_initial.to_cpu()?.data(), 0.)?;
        assert!(eager.spikes_vjp(&gx, None, &gy, Some(&trace_seed)).is_err());
        assert!(eager.trajectory_vjp(&gx, None, &gy, &final_seed).is_err());
        let restored = eager
            .with_torch_rounding(false)?
            .spikes_vjp(&gx, None, &gy, None)?;
        let original = cell.spikes_vjp(&gx, None, &gy, None)?;
        close(
            &restored.grad_w.unwrap(),
            &original.grad_w.unwrap().to_cpu()?.data(),
            0.,
        )?;
    }
    Ok(())
}
