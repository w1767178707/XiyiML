use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
    snn::{
        NeuronConfig, Reset,
        spike_ops::{PackedSpikes, SpikeLinear},
    },
};
use xiyiml_gpu::{Gpu, GpuNeuron, TransferStats};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 29 + 3) % 19) as f32 / 8. - 0.5)
            .collect(),
        shape.to_vec(),
    )
}

fn submitted(gpu: &Gpu, before: TransferStats) {
    assert_eq!(
        gpu.transfer_stats().since(before),
        TransferStats {
            submissions: 1,
            ..Default::default()
        }
    );
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compact_spike_linear_preserves_padded_frames_odd_tails_and_sgd() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = GpuNeuron::integrate_and_fire(&gpu, Default::default())?;
    for (width, out, bias) in [(1, 1, false), (3, 5, true), (33, 4, false), (67, 7, true)] {
        let model = SpikeLinear(Linear::new(width, out, bias, &mut Rng::new(123))?);
        model.to_dtype(DType::F32)?;
        model.0.weight.assign(&data(&[out, width])?.data())?;
        if let Some(b) = &model.0.bias {
            b.assign(&data(&[out])?.data())?;
        }
        let x = gpu.upload(&data(&[3, 3, width])?)?;
        let (padded, _) = cell.packed_forward(&x, None)?;
        let flat = gpu.upload_spikes(&PackedSpikes::pack(&padded.unpack()?.to_cpu()?)?)?;
        let dy = gpu.upload(&data(&[3, 3, out])?)?;
        let events = padded.events()?;
        let mut full = gpu.spike_linear(&model)?;
        let expected = full.forward(&flat)?.to_cpu()?;
        let grads = full.vjp(&flat, &dy)?;
        full.step_gradients(&flat, &dy, 0.125)?;
        let updated = SpikeLinear(Linear::new(width, out, bias, &mut Rng::new(124))?);
        updated.to_dtype(DType::F32)?;
        full.copy_to(&updated)?;
        for dtype in [DType::F16, DType::BF16] {
            let mut compact = gpu.spike_linear16(&model, dtype)?;
            let seed = dy.pack16(dtype)?;
            for bits in [&flat, &padded] {
                let before = gpu.transfer_stats();
                let y = compact.forward(bits)?;
                submitted(&gpu, before);
                assert_eq!(y.to_cpu()?.data(), expected.to_dtype(dtype)?.data());
                let g = compact.vjp(bits, &seed)?;
                assert_eq!(
                    g.grad_weight.to_cpu()?.data(),
                    grads.grad_weight.to_cpu()?.to_dtype(dtype)?.data()
                );
                assert_eq!(
                    g.grad_input.to_cpu()?.data(),
                    grads.grad_input.to_cpu()?.to_dtype(dtype)?.data()
                );
                assert_eq!(g.grad_bias.is_some(), bias);
                if let Some(db) = g.grad_bias {
                    assert_eq!(
                        db.to_cpu()?.data(),
                        grads
                            .grad_bias
                            .as_ref()
                            .unwrap()
                            .to_cpu()?
                            .to_dtype(dtype)?
                            .data()
                    );
                }
            }
            let mut event_layer = compact.clone();
            let event_y = event_layer.forward_events(&events)?;
            assert_eq!(event_y.to_cpu()?.data(), expected.to_dtype(dtype)?.data());
            let event_dx = event_layer.step_events(&events, &seed, 0.125)?;
            assert!(compact.step_gradients(&padded, &seed, -1.).is_err());
            let before = gpu.transfer_stats();
            let dx = compact.step_gradients(&padded, &seed, 0.125)?;
            submitted(&gpu, before);
            assert_eq!(
                dx.to_cpu()?.data(),
                grads.grad_input.to_cpu()?.to_dtype(dtype)?.data()
            );
            assert_eq!(event_dx.to_cpu()?.data(), dx.to_cpu()?.data());
            assert_eq!(
                event_layer.weight().to_cpu()?.data(),
                compact.weight().to_cpu()?.data()
            );
            assert_eq!(
                compact.weight().to_cpu()?.data(),
                updated.0.weight.to_dtype(dtype)?.data()
            );
            if let Some(b) = compact.bias() {
                assert_eq!(
                    b.to_cpu()?.data(),
                    updated.0.bias.as_ref().unwrap().to_dtype(dtype)?.data()
                );
            }
        }
        assert!(gpu.spike_linear16(&model, DType::F32).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fused_linear_matches_bitstream_across_tiles_and_resets() -> Result<()> {
    let gpu = Gpu::new()?;
    for (width, out, bias) in [(3, 5, false), (129, 137, true), (277, 11, false)] {
        let model = SpikeLinear(Linear::new(width, out, bias, &mut Rng::new(332))?);
        model.to_dtype(DType::F32)?;
        let layer = gpu.spike_linear(&model)?;
        let x = gpu.upload(&data(&[7, 3, width])?)?;
        let init = gpu.upload(&data(&[3, width])?)?;
        for cell in [
            GpuNeuron::integrate_and_fire(&gpu, Default::default())?,
            GpuNeuron::lif(
                &gpu,
                2.,
                true,
                NeuronConfig {
                    reset: Reset::Soft,
                    ..Default::default()
                },
            )?,
            GpuNeuron::lif(&gpu, 2., false, Default::default())?,
        ] {
            let (expected, v) = layer.forward_neuron(&cell, &x, Some(&init))?;
            let before = gpu.transfer_stats();
            let (y, state) = layer.forward_neuron_fused(&cell, &x, Some(&init))?;
            submitted(&gpu, before);
            assert_eq!(y.to_cpu()?.data(), expected.to_cpu()?.data());
            assert_eq!(state.to_cpu()?.data(), v.to_cpu()?.data());
            assert!(layer.forward_neuron_fused(&cell, &x, Some(&x)).is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fp8_e4m3_state_rounds_every_step_and_carries_training_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let raw = Tensor::from_f32_slice(&[0., 1. / 512., 1.0625, 1.1875, -448., 512., -0.3], &[7])?;
    let q = gpu.upload(&raw)?.pack_voltage8()?;
    assert_eq!(q.storage_bytes(), 8);
    assert_eq!(
        q.to_f32()?.to_cpu()?.data(),
        [0., 1. / 512., 1., 1.25, -448., 448., -0.3125]
    );
    let cell = GpuNeuron::integrate_and_fire(&gpu, Default::default())?;
    let input = gpu.upload(&Tensor::from_f32_slice(&[0.3, 0.69], &[2, 1])?)?;
    let (y, trace) = cell.multi_step_trace8(&input, None)?;
    assert_eq!(y.to_cpu()?.data(), [0., 1.]);
    assert_eq!(trace.to_f32()?.to_cpu()?.data(), [0.3125, 0.]);
    let mut plif = GpuNeuron::parametric_lif(&gpu, 2., true, Default::default())?;
    let x = data(&[6, 5])?;
    let grad = x.scale(0.5)?;
    let part = |data: &Tensor, t, n| gpu.upload(&data.narrow(0, t, n)?);
    let all = plif.spikes_vjp8(&gpu.upload(&x)?, None, &gpu.upload(&grad)?, None)?;
    let (first, last) = (part(&x, 0, 2)?, part(&x, 2, 4)?);
    let before = gpu.transfer_stats();
    let (_, state) = plif.multi_step_with_state8(&first, None)?;
    submitted(&gpu, before);
    assert_eq!(state.shape(), [5]);
    assert_eq!(state.storage_bytes(), 8);
    assert!(plif.multi_step_with_state8(&last, Some(&q)).is_err());
    let seed = part(&grad, 2, 4)?;
    let before = gpu.transfer_stats();
    let right = plif.spikes_vjp8(&last, Some(&state), &seed, None)?;
    submitted(&gpu, before);
    let left = plif.spikes_vjp8(&first, None, &part(&grad, 0, 2)?, Some(&right.grad_initial))?;
    let dx = all.grad_input.to_cpu()?.data();
    assert_eq!(left.grad_input.to_cpu()?.data(), dx[..10]);
    assert_eq!(right.grad_input.to_cpu()?.data(), dx[10..]);
    assert_eq!(
        right.voltage.to_f32()?.to_cpu()?.data(),
        all.voltage.to_f32()?.to_cpu()?.data()
    );
    let dw = all.grad_w.unwrap();
    let total = left.grad_w.unwrap().to_cpu()?.item()? + right.grad_w.unwrap().to_cpu()?.item()?;
    assert!((dw.to_cpu()?.item()? - total).abs() < 1e-5);
    plif.step(&dw, 0.05)?;
    assert_ne!(plif.w().unwrap().to_cpu()?.item()?, 0.);
    Ok(())
}
