use xiyiml::{
    DType, Result, Tensor,
    nn::{ConfiguredConvOptions, ConvPadding, Module},
    random::Rng,
    snn::spike_ops::{PackedSpikes, SpikeConv},
};
use xiyiml_gpu::{Gpu, GpuNeuron};

fn check(t: &Tensor, expected: &[f64]) {
    assert_eq!(t.numel(), expected.len());
    for (a, b) in t.data().iter().zip(expected) {
        assert!((a - b).abs() < 5e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}
fn exercise<const D: usize>(
    gpu: &Gpu,
    spatial: [usize; D],
    options: ConfiguredConvOptions<D>,
    bias: bool,
) -> Result<()>
where
    SpikeConv<D>: Module,
{
    let layer = SpikeConv::new(4, 6, [2; D], options, bias, &mut Rng::new(101))?;
    exercise_layer(gpu, spatial, layer, bias)
}
fn exercise_layer<const D: usize>(
    gpu: &Gpu,
    spatial: [usize; D],
    layer: SpikeConv<D>,
    bias: bool,
) -> Result<()>
where
    SpikeConv<D>: Module,
{
    layer.to_dtype(DType::F32)?;
    let mut shape = vec![6, 4];
    shape.extend(spatial);
    let x = Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| if i * 5 % 11 < 4 { 1. } else { 0. })
            .collect(),
        shape,
    )?;
    x.set_requires_grad(true)?;
    let y = layer.forward(&x)?;
    let dy = Tensor::from_f32_values(
        (0..y.numel())
            .map(|i| (i * 7 % 13) as f32 / 11. - 0.5)
            .collect(),
        y.shape(),
    )?;
    y.backward_with_grad(&dy.data())?;
    let gd = gpu.upload(&dy)?;
    let mut device = gpu.spike_conv(&layer)?;
    let neuron = GpuNeuron::integrate_and_fire(gpu, Default::default())?;
    let (framed, _) = neuron.packed_forward(&gpu.upload(&x)?, None)?;
    let mut seq = vec![3, 2, 4];
    seq.extend(spatial);
    let (batched, _) = neuron.packed_forward(&gpu.upload(&x.reshape(&seq)?)?, None)?;
    let start = gpu.transfer_stats();
    let merged = batched.flatten_time_batch()?;
    assert_eq!(gpu.transfer_stats(), start);
    assert_eq!(merged.storage_bytes(), batched.storage_bytes());
    assert_eq!(merged.shape(), x.shape());
    for bits in [
        &gpu.upload_spikes(&PackedSpikes::pack(&x)?)?,
        &framed,
        &merged,
    ] {
        let start = gpu.transfer_stats();
        let events = bits.events()?;
        let sparse = device.forward_events(&events)?;
        let sparse_grad = device.vjp_events(&events, &gd)?;
        let pred = device.forward(bits)?;
        let grad = device.vjp(bits, &gd)?;
        let delta = gpu.transfer_stats().since(start);
        assert_eq!(
            (delta.uploaded_bytes, delta.downloaded_bytes, delta.waits),
            (0, 0, 0)
        );
        assert_eq!(pred.shape(), y.shape());
        assert_eq!(sparse.shape(), y.shape());
        check(&sparse.to_cpu()?, &y.data());
        check(&sparse_grad.grad_input.to_cpu()?, &x.grad().unwrap());
        check(
            &sparse_grad.grad_weight.to_cpu()?,
            &layer.0.weight.grad().unwrap(),
        );
        if let Some(b) = sparse_grad.grad_bias {
            check(
                &b.to_cpu()?,
                &layer.0.bias.as_ref().unwrap().grad().unwrap(),
            );
        }
        check(&pred.to_cpu()?, &y.data());
        check(&grad.grad_input.to_cpu()?, &x.grad().unwrap());
        check(&grad.grad_weight.to_cpu()?, &layer.0.weight.grad().unwrap());
        assert_eq!(grad.grad_bias.is_some(), bias);
        if let Some(b) = grad.grad_bias {
            check(
                &b.to_cpu()?,
                &layer.0.bias.as_ref().unwrap().grad().unwrap(),
            );
        }
    }
    let ids = x
        .data()
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v != 0.).then_some(i as u32))
        .collect::<Vec<_>>();
    let events = gpu.upload_spike_indices(&x.shape(), &ids)?;
    let mut event_layer = gpu.spike_conv(&layer)?;
    check(
        &event_layer.step_events(&events, &gd, 0.125)?.to_cpu()?,
        &x.grad().unwrap(),
    );
    let updated: Vec<_> = layer
        .0
        .weight
        .data()
        .iter()
        .zip(layer.0.weight.grad().unwrap())
        .map(|(w, dw)| w - 0.125 * dw)
        .collect();
    assert!(
        device
            .step_gradients(&framed, &gpu.upload(&x)?, 0.125)
            .is_err()
    );
    check(
        &device.step_gradients(&framed, &gd, 0.125)?.to_cpu()?,
        &x.grad().unwrap(),
    );
    device.copy_to(&layer)?;
    check(&layer.0.weight, &updated);
    event_layer.copy_to(&layer)?;
    check(&layer.0.weight, &updated);
    Ok(())
}
#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_convolution_training() -> Result<()> {
    let gpu = Gpu::new()?;
    // Unaligned frame starts, overlapping windows spanning words and
    // partial output tiles for both contiguous and frame-padded input.
    let layer = SpikeConv::new(
        4,
        8,
        [3, 3],
        ConfiguredConvOptions {
            groups: 2,
            ..Default::default()
        },
        true,
        &mut Rng::new(88),
    )?;
    exercise_layer(&gpu, [7, 11], layer, true)?;
    for width in [3, 16, 33, 34] {
        let layer = SpikeConv::new(
            4,
            6,
            [3, 3],
            ConfiguredConvOptions {
                groups: 2,
                ..Default::default()
            },
            false,
            &mut Rng::new(71),
        )?;
        exercise_layer(&gpu, [4, width], layer, false)?;
    }
    exercise(&gpu, [11], Default::default(), false)?;
    exercise(
        &gpu,
        [5, 7],
        ConfiguredConvOptions {
            groups: 2,
            stride: [1, 2],
            dilation: [2, 1],
            padding: ConvPadding::Symmetric([1, 2]),
            ..Default::default()
        },
        true,
    )?;
    exercise(
        &gpu,
        [3, 5, 7],
        ConfiguredConvOptions {
            groups: 2,
            ..Default::default()
        },
        true,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn active_indices_linear_and_empty_cases() -> Result<()> {
    use xiyiml::snn::spike_ops::SpikeLinear;
    let gpu = Gpu::new()?;
    let layer = SpikeLinear(xiyiml::nn::Linear::new(7, 69, true, &mut Rng::new(903))?);
    layer.to_dtype(DType::F32)?;
    let indices = [0, 6, 7, 18, 34];
    for ids in [&indices[..], &[]] {
        let x = Tensor::from_f32_values(
            (0..35)
                .map(|i| if ids.contains(&i) { 1. } else { 0. })
                .collect(),
            vec![5, 7],
        )?;
        let dy = Tensor::from_f32_values(
            (0..345).map(|v| (v % 17) as f32 * 0.0625).collect(),
            vec![5, 69],
        )?;
        let g = gpu.upload(&dy)?;
        let bits = gpu.upload_spikes(&PackedSpikes::pack(&x)?)?;
        let events = gpu.upload_spike_indices(&[5, 7], ids)?;
        let mut device = gpu.spike_linear(&layer)?;
        let want = device.vjp(&bits, &g)?;
        let y = layer.forward(&x)?;
        for active in [events, bits.events()?] {
            let start = gpu.transfer_stats();
            let out = device.forward_events(&active)?;
            let actual = device.vjp_events(&active, &g)?;
            let stats = gpu.transfer_stats().since(start);
            assert_eq!(
                (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                (0, 0, 0)
            );
            check(&out.to_cpu()?, &y.data());
            check(
                &actual.grad_input.to_cpu()?,
                &want.grad_input.to_cpu()?.data(),
            );
            check(
                &actual.grad_weight.to_cpu()?,
                &want.grad_weight.to_cpu()?.data(),
            );
            check(
                &actual.grad_bias.unwrap().to_cpu()?,
                &want.grad_bias.as_ref().unwrap().to_cpu()?.data(),
            );
        }
        let mut packed = gpu.spike_linear(&layer)?;
        let _ = device.step_events(&bits.events()?, &g, 0.125)?;
        let _ = packed.step_gradients(&bits, &g, 0.125)?;
        check(
            &device.forward(&bits)?.to_cpu()?,
            &packed.forward(&bits)?.to_cpu()?.data(),
        );
    }
    for ids in [[1, 1], [2, 1], [0, 35]] {
        assert!(gpu.upload_spike_indices(&[5, 7], &ids).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compact_word_and_row_boundaries_preserve_ids_bias_and_replay() -> Result<()> {
    use xiyiml::snn::spike_ops::SpikeLinear;
    let gpu = Gpu::new()?;
    // Exactly 1024 words, a partial last word and the first larger grid.
    // A spike in the final column exercises both contiguous and padded tails.
    for (rows, width, outputs) in [
        (64, 512, 132),
        (64, 513, 32),
        (128, 255, 33),
        (129, 255, 35),
    ] {
        let layer = SpikeLinear(xiyiml::nn::Linear::new(
            width,
            outputs,
            true,
            &mut Rng::new(733),
        )?);
        layer.to_dtype(DType::F32)?;
        let model = gpu.spike_linear(&layer)?;
        let n = rows * width;
        let shape = [rows, width];
        for count in [0, 1, 31, 128, 511, 512, 513, 514, 1024, 1025, n / 4] {
            let mut data = vec![0.; n];
            // Leave entire rows silent. Cross 32-bit word boundaries and
            // include a full row in one workgroup.
            if count > 0 {
                data[..count - 1].fill(1.);
                data[n - 1] = 1.;
            }
            let x = Tensor::from_f32_values(data, shape.to_vec())?;
            let bits = gpu.upload_spikes(&PackedSpikes::pack(&x)?)?;
            let expected = model.forward(&bits)?.to_cpu()?;
            let mut replay = gpu.bind_replay(|| {
                let ids = bits.events()?;
                assert_eq!(ids.known_count(), Some(count));
                Ok((ids.pack()?.unpack()?, model.forward_events(&ids)?))
            })?;
            let start = gpu.transfer_stats();
            let (roundtrip, actual) = replay.run_steps_and_wait(3)?;
            let stats = gpu.transfer_stats().since(start);
            assert_eq!(
                (stats.submissions, stats.waits, stats.downloaded_bytes),
                (1, 1, 0)
            );
            assert_eq!(roundtrip.to_cpu()?.data(), x.data());
            check(&actual.to_cpu()?, &expected.data());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn linear_event_tiles_cross_partial_rows_and_word_boundaries() -> Result<()> {
    use xiyiml::snn::spike_ops::SpikeLinear;
    let gpu = Gpu::new()?;
    // At 512 events the dense bitmap is available. A 31-column projection
    // still consumes the raw IDs, while 69 columns use the bitmap.
    for outputs in [31, 69] {
        let layer = SpikeLinear(xiyiml::nn::Linear::new(
            43,
            outputs,
            true,
            &mut Rng::new(801),
        )?);
        layer.to_dtype(DType::F32)?;
        let device = gpu.spike_linear(&layer)?;
        let shape = [25, 43];
        for count in [511, 512, 513, 535] {
            let ids: Vec<u32> = (0..count).map(|i| 2 * i + 1).collect();
            let x = Tensor::from_f32_values(
                (0..1075u32)
                    .map(|i| if i % 2 == 1 && i / 2 < count { 1. } else { 0. })
                    .collect(),
                shape.to_vec(),
            )?;
            let y = layer.forward(&x)?.data();
            let packed = gpu.upload_spikes(&PackedSpikes::pack(&x)?)?;
            let fused = gpu.batch(|| device.forward_events(&packed.events()?))?;
            check(&fused.to_cpu()?, &y);
            for events in [gpu.upload_spike_indices(&shape, &ids)?, packed.events()?] {
                check(&device.forward_events(&events)?.to_cpu()?, &y);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn dynamic_event_word_replay_clears_previous_indices_and_padding() -> Result<()> {
    let gpu = Gpu::new()?;
    let neuron = GpuNeuron::integrate_and_fire(&gpu, Default::default())?;
    let shape = [4, 3, 13];
    let mut data = gpu.upload(&Tensor::full(&shape, 0., DType::F32)?)?;
    let mut replay = gpu.bind_replay(|| {
        let (bits, _) = neuron.packed_forward(&data, None)?;
        let ids = bits.events()?;
        assert_eq!(ids.known_count(), None);
        let packed = ids.pack()?;
        assert_eq!(packed.known_count(), None);
        packed.unpack()
    })?;
    for stride in [1, 5, 0, 13] {
        let x = Tensor::from_f32_values(
            (0..156)
                .map(|i| f32::from(stride != 0 && i % stride == 0))
                .collect(),
            shape.to_vec(),
        )?;
        data.copy_(&gpu.upload(&x)?)?;
        let start = gpu.transfer_stats();
        let result = replay.run()?;
        assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 0);
        assert_eq!(result.to_cpu()?.data(), x.data());
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn explicit_indices_match_packed_vjp_on_both_sides_of_density_cutover() -> Result<()> {
    use xiyiml::snn::spike_ops::SpikeLinear;
    let gpu = Gpu::new()?;
    let layer = SpikeLinear(xiyiml::nn::Linear::new(101, 67, true, &mut Rng::new(938))?);
    layer.to_dtype(DType::F32)?;
    let device = gpu.spike_linear(&layer)?;
    let shape = [97, 101];
    let dy = gpu.upload(&Tensor::full(&[97, 67], 0.25, DType::F32)?)?;
    for count in [0, 1, 511, 512, 513, 612, 613, 4000] {
        let ids = (0..count).map(|v| 2 * v).collect::<Vec<u32>>();
        let events = gpu.upload_spike_indices(&shape, &ids)?;
        assert_eq!(events.known_count(), Some(ids.len()));
        let packed = events.pack()?;
        let expected = device.forward(&packed)?;
        let grad = device.vjp(&packed, &dy)?;
        let (actual, g) = gpu.batch(|| {
            Ok((
                device.forward_events(&events)?,
                device.vjp_events(&events, &dy)?,
            ))
        })?;
        check(&actual.to_cpu()?, &expected.to_cpu()?.data());
        assert_eq!(
            g.grad_input.to_cpu()?.data(),
            grad.grad_input.to_cpu()?.data()
        );
        assert_eq!(
            g.grad_weight.to_cpu()?.data(),
            grad.grad_weight.to_cpu()?.data()
        );
        assert_eq!(
            g.grad_bias.unwrap().to_cpu()?.data(),
            grad.grad_bias.unwrap().to_cpu()?.data()
        );
    }
    Ok(())
}
