use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
    snn::{
        events::{Binning, Event, EventStream},
        spike_ops::{PackedSpikes, SpikeLinear},
    },
};
use xiyiml_gpu::{Gpu, GpuNeuron, TransferStats};

fn stream(times: &[u64]) -> Result<EventStream> {
    EventStream::new(
        7,
        3,
        times
            .iter()
            .enumerate()
            .map(|(i, &time)| Event {
                time,
                x: (i / 3) % 7,
                y: (i / 5) % 3,
                positive: i % 6 < 3,
            })
            .collect(),
    )
}
fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (u, v) in a.data().iter().zip(b.data()) {
        assert!((u - v).abs() <= 1e-5 * (1. + v.abs()), "{} != {}", u, v);
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn event_bins_collisions_and_transfer() -> Result<()> {
    let gpu = Gpu::new()?;
    let modes = [
        Binning::Time(4),
        Binning::SpikingJellyTime(4),
        Binning::Count(13),
        Binning::Count(3),
        Binning::Duration(3),
        Binning::SpikingJellyDuration(3),
    ];
    for times in [
        &[][..],
        &[42, 42, 42],
        &[10, 10, 10, 11, 12, 13, 16, 18, 19],
        &[u64::MAX - 7, u64::MAX - 2, u64::MAX],
    ] {
        let events = stream(times)?;
        for m in modes {
            let before = gpu.transfer_stats();
            let actual = gpu.upload_events(&events, m)?;
            assert_eq!(
                gpu.transfer_stats().since(before),
                TransferStats {
                    uploaded_bytes: times.len() as u64 * 4,
                    submissions: u64::from(!times.is_empty()),
                    ..Default::default()
                }
            );
            let expected = events.frames(m, DType::F32)?;
            let host = actual.to_cpu()?;
            assert_eq!(host.shape(), expected.shape());
            assert_eq!(host.data(), expected.data());
        }
    }
    let long = stream(&[0, 1, u64::MAX / 2, u64::MAX - 1, u64::MAX])?;
    for mode in [
        Binning::Time(7),
        Binning::SpikingJellyTime(3),
        Binning::Duration(u64::MAX),
        Binning::SpikingJellyDuration(u64::MAX),
    ] {
        close(
            &gpu.upload_events(&long, mode)?.to_cpu()?,
            &long.frames(mode, DType::F32)?,
        );
    }
    let repeated = EventStream::new(
        1,
        1,
        vec![
            Event {
                time: 2,
                x: 0,
                y: 0,
                positive: true
            };
            10001
        ],
    )?;
    assert_eq!(
        gpu.upload_events(&repeated, Binning::Count(1))?
            .to_cpu()?
            .data(),
        [0., 10001.]
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn event_batches_and_limits() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = stream(&[1, 2, 2, 5, 9])?;
    let b = stream(&[16, 17])?;
    let m = Binning::Time(4);
    let batch = gpu.upload_event_batch(&[&a, &b], m)?.to_cpu()?;
    assert_eq!(batch.shape(), [2, 4, 2, 3, 7]);
    let expected: Vec<_> = [&a, &b]
        .into_iter()
        .flat_map(|s| s.frames(m, DType::F32).unwrap().data())
        .collect();
    assert_eq!(batch.data(), expected);
    let before = gpu.transfer_stats();
    assert!(gpu.upload_event_batch(&[], m).is_err());
    assert!(
        gpu.upload_event_batch(&[&a, &b], Binning::Duration(2))
            .is_err()
    );
    assert!(
        gpu.upload_event_batch(&[&a, &EventStream::new(1, 1, vec![])?], m)
            .is_err()
    );
    for mode in [
        Binning::Duration(0),
        Binning::Count(0),
        Binning::Time(usize::MAX),
        Binning::SpikingJellyTime(0),
        Binning::SpikingJellyDuration(0),
    ] {
        assert!(gpu.upload_events(&a, mode).is_err());
    }
    assert!(
        gpu.upload_events(&stream(&[0, u64::MAX])?, Binning::Duration(1))
            .is_err()
    );
    assert_eq!(gpu.transfer_stats().since(before), TransferStats::default());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_linear_handles_shared_words_bias_and_padding() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(219);
    for k in [1, 3, 7, 8, 17, 31, 32, 33, 64, 65, 257, 288, 512] {
        let x = Tensor::from_f32_values(
            (0..6 * k)
                .map(|i| f32::from(u8::from((i / k == 1) || (i >= 2 * k && i % 5 <= 1))))
                .collect(),
            vec![2, 3, k],
        )?;
        let bits = PackedSpikes::pack(&x)?;
        let before = gpu.transfer_stats();
        let dev = gpu.upload_spikes(&bits)?;
        assert_eq!(dev.shape(), bits.shape());
        assert_eq!(dev.known_count(), Some(bits.count()));
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                uploaded_bytes: (6 * k).div_ceil(32) as u64 * 4,
                ..Default::default()
            }
        );
        close(&dev.unpack()?.to_cpu()?, &x);
        let n = if k >= 288 { 96 } else { 13 };
        let mut l = Linear::new(k, n, k % 2 == 1 || k == 288, &mut rng)?;
        l.to_dtype(DType::F32)?;
        if l.bias.is_some() {
            l.bias = Some(Tensor::from_f32_values(
                (0..n).map(|i| i as f32 * -0.1).collect(),
                vec![n],
            )?);
        }
        let layer = SpikeLinear(l);
        let expected = layer.forward(&x)?;
        let projected = gpu.spike_linear(&layer)?;
        let start = gpu.transfer_stats();
        let y = projected.forward(&dev)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&y.to_cpu()?, &expected);
        close(&projected.predict(&x)?, &expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sparse_packs_skip_empty_words_and_preserve_replayable_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = SpikeLinear(Linear::new(512, 96, true, &mut Rng::new(321))?);
    layer.to_dtype(DType::F32)?;
    let op = gpu.spike_linear(&layer)?;
    let cell = GpuNeuron::integrate_and_fire(&gpu, Default::default())?;
    let ids = [0, 3, 9, 31, 32, 127, 128, 511, 512, 639, 1023, 3071, 3070];
    for count in [0, 1, 12, 13] {
        let mut data = vec![0.; 6 * 512];
        for &i in &ids[..count] {
            data[i] = 1.;
        }
        let x = Tensor::from_f32_values(data, vec![6, 512])?;
        let uploaded = gpu.upload_spikes(&PackedSpikes::pack(&x)?)?;
        let (scanned, _) = cell.packed_forward(&gpu.upload(&x)?, None)?;
        assert_eq!(scanned.known_count(), None);
        let start = gpu.transfer_stats();
        let y = op.forward(&uploaded)?;
        let events = uploaded.events()?;
        let sparse = op.forward_events(&events)?;
        assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 0);
        assert_eq!(uploaded.known_count(), Some(count));
        assert_eq!(events.known_count(), Some(count));
        assert_eq!(events.storage_bytes(), 4 + count.max(1) as u64 * 4);
        close(&y.to_cpu()?, &layer.forward(&x)?);
        close(&sparse.to_cpu()?, &layer.forward(&x)?);
        assert_eq!(y.to_cpu()?.data(), op.forward(&scanned)?.to_cpu()?.data());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reject_invalid_packed_projection() -> Result<()> {
    let gpu = Gpu::new()?;
    let bits = PackedSpikes::from_bytes(vec![3], vec![3], DType::F64)?;
    let x = gpu.upload_spikes(&bits)?;
    let w = gpu.upload(&Tensor::from_f32_values(vec![1.; 6], vec![2, 3])?)?;
    close(
        &x.linear(&w, None)?.to_cpu()?,
        &Tensor::from_f32_values(vec![2.; 2], vec![2])?,
    );
    let layer = SpikeLinear(Linear::new(3, 2, true, &mut Rng::new(12))?);
    layer.to_dtype(DType::F32)?;
    let op = gpu.spike_linear(&layer)?;
    let start = gpu.transfer_stats();
    assert!(x.linear(&w, Some(&w)).is_err());
    assert!(x.linear(&w.reshape(&[3, 2])?, None).is_err());
    assert!(
        gpu.upload_spikes(&PackedSpikes::from_bytes(vec![], vec![0], DType::F32)?)
            .is_err()
    );
    assert!(
        op.predict(&Tensor::from_f32_values(vec![0., 0.5, 1.], vec![3])?)
            .is_err()
    );
    assert_eq!(gpu.transfer_stats().since(start), TransferStats::default());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn neuron_to_packed_projection_stays_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    let neuron = xiyiml_gpu::GpuNeuron::lif(&gpu, 2., true, Default::default())?;
    let mut rng = Rng::new(381);
    for n in [1, 7, 31, 32, 33, 129] {
        let layer = SpikeLinear(Linear::new(n, 11, true, &mut rng)?);
        layer.to_dtype(DType::F32)?;
        let weights = gpu.upload(&layer.0.weight)?;
        let bias = gpu.upload(layer.0.bias.as_ref().unwrap())?;
        let device = gpu.spike_linear(&layer)?;
        let x = gpu.upload(&Tensor::from_f32_values(
            (0..35 * 3 * n)
                .map(|_| rng.uniform() as f32 * 1.7)
                .collect(),
            vec![35, 3, n],
        )?)?;
        let init = gpu.upload(&Tensor::from_f32_values(vec![0.5; 3 * n], vec![3, n])?)?;
        let (dense, v) = neuron.multi_step_with_state(&x, Some(&init))?;
        let target = dense.linear(&weights, Some(&bias))?.to_cpu()?;
        let before = gpu.transfer_stats();
        let (pred, state) = device.forward_neuron(&neuron, &x, Some(&init))?;
        assert_eq!(
            gpu.transfer_stats().since(before),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&pred.to_cpu()?, &target);
        close(&state.to_cpu()?, &v.to_cpu()?);
        let (bits, _) = neuron.packed_forward(&x, Some(&init))?;
        assert_eq!(bits.storage_bytes(), (35 * (3 * n).div_ceil(32) * 4) as u64);
        close(&bits.unpack()?.to_cpu()?, &dense.to_cpu()?);
        close(&bits.linear(&weights, Some(&bias))?.to_cpu()?, &target);
        let start = gpu.transfer_stats();
        assert!(device.forward_neuron(&neuron, &x, Some(&weights)).is_err());
        assert_eq!(gpu.transfer_stats().since(start), TransferStats::default());
    }
    Ok(())
}
