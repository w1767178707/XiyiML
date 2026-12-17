use xiyiml::{
    DType, Result, Tensor, cpu, no_grad,
    snn::{
        Neuron, NeuronConfig, Reset, Surrogate,
        events::{Binning, Event, EventStream},
        spike_ops::PackedSpikes,
    },
};

#[test]
fn time_major_bptt_is_deterministic_with_uneven_worker_widths() -> Result<()> {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            cpu::set_num_threads(self.0).unwrap();
        }
    }
    let _restore = Restore(cpu::num_threads());
    let (steps, batch, width) = (17, 31, 499);
    let data = |len| {
        (0..len)
            .map(|i| (i * 97 % 123) as f64 / 65. - 0.33)
            .collect()
    };
    let seed: Vec<_> = (0..batch * width * steps)
        .map(|i| ((i * 73 % 51) as f64 - 17.) / 45.)
        .collect();
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(data(seed.len()), [steps, width, batch], dtype)?
            .transpose(1, 2)?;
        let v =
            Tensor::new_with_dtype(data(batch * width), [width, batch], dtype)?.transpose(0, 1)?;
        x.set_requires_grad(true)?;
        v.set_requires_grad(true)?;
        let cfg = NeuronConfig {
            threshold: 0.86,
            reset: Reset::Hard(-0.22),
            ..Default::default()
        };
        let soft = NeuronConfig {
            reset: Reset::Soft,
            detach_reset: true,
            surrogate: Surrogate::ATan { alpha: 1.4 },
            ..cfg
        };
        for cell in [
            Neuron::integrate_and_fire(cfg)?,
            Neuron::lif(2.75, false, soft)?,
            Neuron::parametric_lif(2.75, false, cfg, dtype)?,
            Neuron::parametric_lif(2.75, true, soft, dtype)?,
        ] {
            let run = |threads| -> Result<Vec<Vec<f64>>> {
                cpu::set_num_threads(threads)?;
                x.zero_grad();
                v.zero_grad();
                if let Some(w) = cell.w() {
                    w.zero_grad();
                }
                let (s, last) = cell.multi_step_with_state(&x, Some(&v))?;
                let (s_infer, last_infer) = no_grad(|| cell.multi_step_with_state(&x, Some(&v)))?;
                assert_eq!(s.data(), s_infer.data());
                assert_eq!(last.data(), last_infer.data());
                s.backward_with_grad(&seed)?;
                last.backward_with_grad(&seed[..v.numel()])?;
                let mut all = vec![s.data(), last.data(), x.grad().unwrap(), v.grad().unwrap()];
                if let Some(w) = cell.w() {
                    all.push(w.grad().unwrap());
                }
                Ok(all)
            };
            assert_eq!(run(1)?, run(4)?);
        }
    }
    Ok(())
}

#[test]
fn event_bins_match_direct_assignment_across_the_full_clock_range() -> Result<()> {
    let events = [
        0,
        0,
        1,
        2,
        3,
        u64::MAX / 3,
        u64::MAX / 3 + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    let stream = EventStream::new(
        2,
        1,
        events
            .iter()
            .enumerate()
            .map(|(i, &time)| Event {
                x: i % 2,
                y: 0,
                positive: i % 3 == 0,
                time,
            })
            .collect(),
    )?;
    let weights = Tensor::from_f32_values(vec![1.; events.len()], vec![events.len()])?;
    for bins in [
        Binning::Time(7),
        Binning::Count(3),
        Binning::Count(10),
        Binning::SpikingJellyTime(3),
        Binning::Duration(u64::MAX / 3),
        Binning::SpikingJellyDuration(u64::MAX / 3),
    ] {
        let frames = stream.frames(bins, DType::F32)?;
        let mut expected = vec![0.; frames.numel()];
        for (i, e) in stream.events().iter().enumerate() {
            let t = match bins {
                Binning::Time(steps) => ((u128::from(e.time) * steps as u128) >> 64) as usize,
                Binning::Count(steps) => i
                    .checked_div(events.len() / steps)
                    .unwrap_or(steps - 1)
                    .min(steps - 1),
                Binning::SpikingJellyTime(steps) => {
                    (e.time / (u64::MAX / steps as u64)).min(steps as u64 - 1) as usize
                }
                Binning::Duration(us) => (e.time / us) as usize,
                Binning::SpikingJellyDuration(us) => {
                    ((e.time / us) as usize).min(frames.shape()[0] - 1)
                }
            };
            expected[t * 4 + usize::from(e.positive) * 2 + e.x] += 1.;
        }
        assert_eq!(frames.data(), expected);
        assert_eq!(stream.weighted_frames(bins, &weights)?.data(), expected);
    }
    Ok(())
}

#[test]
fn event_collisions_preserve_wide_sums_and_only_the_last_surface_time() -> Result<()> {
    let stream = EventStream::new(
        1,
        1,
        [1, 2, 3, 7]
            .map(|time| Event {
                time,
                x: 0,
                y: 0,
                positive: true,
            })
            .to_vec(),
    )?;
    let weights = Tensor::from_f32_values(vec![16777216., 1., -16777216., 5.], vec![4])?;
    weights.set_requires_grad(true)?;
    let b = Binning::Time(1);
    let frame = stream.weighted_frames_in(0..6, b, &weights)?;
    assert_eq!(frame.data(), [0., 1.]);
    frame.backward_with_grad(&[0., 2.])?;
    assert_eq!(weights.grad().unwrap(), [2., 2., 2., 0.]);
    assert_eq!(
        stream.time_surface(5, 2., DType::F64)?.data(),
        [0., (-1f64).exp()]
    );
    assert_eq!(stream.time_surface(7, 2., DType::F32)?.data(), [0., 1.]);
    assert_eq!(
        stream.time_surface(u64::MAX, 1., DType::F64)?.data(),
        [0., 0.]
    );
    Ok(())
}

#[test]
fn weighted_frames_validate_windows_collisions_and_gradients() -> Result<()> {
    let stream = EventStream::new(
        1,
        1,
        (0..6)
            .map(|time| Event {
                time,
                x: 0,
                y: 0,
                positive: false,
            })
            .collect(),
    )?;
    for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
        let weights =
            Tensor::new_with_dtype(vec![f64::NAN, 1., 2., 4., 8., f64::INFINITY], [6], dtype)?;
        weights.set_requires_grad(true)?;
        let bins = Binning::Duration(2);
        assert!(stream.weighted_frames(bins, &weights).is_err());
        let output = stream.weighted_frames_in(1..5, bins, &weights)?;
        assert_eq!(output.data(), [3., 0., 12., 0.]);
        output.backward_with_grad(&[3., 7., 5., 11.])?;
        assert_eq!(weights.grad().unwrap(), [0., 3., 3., 5., 5., 0.]);
        let empty = stream.weighted_frames_in(6..10, bins, &weights)?;
        assert_eq!(empty.data(), [0.; 4]);
    }
    let large = Tensor::from_f32_values(vec![f32::MAX; 6], vec![6])?;
    assert!(stream.weighted_frames(Binning::Time(1), &large).is_err());
    Ok(())
}

#[test]
fn packed_spikes_match_strided_binary_values_and_reject_bad_tail() -> Result<()> {
    for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
        for cols in 1..=9 {
            let x = Tensor::new_with_dtype(
                (0..cols * 3)
                    .map(|i| if i % 3 == 0 { 1. } else { -0. })
                    .collect(),
                [3, cols],
                dtype,
            )?
            .transpose(0, 1)?;
            let packed = PackedSpikes::pack(&x)?;
            assert_eq!(packed.unpack()?.data(), x.data());
            assert_eq!(packed.count(), cols);
        }
        for value in [f64::NAN, f64::INFINITY, 0.5, -1.] {
            let mut data = vec![0.; 17];
            data[16] = value;
            let x = Tensor::new_with_dtype(data, [17], dtype)?;
            assert!(PackedSpikes::pack(&x).is_err());
        }
    }
    Ok(())
}
