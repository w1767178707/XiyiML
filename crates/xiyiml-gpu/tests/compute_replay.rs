use xiyiml::{
    Result, Tensor,
    snn::{Neuron, NeuronConfig, Reset, Surrogate},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuStatefulNeuron};

fn tensor(shape: &[usize], x: f32) -> Result<Tensor> {
    Tensor::from_f32_values(vec![x; shape.iter().product()], shape.to_vec())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn recurrent_replay_uses_simultaneous_feedback_and_validates_slots() -> Result<()> {
    let gpu = Gpu::new()?;
    let (a, b) = (tensor(&[3], 1.)?, tensor(&[3], 2.)?);
    let mut p = gpu.bind_compute_host(&[&a, &b], |xs| {
        Ok(vec![xs[1].add(&xs[0])?, xs[0].sub(&xs[1])?])
    })?;
    assert!(p.snapshot(0).is_err());
    assert!(p.output_shape(2).is_err());
    assert!(p.write_input(2, &a).is_err());
    assert!(p.write_input(0, &tensor(&[1, 3], 1.)?).is_err());
    assert!(
        p.write_input(0, &Tensor::new(vec![0.; 3], vec![3])?)
            .is_err()
    );
    let stats = gpu.transfer_stats();
    let slots = &[(0, 0), (1, 1)];
    for invalid in [&[(0, 0), (1, 0)][..], &[(0, 2)], &[(3, 1)]] {
        assert!(p.replay_steps(1, invalid).is_err());
    }
    assert!(p.replay_steps(0, slots).is_err());
    p.replay_steps(3, slots)?;
    let delta = gpu.transfer_stats().since(stats);
    assert_eq!(
        (
            delta.submissions,
            delta.uploaded_bytes,
            delta.downloaded_bytes
        ),
        (1, 0, 0)
    );
    let saved = p.snapshot(0)?;
    p.replay_steps(1, slots)?;
    assert_eq!(p.snapshot(0)?.to_cpu()?.data(), vec![4.; 3]);
    p.prepare_next()?;
    p.write_input(0, &a)?;
    assert!(p.snapshot(0).is_err());
    p.replay_and_wait()?;
    let values = p.into_outputs()?;
    assert_eq!(saved.to_cpu()?.data(), vec![6.; 3]);
    assert_eq!(values[0].to_cpu()?.data(), vec![9.; 3]);
    assert_eq!(values[1].to_cpu()?.data(), vec![-7.; 3]);
    let mut alias = gpu.bind_compute_host(&[&a], |xs| Ok(vec![xs[0].relu()?, xs[0].clone()]))?;
    assert!(alias.replay_steps(2, &[(0, 0)]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn capture_rejects_host_reads_and_recovers() -> Result<()> {
    let gpu = Gpu::new()?;
    let v = gpu.upload(&tensor(&[5], 2.)?)?;
    assert!(gpu.bind_compute(|| Ok(vec![])).is_err());
    assert!(gpu.bind_compute(|| Ok(vec![v.clone()])).is_err());
    assert!(
        gpu.bind_compute(|| {
            v.relu()?.to_cpu()?;
            Ok(vec![v.clone()])
        })
        .is_err()
    );
    assert!(
        gpu.bind_compute(|| {
            let _ = gpu.bind_compute(|| Ok(vec![v.relu()?]))?;
            Ok(vec![v.clone()])
        })
        .is_err()
    );
    let mut p = gpu.bind_compute(|| Ok(vec![v.square()?]))?;
    assert!(p.write_input(0, &tensor(&[5], 1.)?).is_err());
    p.replay()?;
    assert_eq!(p.into_outputs()?[0].to_cpu()?.data(), vec![4.; 5]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn state_and_input_gradients_support_one_frame_and_conductance_channels() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&tensor(&[7], 0.5)?)?;
    let v = gpu.upload(&tensor(&[7], 0.25)?)?;
    let cell = GpuNeuron::parametric_if(&gpu, 1., Default::default())?;
    let one = cell.single_step_vjp(&x, Some(&v), &x, Some(&v))?;
    let seq = cell.spikes_vjp(
        &x.reshape(&[1, 7])?,
        Some(&v),
        &x.reshape(&[1, 7])?,
        Some(&v),
    )?;
    assert_eq!(one.grad_input.shape(), &[7]);
    assert_eq!(one.spikes.shape(), &[7]);
    for (a, b) in [
        (&one.grad_input, &seq.grad_input),
        (&one.grad_initial, &seq.grad_initial),
        (one.grad_w.as_ref().unwrap(), seq.grad_w.as_ref().unwrap()),
    ] {
        assert_eq!(a.to_cpu()?.data(), b.to_cpu()?.data());
    }
    let neuron = GpuStatefulNeuron::from_cpu(&gpu, &Neuron::conductance(Default::default())?)?;
    let currents = gpu.upload(&tensor(&[7, 3], 0.1)?)?;
    let one = neuron.single_step_vjp(&currents, None, &x, None)?;
    let seq = neuron.spikes_vjp(
        &currents.reshape(&[1, 7, 3])?,
        None,
        &x.reshape(&[1, 7])?,
        None,
    )?;
    assert_eq!(one.grad_input.shape(), &[7, 3]);
    assert_eq!(one.spikes.shape(), &[7]);
    assert_eq!(
        one.grad_input.to_cpu()?.data(),
        seq.grad_input.to_cpu()?.data()
    );
    assert_eq!(
        one.grad_initial.to_cpu()?.data(),
        seq.grad_initial.to_cpu()?.data()
    );
    assert!(
        neuron
            .single_step_vjp(&currents, None, &currents, None)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn register_trace_matches_cpu_for_seeded_state_and_rate() -> Result<()> {
    let gpu = Gpu::new()?;
    let shape = vec![32, 129];
    let x = Tensor::from_f32_values(
        (0..32 * 129)
            .map(|i| ((i * 37) % 113) as f32 / 64. - 0.25)
            .collect(),
        shape.clone(),
    )?;
    let init = tensor(&[129], 0.125)?;
    x.set_requires_grad(true)?;
    init.set_requires_grad(true)?;
    let (gx, gi) = (gpu.upload(&x)?, gpu.upload(&init)?);
    let dy = tensor(&[129], 0.5)?;
    let dv = tensor(&[129], 0.25)?;
    let (gy, gv) = (gpu.upload(&dy)?, gpu.upload(&dv)?);
    for reset in [Reset::Soft, Reset::Hard(-0.25)] {
        for detach_reset in [false, true] {
            let cfg = NeuronConfig {
                reset,
                detach_reset,
                surrogate: Surrogate::Sigmoid { alpha: 4. },
                ..Default::default()
            };
            for cell in [
                Neuron::integrate_and_fire(cfg)?,
                Neuron::lif(2., true, cfg)?,
            ] {
                x.zero_grad();
                init.zero_grad();
                let (s, v) = cell.multi_step_with_state(&x, Some(&init))?;
                s.mean_dim(0, false)?
                    .mul(&dy)?
                    .sum()?
                    .add(&v.mul(&dv)?.sum()?)?
                    .backward()?;
                let fast = GpuNeuron::from_cpu(&gpu, &cell)?;
                let mut plan = gpu.bind_compute(|| {
                    let r = fast.spike_rate_vjp(&gx, Some(&gi), &gy, Some(&gv))?;
                    Ok(vec![r.spikes, r.voltage, r.grad_input, r.grad_initial])
                })?;
                plan.replay()?;
                let outputs = plan.into_outputs()?;
                for (out, expected) in outputs.iter().zip([
                    s.data(),
                    v.data(),
                    x.grad().unwrap(),
                    init.grad().unwrap(),
                ]) {
                    let host = out.to_cpu()?.data();
                    assert_eq!(host.len(), expected.len());
                    assert!(
                        host.iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 2e-5 * (1. + b.abs()))
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn direct_compute_groups_dependencies_and_readback_and_recovers_from_error() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = gpu.upload(&tensor(&[128], -2.)?)?;
    let b = gpu.upload(&tensor(&[128], 3.)?)?;
    let start = gpu.transfer_stats();
    let resident = gpu.compute(|| x.add(&b)?.relu()?.add(&b)?.square())?;
    let mid = gpu.transfer_stats();
    assert_eq!(mid.submissions, start.submissions + 1);
    assert_eq!(mid.waits, start.waits);
    assert_eq!(mid.downloaded_bytes, start.downloaded_bytes);
    let host = gpu.compute_host(|| resident.sub(&b)?.relu()?.square())?;
    let done = gpu.transfer_stats();
    assert_eq!(done.submissions, mid.submissions + 1);
    assert_eq!(done.downloaded_bytes, mid.downloaded_bytes + 128 * 4);
    assert_eq!(done.waits, mid.waits + 1);
    assert_eq!(host.data(), vec![169.; 128]);
    assert!(
        gpu.compute(|| {
            let y = x.square()?;
            y.to_cpu()?;
            Ok(y)
        })
        .is_err()
    );
    assert!(gpu.compute(|| gpu.compute(|| b.square())).is_err());
    assert_eq!(gpu.transfer_stats().submissions, done.submissions);
    assert_eq!(gpu.compute_host(|| b.square())?.data(), vec![9.; 128]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compute_checks_context_before_readback() -> Result<()> {
    let gpu = Gpu::new()?;
    let devices = Gpu::available_devices()?;
    assert!(devices.iter().any(|name| name == gpu.name()));
    assert!(Gpu::matching("xiyiml-no-such-vulkan-adapter").is_err());
    let other = Gpu::matching(&gpu.name().to_lowercase())?;
    assert_eq!(other.name(), gpu.name());
    let x = other.upload(&tensor(&[2], 1.)?)?;
    let before = other.transfer_stats().submissions;
    assert!(gpu.compute(|| x.relu()).is_err());
    assert!(gpu.compute_host(|| Ok(x.clone())).is_err());
    assert_eq!(other.transfer_stats().submissions, before);
    Ok(())
}
