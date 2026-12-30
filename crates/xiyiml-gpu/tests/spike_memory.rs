use xiyiml::{DType, Result, Tensor, snn::NeuronConfig};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor, SpikePrecision};

fn values(gpu: &Gpu, shape: &[usize], shift: usize) -> Result<GpuTensor> {
    let x = (0..shape.iter().product())
        .map(|i| ((i * 43 + shift) % 83) as f32 / 32. - 0.625)
        .collect();
    gpu.upload(&Tensor::from_f32_values(x, shape.to_vec())?)
}

fn close(got: &GpuTensor, expected: &GpuTensor) -> Result<()> {
    assert_eq!(got.shape(), expected.shape());
    for (x, y) in got.to_cpu()?.data().iter().zip(expected.to_cpu()?.data()) {
        assert!((x - y).abs() < 5e-5 * (1. + y.abs()), "{x} vs {y}");
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn budgeted_spike_bptt_matches_device_gradients_without_readback() -> Result<()> {
    let gpu = Gpu::new()?;
    let input = values(&gpu, &[131, 3, 5], 3)?;
    let voltage = values(&gpu, &[3, 5], 5)?;
    let dy = values(&gpu, input.shape(), 11)?;
    let rate = values(&gpu, voltage.shape(), 19)?;
    let dv = values(&gpu, voltage.shape(), 27)?;
    let cfg = NeuronConfig::default();
    for cell in [
        GpuNeuron::lif(&gpu, 2., true, cfg)?,
        GpuNeuron::parametric_lif(&gpu, 2.5, true, cfg)?,
        GpuNeuron::parametric_if(&gpu, 1.2, cfg)?.with_precision(SpikePrecision {
            storage: DType::BF16,
            forward: DType::F16,
            backward: DType::F32,
        })?,
    ] {
        for seed in [&dy, &rate] {
            let plan = cell.backward_plan(&input, seed, None)?;
            assert!(plan.chunks > 1 && plan.estimated_peak_bytes < plan.unchunked_bytes);
            assert!(
                cell.backward_plan(&input, seed, Some(plan.estimated_peak_bytes - 1))
                    .is_err()
            );
            assert_eq!(
                cell.backward_plan(&input, seed, Some(plan.unchunked_bytes))?
                    .chunks,
                1
            );
            let expected = if seed.shape() == input.shape() {
                cell.spikes_vjp(&input, Some(&voltage), seed, Some(&dv))?
            } else {
                cell.spike_rate_vjp(&input, Some(&voltage), seed, Some(&dv))?
            };
            let before = gpu.transfer_stats();
            let out = cell.backward_with_budget(
                &input,
                Some(&voltage),
                seed,
                Some(&dv),
                Some(plan.estimated_peak_bytes),
            )?;
            assert_eq!(
                gpu.transfer_stats().downloaded_bytes,
                before.downloaded_bytes
            );
            assert_eq!(out.plan, plan);
            close(&out.grad_input, &expected.grad_input)?;
            close(&out.grad_initial, &expected.grad_initial)?;
            if let Some(dw) = expected.grad_w {
                close(&out.grad_w.unwrap(), &dw)?;
            } else {
                assert!(out.grad_w.is_none());
            }
        }
    }
    let cell = GpuNeuron::integrate_and_fire(&gpu, cfg)?;
    let short = input.narrow(0, 0, 3)?;
    assert!(cell.backward_plan(&input, &short, None).is_err());
    assert!(
        cell.backward_with_budget(&input, None, &dy, Some(&short), None)
            .is_err()
    );
    let out = cell.backward_with_budget(&short, None, &short, None, None)?;
    assert_eq!(out.plan.chunks, 1);
    close(
        &out.grad_input,
        &cell.spikes_vjp(&short, None, &short, None)?.grad_input,
    )?;
    Ok(())
}
