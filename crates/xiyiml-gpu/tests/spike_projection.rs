use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
    snn::{NeuronConfig, Reset, Surrogate, spike_ops::SpikeLinear},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor, SpikePrecision, TransferStats};

fn data(gpu: &Gpu, shape: &[usize], shift: usize) -> Result<GpuTensor> {
    gpu.upload(&Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 37 + i / 19 * 17 + shift) % 177) as f32 / 64. - 0.5)
            .collect(),
        shape.to_vec(),
    )?)
}

fn close(a: &GpuTensor, b: &GpuTensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    for (i, (a, b)) in a
        .to_cpu()?
        .data()
        .iter()
        .zip(b.to_cpu()?.data())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 2e-5 * (1. + b.abs()),
            "element {i}: {a} != {b}"
        );
    }
    Ok(())
}

fn layer(k: usize, n: usize, bias: bool) -> Result<SpikeLinear> {
    let layer = SpikeLinear(Linear::new(k, n, bias, &mut Rng::new(242))?);
    layer.to_dtype(DType::F32)?;
    Ok(layer)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn matching_matrix_state_selects_a_single_batch_without_reinterpreting_sequences() -> Result<()> {
    let gpu = Gpu::new()?;
    let projection = gpu.spike_linear(&layer(11, 5, true)?)?;
    let cell = GpuNeuron::lif(
        &gpu,
        2.,
        false,
        NeuronConfig {
            reset: Reset::Hard(-0.25),
            ..Default::default()
        },
    )?;
    let x = data(&gpu, &[3, 11], 7)?;
    let initial = data(&gpu, &[3, 11], 1)?;
    let dy = data(&gpu, &[3, 5], 9)?;
    let terminal = data(&gpu, &[3, 11], 13)?;
    let single = projection.vjp_neuron_fused(&cell, &x, Some(&initial), &dy, Some(&terminal))?;
    let batched = projection.vjp_neuron_fused(
        &cell,
        &x.reshape(&[1, 3, 11])?,
        Some(&initial),
        &dy.reshape(&[1, 3, 5])?,
        Some(&terminal),
    )?;
    let (y, v) = projection.forward_neuron_fused(&cell, &x, Some(&initial))?;
    close(&single.output, &batched.output.reshape(&[3, 5])?)?;
    close(&single.output, &y)?;
    close(&single.voltage, &v)?;
    close(&single.grad_input, &batched.grad_input.reshape(&[3, 11])?)?;
    close(&single.grad_initial, &batched.grad_initial)?;
    close(&single.grad_weight, &batched.grad_weight)?;
    let series = projection.vjp_neuron_fused(&cell, &x, None, &dy, None)?;
    assert_eq!(series.voltage.shape(), [11]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn projection_vjp_matches_separate_scans_and_surrogate_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let custom = NeuronConfig {
        reset: Reset::Soft,
        detach_reset: true,
        surrogate: Surrogate::ATan { alpha: 2. },
        ..Default::default()
    };
    for (steps, k, out, bias) in [(1, 1, 1, false), (9, 129, 19, true), (33, 17, 137, true)] {
        let layer = gpu.spike_linear(&layer(k, out, bias)?)?;
        let x = data(&gpu, &[steps, 3, k], 11)?;
        let v = data(&gpu, &[3, k], 2)?;
        let dy = data(&gpu, &[steps, 3, out], 19)?;
        let dv = data(&gpu, &[3, k], 23)?;
        for cell in [
            GpuNeuron::integrate_and_fire(&gpu, Default::default())?,
            GpuNeuron::lif(&gpu, 2., true, Default::default())?,
            GpuNeuron::lif(&gpu, 2.5, false, custom)?,
            GpuNeuron::parametric_lif(&gpu, 2.25, true, custom)?.with_precision(
                SpikePrecision {
                    storage: DType::BF16,
                    forward: DType::F16,
                    backward: DType::F32,
                },
            )?,
        ] {
            let (bits, end) = cell.packed_forward(&x, Some(&v))?;
            let y = layer.forward(&bits)?;
            let g = layer.vjp(&bits, &dy)?;
            let adj = cell.spikes_vjp(&x, Some(&v), &g.grad_input, Some(&dv))?;
            let before = gpu.transfer_stats();
            let pass = layer.vjp_neuron_fused(&cell, &x, Some(&v), &dy, Some(&dv))?;
            assert_eq!(
                gpu.transfer_stats().since(before),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&pass.output, &y)?;
            close(&pass.voltage, &end)?;
            close(&pass.grad_input, &adj.grad_input)?;
            close(&pass.grad_initial, &adj.grad_initial)?;
            close(&pass.grad_weight, &g.grad_weight)?;
            assert_eq!(pass.grad_bias.is_some(), bias);
            assert_eq!(pass.grad_w.is_some(), cell.w().is_some());
            if let Some(db) = g.grad_bias {
                close(pass.grad_bias.as_ref().unwrap(), &db)?;
            }
            if let Some(dw) = adj.grad_w {
                close(pass.grad_w.as_ref().unwrap(), &dw)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fused_projection_composes_across_calls_and_steps_after_validation() -> Result<()> {
    let gpu = Gpu::new()?;
    let host = layer(13, 7, true)?;
    let mut proj = gpu.spike_linear(&host)?;
    let mut cell = GpuNeuron::parametric_lif(&gpu, 2., true, Default::default())?;
    let x = data(&gpu, &[7, 2, 13], 21)?;
    let dy = data(&gpu, &[7, 2, 7], 9)?;
    let dv = data(&gpu, &[2, 13], 17)?;
    let all = proj.vjp_neuron_fused(&cell, &x, None, &dy, Some(&dv))?;
    let a = x.narrow(0, 0, 3)?;
    let b = x.narrow(0, 3, 4)?;
    let (_, mid) = proj.forward_neuron_fused(&cell, &a, None)?;
    let r = proj.vjp_neuron_fused(&cell, &b, Some(&mid), &dy.narrow(0, 3, 4)?, Some(&dv))?;
    let l = proj.vjp_neuron_fused(&cell, &a, None, &dy.narrow(0, 0, 3)?, Some(&r.grad_initial))?;
    close(&all.grad_initial, &l.grad_initial)?;
    close(&all.voltage, &r.voltage)?;
    close(&all.grad_input.narrow(0, 0, 3)?, &l.grad_input)?;
    close(&all.grad_input.narrow(0, 3, 4)?, &r.grad_input)?;
    close(&all.grad_weight, &l.grad_weight.add(&r.grad_weight)?)?;
    close(
        all.grad_w.as_ref().unwrap(),
        &l.grad_w.unwrap().add(&r.grad_w.unwrap())?,
    )?;
    let (loss, feedback) = proj.vjp_neuron_fused_with(&cell, &x, None, |output| {
        let y = output.scale(0.5)?;
        Ok((y.clone(), y, None))
    })?;
    close(&loss, &all.output.scale(0.5)?)?;
    let manual = proj.vjp_neuron_fused(&cell, &x, None, &loss, None)?;
    close(&feedback.grad_input, &manual.grad_input)?;
    let before = gpu.transfer_stats();
    assert!(
        proj.step_neuron_fused(&mut cell, &x, None, &dy, Some(&x), 0.01)
            .is_err()
    );
    assert!(
        proj.step_neuron_fused(&mut cell, &x, None, &x, None, 0.01)
            .is_err()
    );
    assert_eq!(gpu.transfer_stats().since(before), TransferStats::default());
    let lr = 0.01;
    let pass = proj.step_neuron_fused(&mut cell, &x, None, &dy, Some(&dv), lr)?;
    close(&pass.output, &all.output)?;
    close(&pass.grad_input, &all.grad_input)?;
    let expected_w = gpu
        .upload(&host.0.weight)?
        .sub(&all.grad_weight.scale(lr)?)?;
    let expected_b = gpu
        .upload(host.0.bias.as_ref().unwrap())?
        .sub(&all.grad_bias.unwrap().scale(lr)?)?;
    proj.copy_to(&host)?;
    close(&gpu.upload(&host.0.weight)?, &expected_w)?;
    close(&gpu.upload(host.0.bias.as_ref().unwrap())?, &expected_b)?;
    close(cell.w().unwrap(), &all.grad_w.unwrap().scale(-lr)?)?;
    Ok(())
}
