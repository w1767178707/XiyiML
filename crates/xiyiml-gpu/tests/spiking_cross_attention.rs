use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    random::Rng,
    snn::{
        Surrogate,
        layer::{SpikingCrossAttention, SpikingCrossAttentionConfig},
        models::{Cell, CellKind, SpikformerConfig, spiking_self_attention},
    },
};
use xiyiml_gpu::Gpu;

fn values(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + offset) % 89) as f32 / 21. - 2.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(expected: &Tensor, actual: &Tensor, label: &str) {
    assert_eq!(expected.shape(), actual.shape(), "{label}");
    for (i, (x, y)) in expected.data().into_iter().zip(actual.data()).enumerate() {
        assert!(
            (x - y).abs() < 8e-5 * (1. + x.abs()),
            "{label}[{i}]: {x} != {y}"
        );
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cross_attention_plif_inputs_parameters_and_sgd_stay_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut c = SpikingCrossAttentionConfig::new(6, 2);
    c.memory_dim = 4;
    c.cell.kind = CellKind::Plif {
        init_tau: 2.,
        decay_input: true,
    };
    c.cell.config.surrogate = Surrogate::ATan { alpha: 2. };
    c.cell.config.detach_reset = false;
    c.cell.config.threshold = 0.19;
    c.attention_cell = c.cell;
    c.attention_cell.config.threshold = 0.41;
    c.scale = 0.25;
    let layer = SpikingCrossAttention::with_config(c, &mut Rng::new(861))?;
    layer.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&layer)?;
    assert!(model.cpu_layers().is_empty());
    let params = layer.named_parameters();
    assert_eq!(params.len(), 12);
    assert_eq!(
        model.parameter_ids(),
        params.iter().map(|(_, t)| t.id()).collect::<Vec<_>>()
    );
    for (lq, lkv, b, t) in [(3, 7, 2, 3), (6, 2, 2, 3), (4, 5, 1, 1)] {
        let q = values(&[2, 3, lq, 6], 3)?;
        let memory = values(&[b, t, lkv, 4], 19)?;
        q.set_requires_grad(true)?;
        memory.set_requires_grad(true)?;
        let seed = values(&q.shape(), 67)?.scale(0.05)?;
        let cpu = layer.forward_cross(&q, &memory)?;
        let mut wrt = vec![q.clone(), memory.clone()];
        wrt.extend(layer.parameters());
        let expected = cpu.gradients(&wrt, Some(&seed), false)?;
        let inputs = [&gpu.upload(&q)?, &gpu.upload(&memory)?];
        let seeds = [&gpu.upload(&seed)?];
        let before = gpu.transfer_stats();
        let forward = model.forward_multi(&inputs)?;
        let grads = model.vjp(&inputs, &seeds)?;
        model.step_gradients(&inputs, &seeds, 0.01)?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                traffic.uploaded_bytes,
                traffic.downloaded_bytes,
                traffic.waits
            ),
            (0, 0, 0)
        );
        assert_eq!(
            (
                forward.len(),
                grads.outputs.len(),
                grads.inputs.len(),
                grads.parameters.len()
            ),
            (1, 1, 2, 12)
        );
        close(&cpu, &forward[0].to_cpu()?, "forward");
        close(&cpu, &grads.outputs[0].to_cpu()?, "vjp output");
        for (i, grad) in grads.inputs.iter().enumerate() {
            close(&expected[i], &grad.as_ref().unwrap().to_cpu()?, "input");
        }
        let mut updated = Vec::new();
        for ((grad, (name, p)), reference) in
            grads.parameters.iter().zip(&params).zip(&expected[2..])
        {
            close(reference, &grad.as_ref().unwrap().to_cpu()?, name);
            updated.push(p.sub(&reference.scale(0.01)?)?);
        }
        model.sync_to_cpu()?;
        for (reference, (name, p)) in updated.iter().zip(&params) {
            close(reference, p, name);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spikformer_self_attention_trains_through_folded_frames() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cell = Cell::default();
    cell.config.threshold = 0.22;
    let net = spiking_self_attention(6, 2, cell, 0.36, &mut Rng::new(120))?;
    net.to_dtype(DType::F32)?;
    let model = gpu.accelerate(&net)?;
    assert!(model.cpu_layers().is_empty());
    for (b, t, l) in [(2, 3, 7), (1, 2, 5)] {
        let x = values(&[b, t, 6, l], 18)?;
        x.set_requires_grad(true)?;
        let seed = values(&x.shape(), 59)?.scale(0.05)?;
        let output = net.forward(&x)?;
        let mut inputs = vec![x.clone()];
        inputs.extend(net.parameters());
        let expected = output.gradients(&inputs, Some(&seed), false)?;
        let (x, seed) = (gpu.upload(&x)?, gpu.upload(&seed)?);
        let before = gpu.transfer_stats();
        let grads = model.vjp(&[&x], &[&seed])?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                traffic.uploaded_bytes,
                traffic.downloaded_bytes,
                traffic.waits
            ),
            (0, 0, 0)
        );
        close(&output, &grads.outputs[0].to_cpu()?, "self-attention");
        assert_eq!(expected.len(), 1 + grads.parameters.len());
        for (a, g) in expected
            .iter()
            .zip(grads.inputs.iter().chain(&grads.parameters))
        {
            close(a, &g.as_ref().unwrap().to_cpu()?, "self-attention gradient");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spikformer_runs_end_to_end_with_dynamic_frames_and_shape_guards() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut config = SpikformerConfig {
        dim: 8,
        heads: 2,
        classes: 3,
        depth: 1,
        mlp_ratio: 2,
        ..Default::default()
    };
    config.cell.config.threshold = 0.15;
    let mut net = config.build(&mut Rng::new(91))?;
    net.to_dtype(DType::F32)?;
    net.eval();
    let model = gpu.accelerate(&net)?;
    assert!(model.cpu_layers().is_empty());
    for dims in [[2, 2, 3, 8, 12], [1, 3, 3, 12, 8]] {
        let x = values(&dims, 18)?;
        let expected = net.forward(&x)?;
        let actual = model.forward(&gpu.upload(&x)?)?;
        close(&expected, &actual.to_cpu()?, "Spikformer");
    }
    let x = values(&[1, 3, 2, 8, 8], 4)?;
    assert!(net.forward(&x).is_err());
    assert!(model.forward(&gpu.upload(&x)?).is_err());
    Ok(())
}
