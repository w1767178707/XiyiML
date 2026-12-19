//! Device-resident training at reduced widths. The reference and device host
//! are built separately, so a missing buffer sync cannot pass by aliasing.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, Sequential},
    random::Rng,
    snn::models::*,
};
use xiyiml_gpu::{Accelerated, Gpu};

fn check(label: &str, cpu: &Tensor, gpu: &Tensor, tolerance: f64) {
    assert_eq!(cpu.shape(), gpu.shape(), "{label}");
    assert_eq!(cpu.dtype(), gpu.dtype(), "{label}");
    for (i, (a, b)) in cpu.data().into_iter().zip(gpu.data()).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1. + a.abs()),
            "{label}[{i}] {a} != {b}"
        );
    }
}

fn train_step(
    gpu: &Gpu,
    name: &str,
    cpu: &dyn Module,
    host: &dyn Module,
    mut model: Accelerated<'_>,
    shape: &[usize],
) -> Result<()> {
    eprintln!("training {name} with {shape:?}");
    assert!(cpu.is_training() && host.is_training());
    assert!(model.cpu_layers().is_empty(), "{name}");
    let input = Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 113 + 3) % 433) as f32 / 137. - 1.)
            .collect(),
        shape.to_vec(),
    )?;
    input.set_requires_grad(true)?;
    let y = cpu.forward(&input)?;
    let seed = Tensor::from_f32_values(
        (0..y.numel())
            .map(|i| ((i * 17 + 3) % 29) as f32 / 512. - 0.02)
            .collect(),
        y.shape(),
    )?;
    let params = host.named_parameters();
    let reference = cpu.named_parameters();
    let mut wrt = vec![input.clone()];
    let mut active = Vec::new();
    for id in model.parameter_ids() {
        let index = params.iter().position(|(_, p)| p.id() == id).expect(name);
        assert_eq!(params[index].0, reference[index].0);
        wrt.push(reference[index].1.clone());
        active.push(&params[index]);
    }
    let expected = y.gradients(&wrt, Some(&seed), false)?;
    let x = gpu.upload(&input)?;
    let dy = gpu.upload(&seed)?;
    let before = gpu.transfer_stats();
    let grads = model.vjp(&[&x], &[&dy])?;
    model.apply_gradients(&grads.parameters, 0.01)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
        (0, 0, 0),
        "{name}"
    );
    assert_eq!(grads.outputs.len(), 1);
    assert_eq!(grads.inputs.len(), 1);
    assert_eq!(grads.parameters.len(), active.len());
    let mut tensors = vec![&grads.outputs[0], grads.inputs[0].as_ref().expect(name)];
    for ((label, _), grad) in active.iter().zip(&grads.parameters) {
        tensors.push(grad.as_ref().expect(label));
    }
    let result = gpu.download(&tensors)?;
    check(name, &y, &result[0], 3e-4);
    check("input gradient", &expected[0], &result[1], 3e-4);
    for (i, (label, param)) in active.iter().enumerate() {
        check(label, &expected[i + 1], &result[i + 2], 3e-4);
        // The device update must leave the CPU weights untouched until sync.
        assert_eq!(
            param.data_f32_bits()?,
            wrt[i + 1].data_f32_bits()?,
            "{label}"
        );
    }
    model.sync_to_cpu()?;
    let mut changed = false;
    for (i, (label, param)) in active.iter().enumerate() {
        let initial = &wrt[i + 1];
        let updated = initial.sub(&result[i + 2].scale(0.01)?)?;
        check(label, &updated, param, 2e-6);
        changed |= initial.data_f32_bits()? != param.data_f32_bits()?;
    }
    assert!(changed, "{name} must update at least one parameter");
    assert_eq!(host.rng_states(), cpu.rng_states(), "{name}");
    let (cpu_buffers, gpu_buffers) = (cpu.named_buffers(), host.named_buffers());
    assert_eq!(cpu_buffers.len(), gpu_buffers.len());
    let mut tracked = false;
    for ((label, reference), (key, value)) in cpu_buffers.iter().zip(gpu_buffers) {
        assert_eq!(label, &key);
        if label.ends_with("num_batches_tracked") {
            assert_eq!(reference.data_i64()?, value.data_i64()?, "{label}");
            tracked |= reference.data_i64()?[0] > 0;
        } else {
            check(label, reference, &value, 3e-4);
        }
    }
    assert!(tracked, "{name} should accumulate running statistics");
    Ok(())
}

fn compare(
    gpu: &Gpu,
    name: &str,
    build: impl Fn(&mut Rng) -> Result<Sequential>,
    dims: &[usize],
) -> Result<()> {
    let new = || -> Result<_> {
        let mut net = build(&mut Rng::new(176))?;
        net.to_dtype(DType::F32)?;
        net.train();
        Ok(net)
    };
    let (cpu, host) = (new()?, new()?);
    let model = gpu.accelerate(&host)?;
    assert_eq!(
        model.parameter_ids(),
        host.parameters().iter().map(Tensor::id).collect::<Vec<_>>(),
        "{name}"
    );
    train_step(gpu, name, &cpu, &host, model, dims)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fixed_spike_dhs() -> Result<()> {
    let gpu = Gpu::new()?;
    let new = || -> Result<_> {
        let mut net = SpikeDhsConfig {
            in_channels: 2,
            steps: 2,
            width: 1,
            classes: 3,
            auxiliary: [3, 5],
        }
        .build(&mut Rng::new(109))?;
        net.to_dtype(DType::F32)?;
        net.dgs_init_stage()?;
        net.dgs_finish_stage(&vec![DgsDirection::Larger; net.dgs_slopes().len()])?;
        net.train();
        Ok(net)
    };
    let (cpu, host) = (new()?, new()?);
    let fixed = host.fixed_classifier()?;
    let graph = fixed.graph()?;
    let model = gpu.accelerate_graph(&graph)?;
    assert!(model.parameter_ids().len() < host.parameters().len());
    train_step(&gpu, "fixed SpikeDHS", &cpu, &host, model, &[2, 2, 32, 32])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn dropout_in_voting_vgg_and_feedforward_snas() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut voting = VotingNetConfig::new(Benchmark::Mnist, 2);
    voting.hidden = 8;
    voting.votes = 2;
    voting.cell.config.threshold = 0.15;
    compare(
        &gpu,
        "VotingNet",
        |rng| voting.build(rng),
        &[2, 2, 1, 28, 28],
    )?;
    let mut vgg = VggConfig::new(VggDepth::V11, 3);
    vgg.in_channels = 1;
    vgg.width = 1;
    vgg.hidden = 8;
    vgg.pooled_side = 1;
    vgg.batch_norm = true;
    vgg.readout = Readout::Sequence;
    compare(&gpu, "VGG11", |rng| vgg.build(rng), &[2, 2, 1, 32, 32])?;
    let cell = SnasCellConfig::new([[0, 1, 2, 3], [0, 0, 4, 0], [0, 0, 0, 1], [0; 4]], false);
    let mut snas = SnasNetConfig::cifar10(cell);
    snas.width = 2;
    snas.input_size = 8;
    snas.steps = 2;
    snas.hidden = 8;
    compare(&gpu, "SNAS", |rng| snas.build(rng), &[2, 3, 8, 8])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spiking_residual_paths() -> Result<()> {
    let gpu = Gpu::new()?;
    for (depth, connection) in [
        (ResNetDepth::R18, Connection::PostActivation),
        (ResNetDepth::R18, Connection::Add),
        (ResNetDepth::R18, Connection::And),
        (ResNetDepth::R18, Connection::IAnd),
        (ResNetDepth::R50, Connection::IAnd),
    ] {
        let mut config = ResNetConfig::new(depth, connection, 3);
        config.width = 1;
        config.small_stem = true;
        config.cell.config.threshold = 0.13;
        compare(
            &gpu,
            &format!("{depth:?} {connection:?}"),
            |rng| config.build(rng),
            &[2, 2, 3, 8, 8],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn membrane_max_and_attention_networks() -> Result<()> {
    let gpu = Gpu::new()?;
    for block in [
        MsBlock::Membrane,
        MsBlock::Max,
        MsBlock::Attention {
            reduction: 2,
            dropout: 0.2,
        },
    ] {
        let config = MsResNetConfig {
            steps: 2,
            classes: 3,
            base_channels: 2,
            stem_kernel: 3,
            stem_stride: 1,
            stages: vec![(2, 1), (4, 1), (8, 1)],
            block,
            ..Default::default()
        };
        compare(
            &gpu,
            &format!("MsResNet {block:?}"),
            |rng| config.build(rng),
            &[2, 3, 8, 8],
        )?;
    }
    let mut config = MasnnConfig {
        steps: 2,
        classes: 3,
        stages: vec![(4, 2)],
        hidden: 6,
        time_reduction: 2,
        channel_reduction: 2,
        input_size: [8, 6],
        ..Default::default()
    };
    // The default threshold gives zero gradients for this small input.
    config.cell.config.threshold = 0.05;
    compare(&gpu, "MA-SNN", |rng| config.build(rng), &[2, 2, 2, 8, 6])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spike_driven_qk_and_max_transformers() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut spikformer = SpikformerConfig {
        dim: 8,
        heads: 2,
        depth: 1,
        classes: 3,
        mlp_ratio: 2,
        ..Default::default()
    };
    spikformer.cell.config.threshold = 0.011;
    compare(
        &gpu,
        "Spikformer",
        |rng| spikformer.build(rng),
        &[2, 2, 3, 8, 12],
    )?;
    let driven = SpikeDrivenTransformerConfig {
        dim: 8,
        heads: 2,
        depth: 1,
        classes: 3,
        steps: 2,
        mlp_ratio: 2.,
        pooling: [false, true, false, true],
        ..Default::default()
    };
    compare(
        &gpu,
        "SpikeDrivenTransformer",
        |rng| driven.build(rng),
        &[2, 3, 8, 12],
    )?;
    for axis in [QkAxis::Token, QkAxis::Channel] {
        let qk = QkFormerConfig {
            dim: 8,
            heads: [1, 2, 2],
            depths: [1; 3],
            classes: 3,
            steps: 2,
            mlp_ratio: 2.,
            axis,
            ..Default::default()
        };
        compare(
            &gpu,
            &format!("QKFormer {axis:?}"),
            |rng| qk.build(rng),
            &[2, 2, 3, 16, 16],
        )?;
    }
    for cifar in [false, true] {
        let max = MaxFormerConfig {
            dim: 8,
            depths: [1; 3],
            classes: 3,
            steps: 2,
            mlp_ratio: 2.,
            cifar,
            ..Default::default()
        };
        compare(
            &gpu,
            &format!("MaxFormer cifar={cifar}"),
            |rng| max.build(rng),
            &[2, 3, 16, 16],
        )?;
    }
    Ok(())
}
