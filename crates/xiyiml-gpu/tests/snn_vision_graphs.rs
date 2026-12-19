//! Full models at reduced widths, including the actual graph lowering and gradients.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, Sequential},
    random::Rng,
    snn::models::*,
};
use xiyiml_gpu::{Accelerated, Gpu};

fn check(label: &str, x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape(), "{label}");
    for (i, (a, b)) in x.data().into_iter().zip(y.data()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4 * (1. + a.abs()),
            "{label}[{i}] {a} != {b}"
        );
    }
}

fn compare(gpu: &Gpu, name: &str, mut net: Sequential, dims: &[usize]) -> Result<()> {
    eprintln!("checking {name} with {dims:?}");
    net.to_dtype(DType::F32)?;
    net.eval();
    let model = gpu.accelerate(&net)?;
    assert!(model.cpu_layers().is_empty(), "{name}");
    let input = Tensor::from_f32_values(
        (0..dims.iter().product())
            .map(|i| ((i * 113 + 3) % 433) as f32 / 137. - 1.)
            .collect(),
        dims.to_vec(),
    )?;
    input.set_requires_grad(true)?;
    let expected = net.forward(&input)?;
    compare_vjp(gpu, &model, name, input, expected, net.parameters())
}

fn compare_vjp(
    gpu: &Gpu,
    model: &Accelerated<'_>,
    name: &str,
    input: Tensor,
    expected: Tensor,
    params: Vec<Tensor>,
) -> Result<()> {
    let mut wrt = vec![input.clone()];
    wrt.extend(params);
    assert_eq!(
        model.parameter_ids(),
        wrt[1..].iter().map(Tensor::id).collect::<Vec<_>>(),
        "{name}"
    );
    let seed = Tensor::full(&expected.shape(), 0.01, DType::F32)?;
    let gradients = expected.gradients(&wrt, Some(&seed), false)?;
    let (x, seed) = (gpu.upload(&input)?, gpu.upload(&seed)?);
    let before = gpu.transfer_stats();
    let actual = model.vjp(&[&x], &[&seed])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
        (0, 0, 0)
    );
    check(name, &expected, &actual.outputs[0].to_cpu()?);
    assert_eq!(gradients.len(), 1 + actual.parameters.len());
    for (i, (a, b)) in gradients
        .iter()
        .zip(actual.inputs.iter().chain(&actual.parameters))
        .enumerate()
    {
        check(
            &format!("{name} gradient {i}"),
            a,
            &b.as_ref().unwrap().to_cpu()?,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spike_dhs_fixed_classifier_uses_selected_paths_and_slopes() -> Result<()> {
    let gpu = Gpu::new()?;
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
    assert!(net.fixed_classifier().is_err());
    net.dgs_finish_stage(&vec![DgsDirection::Larger; net.dgs_slopes().len()])?;
    net.eval();
    let fixed = net.fixed_classifier()?;
    let graph = fixed.graph()?;
    let model = gpu.accelerate_graph(&graph)?;
    assert!(model.cpu_layers().is_empty());
    assert!(graph.parameters().len() < net.parameters().len());
    let x = Tensor::from_f32_values(
        (0..2048).map(|i| (i % 79) as f32 / 21. - 1.).collect(),
        vec![1, 2, 32, 32],
    )?;
    x.set_requires_grad(true)?;
    let expected = net.forward(&x)?;
    check("fixed CPU", &expected, &graph.forward(&x)?);
    compare_vjp(
        &gpu,
        &model,
        "fixed SpikeDHS",
        x,
        expected,
        graph.parameters(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn ottt_vgg_folds_only_evaluation_sequences() -> Result<()> {
    let gpu = Gpu::new()?;
    for standardized in [true, false] {
        let mut config = OtttVggConfig::new(OtttVggLayout::Small, 3);
        config.width = 2;
        config.dropout = 0.2;
        config.weight_standardization = standardized;
        config.neuron.threshold = 0.11;
        let mut net = config.build(&mut Rng::new(42))?;
        net.to_dtype(DType::F32)?;
        assert!(net.forward_graph()?.is_none());
        net.eval();
        let x = Tensor::from_f32_values(
            (0..576).map(|i| (i % 29) as f32 / 16. - 0.5).collect(),
            vec![1, 3, 3, 8, 8],
        )?;
        let expected = net.forward(&x)?;
        let model = gpu.accelerate(&net)?;
        assert!(model.cpu_layers().is_empty());
        let x = gpu.upload(&x)?;
        let before = gpu.transfer_stats();
        let y = model.forward(&x)?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
            (0, 0, 0)
        );
        check("OTTT VGG", &expected, &y.to_cpu()?);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn voting_vgg_and_feedforward_snas() -> Result<()> {
    let gpu = Gpu::new()?;
    let rng = &mut Rng::new(16);
    let mut voting = VotingNetConfig::new(Benchmark::Mnist, 2);
    voting.hidden = 8;
    voting.votes = 2;
    voting.cell.config.threshold = 0.15;
    compare(&gpu, "VotingNet", voting.build(rng)?, &[1, 2, 1, 28, 28])?;
    let mut vgg = VggConfig::new(VggDepth::V11, 3);
    vgg.in_channels = 1;
    vgg.width = 1;
    vgg.hidden = 8;
    vgg.pooled_side = 1;
    vgg.batch_norm = true;
    vgg.readout = Readout::Sequence;
    compare(&gpu, "VGG11", vgg.build(rng)?, &[1, 2, 1, 32, 32])?;
    let cell = SnasCellConfig::new([[0, 1, 2, 3], [0, 0, 4, 0], [0, 0, 0, 1], [0; 4]], false);
    let mut snas = SnasNetConfig::cifar10(cell);
    snas.width = 2;
    snas.input_size = 8;
    snas.steps = 2;
    snas.hidden = 8;
    compare(&gpu, "SNAS", snas.build(rng)?, &[1, 3, 8, 8])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spiking_residual_paths() -> Result<()> {
    let gpu = Gpu::new()?;
    let rng = &mut Rng::new(99);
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
            config.build(rng)?,
            &[1, 2, 3, 8, 8],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn membrane_max_and_attention_networks() -> Result<()> {
    let gpu = Gpu::new()?;
    let rng = &mut Rng::new(176);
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
            config.build(rng)?,
            &[1, 3, 8, 8],
        )?;
    }
    let config = MasnnConfig {
        steps: 2,
        classes: 3,
        stages: vec![(4, 2)],
        hidden: 6,
        time_reduction: 2,
        channel_reduction: 2,
        input_size: [8, 6],
        ..Default::default()
    };
    compare(&gpu, "MA-SNN", config.build(rng)?, &[1, 2, 2, 8, 6])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spike_driven_qk_and_max_transformers() -> Result<()> {
    let gpu = Gpu::new()?;
    let rng = &mut Rng::new(28);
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
        spikformer.build(rng)?,
        &[1, 2, 3, 8, 12],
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
        driven.build(rng)?,
        &[1, 3, 8, 12],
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
            qk.build(rng)?,
            &[1, 2, 3, 16, 16],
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
            max.build(rng)?,
            &[1, 3, 16, 16],
        )?;
    }
    Ok(())
}
