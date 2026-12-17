use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        ConfiguredConv, ConfiguredConvOptions, ConvPadding, ConvPaddingMode, ForwardGraph, Linear,
        Module, Relu, Sequential,
    },
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Gpu, Target, TransferStats};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 47 + 12) % 127) as f32 / 61. - 1.)
            .collect(),
        shape.to_vec(),
    )
}
fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.data().into_iter().zip(expected.data()) {
        assert!((a - b).abs() < 4e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}
fn train<const D: usize>(
    gpu: &Gpu,
    spatial: [usize; D],
    kernel: [usize; D],
    options: ConfiguredConvOptions<D>,
    bias: bool,
) -> Result<()> {
    let mut rng = Rng::new(260);
    let mut shape = vec![3, 4];
    shape.extend(spatial);
    let x = data(&shape)?;
    let conv = ConfiguredConv::new(4, 6, kernel, options, bias, &mut rng)?;
    conv.to_dtype(DType::F32)?;
    let sample = x.reshape(&[3, x.numel() / 3])?;
    let single = x.select(0, 0)?;
    let layer = gpu.accelerate(&conv)?;
    close(&layer.predict(&single)?, &conv.forward(&single)?);
    let out = conv.forward(&x)?;
    close(&layer.predict(&x)?, &out);
    let size = sample.shape()[1];
    let n = out.numel() / 3;
    let pre = Linear::new(size, size, true, &mut rng)?;
    let head = Linear::new(n, 3, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let h = g.apply(g.input(), &pre)?;
    let h = g.reshape(h, &shape.iter().map(|&i| i as isize).collect::<Vec<_>>())?;
    let h = g.apply(h, &conv)?;
    let h = g.apply(h, &Relu)?;
    let h = g.reshape(h, &[-1, n as isize])?;
    g.apply(h, &head)?;
    g.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate_graph(&g)?;
    assert!(net.cpu_layers().is_empty() && net.supports_training());
    assert_eq!(net.fusion_report().affine_relu, 1);
    let mut cpu = Sgd::new(g.parameters(), 0.01)?;
    let gx = gpu.upload(&sample)?;
    let labels = [1, 2, 0];
    let gt = gpu.class_labels(&labels)?;
    for _ in 0..2 {
        cpu.zero_grad();
        let expected = loss::cross_entropy(&g.forward(&sample)?, &labels)?;
        expected.backward()?;
        cpu.step()?;
        let start = gpu.transfer_stats();
        let actual = net.step(&gx, Target::Resident(&gt), 0.01)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        close(&actual.to_cpu()?, &expected);
    }
    let expected = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    net.sync_to_cpu()?;
    for (a, b) in g.parameters().iter().zip(expected) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn configured_one_to_three_axes_and_padding_modes() -> Result<()> {
    use ConvPaddingMode::*;
    let gpu = Gpu::new()?;
    for padding_mode in [Zeros, Reflect, Replicate, Circular] {
        train(
            &gpu,
            [7],
            [4],
            ConfiguredConvOptions {
                padding_mode,
                padding: ConvPadding::Same,
                groups: 2,
                ..Default::default()
            },
            true,
        )?;
        train(
            &gpu,
            [4, 5],
            [2, 2],
            ConfiguredConvOptions {
                padding_mode,
                padding: ConvPadding::Explicit([[0, 2], [1, 0]]),
                groups: 2,
                stride: [2, 1],
                dilation: [1, 2],
            },
            false,
        )?;
        train(
            &gpu,
            [3, 3, 4],
            [2, 1, 2],
            ConfiguredConvOptions {
                padding_mode,
                padding: ConvPadding::Explicit([[1, 0], [0, 1], [0, 2]]),
                ..Default::default()
            },
            true,
        )?;
    }
    train(
        &gpu,
        [6, 5],
        [3, 3],
        ConfiguredConvOptions {
            padding: ConvPadding::Symmetric([1, 2]),
            ..Default::default()
        },
        true,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn configured_chain_respects_shape_and_one_wrap_limit() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(15);
    let conv = ConfiguredConv::new(
        2,
        3,
        [3],
        ConfiguredConvOptions {
            padding_mode: ConvPaddingMode::Circular,
            padding: ConvPadding::Explicit([[3, 1]]),
            ..Default::default()
        },
        true,
        &mut rng,
    )?;
    let chain = Sequential::new().add(conv).add(Relu);
    chain.to_dtype(DType::F32)?;
    let net = gpu.accelerate(&chain)?;
    assert_eq!(net.fusion_report().affine_relu, 1);
    for shape in [&[1, 2, 2][..], &[2, 5, 3], &[3]] {
        assert!(net.predict(&data(shape)?).is_err());
    }
    let x = data(&[2, 2, 3])?;
    close(&net.predict(&x)?, &chain.forward(&x)?);
    Ok(())
}
