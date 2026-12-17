use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Module, Sequential},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::layer::{TemporalWiseAttention, WsConv2d, WsLinear},
};
use xiyiml_gpu::{Accelerate, Accelerated, Gpu, Target};

fn input(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 23 + 9) % 37) as f32 / 17. - 1.)
            .collect(),
        shape.to_vec(),
    )
}

fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (i, (a, b)) in x.data().into_iter().zip(y.data()).enumerate() {
        assert!(
            (a - b).abs() < 3e-5 * (1. + b.abs()),
            "index {i}: {a} vs {b}"
        );
    }
}

fn training(gpu: &Gpu, net: &dyn Module, mut device: Accelerated<'_>, x: &Tensor) -> Result<()> {
    assert!(device.cpu_layers().is_empty() && device.supports_training());
    let mut opt = Sgd::new(net.trainable_parameters()?, 0.02)?;
    let labels = [1, 0, 2, 1];
    let t = gpu.class_labels(&labels)?;
    let gx = gpu.upload(x)?;
    close(
        &no_grad(|| net.forward(x))?,
        &device.forward(&gx)?.to_cpu()?,
    );
    for _ in 0..3 {
        opt.zero_grad();
        let cost = loss::cross_entropy(&net.forward(x)?, &labels)?;
        cost.backward()?;
        opt.step()?;
        let before = gpu.transfer_stats();
        let actual = device.step(&gx, Target::Resident(&t), 0.02)?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                traffic.downloaded_bytes,
                traffic.uploaded_bytes,
                traffic.waits
            ),
            (0, 0, 0)
        );
        close(&cost, &actual.to_cpu()?);
    }
    close(&no_grad(|| net.forward(x))?, &device.predict(x)?);
    let expected = net
        .parameters()
        .iter()
        .map(Tensor::copy)
        .collect::<Vec<_>>();
    device.sync_to_cpu()?;
    for (a, b) in expected.iter().zip(net.parameters()) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn temporal_gate_and_standardized_shared_projection_train_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(143);
    let proj = WsLinear::new(5, 5, true, true, 1e-4, &mut rng)?;
    let gate = TemporalWiseAttention::new(6, 2, &mut rng)?;
    let head = WsLinear::new(5, 3, false, false, 1e-3, &mut rng)?;
    let mut net = ForwardGraph::new();
    let a = net.apply(net.input(), &proj)?;
    let y = net.apply(a, &gate)?;
    let b = net.apply(y, &proj)?;
    let pooled = net.mean_dim(b, 1, false)?;
    net.apply(pooled, &head)?;
    net.to_dtype(DType::F32)?;
    training(&gpu, &net, gpu.accelerate_graph(&net)?, &input(&[4, 6, 5])?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn standardized_grouped_conv_and_frozen_weight_train_on_device() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(510);
    for frozen in [true, false] {
        let spatial = WsConv2d::new(
            nn::Conv2dConfig {
                in_channels: 4,
                out_channels: 6,
                groups: 2,
                padding: [1, 1],
                bias: !frozen,
                ..Default::default()
            },
            true,
            0.013,
            &mut rng,
        )?;
        spatial.module.weight.set_requires_grad(!frozen)?;
        let net = Sequential::new()
            .add(nn::Conv2d::new(
                nn::Conv2dConfig {
                    in_channels: 2,
                    out_channels: 4,
                    padding: [1, 1],
                    ..Default::default()
                },
                &mut rng,
            )?)
            .add(spatial)
            .add(nn::AdaptiveAvgPool2d::new([1, 1])?)
            .add(nn::Flatten::default())
            .add(WsLinear::new(6, 3, false, true, 0.001, &mut rng)?);
        net.to_dtype(DType::F32)?;
        training(&gpu, &net, net.accelerate(&gpu)?, &input(&[4, 2, 7, 9])?)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn temporal_gate_checks_layout_and_spatial_sequence() -> Result<()> {
    let gpu = Gpu::new()?;
    let gate = TemporalWiseAttention::new(5, 2, &mut Rng::new(41))?;
    gate.to_dtype(DType::F32)?;
    let plan = gate.accelerate(&gpu)?;
    let seq = input(&[3, 5, 2, 3, 4])?;
    close(&plan.predict(&seq)?, &gate.forward(&seq)?);
    for dims in [&[2, 4, 5][..], &[3, 5, 2, 2], &[3, 5]] {
        assert!(plan.predict(&input(dims)?).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wide_standardization_handles_constant_rows_and_zero_gain() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = WsLinear::new(259, 3, false, true, 0.1, &mut Rng::new(111))?;
    layer.to_dtype(DType::F32)?;
    let mut weights = layer.module.weight.data();
    weights[..259].fill(0.125);
    layer
        .module
        .weight
        .assign_tensor(&Tensor::new_with_dtype(weights, [3, 259], DType::F32)?)?;
    layer
        .gain
        .as_ref()
        .unwrap()
        .assign_tensor(&Tensor::from_f32_values(vec![1., 0., -0.7], vec![3, 1])?)?;
    training(&gpu, &layer, layer.accelerate(&gpu)?, &input(&[4, 259])?)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tied_maxima_backpropagate_to_the_first_feature() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(64);
    let projection = nn::Linear::new(3, 4, false, &mut rng)?;
    let gate = TemporalWiseAttention::new(3, 1, &mut rng)?;
    let head = nn::Linear::new(4, 3, true, &mut rng)?;
    let mut net = ForwardGraph::new();
    let features = net.apply(net.input(), &projection)?;
    let gated = net.apply(features, &gate)?;
    let z = net.mean_dim(gated, 1, false)?;
    net.apply(z, &head)?;
    net.to_dtype(DType::F32)?;
    projection
        .weight
        .assign_tensor(&Tensor::from_f32_values(vec![0.25; 12], vec![4, 3])?)?;
    for w in gate.parameters() {
        w.assign_tensor(&Tensor::from_f32_values(vec![0.3; w.numel()], w.shape())?)?;
    }
    let x = Tensor::from_f32_values(vec![0.75; 4 * 3 * 3], vec![4, 3, 3])?;
    training(&gpu, &net, gpu.accelerate_graph(&net)?, &x)
}
