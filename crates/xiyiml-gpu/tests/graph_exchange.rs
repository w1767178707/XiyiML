use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, GraphArchive, Linear, Module},
    random::Rng,
};
use xiyiml_gpu::Gpu;

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn loaded_cnn_uses_frozen_statistics_for_each_batch_size() -> Result<()> {
    let path =
        std::env::temp_dir().join(format!("xiyi-gpu-cnn-{}.safetensors", std::process::id()));
    let conv = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: 2,
            out_channels: 3,
            padding: [1, 1],
            ..Default::default()
        },
        &mut Rng::new(54),
    )?;
    let mut bn = nn::BatchNorm2d::new(3, 0.002, 0.1)?;
    bn.running_mean.assign(&[0.2, -0.3, 0.5])?;
    bn.running_var.assign(&[0.5, 0.8, 1.1])?;
    bn.eval();
    let max = nn::MaxPool2d::new([2, 2], [2, 2], [0, 0])?;
    let avg = nn::AvgPool2d::new([3, 3], [1, 1], [1, 1])?;
    let graph = ForwardGraph::build(|g, x| {
        let x = g.apply(x, &conv)?;
        let x = g.apply(x, &bn)?;
        let x = g.relu(x)?;
        let x = g.apply(x, &max)?;
        let x = g.apply(x, &avg)?;
        g.flatten_range(x, 1, -1)
    })?;
    graph.to_dtype(DType::F32)?;
    graph.save_exchange(&path)?;
    let archive = GraphArchive::load(&path)?;
    std::fs::remove_file(path)?;
    let gpu = Gpu::new()?;
    let device = gpu.accelerate(&archive)?;
    assert!(device.cpu_layers().is_empty());
    for batch in [1, 3, 1] {
        let x = Tensor::from_f32_values(
            (0..batch * 128)
                .map(|i| (i % 17) as f32 / 8. - 1.)
                .collect(),
            vec![batch, 2, 8, 8],
        )?;
        let expected = xiyiml::no_grad(|| graph.forward(&x))?;
        let x = gpu.upload(&x)?;
        let before = gpu.transfer_stats();
        let y = device.forward(&x)?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                traffic.uploaded_bytes,
                traffic.downloaded_bytes,
                traffic.waits
            ),
            (0, 0, 0)
        );
        assert_eq!(expected.shape(), y.shape());
        for (x, y) in expected.data().iter().zip(y.to_cpu()?.data()) {
            assert!((x - y).abs() < 1e-5 * (1. + x.abs()));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn loaded_dag_uses_one_device_copy_of_shared_weights() -> Result<()> {
    let gpu = Gpu::new()?;
    let path =
        std::env::temp_dir().join(format!("xiyi-gpu-graph-{}.safetensors", std::process::id()));
    let layer = Linear::new(3, 4, true, &mut Rng::new(78))?;
    layer.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply_named(x[0], "projection", &layer)?;
        let b = g.apply(x[1], &layer)?;
        let y = g.add(a, b)?;
        let active = g.relu(y)?;
        let transposed = g.transpose(active, 0, 1)?;
        let scores = g.matmul(active, transposed)?;
        Ok(vec![g.softmax(scores, 1)?, g.reshape(active, &[-1, 2, 2])?])
    })?;
    graph.save_exchange(&path)?;
    let archive = GraphArchive::load(&path)?;
    std::fs::remove_file(path)?;
    let device = gpu.accelerate(&archive)?;
    assert!(device.cpu_layers().is_empty());
    assert_eq!(device.parameter_ids().len(), 2);
    for b in [1, 3, 7] {
        let x =
            Tensor::from_f32_values((0..b * 3).map(|i| i as f32 / 4. - 1.).collect(), vec![b, 3])?;
        let y = x.scale(0.5)?;
        let expected = graph.forward_multi(&[&x, &y])?;
        let (x, y) = (gpu.upload(&x)?, gpu.upload(&y)?);
        let before = gpu.transfer_stats();
        let actual = device.forward_multi(&[&x, &y])?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(
            (
                traffic.uploaded_bytes,
                traffic.downloaded_bytes,
                traffic.waits
            ),
            (0, 0, 0)
        );
        assert_eq!(actual.len(), 2);
        for (a, b) in expected.iter().zip(&actual) {
            assert_eq!(a.shape(), b.shape());
            for (x, y) in a.data().iter().zip(b.to_cpu()?.data()) {
                assert!((x - y).abs() < 1e-5 * (1. + x.abs()));
            }
        }
    }
    Ok(())
}
