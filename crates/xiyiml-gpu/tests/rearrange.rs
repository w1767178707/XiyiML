use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{
        ChannelShuffle, CircularPad, ConstantPad, Flatten, ForwardGraph, Linear, Module,
        PixelShuffle, PixelUnshuffle, ReflectionPad, ReplicationPad, Sequential, Unflatten,
        ZeroPad,
    },
    optim::{Optimizer, Sgd},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Gpu};

fn sample(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 53) % 103) as f32 / 69. - 0.6)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn padding_modules_keep_spatial_rank_and_crop_semantics() -> Result<()> {
    fn verify(gpu: &Gpu, layer: impl Module + 'static, x: &Tensor) -> Result<()> {
        let expected = layer.forward(x)?;
        let fast = gpu.accelerate(&layer)?;
        assert!(fast.cpu_layers().is_empty());
        let y = fast.predict(x)?;
        assert_eq!(y.shape(), expected.shape());
        assert_eq!(y.data(), expected.data());
        Ok(())
    }
    fn spatial<const N: usize>(gpu: &Gpu, padding: [isize; N]) -> Result<()> {
        for rank in [N / 2 + 1, N / 2 + 2] {
            let x = sample(&vec![3; rank])?;
            verify(gpu, ReflectionPad::new(padding), &x)?;
            verify(gpu, ReplicationPad::new(padding), &x)?;
            verify(gpu, CircularPad::new(padding), &x)?;
            verify(gpu, ZeroPad::new(padding), &x)?;
            verify(gpu, ConstantPad::new(padding, -0.75), &x)?;
        }
        for rank in [N / 2, N / 2 + 3] {
            let x = sample(&vec![3; rank])?;
            let layer = ReflectionPad::new(padding);
            assert!(layer.forward(&x).is_err());
            assert!(gpu.accelerate(&layer)?.predict(&x).is_err());
        }
        Ok(())
    }
    let gpu = Gpu::new()?;
    spatial(&gpu, [1, -1])?;
    spatial(&gpu, [-1, 1, 2, 0])?;
    spatial(&gpu, [1, -1, 1, 0, 0, 1])?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn rearrange_shapes_and_inverses() -> Result<()> {
    let gpu = Gpu::new()?;
    for (shape, r) in [
        (vec![8, 3, 5], 2),
        (vec![2, 27, 1, 5], 3),
        (vec![1, 2, 1, 2, 1, 1, 12, 3, 2], 2),
    ] {
        let x = sample(&shape)?;
        let expected = PixelShuffle::new(r)?.forward(&x)?;
        let a = gpu.upload(&x)?;
        let start = gpu.transfer_stats();
        let b = a.pixel_shuffle(r)?;
        let c = b.pixel_unshuffle(r)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(
            (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
            (0, 0, 0)
        );
        assert_eq!(b.shape(), expected.shape());
        assert_eq!(b.to_cpu()?.data(), expected.data());
        assert_eq!(c.shape(), shape);
        assert_eq!(c.to_cpu()?.data(), x.data());
    }

    let x = sample(&[2, 12, 5])?;
    let a = gpu.upload(&x)?;
    let start = gpu.transfer_stats();
    assert_eq!(a.unflatten(-2, &[3, -1])?.shape(), [2, 3, 4, 5]);
    assert_eq!(a.channel_shuffle(1)?.shape(), x.shape());
    assert_eq!(a.pixel_shuffle(1)?.shape(), x.shape());
    assert_eq!(gpu.transfer_stats(), start);
    let b = a.channel_shuffle(3)?;
    assert_eq!(
        b.to_cpu()?.data(),
        ChannelShuffle::new(3)?.forward(&x)?.data()
    );
    assert_eq!(b.channel_shuffle(4)?.to_cpu()?.data(), x.data());
    assert!(a.pixel_shuffle(2).is_err());
    assert!(a.pixel_shuffle(usize::MAX).is_err());
    assert!(a.pixel_unshuffle(2).is_err());
    assert!(a.pixel_unshuffle(0).is_err());
    assert!(a.channel_shuffle(5).is_err());
    assert!(a.channel_shuffle(0).is_err());
    assert!(a.unflatten(-4, &[2]).is_err());
    assert!(a.unflatten(1, &[5, -1]).is_err());
    assert!(a.unflatten(1, &[-1, -1]).is_err());
    assert!(a.unflatten(1, &[]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn rearrange_graph_backward_and_sequential() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(78);
    let projection = Linear::new(5, 96, true, &mut rng)?;
    let up = PixelShuffle::new(2)?;
    let swap = ChannelShuffle::new(2)?;
    let border = ReplicationPad::new([1, -1, -1, 1]);
    let zero = ZeroPad::new([0, 0, 1, -1]);
    let down = PixelUnshuffle::new(2)?;
    let split = Unflatten::new(-1, vec![-1, 2, 2])?;
    let flatten = Flatten::default();
    let head = Linear::new(96, 3, true, &mut rng)?;
    let x = sample(&[4, 5])?;
    let labels = [2, 0, 1, 0];
    let expected = {
        let mut g = ForwardGraph::new();
        let v = g.apply_named(g.input(), "projection", &projection)?;
        let v = g.apply(v, &split)?;
        let v = g.apply(v, &up)?;
        let v = g.apply(v, &swap)?;
        let v = g.apply(v, &border)?;
        let v = g.apply(v, &zero)?;
        let v = g.apply(v, &down)?;
        let v = g.apply(v, &flatten)?;
        g.apply_named(v, "head", &head)?;
        g.to_dtype(DType::F32)?;
        let mut fast = gpu.accelerate_graph(&g)?;
        assert!(fast.supports_training());
        let mut opt = Sgd::new(g.parameters(), 0.02)?;
        for _ in 0..2 {
            opt.zero_grad();
            let loss = loss::cross_entropy(&g.forward(&x)?, &labels)?;
            loss.backward()?;
            opt.step()?;
            let actual = fast.train_batch(&x, &labels, 0.02)?;
            assert!((actual - loss.item()?).abs() < 2e-5);
        }
        let expected: Vec<_> = g.parameters().iter().map(Tensor::data).collect();
        fast.sync_to_cpu()?;
        for (w, values) in g.parameters().iter().zip(expected) {
            for (a, b) in w.data().iter().zip(values) {
                assert!((a - b).abs() < 2e-5);
            }
        }
        fast.predict(&x)?
    };
    let net = Sequential::new()
        .add(projection)
        .add(split)
        .add(up)
        .add(swap)
        .add(border)
        .add(zero)
        .add(down)
        .add(flatten)
        .add(head);
    let mut fast = net.accelerate(&gpu)?;
    assert_eq!(fast.predict(&x)?.data(), expected.data());
    assert!(fast.train_batch(&x, &labels, 0.02)?.is_finite());
    Ok(())
}
