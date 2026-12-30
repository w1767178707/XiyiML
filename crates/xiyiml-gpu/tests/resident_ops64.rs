use xiyiml::{Result, Tensor};
use xiyiml_gpu::{Gpu, GpuTensor64};

fn upload(gpu: &Gpu, data: Vec<f64>, shape: &[usize]) -> Result<GpuTensor64> {
    gpu.upload_f64(&Tensor::new(data, shape)?)
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn many_requests_share_one_transfer_and_reduce_each_batch_separately() -> Result<()> {
    use xiyiml::nn::ForwardGraph;
    use xiyiml_gpu::Device;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let graph = ForwardGraph::build(|g, x| g.sum_dim(x, 0, false))?;
    let model = Device::Gpu(&gpu).bind_graph_f64(&graph)?;
    let a = Tensor::new(vec![1., 2., 3., 4.], [2, 2])?;
    let b = a.transpose(0, 1)?;
    let mut stream = model.bind_inference(&a)?;
    let before = gpu.transfer_stats();
    let y = stream.predict_many(&[a.clone(), a.scale(-1.)?, b.clone()])?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!((stats.submissions, stats.waits), (1, 1));
    assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (96, 48));
    assert_eq!(y.shape(), [3, 2]);
    assert_eq!(y.data(), [4., 6., -4., -6., 3., 7.]);
    assert!(stream.predict_many(&[a.clone(), a.unsqueeze(0)?]).is_err());
    assert_eq!(stream.predict()?.data(), [3., 7.]);
    stream.write_input(&a)?;
    assert_eq!(stream.predict()?.data(), [4., 6.]);
    stream.write_input(&b)?;
    assert_eq!(stream.predict()?.data(), [3., 7.]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn resident_and_host_plans_track_new_weights_and_preserve_old_views() -> Result<()> {
    use xiyiml::{
        DType,
        nn::{Linear, Module},
        random::Rng,
    };
    use xiyiml_gpu::Device;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let layer = Linear::new(2, 1, false, &mut Rng::new(15))?;
    layer.to_dtype(DType::F64)?;
    layer.weight.assign(&[1., 2.])?;
    let mut model = Device::Gpu(&gpu).bind_f64(&layer)?;
    let x = Tensor::new(vec![1., 2.], [1, 2])?;
    let mut input = gpu.upload_f64(&x)?;
    let first = model.forward_resident_f64(&[&input])?[0].reshape(&[1])?;
    assert_eq!(model.predict(&x)?.data(), [5.]);
    input.copy_(&upload(&gpu, vec![1., 4.], &[1, 2])?)?;
    let saved = model.forward_resident_f64(&[&input])?[0].to_cpu_async()?;
    assert_eq!(first.to_cpu()?.data(), [5.]);
    input.copy_(&gpu.upload_f64(&x)?)?;
    let before = gpu.transfer_stats();
    for _ in 0..3 {
        drop(model.forward_resident_f64(&[&input])?);
    }
    let delta = gpu.transfer_stats().since(before);
    assert_eq!((delta.downloaded_bytes, delta.waits), (0, 0));
    assert_eq!(saved.wait()?.data(), [9.]);
    let t = Tensor::new(vec![1.], [1, 1])?;
    assert_eq!(model.train_mse_batch(&x, &t, 0.0625)?, 16.);
    assert_eq!(model.predict(&x)?.data(), [2.5]);
    for shape in [vec![1, 2], vec![1, 1, 2], vec![1, 2]] {
        let y = model.forward_resident_f64(&[&input.reshape(&shape)?])?;
        assert_eq!(y[0].shape(), vec![1; shape.len()]);
        assert_eq!(y[0].to_cpu()?.data(), [2.5]);
    }
    assert_eq!(first.to_cpu()?.data(), [5.]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn short_reductions_keep_the_pairing_and_axis_across_replay() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for width in 2..=9 {
        let values = [1e19, 2., -1e19, 3., 5., 8., 13., 21., 34.];
        let mut lanes = [0.; 16];
        lanes[..width].copy_from_slice(&values[..width]);
        for stride in [8, 4, 2, 1] {
            for i in 0..stride {
                lanes[i] += lanes[i + stride];
            }
        }
        let data = (0..2 * width * 67)
            .map(|i| values[(i / 67) % width])
            .collect();
        let x = upload(&gpu, data, &[2, width, 67])?;
        let sum = x.sum_dim(1, false)?;
        assert_eq!(sum.shape(), &[2, 67]);
        assert_eq!(sum.to_cpu()?.data(), vec![lanes[0]; 134]);
        let kept = x.sum_dim(1, true)?;
        assert_eq!(kept.shape(), &[2, 1, 67]);
        assert_eq!(kept.to_cpu()?.data(), vec![lanes[0]; 134]);
        let mean = x.mean_dim(-2, false)?;
        assert_eq!(
            mean.to_cpu()?.data(),
            vec![lanes[0] * (1. / width as f64); 134]
        );
        let mut replay = gpu.bind_replay(|| x.sum_dim(1, false))?;
        assert_eq!(replay.run()?.to_cpu()?.data(), vec![lanes[0]; 134]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute with shader_float64"]
fn cached_products_and_broadcasts_preserve_views_and_live_inputs() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut x = upload(&gpu, vec![1., 2., 3., 4.], &[2, 2])?;
    let w = upload(&gpu, vec![5., 6., 7., 8.], &[2, 2])?;
    let bias = upload(&gpu, vec![1., 2.], &[2])?;
    let retained = x.matmul(&w)?.reshape(&[4])?;
    let read = x.add(&bias)?.to_cpu_async()?;
    for i in 1..=4 {
        let value = i as f64;
        x.copy_(&upload(&gpu, vec![value; 4], &[2, 2])?)?;
        assert_eq!(
            x.matmul(&w)?.to_cpu()?.data(),
            [12. * value, 14. * value].repeat(2)
        );
        assert_eq!(
            x.matmul_transposed(&w)?.to_cpu()?.data(),
            [11. * value, 15. * value].repeat(2)
        );
        assert_eq!(
            x.add(&bias)?.to_cpu()?.data(),
            [value + 1., value + 2.].repeat(2)
        );
        assert_eq!(
            x.add(&bias.reshape(&[2, 1])?)?.to_cpu()?.data(),
            [value + 1., value + 1., value + 2., value + 2.]
        );
        let precise = 1. + f64::EPSILON;
        assert_eq!(x.scale(precise)?.to_cpu()?.data(), vec![value * precise; 4]);
        assert_eq!(x.scale(1.)?.to_cpu()?.data(), vec![value; 4]);
    }
    assert_eq!(retained.to_cpu()?.data(), [19., 22., 43., 50.]);
    assert_eq!(read.wait()?.data(), [2., 4., 4., 6.]);
    let a = upload(&gpu, vec![1.; 2 * 19 * 7], &[2, 19, 7])?;
    let b = upload(&gpu, vec![2.; 7 * 33], &[7, 33])?;
    let c = a.matmul(&b)?;
    assert_eq!(c.shape(), &[2, 19, 33]);
    assert_eq!(c.to_cpu()?.data(), vec![14.; 2 * 19 * 33]);
    Ok(())
}
