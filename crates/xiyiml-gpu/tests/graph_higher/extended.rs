use super::*;
use xiyiml::nn;
use xiyiml_gpu::{GpuOperator, GpuRegistry};

fn data(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + offset) % 211) as f32 / 105. - 1.)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn batch_and_channel_normalization_match_second_reverse() -> Result<()> {
    let gpu = Gpu::new()?;
    for training in [true, false] {
        let mut bn = nn::BatchNorm2d::with_momentum(4, 1e-4, None)?;
        bn.set_training(training);
        bn.weight.assign(&[1.1, 0.3, -0.6, 0.])?;
        bn.bias.assign(&[-0.3, -0.6, 0., 0.4])?;
        bn.running_mean.assign(&[0.6, 0., -0.3, 0.5])?;
        bn.running_var.assign(&[0.2, 1.1, 1.5, 0.8])?;
        let graph = ForwardGraph::build(|g, x| {
            let h = g.apply(x, &bn)?;
            g.tanh(h)
        })?;
        graph.to_dtype(DType::F32)?;
        compare(
            &gpu,
            &graph,
            &[data(&[2, 4, 2, 3], 5)?],
            &bn.parameters(),
            true,
            3e-5,
        )?;

        let mut layer = nn::InstanceNorm1d::new(4, 1e-4)?
            .affine(true)
            .track_running_stats(true);
        layer.set_training(training);
        let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
        graph.to_dtype(DType::F32)?;
        compare(
            &gpu,
            &graph,
            &[data(&[4, 6], 11)?],
            &layer.parameters(),
            true,
            3e-5,
        )?;
    }
    for track in [false, true] {
        let mut layer = nn::BatchNorm3d::new(2, 1e-4, 0.2)?
            .affine(false)
            .track_running_stats(track);
        layer.eval();
        let graph = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
        graph.to_dtype(DType::F32)?;
        compare(
            &gpu,
            &graph,
            &[data(&[3, 2, 4, 5, 3], 17)?],
            &[],
            true,
            3e-5,
        )?;
    }
    for affine in [true, false] {
        let norm = nn::GroupNorm::new(2, 4, 1e-4)?.affine(affine);
        let graph = ForwardGraph::build(|g, x| g.apply(x, &norm))?;
        graph.to_dtype(DType::F32)?;
        compare(
            &gpu,
            &graph,
            &[data(&[3, 4, 5], 6)?],
            &norm.parameters(),
            true,
            3e-5,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn failed_batch_hvp_leaves_buffers_intact_success_commits_once() -> Result<()> {
    let gpu = Gpu::new()?;
    let bn = nn::BatchNorm1d::new(3, 1e-4, 0.3)?.affine(false);
    bn.to_dtype(DType::F32)?;
    let net = gpu.accelerate(&bn)?;
    let x = gpu.upload(&data(&[4, 3], 6)?)?;
    let wrong = gpu.upload(&data(&[3], 7)?)?;
    let direction = GraphDirection {
        inputs: &[Some(&x)],
        parameters: &[],
    };
    assert!(
        net.hessian_vector_product(&[&x], &direction, &[&wrong])
            .is_err()
    );
    net.sync_to_cpu()?;
    assert_eq!(bn.num_batches_tracked.data_i64()?, vec![0]);
    assert_eq!(bn.running_mean.data(), vec![0.; 3]);
    net.hessian_vector_product(&[&x], &direction, &[&x])?;
    net.sync_to_cpu()?;
    assert_eq!(bn.num_batches_tracked.data_i64()?, vec![1]);
    assert_ne!(bn.running_mean.data(), vec![0.; 3]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn attention_handles_broadcast_gqa_causal_offsets_and_fully_masked_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    let options = nn::AttentionOptions {
        causal: true,
        causal_offset: -1,
        scale: Some(0.67),
        enable_gqa: true,
    };
    let mask = data(&[2, 1, 5, 3], 13)?;
    let graph = ForwardGraph::build_multi(3, |g, x| {
        let y = g.scaled_dot_product_attention_masked(x[0], x[1], x[2], &mask, options)?;
        Ok(vec![y])
    })?;
    let inputs = [
        data(&[1, 4, 5, 3], 2)?,
        data(&[2, 2, 3, 3], 7)?,
        data(&[2, 3, 4], 11)?,
    ];
    compare(&gpu, &graph, &inputs, &[], false, 4e-5)?;
    let dropout = nn::Dropout::new(0.3, 732)?;
    let graph = ForwardGraph::build_multi(3, |g, x| {
        let y = g.scaled_dot_product_attention_with_dropout(
            x[0],
            x[1],
            x[2],
            Some(&mask),
            options,
            &dropout,
        )?;
        Ok(vec![y])
    })?;
    compare(&gpu, &graph, &inputs, &[], true, 4e-5)?;
    // Direct grouped heads and a row longer than the cached normalization
    // path. A negative offset makes the first 32 queries fully masked.
    let grouped = ForwardGraph::build_multi(3, |g, x| {
        let options = nn::AttentionOptions {
            causal_offset: -32,
            ..options
        };
        let z = g.scaled_dot_product_attention(x[0], x[1], x[2], options)?;
        Ok(vec![z])
    })?;
    compare(
        &gpu,
        &grouped,
        &[
            data(&[2, 48, 3], 3)?,
            data(&[1, 1025, 3], 9)?,
            data(&[1, 1025, 2], 13)?,
        ],
        &[],
        false,
        5e-5,
    )?;
    let dense = ForwardGraph::build_multi(3, |g, x| {
        let y = g.scaled_dot_product_attention(x[0], x[1], x[2], Default::default())?;
        Ok(vec![y])
    })?;
    compare(
        &gpu,
        &dense,
        &[data(&[3, 2], 3)?, data(&[5, 2], 7)?, data(&[5, 4], 9)?],
        &[],
        true,
        2e-5,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn packed_self_attention_includes_all_three_shared_input_terms() -> Result<()> {
    let gpu = Gpu::new()?;
    let mask = Tensor::from_bool((0..49).map(|i| i >= 7 && i % 4 != 1).collect(), [7, 7])?;
    let graph = ForwardGraph::build(|g, x| {
        let q = g.split_heads(x, 2)?;
        let k = g.split_heads(x, 2)?;
        let v = g.split_heads(x, 2)?;
        let z = g.scaled_dot_product_attention_masked(q, k, v, &mask, Default::default())?;
        g.merge_heads(z)
    })?;
    assert_eq!(
        gpu.accelerate_graph(&graph)?
            .fusion_report()
            .packed_attention,
        1
    );
    compare(&gpu, &graph, &[data(&[2, 7, 8], 21)?], &[], true, 2e-5)
}

#[derive(Debug)]
struct Gain(Tensor);

impl Module for Gain {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.0.clone()]
    }
}

#[derive(Debug)]
struct Product;

impl GpuOperator for Product {
    fn forward(&self, x: &GpuTensor, p: &[GpuTensor]) -> Result<GpuTensor> {
        x.mul(&p[0])
    }
    fn backward(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        g: &GpuTensor,
        p: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Ok((g.mul(&p[0])?, vec![x.mul(g)?]))
    }
    fn jvp(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        p: &[GpuTensor],
        dx: &GpuTensor,
        dp: &[GpuTensor],
    ) -> Result<GpuTensor> {
        dx.mul(&p[0])?.add(&x.mul(&dp[0])?)
    }
    fn hessian_vector_product(
        &self,
        _: &GpuTensor,
        _: &GpuTensor,
        g: &GpuTensor,
        _: &[GpuTensor],
        dx: &GpuTensor,
        dp: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Ok((g.mul(&dp[0])?, vec![dx.mul(g)?]))
    }
}

#[derive(Debug)]
struct FirstOrder;

impl GpuOperator for FirstOrder {
    fn forward(&self, x: &GpuTensor, p: &[GpuTensor]) -> Result<GpuTensor> {
        Product.forward(x, p)
    }
    fn backward(
        &self,
        x: &GpuTensor,
        y: &GpuTensor,
        g: &GpuTensor,
        p: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Product.backward(x, y, g, p)
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn registered_operator_includes_upstream_curvature_and_both_mixed_terms() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Gain(Tensor::from_f32_values(vec![2., 3.], vec![2])?);
    layer.0.set_requires_grad(true)?;
    let mut registry = GpuRegistry::default();
    registry.register(|_: &Gain| Ok(Product))?;
    let net = gpu.accelerate_with(&layer, &registry)?;
    let input = |x| Tensor::from_f32_values(x, vec![2]);
    let x = gpu.upload(&input(vec![1., 2.])?)?;
    let dx = gpu.upload(&input(vec![2., 1.])?)?;
    let dw = gpu.upload(&input(vec![-1., 2.])?)?;
    let target = gpu.upload(&input(vec![0., 1.])?)?;
    let dir = GraphDirection {
        inputs: &[Some(&dx)],
        parameters: &[Some(&dw)],
    };
    let result = net.mse_hessian_vector_product(&[&x], &dir, &target)?;
    // y=[2,6], g=y-target=[2,5], dg=[3,7].
    close(
        result.inputs[0].as_ref().unwrap(),
        &input(vec![4., 31.])?,
        1e-6,
    )?;
    close(
        result.parameters[0].as_ref().unwrap(),
        &input(vec![7., 19.])?,
        1e-6,
    )?;

    let mut registry = GpuRegistry::default();
    registry.register(|_: &Gain| Ok(FirstOrder))?;
    let first = gpu.accelerate_with(&layer, &registry)?;
    assert!(
        first
            .mse_hessian_vector_product(&[&x], &dir, &target)
            .unwrap_err()
            .to_string()
            .contains("jvp")
    );
    assert!(first.vjp(&[&x], &[&dx]).is_ok());
    Ok(())
}
