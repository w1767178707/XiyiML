use super::*;
use xiyiml::{nn, snn::layer::Dropout as TemporalDropout};

fn data(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 43 + 17) % 211) as f32 / 105. - 1.)
            .collect(),
        shape.to_vec(),
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grouped_and_transposed_convolutions_propagate_both_cross_terms() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(410);
    for dims in 1..=3 {
        for transposed in [false, true] {
            let mut c = nn::ConvNdConfig::new(4, 4, vec![2; dims]);
            c.groups = 2;
            c.stride[0] = 2;
            c.dilation[dims - 1] = 2;
            c.padding[0] = 1;
            c.transposed = transposed;
            c.bias = dims != 2;
            if transposed {
                c.output_padding[0] = 1;
            }
            let conv = nn::ConvNd::new(c, &mut rng)?;
            conv.to_dtype(DType::F32)?;
            let graph = ForwardGraph::build(|g, x| {
                let y = g.apply(x, &conv)?;
                g.tanh(y)
            })?;
            let x = data(&[2, 4, 4, 4, 4][..dims + 2])?;
            compare(&gpu, &graph, &[x], &conv.parameters(), true, 3e-5)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_padded_convolution_with_fused_relu_and_resampling() -> Result<()> {
    let gpu = Gpu::new()?;
    let conv = nn::ConfiguredConv::new(
        2,
        2,
        [2, 2],
        nn::ConfiguredConvOptions {
            padding_mode: nn::ConvPaddingMode::Reflect,
            padding: nn::ConvPadding::Explicit([[1, 0], [0, 1]]),
            ..Default::default()
        },
        true,
        &mut Rng::new(42),
    )?;
    conv.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build(|g, x| {
        let a = g.apply(x, &conv)?;
        let b = g.relu(a)?;
        let c = g.apply(b, &conv)?;
        let p = g.pad(c, &[0, 1, 1, 0], nn::PaddingMode::Constant(-0.3))?;
        let r = g.interpolate(p, &[3, 7], nn::InterpolationMode::Bilinear, false)?;
        g.cumsum(r, 2)
    })?;
    compare(
        &gpu,
        &graph,
        &[data(&[1, 2, 5, 5])?],
        &conv.parameters(),
        true,
        4e-5,
    )?;
    let chain = nn::Sequential::new().add(conv).add(nn::Relu);
    assert_eq!(gpu.accelerate(&chain)?.fusion_report().affine_relu, 1);
    let graph = ForwardGraph::build(|g, x| g.apply(x, &chain))?;
    compare(
        &gpu,
        &graph,
        &[data(&[1, 2, 5, 5])?],
        &chain.parameters(),
        true,
        2e-5,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn max_pool_winners_average_pool_and_prelu_match_second_reverse() -> Result<()> {
    let gpu = Gpu::new()?;
    let f = nn::Sequential::new()
        .add(nn::PRelu::new(2, 0.3)?)
        .add(nn::MaxPool2d::new([3, 3], [1, 2], [1, 1])?)
        .add(nn::AdaptiveAvgPool2d::new([4, 3])?)
        .add(nn::AvgPool2d::new([2, 2], [1, 1], [0, 0])?)
        .add(nn::AdaptiveMaxPool2d::new([2, 1])?);
    f.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build(|g, x| g.apply(x, &f))?;
    compare(
        &gpu,
        &graph,
        &[data(&[2, 2, 8, 7])?],
        &f.parameters(),
        true,
        2e-5,
    )?;
    for rank in [1, 3] {
        let mut config = nn::PoolConfig::new(vec![2; rank]);
        config.dilation[0] = 2;
        let pool = nn::PoolNd::max(config)?;
        let graph = ForwardGraph::build(|g, x| g.apply(x, &pool))?;
        compare(
            &gpu,
            &graph,
            &[data(&[1, 2, 5, 4, 4][..2 + rank])?],
            &[],
            true,
            2e-5,
        )?;
    }
    Ok(())
}

fn stochastic<M: Module + 'static>(
    gpu: &Gpu,
    layer: M,
    shape: &[usize],
    repeat: bool,
) -> Result<()> {
    let graph = ForwardGraph::build(|g, x| {
        let a = g.apply(x, &layer)?;
        let b = if repeat { g.apply(a, &layer)? } else { a };
        g.tanh(b)
    })?;
    let input = data(shape)?;
    let x = gpu.upload(&input)?;
    let dx = gpu.upload(&signal(&input, 9)?)?;
    let direction = GraphDirection {
        inputs: &[Some(&dx)],
        parameters: &[],
    };
    let model = gpu.accelerate_graph(&graph)?;
    let reference = gpu.accelerate_graph(&graph)?;
    let invalid = gpu.upload(&Tensor::full(&[1], 0., DType::F32)?)?;
    let before = layer.rng_states();
    // A wrong seed shape fails after sampling. The next call must still
    // see the same masks as a fresh model.
    assert!(
        model
            .hessian_vector_product(&[&x], &direction, &[&invalid])
            .is_err()
    );
    model.sync_to_cpu()?;
    assert_eq!(layer.rng_states(), before);
    let output = reference.forward(&x)?;
    let hv = model.mse_hessian_vector_product(&[&x], &direction, &output)?;
    close(&hv.outputs[0], &output.to_cpu()?, 0.)?;
    // The composed HVP advances the stream by exactly one forward pass.
    close(&model.forward(&x)?, &reference.forward(&x)?.to_cpu()?, 0.)?;
    compare(gpu, &graph, &[input], &[], true, 3e-5)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn dropout_variants_and_rrelu_reuse_one_draw_per_node() -> Result<()> {
    let gpu = Gpu::new()?;
    let shape = &[3, 4, 5, 7];
    stochastic(&gpu, nn::Dropout::new(0.3, 91)?, shape, true)?;
    stochastic(&gpu, nn::ChannelDropout::new(0.25, 83)?, shape, true)?;
    stochastic(&gpu, nn::AlphaDropout::new(0.43, 352)?, shape, true)?;
    stochastic(&gpu, nn::FeatureAlphaDropout::new(0.22, 92)?, shape, true)?;
    let mut temporal = TemporalDropout::channel(0.31, 401)?;
    temporal.set_step_mode(StepMode::TimeLast);
    stochastic(&gpu, temporal, shape, true)?;
    stochastic(&gpu, nn::RRelu::new(0.1, 0.5, 192)?, shape, true)?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fractional_pool_hvp_reuses_random_windows() -> Result<()> {
    use nn::FractionalPoolOutput::Size;
    let gpu = Gpu::new()?;
    stochastic(
        &gpu,
        nn::FractionalMaxPool2d::new([3, 3], Size([4, 5]), 99)?,
        &[2, 3, 8, 9],
        false,
    )?;
    stochastic(
        &gpu,
        nn::FractionalMaxPool3d::new([2, 3, 2], Size([1, 4, 3]), 73)?,
        &[2, 2, 4, 8, 7],
        false,
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn normalization_glu_and_softmin_hvp_include_parameter_cross_terms() -> Result<()> {
    let gpu = Gpu::new()?;
    for affine in [true, false] {
        let f = nn::Sequential::new()
            .add(nn::LayerNorm::with_shape(&[3, 6], 1e-4)?.affine(affine))
            .add(nn::Glu::default())
            .add(nn::RmsNorm::with_shape(&[3, 3], 0.001)?)
            .add(nn::Softmin::new(-2));
        f.to_dtype(DType::F32)?;
        let graph = ForwardGraph::build(|g, x| g.apply(x, &f))?;
        compare(
            &gpu,
            &graph,
            &[data(&[5, 3, 6])?],
            &f.parameters(),
            false,
            8e-5,
        )?;
    }
    let graph = ForwardGraph::build(|g, x| {
        let a = g.glu(x, 1)?;
        let b = g.softmin(a, 2)?;
        g.where_positive(a, a, b)
    })?;
    compare(&gpu, &graph, &[data(&[2, 4, 5])?], &[], true, 2e-5)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn tied_bilinear_and_rearranged_features_have_mixed_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    for out in [2, 6] {
        let f = nn::Sequential::new()
            .add(nn::PixelShuffle::new(2)?)
            .add(nn::Bilinear::new(4, 4, out, true, &mut Rng::new(301))?)
            .add(nn::Softmax2d);
        f.to_dtype(DType::F32)?;
        let graph = ForwardGraph::build(|g, x| g.apply(x, &f))?;
        compare(
            &gpu,
            &graph,
            &[data(&[2, 8, 3, 2])?],
            &f.parameters(),
            false,
            3e-5,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn deterministic_endpoints_and_equal_pool_winners() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(vec![0., 0., -2., 1., 0., -1., 1., 2.], vec![2, 4])?;
    let v = signal(&x, 3)?;
    let gx = gpu.upload(&x)?;
    let dx = gpu.upload(&v)?;
    let d = GraphDirection {
        inputs: &[Some(&dx)],
        parameters: &[],
    };
    for (prob, eval, scale) in [(0., false, 1.), (1., false, 0.), (0.4, true, 1.)] {
        let mut drop = nn::Dropout::new(prob, 99)?;
        if eval {
            drop.eval();
        }
        let before = drop.rng_states();
        let model = gpu.accelerate(&drop)?;
        let hv = model.mse_hessian_vector_product(&[&gx], &d, &gx)?;
        close(
            hv.inputs[0].as_ref().unwrap(),
            &v.mul(&Tensor::full(
                &[],
                scale * 2. / x.numel() as f64,
                DType::F32,
            )?)?,
            1e-7,
        )?;
        model.sync_to_cpu()?;
        assert_eq!(before, drop.rng_states());
    }
    let mut layer = nn::RRelu::new(0.2, 0.4, 91)?;
    layer.eval();
    let g = ForwardGraph::build(|g, x| g.apply(x, &layer))?;
    compare(&gpu, &g, &[x], &[], true, 2e-6)?;
    let pool = nn::MaxPool2d::new([2, 2], [1, 1], [0, 0])?;
    let g = ForwardGraph::build(|g, x| g.apply(x, &pool))?;
    compare(
        &gpu,
        &g,
        &[Tensor::full(&[1, 2, 4, 5], 1., DType::F32)?],
        &[],
        true,
        2e-6,
    )
}
