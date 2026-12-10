use xiyiml::{DType, Result, Tensor, nn::*, random::Rng};

fn values(count: usize, offset: usize) -> Vec<f64> {
    (0..count)
        .map(|i| (i as f64 * 0.13 + offset as f64 * 0.37).sin() * 0.4)
        .collect()
}

fn parameter(shape: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::parameter(values(shape.iter().product(), offset), shape.to_vec())
}

fn direction(input: &Tensor, offset: usize) -> Result<Tensor> {
    Tensor::new(
        (0..input.numel())
            .map(|i| (i as f64 * 0.19 + offset as f64 * 0.23).cos() * 0.3)
            .collect(),
        input.shape(),
    )
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < tolerance * (1.0 + b.abs()),
            "index {i}: {a} vs {b}"
        );
    }
}

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/higher_order_nn_cpu.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("missing fixture {name}"))
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}

fn objective(output: Tensor) -> Result<Tensor> {
    output.tanh()?.square()?.sum()
}

/// Differentiate a single dot product across ALL first gradients, retaining
/// input/weight/bias cross terms rather than checking only Hessian diagonals.
fn mixed_hvp(inputs: &[Tensor], forward: &impl Fn() -> Result<Tensor>) -> Result<Vec<Tensor>> {
    let first = objective(forward()?)?.gradients(inputs, None, true)?;
    let mut terms = first
        .iter()
        .zip(inputs)
        .enumerate()
        .map(|(i, (g, x))| g.mul(&direction(x, i)?)?.sum())
        .collect::<Result<Vec<_>>>()?;
    let mut dot = terms.remove(0);
    for term in terms {
        dot = dot.add(&term)?;
    }
    dot.gradients(inputs, None, false)
}

fn check_mixed_hvp(
    name: Option<&str>,
    inputs: &[Tensor],
    forward: impl Fn() -> Result<Tensor>,
) -> Result<()> {
    if let Some(name) = name {
        close(
            &forward()?.data(),
            &fixture(&format!("{name}.output")),
            2e-11,
        );
    }
    let second = mixed_hvp(inputs, &forward)?;
    let second: Vec<_> = second.iter().map(Tensor::data).collect();
    if let Some(name) = name {
        for (i, g) in second.iter().enumerate() {
            close(g, &fixture(&format!("{name}.hvp.{i}")), 2e-10);
        }
    }
    let original: Vec<_> = inputs.iter().map(Tensor::data).collect();
    let directions = inputs
        .iter()
        .enumerate()
        .map(|(i, x)| Ok(direction(x, i)?.data()))
        .collect::<Result<Vec<_>>>()?;
    let eps = 1e-5;
    let mut gradients = Vec::new();
    for sign in [1.0, -1.0] {
        for ((x, original), vector) in inputs.iter().zip(&original).zip(&directions) {
            x.assign(
                &original
                    .iter()
                    .zip(vector)
                    .map(|(a, b)| a + sign * eps * b)
                    .collect::<Vec<_>>(),
            )?;
        }
        gradients.push(
            objective(forward()?)?
                .gradients(inputs, None, false)?
                .iter()
                .map(Tensor::data)
                .collect::<Vec<_>>(),
        );
    }
    for (x, original) in inputs.iter().zip(&original) {
        x.assign(original)?;
    }
    for ((actual, plus), minus) in second.iter().zip(&gradients[0]).zip(&gradients[1]) {
        let expected: Vec<_> = plus
            .iter()
            .zip(minus)
            .map(|(p, m)| (p - m) / (2.0 * eps))
            .collect();
        close(actual, &expected, 2e-7);
    }
    assert!(inputs.iter().all(|input| input.grad().is_none()));
    Ok(())
}

fn convolution_case(name: &str, model: &dyn Module, shape: &[usize]) -> Result<()> {
    let x = parameter(shape, 0)?;
    let mut inputs = vec![x.clone()];
    for (i, p) in model.parameters().into_iter().enumerate() {
        p.assign(&values(p.numel(), i + 1))?;
        inputs.push(p);
    }
    check_mixed_hvp(Some(name), &inputs, || model.forward(&x))
}

#[test]
fn convolution_all_ranks_and_transposes_match_torch_mixed_hvps() -> Result<()> {
    let mut rng = Rng::new(2);
    let mut c = ConvNdConfig::new(2, 4, vec![2]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.dilation = vec![2];
    c.groups = 2;
    convolution_case("conv1", &Conv1d::new(c, &mut rng)?, &[1, 2, 6])?;
    let mut c = Conv2dConfig {
        in_channels: 2,
        out_channels: 2,
        kernel_size: [2, 2],
        ..Default::default()
    };
    c.padding = [0, 1];
    c.dilation = [1, 2];
    c.groups = 2;
    convolution_case("conv2", &Conv2d::new(c, &mut rng)?, &[1, 2, 3, 4])?;
    convolution_case(
        "conv3",
        &Conv3d::new(ConvNdConfig::new(1, 2, vec![2, 2, 2]), &mut rng)?,
        &[1, 1, 3, 3, 3],
    )?;
    let mut c = ConvNdConfig::new(2, 4, vec![2]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.output_padding = vec![1];
    c.groups = 2;
    convolution_case(
        "transpose1",
        &ConvTranspose1d::new(c, &mut rng)?,
        &[1, 2, 3],
    )?;
    let mut c = ConvNdConfig::new(2, 2, vec![2, 2]);
    c.stride = vec![2; 2];
    c.padding = vec![1; 2];
    c.output_padding = vec![1; 2];
    c.groups = 2;
    convolution_case(
        "transpose2",
        &ConvTranspose2d::new(c, &mut rng)?,
        &[1, 2, 2, 3],
    )?;
    let mut c = ConvNdConfig::new(1, 2, vec![2, 2, 2]);
    c.stride = vec![2; 3];
    c.output_padding = vec![1; 3];
    convolution_case(
        "transpose3",
        &ConvTranspose3d::new(c, &mut rng)?,
        &[1, 1, 2, 2, 2],
    )
}

#[test]
fn masked_causal_gqa_and_trainable_additive_masks_match_torch_mixed_hvps() -> Result<()> {
    let q = parameter(&[1, 4, 3, 2], 0)?;
    let k = parameter(&[1, 2, 4, 2], 1)?;
    let v = parameter(&[1, 2, 4, 3], 2)?;
    let mask = Tensor::from_bool(
        vec![
            true, false, true, true, false, false, false, false, true, false, true, true,
        ],
        vec![3, 4],
    )?;
    check_mixed_hvp(
        Some("attention_masked_gqa"),
        &[q.clone(), k.clone(), v.clone()],
        || {
            scaled_dot_product_attention_with_options(
                &q,
                &k,
                &v,
                Some(&mask),
                AttentionOptions {
                    causal: true,
                    causal_offset: 1,
                    scale: Some(0.4),
                    enable_gqa: true,
                },
                None,
            )
        },
    )?;
    let q = parameter(&[1, 2, 3, 2], 0)?;
    let k = parameter(&[1, 2, 4, 2], 1)?;
    let v = parameter(&[1, 2, 4, 3], 2)?;
    let mask = parameter(&[3, 4], 3)?;
    check_mixed_hvp(
        Some("attention_additive_mask"),
        &[q.clone(), k.clone(), v.clone(), mask.clone()],
        || scaled_dot_product_attention_with_mask(&q, &k, &v, Some(&mask), false, None),
    )
}

fn linear_case(shape: &[usize], forward: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
    let x = parameter(shape, 0)?;
    check_mixed_hvp(None, std::slice::from_ref(&x), || forward(&x))?;
    // A fixed linear map has zero curvature for a linear objective, including
    // max pooling's saved selected subgradient away from selection boundaries.
    let hvp = forward(&x)?.sum()?.hvp(&x, &direction(&x, 0)?, false)?;
    close(&hvp.data(), &vec![0.0; x.numel()], 1e-12);
    Ok(())
}

#[test]
fn image_adjoint_graphs_cover_padding_resampling_and_overlapping_patches() -> Result<()> {
    for mode in [
        PaddingMode::Constant(0.2),
        PaddingMode::Reflect,
        PaddingMode::Replicate,
        PaddingMode::Circular,
    ] {
        linear_case(&[1, 2, 3, 4], |x| pad(x, &[1, 2, 1, 0], mode))?;
    }
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::NearestExact,
        InterpolationMode::Bilinear,
        InterpolationMode::Bicubic,
    ] {
        linear_case(&[1, 2, 3, 4], |x| interpolate(x, &[5, 3], mode, false))?;
    }
    linear_case(&[1, 2, 4], |x| {
        interpolate(x, &[7], InterpolationMode::Linear, true)
    })?;
    linear_case(&[1, 1, 3, 2, 3], |x| {
        interpolate(x, &[2, 3, 4], InterpolationMode::Trilinear, false)
    })?;
    let unfold = Unfold {
        kernel_size: [2, 2],
        dilation: [2, 1],
        padding: [1, 1],
        stride: [1, 2],
    };
    linear_case(&[1, 2, 4, 5], |x| unfold.forward(x))?;
    let fold = Fold {
        output_size: [4, 5],
        options: unfold,
    };
    linear_case(&[1, 8, 12], |x| fold.forward(x))?;
    linear_case(&[1, 8, 2, 3], |x| PixelShuffle::new(2)?.forward(x))?;
    linear_case(&[1, 2, 4, 6], |x| PixelUnshuffle::new(2)?.forward(x))
}

#[test]
fn fixed_selection_and_average_pooling_have_exact_graph_adjoints() -> Result<()> {
    linear_case(&[1, 2, 4, 5], |x| {
        MaxPool2d::new([2, 2], [1, 2], [0, 0])?.forward(x)
    })?;
    linear_case(&[1, 2, 4, 5], |x| {
        AvgPool2d::new([2, 2], [1, 2], [1, 0])?
            .count_include_pad(false)
            .forward(x)
    })?;
    let mut c = PoolConfig::new(vec![3]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.dilation = vec![2];
    c.ceil_mode = true;
    linear_case(&[1, 2, 8], |x| MaxPool1d::new(c.clone())?.forward(x))?;
    let mut c = PoolConfig::new(vec![3, 2]);
    c.padding = vec![1, 0];
    c.stride = vec![2, 1];
    c.ceil_mode = true;
    c.count_include_pad = false;
    linear_case(&[1, 2, 4, 5], |x| PoolNd::avg(c.clone())?.forward(x))?;
    linear_case(&[1, 1, 3, 3, 4], |x| {
        MaxPool3d::new(PoolConfig::new(vec![2, 2, 2]))?.forward(x)
    })?;
    linear_case(&[1, 1, 3, 3, 4], |x| {
        AvgPool3d::new(PoolConfig::new(vec![2, 2, 2]))?.forward(x)
    })?;
    linear_case(&[1, 2, 7], |x| AdaptiveAvgPool1d::new([3])?.forward(x))?;
    linear_case(&[1, 2, 4, 5], |x| {
        AdaptiveMaxPool2d::new([3, 2])?.forward(x)
    })?;
    linear_case(&[1, 1, 3, 4, 5], |x| {
        AdaptiveAvgPool3d::new([2, 2, 3])?.forward(x)
    })
}

fn check_third_derivative(x: &Tensor, forward: impl Fn() -> Result<Tensor>) -> Result<()> {
    let vector = direction(x, 0)?;
    let gradient = objective(forward()?)?
        .hvp(x, &vector, true)?
        .sum()?
        .gradients(std::slice::from_ref(x), None, false)?
        .remove(0)
        .data();
    let original = x.data();
    let eps = 1e-5;
    let mut expected = Vec::new();
    for i in 0..x.numel() {
        let mut perturbed = original.clone();
        perturbed[i] += eps;
        x.assign(&perturbed)?;
        let plus = objective(forward()?)?
            .hvp(x, &vector, false)?
            .data()
            .iter()
            .sum::<f64>();
        perturbed[i] -= 2.0 * eps;
        x.assign(&perturbed)?;
        let minus = objective(forward()?)?
            .hvp(x, &vector, false)?
            .data()
            .iter()
            .sum::<f64>();
        expected.push((plus - minus) / (2.0 * eps));
    }
    x.assign(&original)?;
    close(&gradient, &expected, 3e-7);
    Ok(())
}

#[test]
fn convolution_and_attention_hvps_retain_graphs_for_third_derivatives() -> Result<()> {
    let model = Conv1d::new(ConvNdConfig::new(1, 2, vec![2]), &mut Rng::new(3))?;
    let x = parameter(&[1, 1, 3], 0)?;
    check_third_derivative(&x, || model.forward(&x))?;
    let q = parameter(&[1, 1, 2, 2], 0)?;
    let k = parameter(&[1, 1, 3, 2], 1)?;
    let v = parameter(&[1, 1, 3, 2], 2)?;
    check_third_derivative(&q, || scaled_dot_product_attention(&q, &k, &v, true))
}

#[test]
fn float32_and_empty_attention_convolution_graphs_preserve_dtype_and_shapes() -> Result<()> {
    let model = Conv1d::new(ConvNdConfig::new(1, 2, vec![2]), &mut Rng::new(3))?;
    model.to_dtype(DType::F32)?;
    let x = parameter(&[1, 1, 3], 0)?.to_dtype(DType::F32)?;
    let vector = direction(&x, 0)?.to_dtype(DType::F32)?;
    let out = objective(model.forward(&x)?)?.hvp(&x, &vector, false)?;
    assert_eq!(out.dtype(), DType::F32);
    assert_eq!(out.shape(), x.shape());
    let x = Tensor::full(&[0, 1, 3], 0.0, DType::F32)?;
    x.set_requires_grad(true)?;
    let out = model.forward(&x)?;
    assert_eq!(out.shape(), [0, 2, 2]);
    let gradients = out
        .sum()?
        .gradients(&[x.clone(), model.weight.clone()], None, true)?;
    assert_eq!(gradients[0].shape(), x.shape());
    close(
        &gradients[1].data(),
        &vec![0.0; model.weight.numel()],
        1e-12,
    );
    let q = parameter(&[1, 1, 2, 2], 0)?;
    let k = parameter(&[1, 1, 0, 2], 1)?;
    let v = parameter(&[1, 1, 0, 3], 2)?;
    let out = scaled_dot_product_attention(&q, &k, &v, true)?;
    close(&out.data(), &[0.0; 6], 1e-12);
    let hvp = out.square()?.sum()?.hvp(&q, &direction(&q, 0)?, false)?;
    close(&hvp.data(), &[0.0; 4], 1e-12);
    Ok(())
}

#[test]
fn mha_and_transformer_compositions_preserve_all_parameter_cross_derivatives() -> Result<()> {
    let mut rng = Rng::new(4);
    let mut mha = MultiheadAttentionConfig::new(4, 2);
    mha.kv_heads = 1;
    let mha = MultiheadAttention::with_config(mha, &mut rng)?;
    let x = parameter(&[1, 2, 4], 0)?;
    let mut inputs = vec![x.clone()];
    inputs.extend(mha.parameters());
    check_mixed_hvp(None, &inputs, || mha.forward(&x))?;
    for norm_first in [false, true] {
        let mut c = TransformerConfig::new(4, 2);
        c.feedforward_dim = 5;
        c.dropout = 0.0;
        c.norm_first = norm_first;
        c.activation = TransformerActivation::Gelu;
        let model = TransformerEncoderLayer::new(c, &mut rng)?;
        let x = parameter(&[1, 2, 4], 0)?;
        let mut inputs = vec![x.clone()];
        inputs.extend(model.parameters());
        check_mixed_hvp(None, &inputs, || model.forward(&x))?;
    }
    Ok(())
}
