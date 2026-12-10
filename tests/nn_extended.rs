use xiyiml::{Result, Tensor, nn::*, no_grad, random::Rng, tensor::DType};

fn values(count: usize, offset: usize) -> Vec<f64> {
    (0..count)
        .map(|i| (i as f64 * 0.13 + offset as f64 * 0.37).sin() * 0.4)
        .collect()
}
fn fixture(name: &str) -> Vec<f64> {
    include_str!("nn_fixtures.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("missing fixture {name}"))
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 2e-8 * (1.0 + b.abs()),
            "index {i}: {a} vs {b}"
        );
    }
}
fn fill(model: &dyn Module) -> Result<()> {
    for (i, p) in model.parameters().iter().enumerate() {
        p.assign(&values(p.numel(), i))?;
    }
    Ok(())
}
fn case(name: &str, model: &dyn Module, shape: &[usize]) -> Result<()> {
    fill(model)?;
    let x = Tensor::parameter(values(shape.iter().product(), 0), shape.to_vec())?;
    let y = model.forward(&x)?;
    close(&y.data(), &fixture(&format!("{name}.output")));
    y.powf(2.0)?.sum()?.backward()?;
    close(&x.grad().unwrap(), &fixture(&format!("{name}.input_grad")));
    for (i, p) in model.parameters().iter().enumerate() {
        close(
            &p.grad().unwrap(),
            &fixture(&format!("{name}.param_grad.{i}")),
        );
    }
    Ok(())
}

fn functional_case(
    name: &str,
    shape: &[usize],
    forward: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<()> {
    let x = Tensor::parameter(values(shape.iter().product(), 0), shape.to_vec())?;
    let y = forward(&x)?;
    close(&y.data(), &fixture(&format!("{name}.output")));
    y.powf(2.0)?.sum()?.backward()?;
    close(&x.grad().unwrap(), &fixture(&format!("{name}.input_grad")));
    Ok(())
}

#[test]
fn image_padding_interpolation_patch_and_pixel_transforms_match_pytorch() -> Result<()> {
    functional_case("pad_reflect", &[1, 1, 3, 4], |x| {
        pad(x, &[1, 2, 1, 0], PaddingMode::Reflect)
    })?;
    functional_case("pad_crop", &[1, 1, 5], |x| {
        pad(x, &[-1, 2], PaddingMode::Replicate)
    })?;
    functional_case("pad_circular", &[1, 1, 5], |x| {
        pad(x, &[2, 1], PaddingMode::Circular)
    })?;
    functional_case("interpolate_linear", &[1, 2, 4], |x| {
        interpolate(x, &[7], InterpolationMode::Linear, true)
    })?;
    functional_case("interpolate_bilinear", &[1, 2, 3, 4], |x| {
        interpolate(x, &[5, 3], InterpolationMode::Bilinear, false)
    })?;
    functional_case("interpolate_trilinear", &[1, 1, 3, 2, 3], |x| {
        interpolate(x, &[2, 3, 4], InterpolationMode::Trilinear, false)
    })?;
    functional_case("interpolate_bicubic", &[1, 1, 3, 4], |x| {
        interpolate(x, &[5, 3], InterpolationMode::Bicubic, false)
    })?;
    functional_case("interpolate_nearest_exact", &[1, 1, 3, 4], |x| {
        interpolate(x, &[5, 3], InterpolationMode::NearestExact, false)
    })?;
    let unfold = Unfold {
        kernel_size: [2, 2],
        dilation: [2, 1],
        padding: [1, 1],
        stride: [1, 2],
    };
    case("unfold", &unfold, &[1, 2, 4, 5])?;
    case(
        "fold",
        &Fold {
            output_size: [4, 5],
            options: unfold,
        },
        &[1, 8, 12],
    )?;
    case("pixel_shuffle", &PixelShuffle::new(2)?, &[1, 8, 2, 3])?;
    case("pixel_unshuffle", &PixelUnshuffle::new(2)?, &[1, 2, 4, 6])
}

#[test]
fn embedding_padding_frequency_norm_and_module_containers() -> Result<()> {
    let embedding = Embedding::new(4, 2, &mut Rng::new(9))?
        .padding_idx(0)?
        .scale_grad_by_freq(true)
        .max_norm(1.0, 2.0)?;
    embedding
        .weight
        .assign(&[0.0, 0.0, 3.0, 4.0, 0.3, 0.4, 0.1, 0.2])?;
    let y = embedding.lookup(&[0, 1, 1, 2])?;
    assert!((y.data()[2] - 0.6).abs() < 1e-6);
    y.sum()?.backward()?;
    assert_eq!(
        embedding.weight.grad().unwrap(),
        vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    );
    let slope = PRelu::new(1, 0.25)?;
    let x = Tensor::parameter(vec![-1.0, 0.0, 2.0], vec![3])?;
    slope.forward(&x)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![0.25, 0.25, 1.0]);
    assert_eq!(slope.weight.grad().unwrap(), vec![-1.0]);
    let mut list = ModuleList::new();
    list.push(Dropout::new(0.5, 3)?)
        .push(Linear::new(2, 2, true, &mut Rng::new(0))?);
    assert_eq!(list.len(), 2);
    assert_eq!(list.named_parameters().len(), 2);
    assert!(list.forward(&x).is_err());
    let state = list.rng_states();
    list.load_rng_states(&state)?;
    let mut dict = ModuleDict::new();
    dict.insert("head", Linear::new(2, 2, false, &mut Rng::new(1))?)?;
    assert_eq!(dict.named_parameters()[0].0, "head.weight");
    assert!(dict.get("head").is_some());
    assert!(dict.insert("bad.name", Identity).is_err());
    Ok(())
}

#[test]
fn nd_convolutions_match_pytorch_outputs_and_gradients() -> Result<()> {
    let mut rng = Rng::new(7);
    let mut c = ConvNdConfig::new(2, 4, vec![3]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.dilation = vec![2];
    c.groups = 2;
    case("conv1", &Conv1d::new(c, &mut rng)?, &[2, 2, 6])?;
    case(
        "conv3",
        &Conv3d::new(ConvNdConfig::new(2, 2, vec![2, 2, 2]), &mut rng)?,
        &[1, 2, 3, 3, 3],
    )?;
    let mut c = ConvNdConfig::new(2, 3, vec![2]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.output_padding = vec![1];
    case(
        "transpose1",
        &ConvTranspose1d::new(c, &mut rng)?,
        &[1, 2, 3],
    )?;
    let mut c = ConvNdConfig::new(2, 2, vec![2, 2]);
    c.stride = vec![2, 2];
    c.padding = vec![1, 1];
    c.output_padding = vec![1, 1];
    c.groups = 2;
    case(
        "transpose2",
        &ConvTranspose2d::new(c, &mut rng)?,
        &[1, 2, 2, 3],
    )?;
    let mut c = ConvNdConfig::new(1, 2, vec![2, 2, 2]);
    c.stride = vec![2; 3];
    c.output_padding = vec![1; 3];
    case(
        "transpose3",
        &ConvTranspose3d::new(c, &mut rng)?,
        &[1, 1, 2, 2, 2],
    )
}

#[test]
fn nd_and_adaptive_pooling_match_pytorch() -> Result<()> {
    let mut c = PoolConfig::new(vec![3]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.dilation = vec![2];
    c.ceil_mode = true;
    case("max1", &MaxPool1d::new(c)?, &[1, 1, 6])?;
    let mut c = PoolConfig::new(vec![3]);
    c.stride = vec![2];
    c.padding = vec![1];
    c.ceil_mode = true;
    case("avg1", &AvgPool1d::new(c)?, &[1, 1, 6])?;
    let mut c = PoolConfig::new(vec![2; 3]);
    c.padding = vec![1; 3];
    c.ceil_mode = true;
    case("avg3", &AvgPool3d::new(c)?, &[1, 1, 3, 3, 3])?;
    case(
        "adaptive_avg2",
        &AdaptiveAvgPool2d::new([2, 3])?,
        &[1, 2, 5, 4],
    )?;
    case(
        "adaptive_max3",
        &AdaptiveMaxPool3d::new([2, 2, 1])?,
        &[1, 1, 3, 4, 2],
    )
}

#[test]
fn extended_normalization_matches_pytorch() -> Result<()> {
    case(
        "layer_norm",
        &LayerNorm::with_shape(&[2, 3], 1e-5)?,
        &[2, 2, 3],
    )?;
    case("group_norm", &GroupNorm::new(2, 4, 1e-5)?, &[2, 4, 2])?;
    case(
        "batch_norm",
        &BatchNorm2d::new(3, 1e-5, 0.1)?,
        &[2, 3, 2, 2],
    )?;
    case(
        "instance_norm",
        &InstanceNorm3d::new(2, 1e-5)?.affine(true),
        &[2, 2, 2, 2, 2],
    )?;
    case("rms_norm", &RmsNorm::new(3, 1e-5)?, &[2, 3])
}

#[test]
fn gru_matches_pytorch_and_sequence_stacks_are_differentiable() -> Result<()> {
    let cell = GruCell::new(2, 3, &mut Rng::new(0))?;
    fill(&cell)?;
    let x = Tensor::parameter(values(4, 0), vec![2, 2])?;
    let h = Tensor::parameter(values(6, 0), vec![2, 3])?;
    let y = cell.step(&x, &h)?;
    close(&y.data(), &fixture("gru.output"));
    y.powf(2.0)?.sum()?.backward()?;
    close(&x.grad().unwrap(), &fixture("gru.input_grad"));
    close(&h.grad().unwrap(), &fixture("gru.hidden_grad"));
    for (i, p) in cell.parameters().iter().enumerate() {
        close(&p.grad().unwrap(), &fixture(&format!("gru.param_grad.{i}")));
    }
    let mut c = RecurrentConfig::new(2, 3);
    c.num_layers = 2;
    c.bidirectional = true;
    c.dropout = 0.2;
    let mut model = Gru::new(c.clone(), &mut Rng::new(1))?;
    model.eval();
    let input = Tensor::parameter(values(12, 0), vec![2, 3, 2])?;
    let (out, hidden) = model.forward_with_state(&input, None)?;
    assert_eq!(out.shape(), vec![2, 3, 6]);
    assert_eq!(hidden.shape(), vec![4, 2, 3]);
    out.sum()?.backward()?;
    assert!(input.grad().unwrap().iter().all(|g| g.is_finite()));
    assert!(model.parameters().iter().all(|p| p.grad().is_some()));
    let model = Lstm::new(c.clone(), &mut Rng::new(2))?;
    let (out, (h, cell)) = model.forward_with_state(&input, None)?;
    assert_eq!(out.shape(), vec![2, 3, 6]);
    assert_eq!(h.shape(), cell.shape());
    assert_eq!(h.shape(), vec![4, 2, 3]);
    c.batch_first = false;
    let model = Rnn::new(c, &mut Rng::new(3))?;
    assert_eq!(
        model.forward(&input.transpose(0, 1)?)?.shape(),
        vec![3, 2, 6]
    );
    Ok(())
}

fn masks() -> Result<(Tensor, Tensor)> {
    Ok((
        Tensor::new(vec![0., 1., 1., 0., 0., 1., 0., 0., 0.], vec![3, 3])?.to_dtype(DType::Bool)?,
        Tensor::new(vec![0., 0., 0., 0., 0., 1.], vec![2, 3])?.to_dtype(DType::Bool)?,
    ))
}
#[test]
fn multihead_attention_matches_pytorch_and_handles_fully_masked_rows() -> Result<()> {
    let model = MultiheadAttention::new(4, 2, 0.0, &mut Rng::new(0))?;
    fill(&model)?;
    let x = Tensor::parameter(values(24, 0), vec![2, 3, 4])?;
    let (mask, padding) = masks()?;
    let (y, w) = model.forward_with_weights(&x, &x, &x, Some(&mask), Some(&padding), false)?;
    close(&y.data(), &fixture("mha.output"));
    close(&w.data(), &fixture("mha.weights"));
    y.powf(2.0)?.sum()?.backward()?;
    close(&x.grad().unwrap(), &fixture("mha.input_grad"));
    let q = Tensor::ones(&[1, 2, 3])?;
    let k = Tensor::ones(&[1, 4, 3])?;
    let v = Tensor::ones(&[1, 4, 2])?;
    let blocked = Tensor::zeros(&[2, 4])?.to_dtype(DType::Bool)?;
    assert_eq!(
        scaled_dot_product_attention_with_mask(&q, &k, &v, Some(&blocked), false, None)?.data(),
        vec![0.0; 4]
    );
    assert_eq!(
        scaled_dot_product_attention(&q, &k, &v, true)?.shape(),
        vec![1, 2, 2]
    );
    Ok(())
}

#[test]
fn transformer_encoder_matches_pytorch_pre_and_post_norm() -> Result<()> {
    for pre in [false, true] {
        let mut c = TransformerConfig::new(4, 2);
        c.feedforward_dim = 5;
        c.dropout = 0.0;
        c.norm_first = pre;
        let model = TransformerEncoderLayer::new(c, &mut Rng::new(0))?;
        fill(&model)?;
        let x = Tensor::parameter(values(24, 0), vec![2, 3, 4])?;
        let (mask, padding) = masks()?;
        let y = model.forward_masked(&x, Some(&mask), Some(&padding), false)?;
        let prefix = if pre { "encoder_pre" } else { "encoder_post" };
        close(&y.data(), &fixture(&format!("{prefix}.output")));
        y.powf(2.0)?.sum()?.backward()?;
        close(
            &x.grad().unwrap(),
            &fixture(&format!("{prefix}.input_grad")),
        );
    }
    Ok(())
}

#[test]
fn model_state_rng_dtype_and_decoder_training_are_composable() -> Result<()> {
    let mut model = Sequential::new()
        .add(Linear::new(4, 4, true, &mut Rng::new(2))?)
        .add(Dropout::new(0.5, 7)?)
        .add(BatchNorm1d::new(4, 1e-5, 0.1)?);
    let x = Tensor::ones(&[3, 4])?;
    let state = model.rng_states();
    let first = model.forward(&x)?.data();
    model.load_rng_states(&state)?;
    assert_eq!(first, model.forward(&x)?.data());
    let dict = model.state_dict();
    assert_eq!(dict.len(), 7);
    model.load_state_dict(&dict)?;
    model.to_dtype(DType::F32)?;
    model.eval();
    let y = no_grad(|| model.forward(&x.to_dtype(DType::F32)?))?;
    assert_eq!(y.dtype(), DType::F32);
    assert!(y.data().iter().all(|x| x.is_finite()));
    let mut c = TransformerConfig::new(4, 2);
    c.feedforward_dim = 6;
    c.dropout = 0.2;
    let mut encoder = TransformerEncoder::new(c.clone(), 2, true, &mut Rng::new(3))?;
    let mut decoder = TransformerDecoder::new(c, 2, true, &mut Rng::new(4))?;
    encoder.eval();
    decoder.eval();
    let source = Tensor::parameter(values(24, 0), vec![2, 3, 4])?;
    let target = Tensor::parameter(values(16, 0), vec![2, 2, 4])?;
    let memory = encoder.forward(&source)?;
    let output = decoder.forward_with_memory(&target, &memory, true)?;
    assert_eq!(output.shape(), vec![2, 2, 4]);
    output.powf(2.0)?.sum()?.backward()?;
    assert!(source.grad().is_some());
    assert!(target.grad().is_some());
    assert!(decoder.parameters().iter().all(|p| p.grad().is_some()));
    Ok(())
}
