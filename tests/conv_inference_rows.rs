use xiyiml::{
    DType, Result, Tensor,
    nn::{ConvNd, ConvNdConfig, Module},
    no_grad,
    random::Rng,
};

#[test]
fn compact_convolution_matches_training_on_strided_inputs() -> Result<()> {
    let mut rng = Rng::new(123);
    for [ci, co, groups, height, width, kernel, pad] in [
        [6, 16, 2, 4, 14, 1, 0],
        [6, 10, 2, 7, 5, 1, 0],
        [3, 9, 3, 7, 5, 1, 0],
        [3, 6, 3, 4, 11, 3, 1],
        [3, 3, 3, 4, 3, 3, 0],
        [8, 16, 2, 1, 32, 1, 0],
        [6, 12, 6, 1, 43, 3, 1],
        [4, 4, 4, 1, 7, 3, 0],
    ] {
        let d = if height == 1 { 1 } else { 2 };
        let mut config = ConvNdConfig::new(ci, co, vec![kernel; d]);
        config.groups = groups;
        config.padding.fill(pad);
        config.bias = width.is_multiple_of(2) || pad == 1;
        let layer = ConvNd::new(config, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let shape = if d == 1 {
            vec![2, width, ci]
        } else {
            vec![2, ci, width, height]
        };
        let x = Tensor::from_f32_values(
            (0..shape.iter().product())
                .map(|_| (rng.uniform() - 0.5) as f32)
                .collect(),
            shape,
        )?
        .transpose(d, d + 1)?;
        let reference = layer.forward(&x)?;
        let y = no_grad(|| layer.forward(&x))?;
        assert_eq!(y.shape(), reference.shape());
        assert!(!y.requires_grad());
        assert_eq!(y.data_f32_bits()?, reference.data_f32_bits()?);
    }
    Ok(())
}

#[test]
fn depthwise_skips_nonfinite_padding_taps() -> Result<()> {
    let mut config = ConvNdConfig::new(1, 1, [3]);
    config.bias = false;
    config.padding = vec![1];
    let layer = ConvNd::new(config, &mut Rng::new(15))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[f64::INFINITY, 2., 3.])?;
    let x = Tensor::from_f32_values(vec![1., 2., 3.], vec![1, 3])?;
    let y = no_grad(|| layer.forward(&x))?;
    assert_eq!(y.shape(), [1, 3]);
    assert_eq!(y.data(), [8., f64::INFINITY, f64::INFINITY]);
    Ok(())
}
