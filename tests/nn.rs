use xiyiml::{Result, Tensor, nn::*, no_grad, random::Rng};

fn objective(output: Tensor) -> Result<Tensor> {
    let weights = Tensor::new(
        (0..output.numel())
            .map(|i| 0.4 + (i as f64 * 0.7).sin())
            .collect(),
        output.shape(),
    )?;
    output.powf(2.0)?.mul(&weights)?.sum()
}

fn check_gradients(parameters: &[Tensor], forward: impl Fn() -> Result<Tensor>) -> Result<()> {
    for p in parameters {
        p.zero_grad();
    }
    objective(forward()?)?.backward()?;
    let analytic: Vec<_> = parameters
        .iter()
        .map(|p| p.grad().expect("parameter participates in graph"))
        .collect();
    let eps = 1e-5;
    for (parameter, analytic) in parameters.iter().zip(analytic) {
        let original = parameter.data();
        for index in 0..original.len() {
            let mut changed = original.clone();
            changed[index] += eps;
            parameter.assign(&changed)?;
            let plus = no_grad(|| objective(forward()?)?.item())?;
            changed[index] -= 2.0 * eps;
            parameter.assign(&changed)?;
            let minus = no_grad(|| objective(forward()?)?.item())?;
            parameter.assign(&original)?;
            let numeric = (plus - minus) / (2.0 * eps);
            let tolerance = 2e-5 * (1.0 + numeric.abs());
            assert!(
                (analytic[index] - numeric).abs() < tolerance,
                "gradient {index}: analytic {}, numeric {numeric}",
                analytic[index]
            );
        }
    }
    Ok(())
}

#[test]
fn linear_preserves_leading_axes_and_has_correct_gradients() -> Result<()> {
    let layer = Linear::new(3, 2, true, &mut Rng::new(9))?;
    let x = Tensor::parameter(vec![0.2, -0.5, 0.7, 1.1, 0.4, -0.3], vec![1, 2, 3])?;
    assert_eq!(layer.forward(&x)?.shape(), vec![1, 2, 2]);
    let mut parameters = vec![x.clone()];
    parameters.extend(layer.parameters());
    check_gradients(&parameters, || layer.forward(&x))?;
    assert_eq!(layer.forward(&Tensor::ones(&[3])?)?.shape(), vec![2]);
    assert!(layer.forward(&Tensor::ones(&[2, 4])?).is_err());
    Ok(())
}

#[test]
fn layer_norm_affine_and_input_gradients() -> Result<()> {
    let layer = LayerNorm::new(3, 1e-5)?;
    layer.weight.assign(&[0.7, -1.1, 1.3])?;
    layer.bias.assign(&[0.2, 0.1, -0.3])?;
    let x = Tensor::parameter(vec![0.2, 0.5, -0.7, -1.1, 0.4, 0.3], vec![2, 3])?;
    let mut parameters = vec![x.clone()];
    parameters.extend(layer.parameters());
    check_gradients(&parameters, || layer.forward(&x))
}

#[test]
fn batch_norm_gradients_running_buffers_and_modes() -> Result<()> {
    let mut layer = BatchNorm1d::new(2, 1e-5, 0.2)?;
    let x = Tensor::parameter(vec![0.2, 0.5, -0.7, -1.1, 0.4, 0.3], vec![3, 2])?;
    let mut parameters = vec![x.clone()];
    parameters.extend(layer.parameters());
    check_gradients(&parameters, || layer.forward(&x))?;
    assert_eq!(layer.named_buffers().len(), 3);
    let mean = layer.running_mean.data();
    let variance = layer.running_var.data();
    layer.eval();
    let a = layer.forward(&x)?.data();
    let b = layer.forward(&x)?.data();
    assert_eq!(a, b);
    assert_eq!(mean, layer.running_mean.data());
    assert_eq!(variance, layer.running_var.data());
    assert!(!layer.is_training());
    layer.train();
    assert!(layer.forward(&Tensor::ones(&[1, 2])?).is_err());
    Ok(())
}

#[test]
fn grouped_dilated_convolution_input_weight_and_bias_gradients() -> Result<()> {
    let config = Conv2dConfig {
        in_channels: 2,
        out_channels: 2,
        kernel_size: [2, 2],
        stride: [2, 1],
        padding: [1, 1],
        dilation: [2, 1],
        groups: 2,
        bias: true,
    };
    let layer = Conv2d::new(config, &mut Rng::new(12))?;
    let x = Tensor::parameter(
        (0..32).map(|i| (i as f64 * 0.2).sin()).collect(),
        vec![1, 2, 4, 4],
    )?;
    assert_eq!(layer.forward(&x)?.shape(), vec![1, 2, 2, 5]);
    let mut parameters = vec![x.clone()];
    parameters.extend(layer.parameters());
    check_gradients(&parameters, || layer.forward(&x))
}

#[test]
fn overlapping_pooling_gradients() -> Result<()> {
    let x = Tensor::parameter(
        vec![1.0, 4.0, 3.0, 8.0, 10.0, 6.0, 7.0, 2.0, 9.0],
        vec![1, 1, 3, 3],
    )?;
    let maximum = MaxPool2d::new([2, 2], [1, 1], [0, 0])?;
    assert_eq!(maximum.forward(&x)?.data(), vec![10.0; 4]);
    check_gradients(std::slice::from_ref(&x), || maximum.forward(&x))?;
    let average = AvgPool2d::new([2, 2], [1, 1], [1, 1])?.count_include_pad(false);
    assert_eq!(average.forward(&x)?.shape(), vec![1, 1, 4, 4]);
    check_gradients(std::slice::from_ref(&x), || average.forward(&x))
}

#[test]
fn embedding_accumulates_repeated_token_gradients() -> Result<()> {
    let layer = Embedding::new(5, 3, &mut Rng::new(13))?;
    let output = layer.lookup(&[1, 1, 3])?;
    output.sum()?.backward()?;
    assert_eq!(
        layer.weight.grad().unwrap(),
        vec![
            0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0
        ]
    );
    let ids = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2])?;
    assert_eq!(layer.forward(&ids)?.shape(), vec![2, 2, 3]);
    assert!(layer.lookup(&[5]).is_err());
    assert!(layer.forward(&Tensor::new(vec![1.5], vec![1])?).is_err());
    Ok(())
}

#[test]
fn dropout_reproducibility_and_evaluation() -> Result<()> {
    let x = Tensor::parameter(vec![1.0; 64], vec![8, 8])?;
    let mut a = Dropout::new(0.5, 55)?;
    let b = Dropout::new(0.5, 55)?;
    let y = a.forward(&x)?;
    assert_eq!(y.data(), b.forward(&x)?.data());
    assert!(y.data().contains(&0.0));
    assert!(y.data().contains(&2.0));
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), y.data());
    a.eval();
    assert_eq!(a.forward(&x)?.data(), x.data());
    assert_eq!(Dropout::new(1.0, 0)?.forward(&x)?.data(), vec![0.0; 64]);
    assert!(Dropout::new(f64::NAN, 0).is_err());
    Ok(())
}

#[test]
fn sequential_names_flatten_and_mode_propagation() -> Result<()> {
    let mut model = Sequential::new()
        .add(Flatten::default())
        .add(Linear::new(4, 2, true, &mut Rng::new(0))?)
        .add(Dropout::new(0.5, 1)?);
    assert_eq!(
        model
            .named_parameters()
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>(),
        vec!["1.weight", "1.bias"]
    );
    let x = Tensor::ones(&[2, 1, 2, 2])?;
    model.eval();
    assert_eq!(model.forward(&x)?.data(), model.forward(&x)?.data());
    model.train();
    assert!(model.is_training());
    assert_eq!(model.forward(&x)?.shape(), vec![2, 2]);
    Ok(())
}

#[test]
fn causal_attention_gradients_and_future_mask() -> Result<()> {
    let q = Tensor::parameter(vec![0.3, -0.2, 0.5, 0.1], vec![2, 2])?;
    let k = Tensor::parameter(vec![0.2, 0.4, -0.5, 0.7], vec![2, 2])?;
    let v = Tensor::parameter(vec![0.8, -0.9, 0.4, 0.1], vec![2, 2])?;
    let y = scaled_dot_product_attention(&q, &k, &v, true)?;
    assert_eq!(&y.data()[..2], &v.data()[..2]);
    check_gradients(&[q.clone(), k.clone(), v.clone()], || {
        scaled_dot_product_attention(&q, &k, &v, true)
    })?;
    check_gradients(&[q.clone(), k.clone(), v.clone()], || {
        scaled_dot_product_attention(&q, &k, &v, false)
    })
}

#[test]
fn invalid_layer_configurations_are_errors() {
    let mut rng = Rng::new(0);
    assert!(Linear::new(0, 3, true, &mut rng).is_err());
    assert!(LayerNorm::new(2, 0.0).is_err());
    assert!(BatchNorm1d::new(2, 1e-5, -0.1).is_err());
    assert!(
        Conv2d::new(
            Conv2dConfig {
                groups: 0,
                ..Default::default()
            },
            &mut rng
        )
        .is_err()
    );
    assert!(MaxPool2d::new([0, 2], [1, 1], [0, 0]).is_err());
    assert!(AvgPool2d::new([2, 2], [1, 1], [2, 0]).is_err());
    assert!(Linear::new(usize::MAX, 1, false, &mut rng).is_err());
    assert!(Embedding::new(usize::MAX, 1, &mut rng).is_err());
    assert!(LayerNorm::new(usize::MAX, 1e-5).is_err());
    assert!(BatchNorm1d::new(usize::MAX, 1e-5, 0.1).is_err());
    assert!(
        Conv2d::new(
            Conv2dConfig {
                out_channels: usize::MAX,
                ..Default::default()
            },
            &mut rng
        )
        .is_err()
    );
}

#[test]
fn convolution_rejects_overflowing_output_before_allocation() -> Result<()> {
    let conv = Conv2d::new(
        Conv2dConfig {
            kernel_size: [1, 1],
            padding: [usize::MAX / 2, 0],
            ..Default::default()
        },
        &mut Rng::new(0),
    )?;
    assert!(conv.forward(&Tensor::ones(&[1, 1, 1, 1])?).is_err());
    Ok(())
}
