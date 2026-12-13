use xiyiml::{
    Result, Tensor,
    func::functional_call,
    nn::{self, Module, Sequential},
    random::Rng,
    snn::{functional::fusion::*, layer::SeqToAnn},
};

fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    assert!(
        x.data()
            .into_iter()
            .zip(y.data())
            .all(|(a, b)| (a - b).abs() < 1e-10)
    );
}
fn input(shape: &[usize]) -> Result<Tensor> {
    let data = (0..shape.iter().product::<usize>())
        .map(|i| ((i * 11 % 37) as f64 - 18.) / 13.)
        .collect();
    Tensor::parameter(data, shape)
}
fn pair() -> Result<Sequential> {
    Ok(Sequential::new()
        .add(nn::Conv2d::new(
            nn::Conv2dConfig {
                in_channels: 2,
                out_channels: 4,
                kernel_size: [1; 2],
                groups: 2,
                bias: false,
                ..Default::default()
            },
            &mut Rng::new(1),
        )?)
        .add(nn::BatchNorm2d::new(4, 1e-5, 0.1)?))
}

#[test]
fn nested_pack_matches_flat_bn_parameters_and_input_gradients() -> Result<()> {
    let mut net = Sequential::new().add(pair()?);
    assert!(fuse_conv_bn_eval_modules(&mut net).is_err());
    let original = net.parameters();
    assert_eq!(pack_conv_bn_train_modules(&mut net)?, 1);
    assert_eq!(pack_conv_bn_train_modules(&mut net)?, 0);
    let x = input(&[3, 2, 2, 4, 5])?;
    let a = input(&[6, 2, 4, 5])?;
    let baseline = pair()?;
    let y = net.forward(&x)?;
    let v = baseline.forward(&a)?.reshape(&[3, 2, 4, 4, 5])?;
    close(&y, &v);
    for z in [&y, &v] {
        z.square()?.sum()?.backward()?;
    }
    assert_eq!(a.grad(), x.grad());
    for (u, b) in original.iter().zip(baseline.parameters()) {
        assert_eq!(u.grad(), b.grad());
    }
    net.eval();
    close(
        &net.forward(&x)?,
        &functional_call(&net, &net.state_dict(), &x, true)?,
    );
    Ok(())
}

#[test]
fn eval_fold_preserves_grouped_conv_and_temporal_1d_3d() -> Result<()> {
    let mut net = pair()?;
    let x = input(&[2, 2, 3, 3])?;
    net.forward(&x)?;
    net.eval();
    let y = net.forward(&x)?;
    assert_eq!(fuse_conv_bn_eval_modules(&mut net)?, 1);
    close(&net.forward(&x)?, &y);
    for rank in [1, 3] {
        let mut cfg = nn::ConvNdConfig::new(2, 3, vec![1; rank]);
        cfg.bias = false;
        let mut net = Sequential::new().add(SeqToAnn::new(nn::ConvNd::new(cfg, &mut Rng::new(4))?));
        if rank == 1 {
            net.push(SeqToAnn::new(nn::BatchNorm1d::new(3, 1e-5, 0.1)?));
        } else {
            net.push(SeqToAnn::new(nn::BatchNorm3d::new(3, 1e-5, 0.1)?));
        }
        let x = input(&vec![2; rank + 3])?;
        net.forward(&x)?;
        net.eval();
        assert!(pack_conv_bn_train_modules(&mut net).is_err());
        let y = net.forward(&x)?;
        assert_eq!(fuse_conv_bn_eval_modules(&mut net)?, 1);
        close(&net.forward(&x)?, &y);
    }
    Ok(())
}

#[test]
fn invalid_pair_leaves_earlier_pairs_intact() -> Result<()> {
    let mut net = pair()?
        .add(nn::Conv2d::new(
            nn::Conv2dConfig::default(),
            &mut Rng::new(3),
        )?)
        .add(nn::BatchNorm2d::new(3, 1e-5, 0.1)?);
    net.eval();
    assert!(fuse_conv_bn_eval_modules(&mut net).is_err());
    assert!(net.get_as::<nn::BatchNorm2d>(1).is_some());
    Ok(())
}
