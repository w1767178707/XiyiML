use xiyiml::{
    Result, Tensor,
    nn::{self, Module, functional as f},
    optim::{Adafactor, Adam, Muon, Optimizer, ParameterGroup, Sgd},
    random::Rng,
};

fn two_groups(
    make: impl Fn(Tensor, f64) -> Result<Box<dyn Optimizer>>,
    momentums: Option<[f64; 2]>,
) -> Result<()> {
    let parameter = || Tensor::parameter(vec![1., -2., 3., 4.], [2, 2]);
    let actual = [parameter()?, parameter()?];
    let expected = [parameter()?, parameter()?];
    let rates = [0.007, 0.105];
    let mut combined = make(actual[0].clone(), 0.01)?;
    let decay = combined.parameter_groups()[0].weight_decay;
    combined.add_param_group(ParameterGroup::new(vec![actual[1].clone()], 0.01, decay)?)?;
    combined.apply_group_hyperparameters(&rates, momentums.as_ref().map(|m| m.as_slice()))?;
    let mut independent = [
        make(expected[0].clone(), rates[0])?,
        make(expected[1].clone(), rates[1])?,
    ];
    for (i, o) in independent.iter_mut().enumerate() {
        let m = momentums.map(|m| [m[i]]);
        o.apply_group_hyperparameters(&[rates[i]], m.as_ref().map(|a| a.as_slice()))?;
    }
    for gradient in [[0.4, -0.2, 0.05, 0.8], [-0.6, 0.3, 0.1, -0.2]] {
        for p in actual.iter().chain(&expected) {
            p.set_grad(gradient.to_vec())?;
        }
        combined.step()?;
        for index in 0..2 {
            independent[index].step()?;
            assert_eq!(actual[index].data(), expected[index].data());
        }
        assert_ne!(actual[0].data(), actual[1].data());
    }
    Ok(())
}

#[test]
fn optimizer_groups_match_separately_stepped_optimizers() -> Result<()> {
    two_groups(
        |p, lr| Ok(Box::new(Adam::new(vec![p], lr)?)),
        Some([0.2, 0.7]),
    )?;
    two_groups(
        |p, lr| Ok(Box::new(Sgd::new(vec![p], lr)?)),
        Some([0.2, 0.7]),
    )?;
    two_groups(|p, lr| Ok(Box::new(Muon::new(vec![p], lr)?)), None)?;
    two_groups(|p, lr| Ok(Box::new(Adafactor::new(vec![p], lr)?)), None)
}

#[test]
fn lazy_initialization_uses_restored_rng_for_weights() -> Result<()> {
    fn replay(first: &dyn Module, reference: &dyn Module, x: &Tensor) -> Result<()> {
        let target = reference.rng_states();
        assert_ne!(first.rng_states(), target);
        first.validate_rng_states(&target)?;
        first.load_rng_states(&target)?;
        assert_eq!(first.rng_states(), target);
        let y = first.forward(x)?;
        assert_eq!(y.data(), reference.forward(x)?.data());
        assert_ne!(first.rng_states(), target);
        assert_eq!(first.rng_states(), reference.rng_states());
        assert_eq!(
            first.parameters()[0].data(),
            reference.parameters()[0].data()
        );
        Ok(())
    }
    let x = Tensor::ones(&[2, 2])?;
    replay(
        &nn::LazyLinear::new(2, true, 13)?,
        &nn::LazyLinear::new(2, true, 97)?,
        &x,
    )?;
    macro_rules! conv {
        ($layer:ident, $rank:literal) => {{
            let config = nn::LazyConvConfig::new(2, [1; $rank]);
            let a = nn::$layer::new(config.clone(), 13)?;
            let b = nn::$layer::new(config, 97)?;
            replay(&a, &b, &Tensor::ones(&[2; $rank + 2])?)?;
        }};
    }
    conv!(LazyConv1d, 1);
    conv!(LazyConv2d, 2);
    conv!(LazyConv3d, 3);
    conv!(LazyConvTranspose1d, 1);
    conv!(LazyConvTranspose2d, 2);
    conv!(LazyConvTranspose3d, 3);
    Ok(())
}

#[test]
fn recurrent_dropout_replays_outputs_after_rng_restore() -> Result<()> {
    let config = nn::RecurrentConfig {
        num_layers: 2,
        dropout: 0.5,
        ..nn::RecurrentConfig::new(2, 4)
    };
    let x = Tensor::ones(&[3, 5, 2])?;
    let rnn = nn::Rnn::new(config.clone(), &mut Rng::new(13))?;
    let gru = nn::Gru::new(config, &mut Rng::new(13))?;
    for module in [&rnn as &dyn Module, &gru] {
        let initial = module.rng_states();
        let first = module.forward(&x)?.data();
        let consumed = module.rng_states();
        assert_ne!(consumed, initial);
        assert_ne!(module.forward(&x)?.data(), first);
        module.load_rng_states(&initial)?;
        assert_eq!(module.forward(&x)?.data(), first);
        assert_eq!(module.rng_states(), consumed);
    }
    Ok(())
}

#[test]
fn lazy_normalization_constructors_apply_epsilon_and_default_registration() -> Result<()> {
    fn run(module: &dyn Module, rank: usize, batch: bool) -> Result<()> {
        let mut shape = vec![1; rank + 2];
        shape[rank + 1] = 2;
        let x = Tensor::from_slice(&[2., 4.], &shape)?;
        assert_eq!(module.forward(&x)?.data(), [-0.5, 0.5]);
        assert_eq!(module.named_parameters().len(), if batch { 2 } else { 0 });
        assert_eq!(module.named_buffers().len(), if batch { 3 } else { 0 });
        Ok(())
    }
    run(&nn::LazyBatchNorm1d::new(3.)?, 1, true)?;
    run(&nn::LazyBatchNorm2d::new(3.)?, 2, true)?;
    run(&nn::LazyBatchNorm3d::new(3.)?, 3, true)?;
    run(&nn::LazyInstanceNorm1d::new(3.)?, 1, false)?;
    run(&nn::LazyInstanceNorm2d::new(3.)?, 2, false)?;
    run(&nn::LazyInstanceNorm3d::new(3.)?, 3, false)
}

#[test]
fn batch_norm_without_momentum_accumulates_batches() -> Result<()> {
    let two = nn::BatchNorm2d::with_momentum(1, 1e-5, None)?;
    let three = nn::BatchNorm3d::with_momentum(1, 1e-5, None)?;
    for (norm, shape) in [
        (&two as &dyn Module, vec![1, 1, 1, 2]),
        (&three, vec![1, 1, 1, 1, 2]),
    ] {
        for pair in [[1., 3.], [5., 7.]] {
            norm.forward(&Tensor::from_slice(&pair, &shape)?)?;
        }
        let state = norm.state_dict();
        assert_eq!(state["running_mean"].data(), [4.]);
        assert_eq!(state["running_var"].data(), [2.]);
        assert_eq!(state["num_batches_tracked"].data_i64()?, [2]);
    }
    Ok(())
}

#[test]
fn configured_convolution_preserves_groups_bias_stride_and_circular_padding() -> Result<()> {
    macro_rules! run {
        ($conv:ident,$rank:literal) => {{
            let mut xs = vec![1; $rank + 2];
            xs[1] = 2;
            xs[$rank + 1] = 3;
            let mut ws = vec![1; $rank + 2];
            ws[0] = 2;
            ws[$rank + 1] = 2;
            let x = Tensor::parameter(vec![1., 2., -1., 3., 4., 6.], xs)?;
            let w = Tensor::parameter(vec![2., -1., 0.5, 3.], ws)?;
            let b = Tensor::parameter(vec![1., -2.], [2])?;
            let mut padding = [[0, 0]; $rank];
            padding[$rank - 1] = [1, 0];
            let mut stride = [1; $rank];
            stride[$rank - 1] = 2;
            let opts = nn::ConfiguredConvOptions {
                stride,
                groups: 2,
                padding: nn::ConvPadding::Explicit(padding),
                padding_mode: nn::ConvPaddingMode::Circular,
                ..Default::default()
            };
            let y = f::$conv(&x, &w, Some(&b), opts)?;
            assert_eq!(y.data(), [-2., 6., 10., 18.]);
            y.sum()?.backward()?;
            assert_eq!(x.grad().unwrap(), [-1., 2., 1., 3., 0.5, 3.5]);
            assert_eq!(w.grad().unwrap(), [1., 0., 10., 9.]);
            assert_eq!(b.grad().unwrap(), [2., 2.]);
        }};
    }
    run!(conv1d_configured, 1);
    run!(conv2d_configured, 2);
    run!(conv3d_configured, 3);
    Ok(())
}

#[test]
fn fractional_pool_samples_select_expected_spatial_windows() -> Result<()> {
    let one_axis = [1i64, 2, 4];
    let other_axis = [1i64, 3, 4];
    let x = Tensor::from_slice(&(0..25).map(f64::from).collect::<Vec<_>>(), &[1, 1, 5, 5])?;
    let layer = nn::FractionalMaxPool2d::new([2; 2], nn::FractionalPoolOutput::Size([3; 2]), 5)?;
    let samples = Tensor::from_slice(&[0.4, 0.05], &[1, 1, 2])?;
    let (y, indices) = layer.forward_with_samples(&x, &samples)?;
    let mut expected = Vec::new();
    for h in one_axis {
        for w in other_axis {
            expected.push(h * 5 + w);
        }
    }
    assert_eq!(indices.data_i64()?, expected);
    assert_eq!(
        y.data(),
        expected.iter().map(|&i| i as f64).collect::<Vec<_>>()
    );
    let x = Tensor::from_slice(
        &(0..125).map(f64::from).collect::<Vec<_>>(),
        &[1, 1, 5, 5, 5],
    )?;
    let layer = nn::FractionalMaxPool3d::new([2; 3], nn::FractionalPoolOutput::Size([3; 3]), 5)?;
    let samples = Tensor::from_slice(&[0.4, 0.05, 0.4], &[1, 1, 3])?;
    let (y, indices) = layer.forward_with_samples(&x, &samples)?;
    expected.clear();
    for d in other_axis {
        for h in one_axis {
            for w in other_axis {
                expected.push((d * 5 + h) * 5 + w);
            }
        }
    }
    assert_eq!(indices.data_i64()?, expected);
    assert_eq!(
        y.data(),
        expected.iter().map(|&i| i as f64).collect::<Vec<_>>()
    );
    Ok(())
}
