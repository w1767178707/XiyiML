use xiyiml::{
    DType, Result, Tensor,
    data::TensorDataset,
    nn::{Criterion, Linear, Module, Sequential},
    optim::Adam,
    random::Rng,
    snn::{Neuron, NeuronConfig, SpikingLayer, TemporalCrossEntropy},
    train::{FitOptions, TrainConfig, fit_with_options},
};

#[test]
fn temporal_loss_and_two_derivatives_match_spikingjelly() -> Result<()> {
    let fixture = include_str!("fixtures/snn_temporal.tsv");
    for (dtype, name) in [(DType::F32, "float32"), (DType::F64, "float64")] {
        for spatial in [false, true] {
            let shape: &[usize] = if spatial {
                &[3, 2, 4, 2, 2]
            } else {
                &[3, 2, 4]
            };
            let labels = if spatial {
                Tensor::from_i64(vec![0, -100, 1, 2, 3, 0, -100, 1], [2, 2, 2])?
            } else {
                Tensor::from_i64(vec![1, 3], [2])?
            };
            let vals = (0..shape.iter().product())
                .map(|i: usize| (((i * 29 % 43) as f64) - 21.) / 8.)
                .collect();
            let x = Tensor::new_with_dtype(vals, shape.to_vec(), dtype)?;
            x.set_requires_grad(true)?;
            for layout in [
                TemporalCrossEntropy::TimeFirst,
                TemporalCrossEntropy::BatchFirst,
            ] {
                let input = match layout {
                    TemporalCrossEntropy::TimeFirst => x.clone(),
                    TemporalCrossEntropy::BatchFirst => x.transpose(0, 1)?,
                };
                let loss = layout.forward(&input, &labels)?;
                let g = loss
                    .gradients(std::slice::from_ref(&x), None, true)?
                    .remove(0);
                let h = g
                    .mul(&x.detach())?
                    .sum()?
                    .gradients(std::slice::from_ref(&x), None, false)?
                    .remove(0);
                for (key, actual) in [
                    ("loss", loss.data()),
                    ("gradient", g.data()),
                    ("hvp", h.data()),
                ] {
                    let prefix = format!("{name}\t{}\t{key}\t", usize::from(spatial));
                    let expected = fixture
                        .lines()
                        .find_map(|l| l.strip_prefix(&prefix))
                        .unwrap();
                    let expected: Vec<f64> =
                        expected.split(',').map(|s| s.parse().unwrap()).collect();
                    assert_eq!(actual.len(), expected.len());
                    for (a, b) in actual.iter().zip(expected) {
                        let tol = if dtype == DType::F64 { 2e-14 } else { 3e-7 };
                        assert!((a - b).abs() <= tol, "{prefix}actual {a}, reference {b}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn temporal_loss_validates_axes_and_ignored_labels() -> Result<()> {
    let ce = TemporalCrossEntropy::default();
    let x = Tensor::parameter(vec![1., -1., -2., 2.], [1, 2, 2])?;
    let ignored = ce.forward(&x, &Tensor::from_i64(vec![-100], [1])?)?;
    assert!(ignored.item()?.is_nan());
    ignored.backward()?;
    assert_eq!(x.grad().unwrap(), [0.; 4]);
    for target in [
        Tensor::scalar(0.),
        Tensor::from_i64(vec![0], [])?,
        Tensor::from_i64(vec![-1], [1])?,
        Tensor::from_i64(vec![2], [1])?,
        Tensor::from_i64(vec![9_007_199_254_740_993], [1])?,
    ] {
        assert!(ce.forward(&x, &target).is_err());
    }
    let labels = Tensor::from_i64(vec![0], [1])?;
    assert!(ce.forward(&Tensor::zeros(&[1, 0, 2])?, &labels).is_err());
    assert!(ce.forward(&Tensor::zeros(&[1, 2])?, &labels).is_err());
    Ok(())
}

#[test]
fn fully_masked_loss_obeys_the_same_autocast_policy() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let x = Tensor::full(&[2, 3, 4], 0.5, dtype)?;
        x.set_requires_grad(true)?;
        let ignored = Tensor::from_i64(vec![-100, -100], [2])?;
        let labels = Tensor::from_i64(vec![0, 3], [2])?;
        let ce = TemporalCrossEntropy::default();
        assert_eq!(ce.forward(&x, &ignored)?.dtype(), dtype);
        xiyiml::amp::autocast_value(Default::default(), || -> Result<()> {
            assert_eq!(ce.forward(&x, &labels)?.dtype(), DType::F32);
            let y = ce.forward(&x, &ignored)?;
            assert_eq!(y.dtype(), DType::F32);
            assert!(y.item()?.is_nan());
            y.backward()?;
            assert_eq!(x.grad().unwrap(), vec![0.; x.numel()]);
            Ok(())
        })??;
    }
    Ok(())
}

#[test]
fn minibatch_trainer_updates_plif_and_readout_using_temporal_loss() -> Result<()> {
    let mut rng = Rng::new(12);
    let spiking = Neuron::parametric_lif(2., true, NeuronConfig::default(), DType::F64)?;
    let decay = spiking.w().unwrap().clone();
    let linear = Linear::new(2, 2, true, &mut rng)?;
    let weight = linear.weight.clone();
    let mut net = Sequential::new()
        .add(SpikingLayer::sequence(spiking))
        .add(linear);
    let before = (decay.data(), weight.data());
    let dataset = TensorDataset::new(
        Tensor::new(
            vec![3., 0., 2., 0., 3., 1., 0., 3., 1., 3., 0., 2.],
            [2, 3, 2],
        )?,
        Tensor::from_i64(vec![0, 1], [2])?,
    )?;
    let mut optimizer = Adam::new(net.trainable_parameters()?, 0.01)?;
    fit_with_options(
        &mut net,
        &mut optimizer,
        &dataset,
        None,
        &mut TemporalCrossEntropy::default().as_loss_fn(),
        &TrainConfig {
            epochs: 2,
            batch_size: 2,
            ..Default::default()
        },
        &mut FitOptions::new(&mut Default::default()),
    )?;
    assert_ne!(decay.data(), before.0);
    assert_ne!(weight.data(), before.1);
    Ok(())
}
