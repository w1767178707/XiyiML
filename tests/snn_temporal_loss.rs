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

#[test]
fn soft_targets_share_time_and_backpropagate_to_the_teacher() -> Result<()> {
    use xiyiml::loss::cross_entropy_soft_targets;
    // Non-symmetric logits and different probabilities at each site distinguish
    // broadcasting across time from broadcasting across batch or spatial axes.
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..24).map(|k| (k * 7 % 13) as f64 / 3.).collect(),
            [3, 2, 2, 2],
            dtype,
        )?;
        let p = Tensor::new_with_dtype(
            vec![0.2, 0.6, 0.8, 0.4, 0.7, 0.1, 0.3, 0.9],
            [2, 2, 2],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        p.set_requires_grad(true)?;
        let mut losses = vec![];
        for i in 0..3 {
            let frame = x.narrow(0, i, 1)?.squeeze(Some(0))?;
            losses.push(cross_entropy_soft_targets(&frame, &p, &Default::default())?);
        }
        let reference = Tensor::stack(&losses, 0)?.mean()?;
        reference.backward()?;
        let dx = x.grad().unwrap();
        let dp = p.grad().unwrap();
        for (loss, input) in [
            (TemporalCrossEntropy::TimeFirst, x.clone()),
            (TemporalCrossEntropy::BatchFirst, x.transpose(0, 1)?),
        ] {
            x.zero_grad();
            p.zero_grad();
            let y = loss.forward(&input, &p)?;
            assert!((y.item()? - reference.item()?).abs() < 1e-6);
            y.backward()?;
            for (a, b) in x
                .grad()
                .unwrap()
                .iter()
                .zip(&dx)
                .chain(p.grad().unwrap().iter().zip(&dp))
            {
                assert!((a - b).abs() < 1e-6);
            }
            assert!(loss.forward(&input, &x).is_err());
            assert!(loss.forward(&input, &Tensor::zeros(&[2, 1, 2])?).is_err());
        }
    }
    let x = Tensor::full(&[3, 2, 2], 0., DType::F16)?;
    let p = Tensor::full(&[2, 2], 0.5, DType::F32)?;
    let y = TemporalCrossEntropy::TimeFirst.forward(&x, &p)?;
    assert_eq!(y.dtype(), DType::F32);
    assert!((y.item()? - std::f64::consts::LN_2).abs() < 1e-6);
    Ok(())
}

#[test]
fn redundant_codes_preserve_all_label_axes() -> Result<()> {
    use xiyiml::snn::functional::{redundant_one_hot, redundant_one_hot_with_dtype};
    let labels = Tensor::from_i64(vec![0, 1], [1, 2])?;
    let y = redundant_one_hot_with_dtype(&labels, 2, 2, DType::F32)?;
    assert_eq!(y.shape(), [1, 2, 4]);
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!(y.data(), [1., 1., 0., 0., 0., 0., 1., 1.]);
    assert_eq!(redundant_one_hot(&labels, 2, 2)?.dtype(), DType::F64);
    assert!(redundant_one_hot_with_dtype(&labels, 2, 2, DType::Bool).is_err());
    Ok(())
}

#[test]
fn shared_soft_targets_match_expanded_loss_and_cross_derivatives() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..30).map(|i| (i * 19 % 31) as f64 / 8. - 2.).collect(),
            [5, 2, 3],
            dtype,
        )?;
        // Include a row with non-unit mass. Differentiating with respect to
        // the targets must also retain the x-dependent log-normalizer.
        let p = Tensor::new_with_dtype(vec![0.2, 0.3, 0.5, 0.25, 0., 0.5], [2, 3], dtype)?;
        x.set_requires_grad(true)?;
        p.set_requires_grad(true)?;
        let derivatives = |loss: Tensor| -> Result<Vec<Tensor>> {
            let mut g = loss.gradients(&[x.clone(), p.clone()], None, true)?;
            let objective = g[0]
                .mul(&x.detach())?
                .sum()?
                .add(&g[1].mul(&p.detach())?.sum()?)?;
            g.extend(objective.gradients(&[x.clone(), p.clone()], None, false)?);
            g.push(loss);
            Ok(g)
        };
        let dense = xiyiml::loss::cross_entropy_soft_targets(
            &x.reshape(&[10, 3])?,
            &p.unsqueeze(0)?.expand(&[5, 2, 3])?.reshape(&[10, 3])?,
            &Default::default(),
        )?;
        let expected = derivatives(dense)?;
        for (layout, logits) in [
            (TemporalCrossEntropy::TimeFirst, x.clone()),
            (TemporalCrossEntropy::BatchFirst, x.transpose(0, 1)?),
        ] {
            let actual = derivatives(layout.forward(&logits, &p)?)?;
            let tol = if dtype == DType::F32 { 1e-6 } else { 1e-12 };
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!(a.shape(), e.shape());
                for (v, w) in a.data().iter().zip(e.data()) {
                    assert!((v - w).abs() < tol, "{v} vs {w}");
                }
            }
        }
    }
    Ok(())
}
