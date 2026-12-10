use xiyiml::{
    DType, Result, Tensor,
    loss::{CtcOptions, Reduction, TripletDistanceOptions, TripletMarginOptions},
    nn::{
        CosineEmbeddingLoss, Criterion, CtcLoss, GaussianNllLoss, MarginRankingLoss,
        MultiLabelMarginLoss, MultiMarginLoss, TripletMarginLoss, TripletMarginWithDistanceLoss,
    },
    no_grad,
};

fn reference(key: &str) -> Vec<f64> {
    include_str!("fixtures/structured_losses_cpu.txt")
        .lines()
        .filter_map(|line| line.split_once('|'))
        .find(|(k, _)| *k == key)
        .unwrap()
        .1
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}
fn close(key: &str, actual: &[f64], expected: &[f64], dtype: DType) {
    let tol = if dtype == DType::F32 { 2e-5 } else { 2e-10 };
    assert_eq!(actual.len(), expected.len(), "{key}");
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + y.abs()),
            "{key}[{i}]: {x} vs {y}"
        );
    }
}

fn verify(
    name: &str,
    shapes: &[&[usize]],
    tracked: usize,
    loss: impl Fn(&[Tensor], Reduction) -> Result<Tensor>,
) -> Result<()> {
    for (ty, dtype) in [("float32", DType::F32), ("float64", DType::F64)] {
        let key = |field: &str| format!("{name}.{ty}.{field}");
        let args = shapes
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let x = reference(&key(&format!("x{i}")));
                if i < tracked {
                    let t = Tensor::new_with_dtype(x, s.to_vec(), dtype)?;
                    t.set_requires_grad(true)?;
                    Ok(t)
                } else {
                    Tensor::from_i64(x.iter().map(|&v| v as i64).collect(), s.to_vec())
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let raw = loss(&args, Reduction::None)?;
        let mean = loss(&args, Reduction::Mean)?;
        let sum = no_grad(|| loss(&args, Reduction::Sum))?;
        for (field, actual) in [("raw", &raw), ("mean", &mean), ("sum", &sum)] {
            assert_eq!(actual.dtype(), dtype, "{name}");
            close(&key(field), &actual.data(), &reference(&key(field)), dtype);
        }
        let seed = Tensor::new_with_dtype(
            (1..=raw.numel()).map(|i| i as f64 / 4.0).collect(),
            raw.shape(),
            dtype,
        )?;
        let objective = raw.mul(&seed)?.sum()?.add(&mean)?;
        objective.backward()?;
        for (i, arg) in args[..tracked].iter().enumerate() {
            close(
                name,
                &arg.grad().unwrap(),
                &reference(&key(&format!("g{i}"))),
                dtype,
            );
        }
        if name == "gaussian" {
            let g = objective.gradients(&args, None, true)?;
            let mut terms = Tensor::full(&[], 0.0, dtype)?;
            for (i, d) in g.iter().enumerate() {
                terms = terms.add(&d.sum()?.scale((i + 1) as f64 / 3.0)?)?;
            }
            for (i, h) in terms.gradients(&args, None, false)?.iter().enumerate() {
                close(name, &h.data(), &reference(&key(&format!("h{i}"))), dtype);
            }
        }
    }
    Ok(())
}

#[test]
fn gaussian_variance_clamp_and_curvature_match_torch() -> Result<()> {
    verify("gaussian", &[&[2, 3], &[2, 3], &[2]], 3, |x, reduction| {
        GaussianNllLoss {
            eps: 0.125,
            full: true,
            reduction,
        }
        .forward(&x[0], &x[1], &x[2])
    })?;
    let (x, y) = (Tensor::ones(&[2, 3])?, Tensor::ones(&[2, 1])?);
    let config = GaussianNllLoss::default();
    assert_eq!(config.forward_with_variance(&x, &y, 1.0)?.item()?, 0.0);
    assert!(config.forward_with_variance(&x, &y, -1.0).is_err());
    Ok(())
}
#[test]
fn ranking_broadcast_and_cosine_targets_match_torch() -> Result<()> {
    verify("rank", &[&[2, 3], &[2, 1], &[1, 3]], 3, |x, reduction| {
        MarginRankingLoss {
            margin: 0.25,
            reduction,
        }
        .forward(&x[0], &x[1], &x[2])
    })?;
    verify("cos", &[&[2, 3], &[2, 3], &[2]], 2, |x, reduction| {
        CosineEmbeddingLoss {
            margin: -0.5,
            reduction,
        }
        .forward(&x[0], &x[1], &x[2])
    })?;
    let x = Tensor::parameter(vec![1., 0.], [2])?;
    let y = Tensor::new(vec![0., 1.], [2])?;
    CosineEmbeddingLoss::default()
        .forward(&x, &y, &Tensor::scalar(-1.0))?
        .backward()?;
    close(
        "cosine at margin",
        &x.grad().unwrap(),
        &[0., 1. / (1. + 1e-12)],
        DType::F64,
    );
    Ok(())
}
#[test]
fn triplets_and_reusable_custom_distance_match_torch() -> Result<()> {
    let sizes: &[&[usize]] = &[&[2, 3], &[2, 3], &[2, 3]];
    verify("triplet", sizes, 3, |x, reduction| {
        TripletMarginLoss {
            options: TripletMarginOptions {
                margin: 2.,
                swap: true,
                p: 3.,
                epsilon: 0.001,
                reduction,
            },
        }
        .forward(&x[0], &x[1], &x[2])
    })?;
    let distance = |a: &Tensor, b: &Tensor| a.sub(b)?.square()?.sum_dim(-1, false);
    verify("custom", sizes, 3, |x, reduction| {
        TripletMarginWithDistanceLoss {
            distance: Some(&distance),
            options: TripletDistanceOptions {
                margin: 2.,
                swap: true,
                reduction,
            },
        }
        .forward(&x[0], &x[1], &x[2])
    })?;
    // d(a,p)=2 and both negative distances are 1, so their VJPs split equally.
    let (a, p, n) = (
        Tensor::parameter(vec![0.], [1])?,
        Tensor::parameter(vec![2.], [1])?,
        Tensor::parameter(vec![1.], [1])?,
    );
    let loss = TripletMarginLoss {
        options: TripletMarginOptions {
            epsilon: 0.,
            swap: true,
            ..Default::default()
        },
    };
    loss.forward(&a, &p, &n)?.backward()?;
    assert_eq!(
        (a.grad(), p.grad(), n.grad()),
        (Some(vec![-0.5]), Some(vec![0.5]), Some(vec![0.]))
    );
    // A zero-valued hinge at equality has unit clamp_min slope.
    let n = Tensor::parameter(vec![3.], [1])?;
    TripletMarginLoss {
        options: TripletMarginOptions {
            epsilon: 0.,
            ..Default::default()
        },
    }
    .forward(&a, &p, &n)?
    .backward()?;
    assert_eq!(n.grad(), Some(vec![-1.]));
    Ok(())
}
#[test]
fn class_margin_modules_match_torch_with_tensor_targets() -> Result<()> {
    verify("multi", &[&[2, 3], &[2]], 1, |x, reduction| {
        MultiMarginLoss {
            p: 2,
            margin: 0.75,
            weight: Some(vec![-0.5, 1.5, 0.8]),
            reduction,
        }
        .forward(&x[0], &x[1])
    })?;
    verify("multilabel", &[&[2, 3], &[2, 3]], 1, |x, reduction| {
        MultiLabelMarginLoss { reduction }.forward(&x[0], &x[1])
    })?;
    let m = MultiMarginLoss {
        reduction: Reduction::None,
        ..Default::default()
    };
    let scores = Tensor::ones(&[1, 3])?;
    for shape in [vec![], vec![1]] {
        let targets = Tensor::from_i64(vec![1], shape.clone())?;
        assert_eq!(m.forward(&scores, &targets)?.shape(), shape);
    }
    assert!(
        m.forward(&scores, &Tensor::from_i64(vec![2], [1, 1])?)
            .is_err()
    );
    assert!(m.forward(&scores, &Tensor::scalar(1.0)).is_err());
    let empty = Tensor::zeros(&[0, usize::MAX])?;
    let no_classes = Tensor::from_i64(vec![], [0])?;
    assert_eq!(m.forward(&empty, &no_classes)?.shape(), [0]);
    let no_labels = Tensor::from_i64(vec![], [0, usize::MAX])?;
    let multilabel = MultiLabelMarginLoss {
        reduction: Reduction::None,
    };
    assert_eq!(multilabel.forward(&empty, &no_labels)?.shape(), [0]);
    Ok(())
}
#[test]
fn ctc_tensor_layouts_and_sequence_gradients_match_torch() -> Result<()> {
    verify(
        "ctc",
        &[&[5, 2, 3], &[2, 2], &[2], &[2]],
        1,
        |x, reduction| {
            let m = CtcLoss {
                options: CtcOptions {
                    reduction,
                    ..Default::default()
                },
            };
            let padded = m.forward(&x[0], &x[1], &x[2], &x[3])?;
            let concatenated = Tensor::from_i64(vec![1, 1, 2], [3])?;
            assert_eq!(
                padded.data(),
                m.forward(&x[0], &concatenated, &x[2], &x[3])?.data()
            );
            assert_eq!(
                padded.data(),
                no_grad(|| m.forward(&x[0], &x[1], &x[2], &x[3]))?.data()
            );
            Ok(padded)
        },
    )
}
#[test]
fn unbatched_ctc_impossible_sequences_and_invalid_lengths() -> Result<()> {
    let logits = Tensor::parameter(vec![0., 1., 2., -1., 0., 1.], [2, 3])?;
    let probs = logits.log_softmax(1)?;
    let target = Tensor::from_i64(vec![2, 2], [2])?;
    let scalar = |n| Tensor::from_i64(vec![n], vec![]);
    let m = CtcLoss {
        options: CtcOptions {
            reduction: Reduction::None,
            zero_infinity: true,
            ..Default::default()
        },
    };
    let impossible = m.forward(&probs, &target, &scalar(2)?, &scalar(2)?)?;
    assert!(impossible.shape().is_empty());
    assert_eq!(impossible.item()?, 0.);
    impossible.backward()?;
    assert_eq!(logits.grad(), Some(vec![0.; 6]));
    assert!(
        m.forward(&probs, &target, &scalar(3)?, &scalar(2)?)
            .is_err()
    );
    assert!(
        m.forward(&probs, &target, &scalar(2)?, &scalar(-1)?)
            .is_err()
    );
    assert!(
        m.forward(&probs, &target, &scalar(2)?, &scalar(1)?)
            .is_err()
    );
    let empty = Tensor::from_i64(vec![], [1, 0])?;
    let loss = m.forward(&probs, &empty, &scalar(2)?, &scalar(0)?)?;
    close(
        "blank path",
        &loss.data(),
        &[-probs.value_f64(0)? - probs.value_f64(3)?],
        DType::F64,
    );
    Ok(())
}

#[test]
fn ctc_negative_infinite_emissions_and_unreachable_prefixes() -> Result<()> {
    let x = Tensor::parameter(
        vec![-0.7, -0.7, f64::NEG_INFINITY, -0.7, -0.7, f64::NEG_INFINITY],
        [2, 3],
    )?;
    let length = |n| Tensor::from_i64(vec![n], [1]);
    let value = CtcLoss::default().forward(&x, &length(1)?, &length(2)?, &length(1)?)?;
    assert!(value.item()?.is_finite());
    value.backward()?;
    let dx = x.grad().unwrap();
    assert!(dx[2].is_nan() && dx[5].is_nan() && dx[0].is_finite() && dx[1].is_finite());
    x.zero_grad();
    let target = Tensor::from_i64(vec![1, 1], [2])?;
    let impossible = CtcLoss::default().forward(&x, &target, &length(1)?, &length(2)?)?;
    assert_eq!(impossible.item()?, f64::INFINITY);
    impossible.backward()?;
    let dx = x.grad().unwrap();
    assert!(dx[..3].iter().all(|x| x.is_nan()));
    assert_eq!(dx[3..], [0., 0., 0.]);
    Ok(())
}
