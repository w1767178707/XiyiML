use xiyiml::{
    DType, Result, Tensor,
    data::TensorDataset,
    func,
    loss::{BinaryCrossEntropyOptions, CrossEntropyOptions, Reduction},
    nn::{
        BceLoss, BceWithLogitsLoss, Criterion, CrossEntropyLoss, HingeEmbeddingLoss, HuberLoss,
        KlDivLoss, L1Loss, Linear, Module, MseLoss, MultiLabelSoftMarginLoss, NllLoss,
        PoissonNllLoss, SmoothL1Loss, SoftMarginLoss,
    },
    optim::Adam,
    random::Rng,
    train::{FitOptions, TrainConfig, TrainingState, fit_with_options},
};

fn reference(key: &str) -> Vec<f64> {
    include_str!("fixtures/criterion_cpu.txt")
        .lines()
        .filter_map(|line| line.split_once('|'))
        .find(|(name, _)| *name == key)
        .unwrap_or_else(|| panic!("missing {key}"))
        .1
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn criterion(name: &str, reduction: Reduction, dtype: DType) -> Result<Box<dyn Criterion>> {
    let class = || Tensor::new_with_dtype(vec![0.5, 1.5, 2.0], vec![3], dtype);
    let rows = || Tensor::new_with_dtype(vec![0.5, 1.25], vec![2, 1], dtype);
    Ok(match name {
        "mse" => Box::new(MseLoss { reduction }),
        "l1" => Box::new(L1Loss { reduction }),
        "smooth" => Box::new(SmoothL1Loss {
            beta: 0.5,
            reduction,
        }),
        "huber" => Box::new(HuberLoss {
            delta: 0.75,
            reduction,
        }),
        "bce" => Box::new(BceLoss {
            weight: Some(rows()?),
            reduction,
        }),
        "logits" => Box::new(BceWithLogitsLoss {
            options: BinaryCrossEntropyOptions {
                weight: Some(rows()?),
                pos_weight: Some(class()?),
                reduction,
            },
        }),
        "multi" => Box::new(MultiLabelSoftMarginLoss {
            weight: Some(class()?),
            reduction,
        }),
        "nll" => Box::new(NllLoss::new(Some(class()?.data()), Some(-100), reduction)),
        "class" | "prob" => Box::new(CrossEntropyLoss {
            options: CrossEntropyOptions {
                weight: Some(class()?.data()),
                label_smoothing: 0.2,
                reduction,
                ..Default::default()
            },
        }),
        "kl" => Box::new(KlDivLoss {
            log_target: true,
            reduction,
        }),
        "poisson" => Box::new(PoissonNllLoss {
            log_input: false,
            full: true,
            eps: 1e-5,
            reduction,
        }),
        "softmargin" => Box::new(SoftMarginLoss { reduction }),
        "hinge" => Box::new(HingeEmbeddingLoss {
            margin: 1.5,
            reduction,
        }),
        _ => unreachable!(),
    })
}

fn close(name: &str, actual: &[f64], expected: &[f64], dtype: DType) {
    let tol = if dtype == DType::F32 { 3e-6 } else { 1e-10 };
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{name}[{index}]: {a} vs {e}"
        );
    }
}

fn check_case(name: &str) -> Result<()> {
    for (dtype, label) in [(DType::F32, "float32"), (DType::F64, "float64")] {
        let values = |field| reference(&format!("{name}.{label}.{field}"));
        let x_shape: &[usize] = if name == "class" { &[2, 3, 2] } else { &[2, 3] };
        let x = Tensor::new_with_dtype(values("x"), x_shape.to_vec(), dtype)?;
        x.set_requires_grad(true)?;
        let regression = matches!(name, "mse" | "l1" | "huber" | "smooth");
        let indexed = matches!(name, "nll" | "class");
        let y = if indexed {
            Tensor::from_i64(
                values("y").into_iter().map(|v| v as i64).collect(),
                if name == "class" { vec![2, 2] } else { vec![2] },
            )?
        } else {
            Tensor::new_with_dtype(
                values("y"),
                if regression { vec![1, 3] } else { vec![2, 3] },
                dtype,
            )?
        };
        let target_grad = !indexed && !matches!(name, "softmargin" | "hinge");
        if target_grad {
            y.set_requires_grad(true)?;
        }
        let raw = criterion(name, Reduction::None, dtype)?.forward(&x, &y)?;
        let average = if name == "kl" {
            Reduction::BatchMean
        } else {
            Reduction::Mean
        };
        let mean = criterion(name, average, dtype)?.forward(&x, &y)?;
        let total = xiyiml::no_grad(|| criterion(name, Reduction::Sum, dtype)?.forward(&x, &y))?;
        let raw_shape: &[usize] = match name {
            "class" => &[2, 2],
            "nll" | "prob" | "multi" => &[2],
            _ => &[2, 3],
        };
        assert_eq!(raw.shape(), raw_shape, "{name}");
        assert_eq!(raw.dtype(), dtype);
        close(name, &raw.data(), &values("raw"), dtype);
        close(name, &mean.data(), &values("mean"), dtype);
        close(name, &total.data(), &values("sum"), dtype);
        let seed = Tensor::new_with_dtype(
            (0..raw.numel()).map(|i| i as f64 * 0.125 + 0.25).collect(),
            raw.shape(),
            dtype,
        )?;
        raw.mul(&seed)?.sum()?.add(&mean.scale(0.5)?)?.backward()?;
        close(name, &x.grad().unwrap(), &values("dx"), dtype);
        if target_grad {
            close(name, &y.grad().unwrap(), &values("dy"), dtype);
        }
    }
    Ok(())
}

#[test]
fn regression_modules_match_broadcasted_pytorch_values_and_both_gradients() -> Result<()> {
    for name in ["mse", "l1", "smooth", "huber"] {
        check_case(name)?;
    }
    Ok(())
}

#[test]
fn binary_and_multilabel_modules_match_pytorch_with_broadcast_weights() -> Result<()> {
    for name in ["bce", "logits", "multi"] {
        check_case(name)?;
    }
    Ok(())
}

#[test]
fn weighted_index_and_probability_modules_match_pytorch_gradients_and_reductions() -> Result<()> {
    for name in ["class", "prob", "nll"] {
        check_case(name)?;
    }
    Ok(())
}

#[test]
fn distribution_and_margin_modules_match_configured_pytorch_objectives() -> Result<()> {
    for name in ["kl", "poisson", "softmargin", "hinge"] {
        check_case(name)?;
    }
    Ok(())
}

#[test]
fn regression_modules_expose_broadcast_hessians_and_boundary_conventions() -> Result<()> {
    let x = Tensor::new(vec![-1.0, 0.25, 0.5], [1, 3])?;
    let y = Tensor::zeros(&[1])?;
    for (loss, diagonal) in [
        (
            &MseLoss {
                reduction: Reduction::Sum,
            } as &dyn Criterion,
            [2., 2., 2.],
        ),
        (
            &L1Loss {
                reduction: Reduction::Sum,
            },
            [0., 0., 0.],
        ),
        (
            &HuberLoss {
                delta: 0.5,
                reduction: Reduction::Sum,
            },
            [0., 1., 0.],
        ),
        (
            &SmoothL1Loss {
                beta: 0.5,
                reduction: Reduction::Sum,
            },
            [0., 2., 0.],
        ),
    ] {
        let h = func::hessian(
            |a| loss.forward(&a[0], &y),
            std::slice::from_ref(&x),
            &Default::default(),
        )?;
        assert_eq!(
            h[0][0].data(),
            [
                diagonal[0],
                0.,
                0.,
                0.,
                diagonal[1],
                0.,
                0.,
                0.,
                diagonal[2]
            ]
        );
    }
    let linear = SmoothL1Loss {
        beta: 0.,
        ..Default::default()
    }
    .forward(&x, &y)?;
    assert_eq!(linear.item()?, L1Loss::default().forward(&x, &y)?.item()?);
    Ok(())
}

#[test]
fn target_shapes_dtypes_invalid_parameters_and_noncontiguous_inputs() -> Result<()> {
    let logits = Tensor::new((0..12).map(f64::from).collect(), [3, 2, 2])?.transpose(0, 1)?;
    let y = Tensor::from_i64(vec![0, 1, 2, -100], [2, 2])?;
    let objective = CrossEntropyLoss::default();
    let actual = objective.forward(&logits, &y)?;
    let expected = objective.forward(&logits.contiguous(), &y)?;
    assert_eq!(actual.item()?, expected.item()?);
    assert!(objective.forward(&logits, &y.reshape(&[4])?).is_err());
    assert!(
        objective
            .forward(&logits, &y.to_dtype(DType::F32)?)
            .is_err()
    );
    assert!(NllLoss::default().forward(&logits, &logits).is_err());
    let probs = logits.softmax(1)?;
    assert!(
        CrossEntropyLoss {
            options: CrossEntropyOptions {
                ignore_index: Some(1),
                ..Default::default()
            }
        }
        .forward(&logits, &probs)
        .is_err()
    );
    let single = Tensor::new(vec![1., 2., 3.], [3])?;
    let ce = objective.forward(&single, &Tensor::from_i64(vec![2], [])?)?;
    assert!((ce.item()? - 0.4076059644443804).abs() < 1e-12);
    assert!(
        HuberLoss {
            delta: 0.,
            ..Default::default()
        }
        .forward(&single, &single)
        .is_err()
    );
    assert!(
        SmoothL1Loss {
            beta: -1.,
            ..Default::default()
        }
        .forward(&single, &single)
        .is_err()
    );
    assert!(
        MseLoss::default()
            .forward(&single, &Tensor::ones(&[4])?)
            .is_err()
    );
    assert!(
        BceLoss {
            weight: Some(Tensor::parameter(vec![1.], [1])?),
            ..Default::default()
        }
        .forward(&probs, &probs)
        .is_err()
    );
    Ok(())
}

#[test]
fn singular_target_gradients_match_pytorch_without_corrupting_input_gradients() -> Result<()> {
    let x = Tensor::parameter(vec![0., 1.], [2])?;
    let y = Tensor::parameter(vec![1., 0.], [2])?;
    let output = BceLoss {
        reduction: Reduction::Sum,
        ..Default::default()
    }
    .forward(&x, &y)?;
    assert_eq!(output.item()?, 200.);
    output.backward()?;
    let bound = 1.0 / f64::from(1e-12_f32);
    close(
        "BCE boundaries",
        &x.grad().unwrap(),
        &[-bound, bound],
        DType::F64,
    );
    assert_eq!(y.grad().unwrap(), [f64::INFINITY, f64::NEG_INFINITY]);
    for loss in [
        &KlDivLoss::default() as &dyn Criterion,
        &PoissonNllLoss {
            full: true,
            ..Default::default()
        },
    ] {
        let input = Tensor::parameter(vec![0.4, 0.7], [2])?;
        let target = Tensor::parameter(vec![0., 1.], [2])?;
        loss.forward(&input, &target)?.backward()?;
        assert!(target.grad().unwrap()[0].is_nan());
        assert!(input.grad().unwrap().iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn trainer_accepts_criterion_adapter_and_integer_labels() -> Result<()> {
    let mut model = Linear::new(1, 2, true, &mut Rng::new(4))?;
    let mut opt = Adam::new(model.parameters(), 0.1)?;
    let dataset = TensorDataset::new(
        Tensor::new(vec![-2., -1., 1., 2.], [4, 1])?,
        Tensor::from_i64(vec![0, 0, 1, 1], [4])?,
    )?;
    let loss: Box<dyn Criterion> = Box::new(CrossEntropyLoss::default());
    let initial = loss
        .forward(&model.forward(dataset.inputs())?, dataset.targets())?
        .item()?;
    let cfg = TrainConfig {
        epochs: 16,
        batch_size: 4,
        shuffle: false,
        restore_best: false,
        ..Default::default()
    };
    fit_with_options(
        &mut model,
        &mut opt,
        &dataset,
        None,
        &mut loss.as_loss_fn(),
        &cfg,
        &mut FitOptions::new(&mut TrainingState::default()),
    )?;
    let final_loss = loss
        .forward(&model.forward(dataset.inputs())?, dataset.targets())?
        .item()?;
    assert!(final_loss < initial * 0.5);
    Ok(())
}

#[test]
fn fused_mse_matches_composed_rounding_for_scalar_and_functional_backpropagation() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            vec![0.01, -0.18, 4.91, 15.72, -0.13, 2.11, -2.6],
            vec![7],
            dtype,
        )?;
        let y = Tensor::new_with_dtype(
            vec![0.3, -0.79, -6.1, 15.71, 1.93, -0.18, 3.4],
            vec![7],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        y.set_requires_grad(true)?;
        let seed = Tensor::full(&[], 0.731, dtype)?;
        let expected = x.sub(&y)?.powf(2.0)?.mean()?;
        let actual = xiyiml::loss::mse(&x, &y)?;
        assert_eq!(expected.data(), actual.data());
        assert!(actual.graph_node_count() < expected.graph_node_count());
        let args = [x.clone(), y.clone()];
        for graph in [false, true] {
            let ref_grad = expected.gradients(&args, Some(&seed), graph)?;
            let grad = actual.gradients(&args, Some(&seed), graph)?;
            for (a, b) in grad.iter().zip(&ref_grad) {
                assert_eq!(a.data(), b.data(), "{dtype:?} functional graph={graph}");
            }
            if graph {
                let grad_sum = grad[0].sum()?;
                let expected_sum = ref_grad[0].sum()?;
                let h = grad_sum.gradients(&args, None, false)?;
                let expected_h = expected_sum.gradients(&args, None, false)?;
                assert_eq!(h[0].data(), expected_h[0].data());
                assert_eq!(h[1].data(), expected_h[1].data());
            }
        }
        expected.backward_with_grad(&seed.data())?;
        let reference = [x.grad(), y.grad()];
        x.zero_grad();
        y.zero_grad();
        actual.backward_with_grad(&seed.data())?;
        assert_eq!([x.grad(), y.grad()], reference);
        let view = x.narrow(0, 1, 4)?;
        let target = y.narrow(0, 2, 4)?;
        assert_eq!(
            xiyiml::loss::mse(&view, &target)?.data(),
            view.sub(&target)?.powf(2.)?.mean()?.data()
        );
    }
    Ok(())
}

#[test]
fn fused_mse_preserves_finite_overflow_empty_aliases_and_stale_targets() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let empty = Tensor::full(&[0, 2], 0., dtype)?;
        empty.set_requires_grad(true)?;
        let value = xiyiml::loss::mse(&empty, &empty)?;
        assert!(value.item()?.is_nan());
        value.backward()?;
        assert_eq!(empty.grad(), Some(vec![]));
        let x = Tensor::full(&[3], 1., dtype)?;
        x.set_requires_grad(true)?;
        let target = Tensor::full(&[3], 0.3, dtype)?;
        let value = xiyiml::loss::mse(&x, &target)?;
        target.assign(&[1.; 3])?;
        assert!(value.backward().is_err());
        assert!(x.grad().is_none());
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(xiyiml::loss::mse(&Tensor::full(&[3], bad, dtype)?, &target).is_err());
        }
        let out = xiyiml::loss::mse(&x, &x)?;
        out.backward()?;
        assert_eq!(x.grad(), Some(vec![0.; 3]));
        let large = Tensor::full(&[2], if dtype == DType::F32 { 1e30 } else { 1e200 }, dtype)?;
        assert!(
            xiyiml::loss::mse(&large, &x.narrow(0, 0, 2)?)?
                .item()?
                .is_infinite()
        );
    }
    let large = Tensor::full(&[4], 8e153, DType::F64)?;
    let zero = large.zeros_like()?;
    let expected = large.powf(2.)?.mean()?.item()?;
    assert!(expected.is_finite());
    assert_eq!(xiyiml::loss::mse(&large, &zero)?.item()?, expected);
    Ok(())
}

#[test]
fn mse_reuses_only_dead_adjoint_storage_across_training_batches() -> Result<()> {
    use xiyiml::{DType, Tensor, loss};
    for kind in [DType::F32, DType::F64] {
        let x = Tensor::full(&[65536], 2., kind)?;
        x.set_requires_grad(true)?;
        let output = x.scale(2.)?;
        output.retain_grad();
        let y = Tensor::full(&[65536], 3., kind)?;
        let objective = loss::mse(&output, &y)?;
        objective.backward()?;
        let expected = vec![2. / 65536.; 65536];
        assert_eq!(output.grad().as_deref(), Some(expected.as_slice()));
        for (width, target) in [(65536, 7.), (65537, 3.), (65536, -2.)] {
            let input = Tensor::full(&[width], 1., kind)?;
            input.set_requires_grad(true)?;
            let target = Tensor::full(&[width], target, kind)?;
            loss::mse(&input.scale(3.)?, &target)?.backward()?;
            let g = input.grad().unwrap();
            let value = (2. / width as f64) * (3. - target.data()[0]) * 3.;
            assert!(g.iter().all(|&v| (v - value).abs() < 1e-13));
        }
        assert_eq!(output.grad().as_deref(), Some(expected.as_slice()));
        x.zero_grad();
        objective.backward()?;
        assert!(x.grad().unwrap().iter().all(|&v| v == 4. / 65536.));
        y.assign(&vec![9.; 65536])?;
        assert!(objective.backward().is_err());
    }
    Ok(())
}
