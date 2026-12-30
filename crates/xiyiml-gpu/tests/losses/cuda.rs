pub(super) fn reference(name: &str) -> (Vec<usize>, Vec<Real>) {
    let mut row = DATA
        .lines()
        .find(|s| s.split('\t').next() == Some(name))
        .unwrap_or_else(|| panic!("missing fixture {name}"))
        .split('\t')
        .skip(1);
    let shape = row
        .next()
        .unwrap()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let data = row
        .next()
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    (shape, data)
}

pub(super) fn check(name: &str, x: &GpuTensor) -> Result<()> {
    let (shape, values) = reference(name);
    assert_eq!(x.shape(), shape, "{name}");
    let actual = x.to_cpu()?.data();
    assert_eq!(actual.len(), values.len());
    for (i, (a, b)) in actual.into_iter().zip(values).enumerate() {
        let b = widen(b);
        assert!(
            a == b
                || (a.is_nan() && b.is_nan())
                || (a - b).abs() <= TOL * (1. + b.abs()) && b.is_finite(),
            "{name}[{i}]: GPU {a}, CUDA {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn cuda_loss_values_and_all_model_gradients() -> Result<()> {
    use Reduction::{BatchMean, Mean, Sum};
    let gpu = Gpu::new()?;
    let input = |key: &str| {
        let (shape, data) = reference(key);
        upload(&gpu, data, shape)
    };
    let case = |key: &str, op: &dyn Fn() -> Result<Objective>| -> Result<()> {
        let before = gpu.transfer_stats();
        let (value, grad) = op()?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!((stats.downloaded_bytes, stats.waits), (0, 0), "{key}");
        assert_eq!(
            stats.submissions, 1,
            "{key} should use a single device submission"
        );
        check(key, &value)?;
        let expected = DATA
            .lines()
            .filter(|l| l.starts_with(&format!("{key}.")))
            .count();
        assert_eq!(grad.len(), expected, "{key}");
        for (i, g) in grad.iter().enumerate() {
            check(&format!("{key}.{i}"), g)?;
        }
        Ok(())
    };
    let x = input("x")?;
    let y = input("y")?;
    let sign = input("sign")?;
    let w = input("w")?;
    let pos = input("pos")?;
    let prob = input("prob")?;
    let var = input("var")?;
    case("mse", &|| mse_with_reduction(&x, &y, Mean))?;
    let huge = input("huge")?;
    let zeros = huge.scale(0.)?;
    case("mse_overflow", &|| mse_with_reduction(&huge, &zeros, Mean))?;
    case("mae", &|| mae_with_reduction(&x, &y, Reduction::None))?;
    case("smooth", &|| smooth_l1_loss(&x, &y, 0.6, Sum))?;
    case("huber", &|| huber_loss(&x, &y, 0.8, Mean))?;
    case("bce", &|| {
        binary_cross_entropy(&prob, &y, Some(&w), Reduction::None)
    })?;
    case("logits", &|| {
        binary_cross_entropy_with_logits(&x, &y, Some(&w), Some(&pos), Mean)
    })?;
    case("multi_soft", &|| {
        multilabel_soft_margin_loss(&x, &y, Some(&w), Reduction::None)
    })?;
    case("kl", &|| kl_div(&x, &y, false, BatchMean))?;
    case("kl_log", &|| kl_div(&x, &y, true, Sum))?;
    case("poisson", &|| {
        poisson_nll_loss(&x, &y, true, false, 1e-8, Mean)
    })?;
    let counts = sign.affine(1., 2.)?;
    case("poisson_full", &|| {
        poisson_nll_loss(&prob, &counts, false, true, 0.2, Mean)
    })?;
    case("gaussian", &|| {
        gaussian_nll_loss(&x, &y, &var, true, 0.25, Mean)
    })?;
    case("soft_margin", &|| soft_margin_loss(&x, &sign, Mean))?;
    case("hinge", &|| hinge_embedding_loss(&x, &sign, 1., Mean))?;
    case("ranking", &|| {
        margin_ranking_loss(&x, &prob, &sign, 0.4, Mean)
    })?;

    let z = input("z")?;
    let soft = input("soft")?;
    let hard = ClassTargets::new(&gpu, &[2, -100, 1, 0], 3, Some(-100))?;
    let ignored = ClassTargets::new(&gpu, &[-100, -100], 3, Some(-100))?;
    let classes = ClassTargets::new(&gpu, &[2, 0], 3, None)?;
    let weighted = ClassOptions {
        weight: Some(&w),
        label_smoothing: 0.17,
        reduction: Mean,
    };
    case("ce", &|| cross_entropy(&z, &hard, &weighted))?;
    case("ce_none", &|| {
        cross_entropy(
            &z,
            &hard,
            &ClassOptions {
                reduction: Reduction::None,
                ..Default::default()
            },
        )
    })?;
    case("soft_ce", &|| {
        cross_entropy_soft_targets(
            &z,
            &soft,
            &ClassOptions {
                label_smoothing: 0.23,
                ..weighted
            },
        )
    })?;
    case("nll", &|| nll_loss(&z, &hard, Some(&w), Mean))?;
    case("ignored", &|| {
        cross_entropy(&x, &ignored, &ClassOptions::default())
    })?;
    let zero_w = input("zero_w")?;
    let only_zero = ClassTargets::new(&gpu, &[1, -100], 3, Some(-100))?;
    case("ce_zero", &|| {
        cross_entropy(
            &x,
            &only_zero,
            &ClassOptions {
                weight: Some(&zero_w),
                ..Default::default()
            },
        )
    })?;
    case("nll_zero", &|| {
        nll_loss(&x, &only_zero, Some(&zero_w), Mean)
    })?;
    let vector = input("vector")?;
    let one = ClassTargets::new(&gpu, &[1], 3, None)?;
    case("unbatched", &|| {
        cross_entropy(
            &vector,
            &one,
            &ClassOptions {
                reduction: Reduction::None,
                ..Default::default()
            },
        )
    })?;
    case("multi", &|| {
        multi_margin_loss(&x, &classes, 2, 1.5, Some(&w), Mean)
    })?;
    case("multi_label", &|| {
        multilabel_margin_loss(&x, &[2, 1, -1, 0, -1, -1], Mean)
    })?;
    let proj = input("proj")?;
    let bias = input("bias")?;
    case("linear", &|| {
        linear_cross_entropy(&x, &proj, Some(&bias), &classes, &ClassOptions::default())
    })?;
    let spatial_weight = input("spatial_weight")?;
    case("linear_soft", &|| {
        linear_cross_entropy_soft_targets(&x, &spatial_weight, None, &soft, &weighted)
    })?;
    let cos = input("cos_labels")?;
    let negative = input("negative")?;
    case("cosine", &|| {
        cosine_embedding_loss(&x, &prob, &cos, -0.4, Mean)
    })?;
    case("triplet", &|| {
        triplet_margin_loss(
            &x,
            &prob,
            &negative,
            &TripletMarginOptions {
                p: 1.5,
                swap: true,
                ..Default::default()
            },
        )
    })?;
    case("triplet_custom", &|| {
        triplet_margin_with_distance_loss(
            &x,
            &prob,
            &negative,
            Some(&|a, b| {
                let d = a.sub(b)?;
                Ok((d.square()?.sum_dim(-1, false)?, d.scale(2.)?, d.scale(-2.)?))
            }),
            &TripletDistanceOptions {
                swap: true,
                reduction: Reduction::None,
                ..Default::default()
            },
        )
    })?;
    case("triplet_tie", &|| {
        triplet_margin_loss(
            &x,
            &x,
            &x,
            &TripletMarginOptions {
                swap: true,
                ..Default::default()
            },
        )
    })?;

    let (e0, e1, e2) = (input("e0")?, input("e1")?, input("e2")?);
    let edge_label = cos.narrow(0, 1, 1)?;
    let ones = e0.add(&e1)?;
    case("cosine_edge", &|| {
        cosine_embedding_loss(&e0, &e1, &edge_label, 0., Mean)
    })?;
    case("ranking_edge", &|| {
        margin_ranking_loss(&e0, &e1, &ones, 1., Mean)
    })?;
    case("triplet_edge", &|| {
        triplet_margin_loss(
            &e0,
            &e2,
            &e1,
            &TripletMarginOptions {
                p: 1.,
                epsilon: 0.,
                ..Default::default()
            },
        )
    })?;

    let logp = input("logp")?;
    let labels = [vec![1, 1], vec![2, 3], vec![]];
    case("ctc", &|| {
        ctc_loss(&logp, &labels, &[5, 4, 3], &CtcOptions::default())
    })?;
    case("ctc_inf", &|| {
        ctc_loss(
            &logp,
            &labels,
            &[2, 4, 3],
            &CtcOptions {
                reduction: Reduction::None,
                ..Default::default()
            },
        )
    })?;
    case("ctc_zero", &|| {
        ctc_loss(
            &logp,
            &labels,
            &[2, 4, 3],
            &CtcOptions {
                zero_infinity: true,
                ..Default::default()
            },
        )
    })?;
    assert!(ClassTargets::new(&gpu, &[3], 3, None).is_err());
    assert!(cross_entropy(&x, &hard, &weighted).is_err());
    assert!(nll_loss(&x, &classes, Some(&pos), Mean).is_err());
    assert!(gaussian_nll_loss(&x, &y, &var, false, 0., Mean).is_err());
    assert!(ctc_loss(&logp, &labels, &[6, 4, 3], &CtcOptions::default()).is_err());
    Ok(())
}
