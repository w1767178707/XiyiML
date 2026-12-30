use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor, amp, checkpoint,
    loss::{
        self, CrossEntropyOptions, LinearCrossEntropyOptions, Reduction, TripletDistanceOptions,
    },
    nn::{LinearCrossEntropyConfig, LinearCrossEntropyLoss, Module, functional as f},
    optim::{Adam, Optimizer},
    random::Rng,
};
#[path = "support/numeric.rs"]
mod numeric;

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    numeric::parse(include_str!("fixtures/classifier_loss_cpu.txt"))
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{i}: {a} != {b}, tol {tolerance}"
        );
    }
}
fn parameter(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let out = Tensor::new_with_dtype(data, shape.to_vec(), dtype)?;
    out.set_requires_grad(true)?;
    Ok(out)
}
fn opts(chunk: Option<usize>, recompute: bool, reduction: Reduction) -> LinearCrossEntropyOptions {
    LinearCrossEntropyOptions {
        chunk_size: chunk,
        recompute,
        loss: CrossEntropyOptions {
            weight: Some(vec![0.7, 1.2, 2., 0.4]),
            label_smoothing: 0.17,
            reduction,
            ..Default::default()
        },
    }
}
fn check_linear(case: &str) -> Result<()> {
    let refs = fixtures();
    for dtype in [DType::F64, DType::F32] {
        let name = format!("{case}.{}", if dtype == DType::F64 { "f64" } else { "f32" });
        let single = case == "single";
        let spatial = case == "spatial";
        let xshape = if single { vec![3] } else { vec![5, 3] };
        let wshape = if spatial { vec![4, 2, 3] } else { vec![4, 3] };
        let bshape = if spatial { vec![4, 2] } else { vec![4] };
        let x = parameter(refs[format!("{name}.x").as_str()].clone(), &xshape, dtype)?;
        let w = parameter(refs[format!("{name}.w").as_str()].clone(), &wshape, dtype)?;
        let b = parameter(refs[format!("{name}.b").as_str()].clone(), &bshape, dtype)?;
        let yshape = if single {
            vec![]
        } else if spatial {
            vec![5, 2]
        } else if case == "soft" {
            vec![5, 4]
        } else {
            vec![5]
        };
        let target = if case == "soft" {
            parameter(
                refs[format!("{name}.target").as_str()].clone(),
                &yshape,
                dtype,
            )?
        } else {
            Tensor::from_i64(
                refs[format!("{name}.target").as_str()]
                    .iter()
                    .map(|&v| v as i64)
                    .collect(),
                yshape,
            )?
        };
        let mut args = vec![x.clone(), w.clone(), b.clone()];
        if case == "soft" {
            args.push(target.clone());
        }
        let tolerance = if dtype == DType::F64 { 2e-10 } else { 4e-5 };
        for (chunk, recompute) in [
            (None, true),
            (Some(1), true),
            (Some(2), false),
            (Some(3), true),
        ] {
            let raw = loss::linear_cross_entropy(
                &x,
                &w,
                Some(&b),
                &target,
                &opts(chunk, recompute, Reduction::None),
            )?;
            let mean = loss::linear_cross_entropy(
                &x,
                &w,
                Some(&b),
                &target,
                &opts(chunk, recompute, Reduction::Mean),
            )?;
            let sum = loss::linear_cross_entropy(
                &x,
                &w,
                Some(&b),
                &target,
                &opts(chunk, recompute, Reduction::Sum),
            )?;
            close(
                &raw.data(),
                &refs[format!("{name}.out").as_str()],
                tolerance,
            );
            close(
                &mean.data(),
                &refs[format!("{name}.mean").as_str()],
                tolerance,
            );
            close(
                &sum.data(),
                &refs[format!("{name}.sum").as_str()],
                tolerance,
            );
            let seed = Tensor::new_with_dtype(
                (0..raw.numel()).map(|i| 0.2 + i as f64 * 0.07).collect(),
                raw.shape(),
                dtype,
            )?;
            let objective = raw.mul(&seed)?.sum()?.add(&mean.scale(0.17)?)?;
            let grads = objective.gradients(&args, None, true)?;
            let mut dot = Tensor::full(&[], 0., dtype)?;
            for (i, g) in grads.iter().enumerate() {
                close(&g.data(), &refs[format!("{name}.g{i}").as_str()], tolerance);
                let direction = Tensor::new_with_dtype(
                    (0..g.numel()).map(|j| 0.11 + j as f64 * 0.03).collect(),
                    g.shape(),
                    dtype,
                )?;
                dot = dot.add(&g.mul(&direction)?.sum()?)?;
            }
            for (i, g) in dot.gradients(&args, None, false)?.iter().enumerate() {
                close(
                    &g.data(),
                    &refs[format!("{name}.h{i}").as_str()],
                    tolerance * 4.,
                );
            }
        }
    }
    Ok(())
}
#[test]
fn indexed_weighted_chunked_linear_ce_matches_native_joint_hvp() -> Result<()> {
    check_linear("indexed")
}
#[test]
fn spatial_linear_ce_supports_higher_rank_weights_and_ignored_targets() -> Result<()> {
    check_linear("spatial")
}
#[test]
fn probability_targets_retain_joint_derivatives_through_recomputed_chunks() -> Result<()> {
    check_linear("soft")
}
#[test]
fn scalar_target_and_single_input_keep_scalar_reduction_shapes() -> Result<()> {
    check_linear("single")
}

#[test]
fn custom_distance_triplets_match_native_swap_ties_and_joint_hvp() -> Result<()> {
    let refs = fixtures();
    for dtype in [DType::F64, DType::F32] {
        for metric in ["square", "cosine", "default", "tie"] {
            let name = format!(
                "triplet.{metric}.{}",
                if dtype == DType::F64 { "f64" } else { "f32" }
            );
            let shape = if metric == "tie" {
                vec![2, 2]
            } else {
                vec![4, 3]
            };
            let args = ["a", "p", "n"]
                .into_iter()
                .map(|key| {
                    parameter(
                        refs[format!("{name}.{key}").as_str()].clone(),
                        &shape,
                        dtype,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let square = |a: &Tensor, b: &Tensor| a.sub(b)?.square()?.sum_dim(-1, false);
            let cosine = |a: &Tensor, b: &Tensor| {
                f::cosine_similarity(a, b, -1, 1e-8)?.neg()?.add_scalar(1.)
            };
            let distance: Option<&loss::DistanceFunction<'_>> = match metric {
                "default" => None,
                "cosine" => Some(&cosine),
                _ => Some(&square),
            };
            let out = loss::triplet_margin_with_distance_loss(
                &args[0],
                &args[1],
                &args[2],
                distance,
                &TripletDistanceOptions {
                    margin: 0.7,
                    swap: true,
                    reduction: Reduction::None,
                },
            )?;
            let tolerance = if dtype == DType::F64 { 3e-9 } else { 4e-4 };
            close(
                &out.data(),
                &refs[format!("{name}.out").as_str()],
                tolerance,
            );
            let gradients = out.square()?.sum()?.gradients(&args, None, true)?;
            let mut dot = Tensor::full(&[], 0., dtype)?;
            for (i, g) in gradients.iter().enumerate() {
                close(&g.data(), &refs[format!("{name}.g{i}").as_str()], tolerance);
                let v = Tensor::new_with_dtype(
                    (0..g.numel()).map(|j| 0.11 + j as f64 * 0.03).collect(),
                    g.shape(),
                    dtype,
                )?;
                dot = dot.add(&g.mul(&v)?.sum()?)?;
            }
            for (i, h) in dot.gradients(&args, None, false)?.iter().enumerate() {
                close(
                    &h.data(),
                    &refs[format!("{name}.h{i}").as_str()],
                    tolerance * 2.,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn criterion_buffers_optimizer_checkpoint_and_amp_are_composable() -> Result<()> {
    let config = LinearCrossEntropyConfig {
        in_features: 3,
        num_classes: 4,
        out_features: vec![],
        bias: true,
        options: opts(Some(2), true, Reduction::Mean),
    };
    let model = LinearCrossEntropyLoss::with_config(config.clone(), &mut Rng::new(2))?;
    model.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        vec![0.1, 0.2, 0.3, 0.4, -0.3, 0.2, 0.1, -0.5, 0.7],
        vec![3, 3],
        DType::F32,
    )?;
    let targets = Tensor::from_i64(vec![0, 2, 3], vec![3])?;
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    let initial = model.forward_with_target(&x, &targets)?.item()?;
    for _ in 0..20 {
        optimizer.zero_grad();
        amp::autocast(Default::default(), || {
            model.forward_with_target(&x, &targets)
        })?
        .backward()?;
        optimizer.step()?;
    }
    assert!(model.forward_with_target(&x, &targets)?.item()? < initial);
    let state = model
        .state_dict()
        .into_iter()
        .map(|(n, t)| (n, t.copy()))
        .collect::<BTreeMap<_, _>>();
    let resumed = LinearCrossEntropyLoss::with_config(config, &mut Rng::new(99))?;
    resumed.to_dtype(DType::F32)?;
    resumed.load_state_dict(&state)?;
    let mut resumed_optimizer = Adam::new(resumed.parameters(), 0.03)?;
    resumed_optimizer.load_state_dict(&optimizer.state_dict())?;
    for (model, optimizer) in [(&model, &mut optimizer), (&resumed, &mut resumed_optimizer)] {
        optimizer.zero_grad();
        model.forward_with_target(&x, &targets)?.backward()?;
        optimizer.step()?;
    }
    assert_eq!(optimizer.state_dict(), resumed_optimizer.state_dict());
    assert_eq!(model.linear.weight.data(), resumed.linear.weight.data());
    let invalid = state;
    invalid
        .get("weight")
        .unwrap()
        .assign(&[f64::NAN, 1., 1., 1.])?;
    let previous = model.linear.weight.data();
    assert!(model.load_state_dict(&invalid).is_err());
    assert_eq!(model.linear.weight.data(), previous);
    assert!(checkpoint::encode_named_tensors(&model.named_parameters()).is_ok());
    Ok(())
}

#[test]
fn loss_rejects_invalid_configuration_and_handles_empty_sum_and_noncontiguous_input() -> Result<()>
{
    let x = Tensor::parameter(vec![0.2; 6], vec![2, 3])?;
    let w = Tensor::parameter(vec![0.1; 12], vec![4, 3])?;
    let y = Tensor::from_i64(vec![0, 1], vec![2])?;
    assert!(
        loss::linear_cross_entropy(&x, &w, None, &y, &opts(Some(0), true, Reduction::Mean))
            .is_err()
    );
    assert!(
        loss::linear_cross_entropy(
            &x,
            &w,
            None,
            &Tensor::from_i64(vec![0, 9], vec![2])?,
            &opts(Some(1), true, Reduction::Mean)
        )
        .is_err()
    );
    let empty = Tensor::new(vec![], vec![0, 3])?;
    let empty_y = Tensor::from_i64(vec![], vec![0])?;
    assert_eq!(
        loss::linear_cross_entropy(
            &empty,
            &w,
            None,
            &empty_y,
            &opts(Some(1), true, Reduction::Sum)
        )?
        .item()?,
        0.
    );
    assert!(
        loss::linear_cross_entropy(
            &empty,
            &w,
            None,
            &empty_y,
            &opts(Some(1), true, Reduction::Mean)
        )?
        .item()?
        .is_nan()
    );
    let all_ignored = Tensor::from_i64(vec![-100; 2], vec![2])?;
    assert!(
        loss::linear_cross_entropy(
            &x,
            &w,
            None,
            &all_ignored,
            &opts(Some(1), true, Reduction::Mean)
        )?
        .item()?
        .is_nan()
    );
    let strided = x.transpose(0, 1)?.contiguous().transpose(0, 1)?;
    close(
        &loss::linear_cross_entropy(
            &strided,
            &w,
            None,
            &y,
            &opts(Some(1), true, Reduction::Mean),
        )?
        .data(),
        &loss::linear_cross_entropy(&x, &w, None, &y, &opts(None, false, Reduction::Mean))?.data(),
        1e-12,
    );
    let a = Tensor::parameter(vec![1., 2.], vec![1, 2])?;
    let negative = |x: &Tensor, _: &Tensor| x.sum()?.neg();
    assert!(
        loss::triplet_margin_with_distance_loss(&a, &a, &a, Some(&negative), &Default::default())
            .is_err()
    );
    Ok(())
}

#[test]
fn recomputed_chunks_reduce_retained_logical_tensor_storage_with_equal_gradients() -> Result<()> {
    let run = |chunk_size: Option<usize>| -> Result<_> {
        let x = parameter(
            (0..768).map(|i| (i % 17) as f64 * 0.03 - 0.2).collect(),
            &[96, 8],
            DType::F64,
        )?;
        let w = parameter(
            (0..1024).map(|i| (i % 23) as f64 * 0.02 - 0.2).collect(),
            &[128, 8],
            DType::F64,
        )?;
        let y = Tensor::from_i64((0..96).map(|i| i % 128).collect(), vec![96])?;
        let profiler = xiyiml::profiler::Profiler::start(Default::default())?;
        let loss = loss::linear_cross_entropy(
            &x,
            &w,
            None,
            &y,
            &LinearCrossEntropyOptions {
                chunk_size,
                ..Default::default()
            },
        )?;
        let report = profiler.finish();
        let gradients = loss.gradients(&[x, w], None, false)?;
        Ok((
            loss.item()?,
            gradients.into_iter().map(|v| v.data()).collect::<Vec<_>>(),
            report.memory,
        ))
    };
    let (dense_value, dense_grad, dense_memory) = run(None)?;
    let (chunk_value, chunk_grad, chunk_memory) = run(Some(8))?;
    close(&[chunk_value], &[dense_value], 1e-12);
    for (actual, expected) in chunk_grad.iter().zip(dense_grad) {
        close(actual, &expected, 1e-12);
    }
    assert!(
        chunk_memory.live_bytes < dense_memory.live_bytes / 2,
        "chunk {chunk_memory:?}, dense {dense_memory:?}"
    );
    assert!(
        chunk_memory.peak_live_bytes < dense_memory.peak_live_bytes,
        "chunk {chunk_memory:?}, dense {dense_memory:?}"
    );
    Ok(())
}

#[test]
fn singular_class_means_signed_weights_and_bce_curvature_match_torch() -> Result<()> {
    let refs = fixtures();
    let check = |name: &str, actual: &[f64]| {
        let expected = &refs[name];
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                a == b
                    || (a.is_nan() && b.is_nan())
                    || (b.is_finite() && (a - b).abs() <= 1e-11 * (1. + b.abs())),
                "{name} {a} != {b}"
            );
        }
    };
    for (i, (weights, labels)) in [
        ([1., 2.], [-100, -100]),
        ([0., 1.], [0, -100]),
        ([-2., 0.5], [0, 1]),
        ([1., -1.], [0, 1]),
    ]
    .into_iter()
    .enumerate()
    {
        let x = Tensor::parameter(vec![1., -2., 3., 5.], [2, 2])?;
        let w = Tensor::new(vec![1., 0., 0., 1.], [2, 2])?;
        let targets = Tensor::from_i64(labels.iter().map(|&i| i as i64).collect(), [2])?;
        let mut options = CrossEntropyOptions {
            weight: Some(weights.to_vec()),
            ..Default::default()
        };
        let nll = loss::nll_loss(&x, &labels, &options)?;
        options.label_smoothing = 0.1;
        let ce = loss::cross_entropy_with_options(&x, &labels, &options)?;
        let linear = loss::linear_cross_entropy(
            &x,
            &w,
            None,
            &targets,
            &LinearCrossEntropyOptions {
                loss: options,
                chunk_size: Some(1),
                recompute: true,
            },
        )?;
        for (name, out) in [("ce", ce), ("nll", nll), ("linear", linear)] {
            check(&format!("edge{i}.{name}"), &out.data());
            let grad = out.gradients(std::slice::from_ref(&x), None, false)?;
            check(&format!("edge{i}.{name}.dx"), &grad[0].data());
        }
    }
    for (i, target) in [[2., 1., -0.2, 0.1], [0.; 4]].into_iter().enumerate() {
        let x = Tensor::parameter(vec![1., -2., 3., 5.], [2, 2])?;
        let y = Tensor::parameter(target.to_vec(), [2, 2])?;
        let options = CrossEntropyOptions {
            weight: Some(vec![1., -1.]),
            label_smoothing: 0.1,
            ..Default::default()
        };
        let w = Tensor::new(vec![1., 0., 0., 1.], [2, 2])?;
        let ce = loss::cross_entropy_soft_targets(&x, &y, &options)?;
        let linear = loss::linear_cross_entropy(
            &x,
            &w,
            None,
            &y,
            &LinearCrossEntropyOptions {
                loss: options,
                chunk_size: Some(1),
                recompute: true,
            },
        )?;
        let params = [x, y];
        for (name, out) in [("ce", ce), ("linear", linear)] {
            check(&format!("raw{i}.{name}"), &out.data());
            let grad = out.gradients(&params, None, true)?;
            let dot = grad[0].square()?.sum()?.add(&grad[1].square()?.sum()?)?;
            let hvps = dot.gradients(&params, None, false)?;
            for (j, g) in grad.iter().chain(&hvps).enumerate() {
                check(&format!("raw{i}.{name}.{j}"), &g.data());
            }
        }
    }
    let x = Tensor::parameter(vec![0., 1e-15, 0.2, 0.9, 1.], [5])?;
    let y = Tensor::parameter(vec![0.4; 5], [5])?;
    let out = loss::binary_cross_entropy(&x, &y, None, Reduction::Sum)?;
    let params = [x, y];
    let first = out.gradients(&params, None, true)?;
    check("bce.dx", &first[0].data());
    check("bce.dy", &first[1].data());
    let second = first[0].sum()?.gradients(&params, None, false)?;
    check("bce.h0", &second[0].data());
    check("bce.h1", &second[1].data());
    Ok(())
}
