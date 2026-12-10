use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig},
    nn::{
        BatchNorm1d, BatchNorm2d, Conv2d, Conv2dConfig, Linear, Module, fuse_conv_bn_eval,
        fuse_linear_bn_eval,
    },
    random::Rng,
};

fn values(shape: &[usize], shift: usize) -> Vec<f64> {
    (0..shape.iter().product())
        .map(|i| (((i * 31 + shift) % 107) as f64 - 47.) / 32.)
        .collect()
}
fn setup(layer: &dyn Module, bn: &mut dyn Module, dtype: DType) -> Result<()> {
    bn.eval();
    layer.to_dtype(dtype)?;
    bn.to_dtype(dtype)?;
    for (name, p) in layer.named_parameters() {
        p.assign(&values(&p.shape(), if name == "weight" { 4 } else { 8 }))?;
    }
    for (name, p) in bn.named_parameters() {
        p.assign(&values(&p.shape(), if name == "weight" { 58 } else { 32 }))?;
    }
    for (name, b) in bn.named_buffers() {
        if name == "running_mean" {
            b.assign(&values(&b.shape(), 9))?;
        }
        if name == "running_var" {
            b.assign(
                &values(&b.shape(), 3)
                    .into_iter()
                    .map(|v| v * v + 0.125)
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}
fn close(key: &str, actual: &Tensor, expected: &[f64]) {
    let tol = if actual.dtype() == DType::F32 {
        5e-5
    } else {
        3e-10
    };
    assert_eq!(actual.numel(), expected.len());
    for (i, (a, b)) in actual.data().into_iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{key}[{i}]: {a} != {b}"
        );
    }
}

#[test]
fn automatic_sequential_fold_matches_native_torch_output_fixtures() -> Result<()> {
    use xiyiml::nn::{Sequential, SequentialFusionConfig, fuse_sequential_eval};
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        let linear = Linear::new(3, 4, true, &mut Rng::new(9))?;
        let mut bn1 = BatchNorm1d::new(4, 0.03125, 0.2)?;
        setup(&linear, &mut bn1, dtype)?;
        let conv = Conv2d::new(
            Conv2dConfig {
                in_channels: 4,
                out_channels: 4,
                kernel_size: [2, 3],
                stride: [2, 1],
                padding: [1, 2],
                dilation: [2, 1],
                groups: 2,
                bias: true,
            },
            &mut Rng::new(9),
        )?;
        let mut bn2 = BatchNorm2d::new(4, 0.03125, 0.2)?;
        setup(&conv, &mut bn2, dtype)?;
        let models = [
            ("linear", Sequential::new().add(linear).add(bn1), vec![2, 3]),
            (
                "conv",
                Sequential::new().add(conv).add(bn2),
                vec![2, 4, 4, 5],
            ),
        ];
        for (kind, mut model, shape) in models {
            model.eval();
            let report = fuse_sequential_eval(
                &mut model,
                &SequentialFusionConfig::default().linear_rank2(),
            )?;
            assert_eq!(report.fused.len(), 1);
            let key = format!("{kind}.{tag}.110.out");
            let reference = include_str!("fixtures/eval_fusion_cpu.txt")
                .lines()
                .filter_map(|line| line.split_once('|'))
                .find(|(name, _)| *name == key)
                .unwrap()
                .1
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect::<Vec<_>>();
            let x = Tensor::new_with_dtype(values(&shape, 36), shape, dtype)?;
            close(&key, &model.forward(&x)?, &reference);
        }
    }
    Ok(())
}
fn check(
    key: &str,
    layer: &dyn Module,
    bn: &dyn Module,
    folded: &dyn Module,
    x: &Tensor,
) -> Result<()> {
    let oracle: BTreeMap<_, Vec<f64>> = include_str!("fixtures/eval_fusion_cpu.txt")
        .lines()
        .skip(1)
        .map(|s| {
            let (name, row) = s.split_once('|').unwrap();
            (name, row.split(',').map(|s| s.parse().unwrap()).collect())
        })
        .collect();
    let compare = |suffix: &str, t: &Tensor| {
        let k = format!("{key}.{suffix}");
        close(&k, t, &oracle[k.as_str()]);
    };
    let original = layer.named_parameters();
    let params = folded.named_parameters();
    assert_eq!(params.len(), 2);
    for (i, (_, v)) in params.iter().enumerate() {
        assert!(v.is_leaf());
        assert_eq!(
            v.requires_grad(),
            original.get(i).is_some_and(|(_, p)| p.requires_grad())
        );
        compare(if i == 0 { "w" } else { "b" }, v);
    }
    let out = folded.forward(x)?;
    compare("out", &out);
    let plain = bn.forward(&layer.forward(x)?)?;
    close(key, &out, &plain.data());
    let grad = |y: &Tensor| -> Result<Tensor> {
        Ok(y.square()?
            .add(&y.scale(0.25)?)?
            .sum()?
            .gradients(std::slice::from_ref(x), None, true)?
            .remove(0))
    };
    let g = grad(&out)?;
    compare("g", &g);
    close(key, &g, &grad(&plain)?.data());
    let v = Tensor::new_with_dtype(values(&x.shape(), 29), x.shape(), x.dtype())?;
    compare(
        "h",
        &g.mul(&v)?
            .sum()?
            .gradients(std::slice::from_ref(x), None, false)?[0],
    );
    Ok(())
}
#[test]
fn linear_fold_matches_native_inputs_weights_and_curvature() -> Result<()> {
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        for (bias, affine, single) in [
            (true, true, false),
            (true, false, false),
            (false, false, false),
            (false, true, false),
            (true, true, true),
            (false, true, true),
        ] {
            let l = Linear::new(3, 4, bias, &mut Rng::new(9))?;
            let mut bn = BatchNorm1d::new(if single { 1 } else { 4 }, 0.03125, 0.2)?.affine(affine);
            setup(&l, &mut bn, dtype)?;
            let folded = fuse_linear_bn_eval(&l, &bn)?;
            let shape = if single { vec![2, 1, 3] } else { vec![2, 3] };
            let x = Tensor::new_with_dtype(values(&shape, 36), shape, dtype)?;
            x.set_requires_grad(true)?;
            let key = format!(
                "linear.{tag}.{}{}{}",
                u8::from(bias),
                u8::from(affine),
                u8::from(single)
            );
            check(&key, &l, &bn, &folded, &x)?;
        }
    }
    Ok(())
}
#[test]
fn grouped_strided_dilated_conv_fold_matches_native_and_plain_pair() -> Result<()> {
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        for (bias, affine) in [(true, true), (true, false), (false, false), (false, true)] {
            let c = Conv2dConfig {
                in_channels: 4,
                out_channels: 4,
                kernel_size: [2, 3],
                stride: [2, 1],
                padding: [1, 2],
                dilation: [2, 1],
                groups: 2,
                bias,
            };
            let l = Conv2d::new(c, &mut Rng::new(9))?;
            let mut bn = BatchNorm2d::new(4, 0.03125, 0.2)?.affine(affine);
            setup(&l, &mut bn, dtype)?;
            let folded = fuse_conv_bn_eval(&l, &bn)?;
            assert!(folded.config().bias);
            assert_eq!(folded.config().groups, c.groups);
            assert_eq!(folded.config().stride, c.stride);
            assert_eq!(folded.config().dilation, c.dilation);
            assert_eq!(folded.config().padding, c.padding);
            let shape = vec![2, 4, 4, 5];
            let x = Tensor::new_with_dtype(values(&shape, 36), shape, dtype)?;
            x.set_requires_grad(true)?;
            let key = format!("conv.{tag}.{}{}0", u8::from(bias), u8::from(affine));
            check(&key, &l, &bn, &folded, &x)?;
        }
    }
    Ok(())
}
#[test]
fn fused_parameters_are_independent_leaves_and_ignore_ambient_autocast() -> Result<()> {
    let l = Linear::new(2, 3, true, &mut Rng::new(14))?;
    let mut bn = BatchNorm1d::new(3, 0.03125, 0.25)?;
    setup(&l, &mut bn, DType::F32)?;
    l.weight.set_requires_grad(false)?;
    let folded = amp::autocast(
        AutocastConfig {
            enabled: true,
            dtype: DType::BF16,
        },
        || fuse_linear_bn_eval(&l, &bn),
    )?;
    assert!(
        folded
            .parameters()
            .iter()
            .all(|t| t.dtype() == DType::F32 && t.is_leaf())
    );
    assert!(!folded.weight.requires_grad());
    assert!(folded.bias.as_ref().unwrap().requires_grad());
    let x = Tensor::full(&[4, 2], 0.5, DType::F32)?;
    let expected = folded.forward(&x)?.data();
    folded.forward(&x)?.sum()?.backward()?;
    assert_eq!(folded.bias.as_ref().unwrap().grad().unwrap(), [4.; 3]);
    assert!(
        l.parameters()
            .into_iter()
            .chain(bn.parameters())
            .all(|p| p.grad().is_none())
    );
    l.weight.assign(&[0.; 6])?;
    bn.running_mean.assign(&[17.; 3])?;
    assert_eq!(folded.forward(&x)?.data(), expected);
    folded.bias.as_ref().unwrap().assign(&[25.; 3])?;
    assert_ne!(l.bias.as_ref().unwrap().data(), [25.; 3]);
    Ok(())
}
#[test]
fn malformed_shapes_modes_and_moments_fail_before_publication() -> Result<()> {
    let rng = &mut Rng::new(11);
    let mut l = Linear::new(2, 3, true, rng)?;
    let mut bn = BatchNorm1d::new(3, 1e-5, 0.1)?;
    let original = l.weight.data();
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    bn.eval();
    bn.running_var.assign(&[-1., 1., 1.])?;
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    bn.running_var.assign(&[1.; 3])?;
    bn.running_mean.assign(&[f64::NAN; 3])?;
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    bn.running_mean.assign(&[0.; 3])?;
    bn.num_batches_tracked
        .assign_tensor(&Tensor::from_i64(vec![-1], vec![])?)?;
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    bn.num_batches_tracked
        .assign_tensor(&Tensor::from_i64(vec![0], vec![])?)?;
    bn.to_dtype(DType::F32)?;
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    assert_eq!(l.weight.data(), original);
    bn.to_dtype(DType::F64)?;
    let mut no_stats = BatchNorm1d::new(3, 1e-4, 0.5)?.track_running_stats(false);
    no_stats.eval();
    assert!(fuse_linear_bn_eval(&l, &no_stats).is_err());
    l.bias = Some(Tensor::ones(&[2])?);
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    let mut wrong = BatchNorm1d::new(2, 1e-4, 0.5)?;
    wrong.eval();
    assert!(fuse_linear_bn_eval(&Linear::new(2, 3, true, rng)?, &wrong).is_err());
    let c = Conv2d::new(
        Conv2dConfig {
            out_channels: 4,
            ..Default::default()
        },
        rng,
    )?;
    let mut b2 = BatchNorm2d::new(1, 1e-5, 0.1)?;
    b2.eval();
    assert!(fuse_conv_bn_eval(&c, &b2).is_err());
    let l = Linear::new(2, 3, false, rng)?;
    for dt in [DType::BF16, DType::F16] {
        bn.to_dtype(dt)?;
        l.to_dtype(dt)?;
        assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    }
    bn.to_dtype(DType::F32)?;
    l.to_dtype(DType::F32)?;
    l.weight.assign(&[f32::MAX as f64; 6])?;
    bn.weight.assign(&[4.; 3])?;
    assert!(fuse_linear_bn_eval(&l, &bn).is_err());
    Ok(())
}
