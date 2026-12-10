use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor, func,
    nn::{
        AvgPool2d, ConfiguredConv2d, ConfiguredConvOptions, Conv2d, Conv2dConfig, ConvPadding,
        ConvPaddingMode, MaxPool2d, MaxUnpool1d, MaxUnpool2d, MaxUnpool3d, Module, PoolConfig,
        Sequential,
    },
    no_grad,
    random::Rng,
};

fn reference() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/functional_cnn_cpu.txt")
        .lines()
        .skip(1)
        .map(|row| {
            let (key, data) = row.split_once('|').unwrap();
            (key, data.split(',').map(|x| x.parse().unwrap()).collect())
        })
        .collect()
}

fn leaf(shape: &[usize], shift: usize, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| (((i * 37 + shift) % 103) as f64 - 48.0) / 64.0)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn check(prefix: &str, out: Tensor, args: &[Tensor]) -> Result<()> {
    let reference = reference();
    let check_one = |suffix: &str, actual: &Tensor| {
        let key = format!("{prefix}.{suffix}");
        let expected = &reference[key.as_str()];
        let tol = if actual.dtype() == DType::F32 {
            3e-5
        } else {
            2e-11
        };
        assert_eq!(actual.numel(), expected.len(), "{key}");
        for (i, (a, b)) in actual.data().iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "{key}[{i}] {a} != {b}"
            );
        }
    };
    check_one("out", &out);
    let gradients = out.square()?.sum()?.gradients(args, None, true)?;
    let mut dot = Tensor::full(&[], 0.0, out.dtype())?;
    for (i, g) in gradients.iter().enumerate() {
        check_one(&format!("g{i}"), g);
        let v = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| (1 + j % 7) as f64 / 8.0).collect(),
            g.shape(),
            g.dtype(),
        )?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    for (i, h) in dot.gradients(args, None, false)?.iter().enumerate() {
        check_one(&format!("h{i}"), h);
    }
    Ok(())
}

#[test]
fn functional_cnn_nonleaf_convolution_weights_match_native_joint_curvature() -> Result<()> {
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        let mut rng = Rng::new(121);
        let model = Sequential::new()
            .add(Conv2d::new(
                Conv2dConfig {
                    out_channels: 2,
                    padding: [1, 1],
                    ..Default::default()
                },
                &mut rng,
            )?)
            .add(MaxPool2d::new([2, 2], [2, 2], [0, 0])?)
            .add(ConfiguredConv2d::new(
                2,
                2,
                [2, 2],
                ConfiguredConvOptions {
                    padding: ConvPadding::Same,
                    padding_mode: ConvPaddingMode::Circular,
                    ..Default::default()
                },
                false,
                &mut rng,
            )?)
            .add(AvgPool2d::new([2, 2], [1, 1], [0, 0])?);
        model.to_dtype(dtype)?;
        let mut args = vec![leaf(&[2, 1, 4, 6], 11, dtype)?];
        let mut replacements = BTreeMap::new();
        let before: Vec<_> = model.parameters().iter().map(Tensor::data).collect();
        for (i, (key, p)) in model.named_parameters().into_iter().enumerate() {
            let v = leaf(&p.shape(), 17 + i, dtype)?;
            replacements.insert(key, v.scale(if i == 0 { 1.25 } else { 1.0 })?);
            args.push(v);
        }
        let y = func::functional_call(&model, &replacements, &args[0], true)?;
        assert_eq!(y.shape(), [2, 2, 1, 2]);
        check(&format!("cnn.{tag}"), y, &args)?;
        for (p, saved) in model.parameters().iter().zip(before) {
            assert_eq!(p.data(), saved);
            assert!(p.grad().is_none());
        }
    }
    Ok(())
}

#[test]
fn chw_strided_pooling_matches_native_indices_values_and_adjoint() -> Result<()> {
    for (tag, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        let x = leaf(&[2, 3, 5], 9, dtype)?;
        let view = x.transpose(1, 2)?;
        let max = MaxPool2d::new([3, 2], [2, 1], [1, 1])?;
        let (y, indices) = max.forward_with_indices(&view)?;
        assert_eq!(indices.shape(), [2, 3, 4]);
        assert_eq!(indices.dtype(), DType::I64);
        assert_eq!(
            indices.data(),
            reference()[format!("max.{tag}.idx").as_str()]
        );
        assert_eq!(no_grad(|| max.forward(&view))?.data(), y.data());
        check(&format!("max.{tag}"), y, std::slice::from_ref(&x))?;
        for include in [false, true] {
            let avg = AvgPool2d::new([3, 2], [2, 1], [1, 1])?.count_include_pad(include);
            let y = avg.forward(&view)?;
            assert_eq!(no_grad(|| avg.forward(&view))?.data(), y.data());
            check(
                &format!("avg{}.{tag}", usize::from(include)),
                y,
                std::slice::from_ref(&x),
            )?;
        }
    }
    Ok(())
}

#[test]
fn maxpool_preserves_exact_integer_values_nan_order_and_empty_shape() -> Result<()> {
    let pool = MaxPool2d::new([1, 2], [1, 2], [0, 0])?;
    let n = 1_i64 << 60;
    let x = Tensor::from_i64(vec![n, n + 1, i64::MAX, n], vec![1, 1, 4])?;
    let (y, idx) = pool.forward_with_indices(&x)?;
    assert_eq!(y.data_i64()?, [n + 1, i64::MAX]);
    assert_eq!(idx.data_i64()?, [1, 2]);
    let x = Tensor::parameter(vec![4., 4., f64::NAN, f64::NAN], vec![1, 1, 4])?;
    let (y, idx) = pool.forward_with_indices(&x)?;
    assert!(y.data()[1].is_nan());
    assert_eq!(idx.data_i64()?, [0, 3]);
    y.backward_with_grad(&[2.0, 3.0])?;
    assert_eq!(x.grad().unwrap(), [2., 0., 0., 3.]);
    let (y, idx) = pool.forward_with_indices(&Tensor::full(&[0, 2, 3, 4], 0.0, DType::F32)?)?;
    assert_eq!(y.shape(), [0, 2, 3, 2]);
    assert_eq!(y.shape(), idx.shape());
    Ok(())
}

#[test]
fn chw_pool_indices_roundtrip_through_unpool_and_check_invalid_shapes() -> Result<()> {
    let x = leaf(&[2, 4, 4], 7, DType::F64)?;
    let pool = MaxPool2d::new([2, 2], [2, 2], [0, 0])?;
    let (y, indices) = pool.forward_with_indices(&x)?;
    let unpool = MaxUnpool2d::new(PoolConfig::new([2, 2]))?;
    let z = unpool.forward_with_index_tensor(&y, &indices, Some(&x.shape()))?;
    let mut expected = vec![0.0; x.numel()];
    for (i, (&at, &v)) in indices.data_i64()?.iter().zip(y.data().iter()).enumerate() {
        expected[(i / 4) * 16 + at as usize] = v;
    }
    assert_eq!(z.data(), expected);
    z.square()?.sum()?.backward()?;
    assert_eq!(
        x.grad().unwrap(),
        expected.iter().map(|x| x * 2.0).collect::<Vec<_>>()
    );
    assert!(
        unpool
            .forward_with_index_tensor(&y, &indices, Some(&[3, 4, 4]))
            .is_err()
    );
    assert!(
        unpool
            .forward_with_index_tensor(&y, &indices.to_dtype(DType::F32)?, None)
            .is_err()
    );
    assert!(
        unpool
            .forward_with_index_tensor(&y, &indices.flatten()?, None)
            .is_err()
    );
    for bad in [-1, 16, 0] {
        assert!(
            unpool
                .forward_with_index_tensor(&y, &Tensor::from_i64(vec![bad; 8], y.shape())?, None)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn one_and_three_dimensional_unpool_accept_c_spatial_and_i64_indices() -> Result<()> {
    let x = Tensor::new(vec![3., 4.], vec![1, 2])?;
    let i = Tensor::from_i64(vec![1, 2], vec![1, 2])?;
    assert_eq!(
        MaxUnpool1d::new(PoolConfig::new([2]))?
            .forward_with_index_tensor(&x, &i, None)?
            .data(),
        [0., 3., 4., 0.]
    );
    let x = x.reshape(&[1, 1, 1, 2])?;
    let i = i.reshape(&x.shape())?;
    let z =
        MaxUnpool3d::new(PoolConfig::new([1, 1, 2]))?.forward_with_index_tensor(&x, &i, None)?;
    assert_eq!(z.shape(), [1, 1, 1, 4]);
    assert_eq!(z.data(), [0., 3., 4., 0.]);
    Ok(())
}
