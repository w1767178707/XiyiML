use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, functional as f},
    random::Rng,
};

fn close(x: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(x.len(), expected.len());
    for (&a, &b) in x.iter().zip(expected) {
        assert!((a - b).abs() <= tol, "{a} != {b}");
    }
}

#[test]
fn grouped_mm_matches_pytorch_cpu_forward_and_both_gradients() -> Result<()> {
    let mut reference = include_str!("fixtures/grouped_mm_cpu.txt")
        .lines()
        .skip(1)
        .map(|line| {
            line.split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        });
    let matrix = &[4, 4][..];
    let batch = &[3, 4, 4][..];
    for (left, right, shape) in [
        (matrix, batch, matrix),
        (batch, matrix, matrix),
        (matrix, matrix, batch),
        (batch, batch, batch),
    ] {
        let operand = |shape: &[usize]| -> Result<Tensor> {
            let tensor = Tensor::new_with_dtype(
                (0..shape.iter().product())
                    .map(|i: usize| i as f64)
                    .collect(),
                shape,
                DType::F32,
            )?;
            tensor.set_requires_grad(true)?;
            Ok(tensor)
        };
        let (a, b) = (operand(left)?, operand(right)?);
        let ends = Tensor::from_i64(vec![1, 1, 4], [3])?;
        let out = f::grouped_mm(&a, &b, (a.ndim() == 2 || b.ndim() == 2).then_some(&ends))?;
        assert_eq!(out.shape(), shape);
        assert_eq!(out.dtype(), DType::F32);
        out.sum()?.backward()?;
        for values in [out.data(), a.grad().unwrap(), b.grad().unwrap()] {
            assert_eq!(values, reference.next().unwrap());
        }
    }
    assert!(reference.next().is_none());
    Ok(())
}

#[test]
fn grouped_mm_validates_ends_and_handles_padding_strides_and_empty_groups() -> Result<()> {
    let ends = |v: &[i64]| Tensor::from_i64(v.to_vec(), [v.len()]);
    let a = Tensor::parameter(vec![1., 2., f64::NAN, 3., 4., f64::NAN], [2, 3])?;
    let b = Tensor::parameter(vec![1., 2., 3., 4.], [1, 2, 2])?;
    let x = a.transpose_dim(0, 1)?;
    let out = f::grouped_mm(&x, &b, Some(&ends(&[2])?))?;
    assert_eq!(out.shape(), [3, 2]);
    assert_eq!(out.data(), [10., 14., 14., 20., 0., 0.]);
    out.sum()?.backward()?;
    assert_eq!(a.grad().unwrap(), [3., 3., 0., 7., 7., 0.]);
    assert_eq!(b.grad().unwrap(), [3., 3., 7., 7.]);
    let columns = f::grouped_mm(&b, &a, Some(&ends(&[2])?))?;
    assert_eq!(columns.shape(), [2, 3]);
    assert_eq!(columns.data(), [7., 10., 0., 15., 22., 0.]);
    let base = Tensor::new(vec![1., 2., 3., f64::NAN], [4, 1])?;
    assert_eq!(
        f::grouped_mm(&a, &base, Some(&ends(&[1, 2])?))?.data(),
        [1., 3., 4., 8.]
    );
    let no_groups = Tensor::parameter(Vec::new(), [0, 2, 3])?;
    let empty = ends(&[])?;
    let zero = f::grouped_mm(&x, &no_groups, Some(&empty))?;
    assert_eq!(zero.shape(), [3, 3]);
    assert_eq!(zero.data(), [0.; 9]);
    a.zero_grad();
    zero.sum()?.backward()?;
    assert_eq!(a.grad().unwrap(), [0.; 6]);
    assert!(no_groups.grad().unwrap().is_empty());
    assert_eq!(f::grouped_mm(&a, &base, Some(&empty))?.shape(), [0, 2, 1]);
    assert_eq!(
        f::grouped_mm(&no_groups, &Tensor::zeros(&[0, 3, 4])?, None)?.shape(),
        [0, 2, 4]
    );
    for v in [&[-1][..], &[3, 2], &[4]] {
        assert!(f::grouped_mm(&a, &base, Some(&ends(v)?)).is_err());
    }
    assert!(f::grouped_mm(&x, &b, Some(&ends(&[1, 2])?)).is_err());
    assert!(f::grouped_mm(&x, &b, None).is_err());
    assert!(f::grouped_mm(&b, &b, Some(&ends(&[1])?)).is_err());
    assert!(f::grouped_mm(&x, &b, Some(&Tensor::zeros(&[1])?)).is_err());
    assert!(f::grouped_mm(&x, &b, Some(&ends(&[1])?.reshape(&[1, 1])?)).is_err());
    assert!(f::grouped_mm(&x.to_dtype(DType::F32)?, &b, Some(&ends(&[1])?)).is_err());
    for dtype in [DType::F16, DType::BF16] {
        let y = f::grouped_mm(&x.to_dtype(dtype)?, &b.to_dtype(dtype)?, Some(&ends(&[2])?))?;
        assert_eq!(y.dtype(), dtype);
        assert_eq!(y.data(), out.data());
    }
    Ok(())
}

#[test]
fn typed_padding_and_negative_infinity_preserve_gradients() -> Result<()> {
    let cropped = Tensor::new(vec![0., 1., 2., 3.], [1, 4])?;
    assert_eq!(
        nn::ReflectionPad1d::new([-2, 3]).forward(&cropped)?.data(),
        [2., 3., 2., 1., 0.]
    );
    assert!(nn::CircularPad1d::new([-2, 3]).forward(&cropped).is_err());
    let x = Tensor::parameter(vec![1., 2., 3.], [1, 3])?;
    let reflect = nn::ReflectionPad1d::new([1, 2]).forward(&x)?;
    assert_eq!(reflect.data(), [2., 1., 2., 3., 2., 1.]);
    reflect.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [2., 3., 1.]);
    assert_eq!(
        nn::CircularPad1d::new([1, 1]).forward(&x)?.data(),
        [3., 1., 2., 3., 1.]
    );
    assert_eq!(
        nn::ReplicationPad1d::new([1, 1]).forward(&x)?.data(),
        [1., 1., 2., 3., 3.]
    );
    assert_eq!(
        nn::ZeroPad1d::new([-1, 1]).forward(&x)?.data(),
        [2., 3., 0.]
    );
    assert_eq!(
        nn::ConstantPad1d::new([1, 0], f64::NEG_INFINITY)
            .forward(&x)?
            .data()[0],
        f64::NEG_INFINITY
    );
    assert!(nn::ReflectionPad2d::new([1; 4]).forward(&x).is_err());
    Ok(())
}

#[test]
fn antialias_matches_pytorch_cpu_forward_and_backward() -> Result<()> {
    for (mode, align, y, first_gradient) in [
        (
            nn::InterpolationMode::Bilinear,
            false,
            [2.875, 4.875, 9.125, 11.125],
            0.19886363636363633,
        ),
        (
            nn::InterpolationMode::Bilinear,
            true,
            [
                5.349206349206348,
                7.015873015873016,
                10.527777777777777,
                12.194444444444445,
            ],
            0.07936507936507936,
        ),
        (
            nn::InterpolationMode::Bicubic,
            false,
            [
                2.40573469919661,
                4.692178623435809,
                9.307821376564192,
                11.59426530080339,
            ],
            0.19263003603444198,
        ),
        (
            nn::InterpolationMode::Bicubic,
            true,
            [
                5.124752865318431,
                7.242544646212991,
                11.338371672532325,
                13.456163453426884,
            ],
            0.04686660035483908,
        ),
    ] {
        let x = Tensor::parameter((0..15).map(f64::from).collect(), [1, 1, 3, 5])?;
        let actual = f::interpolate_antialias(&x, [2, 2], mode, align)?;
        close(&actual.data(), &y, 1e-11);
        actual.sum()?.backward()?;
        let dx = x.grad().unwrap();
        close(&[dx[0], dx.iter().sum()], &[first_gradient, 4.0], 1e-12);
    }
    Ok(())
}

#[test]
fn rotary_layout_broadcast_partial_rotation_and_table_gradients() -> Result<()> {
    for (layout, expected, dx, dc, ds) in [
        (
            f::RotaryLayout::Interleaved,
            [-2., 1., 3., 4., 5.],
            [1., -1., 1., 1., 1.],
            [3., 7.],
            [-1., -1.],
        ),
        (
            f::RotaryLayout::SplitHalf,
            [-3., 2., 1., 4., 5.],
            [1., 1., -1., 1., 1.],
            [4., 6.],
            [-2., -2.],
        ),
    ] {
        let x = Tensor::parameter(vec![1., 2., 3., 4., 5.], [1, 1, 5])?;
        let cos = Tensor::parameter(vec![0., 1.], [1, 2])?;
        let sin = Tensor::parameter(vec![1., 0.], [1, 2])?;
        let y = f::rotary_embedding(&x, &cos, &sin, layout)?;
        assert_eq!(y.data(), expected);
        y.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), dx);
        assert_eq!(cos.grad().unwrap(), dc);
        assert_eq!(sin.grad().unwrap(), ds);
        assert!(
            f::rotary_embedding(&x, &Tensor::ones(&[3, 2])?, &Tensor::ones(&[3, 2])?, layout)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn explicit_weight_functions_and_negative_branch_at_zero() -> Result<()> {
    let x = Tensor::parameter(vec![-1., 0., 2., -2.], [2, 2])?;
    let a = Tensor::parameter(vec![0.5, 0.25], [2])?;
    let z = f::prelu(&x, &a)?;
    assert_eq!(z.data(), [-0.5, 0., 2., -0.5]);
    z.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0.5, 0.25, 1., 0.25]);
    assert_eq!(a.grad().unwrap(), [-1., -2.]);
    assert_eq!(
        f::prelu(&x.to_dtype(DType::F32)?, &a.to_dtype(DType::F32)?)?.dtype(),
        DType::F32
    );
    let table = Tensor::parameter(vec![8., 1., 2.], [3, 1])?;
    let ids = Tensor::from_i64(vec![0, 1, 1, 2], [2, 2])?;
    let z = f::embedding_bag(
        &ids,
        &table,
        None,
        None,
        f::EmbeddingBagOptions {
            mode: nn::EmbeddingBagMode::Sum,
            padding_idx: Some(0),
            ..Default::default()
        },
    )?;
    assert_eq!(z.data(), [1., 3.]);
    z.sum()?.backward()?;
    assert_eq!(table.grad().unwrap(), [0., 2., 1.]);
    assert_eq!(table.data()[0], 8.);
    let weights = Tensor::parameter(vec![1., 2., 3., 4.], [1, 2, 2])?;
    let z = f::bilinear(
        &Tensor::new(vec![1., 2.], [2])?,
        &Tensor::new(vec![3., 4.], [2])?,
        &weights,
        None,
    )?;
    assert_eq!(z.data(), [61.]);
    z.sum()?.backward()?;
    assert_eq!(weights.grad().unwrap(), [3., 4., 6., 8.]);
    Ok(())
}

#[test]
fn functional_norm_updates_running_statistics_and_reloads_eval() -> Result<()> {
    let x = Tensor::parameter(vec![1., 3., 3., 5.], [2, 1, 2])?;
    let m = Tensor::zeros(&[1])?;
    let v = Tensor::ones(&[1])?;
    let b = Tensor::parameter(vec![0.25], [1])?;
    let cfg = f::ChannelNormOptions {
        momentum: 1.,
        ..Default::default()
    };
    let y = f::batch_norm(&x, Some((&m, &v)), None, Some(&b), cfg)?;
    close(&m.data(), &[3.], 1e-12);
    close(&v.data(), &[8. / 3.], 1e-12);
    y.sum()?.backward()?;
    assert_eq!(b.grad().unwrap(), [4.]);
    let eval = f::batch_norm(
        &x,
        Some((&m, &v)),
        None,
        None,
        f::ChannelNormOptions {
            use_input_stats: false,
            ..cfg
        },
    )?;
    close(
        &eval.data(),
        &[
            -2. / (8. / 3. + cfg.eps).sqrt(),
            0.,
            0.,
            2. / (8. / 3. + cfg.eps).sqrt(),
        ],
        1e-12,
    );
    let z = f::instance_norm(&x, Some((&m, &v)), None, None, cfg)?;
    let c = 1. / (1. + cfg.eps).sqrt();
    close(&z.data(), &[-c, c, -c, c], 1e-12);
    close(&v.data(), &[2.], 1e-12);
    assert!(f::batch_norm(&x, Some((&m, &m)), None, None, cfg).is_err());
    Ok(())
}

#[test]
fn functional_pooling_accepts_unbatched_images_and_sequences() -> Result<()> {
    let x = Tensor::parameter(vec![1., 3., 2., 4.], [1, 2, 2])?;
    let y = f::avg_pool2d(&x, nn::PoolConfig::new([2, 2]))?;
    assert_eq!(y.shape(), [1, 1, 1]);
    assert_eq!(y.data(), [2.5]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [0.25; 4]);
    assert_eq!(f::max_pool2d(&x, nn::PoolConfig::new([2, 2]))?.data(), [4.]);
    assert_eq!(
        f::adaptive_avg_pool3d(&x.reshape(&[1, 1, 2, 2])?, [1; 3])?.data(),
        [2.5]
    );
    assert_eq!(
        f::lp_pool1d(&x.reshape(&[1, 4])?, 1., nn::PoolConfig::new([2]))?.data(),
        [4., 6.]
    );
    assert!(f::avg_pool1d(&x, nn::PoolConfig::new([2, 2])).is_err());
    Ok(())
}

#[test]
fn functional_vision_and_distance_aliases_keep_shapes_and_values() -> Result<()> {
    let x = Tensor::new(vec![1., 2., 3., 4.], [1, 1, 2, 2])?;
    let patches = f::unfold(&x, nn::Unfold::new([2, 2]))?;
    let restored = f::fold(&patches, nn::Fold::new([2, 2], [2, 2]))?;
    assert_eq!(restored.data(), x.data());
    assert_eq!(
        f::pixel_shuffle(&f::pixel_unshuffle(&x, 2)?, 2)?.data(),
        x.data()
    );
    let expected = [1., 1.5, 2., 2., 2.5, 3., 3., 3.5, 4.];
    assert_eq!(f::upsample_bilinear(&x, [3, 3])?.data(), expected);
    assert_eq!(
        nn::UpsamplingBilinear2d::new([3, 3]).forward(&x)?.data(),
        expected
    );
    assert_eq!(
        nn::UpsamplingNearest2d::new([1, 1]).forward(&x)?.data(),
        [1.]
    );
    assert_eq!(f::upsample_nearest(&x, &[1, 1])?.data(), [1.]);
    let batch = Tensor::new(vec![3., 4., 0., 5.], [2, 2])?;
    close(
        &nn::CosineSimilarity::default()
            .forward_pair(&batch, &batch)?
            .data(),
        &[1., 1.],
        1e-12,
    );
    let distance = nn::PairwiseDistance {
        eps: 0.,
        ..Default::default()
    };
    assert_eq!(
        distance
            .forward_pair(&batch, &Tensor::zeros(&[2, 2])?)?
            .data(),
        [5., 5.]
    );
    Ok(())
}

#[test]
fn all_pooling_ranks_accept_spatial_output_sizes_and_restore_indices() -> Result<()> {
    macro_rules! rank {
        ($d:literal, $max:path, $avg:path, $lp:path, $unpool:path, $adaptive:path) => {{
            let mut shape = vec![1];
            shape.extend([2; $d]);
            let count = 1usize << $d;
            let input = Tensor::new((1..=count).map(|n| n as f64).collect(), shape.clone())?;
            let kernel = [2; $d];
            let pooled = $max(&input, nn::PoolConfig::new(kernel))?;
            assert_eq!(pooled.data(), [count as f64]);
            assert_eq!(
                $avg(&input, nn::PoolConfig::new(kernel))?.data(),
                [(1 + count) as f64 / 2.]
            );
            assert_eq!(
                $lp(&input, 1., nn::PoolConfig::new(kernel))?.data(),
                [(count * (count + 1) / 2) as f64]
            );
            assert_eq!($adaptive(&input, [1; $d])?.data(), pooled.data());
            let indices = Tensor::from_i64(vec![count as i64 - 1], pooled.shape())?;
            let unpooled = $unpool(
                &pooled,
                &indices,
                nn::PoolConfig::new(kernel),
                Some(&kernel),
            )?;
            assert_eq!(unpooled.shape(), shape);
            assert_eq!(unpooled.data()[count - 1], count as f64);
            assert_eq!(unpooled.data().iter().sum::<f64>(), count as f64);
        }};
    }
    rank!(
        1,
        f::max_pool1d,
        f::avg_pool1d,
        f::lp_pool1d,
        f::max_unpool1d,
        f::adaptive_max_pool1d
    );
    rank!(
        2,
        f::max_pool2d,
        f::avg_pool2d,
        f::lp_pool2d,
        f::max_unpool2d,
        f::adaptive_max_pool2d
    );
    rank!(
        3,
        f::max_pool3d,
        f::avg_pool3d,
        f::lp_pool3d,
        f::max_unpool3d,
        f::adaptive_max_pool3d
    );
    Ok(())
}

#[test]
fn transformer_matches_encoder_decoder_composition_and_restores_state() -> Result<()> {
    let mut config = nn::TransformerConfig::new(4, 2);
    config.feedforward_dim = 8;
    config.dropout = 0.0;
    let mut m = nn::Transformer::new(config.clone(), 1, 1, &mut Rng::new(3))?;
    let src = Tensor::parameter(vec![0.1, 0.5, 0.4, 0.9, 0., 0.3, 0.8, 1.], [1, 2, 4])?;
    let tgt = Tensor::parameter(vec![0.2, -0.3, 0., 0.9], [1, 1, 4])?;
    let y = m.forward_pair(&src, &tgt)?;
    let expected = m
        .decoder
        .forward_with_memory(&tgt, &m.encoder.forward(&src)?, false)?;
    assert_eq!(y.data(), expected.data());
    y.backward_with_grad(&[0., 1., -2., 3.])?;
    assert!(src.grad().unwrap().iter().any(|v| v.abs() > 1e-12));
    assert!(tgt.grad().unwrap().iter().any(|v| v.abs() > 1e-12));
    m.eval();
    let mut fork = nn::Transformer::new(config, 1, 1, &mut Rng::new(9))?;
    fork.load_state_dict(&m.state_dict())?;
    fork.load_mode_states(&m.named_mode_states())?;
    assert!(!fork.decoder.is_training());
    assert_eq!(
        fork.forward_pair(&src, &tgt)?.data(),
        m.forward_pair(&src, &tgt)?.data()
    );
    Ok(())
}
