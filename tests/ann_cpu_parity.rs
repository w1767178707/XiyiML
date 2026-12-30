use xiyiml::{
    DType, Result, Tensor,
    fft::ComplexTensor,
    nn::{self, Module, functional as f},
};

fn expected(name: &str) -> Vec<Vec<f64>> {
    include_str!("fixtures/ann_parity_cpu.txt")
        .lines()
        .filter_map(|line| {
            let (key, row) = line.split_once(' ')?;
            (key == name).then(|| {
                row.split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect()
            })
        })
        .collect()
}
fn compare(name: &str, actual: &[Vec<f64>]) {
    let reference = expected(name);
    assert_eq!(actual.len(), reference.len(), "{name}");
    for (row, (a, b)) in actual.iter().zip(reference).enumerate() {
        assert_eq!(a.len(), b.len(), "{name}");
        for (i, (&x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= 2e-11 * (1. + y.abs()),
                "{name} row {row} at {i}: {x} != {y}"
            );
        }
    }
}
fn values(shape: &[usize], offset: usize, complex: bool) -> Result<Tensor> {
    let mut data = Vec::new();
    for i in offset..offset + shape.iter().product::<usize>() {
        data.push(((i * 7 % 19) as f64 - 9.) / 8.);
        if complex {
            data.push(((i * 3 % 13) as f64 - 6.) / 4.);
        }
    }
    let mut size = shape.to_vec();
    if complex {
        size.push(2);
    }
    let t = Tensor::new(data, size)?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn check(name: &str, y: Tensor, xs: &[Tensor]) -> Result<()> {
    y.mul(&y)?.sum()?.backward()?;
    let mut result = vec![y.data()];
    result.extend(xs.iter().map(|x| x.grad().unwrap()));
    compare(name, &result);
    Ok(())
}
#[test]
fn complex_convolutions_match_pytorch_inputs_weights_and_bias() -> Result<()> {
    macro_rules! run {
        ($dim:literal,$conv:ident,$config:ident,$name:literal) => {{
            let x = values(&[&[1, 2][..], &[3; $dim]].concat(), 0, true)?;
            let w = values(&[&[2, 1][..], &[2; $dim]].concat(), 2, true)?;
            let b = values(&[2], 4, true)?;
            let c = ComplexTensor::from_interleaved;
            let y = f::$conv(
                &c(&x)?,
                &c(&w)?,
                Some(&c(&b)?),
                f::$config {
                    groups: 2,
                    ..Default::default()
                },
            )?;
            check($name, y.to_interleaved()?, &[x, w, b])?;
        }};
    }
    run!(1, complex_conv1d, ConvOptions, "conv1d");
    run!(2, complex_conv2d, ConvOptions, "conv2d");
    run!(3, complex_conv3d, ConvOptions, "conv3d");
    run!(
        1,
        complex_conv_transpose1d,
        ConvTransposeOptions,
        "conv_transpose1d"
    );
    run!(
        2,
        complex_conv_transpose2d,
        ConvTransposeOptions,
        "conv_transpose2d"
    );
    run!(
        3,
        complex_conv_transpose3d,
        ConvTransposeOptions,
        "conv_transpose3d"
    );
    Ok(())
}
#[test]
fn time_major_conv_and_optional_pool_axes_match_pytorch() -> Result<()> {
    let x = values(&[4, 2, 3], 0, false)?;
    let w = values(&[3, 3, 2], 2, false)?;
    let b = values(&[2], 4, false)?;
    check("conv_tbc", f::conv_tbc(&x, &w, &b, 1)?, &[x, w, b])?;
    let x = values(&[2, 4, 5], 0, false)?;
    check("avg", f::adaptive_avg_pool2d(&x, [None, Some(3)])?, &[x])?;
    let x = values(&[2, 4, 5], 0, false)?;
    let layer = nn::AdaptiveMaxPool2d::with_axes([None, Some(3)])?;
    check("max", layer.forward(&x)?, &[x])?;
    assert_eq!(
        layer.forward(&values(&[1, 2, 7, 4], 0, false)?)?.shape(),
        [1, 2, 7, 3]
    );
    assert!(nn::AdaptiveMaxPool3d::with_axes([None, Some(0), None]).is_err());
    Ok(())
}
fn bytes(x: &[u8]) -> Vec<f64> {
    x.iter().copied().map(f64::from).collect()
}
#[test]
fn mxfp8_layouts_match_pytorch_reference_bytes() -> Result<()> {
    use f::{QuantizeOptions, SwizzleType::Swizzle32_4_4, quantize_tensor, quantize_tensor_dual};
    let data = (0..1024)
        .map(|i| ((i * 13 % 1021) as f64 - 500.) / 7. * if i % 32 == 0 { 17. } else { 1. })
        .collect();
    let x = Tensor::new_with_dtype(data, [32, 32], DType::F32)?;
    let opts = QuantizeOptions {
        scaling_algorithm: f::ScalingAlgorithm::MxfpE8m0Ru,
        swizzle_type: Swizzle32_4_4,
        ..Default::default()
    };
    let (a, b) = quantize_tensor_dual(&x, opts)?;
    for (name, dim, packed) in [("plain", [0, 1], a), ("reverse", [1, 0], b)] {
        let plain = quantize_tensor(
            &x,
            QuantizeOptions {
                dim,
                ..Default::default()
            },
        )?;
        compare(name, &[bytes(&plain.data), bytes(&plain.scales)]);
        compare(&format!("{name}_packed"), &[bytes(&packed.scales)]);
        assert_eq!(plain.data, packed.data);
        assert_eq!(packed.strides, if dim[0] == 0 { [32, 1] } else { [1, 32] });
        assert_eq!(
            packed.scale_shape,
            if dim[0] == 0 { [1, 512] } else { [512, 1] }
        );
    }
    let square = quantize_tensor(
        &x,
        QuantizeOptions {
            scaling_type_use_square_block_size: true,
            ..opts
        },
    )?;
    compare("square", &[bytes(&square.data), bytes(&square.scales)]);
    let batch = x.unsqueeze(1)?.expand(&[32, 2, 32])?;
    let q = quantize_tensor(
        &batch,
        QuantizeOptions {
            dim: [0, -1],
            ..Default::default()
        },
    )?;
    assert_eq!(q.strides, [32, 1024, 1]);
    assert_eq!(q.data[..1024], q.data[1024..]);
    Ok(())
}
#[test]
fn mxfp8_special_values_rejected_layouts_and_scaled_product() -> Result<()> {
    let mut data = vec![0.; 96];
    data[32] = f64::INFINITY;
    data[64] = f64::NAN;
    let t = Tensor::new_with_dtype(data, [3, 32], DType::F32)?;
    let q = f::quantize_tensor(&t, Default::default())?;
    assert_eq!(q.scales, [0, 255, 255]);
    assert!(q.data[..32].iter().all(|&b| b == 0));
    assert!(q.data[32..].iter().all(|&b| b == 127));
    assert!(
        f::quantize_tensor(
            &t,
            f::QuantizeOptions {
                dim: [1, -1],
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(f::quantize_tensor(&t.to_dtype(DType::F64)?, Default::default()).is_err());
    assert!(f::quantize_tensor_dual(&t, Default::default()).is_err());
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let q = f::quantize_tensor(&Tensor::full(&[1, 32], 2., dtype)?, Default::default())?;
        let scales = [q.scale()];
        let v = f::ScaledOperand::new(&q.data, &q.shape, f::LowPrecisionFormat::E4M3Fn, &scales)?;
        assert_eq!(
            f::scaled_mm(&v, &v.transpose(), None, DType::F32)?.item()?,
            128.
        );
    }
    Ok(())
}
#[test]
fn imported_i32_offsets_and_inplace_activations() -> Result<()> {
    let ends = Tensor::from_i32(vec![1, 2], [2])?;
    assert_eq!(ends.data_i64()?, [1, 2]);
    let x = Tensor::full(&[2, 2], 1., DType::F32)?;
    assert_eq!(f::grouped_mm(&x, &x, Some(&ends))?.shape(), [2, 2, 2]);
    for selu in [true, false] {
        let leaf = values(&[4, 5], 0, false)?;
        let mut v = leaf.scale(1.)?;
        let y = if selu {
            f::selu(&leaf)?
        } else {
            f::celu(&leaf, 0.7)?
        };
        if selu {
            f::selu_(&mut v)?;
        } else {
            f::celu_(&mut v, 0.7)?;
        }
        assert_eq!(v.data(), y.data());
        v.sum()?.backward()?;
        let grad = leaf.grad().unwrap();
        leaf.zero_grad();
        y.sum()?.backward()?;
        assert_eq!(grad, leaf.grad().unwrap());
    }
    Ok(())
}

#[test]
fn flex_attention_skips_empty_blocks_and_differentiates_custom_scores() -> Result<()> {
    let q = values(&[1, 2, 6, 4], 0, false)?;
    let k = values(&[1, 1, 5, 4], 2, false)?;
    let v = values(&[1, 1, 5, 4], 4, false)?;
    let gain = Tensor::parameter(vec![0.7], [1])?;
    let mask = nn::BlockMask::new([1, 1, 6, 5], [2, 2], |_, _, i, j| {
        !(2..=3).contains(&i) && j <= i && i - j <= 2
    })?;
    let modify = |scores: &Tensor, tile: nn::ScoreTile<'_>| {
        let mut offset = Vec::new();
        for i in tile.query_start..tile.query_start + scores.shape()[0] {
            for &k in tile.key_indices {
                offset.push(((tile.head + i) as f64 - k as f64) / 8.);
            }
        }
        scores
            .mul(&gain)?
            .tanh()?
            .add(&Tensor::new(offset, scores.shape())?)
    };
    let opts = nn::AttentionOptions {
        enable_gqa: true,
        ..Default::default()
    };
    let y = nn::flex_attention(&q, &k, &v, Some(&modify), Some(&mask), opts)?;
    assert_eq!(y.shape(), [1, 2, 6, 4]);
    check("flex", y, &[q, k, v, gain])
}

#[test]
fn flex_attention_rejects_bad_masks_and_score_shapes() -> Result<()> {
    let x = values(&[1, 1, 3, 2], 0, false)?;
    let wrong = nn::BlockMask::new([1, 1, 3, 4], [1, 2], |_, _, _, _| true)?;
    assert!(nn::flex_attention(&x, &x, &x, None, Some(&wrong), Default::default()).is_err());
    assert!(
        nn::flex_attention(&x, &x, &x, Some(&|s, _| s.sum()), None, Default::default()).is_err()
    );
    Ok(())
}

#[test]
fn public_module_and_functional_paths_match_cpu_oracle() -> Result<()> {
    let up = nn::Upsample {
        output_size: vec![5],
        mode: nn::InterpolationMode::Linear,
        align_corners: false,
    };
    let cases: [(&str, &dyn Module); 6] = [
        ("LogSigmoid", &nn::LogSigmoid),
        ("Mish", &nn::Mish),
        (
            "Softplus",
            &nn::Softplus {
                beta: 1.2,
                threshold: 20.,
            },
        ),
        ("GLU", &nn::Glu::default()),
        ("LogSoftmax", &nn::LogSoftmax { axis: -1 }),
        ("Upsample", &up),
    ];
    for (name, layer) in cases {
        let x = values(&[2, 4, 6], 0, false)?;
        check(name, layer.forward(&x)?, &[x])?;
    }
    let x = values(&[2, 4, 6], 0, false)?;
    check("Upsample", f::upsample(&x, &[5], up.mode, false)?, &[x])?;
    let x = values(&[2, 4, 6], 0, false)?;
    check("lrn", f::local_response_norm(&x, 3, 1e-4, 0.75, 1.)?, &[x])?;
    for name in ["l1_loss", "mse_loss", "margin_ranking_loss"] {
        let x = values(&[9], 0, false)?;
        let target = values(&[9], 3, false)?;
        let reduction = xiyiml::loss::Reduction::None;
        let y = match name {
            "l1_loss" => f::l1_loss(&x, &target, reduction)?,
            "mse_loss" => f::mse_loss(&x, &target, reduction)?,
            _ => f::margin_ranking_loss(&x, &target, &x.detach().sign()?, 0.2, reduction)?,
        };
        check(name, y, &[x, target])?;
    }
    Ok(())
}

#[test]
fn gumbel_softmax_matches_pytorch_given_the_same_noise() -> Result<()> {
    for (hard, name) in [(false, "gumbel_soft"), (true, "gumbel_hard")] {
        let x = values(&[3, 4], 0, false)?;
        let y = f::gumbel_softmax(&x, 0.7, hard, -1, &mut xiyiml::random::Rng::new(17))?;
        check(name, y, &[x])?;
    }
    Ok(())
}
