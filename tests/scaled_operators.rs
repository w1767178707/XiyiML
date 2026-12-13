use xiyiml::{
    DType, Result, Tensor,
    nn::functional::{
        LowPrecisionFormat::{self, E2M1FnX2, E4M3Fn, E5M2},
        Scale, ScaleValues, ScaledOperand, ScalingType, SwizzleType, scaled_addmm, scaled_addmm_,
        scaled_grouped_mm, scaled_mm,
    },
};

fn fixture(name: &str) -> Vec<f64> {
    let data = include_str!("fixtures/scaled_operators_cpu.txt")
        .lines()
        .filter_map(|l| l.split_once('='))
        .find(|(k, _)| *k == name)
        .unwrap()
        .1;
    data.split(',').map(|x| x.parse().unwrap()).collect()
}

fn repeated(pattern: &[u8], len: usize) -> Vec<u8> {
    pattern.iter().copied().cycle().take(len).collect()
}

#[test]
fn parallel_scaled_mm_matches_one_thread_for_rectangular_transposed_weights() -> Result<()> {
    let previous = xiyiml::cpu::num_threads();
    let (m, n, k) = (131, 127, 191);
    let bytes_a = repeated(&[56, 64, 48, 184, 192, 168], m * k);
    let bytes_b = repeated(&[60, 192, 64, 56, 188], n * k);
    let scales = [Scale::tensor(0.3)];
    let a = ScaledOperand::new(&bytes_a, &[m, k], E4M3Fn, &scales)?;
    let b = ScaledOperand::new(&bytes_b, &[n, k], E5M2, &scales)?.transpose();
    xiyiml::cpu::set_num_threads(1)?;
    let serial = scaled_mm(&a, &b, None, DType::F32)?.data_f32_bits()?;
    xiyiml::cpu::set_num_threads(4)?;
    let parallel = scaled_mm(&a, &b, None, DType::F32)?.data_f32_bits()?;
    xiyiml::cpu::set_num_threads(previous)?;
    assert_eq!(serial, parallel);
    Ok(())
}

fn matrices() -> (Vec<u8>, Vec<u8>) {
    (
        repeated(&[56, 64, 48, 184, 192, 168], 512),
        repeated(&[60, 192, 64, 56, 188], 512),
    )
}

#[test]
fn native_pytorch_fp8_and_fused_addmm() -> Result<()> {
    let (a, b) = matrices();
    let (sa, sb) = ([Scale::tensor(0.5)], [Scale::tensor(2.)]);
    let x = ScaledOperand::new(&a, &[16, 32], E4M3Fn, &sa)?;
    let w = ScaledOperand::new(&b, &[16, 32], E5M2, &sb)?.transpose();
    assert_eq!(
        scaled_mm(&x, &w, None, DType::F32)?.data(),
        fixture("native_fp8")
    );
    let input = Tensor::full(&[16, 16], 0.375, DType::F16)?;
    input.set_requires_grad(true)?;
    let y = scaled_addmm(&input, &x, &w, -2., 0.25)?;
    assert_eq!(y.dtype(), DType::F16);
    assert_eq!(y.data(), fixture("scaled_addmm"));
    y.sum()?.backward()?;
    assert_eq!(input.grad().unwrap(), vec![-2.; 256]);
    let mut dest = input.detach();
    let alias = dest.clone();
    scaled_addmm_(&mut dest, &x, &w, -2., 0.25)?;
    assert_eq!(alias.data(), y.data());
    Ok(())
}

#[test]
fn every_fp8_bit_pattern_and_packed_fp4() -> Result<()> {
    let raw: Vec<_> = (0..=255u8).collect();
    let scales = [Scale::tensor(1.)];
    let one = ScaledOperand::new(&[56], &[1, 1], E4M3Fn, &scales)?;
    for (format, name) in [(E4M3Fn, "e4m3"), (E5M2, "e5m2")] {
        let x = ScaledOperand::new(&raw, &[256, 1], format, &scales)?;
        let result = scaled_mm(&x, &one, None, DType::F32)?;
        for (index, (value, expected)) in result.data().into_iter().zip(fixture(name)).enumerate() {
            assert!(
                value == expected || (value.is_nan() && expected.is_nan()),
                "{name} byte {index}"
            );
        }
    }
    let x = ScaledOperand::new(
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
        &[1, 16],
        E2M1FnX2,
        &scales,
    )?;
    let identity: Vec<_> = (0..256)
        .map(|i| if i / 16 == i % 16 { 56 } else { 0 })
        .collect();
    let w = ScaledOperand::new(&identity, &[16, 16], E4M3Fn, &scales)?;
    assert_eq!(
        scaled_mm(&x, &w, None, DType::F32)?.data(),
        [
            0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.
        ]
    );
    let packed_w = ScaledOperand::new(&[0x21, 0x43], &[2, 2], E2M1FnX2, &scales)?;
    let ones = ScaledOperand::new(&[56, 56], &[1, 2], E4M3Fn, &scales)?;
    assert_eq!(
        scaled_mm(&ones, &packed_w.transpose(), None, DType::F32)?.data(),
        [1.5, 3.5]
    );
    Ok(())
}

#[test]
fn upstream_swizzled_bytes_cross_tile_and_padding_boundaries() -> Result<()> {
    let raw = repeated(&[56, 192, 40, 48, 72], 135 * 160);
    let ones = [56; 160];
    let unit = [Scale::tensor(1.)];
    let w = ScaledOperand::new(&ones, &[160, 1], E4M3Fn, &unit)?;
    for (swizzle, name) in [
        (SwizzleType::Swizzle32_4_4, "swizzle_32_4_4"),
        (SwizzleType::Swizzle32_8, "swizzle_32_8"),
    ] {
        let bytes: Vec<_> = fixture(name).into_iter().map(|v| v as u8).collect();
        let scales = [Scale {
            recipe: ScalingType::BlockWise1x16,
            swizzle,
            values: ScaleValues::E8M0(&bytes),
        }];
        let x = ScaledOperand::new(&raw, &[135, 160], E4M3Fn, &scales)?;
        assert_eq!(
            scaled_mm(&x, &w, None, DType::F32)?.data(),
            fixture("swizzled_product")
        );
        assert_eq!(
            scaled_mm(&w.transpose(), &x.transpose(), None, DType::F32)?.data(),
            fixture("swizzled_product")
        );
    }
    Ok(())
}

#[test]
fn row_block_and_multi_level_scales() -> Result<()> {
    let one = [Scale::tensor(1.)];
    for (recipe, rows, k, outer, k_block) in [
        (ScalingType::RowWise, 3usize, 9usize, 1, 9),
        (ScalingType::BlockWise1x32, 2, 65, 1, 32),
        (ScalingType::BlockWise1x128, 2, 131, 1, 128),
        (ScalingType::BlockWise128x128, 129, 131, 128, 128),
    ] {
        let count = rows.div_ceil(outer) * k.div_ceil(k_block);
        let factors: Vec<f32> = (1..=count).map(|v| v as f32).collect();
        let scales = [
            Scale {
                recipe,
                swizzle: SwizzleType::NoSwizzle,
                values: ScaleValues::F32(&factors),
            },
            Scale::tensor(2.),
        ];
        let data = vec![56; rows * k];
        let rhs = vec![56; k];
        let x = ScaledOperand::new(&data, &[rows, k], E4M3Fn, &scales)?;
        let w = ScaledOperand::new(&rhs, &[k, 1], E4M3Fn, &one)?;
        let expected: Vec<f64> = (0..rows)
            .map(|r| {
                (0..k)
                    .map(|p| {
                        f64::from(factors[(r / outer) * k.div_ceil(k_block) + p / k_block]) * 2.
                    })
                    .sum()
            })
            .collect();
        assert_eq!(scaled_mm(&x, &w, None, DType::F32)?.data(), expected);
    }
    let scales = [
        Scale {
            recipe: ScalingType::BlockWise1x16,
            swizzle: SwizzleType::NoSwizzle,
            values: ScaleValues::E4M3Fn(&[48]),
        },
        Scale::tensor(2.),
    ];
    let x = ScaledOperand::new(&[0x43], &[1, 2], E2M1FnX2, &scales)?;
    assert_eq!(
        scaled_mm(&x, &x.transpose(), None, DType::F32)?.item()?,
        6.25
    );
    Ok(())
}

#[test]
fn grouped_contraction_matches_pytorch_slices() -> Result<()> {
    let (a, b) = matrices();
    let (sa, sb) = ([Scale::tensor(0.5)], [Scale::tensor(2.)]);
    let x = ScaledOperand::new(&a, &[16, 32], E4M3Fn, &sa)?;
    let w = ScaledOperand::new(&b, &[16, 32], E5M2, &sb)?.transpose();
    let offsets = Tensor::from_i64(vec![7, 7, 32], vec![3])?;
    let y = scaled_grouped_mm(&x, &w, Some(&offsets), None, DType::F32)?;
    assert_eq!(y.shape(), [3, 16, 16]);
    assert_eq!(y.data(), fixture("grouped_k"));
    let rows: Vec<_> = (0..48).map(|i| (i % 7 + 1) as f32).collect();
    let blocks: Vec<_> = fixture("grouped_blocks")
        .into_iter()
        .map(|x| x as u8)
        .collect();
    let scale_a = [Scale {
        recipe: ScalingType::RowWise,
        swizzle: SwizzleType::NoSwizzle,
        values: ScaleValues::F32(&rows),
    }];
    let scale_b = [Scale {
        recipe: ScalingType::BlockWise1x16,
        swizzle: SwizzleType::Swizzle32_4_4,
        values: ScaleValues::E8M0(&blocks),
    }];
    let x = ScaledOperand::new(&a, &[16, 32], E4M3Fn, &scale_a)?.with_grouped_scales();
    let w = ScaledOperand::new(&b, &[16, 32], E5M2, &scale_b)?
        .transpose()
        .with_grouped_scales();
    let y = scaled_grouped_mm(&x, &w, Some(&offsets), None, DType::F32)?;
    assert_eq!(y.data(), fixture("grouped_local_scales"));
    assert!(scaled_mm(&x, &w, None, DType::F32).is_err());
    Ok(())
}

#[test]
fn grouped_rows_columns_and_batch_scales() -> Result<()> {
    let sa = [Scale::tensor(1.)];
    let sb = [Scale {
        recipe: ScalingType::TensorWise,
        swizzle: SwizzleType::NoSwizzle,
        values: ScaleValues::F32(&[2., 3.]),
    }];
    let x = ScaledOperand::new(&[56; 6], &[3, 2], E4M3Fn, &sa)?;
    let batch = ScaledOperand::new(&[56; 8], &[2, 2, 2], E4M3Fn, &sb)?;
    let ends = Tensor::from_i64(vec![1, 2], vec![2])?;
    assert_eq!(
        scaled_grouped_mm(&x, &batch, Some(&ends), None, DType::F32)?.data(),
        [4., 4., 6., 6., 0., 0.]
    );
    assert_eq!(
        scaled_grouped_mm(&batch, &x.transpose(), Some(&ends), None, DType::F32)?.data(),
        [4., 6., 0., 4., 6., 0.]
    );
    let bias = Tensor::full(&[2], 1., DType::BF16)?;
    bias.set_requires_grad(true)?;
    let y = scaled_grouped_mm(&batch, &batch, None, Some(&bias), DType::BF16)?;
    assert_eq!(y.shape(), [2, 2, 2]);
    assert_eq!(y.data(), [9., 9., 9., 9., 19., 19., 19., 19.]);
    y.sum()?.backward()?;
    assert_eq!(bias.grad().unwrap(), [4., 4.]);
    Ok(())
}

#[test]
fn zero_coefficients_empty_products_and_fused_rounding() -> Result<()> {
    let scales = [Scale::tensor(1.)];
    let nan = ScaledOperand::new(&[127], &[1, 1], E4M3Fn, &scales)?;
    let unit = ScaledOperand::new(&[56], &[1, 1], E4M3Fn, &scales)?;
    let addend = Tensor::full(&[1, 1], 2., DType::F16)?;
    assert_eq!(scaled_addmm(&addend, &nan, &unit, 3., 0.)?.item()?, 6.);
    let invalid = Tensor::full(&[1, 1], f64::NAN, DType::F16)?;
    invalid.set_requires_grad(true)?;
    let y = scaled_addmm(&invalid, &unit, &unit, 0., 1.)?;
    assert_eq!(y.item()?, 1.);
    y.backward()?;
    assert_eq!(invalid.grad().unwrap(), [0.]);
    let x = ScaledOperand::new(&[], &[3, 0], E4M3Fn, &scales)?;
    assert_eq!(
        scaled_mm(&x, &x.transpose(), None, DType::F16)?.data(),
        vec![0.; 9]
    );
    let scaled = [Scale::tensor(1.001)];
    let x = ScaledOperand::new(&[56], &[1, 1], E4M3Fn, &scaled)?;
    let minus = Tensor::full(&[1, 1], -1., DType::BF16)?;
    assert_eq!(scaled_mm(&x, &unit, None, DType::BF16)?.item()?, 1.);
    assert!(scaled_addmm(&minus, &x, &unit, 1., 1.)?.item()? > 0.0009);
    Ok(())
}

#[test]
fn invalid_shapes_scales_groups_and_inplace_failure() -> Result<()> {
    let scales = [Scale::tensor(1.)];
    assert!(ScaledOperand::new(&[], &[usize::MAX, 2], E4M3Fn, &scales).is_err());
    assert!(ScaledOperand::new(&[], &[1, 3], E2M1FnX2, &scales).is_err());
    assert!(ScaledOperand::new(&[56], &[1, 1], LowPrecisionFormat::E4M3Fn, &[]).is_err());
    let x = ScaledOperand::new(&[56; 4], &[2, 2], E4M3Fn, &scales)?;
    let incorrect = [Scale {
        recipe: ScalingType::RowWise,
        swizzle: SwizzleType::NoSwizzle,
        values: ScaleValues::Scalar(1.),
    }];
    let bad = ScaledOperand::new(&[56; 4], &[2, 2], E4M3Fn, &incorrect)?;
    let mut input = Tensor::full(&[2, 2], 42., DType::F16)?;
    let version = input.version();
    assert!(scaled_addmm_(&mut input, &x, &bad, 1., 1.).is_err());
    assert_eq!(input.data(), [42.; 4]);
    assert_eq!(input.version(), version);
    assert!(scaled_mm(&x, &x, None, DType::F64).is_err());
    assert!(scaled_mm(&x, &x, Some(&input), DType::F16).is_err());
    assert!(scaled_grouped_mm(&x, &x, None, None, DType::F32).is_err());
    for ends in [vec![2, 1], vec![-1], vec![3]] {
        let len = ends.len();
        let offs = Tensor::from_i64(ends, vec![len])?;
        assert!(scaled_grouped_mm(&x, &x, Some(&offs), None, DType::F32).is_err());
    }
    Ok(())
}
