use xiyiml::{DType, Result, Tensor, nn::functional as cpu};
use xiyiml_gpu::{
    Gpu,
    quantization::{LowPrecisionFormat::*, *},
};

fn fixture(key: &str) -> Vec<f64> {
    include_str!("../../../tests/fixtures/scaled_operators_cpu.txt")
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(name, _)| *name == key)
        .unwrap()
        .1
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn repeat(values: &[u8], count: usize) -> Vec<u8> {
    values.iter().copied().cycle().take(count).collect()
}

#[test]
#[ignore = "requires Vulkan"]
fn device_fp8_products_and_packing_match_cpu_and_pytorch() -> Result<()> {
    let gpu = Gpu::new()?;
    pytorch_packed_products_and_all_fp8_codes(&gpu)?;
    packed_block_scales_and_partial_tiles(&gpu)?;
    mx_pack_to_product_stays_on_device_and_matches_cpu_bytes(&gpu)?;
    pytorch_mx_bytes_and_nonfinite_blocks(&gpu)
}

fn pytorch_packed_products_and_all_fp8_codes(gpu: &Gpu) -> Result<()> {
    let bytes: Vec<u8> = (0..=255).collect();
    for (fmt, key) in [(E4M3Fn, "e4m3"), (E5M2, "e5m2")] {
        let a = GpuScaledOperand::new(gpu, &bytes, &[256, 1], fmt, &[Scale::tensor(1.)])?;
        let decoded = a.dequantize(true)?.to_cpu()?.data();
        for (i, (v, w)) in decoded.iter().copied().zip(fixture(key)).enumerate() {
            assert!(
                v == w || (v.is_nan() && w.is_nan()),
                "{key} byte {i}: {v} != {w}"
            );
        }
    }
    let a = GpuScaledOperand::new(
        gpu,
        &repeat(&[56, 64, 48, 184, 192, 168], 512),
        &[16, 32],
        E4M3Fn,
        &[Scale::tensor(0.5)],
    )?;
    let b = GpuScaledOperand::new(
        gpu,
        &repeat(&[60, 192, 64, 56, 188], 512),
        &[16, 32],
        E5M2,
        &[Scale::tensor(2.)],
    )?
    .transpose();
    let mut input = gpu.upload(&Tensor::full(&[16, 16], 0.375, DType::F32)?)?;
    let before = gpu.transfer_stats();
    let product = scaled_mm(&a, &b, None, DType::F32)?;
    let fused = scaled_addmm(&input, &a, &b, -2., 0.25)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
        (0, 0, 0)
    );
    assert_eq!(product.to_cpu()?.data(), fixture("native_fp8"));
    assert_eq!(fused.to_cpu()?.data(), fixture("scaled_addmm"));
    let grouped = scaled_grouped_mm(&a, &b, &[7, 7, 32], None, DType::F32)?;
    assert_eq!(grouped.shape(), [3, 16, 16]);
    assert_eq!(grouped.to_cpu()?.data(), fixture("grouped_k"));
    assert!(scaled_grouped_mm(&a, &b, &[6, 5, 32], None, DType::F32).is_err());
    assert_eq!(scaled_mm_bias_vjp(&input)?.to_cpu()?.data(), [6.; 16]);
    assert_eq!(
        scaled_addmm_input_vjp(&input, -2.)?.to_cpu()?.data(),
        [-0.75; 256]
    );
    let alias = input.clone();
    scaled_addmm_(&mut input, &a, &b, -2., 0.25)?;
    assert_eq!(alias.to_cpu()?.data(), fixture("scaled_addmm"));
    let nan = gpu.upload(&Tensor::full(&[16, 16], f64::NAN, DType::F32)?)?;
    assert_eq!(
        scaled_addmm_input_vjp(&nan, 0.)?.to_cpu()?.data(),
        [0.; 256]
    );
    assert_eq!(
        scaled_addmm(&nan, &a, &b, 0., 1.)?.to_cpu()?.data(),
        fixture("native_fp8")
    );
    assert!(scaled_mm(&a, &b, Some(&nan), DType::F32).is_err());
    assert!(scaled_mm(&a, &b, None, DType::F64).is_err());
    Ok(())
}

fn packed_block_scales_and_partial_tiles(gpu: &Gpu) -> Result<()> {
    let nv = GpuScaledOperand::new(
        gpu,
        &[0x43],
        &[1, 2],
        E2M1FnX2,
        &[
            Scale {
                recipe: ScalingType::BlockWise1x16,
                swizzle: SwizzleType::NoSwizzle,
                values: ScaleValues::E4M3Fn(&[48]),
            },
            Scale::tensor(2.),
        ],
    )?;
    assert_eq!(
        scaled_mm(&nv, &nv.clone().transpose(), None, DType::F32)?
            .to_cpu()?
            .item()?,
        6.25
    );
    let raw = repeat(&[56, 192, 40, 48, 72], 135 * 160);
    let ones = GpuScaledOperand::new(gpu, &[56; 160], &[160, 1], E4M3Fn, &[Scale::tensor(1.)])?;
    for (swizzle, key) in [
        (SwizzleType::Swizzle32_4_4, "swizzle_32_4_4"),
        (SwizzleType::Swizzle32_8, "swizzle_32_8"),
    ] {
        let table: Vec<_> = fixture(key).iter().map(|x| *x as u8).collect();
        let scale = Scale {
            recipe: ScalingType::BlockWise1x16,
            swizzle,
            values: ScaleValues::E8M0(&table),
        };
        let x = GpuScaledOperand::new(gpu, &raw, &[135, 160], E4M3Fn, &[scale])?;
        assert_eq!(
            scaled_mm(&x, &ones, None, DType::F32)?.to_cpu()?.data(),
            fixture("swizzled_product")
        );
        assert_eq!(
            scaled_mm(&ones.clone().transpose(), &x.transpose(), None, DType::F32)?
                .to_cpu()?
                .data(),
            fixture("swizzled_product")
        );
    }
    let a = GpuScaledOperand::new(
        gpu,
        &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
        &[2, 8],
        E2M1FnX2,
        &[Scale {
            recipe: ScalingType::RowWise,
            swizzle: SwizzleType::NoSwizzle,
            values: ScaleValues::E4M3Fn(&[56, 64]),
        }],
    )?;
    assert_eq!(
        a.dequantize(true)?.to_cpu()?.data(),
        [
            0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -1., -2., -3., -4., -6., -8., -12.
        ]
    );
    Ok(())
}

fn mx_pack_to_product_stays_on_device_and_matches_cpu_bytes(gpu: &Gpu) -> Result<()> {
    let values: Vec<_> = (0..64 * 96)
        .map(|i| (((i * 19 + 7) % 129) as f32 - 62.) * 0.03125)
        .collect();
    let x = Tensor::from_f32_values(values, vec![64, 96])?;
    let dev = gpu.upload(&x)?;
    for (swizzle_type, square) in [
        (SwizzleType::NoSwizzle, false),
        (SwizzleType::Swizzle32_4_4, false),
        (SwizzleType::Swizzle32_4_4, true),
    ] {
        let opt = QuantizeOptions {
            swizzle_type,
            scaling_type_use_square_block_size: square,
            ..Default::default()
        };
        let reference = cpu::quantize_tensor(&x, opt)?;
        let before = gpu.transfer_stats();
        let packed = quantize_tensor(&dev, opt)?;
        let rhs = packed.clone().transpose();
        let product = scaled_mm(&packed, &rhs, None, DType::F32)?;
        let stats = gpu.transfer_stats().since(before);
        assert_eq!(
            (stats.waits, stats.uploaded_bytes, stats.downloaded_bytes),
            (0, 0, 0)
        );
        let (data, scales) = packed.download_mxfp8()?;
        assert_eq!(scales, reference.scales);
        assert_eq!(data, reference.data);
        let table = [reference.scale()];
        let a = cpu::ScaledOperand::new(&reference.data, &x.shape(), E4M3Fn, &table)?;
        let expected = cpu::scaled_mm(&a, &a.transpose(), None, DType::F32)?;
        assert_eq!(product.to_cpu()?.data(), expected.data());
        let bias = Tensor::full(&[64], 0.003, DType::F32)?;
        for dtype in [DType::BF16, DType::F16] {
            let b = bias.to_dtype(dtype)?.to_dtype(DType::F32)?;
            let rounded = scaled_mm(&packed, &rhs, Some(&gpu.upload(&b)?), dtype)?;
            let reference = expected.add(&b)?.to_dtype(dtype)?.data();
            for (i, (v, w)) in rounded
                .to_cpu()?
                .data()
                .into_iter()
                .zip(reference)
                .enumerate()
            {
                assert_eq!(v, w, "{dtype:?} rounded element {i}");
            }
        }
    }
    let opts = QuantizeOptions {
        swizzle_type: SwizzleType::Swizzle32_4_4,
        ..Default::default()
    };
    let (_, reverse) = quantize_tensor_dual(&dev, opts)?;
    let (_, ref_rev) = cpu::quantize_tensor_dual(&x, opts)?;
    assert_eq!(reverse.download_mxfp8()?, (ref_rev.data, ref_rev.scales));
    assert!(
        quantize_tensor(
            &dev,
            QuantizeOptions {
                dim: [1, 1],
                ..opts
            }
        )
        .is_err()
    );
    Ok(())
}

fn pytorch_mx_bytes_and_nonfinite_blocks(gpu: &Gpu) -> Result<()> {
    let data = (0..1024)
        .map(|i| ((i * 13 % 1021) as f64 - 500.) / 7. * if i % 32 == 0 { 17. } else { 1. })
        .collect();
    let x = gpu.upload(&Tensor::new_with_dtype(data, [32, 32], DType::F32)?)?;
    for (name, dim) in [("plain", [0, 1]), ("reverse", [1, 0])] {
        let mut refs = include_str!("../../../tests/fixtures/ann_parity_cpu.txt")
            .lines()
            .filter_map(|l| l.split_once(' '))
            .filter(|(key, _)| *key == name)
            .map(|(_, line)| {
                line.split_whitespace()
                    .map(|s| s.parse::<f64>().unwrap() as u8)
                    .collect::<Vec<_>>()
            });
        let packed = quantize_tensor(
            &x,
            QuantizeOptions {
                dim,
                ..Default::default()
            },
        )?;
        let (bytes, scales) = packed.download_mxfp8()?;
        assert_eq!(bytes, refs.next().unwrap());
        assert_eq!(scales, refs.next().unwrap());
    }
    let mut extreme = vec![0.0f32; 160];
    extreme[0] = -0.;
    extreme[32] = f32::NAN;
    extreme[64] = f32::INFINITY;
    extreme[96] = f32::from_bits(0x400000);
    extreme[128] = f32::MAX;
    let x = Tensor::from_f32_values(extreme, vec![5, 32])?;
    let expected = cpu::quantize_tensor(&x, Default::default())?;
    let q = quantize_tensor(&gpu.upload(&x)?, Default::default())?;
    assert_eq!(q.download_mxfp8()?, (expected.data, expected.scales));
    Ok(())
}
