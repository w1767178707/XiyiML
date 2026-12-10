use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/tensor_numeric_utils_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
            (
                name,
                if values.is_empty() {
                    vec![]
                } else {
                    values.split(',').map(|v| v.parse().unwrap()).collect()
                },
            )
        })
        .collect()
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= 2e-10 * (1. + b.abs()),
            "at {i}: {a} != {b}"
        );
    }
}
fn check(name: &str, y: Tensor, x: &Tensor) -> Result<()> {
    let reference = fixtures();
    close(&y.data(), &reference[&format!("{name}.out")[..]]);
    let g = y
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(x), None, true)?
        .remove(0);
    close(&g.data(), &reference[&format!("{name}.grad")[..]]);
    let direction = Tensor::new(
        (0..x.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
        x.shape(),
    )?;
    let h = g
        .mul(&direction)?
        .sum()?
        .gradients_with_zeros(std::slice::from_ref(x), None, false)?
        .remove(0);
    close(&h.data(), &reference[&format!("{name}.hvp")[..]]);
    assert!(x.grad().is_none());
    Ok(())
}
fn parameter(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(data, shape, dtype)?;
    x.set_requires_grad(true)?;
    Ok(x)
}

#[test]
fn nan_replacement_values_gradients_hvps_and_dtype_limits_match_pytorch() -> Result<()> {
    let x = Tensor::parameter(
        vec![f64::NAN, f64::INFINITY, -2., f64::NEG_INFINITY, 0., 3.],
        vec![2, 3],
    )?;
    check("replace", x.nan_to_num(Some(1.5), Some(4.), Some(-5.))?, &x)?;
    for (dtype, name) in [
        (DType::F16, "torch.float16"),
        (DType::BF16, "torch.bfloat16"),
        (DType::F32, "torch.float32"),
        (DType::F64, "torch.float64"),
    ] {
        let t = Tensor::new_with_dtype(
            vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0., 2.],
            vec![5],
            dtype,
        )?;
        let y = t.nan_to_num(None, None, None)?;
        assert_eq!(y.dtype(), dtype);
        close(&y.data(), &fixtures()[&format!("{name}.limits")[..]]);
        assert!(y.data()[3].is_sign_negative());
    }
    let x = Tensor::parameter(vec![f64::NAN, f64::NAN, 2.], vec![3])?;
    for (name, y) in [
        ("nansum.seed", x.nansum(&[], false)?),
        ("replace.seed", x.nan_to_num(None, None, None)?),
    ] {
        let seed = Tensor::full(&y.shape(), f64::NAN, DType::F64)?;
        let g = y
            .gradients(std::slice::from_ref(&x), Some(&seed), false)?
            .remove(0);
        close(&g.data(), &fixtures()[name]);
    }
    Ok(())
}

#[test]
fn nan_reductions_multiple_axes_strides_gradients_and_hvps_match_pytorch() -> Result<()> {
    let values = vec![
        f64::NAN,
        1.,
        2.,
        3.,
        f64::NAN,
        -2.,
        4.,
        2.,
        f64::NAN,
        -1.,
        0.,
        5.,
    ];
    for mean in [false, true] {
        for (case, (dims, keepdim)) in [(vec![0, -1], false), (vec![1], true), (vec![], false)]
            .into_iter()
            .enumerate()
        {
            let x = Tensor::parameter(values.clone(), vec![2, 3, 2])?;
            let y = if mean {
                x.nanmean(&dims, keepdim)?
            } else {
                x.nansum(&dims, keepdim)?
            };
            check(
                &format!("{}.{case}", if mean { "mean" } else { "sum" }),
                y,
                &x,
            )?;
        }
        let x = Tensor::parameter(values.clone(), vec![2, 3, 2])?.transpose(0, 2)?;
        let y = if mean {
            x.nanmean(&[0, 1], true)?
        } else {
            x.nansum(&[0, 1], true)?
        };
        assert_eq!(y.shape(), vec![1, 1, 2]);
        check(
            &format!("{}.strided", if mean { "mean" } else { "sum" }),
            y,
            &x,
        )?;
    }
    Ok(())
}

#[test]
fn nan_reductions_all_nan_empty_scalar_and_integer_semantics() -> Result<()> {
    let x = Tensor::parameter(vec![f64::NAN, f64::NAN, 2., f64::NAN], vec![2, 2])?;
    let y = x.nanmean(&[1], false)?;
    close(&y.data(), &fixtures()["mean.all_nan.out"]);
    close(
        &y.sum()?.gradients(std::slice::from_ref(&x), None, false)?[0].data(),
        &fixtures()["mean.all_nan.grad"],
    );
    assert_eq!(x.nansum(&[1], false)?.data(), vec![0., 2.]);
    let empty = Tensor::new(vec![], vec![2, 0, 3])?;
    assert_eq!(empty.nansum(&[1], false)?.data(), vec![0.; 6]);
    assert!(
        empty
            .nanmean(&[1], false)?
            .data()
            .iter()
            .all(|v| v.is_nan())
    );
    assert_eq!(empty.nanmean(&[2], true)?.shape(), vec![2, 0, 1]);
    let scalar = Tensor::parameter(vec![f64::NAN], vec![])?;
    assert_eq!(scalar.nansum(&[0], true)?.shape(), Vec::<usize>::new());
    assert!(scalar.nanmean(&[-1], true)?.data()[0].is_nan());
    let integers = Tensor::from_i64(vec![9_007_199_254_740_993, 2], vec![2])?;
    assert_eq!(
        integers.nansum(&[], false)?.data_i64()?,
        vec![9_007_199_254_740_995]
    );
    assert_eq!(
        integers.nan_to_num(None, None, None)?.data_i64()?,
        integers.data_i64()?
    );
    assert_eq!(
        Tensor::from_bool(vec![true, false, true], vec![3])?
            .nansum(&[], false)?
            .data_i64()?,
        vec![2]
    );
    assert!(integers.nanmean(&[], false).is_err());
    assert!(x.nansum(&[1, -1], false).is_err());
    assert!(x.nanmean(&[2], false).is_err());
    assert!(scalar.nansum(&[1], false).is_err());
    Ok(())
}

#[test]
fn low_precision_nanmean_uses_integer_counts_and_rounded_sum() -> Result<()> {
    for (dtype, name) in [
        (DType::F16, "torch.float16"),
        (DType::BF16, "torch.bfloat16"),
    ] {
        let x = parameter(vec![1.; 70_000], vec![70_000], dtype)?;
        let y = x.nanmean(&[], false)?;
        close(&y.data(), &fixtures()[&format!("{name}.large_mean")[..]]);
        let g = y
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        close(
            &g.data()[..3],
            &fixtures()[&format!("{name}.large_grad")[..]],
        );
        let differentiable = y.gradients(std::slice::from_ref(&x), None, true)?.remove(0);
        close(&differentiable.data(), &g.data());
    }
    Ok(())
}

#[test]
fn triangular_masks_batched_strides_gradients_hvps_and_indices_match_pytorch() -> Result<()> {
    for upper in [false, true] {
        for offset in [-3, -1, 0, 2, 4] {
            let x = Tensor::parameter(
                (0..24).map(|i| (i % 7) as f64 * 0.17 - 0.4).collect(),
                vec![2, 3, 4],
            )?
            .transpose(0, 2)?;
            let name = if upper { "upper" } else { "lower" };
            let y = if upper {
                x.triu(offset)?
            } else {
                x.tril(offset)?
            };
            check(&format!("{name}.{offset}"), y, &x)?;
            let coordinates = if upper {
                Tensor::triu_indices(3, 4, offset)?
            } else {
                Tensor::tril_indices(3, 4, offset)?
            };
            close(
                &coordinates.data(),
                &fixtures()[&format!("{name}.indices.{offset}")[..]],
            );
            assert_eq!(coordinates.dtype(), DType::I64);
        }
    }
    Ok(())
}

#[test]
fn triangular_masks_preserve_integer_bool_half_bits_and_select_nonfinite_values() -> Result<()> {
    let x = Tensor::from_i64(
        vec![i64::MIN, i64::MAX, 9_007_199_254_740_993, 0],
        vec![2, 2],
    )?
    .transpose(0, 1)?;
    assert_eq!(x.tril(0)?.data_i64()?, vec![i64::MIN, 0, i64::MAX, 0]);
    let b = Tensor::from_bool(vec![true; 6], vec![2, 3])?;
    assert_eq!(
        b.triu(0)?.data_bool()?,
        vec![true, true, true, false, true, true]
    );
    for dtype in [DType::F16, DType::BF16] {
        let bits = vec![0x8000, 0x7f81, 0x7c01, 0xffff];
        let t = if dtype == DType::F16 {
            Tensor::from_f16_bits(bits.clone(), vec![2, 2])?
        } else {
            Tensor::from_bf16_bits(bits.clone(), vec![2, 2])?
        };
        let y = t.tril(0)?;
        let out = if dtype == DType::F16 {
            y.data_f16_bits()?
        } else {
            y.data_bf16_bits()?
        };
        assert_eq!(out, vec![bits[0], 0, bits[2], bits[3]]);
        let z = t.nan_to_num(None, None, None)?;
        assert_eq!(
            if dtype == DType::F16 {
                z.data_f16_bits()?[0]
            } else {
                z.data_bf16_bits()?[0]
            },
            0x8000
        );
    }
    let nonfinite = Tensor::parameter(
        vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.],
        vec![2, 2],
    )?;
    assert_eq!(nonfinite.tril(-2)?.data(), vec![0.; 4]);
    assert_eq!(nonfinite.triu(2)?.data(), vec![0.; 4]);
    assert_eq!(
        nonfinite.tril(-2)?.gradients(
            std::slice::from_ref(&nonfinite),
            Some(&Tensor::full(&[2, 2], f64::NAN, DType::F64)?),
            false
        )?[0]
            .data(),
        vec![0.; 4]
    );
    assert!(Tensor::scalar(1.).tril(0).is_err());
    assert_eq!(
        Tensor::new(vec![], vec![2, 0, 4])?.tril(0)?.shape(),
        vec![2, 0, 4]
    );
    Ok(())
}

#[test]
fn triangular_indices_extreme_offsets_empty_shapes_and_count_validation() -> Result<()> {
    for rows in 0..7 {
        for cols in 0..7 {
            for offset in [isize::MIN, -8, -1, 0, 2, 8, isize::MAX] {
                for upper in [false, true] {
                    let mut r = vec![];
                    let mut c = vec![];
                    for row in 0..rows {
                        for col in 0..cols {
                            let delta = col as i128 - row as i128;
                            if if upper {
                                delta >= offset as i128
                            } else {
                                delta <= offset as i128
                            } {
                                r.push(row as i64);
                                c.push(col as i64);
                            }
                        }
                    }
                    let count = r.len();
                    r.extend(c);
                    let actual = if upper {
                        Tensor::triu_indices(rows, cols, offset)?
                    } else {
                        Tensor::tril_indices(rows, cols, offset)?
                    };
                    assert_eq!(actual.shape(), vec![2, count]);
                    assert_eq!(actual.data_i64()?, r);
                }
            }
        }
    }
    assert_eq!(
        Tensor::tril_indices(1_000_000_000, 1_000_000_000, isize::MIN)?.shape(),
        vec![2, 0]
    );
    assert_eq!(
        Tensor::triu_indices(1_000_000_000, 1_000_000_000, isize::MAX)?.shape(),
        vec![2, 0]
    );
    assert!(Tensor::tril_indices(i64::MAX as usize, i64::MAX as usize, 0).is_err());
    assert!(Tensor::triu_indices(usize::MAX, 0, 0).is_err());
    // A huge logical rectangle may have one coordinate; planning must neither
    // visit its empty rows nor round the surviving I64 index through F64.
    let extent = isize::MAX as usize;
    let last = extent as i64 - 1;
    assert_eq!(
        Tensor::tril_indices(extent, 1, -(isize::MAX - 1))?.data_i64()?,
        vec![last, 0]
    );
    assert_eq!(
        Tensor::triu_indices(1, extent, isize::MAX - 1)?.data_i64()?,
        vec![0, last]
    );
    Ok(())
}

#[test]
fn one_hot_inference_explicit_noncontiguous_empty_scalar_and_errors() -> Result<()> {
    let labels = Tensor::from_i64(vec![2, 0, 1, 1, 3, 0], vec![2, 3])?;
    let inferred = labels.one_hot(None)?;
    assert_eq!(inferred.shape(), vec![2, 3, 4]);
    close(&inferred.data(), &fixtures()["one_hot.inferred"]);
    close(
        &labels.transpose(0, 1)?.one_hot(Some(5))?.data(),
        &fixtures()["one_hot.explicit"],
    );
    assert_eq!(
        Tensor::from_i64(vec![], vec![2, 0])?
            .one_hot(Some(3))?
            .shape(),
        vec![2, 0, 3]
    );
    assert_eq!(
        Tensor::from_i64(vec![2], vec![])?
            .one_hot(None)?
            .data_i64()?,
        vec![0, 0, 1]
    );
    assert!(Tensor::from_i64(vec![], vec![0])?.one_hot(None).is_err());
    assert!(labels.one_hot(Some(0)).is_err());
    assert!(labels.one_hot(Some(3)).is_err());
    assert!(Tensor::from_i64(vec![-1], vec![1])?.one_hot(None).is_err());
    assert!(
        Tensor::from_i64(vec![i64::MAX], vec![1])?
            .one_hot(None)
            .is_err()
    );
    assert!(
        Tensor::from_bool(vec![true], vec![1])?
            .one_hot(None)
            .is_err()
    );
    assert!(
        Tensor::from_i64(vec![0], vec![1; 32])?
            .one_hot(Some(1))
            .is_err()
    );
    assert_eq!(
        xiyiml::nn::functional::one_hot(&labels, Some(4))?.data_i64()?,
        inferred.data_i64()?
    );
    Ok(())
}
