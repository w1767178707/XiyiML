use xiyiml::{
    DType, Result, Tensor,
    loss::{cross_entropy, cross_entropy_with_accuracy},
    nn::{Dropout, Identity, Module, Sequential},
    no_grad, train,
};

#[test]
fn hard_labels_match_original_order_in_both_precisions_and_views() -> Result<()> {
    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let x = Tensor::new_with_dtype(
            vec![-0., 1.125, 0., 0.625, -1.75, -1000., 32., 1.125],
            [4, 2],
            dtype,
        )?
        .transpose(0, 1)?
        .detach();
        x.set_requires_grad(true)?;
        let labels = [3usize, 0];
        let data = x.data();
        let mut value = 0.;
        let mut dx = Vec::new();
        for (row, t) in data.as_chunks::<4>().0.iter().zip(labels) {
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z = row.iter().map(|v| (v - m).exp()).sum::<f64>();
            value += (m - row[t] + z.ln()) / 2.;
            dx.extend(
                row.iter()
                    .enumerate()
                    .map(|(i, v)| ((v - m).exp() / z - f64::from(i == t)) / 2.),
            );
        }
        let (loss, accuracy) = cross_entropy_with_accuracy(&x, &labels)?;
        assert_eq!(accuracy, 1.);
        assert_eq!(
            loss.data(),
            Tensor::new_with_dtype(vec![value], [], dtype)?.data()
        );
        assert_eq!(no_grad(|| cross_entropy(&x, &labels))?.data(), loss.data());
        loss.backward()?;
        assert_eq!(
            x.grad()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            dx.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    let signed = Tensor::new(vec![-0., 0.], [1, 2])?;
    assert_eq!(cross_entropy_with_accuracy(&signed, &[0])?.1, 1.);
    for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        let x = Tensor::new(vec![1., bad, 2.], [1, 3])?;
        assert!(cross_entropy(&x, &[0]).is_err());
        assert!(no_grad(|| cross_entropy_with_accuracy(&x, &[0])).is_err());
    }
    for logits in [
        Tensor::from_bool(vec![false, true], [1, 2])?,
        Tensor::from_i64(vec![i64::MAX - 1, i64::MAX], [1, 2])?,
    ] {
        assert!(cross_entropy(&logits, &[0]).is_err());
        assert!(cross_entropy_with_accuracy(&logits, &[1]).is_err());
    }
    Ok(())
}

#[test]
fn loss_gradient_and_hvp_match_pytorch_cpu() -> Result<()> {
    // torch.nn.functional.cross_entropy plus two torch.autograd.grad calls, F64.
    let x = Tensor::parameter(vec![1.25, -0.75, 0.125, -0.5, 0.625, 1.], [2, 3])?;
    let v = Tensor::new(vec![0.25, -0.25, 0.75, 0.5, 1.25, -1.], [2, 3])?;
    let loss = cross_entropy(&x, &[0, 1])?;
    assert!((loss.item()? - 0.7003754325851013).abs() < 1e-15);
    let dx = loss
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    let hvp = dx
        .mul(&v)?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    for (tensor, expected) in [
        (
            dx,
            [
                -0.15753137326238253,
                0.04634808859918925,
                0.11118328466319322,
                0.05839821235076625,
                -0.3201208423704768,
                0.26172263001971047,
            ],
        ),
        (
            hvp,
            [
                -0.0222040205603036,
                -0.026179031711114884,
                0.048383052271418515,
                0.030095469307587466,
                0.2276099398594688,
                -0.25770540916705625,
            ],
        ),
    ] {
        for (actual, expected) in tensor.data().into_iter().zip(expected) {
            assert!((actual - expected).abs() < 3e-15, "{actual} != {expected}");
        }
    }
    Ok(())
}

#[test]
fn class_maps_support_spatial_batches_integer_logits_empty_inputs_and_eval_mode() -> Result<()> {
    let mut model = Sequential::new().add(Dropout::new(0.5, 41)?);
    let modes = model.named_mode_states();
    let x = Tensor::new(
        vec![-0., 0., 0., 1., 3., 3., f64::NAN, 3., 6., -1., 5., 2.],
        [3, 2, 2],
    )?;
    let classes = train::predict_classes(&mut model, &x, 2)?;
    assert_eq!(classes.shape(), [3, 2]);
    assert_eq!(classes.data_i64()?, [0, 1, 1, 0, 0, 1]);
    assert_eq!(model.named_mode_states(), modes);
    assert_eq!(x.argmax_dim(-2, true)?.shape(), [3, 1, 2]);
    assert_eq!(x.argmax_dim(1, false)?.data_i64()?, classes.data_i64()?);
    let huge = 1i64 << 56;
    let exact = Tensor::from_i64(vec![huge, huge + 1, huge + 2, huge], [2, 2])?;
    assert_eq!(
        train::predict_classes(&mut Identity, &exact, 1)?.data_i64()?,
        [1, 0]
    );
    assert_eq!(
        train::predict_classes(&mut Identity, &Tensor::zeros(&[0, 3, 2])?, 1)?.shape(),
        [0, 2]
    );
    assert!(train::predict_classes(&mut model, &Tensor::zeros(&[2, 0])?, 1).is_err());
    assert_eq!(model.named_mode_states(), modes);
    assert_eq!(Tensor::scalar(0.).argmax_dim(-1, true)?.data_i64()?, [0]);
    Ok(())
}

#[test]
fn extrema_keep_first_index_across_blocks_and_remainders() -> Result<()> {
    for d in [1, 8, 32, 33, 35, 63, 64, 65] {
        let rows = 7;
        let mut numbers: Vec<f64> = (0..d * rows)
            .map(|i| ((i * 31 % 13) as f64 - 6.) / 3.)
            .collect();
        numbers[0] = f64::NAN;
        numbers[2 * d - 1] = f64::NAN;
        numbers[3 * d - 1] = f64::NAN;
        numbers[2 * d] = f64::NAN;
        numbers[3 * d..4 * d].fill(-0.);
        numbers[4 * d - 1] = 0.;
        for dtype in [DType::F32, DType::F64] {
            let x = Tensor::new_with_dtype(numbers.clone(), [rows, d], dtype)?;
            for (max, found) in [
                (true, x.argmax_dim(1, false)?),
                (false, x.argmin(1, false)?),
            ] {
                let expected: Vec<i64> = x
                    .data()
                    .chunks_exact(d)
                    .map(|row| {
                        row.iter().position(|x| x.is_nan()).unwrap_or_else(|| {
                            let extreme = row
                                .iter()
                                .copied()
                                .reduce(if max { f64::max } else { f64::min })
                                .unwrap();
                            row.iter().position(|&x| x == extreme).unwrap()
                        }) as i64
                    })
                    .collect();
                assert_eq!(found.data_i64()?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn partial_topk_matches_full_stable_order_and_gathers_gradients() -> Result<()> {
    let values = (0..291)
        .map(|i| ((i * 17 % 23) as f64 - 11.) / 5.)
        .collect();
    let x = Tensor::parameter(values, [3, 97])?.transpose(0, 1)?;
    for largest in [true, false] {
        let (all, index) = x.sort(0, largest)?;
        for k in [0, 1, 5, 60, 96, 97] {
            let (values, indices) = x.topk(k, 0, largest)?;
            assert_eq!(values.data(), all.narrow(0, 0, k)?.data());
            assert_eq!(indices.data_i64()?, index.narrow(0, 0, k)?.data_i64()?);
            if k == 5 {
                let dx = values
                    .sum()?
                    .gradients(std::slice::from_ref(&x), None, false)?
                    .remove(0);
                let mut expected = vec![0.; x.numel()];
                for (i, idx) in indices.data_i64()?.into_iter().enumerate() {
                    expected[idx as usize * 3 + i % 3] = 1.;
                }
                assert_eq!(dx.data(), expected);
            }
        }
    }
    let x = Tensor::from_i64(vec![i64::MAX - 1, i64::MAX, i64::MIN, i64::MAX], [1, 4])?;
    assert_eq!(x.topk(2, 1, true)?.1.data_i64()?, [1, 3]);
    for dtype in [DType::F32, DType::F64] {
        let ranked = Tensor::new_with_dtype(vec![-0., 0., 3., -f64::NAN, f64::NAN], [1, 5], dtype)?;
        assert_eq!(ranked.topk(3, 1, true)?.1.data_i64()?, [3, 4, 2]);
        assert_eq!(ranked.topk(3, 1, false)?.1.data_i64()?, [0, 1, 2]);
        assert_eq!(ranked.narrow(1, 0, 2)?.topk(1, 1, true)?.1.data_i64()?, [0]);
    }
    let scores = Tensor::from_i64(vec![1, 7, 7, 2, i64::MAX, i64::MAX - 1], [3, 2])?;
    let (values, classes) = train::predict_topk(&mut Identity, &scores, 2, 1)?;
    assert_eq!(values.data_i64()?, [7, 7, i64::MAX]);
    assert_eq!(classes.data_i64()?, [1, 0, 0]);
    assert_eq!(
        train::predict_topk(&mut Identity, &scores, 2, 0)?.0.shape(),
        [3, 0]
    );
    assert!(train::predict_topk(&mut Identity, &scores, 2, 3).is_err());
    Ok(())
}

#[test]
fn first_extrema_inference_preserves_nan_order_signed_zero_and_view_shape() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            vec![-0., 2., f64::NAN, 1., 0., f64::NAN, 4., 7., 0., 9., 0., -1.],
            vec![3, 2, 2],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        for view in [x.clone(), x.transpose(0, 1)?] {
            for dim in [0, -2] {
                for keep in [false, true] {
                    for op in [Tensor::max_first, Tensor::min_first] {
                        let expected = op(&view, dim, keep)?;
                        let y = no_grad(|| op(&view, dim, keep))?;
                        assert_eq!(y.shape(), expected.shape());
                        assert_eq!(y.dtype(), dtype);
                        assert!(!y.requires_grad());
                        for (a, b) in y.data().into_iter().zip(expected.data()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                }
            }
        }
        assert!(no_grad(|| x.max_first(3, false)).is_err());
    }
    Ok(())
}
