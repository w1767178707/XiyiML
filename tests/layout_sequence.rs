use xiyiml::{DType, Result, Tensor};

#[test]
fn strided_features_preserve_order_offsets_broadcasts_and_derivatives() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..720).map(|i| (i % 199) as f64 - 75.).collect(),
            [4, 3, 4, 3, 5],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        for axes in [
            [1, 0, 2, 3, 4],
            [2, 1, 0, 3, 4],
            [0, 2, 3, 1, 4],
            [3, 0, 1, 2, 4],
        ] {
            let view = x.narrow(0, 1, 2)?.narrow(2, 1, 3)?.permute(&axes)?;
            let expected = (0..view.numel())
                .map(|i| view.value_f64(i))
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(view.data(), expected);
            let g = view
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?;
            for (i, value) in g[0].data().iter().enumerate() {
                assert_eq!(
                    *value,
                    f64::from((1..3).contains(&(i / 180)) && i / 15 % 4 >= 1)
                );
            }
        }
    }
    let x = Tensor::from_i64((0..40).map(|i| i64::MAX - i).collect(), [2, 1, 4, 5])?;
    let view = x.expand(&[2, 3, 4, 5])?.transpose(0, 1)?;
    assert_eq!(view.data_i64()?, x.data_i64()?.repeat(3));
    let mask = Tensor::from_bool((0..24).map(|i| i % 5 == 1).collect(), [2, 3, 4])?;
    let view = mask.transpose(0, 1)?;
    for (i, v) in view.data_bool()?.into_iter().enumerate() {
        assert_eq!(v, ((i / 4 % 2) * 12 + i / 8 * 4 + i % 4) % 5 == 1);
    }
    assert_eq!(
        Tensor::zeros(&[3, 0, 2, 8])?.transpose(0, 1)?.data().len(),
        0
    );
    Ok(())
}
