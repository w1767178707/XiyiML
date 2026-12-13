use xiyiml::{Result, Tensor};

#[test]
fn prefix_scan_preserves_order_views_wrapping_and_reverse_gradients() -> Result<()> {
    let x = Tensor::parameter(
        vec![
            1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024., 2048.,
        ],
        [2, 2, 3],
    )?;
    let y = x.transpose(1, 2)?.cumsum(-2)?;
    assert_eq!(
        y.data(),
        [
            1., 8., 3., 24., 7., 56., 64., 512., 192., 1536., 448., 3584.
        ]
    );
    y.backward_with_grad(&[1., 2., 3., 4., 5., 6., 1., 2., 3., 4., 5., 6.])?;
    assert_eq!(
        x.grad().unwrap(),
        [9., 8., 5., 12., 10., 6., 9., 8., 5., 12., 10., 6.]
    );
    let n = Tensor::from_i64(vec![i64::MAX, 0, 1, i64::MIN, 5, -1], [3, 2])?;
    assert_eq!(
        n.cumsum(0)?.data_i64()?,
        [i64::MAX, 0, i64::MIN, i64::MIN, i64::MIN + 5, i64::MAX]
    );
    assert_eq!(Tensor::zeros(&[2, 0, 3])?.cumsum(1)?.numel(), 0);
    Ok(())
}
