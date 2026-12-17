use xiyiml::{
    DType, Result, Tensor,
    nn::{Fold, Module, Unfold},
};

#[test]
fn strided_patches_and_second_derivative() -> Result<()> {
    let u = Unfold {
        kernel_size: [2, 3],
        dilation: [2, 1],
        padding: [1, 1],
        stride: [1, 2],
    };
    let f = Fold {
        options: u,
        output_size: [4, 5],
    };
    let x = Tensor::full(&[2, 3, 5, 4], 1., DType::F32)?.transpose(2, 3)?;
    x.set_requires_grad(true)?;
    let y = u.forward(&x)?;
    let overlap = f.forward(&y)?;
    let expected = [
        1., 2., 1., 2., 1., 2., 4., 2., 4., 2., 2., 4., 2., 4., 2., 1., 2., 1., 2., 1.,
    ]
    .repeat(6);
    assert_eq!(overlap.data(), expected);
    let g = y
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?;
    let h = g[0]
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?;
    assert_eq!(
        h[0].data(),
        expected.iter().map(|v| 2. * v).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn unfold_preserves_large_integers_and_padding() -> Result<()> {
    let x = Tensor::from_i64(vec![i64::MAX, i64::MIN], vec![1, 1, 1, 2])?;
    let op = Unfold {
        padding: [0, 1],
        ..Unfold::new([1, 2])
    };
    assert_eq!(
        op.forward(&x)?.data_i64()?,
        vec![0, i64::MAX, i64::MIN, i64::MAX, i64::MIN, 0]
    );
    Ok(())
}
