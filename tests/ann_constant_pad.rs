use xiyiml::{
    DType, Result, Tensor,
    nn::{PaddingMode::Constant, pad},
    no_grad,
};

#[test]
fn constant_padding_matches_logical_coordinates_and_second_gradients() -> Result<()> {
    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let x = Tensor::new_with_dtype((1..=24).map(f64::from).collect(), [2, 3, 4], dtype)?
            .transpose(1, 2)?;
        x.set_requires_grad(true)?;
        let y = pad(&x, &[-1, 2, 1, -2], Constant(-3.))?;
        assert_eq!(y.shape(), [2, 3, 4]);
        let mut expected = vec![-3.; 24];
        let mut dx = vec![0.; 24];
        let mut ddx = vec![0.; 24];
        let values = x.data();
        for batch in 0..2 {
            for h in 0..2 {
                for w in 1..3 {
                    let from = batch * 12 + h * 3 + w;
                    let to = batch * 12 + (h + 1) * 4 + w - 1;
                    expected[to] = values[from];
                    dx[from] = 2. * values[from];
                    ddx[from] = 2.;
                }
            }
        }
        assert_eq!(y.dtype(), dtype);
        assert_eq!(y.data(), expected);
        let loss = y.square()?.sum()?;
        let p = std::slice::from_ref(&x);
        assert_eq!(loss.gradients(p, None, false)?[0].data(), dx);
        let g = loss.gradients(p, None, true)?;
        assert_eq!(g[0].data(), dx);
        assert_eq!(g[0].sum()?.gradients(p, None, false)?[0].data(), ddx);
        let y = no_grad(|| pad(&x, &[-1, 2, 1, -2], Constant(-3.)))?;
        assert!(!y.requires_grad());
        assert_eq!(y.data(), expected);
    }
    Ok(())
}

#[test]
fn constant_padding_retains_bits_and_integer_extremes() -> Result<()> {
    let x = Tensor::from_i64(vec![i64::MIN, i64::MAX], [2, 1])?;
    assert_eq!(
        pad(&x, &[2, 0, 0, -1], Constant(13.))?.data_i64()?,
        [13, 13, i64::MIN]
    );
    assert_eq!(
        pad(&x, &[0, 0, 1, 0], Constant(0.))?.data_i64()?,
        [0, i64::MIN, i64::MAX]
    );
    assert!(pad(&x, &[1, 1], Constant(f64::INFINITY)).is_err());
    let b = Tensor::from_bool(vec![false, true], [2])?;
    assert_eq!(
        pad(&b, &[1, 0], Constant(0.5))?.data_bool()?,
        [true, false, true]
    );
    let f = Tensor::from_f32_bits(vec![0x80000000, 0x7f800001, 1], [1, 3])?;
    assert_eq!(
        pad(&f, &[0, 1], Constant(-0.))?.data_f32_bits()?,
        [0x80000000, 0x7f800001, 1, 0x80000000]
    );
    let h = Tensor::from_f16_bits(vec![0x7c01, 0x8000, 1], [3])?;
    assert_eq!(
        pad(&h, &[1, 0], Constant(0.))?.data_f16_bits()?,
        [0, 0x7c01, 0x8000, 1]
    );
    let h = Tensor::from_bf16_bits(vec![0x7f81, 0x8000, 1], [3])?;
    assert_eq!(
        pad(&h, &[0, 1], Constant(0.))?.data_bf16_bits()?,
        [0x7f81, 0x8000, 1, 0]
    );
    Ok(())
}

#[test]
fn whole_plane_copy_expansion_and_empty_axes_preserve_autograd() -> Result<()> {
    let v = Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], [1, 2, 3])?;
    let view = v.expand(&[3, 2, 3])?;
    let y = pad(&view, &[0, 0, 0, 0, 1, -1], Constant(-1.))?;
    let mut values = vec![-1.; 6];
    values.extend(v.data());
    values.extend(v.data());
    assert_eq!(y.data(), values);
    y.sum()?.backward()?;
    assert_eq!(v.grad().unwrap(), [2.; 6]);
    let empty = Tensor::parameter(vec![], [2, 0, 3])?;
    let y = pad(&empty, &[0, 0, 1, 1], Constant(4.))?;
    assert_eq!(y.shape(), [2, 2, 3]);
    assert_eq!(y.data(), [4.; 12]);
    y.sum()?.backward()?;
    assert!(empty.grad().unwrap().is_empty());
    let x = Tensor::parameter(vec![1., 2., 3., 4.], [2, 2])?;
    for p in [[-2, 0], [-1, -1], [3, -2]] {
        let y = pad(&x, &p, Constant(0.))?;
        assert_eq!(y.data(), vec![0.; y.numel()]);
        for graph in [false, true] {
            let dx = y.sum()?.gradients(std::slice::from_ref(&x), None, graph)?;
            assert_eq!(dx[0].data(), [0.; 4]);
        }
    }
    let scalar = Tensor::scalar(0.125);
    assert_eq!(pad(&scalar, &[], Constant(1.))?.item()?, 0.125);
    for p in [[isize::MIN, 0], [isize::MAX, 2], [-2, -1]] {
        assert!(pad(&x, &p, Constant(1.)).is_err());
    }
    assert!(pad(&x, &[1], Constant(0.)).is_err());
    Ok(())
}
