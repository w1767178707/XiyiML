use xiyiml::{Result, Tensor};
#[test]
fn scatter_repeated_indices_and_higher_derivatives() -> Result<()> {
    let base = Tensor::parameter(vec![1., 2., 3., 4.], vec![2, 2])?;
    let source = Tensor::parameter(vec![0.2, 0.5, 0.8, 1.1], vec![2, 2])?;
    let index = Tensor::from_i64(vec![1, 1, 0, 1], vec![2, 2])?;
    let out = base.scatter_add(1, &index, &source)?;
    assert_eq!(out.data(), vec![1., 2.7, 3.8, 5.1]);
    out.square()?.sum()?.backward()?;
    for (a, b) in source.grad().unwrap().iter().zip([5.4, 5.4, 7.6, 10.2]) {
        assert!((a - b).abs() < 1e-12);
    }
    let h = out.square()?.sum()?.hessian(&source)?.data();
    assert_eq!(
        h,
        vec![
            2., 2., 0., 0., 2., 2., 0., 0., 0., 0., 2., 0., 0., 0., 0., 2.
        ]
    );
    Ok(())
}
#[test]
fn slices_share_storage_and_support_derivatives() -> Result<()> {
    let x = Tensor::parameter((0..12).map(f64::from).collect(), vec![3, 4])?;
    let y = x.slice(-1, Some(1), Some(-1), 2)?;
    assert_eq!(y.shape(), [3, 1]);
    assert_eq!(y.data(), [1., 5., 9.]);
    assert_eq!(y.storage_id(), x.storage_id());
    y.square()?.sum()?.backward()?;
    assert_eq!(
        x.grad().unwrap(),
        [0., 2., 0., 0., 0., 10., 0., 0., 0., 18., 0., 0.]
    );
    let selected = x.gather_rows(&[1, 1])?.powf(3.0)?.sum()?;
    let h = selected.hessian(&x)?;
    assert_eq!(h.shape(), [3, 4, 3, 4]);
    assert!(h.data().iter().all(|v| v.is_finite()));
    Ok(())
}
#[test]
fn trigonometric_hessian_is_analytic() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.7], vec![2])?;
    let y = x.sin()?.sum()?;
    let h = y.hessian(&x)?.data();
    assert!((h[0] + 0.2f64.sin()).abs() < 1e-12);
    assert!((h[3] + 0.7f64.sin()).abs() < 1e-12);
    Ok(())
}

#[test]
fn smooth_activation_and_softmax_hessians_match_finite_differences() -> Result<()> {
    for kind in 0..4 {
        let x = Tensor::parameter(vec![-0.7, 0.2, 1.3], vec![3])?;
        let objective = || match kind {
            0 => x.gelu()?.square()?.sum(),
            1 => x.gelu_tanh()?.square()?.sum(),
            2 => x.softmax(0)?.square()?.sum(),
            _ => x.log_softmax(0)?.square()?.sum(),
        };
        let hessian = objective()?.hessian(&x)?.data();
        let original = x.data();
        for column in 0..3 {
            let mut values = original.clone();
            values[column] += 1e-5;
            x.assign(&values)?;
            let plus = objective()?.gradients(std::slice::from_ref(&x), None, false)?[0].data();
            values[column] -= 2e-5;
            x.assign(&values)?;
            let minus = objective()?.gradients(std::slice::from_ref(&x), None, false)?[0].data();
            for row in 0..3 {
                let numerical = (plus[row] - minus[row]) / 2e-5;
                assert!(
                    (hessian[row * 3 + column] - numerical).abs() < 1e-6,
                    "kind{kind} row{row} col{column}"
                );
            }
        }
    }
    Ok(())
}
