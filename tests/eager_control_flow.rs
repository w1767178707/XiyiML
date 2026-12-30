use xiyiml::{
    DType, Result, Tensor,
    nn::control_flow::{cond, while_loop},
};

#[test]
fn only_the_taken_path_contributes_to_gradients() -> Result<()> {
    let x = Tensor::scalar(0.5);
    x.set_requires_grad(true)?;
    let ((value, sum), steps) = while_loop(
        (x.clone(), Tensor::scalar(0.)),
        3,
        |_, (x, _)| Ok(x.item()? < 4.),
        |_, (x, total)| Ok((x.scale(2.)?, total.add(x)?)),
    )?;
    assert_eq!(steps, 3);
    let y = cond(
        Tensor::scalar(1.),
        || value.add(&sum),
        || panic!("unselected"),
    )?;
    assert_eq!(y.item()?, 7.5);
    let grad = y.gradients(&[x], None, false)?;
    assert_eq!(grad[0].item()?, 15.);
    Ok(())
}

#[test]
fn checked_limits_and_state_structure() -> Result<()> {
    let x = Tensor::scalar(0.);
    assert_eq!(
        while_loop(x.clone(), 0, |_, _| Ok(&x), |_, _| panic!())?.1,
        0
    );
    assert!(while_loop(x.clone(), 0, |_, _| Ok(true), |_, _| panic!()).is_err());
    assert!(while_loop(x.clone(), 2, |_, _| Ok(true), |_, x| x.to_dtype(DType::F32)).is_err());
    assert!(while_loop(vec![x], 2, |_, _| Ok(true), |_, _| Ok(Vec::new())).is_err());
    for t in [
        Tensor::scalar(f64::NAN),
        Tensor::scalar(-1.),
        Tensor::full(&[2], 1., DType::F32)?,
    ] {
        assert!(cond(&t, || Ok(1), || Ok(2)).is_err());
    }
    Ok(())
}
