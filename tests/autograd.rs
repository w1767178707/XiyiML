use xiyiml::{
    Result, Tensor,
    autograd::{GradcheckOptions, gradcheck},
};
#[test]
fn public_gradcheck_detects_bad_rules_and_restores_values() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.7], vec![2])?;
    let original = x.data();
    let good = gradcheck(
        || x.powf(3.0),
        std::slice::from_ref(&x),
        GradcheckOptions::default(),
    )?;
    assert!(good.passed());
    assert_eq!(good.checked, 4);
    assert_eq!(x.data(), original);
    let bad = gradcheck(
        || {
            Tensor::operation(x.data(), x.shape(), vec![x.clone()], |g| {
                Ok(vec![vec![0.0; g.len()]])
            })
        },
        std::slice::from_ref(&x),
        GradcheckOptions::default(),
    )?;
    assert!(!bad.passed());
    assert_eq!(x.data(), original);
    Ok(())
}
