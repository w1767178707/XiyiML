use std::f64::consts::TAU;
use xiyiml::{
    Result, Tensor,
    distributions::{self as d, ExpandableDistribution, Normal},
    prelude,
};

fn close(actual: &Tensor, expected: &[f64]) {
    assert_eq!(actual.numel(), expected.len());
    for (a, e) in actual.data().into_iter().zip(expected) {
        assert!((a - e).abs() <= 2e-12 * (1. + e.abs()), "{a} vs {e}");
    }
}

#[test]
fn normal_distribution_dispatch_and_expansion() -> Result<()> {
    let loc = Tensor::parameter(vec![0., 1.], [2])?;
    let normal = Normal::new(&loc, &Tensor::scalar(2.))?;
    let value = Tensor::from_slice(&[2., 5.], &[2])?;
    let expected_entropy = 0.5 * (1. + TAU.ln()) + 2f64.ln();
    let log_norm = 0.5 * TAU.ln() + 2f64.ln();
    for dist in [
        &normal as &dyn d::Distribution,
        &normal as &dyn prelude::Distribution,
    ] {
        assert_eq!(dist.batch_shape(), [2]);
        close(&dist.mean()?, &[0., 1.]);
        close(&dist.variance()?, &[4., 4.]);
        close(&dist.entropy()?, &[expected_entropy; 2]);
        close(&dist.log_prob(&value)?, &[-0.5 - log_norm, -2. - log_norm]);
    }
    let expanded = ExpandableDistribution::expand_batch(&normal, &[3, 2])?;
    assert_eq!(d::Distribution::batch_shape(&expanded), [3, 2]);
    d::Distribution::log_prob(&expanded, &value)?
        .sum()?
        .backward()?;
    assert_eq!(loc.grad().unwrap(), [1.5, 3.]);
    assert!(ExpandableDistribution::expand_batch(&normal, &[3]).is_err());
    Ok(())
}

#[test]
fn analytic_kl_trait_extreme_scales() -> Result<()> {
    let a = Normal::new(&Tensor::scalar(1.), &Tensor::scalar(1e-200))?;
    let b = Normal::new(&Tensor::scalar(-1.), &Tensor::scalar(1.))?;
    let direct: &dyn d::KlDivergence<Normal> = &a;
    let alias: &dyn prelude::KlDivergence<Normal> = &a;
    let expected = 1.5 - 1e-200f64.ln();
    close(&direct.kl_divergence(&b)?, &[expected]);
    close(&alias.kl_divergence(&a)?, &[0.]);
    Ok(())
}

#[test]
fn transform_trait_values_inverse_and_jacobian() -> Result<()> {
    let scale = Tensor::parameter(vec![-2.], [])?;
    let affine = d::AffineTransform::new(&Tensor::scalar(3.), &scale)?;
    let transform: &dyn d::Transform = &affine;
    let x = Tensor::from_slice(&[-1., 2.], &[2])?;
    let y = transform.forward(&x)?;
    close(&y, &[5., -1.]);
    close(&transform.inverse(&y)?, &x.data());
    let log_jac = transform.log_abs_det_jacobian(&x, &y)?;
    close(&log_jac, &[2f64.ln(); 2]);
    log_jac.sum()?.backward()?;
    assert_eq!(scale.grad().unwrap(), [-1.]);
    assert!(transform.forward(&Tensor::scalar(f64::NAN)).is_err());
    Ok(())
}
