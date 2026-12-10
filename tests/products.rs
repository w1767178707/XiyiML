use xiyiml::{Result, Tensor};
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() < 1e-9 * (1. + b.abs()), "{a}!={b}");
    }
}
#[test]
fn matrix_free_products_match_explicit_jacobians_and_hessians() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, -0.4, 0.8], vec![3])?;
    let v = Tensor::new(vec![0.3, 0.7, -0.2], vec![3])?;
    let y = x.sin()?.mul(&x)?.softmax(0)?;
    close(
        &y.jvp_matrix_free(&x, &v, false)?.data(),
        &y.jvp_dense(&x, &v, false)?.data(),
    );
    let loss = y.square()?.sum()?;
    let actual = loss.hvp(&x, &v, false)?;
    let expected = loss.hessian(&x)?.matmul(&v)?;
    close(&actual.data(), &expected.data());
    assert!(x.grad().is_none());
    Ok(())
}
#[test]
fn products_are_differentiable_and_support_linear_zero_curvature() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.7], vec![2])?;
    let v = Tensor::ones(&[2])?;
    let product = x.powf(3.0)?.jvp_matrix_free(&x, &v, true)?;
    close(
        &product
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        &[1.2, 4.2],
    );
    let hvp = x.powf(4.0)?.sum()?.hvp(&x, &v, true)?;
    close(
        &hvp.sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        &[4.8, 16.8],
    );
    close(&x.scale(3.0)?.sum()?.hvp(&x, &v, false)?.data(), &[0., 0.]);
    Ok(())
}
#[test]
fn large_directional_derivatives_do_not_allocate_a_square_jacobian() -> Result<()> {
    let n = 25_000;
    let x = Tensor::parameter(vec![0.5; n], vec![n])?;
    let v = Tensor::ones(&[n])?;
    let out = x.square()?.jvp_matrix_free(&x, &v, false)?;
    assert_eq!(out.shape(), [n]);
    assert!(out.data().iter().all(|v| *v == 1.0));
    Ok(())
}
#[test]
fn numerical_custom_kernels_keep_the_documented_dense_fallback() -> Result<()> {
    let x = Tensor::parameter(vec![2., 3.], vec![2])?;
    let y = Tensor::operation(vec![4., 9.], vec![2], vec![x.clone()], |g| {
        Ok(vec![vec![4. * g[0], 6. * g[1]]])
    })?;
    let v = Tensor::ones(&[2])?;
    assert!(y.jvp_matrix_free(&x, &v, false).is_err());
    close(&y.jvp(&x, &v, false)?.data(), &[4., 6.]);
    v.set_requires_grad(true)?;
    assert!(!y.jvp(&x, &v, false)?.requires_grad());
    Ok(())
}

#[test]
fn explicit_derivative_flags_override_outer_no_grad_and_restore_it() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.7], vec![2])?;
    let y = x.powf(3.0)?;
    let scalar = y.sum()?;
    let direction = Tensor::ones(&[2])?;
    xiyiml::no_grad(|| -> Result<()> {
        close(
            &y.jvp_matrix_free(&x, &direction, false)?.data(),
            &[0.12, 1.47],
        );
        let first = y.sum()?.gradients(std::slice::from_ref(&x), None, true);
        assert!(first.is_err()); // A newly constructed no_grad output has no graph.
        let seed = Tensor::ones(&[2])?;
        let gradient = y
            .gradients(std::slice::from_ref(&x), Some(&seed), true)?
            .remove(0);
        assert!(gradient.requires_grad());
        close(
            &gradient.gradients(std::slice::from_ref(&x), Some(&seed), false)?[0].data(),
            &[1.2, 4.2],
        );
        assert!(!x.square()?.requires_grad());
        assert!(y.jacobian(&x, true)?.requires_grad());
        assert!(y.jvp_dense(&x, &direction, true)?.requires_grad());
        close(&scalar.hvp(&x, &direction, false)?.data(), &[1.2, 4.2]);
        assert!(!x.square()?.requires_grad());
        Ok(())
    })?;
    assert!(x.square()?.requires_grad());
    Ok(())
}
