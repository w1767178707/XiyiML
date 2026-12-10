use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig},
    linalg,
    nn::{Linear, Module},
    optim::{Adam, Optimizer},
    random::Rng,
};
fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/householder_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (n, v) = s.split_once('|').unwrap();
            (
                n,
                v.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn param(shape: &[usize], shift: f64, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i * 37 + 3) * (i * 73 + 11) % 883) as f64 * 0.003 - 0.9 + shift)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn check(name: &str, y: Tensor, xs: &[Tensor]) -> Result<()> {
    let refs = fixtures();
    let tol = if y.dtype() == DType::F64 { 2e-8 } else { 8e-4 };
    close(&y.data(), &refs[&format!("{name}.out")[..]], tol);
    let gs = y.square()?.sum()?.gradients(xs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &refs[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::new_with_dtype(
            (0..g.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
            g.shape(),
            g.dtype(),
        )?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(xs, None, false)?
        .iter()
        .enumerate()
    {
        close(&h.data(), &refs[&format!("{name}.h{i}")[..]], tol * 5.);
    }
    assert!(xs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
#[test]
fn packed_geqrf_matches_native_and_reconstructs_rectangular_inputs() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for (i, shape) in [vec![4, 3], vec![3, 5], vec![2, 3, 2]].iter().enumerate() {
            let a = param(shape, 0.2, dtype)?;
            let packed = linalg::geqrf(&a)?;
            let tol = if dtype == DType::F64 { 1e-12 } else { 3e-5 };
            close(
                &packed.reflectors.data(),
                &fixtures()[&format!("geqrf{i}{suffix}.a")[..]],
                tol,
            );
            close(
                &packed.tau.data(),
                &fixtures()[&format!("geqrf{i}{suffix}.tau")[..]],
                tol,
            );
            assert!(
                packed
                    .reflectors
                    .sum()?
                    .gradients(std::slice::from_ref(&a), None, false)
                    .is_err()
            );
            assert!(
                packed
                    .tau
                    .sum()?
                    .gradients(std::slice::from_ref(&a), None, true)
                    .is_err()
            );
            let k = shape[shape.len() - 2].min(shape[shape.len() - 1]);
            let q = linalg::householder_product(
                &packed.reflectors.detach().narrow(shape.len() - 1, 0, k)?,
                &packed.tau.detach(),
            )?;
            let r = packed
                .reflectors
                .detach()
                .narrow(shape.len() - 2, 0, k)?
                .triu(0)?;
            close(&q.matmul(&r)?.data(), &a.data(), tol * 2.);
        }
    }
    Ok(())
}
#[test]
fn householder_product_noncontiguous_high_derivatives_match_native() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = param(&[2, 3, 4], -0.2, dtype)?;
        let t = param(&[2, 2], 0.5, dtype)?;
        check(
            &format!("product{suffix}"),
            linalg::householder_product(&a.transpose_dim(-2, -1)?, &t)?,
            &[a, t],
        )?;
    }
    // Native's inverse-based backward can be singular here; the explicit
    // polynomial reflector product has a well-defined independent derivative.
    let a = Tensor::parameter(vec![0., 0.], vec![2, 1])?;
    let t = Tensor::parameter(vec![1.], vec![1])?;
    check(
        "singular_product",
        linalg::householder_product(&a, &t)?,
        &[a, t],
    )?;
    Ok(())
}
#[test]
fn ormqr_left_right_transpose_and_broadcast_mixed_hvps_match_math() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = param(&[1, 4, 2], -0.1, dtype)?;
        let t = param(&[1, 2], 0.4, dtype)?;
        for left in [true, false] {
            for trans in [false, true] {
                let shape = if left { vec![3, 4, 2] } else { vec![3, 2, 4] };
                let b = param(&shape, 0.3, dtype)?;
                check(
                    &format!("orm{}{}{suffix}", u8::from(left), u8::from(trans)),
                    linalg::ormqr(&a, &t, &b, left, trans)?,
                    &[a.clone(), t.clone(), b],
                )?;
            }
        }
    }
    Ok(())
}
#[test]
fn successful_solve_and_inverse_diagnostics_preserve_hvps() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = param(&[2, 1, 3, 3], 0.1, dtype)?
            .detach()
            .add(&Tensor::eye(3, dtype)?.scale(4.)?)?;
        a.set_requires_grad(true)?;
        for left in [true, false] {
            let b = param(if left { &[1, 4, 3, 2] } else { &[1, 4, 2, 3] }, 0.2, dtype)?;
            let result = linalg::solve_ex(&a, &b, left, false)?;
            assert_eq!(result.info.shape(), [2, 1]);
            close(
                &result.info.data(),
                &fixtures()[&format!("solve{}{suffix}.info", u8::from(left))[..]],
                0.,
            );
            check(
                &format!("solve{}{suffix}", u8::from(left)),
                result.result,
                &[a.clone(), b],
            )?;
        }
        let a = param(&[2, 3, 3], 0.1, dtype)?
            .detach()
            .add(&Tensor::eye(3, dtype)?.scale(4.)?)?;
        a.set_requires_grad(true)?;
        let result = linalg::inv_ex(&a, true)?;
        close(
            &result.info.data(),
            &fixtures()[&format!("inverse{suffix}.info")[..]],
            0.,
        );
        check(&format!("inverse{suffix}"), result.result, &[a])?;
    }
    Ok(())
}
#[test]
fn cholesky_diagnostics_selected_triangle_derivatives_match_projected_math() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = Tensor::new_with_dtype(
            vec![
                4., 20., 30., 0.2, 5., 40., -0.1, 0.3, 6., 3., -10., -20., 0.1, 4., -30., 0.2,
                -0.1, 5.,
            ],
            vec![2, 3, 3],
            dtype,
        )?;
        a.set_requires_grad(true)?;
        for upper in [false, true] {
            let input = if upper {
                a.transpose_dim(-2, -1)?
            } else {
                a.clone()
            };
            let result = linalg::cholesky_ex(&input, upper, true)?;
            close(
                &result.info.data(),
                &fixtures()[&format!("chol{}{suffix}.info", u8::from(upper))[..]],
                0.,
            );
            check(
                &format!("chol{}{suffix}", u8::from(upper)),
                result.result,
                std::slice::from_ref(&a),
            )?;
        }
    }
    Ok(())
}
#[test]
fn singular_and_non_spd_info_and_backward_are_explicit() -> Result<()> {
    let a = Tensor::parameter(
        vec![1., 0., 0., 1., 1., 2., 2., 4., 0., 1., 0., 2.],
        vec![3, 2, 2],
    )?;
    let b = Tensor::parameter(vec![1.; 6], vec![3, 2, 1])?;
    let result = linalg::solve_ex(&a, &b, true, false)?;
    assert_eq!(result.info.data(), fixtures()["singular.info"]);
    assert_eq!(&result.result.data()[..2], &[1., 1.]);
    assert!(result.result.data()[2..].iter().all(|x| x.is_nan()));
    assert!(result.result.sum()?.backward().is_err());
    assert!(a.grad().is_none() && b.grad().is_none());
    assert!(linalg::solve_ex(&a, &b, true, true).is_err());
    let inverse = linalg::inv_ex(&a, false)?;
    assert_eq!(inverse.info.data(), fixtures()["singular.info"]);
    assert!(
        inverse
            .result
            .sum()?
            .gradients(std::slice::from_ref(&a), None, true)
            .is_err()
    );
    let a = Tensor::parameter(
        vec![1., 0., 0., 1., 1., 2., 2., 1., 0., 0., 0., 1.],
        vec![3, 2, 2],
    )?;
    let result = linalg::cholesky_ex(&a, false, false)?;
    assert_eq!(result.info.data(), fixtures()["nonspd.info"]);
    assert_eq!(&result.result.data()[4..8], &[1., 0., 2., -3.]);
    assert!(linalg::cholesky_ex(&a, false, true).is_err());
    assert!(result.result.sum()?.gradients(&[a], None, false).is_err());
    Ok(())
}
#[test]
fn empty_vectors_zero_reflectors_validation_and_amp() -> Result<()> {
    let a = Tensor::parameter(vec![2., 0., 0., 3.], vec![2, 2])?;
    let b = Tensor::parameter(vec![2., 6.], vec![2])?;
    let result = linalg::solve_ex(&a, &b, true, true)?;
    assert_eq!(result.result.data(), vec![1., 2.]);
    assert!(linalg::solve_ex(&a, &b, false, false).is_err());
    let empty = Tensor::parameter(vec![], vec![2, 0])?;
    let t = Tensor::parameter(vec![], vec![0])?;
    let q = linalg::householder_product(&empty, &t)?;
    assert_eq!(q.shape(), [2, 0]);
    let grads = q
        .sum()?
        .gradients(&[empty.clone(), t.clone()], None, true)?;
    assert!(grads.iter().all(|x| x.numel() == 0));
    let c = Tensor::parameter(vec![0.2, 0.3, 0.4, 0.5], vec![2, 2])?;
    let identity = linalg::ormqr(&empty, &t, &c, true, false)?;
    assert_eq!(identity.data(), c.data());
    let grads = identity.sum()?.gradients(&[empty, t, c], None, false)?;
    assert_eq!(grads[2].data(), vec![1.; 4]);
    let matrix = Tensor::new(vec![], vec![0, 3, 2])?;
    let tau = Tensor::new(vec![], vec![0, 2])?;
    assert_eq!(
        linalg::householder_product(&matrix, &tau)?.shape(),
        [0, 3, 2]
    );
    let z = Tensor::new(vec![], vec![0, 0])?;
    assert_eq!(linalg::inv_ex(&z, true)?.result.shape(), [0, 0]);
    assert_eq!(
        linalg::cholesky_ex(&z, false, true)?.info.data_i64()?,
        vec![0]
    );
    // Empty batches with huge logical matrix axes must never allocate eye(n).
    let huge = Tensor::parameter(vec![], vec![0, 1_000_000_000, 1_000_000_000])?;
    let inverse = linalg::inv_ex(&huge, true)?;
    assert_eq!(inverse.result.shape(), huge.shape());
    assert_eq!(inverse.info.shape(), [0]);
    assert_eq!(
        inverse.result.sum()?.gradients(&[huge], None, false)?[0].numel(),
        0
    );
    assert!(linalg::geqrf(&a.to_dtype(DType::BF16)?).is_err());
    assert!(linalg::householder_product(&a, &Tensor::full(&[3], 1., DType::F64)?).is_err());
    assert!(
        linalg::householder_product(
            &Tensor::full(&[2, 3], 1., DType::F64)?,
            &Tensor::full(&[2], 1., DType::F64)?
        )
        .is_err()
    );
    assert!(linalg::ormqr(&a, &Tensor::full(&[1], 1., DType::F32)?, &a, true, false).is_err());
    assert!(
        linalg::solve_ex(
            &a,
            &Tensor::full(&[2, 1], f64::NAN, DType::F64)?,
            true,
            false
        )
        .is_err()
    );
    let f32 = a.to_dtype(DType::F32)?;
    let result = amp::autocast(AutocastConfig::default(), || linalg::inv_ex(&f32, true))?;
    assert_eq!(result.result.dtype(), DType::F32);
    Ok(())
}
#[test]
fn reflector_weight_training_and_invertible_diagnostic_training_converge() -> Result<()> {
    let mut rng = Rng::new(1404);
    let head = Linear::new(2, 2, false, &mut rng)?;
    let packed = Tensor::new(vec![0., 0., 0.3, 0., -0.2, 0.4], vec![3, 2])?;
    let tau = Tensor::parameter(vec![0.4, 0.7], vec![2])?;
    let target_tau = Tensor::new(vec![0.8, 0.5], vec![2])?;
    let target = linalg::householder_product(&packed, &target_tau)?;
    let mut optimizer = Adam::new(vec![tau.clone()], 0.03)?;
    for _ in 0..180 {
        optimizer.zero_grad();
        linalg::householder_product(&packed, &tau)?
            .sub(&target)?
            .square()?
            .mean()?
            .backward()?;
        optimizer.step()?;
    }
    assert!(
        linalg::householder_product(&packed, &tau)?
            .sub(&target)?
            .square()?
            .mean()?
            .item()?
            < 1e-8
    );
    let input = Tensor::eye(2, DType::F64)?;
    let mut optimizer = Adam::new(head.parameters(), 0.03)?;
    for _ in 0..100 {
        optimizer.zero_grad();
        let raw = head.forward(&input)?;
        let spd = raw
            .matmul(&raw.transpose(0, 1)?)?
            .add(&Tensor::eye(2, DType::F64)?)?;
        linalg::inv_ex(&spd, true)?
            .result
            .sub(&Tensor::eye(2, DType::F64)?.scale(0.5)?)?
            .square()?
            .mean()?
            .backward()?;
        optimizer.step()?;
    }
    let raw = head.forward(&input)?;
    let spd = raw.matmul(&raw.transpose(0, 1)?)?.add(&input)?;
    assert!(
        linalg::inv_ex(&spd, true)?
            .result
            .sub(&input.scale(0.5)?)?
            .square()?
            .mean()?
            .item()?
            < 1e-5
    );
    Ok(())
}
