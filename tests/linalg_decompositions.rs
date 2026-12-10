use xiyiml::{DType, Result, Tensor, linalg::*, no_grad};

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "at {i}: {x} != {y}");
    }
}
fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/linalg_decompositions_cpu.tsv")
        .lines()
        .find(|l| l.split('\t').next() == Some(name))
        .unwrap()
        .split('\t')
        .nth(2)
        .unwrap()
        .split(',')
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().unwrap())
        .collect()
}
fn tensor(name: &str, shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(fixture(name), shape.to_vec())
}
fn weights(shape: Vec<usize>) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i| 0.1 + i as f64 * 0.07)
            .collect(),
        shape,
    )
}
fn gradcheck(a: &Tensor, f: impl Fn() -> Result<Tensor>) -> Result<()> {
    a.zero_grad();
    f()?.backward()?;
    let grad = a.grad().unwrap();
    let original = a.data();
    for i in 0..original.len() {
        let mut values = original.clone();
        values[i] += 1e-5;
        a.assign(&values)?;
        let plus = no_grad(&f)?.item()?;
        values[i] -= 2e-5;
        a.assign(&values)?;
        let minus = no_grad(&f)?.item()?;
        close(&[grad[i]], &[(plus - minus) / 2e-5], 2e-6);
    }
    a.assign(&original)?;
    Ok(())
}

#[test]
fn reduced_svd_rectangular_batched_outputs_and_all_vjps_match_pytorch() -> Result<()> {
    for (name, shape) in [
        ("tall", vec![4, 3]),
        ("wide", vec![3, 4]),
        ("square", vec![3, 3]),
        ("batch", vec![2, 4, 3]),
    ] {
        let a = tensor(&format!("{name}_a"), &shape)?;
        let (u, s, vh) = svd(&a)?;
        close(&u.data(), &fixture(&format!("{name}_u")), 2e-11);
        close(&s.data(), &fixture(&format!("{name}_s")), 2e-12);
        close(&vh.data(), &fixture(&format!("{name}_vh")), 2e-11);
        close(
            &u.mul(&s.unsqueeze(-2)?)?.matmul(&vh)?.data(),
            &a.data(),
            2e-12,
        );
        for (suffix, out) in [("u", u), ("s", s), ("vh", vh)] {
            a.zero_grad();
            out.mul(&weights(out.shape())?)?.sum()?.backward()?;
            close(
                &a.grad().unwrap(),
                &fixture(&format!("{name}_{suffix}_da")),
                2e-10,
            );
        }
    }
    Ok(())
}

#[test]
fn pinv_and_lstsq_values_gradients_ranks_and_residuals_match_pytorch() -> Result<()> {
    for (name, shape) in [
        ("tall", vec![4, 3]),
        ("wide", vec![3, 4]),
        ("square", vec![3, 3]),
        ("batch", vec![2, 4, 3]),
    ] {
        let a = tensor(&format!("{name}_a"), &shape)?;
        let mut bshape = shape[..shape.len() - 1].to_vec();
        bshape.push(2);
        let b = tensor(&format!("{name}_b"), &bshape)?;
        let p = pinv(&a, None)?;
        close(&p.data(), &fixture(&format!("{name}_pinv")), 1e-11);
        p.square()?.sum()?.backward()?;
        close(
            &a.grad().unwrap(),
            &fixture(&format!("{name}_pinv_da")),
            1e-10,
        );
        a.zero_grad();
        let result = lstsq(&a, &b, None)?;
        close(
            &result.solution.data(),
            &fixture(&format!("{name}_solution")),
            1e-11,
        );
        close(
            &result.residuals.data(),
            &fixture(&format!("{name}_residuals")),
            1e-11,
        );
        close(&result.rank.data(), &fixture(&format!("{name}_rank")), 0.0);
        close(
            &result.singular_values.data(),
            &fixture(&format!("{name}_singular")),
            1e-11,
        );
        result.solution.square()?.sum()?.backward()?;
        close(
            &a.grad().unwrap(),
            &fixture(&format!("{name}_lstsq_da")),
            1e-10,
        );
        close(
            &b.grad().unwrap(),
            &fixture(&format!("{name}_lstsq_db")),
            1e-10,
        );
        close(
            &matrix_norm(&a, MatrixNorm::Frobenius, false)?.data(),
            &fixture(&format!("{name}_norm_fro")),
            1e-11,
        );
        close(
            &matrix_norm(&a, MatrixNorm::Nuclear, false)?.data(),
            &fixture(&format!("{name}_norm_nuc")),
            1e-11,
        );
        close(
            &cond(&a, MatrixNorm::Two)?.data(),
            &fixture(&format!("{name}_cond")),
            1e-11,
        );
    }
    Ok(())
}

#[test]
fn rank_deficiency_repeated_values_empty_batches_and_rectangular_minimum_norm() -> Result<()> {
    for (name, shape) in [
        ("deficient", vec![2, 3]),
        ("zero", vec![3, 2]),
        ("repeated", vec![2, 2]),
    ] {
        let a = tensor(&format!("{name}_a"), &shape)?;
        let (u, s, vh) = svd(&a)?;
        close(&s.data(), &fixture(&format!("{name}_s")), 1e-12);
        close(
            &u.mul(&s.unsqueeze(-2)?)?.matmul(&vh)?.data(),
            &a.data(),
            1e-12,
        );
        let p = pinv(&a, None)?;
        close(&p.data(), &fixture(&format!("{name}_pinv")), 1e-12);
        close(&a.matmul(&p)?.matmul(&a)?.data(), &a.data(), 1e-12);
        p.square()?.sum()?.backward()?;
        close(
            &a.grad().unwrap(),
            &fixture(&format!("{name}_pinv_da")),
            1e-10,
        );
        close(
            &matrix_rank(&a, None)?.data(),
            &fixture(&format!("{name}_rank")),
            0.0,
        );
        assert!(u.sum()?.backward().is_err());
    }
    for shape in [vec![0, 3], vec![3, 0], vec![0, 0], vec![0, 4, 3]] {
        let a = Tensor::full(&shape, 0.0, DType::F64)?;
        a.set_requires_grad(true)?;
        let (u, s, vh) = svd(&a)?;
        assert_eq!(s.numel(), 0);
        assert_eq!(u.numel(), 0);
        assert_eq!(vh.numel(), 0);
        svdvals(&a)?.sum()?.backward()?;
        assert_eq!(a.grad().unwrap(), vec![]);
        let p = pinv(&a, None)?;
        assert_eq!(p.numel(), 0);
        p.sum()?.backward()?;
    }
    let a = Tensor::new(vec![1., 0., 0., 0., 1., 0.], vec![2, 3])?;
    let b = Tensor::new(vec![2., -1.], vec![2])?;
    let result = lstsq(&a, &b, None)?;
    close(&result.solution.data(), &[2., -1., 0.], 0.0);
    assert_eq!(result.residuals.shape(), [0]);
    Ok(())
}

#[test]
fn higher_order_svd_pseudoinverse_and_broadcast_lstsq_are_analytic() -> Result<()> {
    let a = tensor("tall_a", &[4, 3])?;
    gradcheck(&a, || svd(&a)?.0.mul(&weights(vec![4, 3])?)?.sum())?;
    gradcheck(&a, || pinv(&a, None)?.square()?.sum())?;
    let y = svdvals(&a)?.square()?.sum()?;
    let h = y.hvp(&a, &a.ones_like()?, false)?;
    close(&h.data(), &vec![2.0; a.numel()], 1e-10);
    for f in [0, 1, 2] {
        let objective = || -> Result<Tensor> {
            if f == 0 {
                pinv(&a, None)?.square()?.sum()
            } else {
                let d = svd(&a)?;
                let out = if f == 1 { d.0 } else { d.2 };
                out.mul(&weights(out.shape())?)?.sum()
            }
        };
        let y = objective()?;
        let actual = y.hvp(&a, &a.ones_like()?, false)?;
        let original = a.data();
        let mut ends = Vec::new();
        for sign in [-1.0, 1.0] {
            a.assign(&original.iter().map(|x| x + sign * 1e-5).collect::<Vec<_>>())?;
            ends.push(
                objective()?
                    .gradients(std::slice::from_ref(&a), None, false)?
                    .remove(0)
                    .data(),
            );
        }
        a.assign(&original)?;
        let expected = ends[0]
            .iter()
            .zip(&ends[1])
            .map(|(x, y)| (y - x) / 2e-5)
            .collect::<Vec<_>>();
        close(&actual.data(), &expected, 3e-6);
    }
    let batched = a.unsqueeze(0)?.expand(&[2, 4, 3])?;
    let b = Tensor::parameter(vec![0.1, 0.2, 0.3, 0.4], vec![4])?;
    let result = lstsq(&batched, &b, None)?;
    assert_eq!(result.solution.shape(), [2, 3]);
    assert_eq!(result.residuals.shape(), [2]);
    result.solution.square()?.sum()?.backward()?;
    assert!(b.grad().is_some());
    Ok(())
}

#[test]
fn scaled_jacobi_preserves_small_singular_values_and_f32_contracts() -> Result<()> {
    for values in [
        vec![1., 0., 0., 1e-100],
        vec![1e150, 0., 0., 2e140],
        vec![1e-150, 0., 0., 2e-160],
    ] {
        let a = Tensor::new(values.clone(), vec![2, 2])?;
        let s = svdvals(&a)?.data();
        assert!((s[0] / values[0] - 1.0).abs() < 1e-12);
        assert!((s[1] / values[3] - 1.0).abs() < 1e-12);
    }
    // Singular-vector VJPs must not square an unscaled singular value: either
    // 1e200 squared or 1e-200 squared would lose a representable derivative.
    for scale in [1e200, 1e-200] {
        let a = tensor("tall_a", &[4, 3])?
            .detach()
            .scale(scale)?
            .detach()
            .copy();
        a.set_requires_grad(true)?;
        let u = svd(&a)?.0;
        let objective = u.mul(&weights(u.shape())?)?.sum()?;
        let numeric = objective
            .gradients(std::slice::from_ref(&a), None, false)?
            .remove(0);
        let graph = objective
            .gradients(std::slice::from_ref(&a), None, true)?
            .remove(0);
        close(
            &numeric.data().iter().map(|v| v * scale).collect::<Vec<_>>(),
            &fixture("tall_u_da"),
            1e-10,
        );
        close(
            &graph.data().iter().map(|v| v * scale).collect::<Vec<_>>(),
            &fixture("tall_u_da"),
            1e-10,
        );
    }
    let a = Tensor::new_with_dtype(fixture("tall_a"), vec![4, 3], DType::F32)?;
    a.set_requires_grad(true)?;
    let (u, s, vh) = svd(&a)?;
    for out in [&u, &s, &vh] {
        assert_eq!(out.dtype(), DType::F32);
    }
    close(
        &u.mul(&s.unsqueeze(-2)?)?.matmul(&vh)?.data(),
        &a.data(),
        1e-5,
    );
    let p = pinv(&a, None)?;
    assert_eq!(p.dtype(), DType::F32);
    p.square()?.sum()?.backward()?;
    assert!(a.grad().unwrap().iter().all(|v| v.is_finite()));
    let diag = Tensor::new(vec![2., 0., 0., 0.5], vec![2, 2])?;
    assert_eq!(matrix_rank(&diag, Some(0.3))?.data_i64()?, [1]);
    close(&pinv(&diag, Some(0.3))?.data(), &[0.5, 0., 0., 0.], 0.0);
    assert!(pinv(&diag, Some(-1.0)).is_err());
    assert!(svd(&Tensor::full(&[2, 2], f64::NAN, DType::F64)?).is_err());
    assert!(svd(&Tensor::from_i64(vec![1, 0, 0, 1], vec![2, 2])?).is_err());
    Ok(())
}

#[test]
fn vector_norm_orders_match_pytorch_and_zero_gradients_are_finite() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, -0.7, 1.3, 1.1, 0.4, -0.5], vec![2, 3])?;
    for (p, key) in [
        (0.0, "0.0"),
        (1.0, "1.0"),
        (2.0, "2.0"),
        (3.5, "3.5"),
        (-1.0, "-1.0"),
        (-2.0, "-2.0"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
    ] {
        x.zero_grad();
        let norm = vector_norm(&x, p, -1, false)?;
        close(&norm.data(), &fixture(&format!("vnorm_{key}")), 1e-11);
        norm.sum()?.backward()?;
        close(
            &x.grad().unwrap(),
            &fixture(&format!("vnorm_{key}_dx")),
            1e-10,
        );
    }
    for p in [0.5, 2., -1., -2.] {
        let x = Tensor::parameter(vec![0., 0., 0., 2.], vec![2, 2])?;
        vector_norm(&x, p, -1, false)?.sum()?.backward()?;
        assert!(x.grad().unwrap().iter().all(|v| v.is_finite()), "p={p}");
    }
    let large = Tensor::new(vec![1e300, 1e300], vec![2])?;
    let norm = vector_norm(&large, 2.0, 0, false)?.item()?;
    assert!((norm / 1e300 - 2f64.sqrt()).abs() < 1e-14);
    Ok(())
}

#[test]
fn truncated_singular_values_have_the_spectral_filter_derivative() -> Result<()> {
    let a = tensor("truncated_a", &[3, 2])?;
    let p = pinv(&a, Some(0.4))?;
    close(&p.data(), &fixture("truncated_pinv"), 1e-12);
    let weights = Tensor::new((0..6).map(|i| 0.2 + i as f64 * 0.13).collect(), vec![2, 3])?;
    gradcheck(&a, || pinv(&a, Some(0.4))?.mul(&weights)?.sum())?;
    let objective = pinv(&a, Some(0.4))?.mul(&weights)?.sum()?;
    let expected = objective
        .gradients(std::slice::from_ref(&a), None, false)?
        .remove(0);
    let graph = objective
        .gradients(std::slice::from_ref(&a), None, true)?
        .remove(0);
    close(&graph.data(), &expected.data(), 1e-12);
    // The thresholded reciprocal is differentiable while the chosen spectral
    // partition stays fixed, including derivatives of the singular subspaces.
    let h = objective.hvp(&a, &a.ones_like()?, false)?;
    let original = a.data();
    let mut ends = Vec::new();
    for sign in [-1., 1.] {
        a.assign(&original.iter().map(|v| v + sign * 1e-5).collect::<Vec<_>>())?;
        ends.push(
            pinv(&a, Some(0.4))?
                .mul(&weights)?
                .sum()?
                .gradients(std::slice::from_ref(&a), None, false)?
                .remove(0)
                .data(),
        );
    }
    a.assign(&original)?;
    close(
        &h.data(),
        &ends[0]
            .iter()
            .zip(&ends[1])
            .map(|(a, b)| (b - a) / 2e-5)
            .collect::<Vec<_>>(),
        1e-6,
    );
    Ok(())
}

#[test]
fn condition_numbers_handle_singular_batches_and_empty_matrix_conventions() -> Result<()> {
    let a = Tensor::parameter(vec![1., 2., 2., 4., 2., 0., 0., 1.], vec![2, 2, 2])?;
    for order in [
        MatrixNorm::One,
        MatrixNorm::NegativeOne,
        MatrixNorm::Infinity,
        MatrixNorm::NegativeInfinity,
        MatrixNorm::Frobenius,
        MatrixNorm::Nuclear,
    ] {
        let c = cond(&a, order)?;
        assert_eq!(c.shape(), [2]);
        assert_eq!(c.data()[0], f64::INFINITY);
        assert!(c.data()[1].is_finite());
        assert!(c.backward_with_grad(&[1., 0.]).is_err());
        assert!(a.grad().is_none());
        c.backward_with_grad(&[0., 1.])?;
        assert!(a.grad().unwrap().iter().all(|v| v.is_finite()));
        a.zero_grad();
    }
    for shape in [
        vec![0, 0],
        vec![0, 3],
        vec![3, 0],
        vec![0, 2, 2],
        vec![2, 0, 0],
    ] {
        let a = Tensor::full(&shape, 0.0, DType::F64)?;
        a.set_requires_grad(true)?;
        for order in [
            MatrixNorm::Two,
            MatrixNorm::NegativeTwo,
            MatrixNorm::One,
            MatrixNorm::NegativeOne,
            MatrixNorm::Infinity,
            MatrixNorm::NegativeInfinity,
        ] {
            let c = cond(&a, order)?;
            assert!(c.data().iter().all(|&v| v == 0.0));
            c.sum()?.backward()?;
            assert_eq!(a.grad().unwrap(), vec![]);
        }
        for order in [MatrixNorm::Frobenius, MatrixNorm::Nuclear] {
            let c = cond(&a, order);
            if shape[shape.len() - 2] != shape[shape.len() - 1] {
                assert!(c.is_err());
            } else {
                assert!(c?.data().iter().all(|&v| v == 0.0));
            }
        }
    }
    Ok(())
}
