use xiyiml::{DType, Result, Tensor, linalg, no_grad};

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + y.abs()),
            "index {i}: {x} != {y}"
        );
    }
}
fn fixture(name: &str) -> Vec<f64> {
    let line = include_str!("fixtures/linalg_cpu.tsv")
        .lines()
        .find(|line| line.split('\t').next() == Some(name))
        .expect("fixture name");
    line.split('\t')
        .nth(2)
        .expect("fixture values")
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|x| x.parse().unwrap())
        .collect()
}
fn parameter(values: Vec<f64>, shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(values, shape.to_vec())
}
fn general() -> Result<Tensor> {
    parameter(vec![3., -0.4, 0.7, 0.2, 2.1, -0.3, -0.6, 0.4, 1.8], &[3, 3])
}
fn spd() -> Result<Tensor> {
    parameter(vec![4., 0.8, -0.4, 0.8, 3., 0.5, -0.4, 0.5, 2.], &[3, 3])
}
fn symmetric_from(x: &Tensor) -> Result<Tensor> {
    x.add(&x.transpose_dim(-2, -1)?)?.scale(0.5)
}
fn gradcheck(input: &Tensor, f: impl Fn() -> Result<Tensor>) -> Result<()> {
    input.zero_grad();
    f()?.backward()?;
    let analytical = input.grad().unwrap();
    let original = input.data();
    for i in 0..input.numel() {
        let mut data = original.clone();
        data[i] += 1e-5;
        input.assign(&data)?;
        let plus = no_grad(&f)?.item()?;
        data[i] -= 2e-5;
        input.assign(&data)?;
        let minus = no_grad(&f)?.item()?;
        close(&[analytical[i]], &[(plus - minus) / 2e-5], 2e-7);
    }
    input.assign(&original)?;
    Ok(())
}

#[test]
fn solve_and_batched_inverse_match_torch_values_and_gradients() -> Result<()> {
    let a = general()?;
    let b = parameter(vec![0.3, -0.7, 1.2, 0.5, -0.4, 0.8], &[3, 2])?;
    let x = linalg::solve(&a, &b)?;
    close(&x.data(), &fixture("solve"), 1e-12);
    x.square()?.mean()?.backward()?;
    close(&a.grad().unwrap(), &fixture("solve_da"), 1e-12);
    close(&b.grad().unwrap(), &fixture("solve_db"), 1e-12);
    gradcheck(&a, || linalg::solve(&a, &b)?.square()?.mean())?;
    gradcheck(&b, || linalg::solve(&a, &b)?.square()?.mean())?;
    let a = parameter(vec![3., 1., 1., 2., 2., -0.2, 0.5, 4.], &[2, 2, 2])?;
    let inverse = linalg::inv(&a)?;
    assert_eq!(inverse.shape(), vec![2, 2, 2]);
    close(&inverse.data(), &fixture("inv_batch"), 1e-12);
    inverse.square()?.mean()?.backward()?;
    close(&a.grad().unwrap(), &fixture("inv_batch_da"), 1e-12);
    close(
        &a.matmul(&inverse)?.data(),
        &[1., 0., 0., 1., 1., 0., 0., 1.],
        1e-12,
    );
    Ok(())
}

#[test]
fn solve_broadcasts_vector_and_matrix_rhs_and_handles_pivots() -> Result<()> {
    let a = parameter(vec![0., 2., 1., 3.], &[2, 2])?;
    let b = parameter(vec![4., 7.], &[2])?;
    close(&linalg::solve(&a, &b)?.data(), &[1., 2.], 1e-12);
    gradcheck(&a, || linalg::solve(&a, &b)?.square()?.sum())?;
    gradcheck(&b, || linalg::solve(&a, &b)?.square()?.sum())?;
    let a = a.unsqueeze(0)?.expand(&[3, 2, 2])?;
    let rhs = Tensor::ones(&[1, 2, 1])?;
    assert_eq!(linalg::solve(&a, &rhs)?.shape(), vec![3, 2, 1]);
    let vec_rhs = Tensor::new(vec![1., 2.], vec![2])?;
    assert_eq!(linalg::solve(&a, &vec_rhs)?.shape(), vec![3, 2]);
    Ok(())
}

#[test]
fn determinant_and_logdet_match_torch_and_singular_cofactors() -> Result<()> {
    let a = parameter(vec![3., 1., 1., 2., 2., -0.2, 0.5, 4.], &[2, 2, 2])?;
    let d = linalg::det(&a)?;
    close(&d.data(), &fixture("det_batch"), 1e-12);
    d.square()?.sum()?.backward()?;
    close(&a.grad().unwrap(), &fixture("det_batch_da"), 1e-12);
    a.zero_grad();
    let (sign, log) = linalg::slogdet(&a)?;
    close(&sign.data(), &fixture("slogdet_sign"), 1e-12);
    close(&log.data(), &fixture("slogdet_log"), 1e-12);
    log.square()?.sum()?.backward()?;
    close(&a.grad().unwrap(), &fixture("slogdet_da"), 1e-12);
    gradcheck(&a, || linalg::det(&a)?.sum())?;
    gradcheck(&a, || linalg::slogdet(&a)?.1.sum())?;
    let singular = parameter(vec![1., 2., 2., 4.], &[2, 2])?;
    linalg::det(&singular)?.backward()?;
    close(&singular.grad().unwrap(), &[4., -2., -2., 1.], 1e-12);
    let (s, l) = linalg::slogdet(&singular)?;
    assert_eq!(s.item()?, 0.);
    assert_eq!(l.item()?, f64::NEG_INFINITY);
    assert!(l.backward().is_err());
    assert!(
        linalg::det(&singular)?
            .gradients(&[singular], None, true)
            .is_err()
    );
    Ok(())
}

#[test]
fn cholesky_matches_torch_for_both_triangles_and_symmetric_gradients() -> Result<()> {
    let a = spd()?;
    let weights = Tensor::new(
        vec![0.2, -0.4, 0.7, -0.1, 0.6, 0.3, 0.8, -0.5, 1.2],
        vec![3, 3],
    )?;
    for upper in [false, true] {
        a.zero_grad();
        let l = linalg::cholesky(&a, upper)?;
        let suffix = if upper { "upper" } else { "lower" };
        close(&l.data(), &fixture(&format!("chol_{suffix}")), 1e-12);
        l.mul(&weights)?.square()?.sum()?.backward()?;
        close(
            &a.grad().unwrap(),
            &fixture(&format!("chol_{suffix}_da")),
            1e-12,
        );
        let reconstructed = if upper {
            l.transpose(0, 1)?.matmul(&l)?
        } else {
            l.matmul(&l.transpose(0, 1)?)?
        };
        close(&reconstructed.data(), &a.data(), 1e-12);
        gradcheck(&a, || {
            linalg::cholesky(&symmetric_from(&a)?, upper)?
                .mul(&weights)?
                .square()?
                .sum()
        })?;
    }
    Ok(())
}

#[test]
fn qr_matches_canonical_torch_qr_and_gradients() -> Result<()> {
    let a = parameter(
        vec![
            0.2, 0.7, -0.3, 1.1, -0.4, 0.8, 0.5, 0.9, 1.3, -0.6, 0.1, 0.4,
        ],
        &[4, 3],
    )?;
    let (q, r) = linalg::qr(&a)?;
    close(&q.data(), &fixture("qr_q"), 1e-12);
    close(&r.data(), &fixture("qr_r"), 1e-12);
    let qw = Tensor::linspace(-0.7, 0.9, 12, DType::F64)?.reshape(&[4, 3])?;
    let rw = Tensor::linspace(0.2, 1.0, 9, DType::F64)?.reshape(&[3, 3])?;
    q.mul(&qw)?.square()?.sum()?.backward()?;
    close(&a.grad().unwrap(), &fixture("qr_q_da"), 1e-12);
    a.zero_grad();
    r.mul(&rw)?.square()?.sum()?.backward()?;
    close(&a.grad().unwrap(), &fixture("qr_r_da"), 1e-12);
    close(&q.matmul(&r)?.data(), &a.data(), 1e-12);
    close(
        &q.transpose(0, 1)?.matmul(&q)?.data(),
        &Tensor::eye(3, DType::F64)?.data(),
        1e-12,
    );
    gradcheck(&a, || {
        let (q, r) = linalg::qr(&a)?;
        q.mul(&qw)?
            .square()?
            .sum()?
            .add(&r.mul(&rw)?.square()?.sum()?)
    })?;
    // Rank-deficient inference is valid; differentiation reports singular R.
    let zero = Tensor::zeros(&[3, 2])?;
    let (q, r) = linalg::qr(&zero)?;
    close(&q.matmul(&r)?.data(), &zero.data(), 1e-12);
    let wide = Tensor::ones(&[2, 3])?;
    let (q, r) = linalg::qr(&wide)?;
    assert_eq!(q.shape(), vec![2, 2]);
    assert_eq!(r.shape(), vec![2, 3]);
    close(&q.matmul(&r)?.data(), &wide.data(), 1e-12);
    Ok(())
}

#[test]
fn symmetric_eigen_matches_torch_and_analytic_gradients() -> Result<()> {
    let a = spd()?;
    let (w, v) = linalg::eigh(&a)?;
    close(&w.data(), &fixture("eigh_w"), 1e-12);
    close(&v.data(), &fixture("eigh_v"), 1e-12);
    let weights = Tensor::new(vec![0.2, 0.7, 1.3], vec![3])?;
    w.mul(&weights)?.square()?.sum()?.backward()?;
    close(&a.grad().unwrap(), &fixture("eigh_w_da"), 1e-12);
    a.zero_grad();
    let vw = Tensor::new(
        vec![0.2, -0.4, 0.7, -0.1, 0.6, 0.3, 0.8, -0.5, 1.2],
        vec![3, 3],
    )?;
    v.mul(&vw)?.square()?.sum()?.backward()?;
    close(&a.grad().unwrap(), &fixture("eigh_v_da"), 1e-11);
    close(
        &v.mul(&w.unsqueeze(0)?)?.matmul(&v.transpose(0, 1)?)?.data(),
        &a.data(),
        1e-12,
    );
    gradcheck(&a, || {
        let (w, v) = linalg::eigh(&symmetric_from(&a)?)?;
        w.mul(&weights)?
            .square()?
            .sum()?
            .add(&v.mul(&vw)?.square()?.sum()?)
    })?;
    Ok(())
}

#[test]
fn higher_derivatives_match_centered_differences() -> Result<()> {
    let a = parameter(vec![3., 0.2, -0.4, 2.], &[2, 2])?;
    let b = Tensor::new(vec![0.7, -0.3], vec![2])?;
    for mode in 0..4 {
        let objective = || match mode {
            0 => linalg::solve(&a, &b)?.square()?.sum(),
            1 => linalg::det(&a),
            2 => linalg::slogdet(&a).map(|(_, l)| l),
            _ => {
                let (q, r) = linalg::qr(&a)?;
                let weights = Tensor::new(vec![0.2, 0.4, -0.7, 1.1], vec![2, 2])?;
                q.mul(&weights)?
                    .square()?
                    .sum()?
                    .add(&r.mul(&weights)?.square()?.sum()?)
            }
        };
        let grad = objective()?.gradients(std::slice::from_ref(&a), None, true)?[0].clone();
        let hessian = grad.jacobian(&a, false)?.data();
        let original = a.data();
        for j in 0..4 {
            let mut values = original.clone();
            values[j] += 1e-5;
            a.assign(&values)?;
            let plus = objective()?.gradients(std::slice::from_ref(&a), None, false)?[0].data();
            values[j] -= 2e-5;
            a.assign(&values)?;
            let minus = objective()?.gradients(std::slice::from_ref(&a), None, false)?[0].data();
            for i in 0..4 {
                close(&[hessian[i * 4 + j]], &[(plus[i] - minus[i]) / 2e-5], 1e-6);
            }
        }
        a.assign(&original)?;
    }
    let a = spd()?;
    for mode in 0..3 {
        let objective = || {
            let sym = symmetric_from(&a)?;
            match mode {
                0 => linalg::cholesky(&sym, false)?.sum(),
                1 => {
                    let weights = Tensor::new(vec![0.3, -0.2, 0.8], vec![3])?;
                    linalg::eigvalsh(&sym)?.mul(&weights)?.square()?.sum()
                }
                _ => {
                    let weights = Tensor::linspace(-0.3, 1.1, 9, DType::F64)?.reshape(&[3, 3])?;
                    linalg::eigh(&sym)?.1.mul(&weights)?.square()?.sum()
                }
            }
        };
        let first = objective()?.gradients(std::slice::from_ref(&a), None, true)?[0].clone();
        // Differentiating a nontrivial entry checks the actual graph VJP path.
        let second =
            first
                .select(0, 0)?
                .select(0, 0)?
                .gradients(std::slice::from_ref(&a), None, false)?[0]
                .data();
        let original = a.data();
        let mut values = original.clone();
        values[0] += 1e-5;
        a.assign(&values)?;
        let plus = objective()?.gradients(std::slice::from_ref(&a), None, false)?[0].data()[0];
        values[0] -= 2e-5;
        a.assign(&values)?;
        let minus = objective()?.gradients(std::slice::from_ref(&a), None, false)?[0].data()[0];
        close(&[second[0]], &[(plus - minus) / 2e-5], 2e-6);
        a.assign(&original)?;
    }
    Ok(())
}

#[test]
fn reduced_qr_uses_thin_output_for_tall_narrow_matrices() -> Result<()> {
    let rows = 4096;
    let data = (0..rows)
        .flat_map(|i| [1.0 + (i % 13) as f64 * 0.03, (i as f64 * 0.17).sin()])
        .collect();
    let a = Tensor::new(data, vec![rows, 2])?;
    let (q, r) = linalg::qr(&a)?;
    assert_eq!(q.shape(), vec![rows, 2]);
    assert_eq!(r.shape(), vec![2, 2]);
    close(&q.matmul(&r)?.data(), &a.data(), 2e-12);
    close(
        &q.transpose(0, 1)?.matmul(&q)?.data(),
        &[1., 0., 0., 1.],
        2e-12,
    );
    Ok(())
}

#[test]
fn dtype_batches_empty_and_invalid_contracts() -> Result<()> {
    let a = spd()?.detach().to_dtype(DType::F32)?;
    assert_eq!(linalg::inv(&a)?.dtype(), DType::F32);
    let batch = a.unsqueeze(0)?.expand(&[2, 3, 3])?;
    assert_eq!(linalg::eigh(&batch)?.0.shape(), vec![2, 3]);
    assert_eq!(linalg::qr(&batch)?.0.shape(), vec![2, 3, 3]);
    assert_eq!(linalg::cholesky(&batch, false)?.shape(), vec![2, 3, 3]);
    let empty = Tensor::zeros(&[0, 0])?;
    assert_eq!(linalg::det(&empty)?.item()?, 1.);
    assert_eq!(linalg::inv(&empty)?.shape(), vec![0, 0]);
    assert_eq!(linalg::eigh(&empty)?.0.shape(), vec![0]);
    assert_eq!(linalg::qr(&Tensor::zeros(&[0, 3])?)?.1.shape(), vec![0, 3]);
    assert!(linalg::inv(&Tensor::ones(&[2, 2])?).is_err());
    assert!(linalg::cholesky(&Tensor::new(vec![1., 2., 2., 1.], vec![2, 2])?, false).is_err());
    assert!(linalg::cholesky(&general()?, false).is_err());
    assert!(linalg::eigh(&general()?).is_err());
    assert!(linalg::solve(&Tensor::ones(&[2, 3])?, &Tensor::ones(&[2])?).is_err());
    assert!(linalg::qr(&Tensor::parameter(vec![1.; 6], vec![2, 3])?).is_err());
    let repeated = Tensor::eye(2, DType::F64)?;
    repeated.set_requires_grad(true)?;
    assert!(linalg::eigh(&repeated)?.1.sum()?.backward().is_err());
    Ok(())
}
