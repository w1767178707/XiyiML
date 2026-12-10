use xiyiml::{DType, Result, Tensor, linalg};

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/matrix_functions_cpu.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("missing fixture {name}"))
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

fn parameter(values: &[f64], shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(values.to_vec(), shape.to_vec())
}

fn linspace(count: usize, start: f64, end: f64, shape: &[usize]) -> Result<Tensor> {
    parameter(
        &(0..count)
            .map(|i| start + (end - start) * i as f64 / (count - 1) as f64)
            .collect::<Vec<_>>(),
        shape,
    )
}

fn direction(input: &Tensor, offset: usize) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..input.numel())
            .map(|i| (i as f64 * 0.19 + offset as f64 * 0.23).cos() * 0.3)
            .collect(),
        input.shape(),
        input.dtype(),
    )
}

fn check(
    name: &str,
    inputs: &[Tensor],
    forward: impl Fn() -> Result<Tensor>,
    third: bool,
    tol: f64,
) -> Result<()> {
    for input in inputs {
        input.zero_grad();
        input.retain_grad();
    }
    let output = forward()?;
    close(&output.data(), &fixture(&format!("{name}.output")), tol);
    let loss = output.tanh()?.square()?.sum()?;
    loss.backward()?;
    let grads = loss.gradients(inputs, None, true)?;
    let mut dot = Tensor::full(&[], 0.0, inputs[0].dtype())?;
    for (i, (g, x)) in grads.iter().zip(inputs).enumerate() {
        close(&g.data(), &fixture(&format!("{name}.grad.{i}")), tol * 5.0);
        close(&x.grad().unwrap(), &g.data(), tol * 5.0);
        dot = dot.add(&g.mul(&direction(x, i)?)?.sum()?)?;
    }
    let hs = dot.gradients(inputs, None, third)?;
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &fixture(&format!("{name}.hvp.{i}")), tol * 10.0);
    }
    if third {
        let mut dot = Tensor::full(&[], 0.0, inputs[0].dtype())?;
        for (i, (h, x)) in hs.iter().zip(inputs).enumerate() {
            dot = dot.add(&h.mul(&direction(x, i)?)?.sum()?)?;
        }
        for (i, value) in dot.gradients(inputs, None, false)?.iter().enumerate() {
            close(
                &value.data(),
                &fixture(&format!("{name}.third.{i}")),
                tol * 20.0,
            );
        }
    }
    Ok(())
}

#[test]
fn exponential_matches_torch_with_mixed_higher_derivatives_and_noncontiguous_batches() -> Result<()>
{
    let a = parameter(&[0.3, -0.7, 0.2, 0.6, -0.2, -0.4, 0.1, 0.5, 0.8], &[3, 3])?;
    check(
        "exp",
        std::slice::from_ref(&a),
        || linalg::matrix_exp(&a),
        true,
        2e-12,
    )?;
    let a = parameter(
        &[
            0.3, -0.7, 0.2, 0.6, -0.2, -0.4, 0.1, 0.5, 0.8, -0.5, 0.2, 0.1, -0.6, 0.9, 0.3, 0.4,
            -0.2, -0.7,
        ],
        &[2, 3, 3],
    )?
    .transpose_dim(-2, -1)?;
    check(
        "exp_batch",
        std::slice::from_ref(&a),
        || linalg::matrix_exp(&a),
        false,
        3e-12,
    )
}

#[test]
fn exponential_scaling_handles_nonnormal_large_tiny_and_f32_inputs() -> Result<()> {
    for (name, values, n) in [
        ("exp_rotation", vec![0., -1000., 1000., 0.], 2),
        (
            "exp_nilpotent",
            vec![0., 10000., 0., 0., 0., 10000., 0., 0., 0.],
            3,
        ),
        ("exp_large", vec![20., 3., 0., -20.], 2),
        ("exp_tiny", vec![1e-10, 1e-8, -1e-8, -1e-10], 2),
    ] {
        close(
            &linalg::matrix_exp(&Tensor::new(values, vec![n, n])?)?.data(),
            &fixture(name),
            2e-10,
        );
    }
    let a = Tensor::new_with_dtype(
        vec![0.3, -0.7, 0.2, 0.6, -0.2, -0.4, 0.1, 0.5, 0.8],
        vec![3, 3],
        DType::F32,
    )?;
    a.set_requires_grad(true)?;
    assert_eq!(linalg::matrix_exp(&a)?.dtype(), DType::F32);
    check(
        "exp_f32",
        std::slice::from_ref(&a),
        || linalg::matrix_exp(&a),
        false,
        8e-7,
    )?;
    let z = Tensor::parameter(vec![0.; 9], vec![3, 3])?;
    close(
        &linalg::matrix_exp(&z)?.data(),
        &Tensor::eye(3, DType::F64)?.data(),
        1e-14,
    );
    let objective = linalg::matrix_exp(&z)?.sum()?;
    close(
        &objective.gradients(std::slice::from_ref(&z), None, false)?[0].data(),
        &[1.; 9],
        1e-13,
    );
    // One large nilpotent matrix must not force excessive scaling of another
    // matrix in the same batch, whose small exponential would lose precision.
    let batch = Tensor::new(vec![0.3, -0.7, 0.2, 0.4, 0., 1e100, 0., 0.], vec![2, 2, 2])?;
    let result = linalg::matrix_exp(&batch)?;
    close(
        &result.select(0, 0)?.data(),
        &linalg::matrix_exp(&batch.select(0, 0)?)?.data(),
        1e-13,
    );
    close(&result.select(0, 1)?.data(), &[1., 1e100, 0., 1.], 1e-13);
    Ok(())
}

#[test]
fn matrix_powers_match_torch_for_negative_positive_batch_zero_and_minimum_exponents() -> Result<()>
{
    for exponent in [-3, 1, 7] {
        let a = parameter(&[2., -0.2, 0.3, 1.1], &[2, 2])?;
        check(
            &format!("power{exponent}"),
            std::slice::from_ref(&a),
            || linalg::matrix_power(&a, exponent),
            exponent == -3,
            5e-12,
        )?;
    }
    let a = parameter(&[2., -0.2, 0.3, 1.1, 1.3, 0.5, -0.1, 0.8], &[2, 2, 2])?;
    check(
        "power_batch",
        std::slice::from_ref(&a),
        || linalg::matrix_power(&a, -2),
        false,
        5e-12,
    )?;
    let zero = linalg::matrix_power(&a, 0)?;
    close(&zero.data(), &[1., 0., 0., 1., 1., 0., 0., 1.], 1e-14);
    close(
        &zero
            .sum()?
            .gradients(std::slice::from_ref(&a), None, false)?[0]
            .data(),
        &[0.; 8],
        1e-14,
    );
    let eye = Tensor::eye(2, DType::F64)?;
    close(
        &linalg::matrix_power(&eye, i64::MIN)?.data(),
        &eye.data(),
        1e-14,
    );
    Ok(())
}

#[test]
fn triangular_systems_cover_broadcast_upper_lower_left_right_unit_and_high_order() -> Result<()> {
    for upper in [false, true] {
        for left in [false, true] {
            for unit in [false, true] {
                let a = parameter(&[2., 0.2, -0.4, 0.7, 1.5, 0.1, -0.3, 0.4, 1.8], &[1, 3, 3])?;
                let b = linspace(12, -0.6, 0.8, if left { &[2, 3, 2] } else { &[2, 2, 3] })?;
                let name = format!("tri{}{}{}", u8::from(upper), u8::from(left), u8::from(unit));
                check(
                    &name,
                    &[a.clone(), b.clone()],
                    || linalg::solve_triangular(&a, &b, upper, left, unit),
                    name == "tri111",
                    3e-12,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn triangular_ignored_entries_are_not_read_and_have_zero_gradient() -> Result<()> {
    let a = parameter(
        &[
            f64::NAN,
            0.2,
            -0.4,
            f64::INFINITY,
            f64::NAN,
            0.1,
            f64::NAN,
            f64::NEG_INFINITY,
            f64::NAN,
        ],
        &[3, 3],
    )?;
    let b = parameter(&[0.2, -0.4, 0.7], &[3, 1])?;
    let x = linalg::solve_triangular(&a, &b, true, true, true)?;
    let clean = Tensor::new(vec![1., 0.2, -0.4, 0., 1., 0.1, 0., 0., 1.], vec![3, 3])?;
    close(&x.data(), &linalg::solve(&clean, &b)?.data(), 1e-14);
    let loss = x.square()?.sum()?;
    let gs = loss.gradients(&[a.clone(), b.clone()], None, true)?;
    assert!(gs[0].data().iter().all(|v| v.is_finite()));
    for i in [0, 3, 4, 6, 7, 8] {
        assert_eq!(gs[0].data()[i], 0.0);
    }
    let h = gs[0]
        .sum()?
        .add(&gs[1].sum()?)?
        .gradients(&[a.clone(), b], None, false)?;
    assert!(h.iter().flat_map(Tensor::data).all(f64::is_finite));
    Ok(())
}

#[test]
fn cholesky_solve_matches_projected_torch_factor_derivatives() -> Result<()> {
    // Native Torch cholesky_solve backward does not mask the ignored half.
    // The oracle explicitly projects its factor with tril/triu, the true
    // function differentiated here; finite differences check that contract.
    for upper in [false, true] {
        let a = parameter(&[2., 0.2, -0.4, 0.7, 1.5, 0.1, -0.3, 0.4, 1.8], &[1, 3, 3])?;
        let b = linspace(12, -0.6, 0.8, &[2, 3, 2])?;
        check(
            &format!("chol{}", u8::from(upper)),
            &[a.clone(), b.clone()],
            || linalg::cholesky_solve(&b, &a, upper),
            upper,
            4e-12,
        )?;
    }
    Ok(())
}

#[test]
fn multidot_preserves_endpoint_vector_shapes_and_all_mixed_derivatives() -> Result<()> {
    let a = linspace(4, -0.8, 0.6, &[4])?;
    let b = linspace(12, -0.3, 0.9, &[4, 3])?;
    let c = linspace(6, -0.6, 0.8, &[3, 2])?;
    let d = parameter(&[0.4, -0.8], &[2])?;
    let inputs = [a, b.clone(), c.clone(), d];
    check(
        "multi_vectors",
        &inputs,
        || linalg::multi_dot(&inputs),
        true,
        3e-12,
    )?;
    assert!(linalg::multi_dot(&inputs)?.shape().is_empty());
    let a = linspace(8, -0.8, 0.6, &[2, 4])?;
    let inputs = [a, b, c];
    check(
        "multi_matrix",
        &inputs,
        || linalg::multi_dot(&inputs),
        false,
        3e-12,
    )?;
    assert_eq!(linalg::multi_dot(&inputs)?.shape(), vec![2, 2]);
    let v = Tensor::ones(&[3])?;
    assert_eq!(
        linalg::multi_dot(&[v.clone(), v])?.shape(),
        Vec::<usize>::new()
    );
    Ok(())
}

#[test]
fn functions_validate_shapes_dtypes_singularities_empty_batches_and_overflow() -> Result<()> {
    for shape in [vec![0, 0], vec![0, 3, 3], vec![2, 0, 0]] {
        let a = Tensor::parameter(Vec::new(), shape.clone())?;
        for result in [linalg::matrix_exp(&a)?, linalg::matrix_power(&a, -2)?] {
            assert_eq!(result.shape(), shape);
            assert!(result.data().is_empty());
            result.sum()?.backward()?;
            assert_eq!(a.grad().unwrap(), Vec::<f64>::new());
        }
    }
    let a = Tensor::zeros(&[0, 0])?;
    let b = Tensor::zeros(&[2, 0, 3])?;
    assert_eq!(
        linalg::solve_triangular(&a, &b, true, true, false)?.shape(),
        vec![2, 0, 3]
    );
    assert_eq!(
        linalg::multi_dot(&[Tensor::zeros(&[2, 0])?, Tensor::zeros(&[0, 4])?])?.data(),
        vec![0.; 8]
    );
    let singular = Tensor::zeros(&[2, 2])?;
    assert!(linalg::matrix_power(&singular, -1).is_err());
    assert!(
        linalg::solve_triangular(&singular, &Tensor::ones(&[2, 1])?, false, true, false).is_err()
    );
    assert!(linalg::matrix_exp(&Tensor::ones(&[2, 3])?).is_err());
    assert!(linalg::matrix_exp(&Tensor::from_i64(vec![1, 0, 0, 1], vec![2, 2])?).is_err());
    assert!(linalg::matrix_exp(&Tensor::new(vec![f64::NAN], vec![1, 1])?).is_err());
    assert!(linalg::matrix_exp(&Tensor::new(vec![1000.], vec![1, 1])?).is_err());
    assert!(linalg::matrix_power(&Tensor::new(vec![1e200], vec![1, 1])?, 2).is_err());
    assert!(linalg::multi_dot(&[]).is_err());
    assert!(linalg::multi_dot(&[Tensor::ones(&[2, 2])?, Tensor::ones(&[3, 2])?]).is_err());
    assert!(
        linalg::multi_dot(&[
            Tensor::ones(&[2, 2])?,
            Tensor::full(&[2, 2], 1., DType::F32)?
        ])
        .is_err()
    );
    assert!(
        linalg::solve_triangular(
            &Tensor::eye(2, DType::F64)?,
            &Tensor::ones(&[2])?,
            true,
            true,
            false
        )
        .is_err()
    );
    let tiny = Tensor::full(&[1, 1], 1e-39, DType::F32)?;
    let large_rhs = Tensor::full(&[1, 1], 1., DType::F32)?;
    assert!(linalg::solve_triangular(&tiny, &large_rhs, true, true, false).is_err());
    Ok(())
}
