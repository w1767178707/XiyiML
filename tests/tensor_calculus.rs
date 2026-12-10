use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    optim::{Adam, Optimizer},
    tensor::GradientSpacing,
};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/tensor_calculus_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (name, values) = s.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * (1. + e.abs()),
            "at {i}: {a} != {e}"
        );
    }
}
fn tensor(shape: &[usize], shift: f64, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| (i % 7) as f64 * 0.17 - 0.4 + shift)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn parameter(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(data, shape, dtype)?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn check(name: &str, output: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let f = fixtures();
    let tolerance = if output.dtype() == DType::F32 {
        2e-4
    } else {
        2e-10
    };
    assert_eq!(
        output.shape(),
        f[&format!("{name}.shape")[..]]
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<_>>()
    );
    close(&output.data(), &f[&format!("{name}.out")[..]], tolerance);
    let weights = Tensor::new_with_dtype(
        (0..output.numel())
            .map(|i| i as f64 * 0.013 + 0.5)
            .collect(),
        output.shape(),
        output.dtype(),
    )?;
    let objective = output.square()?.mul(&weights)?.sum()?;
    let gradients = objective.gradients(inputs, None, true)?;
    let mut directional = Tensor::full(&[], 0., output.dtype())?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &f[&format!("{name}.g{i}")[..]], tolerance);
        let direction = Tensor::new_with_dtype(
            (0..g.numel()).map(|i| i as f64 * 0.017 + 0.2).collect(),
            g.shape(),
            g.dtype(),
        )?;
        directional = directional.add(&g.mul(&direction)?.sum()?)?;
    }
    for (i, h) in directional
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(&h.data(), &f[&format!("{name}.h{i}")[..]], tolerance);
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}

#[test]
fn forward_differences_padding_and_mixed_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for order in [0, 1, 2, 5] {
            let x = tensor(&[3, 4], 0., dtype)?;
            check(
                &format!("diff{order}.{suffix}"),
                &x.transpose(0, 1)?.diff(order, -1, None, None)?,
                &[x],
            )?;
        }
        let x = tensor(&[3, 4], 0.1, dtype)?;
        let p = tensor(&[4, 1], -0.2, dtype)?;
        let q = tensor(&[4, 2], 0.3, dtype)?;
        let out = x.transpose(0, 1)?.diff(2, 1, Some(&p), Some(&q))?;
        check(&format!("diffpad.{suffix}"), &out, &[x, p, q])?;
    }
    Ok(())
}

#[test]
fn sampled_gradients_constant_and_differentiable_coordinates_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for order in [1, 2] {
            let x = tensor(&[3, 4], 0.05, dtype)?;
            let out = x.transpose(0, 1)?.gradient(
                &[GradientSpacing::Scalar(-0.6), GradientSpacing::Scalar(1.3)],
                &[0, 1],
                order,
            )?;
            check(
                &format!("gradient_scalar{order}.{suffix}"),
                &Tensor::stack(&out, 0)?,
                &[x],
            )?;
            let x = tensor(&[3, 4], -0.15, dtype)?;
            let c0 = parameter(vec![-0.8, -0.2, 0.5, 1.7], vec![4], dtype)?;
            let c1 = parameter(vec![1.2, 0.3, -0.7], vec![3], dtype)?;
            let out = x.transpose(0, 1)?.gradient(
                &[
                    GradientSpacing::Coordinates(c1.clone()),
                    GradientSpacing::Coordinates(c0.clone()),
                ],
                &[-1, 0],
                order,
            )?;
            check(
                &format!("gradient_coords{order}.{suffix}"),
                &Tensor::stack(&out, 0)?,
                &[x, c0, c1],
            )?;
        }
    }
    Ok(())
}

#[test]
fn quadrature_prefixes_nonuniform_broadcast_and_coordinate_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for cumulative in [false, true] {
            let key = if cumulative { "cumtrap" } else { "trap" };
            let x = tensor(&[3, 4], 0.1, dtype)?;
            let y = x.transpose(0, 1)?;
            let out = if cumulative {
                y.cumulative_trapezoid(-0.7, -1)?
            } else {
                y.trapezoid(-0.7, -1)?
            };
            check(&format!("{key}_dx.{suffix}"), &out, &[x])?;
            let x = tensor(&[3, 4], 0.1, dtype)?;
            let c = parameter(vec![1.2, 0.3, -0.7], vec![3], dtype)?;
            let y = x.transpose(0, 1)?;
            let out = if cumulative {
                y.cumulative_trapezoid_x(&c, -1)?
            } else {
                y.trapezoid_x(&c, -1)?
            };
            check(&format!("{key}_coords.{suffix}"), &out, &[x, c])?;
            let x = tensor(&[3, 4], 0.1, dtype)?;
            let c = parameter(vec![0., 0.3, 1.1], vec![1, 3], dtype)?;
            let y = x.transpose(0, 1)?;
            let out = if cumulative {
                y.cumulative_trapezoid_x(&c, -1)?
            } else {
                y.trapezoid_x(&c, -1)?
            };
            check(&format!("{key}_broadcast.{suffix}"), &out, &[x, c])?;
            let x = tensor(&[2, 3, 4], 0.1, dtype)?;
            let c = tensor(&[3, 4], 0.7, dtype)?;
            let out = if cumulative {
                x.cumulative_trapezoid_x(&c, 1)?
            } else {
                x.trapezoid_x(&c, 1)?
            };
            check(&format!("{key}_lower_rank.{suffix}"), &out, &[x, c])?;
            let x = tensor(&[3, 4], 0.1, dtype)?;
            let c = parameter(vec![0., 0.7], vec![1, 2], dtype)?;
            let out = if cumulative {
                x.cumulative_trapezoid_x(&c, -1)?
            } else {
                x.trapezoid_x(&c, -1)?
            };
            check(&format!("{key}_width_broadcast.{suffix}"), &out, &[x, c])?;
        }
    }
    Ok(())
}

#[test]
fn difference_preserves_exact_integer_boolean_and_zero_order_semantics() -> Result<()> {
    let x = Tensor::from_i64(vec![i64::MAX, i64::MIN, 9_007_199_254_740_993], vec![3])?;
    assert_eq!(
        x.diff(1, 0, None, None)?.data_i64()?,
        vec![
            1,
            i64::MIN.wrapping_neg().wrapping_add(9_007_199_254_740_993)
        ]
    );
    let b = Tensor::from_bool(vec![true, false, false, true], vec![4])?;
    assert_eq!(b.diff(2, 0, None, None)?.data_bool()?, vec![true, true]);
    let nonsense = Tensor::full(&[], 0., DType::F32)?;
    let original = x.diff(0, 0, Some(&nonsense), None)?;
    assert_eq!(original.id(), x.id());
    assert_eq!(x.diff(0, isize::MIN, None, None)?.id(), x.id());
    let empty_batch = Tensor::parameter(vec![], vec![0, 1_000_000_000])?;
    let empty_difference = empty_batch.diff(999_999_999, 1, None, None)?;
    assert_eq!(empty_difference.shape(), vec![0, 1]);
    assert_eq!(
        empty_difference
            .sum()?
            .gradients(&[empty_batch], None, true)?[0]
            .shape(),
        vec![0, 1_000_000_000]
    );
    assert_eq!(b.diff(usize::MAX, 0, None, None)?.shape(), vec![0]);
    assert_eq!(
        Tensor::from_bool(vec![], vec![0, 3])?
            .diff(1, -1, None, None)?
            .shape(),
        vec![0, 2]
    );
    assert!(nonsense.diff(0, 0, None, None).is_err());
    assert!(x.diff(1, 1, None, None).is_err());
    assert!(x.diff(1, 0, Some(&nonsense), None).is_err());
    let h = Tensor::from_f16_bits(vec![0x8000, 0x7c01], vec![2])?;
    assert_eq!(
        h.diff(0, 0, None, None)?.data_f16_bits()?,
        vec![0x8000, 0x7c01]
    );
    Ok(())
}

#[test]
fn gradient_polynomials_edges_empty_batches_and_invalid_spacing() -> Result<()> {
    let c = Tensor::new(vec![-1., -0.3, 0.2, 1.1], vec![4])?;
    let quadratic = c.square()?;
    let out = quadratic.gradient(&[GradientSpacing::Coordinates(c.clone())], &[], 2)?;
    close(&out[0].data(), &c.scale(2.)?.data(), 1e-12);
    let two = Tensor::new(vec![1., 4.], vec![2])?;
    assert_eq!(two.gradient(&[], &[], 1)?[0].data(), vec![3., 3.]);
    let matrix = Tensor::full(&[3, 4], 1., DType::F64)?;
    assert_eq!(
        matrix
            .gradient(&[GradientSpacing::Scalar(2.)], &[], 2)?
            .len(),
        2
    );
    assert!(
        Tensor::full(&[], 1., DType::F64)?
            .gradient(&[], &[], 1)?
            .is_empty()
    );
    assert_eq!(
        Tensor::new(vec![], vec![0, 5])?.gradient(&[], &[1], 2)?[0].shape(),
        vec![0, 5]
    );
    for s in [0., f64::NAN, f64::INFINITY] {
        assert!(
            matrix
                .gradient(&[GradientSpacing::Scalar(s)], &[0], 1)
                .is_err()
        );
    }
    for data in [
        vec![0., 1., 1., 2.],
        vec![0., 1., 0.5, 2.],
        vec![0., 1., 2., f64::NAN],
    ] {
        assert!(
            quadratic
                .gradient(
                    &[GradientSpacing::Coordinates(Tensor::new(data, vec![4])?)],
                    &[],
                    1
                )
                .is_err()
        );
    }
    assert!(matrix.gradient(&[], &[0, -2], 1).is_err());
    assert!(matrix.gradient(&[], &[2], 1).is_err());
    assert!(matrix.gradient(&[], &[], 0).is_err());
    assert!(two.gradient(&[], &[], 2).is_err());
    assert!(
        matrix
            .gradient(
                &[
                    GradientSpacing::Scalar(1.),
                    GradientSpacing::Scalar(2.),
                    GradientSpacing::Scalar(3.)
                ],
                &[],
                1
            )
            .is_err()
    );
    assert!(
        quadratic
            .gradient(
                &[GradientSpacing::Coordinates(c.to_dtype(DType::F32)?)],
                &[],
                1
            )
            .is_err()
    );
    assert!(
        quadratic
            .gradient(&[GradientSpacing::Coordinates(c.reshape(&[1, 4])?)], &[], 1)
            .is_err()
    );
    assert!(
        quadratic
            .to_dtype(DType::F16)?
            .gradient(&[], &[], 1)
            .is_err()
    );
    Ok(())
}

#[test]
fn quadrature_empty_singleton_signed_widths_broadcast_and_errors() -> Result<()> {
    for n in [0, 1] {
        let y = Tensor::parameter(vec![3.; n * 2], vec![2, n])?;
        let x = Tensor::parameter(vec![0.; n], vec![n])?;
        let out = y.trapezoid_x(&x, -1)?;
        assert_eq!(out.data(), vec![0., 0.]);
        assert_eq!(y.cumulative_trapezoid_x(&x, -1)?.shape(), vec![2, 0]);
        let grads = out.sum()?.gradients(&[y.clone(), x.clone()], None, true)?;
        assert!(grads.iter().all(|g| g.data().iter().all(|&v| v == 0.)));
    }
    let y = Tensor::parameter(vec![1., 2., 3.], vec![1, 3])?;
    let x = Tensor::parameter(vec![0., 1., 2., 3., 2., 0.], vec![2, 3])?;
    let area = y.trapezoid_x(&x, -1)?;
    assert_eq!(area.shape(), vec![2]);
    assert_eq!(area.data(), vec![4., -6.5]);
    assert!(
        area.sum()?
            .gradients(&[y, x], None, true)?
            .iter()
            .all(|g| g.data().iter().all(|v| v.is_finite()))
    );
    let y = Tensor::new(vec![1., 2., 3.], vec![3])?;
    assert_eq!(
        y.trapezoid_x(&Tensor::new(vec![0., 0., 2.], vec![3])?, 0)?
            .item()?,
        5.
    );
    assert_eq!(y.trapezoid(0., 0)?.item()?, 0.);
    assert!(y.trapezoid(f64::INFINITY, 0).is_err());
    assert!(y.trapezoid(1., 1).is_err());
    assert!(
        y.trapezoid_x(&Tensor::new(vec![0., 1.], vec![2])?, 0)
            .is_err()
    );
    assert!(
        y.trapezoid_x(&Tensor::new(vec![0., 1., f64::NAN], vec![3])?, 0)
            .is_err()
    );
    assert!(y.trapezoid_x(&y.to_dtype(DType::F32)?, 0).is_err());
    assert!(y.to_dtype(DType::I64)?.trapezoid(1., 0).is_err());
    Ok(())
}

#[test]
fn sampled_derivative_and_integral_constraints_train_with_adam() -> Result<()> {
    let x = Tensor::linspace(0., 1., 17, DType::F64)?;
    let w = Tensor::parameter(vec![-0.3, 0.8], vec![2])?;
    let mut opt = Adam::new(vec![w.clone()], 0.05)?;
    for _ in 0..250 {
        opt.zero_grad();
        let y = x.mul(&w.select(0, 0)?)?.add(&w.select(0, 1)?)?;
        let derivative = y
            .gradient(&[GradientSpacing::Coordinates(x.clone())], &[], 2)?
            .remove(0);
        let loss = derivative
            .add_scalar(-2.)?
            .square()?
            .mean()?
            .add(&y.trapezoid_x(&x, 0)?.add_scalar(-1.4)?.square()?)?
            .add(&y.select(0, 0)?.add_scalar(-0.4)?.square()?)?;
        loss.backward()?;
        opt.step()?;
    }
    close(&w.data(), &[2., 0.4], 1e-4);
    let y = x.mul(&w.select(0, 0)?)?.add(&w.select(0, 1)?)?;
    let cumulative = y.cumulative_trapezoid_x(&x, 0)?;
    assert!((cumulative.select(0, -1)?.item()? - 1.4).abs() < 1e-4);
    let objective = y
        .diff(2, 0, None, None)?
        .square()?
        .sum()?
        .add(&y.trapezoid_x(&x, 0)?.square()?)?;
    assert!(
        objective
            .hvp(&w, &Tensor::new(vec![0.2, -0.1], vec![2])?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}
