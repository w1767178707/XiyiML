use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    amp::{self, AutocastConfig},
    linalg,
};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/lu_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (name, values) = s.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1. + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}
fn parameter(shape: &[usize], shift: f64, dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i * 37 + 3) * (i * 73 + 11) % 883) as f64 * 0.003 - 0.9 + shift)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn check(name: &str, output: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let fixture = fixtures();
    let tolerance = if output.dtype() == DType::F32 {
        4e-4
    } else {
        2e-8
    };
    close(
        &output.data(),
        &fixture[&format!("{name}.out")[..]],
        tolerance,
    );
    let gs = output.square()?.sum()?.gradients(inputs, None, true)?;
    let mut directional = Tensor::full(&[], 0., output.dtype())?;
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &fixture[&format!("{name}.g{i}")[..]], tolerance);
        let direction = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| j as f64 * 0.03 + 0.2).collect(),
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
        close(
            &h.data(),
            &fixture[&format!("{name}.h{i}")[..]],
            tolerance * 5.,
        );
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}

#[test]
fn rectangular_batched_noncontiguous_factor_and_hvp_match_pytorch() -> Result<()> {
    let fixture = fixtures();
    for shape in [vec![3, 3], vec![4, 3], vec![3, 5], vec![2, 4, 3]] {
        for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
            let x = parameter(&shape, 0., dtype)?;
            let a = x.transpose_dim(-2, -1)?;
            let name = format!(
                "factor{}{suffix}",
                shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join("x")
            );
            let result = linalg::lu_factor(&a)?;
            assert_eq!(result.lu.shape(), a.shape());
            assert_eq!(result.pivots.dtype(), DType::I64);
            close(
                &result.pivots.data(),
                &fixture[&format!("{name}.pivots")[..]],
                0.,
            );
            check(&name, &result.lu, std::slice::from_ref(&x))?;
            let unpacked = linalg::lu_unpack(&result.lu, &result.pivots)?;
            let tolerance = if dtype == DType::F32 { 1e-5 } else { 1e-12 };
            for (suffix, tensor) in [("p", &unpacked.p), ("l", &unpacked.l), ("u", &unpacked.u)] {
                close(
                    &tensor.data(),
                    &fixture[&format!("{name}.{suffix}")[..]],
                    tolerance,
                );
            }
            close(
                &unpacked.p.matmul(&unpacked.l)?.matmul(&unpacked.u)?.data(),
                &a.data(),
                tolerance,
            );
        }
    }
    Ok(())
}

#[test]
fn reusable_solve_all_sides_transposes_and_mixed_hvps_match_pytorch() -> Result<()> {
    for left in [true, false] {
        for adjoint in [false, true] {
            let x = parameter(&[2, 3, 3], 0., DType::F64)?;
            let a = x.add(&Tensor::new(
                vec![0.3, 0.2, 0.1, 2., 2.7, -0.1, 1.5, -0.3, 3.2],
                vec![3, 3],
            )?)?;
            let b = parameter(if left { &[1, 3, 2] } else { &[1, 2, 3] }, 0.2, DType::F64)?;
            let factor = linalg::lu_factor(&a)?;
            let output = linalg::lu_solve(&factor.lu, &factor.pivots, &b, left, adjoint)?;
            let name = format!("solve{}{}", u8::from(left), u8::from(adjoint));
            check(&name, &output, &[x.clone(), b.clone()])?;
            let raw = factor.lu.detach().copy();
            raw.set_requires_grad(true)?;
            let output = linalg::lu_solve(&raw, &factor.pivots, &b, left, adjoint)?;
            check(&format!("packed{name}"), &output, &[raw, b.clone()])?;
            let matrix = if adjoint { a.transpose_dim(-2, -1)? } else { a };
            let product = if left {
                matrix.matmul(&output)?
            } else {
                output.matmul(&matrix)?
            };
            close(&product.data(), &b.expand(&product.shape())?.data(), 1e-12);
        }
    }
    Ok(())
}

#[test]
fn unpack_keeps_fixed_pivots_and_packed_gradients() -> Result<()> {
    let x = parameter(&[2, 3, 3], 0., DType::F64)?;
    let packed = x.add(&Tensor::eye(3, DType::F64)?.scale(2.)?)?;
    let pivots = Tensor::from_i64(vec![2, 3, 3, 3, 2, 3], [2, 3])?;
    let unpacked = linalg::lu_unpack(&packed, &pivots)?;
    check("unpack", &unpacked.l.matmul(&unpacked.u)?, &[x])?;
    assert!(!unpacked.p.requires_grad());
    let a = Tensor::new(
        vec![0.3, 0.2, 0.1, 2., 2.7, -0.1, 1.5, -0.3, 3.2],
        vec![3, 3],
    )?;
    let result = linalg::lu(&a)?;
    close(
        &result.p.matmul(&result.l)?.matmul(&result.u)?.data(),
        &a.data(),
        1e-12,
    );
    Ok(())
}

#[test]
fn f32_transposed_rhs_with_extra_broadcast_batches_matches_pytorch() -> Result<()> {
    let x = parameter(&[2, 3, 3], 0., DType::F32)?;
    let a = x.add(&Tensor::new_with_dtype(
        vec![0.3, 0.2, 0.1, 2., 2.7, -0.1, 1.5, -0.3, 3.2],
        vec![3, 3],
        DType::F32,
    )?)?;
    let b = parameter(&[4, 1, 2, 3], 0.2, DType::F32)?;
    let factor = linalg::lu_factor(&a)?;
    let output = linalg::lu_solve(
        &factor.lu,
        &factor.pivots,
        &b.transpose_dim(-2, -1)?,
        true,
        true,
    )?;
    assert_eq!(output.shape(), [4, 2, 3, 2]);
    check("solve32", &output, &[x, b])
}

#[test]
fn singular_diagnostics_are_returned_and_backward_is_explicitly_unsupported() -> Result<()> {
    let a = Tensor::parameter(vec![1., 2., 2., 4., 2., 1., 1., 3.], vec![2, 2, 2])?;
    assert!(linalg::lu_factor(&a).is_err());
    assert!(linalg::lu_factor_ex(&a, true).is_err());
    let ex = linalg::lu_factor_ex(&a, false)?;
    let fixture = fixtures();
    close(&ex.lu.data(), &fixture["singular.lu"], 0.);
    close(&ex.pivots.data(), &fixture["singular.pivots"], 0.);
    close(&ex.info.data(), &fixture["singular.info"], 0.);
    assert_eq!(ex.info.dtype(), DType::I64);
    assert_eq!(ex.info.shape(), [2]);
    assert!(
        ex.lu
            .sum()?
            .gradients(std::slice::from_ref(&a), None, false)
            .is_err()
    );
    assert!(
        ex.lu
            .sum()?
            .gradients(std::slice::from_ref(&a), None, true)
            .is_err()
    );
    assert!(a.grad().is_none());
    assert!(
        linalg::lu_solve(
            &ex.lu,
            &ex.pivots,
            &Tensor::new(vec![], vec![2, 2, 0])?,
            true,
            false
        )
        .is_err()
    );
    assert!(
        linalg::lu_solve(
            &ex.lu,
            &ex.pivots,
            &Tensor::full(&[2, 2, 1], 1., DType::F64)?,
            true,
            false
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn empty_shapes_large_empty_batches_and_zero_rhs_are_supported() -> Result<()> {
    for shape in [vec![0, 3], vec![3, 0], vec![0, 2, 3], vec![2, 0, 3]] {
        let a = Tensor::parameter(vec![], shape.clone())?;
        let factor = linalg::lu_factor_ex(&a, false)?;
        assert_eq!(factor.lu.shape(), shape);
        assert!(factor.info.data_i64()?.iter().all(|&i| i == 0));
        let unpacked = linalg::lu_unpack(&factor.lu, &factor.pivots)?;
        assert_eq!(
            unpacked.p.matmul(&unpacked.l)?.matmul(&unpacked.u)?.shape(),
            shape
        );
    }
    let huge = Tensor::new(vec![], vec![0, 1_000_000_000, 2])?;
    let factor = linalg::lu_factor(&huge)?;
    assert_eq!(
        linalg::lu_unpack(&factor.lu, &factor.pivots)?.p.shape(),
        [0, 1_000_000_000, 1_000_000_000]
    );
    let empty = Tensor::new(vec![], vec![1_000_000_000, 0, 0])?;
    let pivots = Tensor::from_i64(vec![], [1_000_000_000, 0])?;
    let rhs = Tensor::new(vec![], vec![1_000_000_000, 0, 2])?;
    assert_eq!(
        linalg::lu_solve(&empty, &pivots, &rhs, true, false)?.shape(),
        rhs.shape()
    );
    let a = parameter(&[2, 2], 1., DType::F64)?;
    let f = linalg::lu_factor(&a)?;
    let b = Tensor::parameter(vec![], vec![2, 0])?;
    let y = linalg::lu_solve(&f.lu, &f.pivots, &b, true, false)?;
    let gs = y.sum()?.gradients_with_zeros(&[a, b], None, true)?;
    assert!(gs.iter().all(|g| g.data().iter().all(|&v| v == 0.)));
    Ok(())
}

#[test]
fn bad_pivots_shapes_dtypes_nonfinite_and_stale_graphs_are_rejected() -> Result<()> {
    let a = Tensor::eye(3, DType::F64)?;
    let valid = Tensor::from_i64(vec![1, 2, 3], [3])?;
    let b = Tensor::full(&[3, 1], 1., DType::F64)?;
    for pivots in [
        Tensor::from_i64(vec![0, 2, 3], [3])?,
        Tensor::from_i64(vec![4, 2, 3], [3])?,
        Tensor::from_i64(vec![1, 1, 3], [3])?,
        Tensor::from_i64(vec![1, 2], [2])?,
        Tensor::from_i64(vec![1, 2, 3], [1, 3])?,
        Tensor::new(vec![1., 2., 3.], vec![3])?,
    ] {
        assert!(linalg::lu_unpack(&a, &pivots).is_err());
        assert!(linalg::lu_solve(&a, &pivots, &b, true, false).is_err());
    }
    assert!(linalg::lu_solve(&a, &valid, &b.reshape(&[3])?, true, false).is_err());
    assert!(linalg::lu_solve(&a, &valid, &b.to_dtype(DType::F32)?, true, false).is_err());
    assert!(linalg::lu_factor(&a.to_dtype(DType::F16)?).is_err());
    assert!(linalg::lu_factor(&Tensor::new(vec![f64::NAN], vec![1, 1])?).is_err());
    assert!(linalg::lu_factor(&Tensor::new(vec![1.], vec![1])?).is_err());
    let x = parameter(&[3, 3], 0., DType::F64)?;
    let factor = linalg::lu_factor(&x)?;
    x.assign(&x.data())?;
    assert!(factor.lu.sum()?.backward().is_err());
    Ok(())
}

#[test]
fn lu_reference_calculations_ignore_external_autocast() -> Result<()> {
    let a = parameter(&[3, 3], 0., DType::F32)?;
    let b = parameter(&[3, 2], 0.2, DType::F32)?;
    let base = linalg::lu_factor(&a)?;
    let expected = linalg::lu_solve(&base.lu, &base.pivots, &b, true, false)?;
    let (factor, output) = amp::autocast(AutocastConfig::default(), || {
        let factor = linalg::lu_factor(&a)?;
        let output = linalg::lu_solve(&factor.lu, &factor.pivots, &b, true, false)?;
        Ok((factor, output))
    })?;
    assert_eq!(factor.lu.dtype(), DType::F32);
    assert_eq!(output.dtype(), DType::F32);
    assert_eq!(factor.lu.data(), base.lu.data());
    assert_eq!(output.data(), expected.data());
    Ok(())
}
