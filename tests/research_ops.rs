use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor};

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/research_ops_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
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
            .map(|i| (i % 7) as f64 * 0.17 - 0.4 + shift)
            .collect(),
        shape.to_vec(),
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn check(name: &str, y: Tensor, xs: &[Tensor]) -> Result<()> {
    let expected = fixture();
    let tol = if y.dtype() == DType::F64 { 2e-10 } else { 3e-6 };
    close(&y.data(), &expected[&format!("{name}.out")[..]], tol);
    let gs = y.square()?.sum()?.gradients(xs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &expected[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| j as f64 * 0.03 + 0.2).collect(),
            g.shape(),
            g.dtype(),
        )?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    let hs = dot.gradients_with_zeros(xs, None, false)?;
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &expected[&format!("{name}.h{i}")[..]], tol * 3.);
    }
    assert!(xs.iter().all(|x| x.grad().is_none()));
    Ok(())
}

#[test]
fn log_domain_broadcasting_and_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = param(&[2, 1], 0., dtype)?;
        let b = param(&[1, 3], 0.15, dtype)?;
        check(
            &format!("log{suffix}"),
            a.logaddexp(&b)?,
            &[a.clone(), b.clone()],
        )?;
        check(&format!("log2{suffix}"), a.logaddexp2(&b)?, &[a, b])?;
    }
    Ok(())
}

#[test]
fn log_domain_extreme_values_and_gradients_match_pytorch() -> Result<()> {
    let a = Tensor::parameter(
        vec![
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1000.,
            -1000.,
        ],
        vec![7],
    )?;
    let b = Tensor::parameter(
        vec![f64::INFINITY, f64::NEG_INFINITY, 1., 1., 2., 1000., -1000.],
        vec![7],
    )?;
    for (name, y) in [("limits", a.logaddexp(&b)?), ("limits2", a.logaddexp2(&b)?)] {
        close(&y.data(), &fixture()[&format!("{name}.out")[..]], 1e-13);
        let gs = y.sum()?.gradients(&[a.clone(), b.clone()], None, false)?;
        let graph_gs = y.sum()?.gradients(&[a.clone(), b.clone()], None, true)?;
        for (i, g) in gs.iter().enumerate() {
            close(&g.data(), &fixture()[&format!("{name}.g{i}")[..]], 1e-13);
            close(&graph_gs[i].data(), &g.data(), 1e-13);
        }
    }
    let a = param(&[2], 0., DType::F32)?;
    let b = param(&[2], 0.2, DType::F64)?;
    let y = a.logaddexp(&b)?;
    assert_eq!(y.dtype(), DType::F64);
    let gs = y.sum()?.gradients(&[a, b], None, true)?;
    assert_eq!(gs[0].dtype(), DType::F32);
    assert_eq!(gs[1].dtype(), DType::F64);
    Ok(())
}

#[test]
fn kronecker_and_polynomial_features_have_correct_high_derivatives() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = param(&[2, 3], 0., dtype)?;
        let b = param(&[2], 0.1, dtype)?;
        check(
            &format!("kron{suffix}"),
            a.transpose(0, 1)?.kron(&b)?,
            &[a, b],
        )?;
        let x = Tensor::new_with_dtype(vec![-0.4, 0., 0.3, 0.8], vec![4], dtype)?;
        x.set_requires_grad(true)?;
        for increasing in [true, false] {
            check(
                &format!("vander{}{suffix}", u8::from(increasing)),
                x.vander(Some(5), increasing)?,
                std::slice::from_ref(&x),
            )?;
        }
    }
    let x = Tensor::parameter(vec![0.], vec![1])?;
    let cubic = x.vander(Some(4), true)?.select(1, 3)?.sum()?;
    let g = cubic
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    let h = g
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    assert_eq!(h.sum()?.gradients(&[x], None, false)?[0].data(), vec![6.]);
    Ok(())
}

#[test]
fn interpolation_and_composite_arithmetic_mixed_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = param(&[2, 1], 0.1, dtype)?;
        let b = param(&[1, 3], 0.3, dtype)?;
        let w = Tensor::new_with_dtype(vec![0.2, 0.8], vec![2, 1], dtype)?;
        w.set_requires_grad(true)?;
        check(
            &format!("lerp{suffix}"),
            a.lerp(&b, &w)?,
            &[a.clone(), b.clone(), w],
        )?;
        check(
            &format!("lerps{suffix}"),
            a.lerp_scalar(&b, -0.7)?,
            &[a.clone(), b.clone()],
        )?;
        let c = param(&[2, 3], 1.2, dtype)?;
        check(
            &format!("cmul{suffix}"),
            a.addcmul(&b, &c, -0.7)?,
            &[a.clone(), b.clone(), c.clone()],
        )?;
        check(
            &format!("cdiv{suffix}"),
            a.addcdiv(&b, &c, 0.4)?,
            &[a, b, c],
        )?;
    }
    Ok(())
}

#[test]
fn integer_bool_and_high_rank_products_are_exact() -> Result<()> {
    let large = (1_i64 << 60) + 1;
    let a = Tensor::from_i64(vec![large, -large], [2])?;
    assert_eq!(
        a.kron(&Tensor::from_i64(vec![2, 3], [2])?)?.data_i64()?,
        vec![large * 2, large * 3, -large * 2, -large * 3]
    );
    assert_eq!(
        a.vander(Some(2), true)?.data_i64()?,
        vec![1, large, 1, -large]
    );
    assert_eq!(
        Tensor::from_bool(vec![true, false], [2])?
            .vander(Some(3), true)?
            .data_i64()?,
        vec![1, 1, 1, 1, 0, 0]
    );
    assert_eq!(
        Tensor::from_bool(vec![true, false], [2])?
            .kron(&Tensor::from_bool(vec![true, true], [2])?)?
            .data_bool()?,
        vec![true, true, false, false]
    );
    assert_eq!(
        Tensor::from_i64(vec![5], [])?
            .addcmul(
                &Tensor::from_i64(vec![i64::MAX, 2], [2])?,
                &Tensor::from_i64(vec![2, 3], [2])?,
                3.
            )?
            .data_i64()?,
        vec![-1, 23]
    );
    let mut shape = vec![1; 17];
    shape[0] = 2;
    let high = Tensor::parameter(vec![0.2, 0.5], shape.clone())?;
    let output = high.kron(&Tensor::new(vec![2., 3.], vec![2])?)?;
    shape[16] = 2;
    assert_eq!(output.shape(), shape);
    close(&output.data(), &[0.4, 0.6, 1., 1.5], 1e-14);
    assert_eq!(
        output.sum()?.gradients(&[high], None, false)?[0].data(),
        vec![5., 5.]
    );
    Ok(())
}

#[test]
fn empty_features_zero_gradients_and_validation() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, 0.3], vec![2])?;
    assert_eq!(x.vander(Some(0), true)?.shape(), [2, 0]);
    assert_eq!(
        x.vander(Some(1), true)?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        vec![0., 0.]
    );
    assert_eq!(
        Tensor::new(vec![], vec![0])?
            .vander(Some(usize::MAX), false)?
            .shape(),
        [0, usize::MAX]
    );
    let empty = Tensor::new(vec![], vec![0, 2])?;
    assert_eq!(
        empty.kron(&Tensor::new(vec![1.; 6], vec![3, 2])?)?.shape(),
        [0, 4]
    );
    assert_eq!(
        empty
            .logaddexp(&Tensor::full(&[1, 2], 1., DType::F64)?)?
            .shape(),
        [0, 2]
    );
    assert!(x.reshape(&[1, 2])?.vander(None, false).is_err());
    assert!(x.lerp(&x, &x.to_dtype(DType::F32)?).is_err());
    assert!(Tensor::from_i64(vec![1], [])?.logaddexp(&x).is_err());
    assert!(
        Tensor::from_i64(vec![1], [])?
            .addcmul(
                &Tensor::from_i64(vec![2], [])?,
                &Tensor::from_i64(vec![3], [])?,
                0.5
            )
            .is_err()
    );
    assert!(x.addcdiv(&Tensor::from_i64(vec![1], [])?, &x, 1.).is_err());
    assert!(
        Tensor::new(vec![], vec![0, usize::MAX])?
            .kron(&Tensor::new(vec![1., 2.], vec![1, 2])?)
            .is_err()
    );
    Ok(())
}

#[test]
fn low_precision_log_weights_and_dtype_promotion() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let a = Tensor::new_with_dtype(vec![0., 1.], vec![2], dtype)?;
        let b = Tensor::full(&[1], 0., dtype)?;
        a.set_requires_grad(true)?;
        b.set_requires_grad(true)?;
        let y = a.logaddexp(&b)?;
        assert_eq!(y.dtype(), dtype);
        close(
            &y.data(),
            &[std::f64::consts::LN_2, 1_f64.exp().ln_1p()],
            0.005,
        );
        let gs = y.sum()?.gradients(&[a, b], None, true)?;
        assert_eq!(gs[0].dtype(), dtype);
        close(&gs[0].data(), &[0.5, 1. / (1. + (-1_f64).exp())], 0.005);
        close(&gs[1].data(), &[0.5 + 1. / (1. + 1_f64.exp())], 0.005);
    }
    let a = Tensor::full(&[2], 0., DType::F16)?;
    let b = Tensor::full(&[1], 0., DType::BF16)?;
    assert_eq!(a.logaddexp(&b)?.dtype(), DType::F32);
    Ok(())
}

#[test]
fn composite_arithmetic_promotes_all_operands_before_integer_products() -> Result<()> {
    let input = Tensor::full(&[], 1., DType::F64)?;
    let integer = Tensor::from_i64(vec![i64::MAX], vec![])?;
    let y = input.addcmul(&integer, &integer, 1.)?;
    assert_eq!(y.dtype(), DType::F64);
    close(&y.data(), &[(i64::MAX as f64).powi(2)], 1e-14);
    let weight = Tensor::new(vec![-2., 0., 0.5, 1., 3.], vec![5])?;
    let start = Tensor::full(&[], 2., DType::F64)?;
    let end = Tensor::full(&[], 4., DType::F64)?;
    assert_eq!(start.lerp(&end, &weight)?.data(), vec![-2., 2., 3., 4., 8.]);
    // Native PyTorch casts the integer before multiplication. A late
    // F64->F32 conversion gives a different representable float here.
    let integer = Tensor::from_i64(vec![390_063_857_493_981_776], vec![1])?;
    let real = Tensor::new_with_dtype(vec![5.077_542_781_829_834], vec![1], DType::F32)?;
    assert_eq!(
        integer.kron(&real)?.data(),
        vec![1.980_565_825_714_651_1e18]
    );
    Ok(())
}
