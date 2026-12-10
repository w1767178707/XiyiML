use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    optim::{Adam, Optimizer},
    special,
};
type Polynomial = fn(&Tensor, usize) -> Result<Tensor>;
fn polynomials() -> Vec<(&'static str, Polynomial)> {
    vec![
        ("chebyshev_polynomial_t", special::chebyshev_polynomial_t),
        ("chebyshev_polynomial_u", special::chebyshev_polynomial_u),
        ("chebyshev_polynomial_v", special::chebyshev_polynomial_v),
        ("chebyshev_polynomial_w", special::chebyshev_polynomial_w),
        ("hermite_polynomial_h", special::hermite_polynomial_h),
        ("hermite_polynomial_he", special::hermite_polynomial_he),
        ("laguerre_polynomial_l", special::laguerre_polynomial_l),
        ("legendre_polynomial_p", special::legendre_polynomial_p),
    ]
}
type Unary = fn(&Tensor) -> Result<Tensor>;
fn bessels() -> Vec<(&'static str, Unary)> {
    vec![
        ("i0", special::i0),
        ("i1", special::i1),
        ("i0e", special::i0e),
        ("i1e", special::i1e),
    ]
}
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/orthogonal_special_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('|').unwrap();
            (
                n,
                v.split(',')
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
fn leaf(values: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(values, shape, dtype)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn check(name: &str, y: Tensor, x: &Tensor, tol: f64) -> Result<()> {
    let f = fixture();
    close(&y.data(), &f[&format!("{name}.out")[..]], tol);
    let g = y
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(x), None, true)?
        .remove(0);
    close(&g.data(), &f[&format!("{name}.grad")[..]], tol * 3.);
    let v = Tensor::new_with_dtype(
        (0..x.numel()).map(|i| i as f64 * 0.03 + 0.2).collect(),
        x.shape(),
        x.dtype(),
    )?;
    let h = g
        .mul(&v)?
        .sum()?
        .gradients_with_zeros(std::slice::from_ref(x), None, false)?
        .remove(0);
    close(&h.data(), &f[&format!("{name}.hvp")[..]], tol * 10.);
    assert!(x.grad().is_none());
    Ok(())
}
#[test]
fn polynomial_values_native_and_derivative_recurrences_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for (name, f) in polynomials() {
            for n in [0, 1, 4, 7] {
                let x = leaf(vec![-0.8, -0.3, 0., 0.2, 0.5, 0.9], vec![2, 3], dtype)?;
                check(
                    &format!("{name}.{n}.{suffix}"),
                    f(&x.transpose(0, 1)?, n)?,
                    &x,
                    if dtype == DType::F64 { 2e-10 } else { 2e-5 },
                )?;
            }
        }
    }
    Ok(())
}
#[test]
fn modified_bessel_values_and_mixed_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for (name, f) in bessels() {
            let x = leaf(
                vec![-8., -2., -0.01, 0., 0.01, 0.3, 2., 8.],
                vec![2, 4],
                dtype,
            )?;
            check(
                &format!("{name}.{suffix}"),
                f(&x.transpose(0, 1)?)?,
                &x,
                if dtype == DType::F64 { 3e-11 } else { 4e-6 },
            )?;
        }
    }
    Ok(())
}
#[test]
fn bessel_series_asymptotics_parity_scaled_large_values_and_limits() -> Result<()> {
    let wide = Tensor::new(
        vec![-700., -100., -32., -1e-6, 0., 1e-6, 32., 32.001, 100., 700.],
        vec![10],
    )?;
    let limits = Tensor::new(
        vec![
            f64::NEG_INFINITY,
            -1e300,
            -1000.,
            -0.,
            0.,
            1000.,
            1e300,
            f64::INFINITY,
            f64::NAN,
        ],
        vec![9],
    )?;
    for (name, f) in bessels() {
        close(
            &f(&wide)?.data(),
            &fixture()[&format!("{name}.wide")[..]],
            5e-13,
        );
        close(
            &f(&limits)?.data(),
            &fixture()[&format!("{name}.limits")[..]],
            5e-13,
        );
    }
    let x = Tensor::new(vec![-2., -0.3, 0., 0.3, 2.], vec![5])?;
    assert_eq!(special::i0(&x)?.data(), special::i0(&x.neg()?)?.data());
    close(
        &special::i1(&x)?.data(),
        &special::i1(&x.neg()?)?.neg()?.data(),
        1e-15,
    );
    let huge = special::i0e(&Tensor::full(&[], 1e300, DType::F64)?)?.item()?;
    assert!(huge > 0. && huge.is_finite());
    assert!((huge * 1e150 - (1. / std::f64::consts::TAU).sqrt()).abs() < 1e-13);
    Ok(())
}
#[test]
fn polynomial_constants_ignore_nonfinite_input_and_keep_zero_vjp() -> Result<()> {
    let x = Tensor::parameter(
        vec![f64::NEG_INFINITY, f64::NAN, 0., 1., -1., f64::INFINITY],
        vec![6],
    )?;
    for (name, f) in polynomials() {
        let y = f(&x, 0)?;
        assert!(y.requires_grad());
        assert_eq!(y.data(), fixture()[&format!("{name}.constant")[..]]);
        for graph in [false, true] {
            assert_eq!(
                y.sum()?.gradients(std::slice::from_ref(&x), None, graph)?[0].data(),
                vec![0.; 6]
            );
        }
    }
    Ok(())
}
#[test]
fn analytic_i1_origin_third_derivative_and_scaled_boundary_conventions() -> Result<()> {
    let x = Tensor::parameter(vec![0.], vec![])?;
    let g = special::i1(&x)?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    assert_eq!(g.item()?, 0.5);
    let h = g.gradients(std::slice::from_ref(&x), None, true)?.remove(0);
    assert_eq!(h.item()?, 0.);
    assert_eq!(
        h.gradients(std::slice::from_ref(&x), None, false)?[0].item()?,
        0.375
    );
    let g = special::i0e(&x)?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    assert_eq!(g.item()?, 0.);
    assert_eq!(
        g.gradients(std::slice::from_ref(&x), None, false)?[0].item()?,
        0.5
    );
    let g = special::i1e(&x)?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    assert_eq!(g.item()?, 0.5);
    assert_eq!(
        g.gradients(std::slice::from_ref(&x), None, false)?[0].item()?,
        0.
    );
    Ok(())
}
#[test]
fn empty_scalar_dtype_and_degree_validation() -> Result<()> {
    let x = Tensor::new(vec![], vec![0, 2])?;
    for (_, f) in polynomials() {
        assert_eq!(f(&x, 256)?.shape(), [0, 2]);
        assert!(f(&x, 257).is_err());
        assert!(f(&Tensor::full(&[2], 1., DType::F16)?, 3).is_err());
    }
    for (_, f) in bessels() {
        assert_eq!(f(&x)?.shape(), [0, 2]);
        assert_eq!(f(&Tensor::scalar(0.))?.shape(), Vec::<usize>::new());
        assert!(f(&Tensor::from_i64(vec![0], vec![])?).is_err());
    }
    Ok(())
}
#[test]
fn polynomial_basis_and_circular_bessel_training_are_differentiable() -> Result<()> {
    let x = Tensor::linspace(-1., 1., 32, DType::F64)?;
    let basis = Tensor::stack(
        &(0..5)
            .map(|n| special::legendre_polynomial_p(&x, n))
            .collect::<Result<Vec<_>>>()?,
        1,
    )?;
    let target = basis.matmul(&Tensor::new(vec![0.3, -0.2, 0.15, 0.05, -0.1], vec![5, 1])?)?;
    let weights = Tensor::parameter(vec![0.; 5], vec![5, 1])?;
    let mut opt = Adam::new(vec![weights.clone()], 0.05)?;
    for _ in 0..250 {
        opt.zero_grad();
        basis
            .matmul(&weights)?
            .sub(&target)?
            .square()?
            .mean()?
            .backward()?;
        opt.step()?;
    }
    assert!(
        basis
            .matmul(&weights)?
            .sub(&target)?
            .square()?
            .mean()?
            .item()?
            < 1e-11
    );
    let raw = Tensor::parameter(vec![0.8], vec![])?;
    let mut opt = Adam::new(vec![raw.clone()], 0.15)?;
    let cosine = Tensor::new(vec![-0.3, -0.1, 0., 0.1, 0.3], vec![5])?
        .cos()?
        .mean()?;
    let objective = |r: &Tensor| -> Result<Tensor> {
        let k = r.softplus(1., 20.)?.add_scalar(0.01)?;
        k.add(&special::i0e(&k)?.log()?)?.sub(&k.mul(&cosine)?)
    };
    let before = objective(&raw)?.item()?;
    for _ in 0..180 {
        opt.zero_grad();
        objective(&raw)?.backward()?;
        opt.step()?;
    }
    assert!(objective(&raw)?.item()? < before - 0.7);
    assert!(
        objective(&raw)?
            .hvp(&raw, &Tensor::scalar(0.3), false)?
            .item()?
            .is_finite()
    );
    Ok(())
}
