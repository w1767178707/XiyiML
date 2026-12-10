use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor};

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/elementary_cpu.txt")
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
            "index{i}: {a} != {b}"
        );
    }
}
fn check(name: &str, y: Tensor, xs: &[Tensor]) -> Result<()> {
    let f = fixture();
    let tol = if y.dtype() == DType::F64 { 2e-10 } else { 1e-5 };
    close(&y.data(), &f[&format!("{name}.out")[..]], tol);
    let gs = y.square()?.sum()?.gradients(xs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &f[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| j as f64 * 0.03 + 0.2).collect(),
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
        close(&h.data(), &f[&format!("{name}.h{i}")[..]], tol * 4.);
    }
    assert!(xs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
type Unary = fn(&Tensor) -> Result<Tensor>;
fn functions() -> Vec<(&'static str, Unary)> {
    vec![
        ("tan", Tensor::tan),
        ("asin", Tensor::asin),
        ("acos", Tensor::acos),
        ("atan", Tensor::atan),
        ("sinh", Tensor::sinh),
        ("cosh", Tensor::cosh),
        ("asinh", Tensor::asinh),
        ("acosh", Tensor::acosh),
        ("atanh", Tensor::atanh),
        ("exp2", Tensor::exp2),
        ("log2", Tensor::log2),
        ("log10", Tensor::log10),
    ]
}
#[test]
fn unary_noncontiguous_values_gradients_and_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        for (name, f) in functions() {
            let shift = match name {
                "acosh" => 1.6,
                "log2" | "log10" => 1.2,
                _ => 0.,
            };
            let x = Tensor::new_with_dtype(
                (0..6)
                    .map(|i| (i % 7) as f64 * 0.17 - 0.4 + shift)
                    .collect(),
                vec![2, 3],
                dtype,
            )?;
            x.set_requires_grad(true)?;
            check(&format!("{name}{suffix}"), f(&x.transpose(0, 1)?)?, &[x])?;
        }
    }
    Ok(())
}
#[test]
fn binary_broadcast_values_and_mixed_hvps_match_pytorch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let a = Tensor::new_with_dtype(vec![-0.4, 0.7], vec![2, 1], dtype)?;
        let b = Tensor::new_with_dtype(vec![-0.8, 0.3, 1.2], vec![1, 3], dtype)?;
        a.set_requires_grad(true)?;
        b.set_requires_grad(true)?;
        check(
            &format!("atan2{suffix}"),
            a.atan2(&b)?,
            &[a.clone(), b.clone()],
        )?;
        check(&format!("hypot{suffix}"), a.hypot(&b)?, &[a, b])?;
    }
    Ok(())
}
#[test]
fn unary_domains_endpoints_and_infinities_match_cpu_reference() -> Result<()> {
    let x = Tensor::parameter(
        vec![
            f64::NEG_INFINITY,
            -2.,
            -1.,
            -0.,
            0.,
            1.,
            2.,
            f64::INFINITY,
            f64::NAN,
        ],
        vec![9],
    )?;
    for (name, f) in functions() {
        let y = f(&x)?;
        close(&y.data(), &fixture()[&format!("{name}.limits")[..]], 1e-13);
        let g = y
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?
            .remove(0);
        close(
            &g.data(),
            &fixture()[&format!("{name}.limits_grad")[..]],
            1e-13,
        );
        let gg = y
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?
            .remove(0);
        close(&gg.data(), &g.data(), 1e-13);
    }
    Ok(())
}
#[test]
fn signed_zero_quadrants_and_singular_binary_gradients_match_pytorch() -> Result<()> {
    let y = Tensor::parameter(
        vec![0., -0., 0., -0., 0., f64::INFINITY, 1., f64::NAN],
        vec![8],
    )?;
    let x = Tensor::parameter(vec![0., 0., -0., -0., 1., 1., f64::INFINITY, 1.], vec![8])?;
    for (name, z) in [("atan2", y.atan2(&x)?), ("hypot", y.hypot(&x)?)] {
        close(&z.data(), &fixture()[&format!("{name}.limits")[..]], 1e-13);
        let gs = z.sum()?.gradients(&[y.clone(), x.clone()], None, false)?;
        let graph = z.sum()?.gradients(&[y.clone(), x.clone()], None, true)?;
        for (i, g) in gs.iter().enumerate() {
            close(
                &g.data(),
                &fixture()[&format!("{name}.limits_g{i}")[..]],
                1e-13,
            );
            close(&graph[i].data(), &g.data(), 1e-13);
        }
    }
    assert!(y.atan2(&x)?.data()[1].is_sign_negative());
    assert_eq!(y.atan2(&x)?.data()[2], std::f64::consts::PI);
    assert_eq!(y.atan2(&x)?.data()[3], -std::f64::consts::PI);
    let zero = Tensor::parameter(vec![0.], vec![])?;
    let origin = zero.atan2(&Tensor::full(&[], 0., DType::F64)?)?;
    let first = origin
        .gradients(std::slice::from_ref(&zero), None, true)?
        .remove(0);
    assert_eq!(first.item()?, 0.);
    assert!(
        first.gradients(std::slice::from_ref(&zero), None, false)?[0]
            .item()?
            .is_nan()
    );
    Ok(())
}
#[test]
fn hypot_stays_finite_for_large_and_small_coordinates() -> Result<()> {
    for value in [1e300, 1e-300] {
        let x = Tensor::parameter(vec![value], vec![])?;
        let y = Tensor::parameter(vec![value], vec![])?;
        let h = x.hypot(&y)?;
        assert!((h.item()? / value - 2_f64.sqrt()).abs() < 1e-14);
        let gs = h.gradients(&[x, y], None, false)?;
        close(&gs[0].data(), &[1. / 2_f64.sqrt()], 1e-14);
        close(&gs[1].data(), &[1. / 2_f64.sqrt()], 1e-14);
    }
    Ok(())
}

#[test]
fn f32_underflow_and_subnormal_backward_matches_graph_and_pytorch() -> Result<()> {
    let a = Tensor::new_with_dtype(vec![1e-30, 1e-20], vec![2], DType::F32)?;
    a.set_requires_grad(true)?;
    let b = a.detach().copy();
    b.set_requires_grad(true)?;
    let angle = a.atan2(&b)?.sum()?;
    for create_graph in [false, true] {
        for (i, g) in angle
            .gradients(&[a.clone(), b.clone()], None, create_graph)?
            .iter()
            .enumerate()
        {
            assert_eq!(g.data(), fixture()[&format!("atan2.tiny_g{i}")[..]]);
        }
    }
    let subnormal = f64::from(f32::from_bits(1));
    let a = Tensor::new_with_dtype(vec![subnormal], vec![1], DType::F32)?;
    a.set_requires_grad(true)?;
    let b = a.detach().copy();
    b.set_requires_grad(true)?;
    let norm = a.hypot(&b)?;
    assert_eq!(norm.data(), fixture()["hypot.subnormal"]);
    for create_graph in [false, true] {
        for (i, g) in norm
            .gradients(&[a.clone(), b.clone()], None, create_graph)?
            .iter()
            .enumerate()
        {
            assert_eq!(g.data(), fixture()[&format!("hypot.subnormal_g{i}")[..]]);
        }
    }
    Ok(())
}
#[test]
fn half_integer_promotion_empty_and_zero_point_third_derivatives() -> Result<()> {
    for dtype in [DType::F16, DType::BF16] {
        let x = Tensor::new_with_dtype(vec![0.25, 0.5], vec![2], dtype)?;
        x.set_requires_grad(true)?;
        let out = x.atan()?.sinh()?.hypot(&x)?;
        assert_eq!(out.dtype(), dtype);
        assert!(
            out.sum()?.gradients(std::slice::from_ref(&x), None, true)?[0]
                .data()
                .iter()
                .all(|v| v.is_finite())
        );
    }
    let integer = Tensor::from_i64(vec![0, 1], vec![2])?;
    assert_eq!(integer.atan()?.dtype(), DType::F64);
    assert_eq!(integer.atan2(&integer)?.dtype(), DType::F64);
    assert!(integer.hypot(&integer).is_err());
    assert!(
        Tensor::from_bool(vec![true], vec![])?
            .atan2(&integer)
            .is_err()
    );
    let empty = Tensor::new(vec![], vec![0, 2])?;
    for (_, f) in functions() {
        assert_eq!(f(&empty)?.shape(), [0, 2]);
    }
    assert_eq!(
        empty
            .hypot(&Tensor::full(&[1, 2], 1., DType::F64)?)?
            .shape(),
        [0, 2]
    );
    let x = Tensor::parameter(vec![0.], vec![])?;
    let g = x
        .tan()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    let h = g.gradients(std::slice::from_ref(&x), None, true)?.remove(0);
    assert_eq!(h.gradients(&[x], None, false)?[0].item()?, 2.);
    Ok(())
}

#[test]
fn half_nonunit_seeds_and_tail_arithmetic_match_numeric_graph_and_native() -> Result<()> {
    for (name, value, seed) in [
        ("atan", 400., 65504.),
        ("asinh", 400., 65504.),
        ("acosh", 400., 65504.),
        ("exp2", -30., 65504.),
        ("sinh", 20., f64::from(f32::from_bits(0x33800000))),
        ("cosh", 20., f64::from(f32::from_bits(0x33800000))),
    ] {
        let x = Tensor::new_with_dtype(vec![value], vec![1], DType::F16)?;
        x.set_requires_grad(true)?;
        let function = functions().into_iter().find(|(n, _)| *n == name).unwrap().1;
        let y = function(&x)?;
        assert_eq!(y.data(), fixture()[&format!("{name}.half_tail")[..]]);
        let incoming = Tensor::full(&[1], seed, DType::F16)?;
        for create_graph in [false, true] {
            let grad = y
                .gradients(std::slice::from_ref(&x), Some(&incoming), create_graph)?
                .remove(0);
            assert_eq!(
                grad.data(),
                fixture()[&format!("{name}.half_tail_grad")[..]]
            );
        }
    }
    Ok(())
}
