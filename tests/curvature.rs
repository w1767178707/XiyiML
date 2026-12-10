use std::cell::Cell;
use xiyiml::{
    DType, Result, Tensor,
    func::{self, GradOptions, UnusedInput},
    no_grad,
};

fn check(name: &str, value: &Tensor) {
    let line = include_str!("fixtures/curvature_cpu.txt")
        .lines()
        .find_map(|s| s.strip_prefix(&format!("{name}=")))
        .unwrap();
    let expected: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
    assert_eq!(expected.len(), value.numel());
    let eps = if value.dtype() == DType::F64 {
        1e-12
    } else {
        1e-6
    };
    for (a, b) in value.data().into_iter().zip(expected) {
        assert!((a - b).abs() <= eps * (1. + b.abs()), "{name}: {a} vs {b}");
    }
}
fn objective(a: &[Tensor]) -> Result<Tensor> {
    a[0].mul(&a[1])?
        .sin()?
        .sum()?
        .add(&a[1].powf(3.)?.sum()?.scale(0.125)?)
}

#[test]
fn cross_blocks_directions_and_third_derivatives_match_torch() -> Result<()> {
    for (name, dtype) in [("f32", DType::F32), ("f64", DType::F64)] {
        let leaf = |data: &[f64], s: &[usize]| -> Result<Tensor> {
            let x = Tensor::new_with_dtype(data.to_vec(), s, dtype)?;
            x.set_requires_grad(true)?;
            Ok(x)
        };
        let x = leaf(&[-0.8, 0.7, 0.2, -0.4], &[2, 2])?.transpose(0, 1)?;
        let y = leaf(&[0.3, -0.9], &[2])?;
        let vx = leaf(&[0.2, 0.7, -0.4, 0.5], &[2, 2])?;
        let vy = leaf(&[-0.1, 0.8], &[2])?;
        let args = [x.clone(), y.clone()];
        let vectors = [vy.clone(), vx.clone()];
        let options = GradOptions {
            argnums: vec![1, 0],
            create_graph: true,
            ..Default::default()
        };
        for algorithm in ["hvp", "vhp"] {
            let (v, p) = no_grad(|| {
                if algorithm == "hvp" {
                    func::hvp(objective, &args, &vectors, &options)
                } else {
                    func::vhp(objective, &args, &vectors, &options)
                }
            })?;
            check(&format!("{name}.{algorithm}.value"), &v);
            for (i, t) in p.iter().rev().enumerate() {
                check(&format!("{name}.{algorithm}.{i}"), t);
            }
            let g = p[0].sum()?.add(&p[1].sum()?)?.gradients(
                &[x.clone(), y.clone(), vx.clone(), vy.clone()],
                None,
                false,
            )?;
            for (i, t) in g.iter().enumerate() {
                check(&format!("{name}.{algorithm}.outer{i}"), t);
            }
        }
        let diag = func::hessian_diagonal(objective, &args, &options)?;
        for (i, t) in diag.iter().rev().enumerate() {
            check(&format!("{name}.diag{i}"), t);
        }
    }
    Ok(())
}

#[test]
fn reusable_products_check_versions_handle_aliases_and_override_no_grad() -> Result<()> {
    let x = Tensor::parameter(vec![2., 3.], [2])?;
    let meta = Tensor::from_i64(vec![1], [1])?;
    let args = [x.clone(), x.clone(), meta];
    let calls = Cell::new(0);
    let opts = GradOptions {
        argnums: vec![1, 0],
        ..Default::default()
    };
    let (v, gs, map, aux) = no_grad(|| {
        func::linearize_gradient_with_aux(
            |a| {
                calls.set(calls.get() + 1);
                Ok((a[0].mul(&a[1])?.sum()?, a[2].data_i64()?))
            },
            &args,
            &opts,
        )
    })?;
    assert_eq!(v.item()?, 13.);
    assert!(!v.requires_grad() && !gs[0].requires_grad());
    assert_eq!(aux, [1]);
    assert_eq!(calls.get(), 1);
    let directions = [
        Tensor::new(vec![1., 4.], [2])?,
        Tensor::new(vec![6., 7.], [2])?,
    ];
    for p in [
        map.apply(&directions, false)?,
        map.apply_transpose(&directions, false)?,
    ] {
        assert_eq!(p[0].data(), directions[1].data());
        assert_eq!(p[1].data(), directions[0].data());
    }
    assert_eq!(calls.get(), 1);
    assert!(x.grad().is_none());
    v.assign(&[13.])?;
    assert!(map.apply(&directions, false).is_err());
    Ok(())
}

#[test]
fn unused_empty_constant_curvature_and_validation() -> Result<()> {
    let x = Tensor::zeros(&[0, 2])?;
    let y = Tensor::scalar(2.);
    let args = [x.clone(), y.clone()];
    let opts = GradOptions {
        argnums: vec![0, 1],
        ..Default::default()
    };
    for g in [
        func::hvp(|a| a[1].scale(3.), &args, &args, &opts)?.1,
        func::hessian_diagonal(|a| a[1].scale(3.), &args, &opts)?,
    ] {
        assert_eq!(g[0].shape(), [0, 2]);
        assert_eq!(g[1].item()?, 0.);
    }
    let strict = GradOptions {
        unused: UnusedInput::Error,
        ..opts.clone()
    };
    assert!(func::vhp(|a| a[1].square(), &args, &args, &strict).is_err());
    let calls = Cell::new(0);
    assert!(
        func::hvp(
            |a| {
                calls.set(1);
                a[1].square()
            },
            &args,
            &[y],
            &opts
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    assert!(func::hessian_diagonal(|_| Ok(x.clone()), &args, &opts).is_err());
    Ok(())
}
