use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor, amp, func};

fn fixture(dtype: DType) -> Result<BTreeMap<String, Tensor>> {
    let mut values = BTreeMap::new();
    let category = if dtype == DType::F64 {
        "/f64/"
    } else {
        "/f32/"
    };
    for line in include_str!("fixtures/contractions_cpu.txt")
        .lines()
        .filter(|l| l.contains(category))
    {
        let (key, rest) = line.split_once('|').unwrap();
        let (shape, data) = rest.split_once('|').unwrap();
        let shape = shape
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|x| x.parse().unwrap())
            .collect::<Vec<usize>>();
        let data = data.split(',').map(|x| x.parse().unwrap()).collect();
        values.insert(
            key.replace(category, "/"),
            Tensor::new_with_dtype(data, shape, dtype)?,
        );
    }
    Ok(values)
}

fn assert_close(actual: &Tensor, reference: &Tensor, name: &str) {
    assert_eq!(actual.shape(), reference.shape(), "{name} shape");
    assert_eq!(actual.dtype(), reference.dtype(), "{name} dtype");
    let eps = if actual.dtype() == DType::F64 {
        2e-14
    } else {
        6e-7
    };
    for (x, y) in actual.data().iter().zip(reference.data()) {
        assert!((x - y).abs() <= eps * (1. + y.abs()), "{name}: {x} vs {y}");
    }
}

fn evaluate(name: &str, args: &[Tensor]) -> Result<Tensor> {
    let (a, b) = (&args[0], &args[1]);
    let (beta, alpha) = (-0.375, 0.81);
    match name {
        "dot" => a.dot(b),
        "outer" => a.outer(b),
        "inner" => a.inner(b),
        "mv" => a.mv(b),
        "mm" => a.mm(b),
        "bmm" => a.bmm(b),
        "tensordot" => a.tensordot(b, &[-1, 0], &[0, -1]),
        "tensordot_dims" => a.tensordot_dims(b, 2),
        "addr" => a.addr(b, &args[2], beta, alpha),
        "addmm" => a.addmm(b, &args[2], beta, alpha),
        "addmv" => a.addmv(b, &args[2], beta, alpha),
        "addbmm" => a.addbmm(b, &args[2], beta, alpha),
        "baddbmm" => a.baddbmm(b, &args[2], beta, alpha),
        _ => unreachable!(),
    }
}

#[test]
fn strided_forward_vjp_and_mixed_hessian_products_match_pytorch() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let fixtures = fixture(dtype)?;
        for name in [
            "dot",
            "mv",
            "mm",
            "bmm",
            "outer",
            "inner",
            "tensordot",
            "tensordot_dims",
            "addr",
            "addmv",
            "addmm",
            "addbmm",
            "baddbmm",
        ] {
            let mut args = Vec::new();
            for i in 0..3 {
                if let Some(raw) = fixtures.get(&format!("{name}/x{i}")) {
                    let x = if raw.ndim() < 2 {
                        raw.clone()
                    } else {
                        raw.transpose_dim(-2, -1)?
                            .contiguous()
                            .transpose_dim(-2, -1)?
                            .detach()
                    };
                    x.set_requires_grad(true)?;
                    args.push(x);
                }
            }
            let y = evaluate(name, &args)?;
            assert_close(&y, &fixtures[&format!("{name}/y")], name);
            let seed = &fixtures[&format!("{name}/seed")];
            y.backward_with_grad(&seed.data())?;
            for (i, x) in args.iter().enumerate() {
                let g = Tensor::new_with_dtype(x.grad().unwrap(), x.shape(), dtype)?;
                assert_close(&g, &fixtures[&format!("{name}/g{i}")], name);
            }
            if matches!(name, "tensordot" | "addbmm") {
                let options = func::GradOptions {
                    argnums: (0..args.len()).collect(),
                    ..Default::default()
                };
                let vectors = args
                    .iter()
                    .map(Tensor::ones_like)
                    .collect::<Result<Vec<_>>>()?;
                let (_, hvp) = func::hvp(
                    |a| evaluate(name, a)?.mul(seed)?.sum(),
                    &args,
                    &vectors,
                    &options,
                )?;
                for (i, t) in hvp.iter().enumerate() {
                    assert_close(t, &fixtures[&format!("{name}/h{i}")], name);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn dtype_casts_zero_coefficients_and_large_integer_products() -> Result<()> {
    let v = Tensor::parameter(vec![1., 2.], [2])?;
    let m = Tensor::parameter(vec![3., 4., 5., 6.], [2, 2])?;
    let bias = Tensor::parameter(vec![f64::NAN, f64::INFINITY], [2])?;
    let y = bias.addmv(&m, &v, 0., 1.)?;
    assert_eq!(y.data(), vec![11., 17.]);
    y.sum()?.backward()?;
    assert_eq!(bias.grad().unwrap(), vec![0., 0.]);
    let a = Tensor::new(vec![f64::NAN], [1, 1])?;
    assert_eq!(Tensor::scalar(8.).addmm(&a, &a, 1., 0.)?.data(), vec![8.]);
    let n = (1i64 << 54) + 3;
    let i = Tensor::from_i64(vec![n, -n], [2])?;
    let j = Tensor::from_i64(vec![2, 1], [2])?;
    assert_eq!(i.dot(&j)?.data_i64()?, vec![n]);
    assert_eq!(
        i.addr(&j, &i, 3., -1.)?.data_i64()?,
        vec![n, -n, 2 * n, -2 * n]
    );
    assert!(i.addr(&j, &i, 0.5, 1.).is_err());
    let flags = Tensor::from_bool(vec![true, false], [2])?;
    assert_eq!(
        flags.addr(&flags, &flags, 1., 1.)?.data_bool()?,
        vec![true, false, true, false]
    );
    assert!(flags.dot(&flags).is_err());
    // The half-precision product would overflow if it were rounded before alpha is applied.
    let half = Tensor::full(&[1, 1], 300., DType::F16)?;
    let half_bias = Tensor::full(&[], 0., DType::F16)?;
    assert_eq!(half_bias.addmm(&half, &half, 0., 0.5)?.data(), vec![44992.]);
    let (m, v) = (m.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    amp::autocast(Default::default(), || {
        assert_eq!(m.mv(&v)?.dtype(), DType::F32);
        assert_eq!(v.dot(&v)?.dtype(), DType::F32);
        assert_eq!(m.mm(&m)?.dtype(), DType::BF16);
        assert_eq!(v.addmm(&m, &m, 0., 1.)?.dtype(), DType::BF16);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn dimensions_broadcast_scalars_and_empty_contractions() -> Result<()> {
    let a = Tensor::zeros(&[2, 1, 3])?;
    let b = Tensor::zeros(&[1, 3, 2])?;
    assert!(a.bmm(&b).is_err());
    assert!(a.addbmm(&a, &b, 1., 1.).is_err());
    assert!(a.mm(&b).is_err());
    assert!(a.dot(&b).is_err());
    assert!(a.outer(&b).is_err());
    assert!(a.inner(&b).is_err());
    assert!(a.tensordot(&b, &[0, 0], &[1, 2]).is_err());
    assert!(a.tensordot(&b, &[-4], &[1]).is_err());
    assert!(a.tensordot(&b, &[0], &[]).is_err());
    assert!(a.tensordot_dims(&b, usize::MAX).is_err());
    assert!(a.tensordot(&b, &[0], &[1]).is_err());
    let oversized = Tensor::new(vec![], [0, usize::MAX])?;
    assert!(
        oversized
            .tensordot(&Tensor::ones(&[1, 1])?, &[0, 1], &[0, 1])
            .is_err()
    );
    let scalar = Tensor::scalar(2.);
    let x = Tensor::parameter(vec![1., 3., 4.], [3])?;
    assert_eq!(scalar.tensordot_dims(&x, 0)?.data(), vec![2., 6., 8.]);
    assert_eq!(scalar.inner(&x.to_dtype(DType::F32)?)?.dtype(), DType::F32);
    let empty = Tensor::parameter(vec![], [2, 0])?;
    let z = empty.tensordot(&x.reshape(&[3, 1])?, &[-1], &[-1])?;
    assert_eq!(z.shape(), vec![2, 3]);
    assert_eq!(z.data(), vec![0.; 6]);
    z.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![0.; 3]);
    assert_eq!(empty.grad().unwrap(), Vec::<f64>::new());
    assert!(
        Tensor::zeros(&[1, 2, 3])?
            .addmm(&Tensor::zeros(&[2, 3])?, &Tensor::zeros(&[3, 3])?, 0., 1.)
            .is_err()
    );
    Ok(())
}
