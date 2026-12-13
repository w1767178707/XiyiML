use xiyiml::{DType, Result, Tensor, no_grad};

#[test]
fn dense_and_broadcast_backward_match_logical_indexing() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..60).map(|i| (i % 17) as f64 / 8. - 1.).collect(),
            [4, 3, 5],
            dtype,
        )?
        .transpose(0, 1)?;
        x.set_requires_grad(true)?;
        for (shape, idx) in [
            (vec![3, 4, 5], 0),
            (vec![1, 1, 5], 1),
            (vec![], 2),
            (vec![3, 4, 1], 3),
            (vec![3, 1, 5], 4),
            (vec![1, 4, 1], 5),
        ] {
            let len = shape.iter().product();
            let rhs = Tensor::new_with_dtype(
                (0..len).map(|i| 1. + i as f64 / 8.).collect(),
                shape,
                dtype,
            )?;
            rhs.set_requires_grad(true)?;
            let xs = x.data();
            let ys = rhs.data();
            let seed = (0..60)
                .map(|i| (i % 11) as f64 / 16. - 0.375)
                .collect::<Vec<_>>();
            for kind in 0..4 {
                x.zero_grad();
                rhs.zero_grad();
                let apply = || match kind {
                    0 => x.add(&rhs),
                    1 => x.sub(&rhs),
                    2 => x.mul(&rhs),
                    _ => x.div(&rhs),
                };
                let out = apply()?;
                assert_eq!(out.data(), no_grad(apply)?.data());
                let mut db = vec![0.; len];
                let mut da = vec![];
                for (i, value) in out.data().iter().enumerate() {
                    let j = match idx {
                        0 => i,
                        1 => i % 5,
                        2 => 0,
                        3 => i / 5,
                        4 => i / 20 * 5 + i % 5,
                        _ => i / 5 % 4,
                    };
                    let (a, b) = (xs[i], ys[j]);
                    let (expected, dx, dy) = match kind {
                        0 => (a + b, 1., 1.),
                        1 => (a - b, 1., -1.),
                        2 => (a * b, b, a),
                        _ => (a / b, 1. / b, -a / (b * b)),
                    };
                    assert_eq!(
                        *value,
                        if dtype == DType::F32 {
                            expected as f32 as f64
                        } else {
                            expected
                        }
                    );
                    da.push(seed[i] * dx);
                    db[j] += seed[i] * dy;
                }
                out.backward_with_grad(&seed)?;
                assert_eq!(x.grad().unwrap(), da);
                assert_eq!(rhs.grad().unwrap(), db);
            }
        }
    }
    Ok(())
}

#[test]
fn repeated_parent_versions_and_higher_derivatives() -> Result<()> {
    let x = Tensor::parameter(vec![1.; 128], [8, 16])?;
    let out = x.mul(&x)?.sum()?;
    let dx = out
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    let h = dx
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    assert_eq!(h.data(), vec![2.; 128]);
    x.assign(&[0.; 128])?;
    assert!(out.backward().is_err());
    Ok(())
}
