use xiyiml::{DType, Result, Tensor, no_grad};

type Binary = fn(&Tensor, &Tensor) -> Result<Tensor>;
const OPS: [Binary; 4] = [
    Tensor::logaddexp,
    Tensor::logaddexp2,
    Tensor::hypot,
    Tensor::atan2,
];

#[test]
fn strided_pairs_match_contiguous_values_gradients_and_second_derivatives() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let a = Tensor::new_with_dtype(vec![-1.3, 4.7, -0.3, 0.62, 0.23, -0.31], [3, 2], dtype)?
            .transpose_dim(0, 1)?;
        let b = Tensor::new_with_dtype(vec![1.12, -0.42, 0.7, 3.45, 0.23, -0.19], [3, 2], dtype)?
            .transpose_dim(0, 1)?;
        for op in OPS {
            let run = |x: Tensor, y: Tensor| -> Result<_> {
                for t in [&x, &y] {
                    t.set_requires_grad(true)?;
                }
                let out = op(&x, &y)?;
                let detached = no_grad(|| op(&x, &y))?;
                assert!(!detached.requires_grad());
                assert_eq!(out.data(), detached.data());
                out.backward_with_grad(&[1. / 3., -7., 0., 1.9, -0.23, 9. / 11.])?;
                let mut values = vec![out.data(), x.grad().unwrap(), y.grad().unwrap()];
                let inputs = [x, y];
                let first = out.sum()?.gradients(&inputs, None, true)?;
                let second = first[0].sum()?.gradients(&inputs, None, false)?;
                values.extend(first.iter().chain(&second).map(Tensor::data));
                Ok(values)
            };
            assert_eq!(run(a.detach(), b.detach())?, run(a.copy(), b.copy())?);
        }
    }
    Ok(())
}

#[test]
fn broadcast_rows_and_alias_version_checks_use_the_original_parents() -> Result<()> {
    for op in OPS {
        let a = Tensor::new(vec![1., -2., 0.7, 0.33], [2, 1, 2])?;
        let b = Tensor::new(vec![3., 2., 4., -0.31, -0.7, 2.41], [1, 3, 2])?;
        a.set_requires_grad(true)?;
        b.set_requires_grad(true)?;
        let out = op(&a, &b)?;
        let seed = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
        out.backward_with_grad(&seed)?;
        let x = Tensor::new(
            vec![1., -2., 1., -2., 1., -2., 0.7, 0.33, 0.7, 0.33, 0.7, 0.33],
            [2, 3, 2],
        )?;
        let y = Tensor::new(b.data().repeat(2), [2, 3, 2])?;
        x.set_requires_grad(true)?;
        y.set_requires_grad(true)?;
        let full = op(&x, &y)?;
        assert_eq!(out.data(), full.data());
        full.backward_with_grad(&seed)?;
        let dx = x.grad().unwrap();
        let dy = y.grad().unwrap();
        let mut da = [0.; 4];
        let mut db = [0.; 6];
        for i in 0..12 {
            da[i / 6 * 2 + i % 2] += dx[i];
            db[i % 6] += dy[i];
        }
        assert_eq!(a.grad().unwrap(), da);
        assert_eq!(b.grad().unwrap(), db);
        let aliased = op(&x, &x)?;
        x.detach().assign_tensor(&y)?;
        assert!(aliased.sum()?.backward().is_err());
    }
    Ok(())
}
