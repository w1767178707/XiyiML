use xiyiml::{DType, Result, Tensor};

fn values(shape: &[usize]) -> Result<Tensor> {
    Tensor::new_with_dtype(
        (0..shape.iter().product())
            .map(|i| ((i * 17 % 31) as f64 - 15.) / 16.)
            .collect(),
        shape.to_vec(),
        DType::F32,
    )
}

#[test]
fn shared_projection_keeps_strided_rows_and_one_sided_gradients() -> Result<()> {
    for (batches, m, k, n) in [(2, 3, 7, 5), (15, 17, 65, 73)] {
        for train_rhs in [true, false] {
            let x = values(&[batches, k, m])?.transpose(1, 2)?;
            let w = values(&[1, 1, n, k])?.transpose(2, 3)?;
            x.set_requires_grad(!train_rhs)?;
            w.set_requires_grad(train_rhs)?;
            let y = x.matmul(&w)?;
            assert_eq!(y.shape(), [1, batches, m, n]);
            let g = values(&y.shape())?;
            let (a, b, dy) = (x.data(), w.data(), g.data());
            let mut out = vec![0.; y.numel()];
            let mut da = vec![0.; a.len()];
            let mut db = vec![0.; b.len()];
            for i in 0..batches * m {
                for p in 0..k {
                    for j in 0..n {
                        out[i * n + j] += a[i * k + p] * b[p * n + j];
                        da[i * k + p] += dy[i * n + j] * b[p * n + j];
                        db[p * n + j] += dy[i * n + j] * a[i * k + p];
                    }
                }
            }
            assert_eq!(out, y.data());
            let (trained, frozen, expected) = if train_rhs {
                (&w, &x, db)
            } else {
                (&x, &w, da)
            };
            y.backward_with_grad(&dy)?;
            assert!(frozen.grad().is_none());
            assert_eq!(trained.grad().unwrap(), expected);
            for graph in [false, true] {
                let grad = y.gradients(std::slice::from_ref(trained), Some(&g), graph)?;
                assert_eq!(grad[0].shape(), trained.shape());
                assert_eq!(grad[0].data(), expected);
            }
        }
    }
    Ok(())
}

#[test]
fn frozen_operand_still_participates_in_version_checks() -> Result<()> {
    let x = values(&[4, 3, 5])?;
    let w = values(&[5, 2])?;
    x.set_requires_grad(true)?;
    let y = x.matmul(&w)?;
    w.assign(&[1.; 10])?;
    assert!(y.backward_with_grad(&[1.; 24]).is_err());
    assert!(x.grad().is_none());
    Ok(())
}
