use xiyiml::{DType, Result, Tensor};

#[test]
fn contiguous_offset_and_strided_fp32_use_the_same_wide_reduction_and_vjp() -> Result<()> {
    let x = Tensor::new_with_dtype(
        (0..180)
            .map(|i| [1e15, 1., -1e15, 0.1, -0.2, 0.3, -1e-12][i % 7])
            .collect(),
        vec![6, 5, 6],
        DType::F32,
    )?;
    let slice = x.narrow(0, 1, 4)?;
    for view in [slice.clone(), slice.transpose(0, 2)?] {
        let reference = Tensor::parameter(view.data(), view.shape())?;
        view.set_requires_grad(true)?;
        for axis in 0..3 {
            for mean in [true, false] {
                for keep in [true, false] {
                    let reduce = |t: &Tensor| {
                        if mean {
                            t.mean_axis(axis, keep)
                        } else {
                            t.sum_axis(axis, keep)
                        }
                    };
                    let a = reduce(&view)?;
                    let b = reduce(&reference)?;
                    assert_eq!(a.data(), b.to_dtype(DType::F32)?.data());
                    let seed =
                        Tensor::new((0..a.numel()).map(|i| i as f64 - 2.).collect(), a.shape())?;
                    let da = a.gradients(
                        std::slice::from_ref(&view),
                        Some(&seed.to_dtype(DType::F32)?),
                        false,
                    )?;
                    let db = b.gradients(std::slice::from_ref(&reference), Some(&seed), false)?;
                    assert_eq!(da[0].data(), db[0].to_dtype(DType::F32)?.data());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn empty_reduced_axes_and_large_finite_values() -> Result<()> {
    let x = Tensor::parameter(vec![], [2, 0, 3])?;
    for axis in 0..3 {
        let y = x.mean_axis(axis, false)?;
        assert!(y.data().iter().all(|v| v.is_nan()));
        if axis == 1 {
            assert_eq!(y.numel(), 6);
        }
        y.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), Vec::<f64>::new());
    }
    let x = Tensor::new(vec![f64::MAX, -f64::MAX, f64::MAX, -f64::MAX], [2, 2])?;
    assert_eq!(x.mean_axis(0, false)?.data(), [f64::MAX, -f64::MAX]);
    Ok(())
}
