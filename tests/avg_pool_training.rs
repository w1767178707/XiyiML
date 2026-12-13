use xiyiml::{
    DType, Result, Tensor,
    nn::{AvgPool2d, Module},
};

#[test]
fn overlapping_padded_windows_and_strided_inputs_preserve_rounding_and_gradients() -> Result<()> {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let leaf = Tensor::new_with_dtype(
            (0..84).map(|i| ((19 * i % 47) as f64 - 21.) / 7.).collect(),
            [1, 2, 7, 6],
            dtype,
        )?;
        leaf.set_requires_grad(true)?;
        let x = leaf.transpose(2, 3)?;
        let values = x.data();
        for include in [false, true] {
            let pool = AvgPool2d::new([3, 2], [2, 1], [1, 1])?.count_include_pad(include);
            let y = pool.forward(&x)?;
            let mut output = Vec::new();
            let mut dx = vec![0.; 84];
            let g = Tensor::new_with_dtype(
                (0..48).map(|i| ((i * 11 % 9) as f64 - 4.) / 2.).collect(),
                [1, 2, 3, 8],
                dtype,
            )?;
            let seed = g.data();
            for plane in 0..2 {
                for row in 0..3 {
                    for col in 0..8 {
                        let mut selected = Vec::new();
                        for ky in 0..3 {
                            for kx in 0..2 {
                                let (iy, ix) =
                                    ((row * 2 + ky) as isize - 1, (col + kx) as isize - 1);
                                if (0..6).contains(&iy) && (0..7).contains(&ix) {
                                    selected.push((plane * 6 + iy as usize) * 7 + ix as usize);
                                }
                            }
                        }
                        let d = if include { 6. } else { selected.len() as f64 };
                        let upstream = seed[output.len()];
                        output.push(selected.iter().map(|&i| values[i]).sum::<f64>() / d);
                        for i in selected {
                            dx[i] += upstream * d.recip();
                        }
                    }
                }
            }
            assert_eq!(
                y.data(),
                Tensor::new_with_dtype(output, y.shape(), dtype)?.data()
            );
            let grad = y
                .gradients(std::slice::from_ref(&x), Some(&g), false)?
                .remove(0);
            assert_eq!(
                grad.data(),
                Tensor::new_with_dtype(dx, x.shape(), dtype)?.data()
            );
            assert_eq!(xiyiml::no_grad(|| pool.forward(&x))?.data(), y.data());
        }
    }
    Ok(())
}

#[test]
fn nonoverlapping_pairs_skip_odd_edges_in_both_directions() -> Result<()> {
    let pool = AvgPool2d::new([2; 2], [2; 2], [0; 2])?;
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype((0..30).map(f64::from).collect(), [2, 3, 5], dtype)?;
        x.set_requires_grad(true)?;
        let y = pool.forward(&x)?;
        assert_eq!(y.shape(), [2, 1, 2]);
        assert_eq!(y.data(), [3., 5., 18., 20.]);
        assert_eq!(xiyiml::no_grad(|| pool.forward(&x))?.data(), y.data());
        y.backward_with_grad(&[4., 8., 12., 16.])?;
        assert_eq!(
            x.grad().unwrap(),
            [
                1., 1., 2., 2., 0., 1., 1., 2., 2., 0., 0., 0., 0., 0., 0., 3., 3., 4., 4., 0., 3.,
                3., 4., 4., 0., 0., 0., 0., 0., 0.
            ]
        );
    }
    Ok(())
}

#[test]
fn empty_batch_and_windows_without_elements() -> Result<()> {
    let pool = AvgPool2d::new([2; 2], [2; 2], [1; 2])?;
    let empty = Tensor::full(&[0, 2, 3, 4], 0., DType::F32)?;
    empty.set_requires_grad(true)?;
    let out = pool.forward(&empty)?;
    assert_eq!(out.shape(), [0, 2, 2, 3]);
    out.sum()?.backward()?;
    assert_eq!(empty.grad().unwrap().len(), 0);
    assert!(pool.forward(&Tensor::zeros(&[1, 1, 0, 2])?).is_err());
    Ok(())
}
