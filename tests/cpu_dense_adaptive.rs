use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, functional as f},
};

#[test]
fn vector_linear_keeps_leading_shape_and_gradients() -> Result<()> {
    for dt in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype((1..=12).map(f64::from).collect(), [2, 3, 2], dt)?;
        let w = Tensor::new_with_dtype(vec![2., -1.], [2], dt)?;
        let bias = Tensor::full(&[], 0.5, dt)?;
        for t in [&x, &w, &bias] {
            t.set_requires_grad(true)?;
        }
        let y = f::linear(&x, &w, Some(&bias))?;
        assert_eq!(y.shape(), [2, 3]);
        assert_eq!(y.data(), [0.5, 2.5, 4.5, 6.5, 8.5, 10.5]);
        y.backward_with_grad(&[1.; 6])?;
        assert_eq!(x.grad().unwrap(), [2., -1.].repeat(6));
        assert_eq!(w.grad().unwrap(), [36., 42.]);
        assert_eq!(bias.grad().unwrap(), [6.]);
        let gx = f::linear(&x, &w, None)?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, true)?;
        let mixed = gx[0]
            .sum()?
            .gradients(std::slice::from_ref(&w), None, false)?;
        assert_eq!(mixed[0].data(), [6., 6.]);
        let input = Tensor::full(&[2], 4., dt)?;
        let scalar = f::linear(&input, &w, Some(&bias))?;
        assert_eq!(scalar.ndim(), 0);
        assert_eq!(scalar.item()?, 4.5);
        assert_eq!(f::linear(&x.reshape(&[6, 2])?, &w, None)?.shape(), [6]);
        assert_eq!(
            f::linear(&Tensor::full(&[1, 0, 2], 0., dt)?, &w, None)?.shape(),
            [1, 0]
        );
        let empty = Tensor::full(&[0], 0., dt)?;
        assert_eq!(f::linear(&empty, &empty, None)?.item()?, 0.);
    }
    Ok(())
}

#[test]
fn vector_linear_matches_pytorch_bias_layout_cases() -> Result<()> {
    // PyTorch 2.16 dispatches contiguous vector biases through addmm, which
    // requires matrix weights. A transposed input uses matmul and add instead.
    let w = Tensor::ones(&[2])?;
    let x = Tensor::ones(&[2, 3, 2])?;
    assert!(f::linear(&x.reshape(&[6, 2])?, &w, Some(&Tensor::ones(&[])?)).is_err());
    for s in [&[1][..], &[3], &[1, 3], &[2, 1], &[1, 2, 3]] {
        assert!(f::linear(&x, &w, Some(&Tensor::ones(s)?)).is_err());
    }
    for s in [&[1, 1][..], &[2, 3]] {
        assert_eq!(f::linear(&x, &w, Some(&Tensor::ones(s)?))?.data(), [3.; 6]);
    }
    let view = Tensor::ones(&[2, 2, 3])?.transpose(1, 2)?;
    assert_eq!(
        f::linear(&view, &w, Some(&Tensor::ones(&[3])?))?.data(),
        [3.; 6]
    );
    assert!(f::linear(&x, &Tensor::ones(&[3])?, None).is_err());
    Ok(())
}

#[test]
fn adaptive_indices_select_first_tie_last_nan_and_accumulate_overlaps() -> Result<()> {
    let x = Tensor::parameter(
        vec![1., 9., 9., 8., 0., 9., 5., 6., f64::NAN, f64::NAN],
        [1, 2, 5],
    )?;
    let (out, ids) = f::adaptive_max_pool1d_with_indices(&x, [3])?;
    assert_eq!(ids.dtype(), DType::I64);
    assert!(!ids.requires_grad());
    assert_eq!(out.shape(), ids.shape());
    assert_eq!(ids.data_i64()?, [1, 1, 3, 0, 3, 4]);
    assert_eq!(&out.data()[..4], &[9., 9., 8., 9.]);
    assert!(out.data()[4..].iter().all(|v| v.is_nan()));
    out.backward_with_grad(&[1., 2., 3., 4., 5., 6.])?;
    assert_eq!(x.grad().unwrap(), [0., 3., 0., 3., 0., 4., 0., 0., 5., 6.]);
    Ok(())
}

#[test]
fn adaptive_indices_are_per_plane_for_strided_and_unbatched_inputs() -> Result<()> {
    let x = Tensor::new_with_dtype(
        vec![1., 2., 3., 4., 5., 6., 6., 5., 4., 3., 2., 1.],
        [2, 1, 2, 3],
        DType::F32,
    )?
    .transpose(2, 3)?;
    let size = [None, Some(1)];
    let module = nn::AdaptiveMaxPool2d::with_axes(size)?;
    let (y, i) = module.forward_with_indices(&x)?;
    assert_eq!(y.shape(), [2, 1, 3, 1]);
    assert_eq!(y.data(), [4., 5., 6., 6., 5., 4.]);
    assert_eq!(i.data_i64()?, [1, 3, 5, 0, 2, 4]);
    assert_eq!(
        f::adaptive_max_pool2d_with_indices(&x, size)?
            .1
            .data_i64()?,
        i.data_i64()?
    );
    assert_eq!(module.forward(&x)?.data(), y.data());
    let x = Tensor::new((1..=8).map(f64::from).collect(), [1, 2, 2, 2])?;
    let (y, i) = nn::AdaptiveMaxPool3d::new([1, 1, 3])?.forward_with_indices(&x)?;
    assert_eq!(y.shape(), [1, 1, 1, 3]);
    assert_eq!(i.data_i64()?, [6, 7, 7]);
    assert_eq!(
        f::adaptive_max_pool3d_with_indices(&x, [1, 1, 3])?.0.data(),
        [7., 8., 8.]
    );
    Ok(())
}

#[test]
fn adaptive_indices_empty_batches_and_invalid_inputs() -> Result<()> {
    let pool = nn::AdaptiveMaxPool1d::new([2])?;
    for s in [&[0, 4][..], &[0, 2, 4]] {
        let (out, ids) = pool.forward_with_indices(&Tensor::zeros(s)?)?;
        assert_eq!(ids.shape(), out.shape());
        assert_eq!(ids.numel(), 0);
    }
    for s in [&[2, 0, 4][..], &[1, 2, 0], &[3]] {
        assert!(pool.forward_with_indices(&Tensor::zeros(s)?).is_err());
    }
    assert!(
        nn::AdaptiveAvgPool1d::new([2])?
            .forward_with_indices(&Tensor::ones(&[1, 3])?)
            .is_err()
    );
    Ok(())
}

#[test]
fn dense_odd_tiles_preserve_dot_order_and_all_adjoints() -> Result<()> {
    // Cross the worker-pool boundary and exercise incomplete row and column tiles.
    let (m, k, n) = (131, 255, 257);
    for dt in [DType::F32, DType::F64] {
        let make = |rows, cols, phase| -> Result<Tensor> {
            let t = Tensor::new_with_dtype(
                (0..rows * cols)
                    .map(|i| ((i * 17 + phase) % 41) as f64 / 27. - 0.7)
                    .collect(),
                [rows, cols],
                dt,
            )?;
            t.set_requires_grad(true)?;
            Ok(t)
        };
        let x = make(m, k, 1usize)?;
        let w = make(n, k, 2usize)?;
        let b = Tensor::full(&[n], 0.125, dt)?;
        b.set_requires_grad(true)?;
        let layer = nn::Linear::from_weights(w.clone(), Some(b.clone()))?;
        let y = layer.forward(&x)?;
        let raw = x.matmul(&w.transpose(0, 1)?)?;
        assert_eq!(y.data(), raw.add(&b)?.data());
        let seed = make(m, n, 4usize)?.data();
        y.backward_with_grad(&seed)?;
        let (dx, dw, db) = (x.grad().unwrap(), w.grad().unwrap(), b.grad().unwrap());
        let (xv, wv, out) = (x.data(), w.data(), y.data());
        let cast = |v: f64| {
            if dt == DType::F32 {
                f64::from(v as f32)
            } else {
                v
            }
        };
        for i in [0, m / 2, m - 1] {
            for j in [0, n / 2, n - 1] {
                let dot = (0..k).fold(0., |a, l| a + xv[i * k + l] * wv[j * k + l]);
                assert_eq!(out[i * n + j], cast(cast(dot) + 0.125));
                // Leaf gradient buffers preserve the ordered F64 sum even for F32 tensors.
                assert_eq!(db[j], (0..m).fold(0., |a, r| a + seed[r * n + j]));
                for l in [0, k / 2, k - 1] {
                    let gx = (0..n).fold(0., |a, c| a + seed[i * n + c] * wv[c * k + l]);
                    let gw = (0..m).fold(0., |a, r| a + seed[r * n + j] * xv[r * k + l]);
                    assert_eq!(dx[i * k + l], gx);
                    assert_eq!(dw[j * k + l], gw);
                }
            }
        }
        w.assign(&vec![0.; k * n])?;
        assert!(layer.forward(&x)?.data().iter().all(|&v| v == 0.125));
    }
    Ok(())
}

#[test]
fn parallel_mlp_matches_individual_layers_at_large_batch() -> Result<()> {
    for dt in [DType::F32, DType::F64] {
        let mut rng = xiyiml::random::Rng::new(42);
        let model = nn::Sequential::new()
            .add(nn::Linear::new(128, 256, true, &mut rng)?)
            .add(nn::Relu)
            .add(nn::Linear::new(256, 32, true, &mut rng)?);
        model.to_dtype(dt)?;
        let x = Tensor::full(&[256, 128], 0.25, dt)?;
        let fused = xiyiml::no_grad(|| model.forward(&x))?;
        let expected = model
            .get(2)
            .unwrap()
            .forward(&model.get(0).unwrap().forward(&x)?.relu()?)?;
        assert_eq!(fused.data(), expected.data());
    }
    Ok(())
}

#[test]
fn adaptive_max_preserves_ties_and_nan_indices_in_uniform_and_uneven_rows() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for (width, bins) in [(4, 2), (5, 2), (8, 3), (5, 7)] {
            let mut row = vec![-0.; width];
            row[1] = 0.;
            let mut pixels = row.repeat(4);
            let last = pixels.len() - 1;
            pixels[last - 1] = f64::NAN;
            pixels[last] = f64::NAN;
            let input = Tensor::new_with_dtype(pixels, [1, 1, 2, 2, width], dtype)?;
            input.set_requires_grad(true)?;
            let (out, indices) =
                nn::AdaptiveMaxPool3d::new([1, 1, bins])?.forward_with_indices(&input)?;
            let ids = indices.data_i64()?;
            assert_eq!(ids[0], 0);
            assert_eq!(out.data()[0].to_bits(), (-0.0f64).to_bits());
            assert_eq!(ids[bins - 1], last as i64);
            assert!(out.data()[bins - 1].is_nan());
            out.backward_with_grad(&vec![1.; bins])?;
            let mut expected = vec![0.; input.numel()];
            for i in ids {
                expected[i as usize] += 1.;
            }
            assert_eq!(input.grad().unwrap(), expected);
        }
    }
    Ok(())
}
