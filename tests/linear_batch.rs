use xiyiml::{
    DType, Result, Tensor, cpu, func,
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn simultaneous_batched_training_refreshes_packed_leaf_weights() -> Result<()> {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            cpu::set_num_threads(self.0).unwrap();
        }
    }
    let _restore = Restore(cpu::num_threads());
    cpu::set_num_threads(4)?;
    std::thread::scope(|scope| {
        let jobs: Vec<_> = [0.25, -0.5]
            .into_iter()
            .map(|start| {
                scope.spawn(move || -> Result<()> {
                    // Odd dimensions exercise incomplete output panels and worker partitions.
                    let (m, k, n) = (65, 193, 257);
                    let x = Tensor::full(&[m, k], 0.5, DType::F32)?;
                    let layer = Linear::new(k, n, false, &mut Rng::new(42))?;
                    layer.to_dtype(DType::F32)?;
                    for value in [start, 1.0] {
                        layer.weight.assign(&vec![value; k * n])?;
                        let y = layer.forward(&x)?;
                        assert!(y.data().iter().all(|&v| v == 0.5 * k as f64 * value));
                        layer.weight.zero_grad();
                        y.backward_with_grad(&vec![0.125; m * n])?;
                        assert!(
                            layer
                                .weight
                                .grad()
                                .unwrap()
                                .iter()
                                .all(|&v| v == 0.0625 * m as f64)
                        );
                    }
                    Ok(())
                })
            })
            .collect();
        for job in jobs {
            job.join().unwrap()?;
        }
        Ok(())
    })
}

#[test]
fn mostly_zero_linear_weight_gradient_preserves_nonfinite_products() -> Result<()> {
    let (m, k, n) = (40, 88, 82);
    let w = Tensor::full(&[n, k], 0.25, DType::F64)?;
    w.set_requires_grad(true)?;
    let seed: Vec<_> = (0..m * n)
        .map(|i| {
            if i % 19 == 0 {
                (i % 13) as f64 - 6.0
            } else {
                -0.0
            }
        })
        .collect();
    let mut values: Vec<_> = (0..m * k).map(|j| (j % 11) as f64 / 7.).collect();
    for nonfinite in [false, true] {
        if nonfinite {
            values[5] = f64::INFINITY;
        }
        let x = Tensor::new(values.clone(), [m, k])?;
        w.zero_grad();
        func::linear(&x, &w, None)?.backward_with_grad(&seed)?;
        let grad = w.grad().unwrap();
        for j in 0..n {
            for p in 0..k {
                let expected = (0..m).fold(0., |sum, r| sum + seed[r * n + j] * values[r * k + p]);
                let got = grad[j * k + p];
                assert!(got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan());
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_linear_preserves_dot_order_bias_rounding_and_cache_invalidation() -> Result<()> {
    let (m, k, n) = (35, 83, 101);
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..m * k)
                .map(|i| {
                    if i % 23 == 0 {
                        (i % 31) as f64 / 13.0 - 1.0
                    } else {
                        -0.0
                    }
                })
                .collect(),
            [m, k],
            dtype,
        )?;
        let layer = Linear::new(k, n, true, &mut Rng::new(123))?;
        layer.to_dtype(dtype)?;
        let values = x.data();
        let original = layer.weight.data();
        let bias = layer.bias.as_ref().unwrap().data();
        // Reuse the same leaf and packed allocation across both finite and
        // nonfinite versions. The final output channel uses the panel tail.
        for infinite in [false, true, false] {
            let mut w = original.clone();
            if infinite {
                w[(n - 1) * k + 1] = f64::INFINITY;
            }
            layer.weight.assign(&w)?;
            let y = layer.forward(&x)?.data();
            for (r, row) in values.chunks_exact(k).enumerate() {
                for (j, weights) in w.chunks_exact(k).enumerate() {
                    let dot = row.iter().zip(weights).fold(0., |sum, (a, b)| sum + a * b);
                    let expected = if dtype == DType::F32 {
                        f64::from(dot as f32 + bias[j] as f32)
                    } else {
                        dot + bias[j]
                    };
                    let got = y[r * n + j];
                    assert!(
                        got.to_bits() == expected.to_bits() || got.is_nan() && expected.is_nan()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn alternating_linear_upstream_accumulates_each_weight_in_batch_order() -> Result<()> {
    let (m, k, n) = (57, 79, 67);
    let seed = (0..m * n)
        .map(|i| {
            if (i / n + i % n) % 2 == 0 {
                -0.0
            } else {
                (i % 173) as f64 / 13.0 - 6.0
            }
        })
        .collect::<Vec<_>>();
    for dtype in [DType::F32, DType::F64] {
        let x = Tensor::new_with_dtype(
            (0..m * k).map(|i| (i % 83) as f64 / 19.0 - 2.0).collect(),
            [m, k],
            dtype,
        )?;
        let w = Tensor::full(&[n, k], 0.25, dtype)?;
        w.set_requires_grad(true)?;
        func::linear(&x, &w, None)?.backward_with_grad(&seed)?;
        let x = x.data();
        let dw = w.grad().unwrap();
        for j in 0..n {
            for p in 0..k {
                let expected = (0..m).fold(0., |s, r| s + seed[r * n + j] * x[r * k + p]);
                assert_eq!(dw[j * k + p].to_bits(), expected.to_bits());
            }
        }
    }
    Ok(())
}
