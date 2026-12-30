use xiyiml::{Result, Tensor, cpu, nn::functional};

#[test]
fn dense_tensor_vjp_preserves_both_gradients_and_bias() -> Result<()> {
    let (m, k, n) = (211, 319, 265);
    let input = |rows, cols, s: usize| {
        let values = (0..rows * cols)
            .map(|i: usize| ((i * s % 127) as f32 - 63.) * 0.007)
            .collect();
        Tensor::from_f32_values(values, vec![rows, cols])
    };
    let seed = input(m, n, 23)?;
    let run = |threads, linear| -> Result<Vec<Vec<f64>>> {
        cpu::set_num_threads(threads)?;
        let x = input(m, k, 13)?;
        let w = if linear {
            input(n, k, 19)?
        } else {
            input(k, n, 19)?
        };
        let b = input(1, n, 3)?.reshape(&[n])?.detach();
        for t in [&x, &w, &b] {
            t.set_requires_grad(true)?;
        }
        let y = cpu::with_fast_f32(|| {
            if linear {
                functional::linear(&x, &w, Some(&b))
            } else {
                x.matmul(&w)
            }
        })?;
        let mut params = vec![x, w];
        if linear {
            params.push(b);
        }
        if threads == 1 {
            y.backward_with_grad(&seed.data())?;
            return Ok(params.iter().map(|p| p.grad().unwrap()).collect());
        }
        Ok(y.gradients(&params, Some(&seed), false)?
            .into_iter()
            .map(|v| v.data())
            .collect())
    };
    for linear in [true, false] {
        let expected = run(1, linear)?;
        let actual = run(4, linear)?;
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.len(), b.len());
            assert!(a.iter().eq(&b));
        }
    }
    Ok(())
}

#[test]
fn cached_gradients_follow_storage_changes_layout_and_new_inputs() -> Result<()> {
    let n = 256;
    let tensor = |offset: usize| {
        Tensor::from_f32_values(
            (0..n * n).map(|i| ((i / n + offset) % 8) as f32).collect(),
            vec![n, n],
        )
    };
    let x = tensor(1)?;
    let w = tensor(0)?;
    let seed = Tensor::full(&[n, n], 1., x.dtype())?;
    let check = |linear: bool, x: &Tensor, shift: usize, offset: usize| -> Result<()> {
        x.set_requires_grad(true)?;
        w.set_requires_grad(true)?;
        let grads = cpu::with_fast_f32(|| {
            let y = if linear {
                functional::linear(x, &w, None)?
            } else {
                x.matmul(&w)?
            };
            y.gradients(&[x.clone(), w.clone()], Some(&seed), false)
        })?;
        for (i, (&dx, dw)) in grads[0].data().iter().zip(grads[1].data()).enumerate() {
            let sum = (n * 7 / 2) as f64;
            assert_eq!(
                dx,
                if linear {
                    sum
                } else {
                    (n * ((i % n + shift) % 8)) as f64
                }
            );
            assert_eq!(dw, sum + (offset * n) as f64);
        }
        Ok(())
    };
    check(false, &x, 0, 0)?;
    check(true, &x, 0, 0)?;
    check(false, &x, 0, 0)?;
    w.detach().assign(&tensor(3)?.data())?;
    x.detach().assign(&vec![4.5; n * n])?;
    check(false, &x, 3, 1)?;
    check(false, &tensor(2)?, 3, 0)?;
    for shift in [3, 5] {
        w.detach().assign(&tensor(shift)?.data())?;
        x.zero_grad();
        cpu::with_fast_f32(|| x.matmul(&w)?.backward_with_grad(&seed.data()))?;
        for (i, dx) in x.grad().unwrap().into_iter().enumerate() {
            assert_eq!(dx, (n * ((i % n + shift) % 8)) as f64);
        }
    }
    Ok(())
}

#[test]
fn paired_products_keep_strides_and_tail_rows_in_both_layouts() -> Result<()> {
    let tensor = |m: usize, n: usize, mul: usize| {
        Tensor::from_f32_values(
            (0..m * n)
                .map(|i| ((i * mul % 61) as f32 - 30.) * 0.03)
                .collect(),
            vec![m, n],
        )
    };
    let (m, k, n) = (151, 277, 513);
    let x = tensor(m, k, 5)?;
    let dy = tensor(m, n, 7)?;
    x.set_requires_grad(true)?;
    for affine in [true, false] {
        let w = if affine {
            tensor(n, k, 11)?
        } else {
            tensor(k, n, 11)?
        };
        w.set_requires_grad(true)?;
        let run = |threads| -> Result<Vec<Tensor>> {
            cpu::set_num_threads(threads)?;
            cpu::with_fast_f32(|| {
                let y = if affine {
                    functional::linear(&x, &w, None)?
                } else {
                    x.matmul(&w)?
                };
                y.gradients(&[x.clone(), w.clone()], Some(&dy), false)
            })
        };
        let expected = run(1)?;
        for n in [2, 4] {
            let actual = run(n)?;
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.shape(), b.shape());
                assert!(a.data().iter().eq(&b.data()));
            }
        }
    }
    Ok(())
}

#[test]
fn varying_training_batches_replace_the_entire_cotangent() -> Result<()> {
    let (k, n) = (64, 257);
    let w = Tensor::from_f32_values(vec![0.; k * n], vec![n, k])?;
    w.set_requires_grad(true)?;
    for (m, scale) in [(321, 2.), (256, -3.), (299, 0.), (256, 1.)] {
        let x = Tensor::from_f32_values(vec![1.; m * k], vec![m, k])?;
        w.zero_grad();
        cpu::with_fast_f32(|| {
            functional::linear(&x, &w, None)?.backward_with_grad(&vec![scale; m * n])
        })?;
        let gradient = w.grad().unwrap();
        assert_eq!(gradient.len(), n * k);
        assert!(gradient.iter().all(|&v| v == scale * m as f64));
        assert!(x.grad().is_none());
    }
    Ok(())
}
