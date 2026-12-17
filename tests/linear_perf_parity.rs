use xiyiml::{
    DType, Result, Tensor,
    cpu::{self, LinearPrecision::Float32, with_linear_precision},
    func::linear,
};

fn values(count: usize, phase: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 37 + phase) % 173) as f32 / 59. - 1.)
        .collect()
}

fn parameter(values: &[f32], shape: &[usize]) -> Result<Tensor> {
    let tensor = Tensor::new_with_dtype(
        values.iter().copied().map(f64::from).collect(),
        shape.to_vec(),
        DType::F32,
    )?;
    tensor.set_requires_grad(true)?;
    Ok(tensor)
}

fn accumulate(sum: f32, left: f32, right: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        left.mul_add(right, sum)
    } else {
        sum + left * right
    }
}

fn assert_same(actual: &[f64], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            value.to_bits(),
            f64::from(reference).to_bits(),
            "at index {i}"
        );
    }
}

#[test]
fn f32_dense_partial_row_tiles_match_ordered_scalar_contractions() -> Result<()> {
    for (m, k, n) in [(67, 80, 64), (65, 96, 83), (70, 79, 80)] {
        let (x, w, b, g) = (
            values(m * k, 1),
            values(n * k, 3),
            values(n, 7),
            values(m * n, 17),
        );
        let mut y = vec![0.; m * n];
        let mut dx = vec![0.; m * k];
        let mut dw = vec![0.; n * k];
        let mut db = vec![0.; n];
        for i in 0..m {
            for j in 0..n {
                let up = g[i * n + j];
                for p in 0..k {
                    let a = x[i * k + p];
                    let v = w[j * k + p];
                    y[i * n + j] = accumulate(y[i * n + j], a, v);
                    dx[i * k + p] = accumulate(dx[i * k + p], up, v);
                    dw[j * k + p] = accumulate(dw[j * k + p], up, a);
                }
                y[i * n + j] += b[j];
                db[j] += up;
            }
        }
        let x = parameter(&x, &[m, k])?;
        let w = parameter(&w, &[n, k])?;
        let b = parameter(&b, &[n])?;
        let g = parameter(&g, &[m, n])?;
        let output = with_linear_precision(Float32, || linear(&x, &w, Some(&b)))?;
        assert_same(&output.data(), &y);
        for graph in [false, true] {
            let grads = output.gradients(&[x.clone(), w.clone(), b.clone()], Some(&g), graph)?;
            for (actual, expected) in grads.iter().zip([&dx, &dw, &db]) {
                assert_same(&actual.data(), expected);
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_densely_packed_vjp_matches_serial_on_offset_views() -> Result<()> {
    let (m, k, n) = (259, 192, 208);
    let x = parameter(&values((m + 1) * k, 2), &[m + 1, k])?.narrow(0, 1, m)?;
    let w = parameter(&values((n + 1) * k, 4), &[n + 1, k])?.narrow(0, 1, n)?;
    let g = parameter(&values(m * n, 5), &[m, n])?;
    let run = |threads| -> Result<_> {
        cpu::set_num_threads(threads)?;
        let y = with_linear_precision(Float32, || linear(&x, &w, None))?;
        let grads = y.gradients(&[x.clone(), w.clone()], Some(&g), false)?;
        Ok((y.data(), grads[0].data(), grads[1].data()))
    };
    let original = cpu::num_threads();
    let serial = run(1)?;
    let parallel = run(4)?;
    cpu::set_num_threads(original.min(256))?;
    assert_eq!(serial, parallel);
    Ok(())
}
