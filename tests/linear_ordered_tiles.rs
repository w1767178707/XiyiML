use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    no_grad,
    random::Rng,
};

#[test]
fn single_sample_cached_and_trainable_dots_preserve_order_and_round_before_bias() -> Result<()> {
    let (k, n) = (68, 96);
    let model = Linear::new(k, n, true, &mut Rng::new(731))?;
    model.to_dtype(DType::F32)?;
    let mut input = vec![1f32; k];
    input[k - 2] = f32::from_bits(1);
    input[k - 1] = -0.;
    let mut w = vec![0f32; k * n];
    for (j, row) in w.chunks_exact_mut(k).enumerate() {
        // Even channels retain the unit until bias addition. Odd channels
        // lose it in the ordered F64 sum, but regrouping could recover it.
        row[0] = if j.is_multiple_of(2) { 1.0e15 } else { 1.0e25 };
        row[1] = 1.;
        row[2] = -row[0];
        row[3] = 2f32.powi(-24);
        row[k - 2] = j as f32;
        if j % 13 == 11 {
            row[k - 1] = f32::INFINITY;
        } else if j % 13 == 12 {
            row[k - 1] = f32::from_bits(0x7fc1_2345);
        }
    }
    let expected: Vec<_> = w
        .chunks_exact(k)
        .map(|row| {
            let dot = row
                .iter()
                .zip(&input)
                .fold(0f64, |s, (&b, &a)| s + f64::from(a) * f64::from(b));
            (dot as f32 - 1.).to_bits()
        })
        .collect();
    let x = Tensor::from_f32_bits(input.into_iter().map(f32::to_bits).collect(), [1, k])?;
    model
        .weight
        .assign(&w.iter().copied().map(f64::from).collect::<Vec<_>>())?;
    model.bias.as_ref().unwrap().assign(&vec![-1.; n])?;
    for output in [model.forward(&x)?, no_grad(|| model.forward(&x))?] {
        let actual = output.data_f32_bits()?;
        for (&actual, &expected) in actual.iter().zip(&expected) {
            if f32::from_bits(expected).is_nan() {
                assert!(f32::from_bits(actual).is_nan());
            } else {
                assert_eq!(actual, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn relu_weight_gradient_preserves_each_active_row_and_partial_group() -> Result<()> {
    let (batch, k, n) = (64, 129, 65);
    let model = Linear::new(k, n, false, &mut Rng::new(541))?;
    model.to_dtype(DType::F32)?;
    let input: Vec<_> = (0..batch * k)
        .map(|i| (((i * 253) % 503) as f32 - 251.) / 73.)
        .collect();
    let incoming: Vec<_> = (0..batch * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            if (r + c) % 4 < 2 || r == c % 4 {
                -0.
            } else {
                ((r * 23 + c) as f64 - 66.) / 57.
            }
        })
        .collect();
    let x = Tensor::from_f32_bits(input.iter().map(|v| v.to_bits()).collect(), [batch, k])?;
    model.forward(&x)?.backward_with_grad(&incoming)?;
    let grad = model.weight.grad().unwrap();
    for (j, row) in grad.chunks_exact(k).enumerate() {
        for (p, &actual) in row.iter().enumerate() {
            let expected = (0..batch).fold(0., |sum, r| {
                sum + incoming[r * n + j] * f64::from(input[r * k + p])
            });
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

#[test]
fn partial_panels_match_scalar_forward_and_both_adjoints() -> Result<()> {
    let (batch, inputs, outputs) = (41, 65, 103);
    for dtype in [DType::F32, DType::F64] {
        let layer = Linear::new(inputs, outputs, true, &mut Rng::new(83))?;
        layer.to_dtype(dtype)?;
        let x = Tensor::new_with_dtype(
            (0..batch * inputs)
                .map(|i| ((i * 23 % 151) as f64 - 75.) / 17.)
                .collect(),
            [batch, inputs],
            dtype,
        )?;
        x.set_requires_grad(true)?;
        let weights = layer.weight.data();
        let input = x.data();
        let bias = layer.bias.as_ref().unwrap().data();
        let incoming: Vec<_> = (0..batch * outputs)
            .map(|i| ((i * 31 % 167) as f64 - 83.) / 51.)
            .collect();
        let y = layer.forward(&x)?;
        y.backward_with_grad(&incoming)?;
        for (r, row) in y.data().chunks_exact(outputs).enumerate() {
            for (c, &actual) in row.iter().enumerate() {
                let dot = (0..inputs).fold(0., |s, k| {
                    s + input[r * inputs + k] * weights[c * inputs + k]
                });
                let expected = match dtype {
                    DType::F32 => f64::from(dot as f32 + bias[c] as f32),
                    _ => dot + bias[c],
                };
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        for (r, row) in x.grad().unwrap().chunks_exact(inputs).enumerate() {
            for (k, &actual) in row.iter().enumerate() {
                let expected = (0..outputs).fold(0., |s, c| {
                    s + incoming[r * outputs + c] * weights[c * inputs + k]
                });
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        for (c, row) in layer
            .weight
            .grad()
            .unwrap()
            .chunks_exact(inputs)
            .enumerate()
        {
            for (k, &actual) in row.iter().enumerate() {
                let expected = (0..batch).fold(0., |s, r| {
                    s + incoming[r * outputs + c] * input[r * inputs + k]
                });
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
    Ok(())
}
