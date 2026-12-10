use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn zero_edges_preserve_bias_bits_and_nonfinite_products_after_reload() -> Result<()> {
    let (m, k, n) = (64, 128, 64);
    let layer = Linear::new(k, n, true, &mut Rng::new(20))?;
    layer.to_dtype(DType::F32)?;
    let mut weights = vec![0.25; k * n];
    layer.weight.assign(&weights)?;
    layer.bias.as_ref().unwrap().assign(&vec![-0.; n])?;
    let mut data = vec![-0.; m * k];
    data[12 * k..52 * k].fill(0.5);
    let x = Tensor::new_with_dtype(data.clone(), [m, k], DType::F32)?;
    for invalid in [false, true] {
        if invalid {
            weights[0] = f64::INFINITY;
            layer.weight.detach().assign(&weights)?;
        }
        let y = layer.forward(&x)?;
        for (s, row) in y.data_f32_bits()?.chunks_exact(n).enumerate() {
            let active = (12..52).contains(&s);
            for (j, &bits) in row.iter().enumerate() {
                if invalid && j == 0 {
                    assert!(if active {
                        f32::from_bits(bits) == f32::INFINITY
                    } else {
                        f32::from_bits(bits).is_nan()
                    });
                } else {
                    assert_eq!(bits, if active { 16f32.to_bits() } else { 0 });
                }
            }
        }
    }
    weights[0] = 0.25;
    layer.weight.assign(&weights)?;
    let mut seed = vec![-0.; m * n];
    seed[15 * n..48 * n].fill(0.25);
    for (x_bad, g_bad) in [(false, false), (true, false), (false, true)] {
        let mut input = data.clone();
        let mut incoming = seed.clone();
        if x_bad {
            input[0] = f64::INFINITY;
        }
        if g_bad {
            incoming[0] = f64::INFINITY;
        }
        let x = Tensor::new_with_dtype(input, [m, k], DType::F32)?;
        layer.weight.zero_grad();
        layer.forward(&x)?.backward_with_grad(&incoming)?;
        for (i, grad) in layer.weight.grad().unwrap().into_iter().enumerate() {
            if (x_bad && i % k == 0) || (g_bad && i / k == 0) {
                assert!(grad.is_nan());
            } else {
                assert_eq!(grad, 33.0 * 0.5 * 0.25);
            }
        }
    }
    Ok(())
}
