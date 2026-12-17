use xiyiml::{
    DType, Result, Tensor,
    cpu::{LinearPrecision, with_linear_precision},
    nn::{Linear, Module},
    random::Rng,
};

fn data(len: usize, offset: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((17 * i + offset) % 89) as f32 / 41. - 1.)
        .collect()
}

#[test]
fn cached_narrow_and_partial_panels_survive_weight_updates() -> Result<()> {
    let mut rng = Rng::new(6);
    for (m, k, n) in [
        (1, 33, 3),
        (3, 27, 4),
        (8, 41, 17),
        (23, 32, 10),
        (24, 32, 32),
        (25, 33, 17),
        (47, 63, 31),
        (256, 32, 10),
        (96, 64, 64),
        (97, 128, 256),
        (128, 256, 128),
        (31, 67, 10),
        (45, 75, 31),
        (131, 133, 63),
    ] {
        let layer = Linear::new(k, n, true, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let x = Tensor::from_f32_values(data(k * m, 37), vec![k, m])?.transpose(0, 1)?;
        let raw = x.data();
        let bias = layer.bias.as_ref().unwrap().data();
        for phase in [12, 15, 77] {
            let w = data(k * n, phase);
            layer
                .weight
                .assign(&w.iter().copied().map(f64::from).collect::<Vec<_>>())?;
            let y = with_linear_precision(LinearPrecision::Float32, || layer.forward(&x))?.data();
            for (i, &v) in y.iter().enumerate() {
                let row = i / n;
                let j = i % n;
                let mut dot = 0.0f32;
                for p in 0..k {
                    let a = raw[row * k + p] as f32;
                    let b = w[j * k + p];
                    dot = if cfg!(target_feature = "fma") {
                        a.mul_add(b, dot)
                    } else {
                        dot + a * b
                    };
                }
                assert_eq!((v as f32).to_bits(), (dot + bias[j] as f32).to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn padded_lanes_do_not_leak_nonfinite_values() -> Result<()> {
    let mut rng = Rng::new(9);
    let layer = Linear::new(64, 10, false, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[1.; 640])?;
    let mut x = vec![1.; 64 * 25];
    x[0] = f32::INFINITY;
    let x = Tensor::from_f32_values(x, vec![25, 64])?;
    let y = with_linear_precision(LinearPrecision::Float32, || layer.forward(&x))?.data();
    assert_eq!(&y[..10], &[f64::INFINITY; 10]);
    assert!(y[10..].iter().all(|&v| v == 64.));
    Ok(())
}

#[test]
fn backward_panels_refill_when_width_and_reduction_change() -> Result<()> {
    let mut rng = Rng::new(41);
    for (m, k, n, a, b) in [
        (25, 32, 32, 2., -3.),
        (32, 31, 29, -1., 4.),
        (127, 81, 67, 2., -3.),
        (47, 95, 79, -1., 4.),
        (150, 63, 51, 0., 1.),
        (127, 81, 67, 3., 2.),
    ] {
        let layer = Linear::new(k, n, false, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        layer.weight.assign(&vec![b; k * n])?;
        let x = Tensor::full(&[m, k], a, DType::F32)?;
        x.set_requires_grad(true)?;
        let output = with_linear_precision(LinearPrecision::Float32, || layer.forward(&x))?;
        output.backward_with_grad(&vec![1.; m * n])?;
        assert_eq!(x.grad().unwrap(), vec![n as f64 * b; m * k]);
        assert_eq!(layer.weight.grad().unwrap(), vec![m as f64 * a; n * k]);
    }
    Ok(())
}
