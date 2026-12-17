use xiyiml::{
    DType, Result, Tensor,
    cpu::{self, LinearPrecision},
    nn::{Linear, Module},
    random::Rng,
};

#[test]
fn classifier_panels_match_ordered_f32_on_odd_rows_and_widths() -> Result<()> {
    let mut rng = Rng::new(182);
    let add = |v: f32, w: f32, s: f32| {
        if cfg!(target_feature = "fma") {
            v.mul_add(w, s)
        } else {
            s + v * w
        }
    };
    for (m, k, n) in [
        (31, 64, 8),
        (32, 65, 10),
        (32, 256, 128),
        (37, 256, 10),
        (53, 127, 17),
        (61, 128, 17),
        (128, 128, 10),
        (129, 129, 32),
        (111, 128, 128),
    ] {
        let layer = Linear::new(k, n, true, &mut rng)?;
        layer.to_dtype(DType::F32)?;
        let x = Tensor::from_f32_values(
            (0..m * k).map(|_| rng.uniform() as f32 - 0.5).collect(),
            vec![m, k],
        )?;
        x.set_requires_grad(true)?;
        let input = x.data();
        let w = layer.weight.data();
        let bias = layer.bias.as_ref().unwrap().data();
        let y = cpu::with_linear_precision(LinearPrecision::Float32, || layer.forward(&x))?;
        let values = y.data();
        let dy = (0..m * n).map(|_| rng.uniform() - 0.5).collect::<Vec<_>>();
        y.backward_with_grad(&dy)?;
        let dx = x.grad().unwrap();
        let dw = layer.weight.grad().unwrap();
        for i in 0..m {
            for j in 0..n {
                let dot = (0..k).fold(0., |s, t| {
                    add(input[i * k + t] as f32, w[j * k + t] as f32, s)
                });
                assert_eq!(values[i * n + j], f64::from(dot + bias[j] as f32));
            }
            for t in 0..k {
                let expected =
                    (0..n).fold(0., |s, j| add(dy[i * n + j] as f32, w[j * k + t] as f32, s));
                assert_eq!(dx[i * k + t], f64::from(expected));
            }
        }
        for j in 0..n {
            for t in 0..k {
                let expected = (0..m).fold(0., |s, i| {
                    add(dy[i * n + j] as f32, input[i * k + t] as f32, s)
                });
                assert_eq!(dw[j * k + t], f64::from(expected));
            }
        }
    }
    Ok(())
}
