use xiyiml::{
    DType, Result, Tensor,
    cpu::{LinearPrecision, with_linear_precision},
    nn::{Gru, Module, RecurrentConfig},
    no_grad,
    random::Rng,
};

fn bits(t: &Tensor) -> Vec<u64> {
    t.data().into_iter().map(f64::to_bits).collect()
}

fn verify(model: &Gru, x: &Tensor, h: &Tensor) -> Result<()> {
    let (fast, last) = no_grad(|| model.forward_with_state(x, Some(h)))?;
    let (output, state) = model.forward_with_state(x, Some(h))?;
    for (expected, actual) in [(output, fast), (state, last)] {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), expected.dtype());
        assert_eq!(bits(&actual), bits(&expected));
        assert!(!actual.requires_grad());
    }
    Ok(())
}

#[test]
fn gru_inference_preserves_state_and_every_frame_after_parameter_updates() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for (batch, width, bias) in [(1, 2, false), (8, 24, true), (17, 19, false)] {
            let mut config = RecurrentConfig::new(7, width);
            config.num_layers = 2;
            config.bidirectional = true;
            config.batch_first = false;
            let mut model = Gru::with_bias(config, bias, &mut Rng::new(94))?;
            model.to_dtype(dtype)?;
            model.eval();
            let input = |shape: [usize; 3]| {
                let v = (0..shape.iter().product::<usize>())
                    .map(|i| ((i * 11 % 119) as f64 - 60.) / 73.)
                    .collect();
                Tensor::new_with_dtype(v, shape, dtype)?.transpose(0, 1)
            };
            let x = input([batch, 7, 7])?;
            let h = input([batch, 4, width])?;
            verify(&model, &x, &h)?;
            for parameter in model.parameters() {
                parameter.assign(
                    &parameter
                        .data()
                        .iter()
                        .map(|x| -x * 0.75)
                        .collect::<Vec<_>>(),
                )?;
            }
            verify(&model, &x, &h)?;
        }
    }
    Ok(())
}

#[test]
fn gru_unbatched_streaming_and_explicit_f32_accumulation_agree() -> Result<()> {
    let model = Gru::new(RecurrentConfig::new(3, 5), &mut Rng::new(38))?;
    model.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        (0..81).map(|i| f64::from(i) / 35. - 1.).collect(),
        [27, 3],
        DType::F32,
    )?;
    let h = Tensor::full(&[1, 5], -0.75, DType::F32)?;
    for precision in [LinearPrecision::Float32, LinearPrecision::Float64] {
        with_linear_precision(precision, || -> Result<()> {
            verify(&model, &x, &h)?;
            let (a, h1) = no_grad(|| model.forward_with_state(&x.narrow(0, 0, 14)?, Some(&h)))?;
            let (b, h2) = no_grad(|| model.forward_with_state(&x.narrow(0, 14, 13)?, Some(&h1)))?;
            let (all, last) = no_grad(|| model.forward_with_state(&x, Some(&h)))?;
            assert_eq!(bits(&Tensor::concat(&[a, b], 0)?), bits(&all));
            assert_eq!(bits(&h2), bits(&last));
            Ok(())
        })?;
    }
    Ok(())
}
