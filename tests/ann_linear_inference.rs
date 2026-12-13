use xiyiml::{
    DType, Result, Tensor, cpu,
    nn::{Linear, Module, Relu, Sequential},
    no_grad,
    random::Rng,
};

fn bits(values: Vec<f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

#[test]
fn small_affine_batches_keep_input_order_and_round_before_bias() -> Result<()> {
    let k = 97;
    for dtype in [DType::F32, DType::F64] {
        for n in [64, 75] {
            let layer = Linear::new(k, n, true, &mut Rng::new(1729))?;
            layer.to_dtype(dtype)?;
            let w = layer.weight.data();
            let b = layer.bias.as_ref().unwrap().data();
            for m in 1..=11 {
                let x = Tensor::new_with_dtype(
                    (0..m * k).map(|i| (i % 53) as f64 / 43. - 0.6).collect(),
                    [k, m],
                    dtype,
                )?
                .transpose(0, 1)?;
                let mut expected = Vec::with_capacity(m * n);
                for row in x.data().chunks_exact(k) {
                    for (weights, &offset) in w.chunks_exact(k).zip(&b) {
                        let dot = row.iter().zip(weights).fold(0., |s, (a, w)| s + a * w);
                        expected.push(if dtype == DType::F32 {
                            f64::from(dot as f32 + offset as f32)
                        } else {
                            dot + offset
                        });
                    }
                }
                let actual = no_grad(|| layer.forward(&x))?;
                assert_eq!(bits(actual.data()), bits(expected), "{dtype:?} {m}x{k}x{n}");
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_f64_feed_forward_tracks_aliases_and_leading_axes() -> Result<()> {
    let (m, k, hidden, n) = (65, 97, 131, 75);
    let mut rng = Rng::new(652);
    let model = Sequential::new()
        .add(Linear::new(k, hidden, true, &mut rng)?)
        .add(Relu)
        .add(Linear::new(hidden, n, true, &mut rng)?);
    let x = Tensor::new(
        (0..m * k).map(|i| (i % 43) as f64 / 53. - 0.5).collect(),
        [5, k, 13],
    )?
    .transpose(1, 2)?;
    let eager = || {
        model
            .iter_named()
            .try_fold(x.clone(), |t, (_, layer)| layer.forward(&t))
    };
    let parameters = model.parameters();
    for param in &parameters {
        let data = param
            .data()
            .into_iter()
            .map(|x| x * -0.9)
            .collect::<Vec<_>>();
        param.detach().assign(&data)?;
        cpu::set_num_threads(1)?;
        let expected = no_grad(eager)?;
        for threads in [2, 3, 4] {
            cpu::set_num_threads(threads)?;
            let actual = no_grad(|| model.forward(&x))?;
            assert!(!actual.requires_grad());
            assert_eq!(actual.shape(), [5, 13, n]);
            assert_eq!(bits(actual.data()), bits(expected.data()));
        }
    }
    let seed = Tensor::ones(&[5, 13, n])?;
    let actual = model
        .forward(&x)?
        .gradients(&parameters, Some(&seed), false)?;
    let expected = eager()?.gradients(&parameters, Some(&seed), false)?;
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(bits(a.data()), bits(b.data()));
    }
    Ok(())
}
