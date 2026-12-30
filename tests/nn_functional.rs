use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    autograd::CheckpointModule,
    nn::{AlphaDropout, FeatureAlphaDropout, Module, Sequential, functional as f},
    no_grad,
    random::Rng,
};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/nn_functional_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('=').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "at {i}: {a} != {b}");
    }
}
fn parameter(values: &[f64], shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(values.to_vec(), shape.to_vec())
}
fn objective(output: &Tensor) -> Result<Tensor> {
    let weights = Tensor::new_with_dtype(
        (0..output.numel())
            .map(|i| (i + 1) as f64 * 0.17 + 0.3)
            .collect(),
        output.shape(),
        output.dtype(),
    )?;
    output.square()?.mul(&weights)?.sum()
}
fn verify(name: &str, output: &Tensor, inputs: &[Tensor], hvp: bool) -> Result<()> {
    let oracle = fixtures();
    close(
        &output.data(),
        &oracle[format!("{name}.output").as_str()],
        2e-11,
    );
    let loss = objective(output)?;
    let gradients = loss.gradients_with_zeros(inputs, None, hvp)?;
    for (i, gradient) in gradients.iter().enumerate() {
        close(
            &gradient.data(),
            &oracle[format!("{name}.grad.{i}").as_str()],
            2e-10,
        );
    }
    if hvp {
        let mut weighted = Tensor::new(vec![0.], vec![])?;
        for (x, g) in inputs.iter().zip(gradients) {
            let n = x.numel();
            let direction = Tensor::new(
                (0..n)
                    .map(|i| {
                        if n <= 1 {
                            0.2
                        } else {
                            0.2 + 0.5 * i as f64 / (n - 1) as f64
                        }
                    })
                    .collect(),
                x.shape(),
            )?;
            weighted = weighted.add(&g.mul(&direction)?.sum()?)?;
        }
        let second = weighted.gradients_with_zeros(inputs, None, false)?;
        for (i, gradient) in second.iter().enumerate() {
            close(
                &gradient.data(),
                &oracle[format!("{name}.hvp.{i}").as_str()],
                3e-9,
            );
        }
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}
const XV: [f64; 6] = [0.2, -0.8, 1.3, 1.5, 0.4, -0.7];
const ORDERS: [f64; 9] = [
    0.,
    0.5,
    1.,
    2.,
    3.,
    -1.,
    -2.,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

#[test]
fn normalize_orders_epsilon_and_hvp_match_pytorch() -> Result<()> {
    for (i, p) in ORDERS.iter().enumerate() {
        let x = parameter(&XV, &[2, 3])?;
        verify(
            &format!("normalize.{i}"),
            &f::normalize(&x, *p, -1, 0.05)?,
            &[x],
            false,
        )?;
    }
    let x = parameter(&[0.01, -0.02, 0.015, 0., 0., 0.], &[2, 3])?;
    verify(
        "normalize_clamp",
        &f::normalize(&x, 2., -1, 0.1)?,
        &[x],
        false,
    )?;
    let x = parameter(&XV, &[2, 3])?;
    verify(
        "normalize_hvp",
        &f::normalize(&x, 2., -1, 0.05)?,
        &[x],
        true,
    )?;
    Ok(())
}
#[test]
fn cosine_rank_broadcasting_and_clamped_norm_gradients_match_pytorch() -> Result<()> {
    for (name, values) in [
        ("cosine", XV),
        ("cosine_small", [0.01, -0.02, 0.015, 0.003, 0.001, -0.002]),
    ] {
        let x = parameter(&values, &[2, 1, 3])?;
        let y = parameter(
            &[
                0.03, -0.01, 0.007, -0.004, 0.002, 0.001, 0.3, 0.1, -0.2, 0.8, -0.4, 0.1,
            ],
            &[1, 4, 3],
        )?;
        verify(
            name,
            &f::cosine_similarity(&x, &y, -1, 0.1)?,
            &[x, y],
            false,
        )?;
    }
    let x = parameter(&XV, &[2, 1, 3])?;
    let y = parameter(&[0.03, -0.01, 0.007], &[3])?;
    verify(
        "cosine_rank",
        &f::cosine_similarity(&x, &y, -1, 0.1)?,
        &[x, y],
        false,
    )?;
    Ok(())
}
#[test]
fn pairwise_cdist_and_pdist_values_gradients_and_mixed_hvps_match_pytorch() -> Result<()> {
    for (i, p) in ORDERS.iter().enumerate() {
        let x = parameter(&XV, &[2, 1, 3])?;
        let y = parameter(&[-0.4, 0.7, 0.1, 0.6, -0.2, 0.9], &[1, 2, 3])?;
        verify(
            &format!("pairwise.{i}"),
            &f::pairwise_distance(&x, &y, *p, 0.03, true)?,
            &[x, y],
            false,
        )?;
    }
    for (i, p) in [0., 0.5, 1., 2., 3., f64::INFINITY].iter().enumerate() {
        let x = parameter(&[0.1, -0.3, 0.8, 0.6, 1.1, -0.9], &[2, 1, 3])?;
        let y = parameter(
            &[
                -0.5, 0.2, 1.3, 0.9, -0.7, 0.4, 1.2, 0.5, -0.1, -0.4, 0.8, 0.7,
            ],
            &[1, 4, 3],
        )?;
        let output = f::cdist(&x, &y, *p)?;
        verify(
            &format!("cdist.{i}"),
            &output,
            &[x.clone(), y.clone()],
            false,
        )?;
        if *p == 2. || *p == 3. {
            verify(&format!("cdist_hvp.{i}"), &output, &[x, y], true)?;
        }
        let x = parameter(
            &[
                0.1, -0.3, 0.8, 0.6, 1.1, -0.9, -0.5, 0.2, 1.3, 0.9, -0.7, 0.4,
            ],
            &[4, 3],
        )?;
        let output = f::pdist(&x, *p)?;
        verify(
            &format!("pdist.{i}"),
            &output,
            std::slice::from_ref(&x),
            false,
        )?;
        if *p == 2. || *p == 3. {
            verify(&format!("pdist_hvp.{i}"), &output, &[x], true)?;
        }
    }
    Ok(())
}
#[test]
fn functional_activations_are_differentiable_to_second_order() -> Result<()> {
    for name in ["softsign", "tanhshrink", "softmin"] {
        let x = parameter(&XV, &[2, 3])?;
        let output = match name {
            "softsign" => f::softsign(&x)?,
            "tanhshrink" => f::tanhshrink(&x)?,
            _ => f::softmin(&x, -1)?,
        };
        verify(name, &output, &[x], true)?;
    }
    Ok(())
}
#[test]
fn functional_zero_empty_f32_and_invalid_contracts() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![0.; 6], vec![2, 3], DType::F32)?;
    x.set_requires_grad(true)?;
    for (i, output) in [
        f::normalize(&x, 2., -1, 0.1)?,
        f::cosine_similarity(&x, &x, -1, 0.1)?,
        f::cdist(&x, &x, 2.)?,
        f::pdist(&x, 2.)?,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(output.dtype(), DType::F32);
        assert!(output.data().iter().all(|v| *v == 0.));
        assert!(
            output
                .sum()?
                .gradients_with_zeros(std::slice::from_ref(&x), None, false)?[0]
                .data()
                .iter()
                .all(|v| *v == if i == 0 { 10. } else { 0. })
        );
    }
    let x = parameter(&[], &[2, 0])?;
    let y = parameter(&[], &[3, 0])?;
    for p in [0., 0.5, 1., 2., f64::INFINITY] {
        let output = f::cdist(&x, &y, p)?;
        assert_eq!(output.shape(), vec![2, 3]);
        assert_eq!(output.data(), vec![0.; 6]);
        let gradients = output
            .sum()?
            .gradients(&[x.clone(), y.clone()], None, false)?;
        assert_eq!(gradients[0].shape(), vec![2, 0]);
        assert_eq!(gradients[1].shape(), vec![3, 0]);
        assert_eq!(f::pdist(&x, p)?.data(), vec![0.]);
    }
    let x = parameter(&[], &[0, 3])?;
    assert_eq!(f::normalize(&x, 2., -1, 0.1)?.shape(), vec![0, 3]);
    assert_eq!(f::pdist(&x, 2.)?.shape(), vec![0]);
    assert_eq!(
        f::cdist(&x, &parameter(&[1., 2., 3.], &[1, 3])?, 2.)?.shape(),
        vec![0, 1]
    );
    assert!(f::normalize(&x, 2., -1, 0.).is_err());
    assert!(f::cosine_similarity(&x, &x, -1, f64::NAN).is_err());
    assert!(f::cdist(&x, &x, -1.).is_err());
    assert!(f::pdist(&Tensor::zeros(&[2, 3, 1])?, 2.).is_err());
    assert!(f::pairwise_distance(&x, &x, 2., f64::INFINITY, false).is_err());
    Ok(())
}

#[test]
fn gumbel_softmax_replays_rng_hard_samples_and_exact_straight_through_vjp() -> Result<()> {
    for dtype in [DType::F64, DType::F32] {
        let x = Tensor::new_with_dtype(XV.to_vec(), vec![2, 3], dtype)?;
        x.set_requires_grad(true)?;
        let mut soft_rng = Rng::new(73);
        let before = soft_rng.state_dict();
        let soft = f::gumbel_softmax(&x, 0.7, false, -1, &mut soft_rng)?;
        let mut hard_rng = Rng::new(0);
        hard_rng.load_state_dict(&before)?;
        let hard = f::gumbel_softmax(&x, 0.7, true, -1, &mut hard_rng)?;
        assert_eq!(soft.dtype(), dtype);
        assert_eq!(hard.dtype(), dtype);
        assert_eq!(soft_rng.state_dict(), hard_rng.state_dict());
        assert_eq!(hard.argmax(1)?, soft.argmax(1)?);
        assert_eq!(hard.sum_dim(-1, false)?.data(), vec![1., 1.]);
        assert!(hard.data().iter().all(|v| *v == 0. || *v == 1.));
        let seed = Tensor::new_with_dtype(vec![1., 2., 3., -1., 0.5, 0.2], vec![2, 3], dtype)?;
        let a = soft
            .gradients(std::slice::from_ref(&x), Some(&seed), true)?
            .remove(0);
        let b = hard
            .gradients(std::slice::from_ref(&x), Some(&seed), true)?
            .remove(0);
        close(
            &a.data(),
            &b.data(),
            if dtype == DType::F64 { 1e-12 } else { 1e-6 },
        );
        let expected = soft
            .data()
            .as_chunks::<3>()
            .0
            .iter()
            .zip(seed.data().as_chunks::<3>().0)
            .flat_map(|(v, g)| {
                let dot = v.iter().zip(g).map(|(v, g)| v * g).sum::<f64>();
                v.iter().zip(g).map(move |(v, g)| v * (g - dot) / 0.7)
            })
            .collect::<Vec<_>>();
        close(
            &a.data(),
            &expected,
            if dtype == DType::F64 { 1e-12 } else { 2e-6 },
        );
        close(
            &a.square()?
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?[0]
                .data(),
            &b.square()?
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)?[0]
                .data(),
            if dtype == DType::F64 { 1e-12 } else { 1e-5 },
        );
        let mut replay = Rng::new(0);
        replay.load_state_dict(&before)?;
        assert_eq!(
            f::gumbel_softmax(&x, 0.7, false, -1, &mut replay)?.data(),
            soft.data()
        );
    }
    let middle = Tensor::new((0..12).map(|i| i as f64 * 0.1).collect(), vec![2, 3, 2])?;
    let soft = f::gumbel_softmax(&middle, 0.5, false, 1, &mut Rng::new(37))?;
    let hard = f::gumbel_softmax(&middle, 0.5, true, 1, &mut Rng::new(37))?;
    assert_eq!(soft.argmax(1)?, hard.argmax(1)?);
    assert_eq!(hard.sum_dim(1, false)?.data(), vec![1.; 4]);
    let mut rng = Rng::new(8);
    let before = rng.state_dict();
    for (input, tau, dim) in [
        (Tensor::ones(&[2, 3])?, 0., -1),
        (Tensor::zeros(&[2, 0])?, 1., -1),
        (Tensor::from_i64(vec![1, 2], vec![2])?, 1., 0),
        (Tensor::ones(&[2, 3])?, 1., 3),
    ] {
        assert!(f::gumbel_softmax(&input, tau, true, dim, &mut rng).is_err());
        assert_eq!(rng.state_dict(), before);
    }
    let empty = Tensor::zeros(&[0, 3])?;
    assert_eq!(
        f::gumbel_softmax(&empty, 1., true, -1, &mut rng)?.shape(),
        vec![0, 3]
    );
    assert_eq!(rng.state_dict(), before);
    Ok(())
}

#[test]
fn gumbel_hard_frequencies_follow_categorical_logits() -> Result<()> {
    let n = 20_000;
    let logits = Tensor::new((0..n).flat_map(|_| [0., -0.5, 0.75]).collect(), vec![n, 3])?;
    let sample = f::gumbel_softmax(&logits, 0.2, true, 1, &mut Rng::new(812))?;
    let mut counts = [0.; 3];
    for index in sample.argmax(1)? {
        counts[index] += 1.;
    }
    let denominator = 1. + (-0.5_f64).exp() + 0.75_f64.exp();
    for (observed, expected) in counts.iter().zip([1., (-0.5_f64).exp(), 0.75_f64.exp()]) {
        assert!((observed / n as f64 - expected / denominator).abs() < 0.012);
    }
    Ok(())
}

fn alpha_formula(
    input: &Tensor,
    probability: f64,
    feature: bool,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let alpha = -1.7580993408473766_f64;
    let keep = 1. - probability;
    let scale = 1. / (keep * (1. + probability * alpha * alpha)).sqrt();
    let bias = -scale * alpha * probability;
    let shape = input.shape();
    let spatial = if feature {
        shape[2..].iter().product::<usize>()
    } else {
        1
    };
    let masks = if feature {
        shape[0] * shape[1]
    } else {
        input.numel()
    };
    let mut rng = Rng::new(seed);
    let mask = (0..masks)
        .map(|_| f64::from(rng.uniform() < keep))
        .collect::<Vec<_>>();
    let mut output = Vec::new();
    let mut derivative = Vec::new();
    for (i, value) in input.data().iter().enumerate() {
        let m = mask[i / spatial];
        output.push((value * m + (1. - m) * alpha) * scale + bias);
        derivative.push(m * scale);
    }
    Ok((output, derivative))
}
#[test]
fn alpha_and_feature_alpha_dropout_match_affine_mask_formula_gradients_and_rng() -> Result<()> {
    for feature in [false, true] {
        let input = parameter(
            &(0..24).map(|i| i as f64 * 0.07 - 0.5).collect::<Vec<_>>(),
            &[2, 3, 4],
        )?;
        let model: Box<dyn Module> = if feature {
            Box::new(FeatureAlphaDropout::new(0.35, 49)?)
        } else {
            Box::new(AlphaDropout::new(0.35, 49)?)
        };
        let rng = model.rng_states();
        let output = model.forward(&input)?;
        let (expected, derivative) = alpha_formula(&input, 0.35, feature, 49)?;
        close(&output.data(), &expected, 1e-13);
        output.sum()?.backward()?;
        close(&input.grad().unwrap(), &derivative, 1e-13);
        model.load_rng_states(&rng)?;
        assert_eq!(model.forward(&input)?.data(), output.data());
        if feature {
            for channel in derivative.as_chunks::<4>().0 {
                assert!(channel.iter().all(|v| *v == channel[0]));
            }
        }
    }
    let f32 = Tensor::new_with_dtype(
        (0..24).map(|i| i as f64 * 0.07 - 0.5).collect(),
        vec![2, 3, 4],
        DType::F32,
    )?;
    f32.set_requires_grad(true)?;
    let layer = FeatureAlphaDropout::new(0.35, 49)?;
    let output = layer.forward(&f32)?;
    let (expected, derivative) = alpha_formula(&f32, 0.35, true, 49)?;
    assert_eq!(output.dtype(), DType::F32);
    close(&output.data(), &expected, 2e-6);
    output.sum()?.backward()?;
    close(&f32.grad().unwrap(), &derivative, 2e-6);
    for probability in [0., 1.] {
        let mut layer = AlphaDropout::new(probability, 2)?;
        let before = layer.rng_states();
        let x = Tensor::new_with_dtype(vec![0.5, -1., 2.], vec![3], DType::F32)?;
        x.set_requires_grad(true)?;
        let output = layer.forward(&x)?;
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(
            output.data(),
            if probability == 0. {
                x.data()
            } else {
                vec![0.; 3]
            }
        );
        output.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), vec![1. - probability; 3]);
        assert_eq!(layer.rng_states(), before);
        layer.eval();
        assert_eq!(layer.forward(&x)?.data(), x.data());
        assert_eq!(layer.rng_states(), before);
    }
    let feature = FeatureAlphaDropout::new(0.2, 3)?;
    let before = feature.rng_states();
    let empty = Tensor::new_with_dtype(vec![], vec![2, 3, 0], DType::F32)?;
    assert_eq!(feature.forward(&empty)?.shape(), vec![2, 3, 0]);
    assert_eq!(feature.rng_states(), before);
    assert!(feature.forward(&Tensor::ones(&[3])?).is_err());
    assert_eq!(feature.rng_states(), before);
    assert!(AlphaDropout::new(f64::NAN, 0).is_err());
    assert!(AlphaDropout::new(1.1, 0).is_err());
    Ok(())
}
#[test]
fn checkpoint_replay_preserves_alpha_dropout_rng_and_latest_eval_mode() -> Result<()> {
    fn model() -> Result<Sequential> {
        Ok(Sequential::new()
            .add(AlphaDropout::new(0.3, 3)?)
            .add(FeatureAlphaDropout::new(0.25, 8)?))
    }
    let mut reference = model()?;
    let mut checkpointed = CheckpointModule::new(model()?);
    let x = parameter(
        &(0..24).map(|i| i as f64 * 0.07 - 0.5).collect::<Vec<_>>(),
        &[2, 3, 4],
    )?;
    let y = parameter(&x.data(), &x.shape())?;
    let a = reference.forward(&x)?;
    let b = checkpointed.forward(&y)?;
    assert_eq!(a.data(), b.data());
    assert_eq!(reference.rng_states(), checkpointed.rng_states());
    no_grad(|| reference.forward(&x))?;
    no_grad(|| checkpointed.inner().forward(&y))?;
    reference.eval();
    checkpointed.eval();
    let before = checkpointed.rng_states();
    objective(&a)?.backward()?;
    objective(&b)?.backward()?;
    assert_eq!(x.grad(), y.grad());
    assert_eq!(checkpointed.rng_states(), before);
    assert_eq!(reference.rng_states(), checkpointed.rng_states());
    assert!(!checkpointed.is_training());
    assert_eq!(
        checkpointed.named_mode_states(),
        reference.named_mode_states()
    );
    Ok(())
}

#[test]
fn native_infinity_distance_ties_preserve_full_gradients_zero_rows_and_broadcasting() -> Result<()>
{
    // Native PyTorch cdist/pdist pass the upstream gradient to every tied
    // maximum component. vector_norm(inf) instead divides between ties.
    let x = parameter(&[1., 1., 0., 0.], &[2, 2])?;
    let y = parameter(&[0., 0.], &[1, 2])?;
    let distance = f::cdist(&x, &y, f64::INFINITY)?;
    assert_eq!(distance.data(), vec![1., 0.]);
    let gradients = distance
        .sum()?
        .gradients(&[x.clone(), y.clone()], None, false)?;
    assert_eq!(gradients[0].data(), vec![1., 1., 0., 0.]);
    assert_eq!(gradients[1].data(), vec![-1., -1.]);
    distance.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![1., 1., 0., 0.]);
    assert_eq!(y.grad().unwrap(), vec![-1., -1.]);
    x.zero_grad();
    y.zero_grad();
    let first = distance
        .square()?
        .sum()?
        .gradients(&[x.clone(), y.clone()], None, true)?;
    let directional = first[0]
        .mul(&Tensor::new(vec![0.2, 0.4, 0.1, 0.5], vec![2, 2])?)?
        .sum()?
        .add(
            &first[1]
                .mul(&Tensor::new(vec![-0.3, 0.2], vec![1, 2])?)?
                .sum()?,
        )?;
    let hvp = directional.gradients_with_zeros(&[x.clone(), y.clone()], None, false)?;
    // The registered higher derivative holds the selected signs/ties fixed.
    close(&hvp[0].data(), &[1.4, 1.4, 0., 0.], 1e-12);
    close(&hvp[1].data(), &[-1.4, -1.4], 1e-12);

    let pd = f::pdist(&x, f64::INFINITY)?;
    pd.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![1., 1., -1., -1.]);
    x.zero_grad();
    let first = pd
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    let directional = first
        .mul(&Tensor::new(vec![0.2, 0.4, -0.3, 0.1], vec![2, 2])?)?
        .sum()?;
    close(
        &directional.gradients(std::slice::from_ref(&x), None, false)?[0].data(),
        &[1.6, 1.6, -1.6, -1.6],
        1e-12,
    );

    let batched = parameter(&[1., 1., 0., 0., -2., 2., 0., 0.], &[2, 2, 2])?;
    let shared = parameter(&[0., 0.], &[1, 1, 2])?;
    let distances = f::cdist(&batched, &shared, f64::INFINITY)?;
    assert_eq!(distances.shape(), vec![2, 2, 1]);
    assert_eq!(distances.data(), vec![1., 0., 2., 0.]);
    let gradients = distances
        .sum()?
        .gradients(&[batched, shared], None, false)?;
    assert_eq!(gradients[0].data(), vec![1., 1., 0., 0., -1., 1., 0., 0.]);
    assert_eq!(gradients[1].data(), vec![0., -2.]);
    let zero = parameter(&[0.; 4], &[2, 2])?;
    assert_eq!(
        f::pdist(&zero, f64::INFINITY)?.sum()?.gradients(
            std::slice::from_ref(&zero),
            None,
            false
        )?[0]
            .data(),
        vec![0.; 4]
    );
    Ok(())
}

#[test]
fn fused_distances_preserve_aliases_scaling_and_strided_inputs() -> Result<()> {
    let tied = parameter(&[0., 0., 3., 4.], &[2, 2])?;
    let out = f::cdist(&tied, &tied, 2.)?.sum()?;
    let grads = |graph| out.gradients(std::slice::from_ref(&tied), None, graph);
    let direct = grads(false)?[0].data();
    for ((dx, ad), want) in direct
        .iter()
        .zip(grads(true)?[0].data())
        .zip([-1.2, -1.6, 1.2, 1.6])
    {
        assert!((dx - want).abs() < 1e-12 && (dx - ad).abs() < 1e-12);
    }
    for v in [1e-300, 1e200] {
        let a = parameter(&[0., 3. * v, 0., 4. * v], &[2, 2])?;
        let d = f::pdist(&a.transpose_dim(0, 1)?, 2.)?;
        assert!((d.item()? / v - 5.).abs() < 1e-12);
        d.backward()?;
        for (actual, expected) in a.grad().unwrap().into_iter().zip([-0.6, 0.6, -0.8, 0.8]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    let x = parameter(&[3.; 12], &[2, 1, 2, 3])?;
    let y = Tensor::full(&[1, 3, 1, 3], 1., xiyiml::DType::F64)?;
    let z = f::cdist(&x, &y, 2.)?;
    assert_eq!(z.shape(), [2, 3, 2, 1]);
    let loss = z.sum()?;
    for graph in [true, false] {
        let dx = loss.gradients(std::slice::from_ref(&x), None, graph)?;
        assert!(dx[0].data().iter().all(|v| (v - 3f64.sqrt()).abs() < 1e-12));
    }
    y.assign(&[2.; 9])?;
    assert!(loss.backward().is_err());
    Ok(())
}
