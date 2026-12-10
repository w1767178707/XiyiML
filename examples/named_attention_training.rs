//! Learn a sequence-level average, then inspect the trained attention heads.
use xiyiml::{
    DType, Error, Result, Tensor,
    cpu::{LinearPrecision, with_linear_precision},
    nn::{
        AttentionForward, AttentionWeights, GaussianNllLoss, Linear, Module, MultiheadAttention,
        Sequential,
    },
    optim::{Adam, Optimizer, clip_grads_with_norm, gradient_stats, total_grad_norm},
    random::Rng,
    train::with_eval,
};

const STEPS: usize = 4;
const WIDTH: usize = 4;
const HEADS: usize = 2;

fn sequences(batch: usize, seed: u64) -> Result<(Tensor, Tensor)> {
    let mut rng = Rng::new(seed);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..batch {
        let mut sum = 0.0;
        for _ in 0..STEPS {
            let x = rng.uniform() * 2.0 - 1.0;
            let y = rng.uniform() * 2.0 - 1.0;
            inputs.extend([x, y]);
            sum += x - 0.5 * y;
        }
        targets.extend([sum / STEPS as f64 + 0.25; STEPS]);
    }
    Ok((
        Tensor::new_with_dtype(inputs, [batch, STEPS, 2], DType::F32)?,
        Tensor::new_with_dtype(targets, [batch, STEPS, 1], DType::F32)?,
    ))
}

fn train() -> Result<()> {
    let (input, target) = sequences(16, 20)?;
    let (held_out, answer) = sequences(5, 21)?;
    let mut rng = Rng::new(93);
    let mut model = Sequential::new()
        .add_named("embed", Linear::new(2, WIDTH, true, &mut rng)?)?
        .add_named(
            "attention",
            MultiheadAttention::new(WIDTH, HEADS, 0.0, &mut rng)?,
        )?
        .add_named("readout", Linear::new(WIDTH, 1, true, &mut rng)?)?;
    model.to_dtype(DType::F32)?;
    let criterion = GaussianNllLoss::default();
    let objective = |model: &Sequential, x: &Tensor, y: &Tensor| {
        criterion.forward_with_variance(&model.forward(x)?, y, 1.0)
    };
    let initial = with_eval(&mut model, |m| objective(m, &input, &target)?.item())?;
    let initial_held = with_eval(&mut model, |m| objective(m, &held_out, &answer)?.item())?;
    let parameters = model.trainable_parameters()?;
    let mut optimizer = Adam::new(parameters.clone(), 0.02)?;
    for step in 0..100 {
        optimizer.zero_grad();
        objective(&model, &input, &target)?.backward()?;
        let norm = total_grad_norm(&parameters, 2.0, true)?;
        if step == 0 {
            let stats = gradient_stats(&parameters);
            assert_eq!(stats.tensors_with_grad, parameters.len());
            assert_eq!(stats.nonfinite, 0);
            println!(
                "First gradient norm {norm:.5} across {} elements",
                stats.elements
            );
        }
        clip_grads_with_norm(&parameters, 0.1, norm)?;
        if step == 0 {
            assert!(norm > 0.1 && total_grad_norm(&parameters, 2.0, true)? <= 0.1);
        }
        optimizer.step()?;
    }
    let trained = with_eval(&mut model, |m| objective(m, &input, &target)?.item())?;
    let held = with_eval(&mut model, |m| objective(m, &held_out, &answer)?.item())?;
    assert!(trained < initial * 0.05 && held < initial_held * 0.1);
    println!(
        "Gaussian NLL: train {initial:.6} -> {trained:.6}, held-out {initial_held:.6} -> {held:.6}"
    );

    with_eval(&mut model, |m| {
        let first = held_out.narrow(0, 0, 1)?;
        let features = m.forward_intermediates(&first, &["embed", "attention"])?;
        // Load the trained child into a typed attention layer for its multi-output API.
        let mut probe = MultiheadAttention::new(WIDTH, HEADS, 0.0, &mut rng)?;
        probe.to_dtype(DType::F32)?;
        probe.load_state_dict(
            &m.get_named("attention")
                .expect("registered attention")
                .try_state_dict()?,
        )?;
        probe.eval();
        let x = &features["embed"];
        let (mixed, weights) = probe.forward_with_options(
            x,
            x,
            x,
            AttentionForward {
                weights: AttentionWeights::PerHead,
                ..Default::default()
            },
        )?;
        let weights = weights.expect("requested per-head weights");
        assert_eq!(weights.shape(), [1, HEADS, STEPS, STEPS]);
        for (a, b) in mixed.data().iter().zip(features["attention"].data()) {
            assert!((a - b).abs() < 2e-5);
        }
        let data = weights.data();
        for row in data.as_chunks::<STEPS>().0 {
            assert!(row.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 2e-5);
        }
        for (head, matrix) in data.as_chunks::<{ STEPS * STEPS }>().0.iter().enumerate() {
            println!("Head {head}, first query: {:.3?}", &matrix[..STEPS]);
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let precision = match args.as_slice() {
        [] => LinearPrecision::Float64,
        [flag] if flag == "--float32-linear" => LinearPrecision::Float32,
        _ => {
            return Err(Error::InvalidArgument(
                "usage: named_attention_training [--float32-linear]".into(),
            ));
        }
    };
    with_linear_precision(precision, train)
}
