//! Use named parameter groups, an independent best-model snapshot, and CPU self time.
use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{Linear, Module, ModuleExt, Sequential, Tanh},
    no_grad,
    optim::{Adam, AdamConfig, Optimizer, ParameterGroup},
    profiler::{ProfilerOptions, TableOptions, profile, record_function},
    random::Rng,
};

fn samples(n: usize, seed: u64) -> Result<(Tensor, Tensor)> {
    let mut rng = Rng::new(seed);
    let mut inputs = Vec::with_capacity(n * 2);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let x = 2.0 * rng.uniform() - 1.0;
        let y = 2.0 * rng.uniform() - 1.0;
        inputs.extend([x, y]);
        labels.push(2.0 * x - y + 0.2);
    }
    Ok((
        Tensor::new_with_dtype(inputs, [n, 2], DType::F32)?,
        Tensor::new_with_dtype(labels, [n, 1], DType::F32)?,
    ))
}

fn train_step(model: &Sequential, optimizer: &mut Adam, x: &Tensor, y: &Tensor) -> Result<()> {
    optimizer.zero_grad();
    let objective = {
        let _scope = record_function("forward and loss");
        loss::mse(&model.forward(x)?, y)?
    };
    {
        let _scope = record_function("backward");
        objective.backward()?;
    }
    let _scope = record_function("AdamW update");
    optimizer.step()
}

fn main() -> Result<()> {
    let (x, y) = samples(40, 13)?;
    let (validation, labels) = samples(24, 61)?;
    let mut rng = Rng::new(14);
    let model = Sequential::new()
        .add_named("features", Linear::new(2, 8, true, &mut rng)?)?
        .add(Tanh)
        .add_named("head", Linear::new(8, 1, true, &mut rng)?)?;
    model.to_dtype(DType::F32)?;
    // Train the output head at a higher rate than the feature layer.
    let groups = ParameterGroup::by_name(&model, &[(0.01, 0.001), (0.025, 0.0)], |name, _| {
        usize::from(name.starts_with("head."))
    })?;
    let mut optimizer = Adam::with_groups(
        groups,
        AdamConfig {
            decoupled_weight_decay: true,
            ..Default::default()
        },
    )?;
    let evaluate = || no_grad(|| loss::mse(&model.forward(&validation)?, &labels)?.item());
    let initial = evaluate()?;
    let mut best_loss = initial;
    let mut best = model.snapshot_state_dict()?;
    for step in 1..=100 {
        train_step(&model, &mut optimizer, &x, &y)?;
        if step % 10 == 0 {
            let loss = evaluate()?;
            if loss < best_loss {
                best_loss = loss;
                best = model.snapshot_state_dict()?;
            }
        }
    }
    // Instrument a separate step. Timed benchmarks run without the profiler.
    let (_, timings) = profile(
        ProfilerOptions {
            profile_memory: false,
            ..Default::default()
        },
        || train_step(&model, &mut optimizer, &x, &y),
    )?;
    model.load_state_dict(&best)?;
    let restored = evaluate()?;
    assert!((restored - best_loss).abs() < 1e-7 && restored < initial * 0.1);
    println!("Held-out MSE {initial:.6} -> {restored:.6} after restoring best validation weights");
    println!(
        "{}",
        timings.table_with_options(TableOptions {
            row_limit: Some(5),
            ..Default::default()
        })
    );
    Ok(())
}
