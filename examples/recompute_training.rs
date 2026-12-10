//! Activation recomputation preserves training behavior, including RNG and buffers.
use xiyiml::{
    Result, Tensor,
    autograd::CheckpointModule,
    loss,
    nn::{BatchNorm1d, Dropout, Linear, Lstm, Module, RecurrentConfig, Sequential, Tanh},
    optim::{Adam, Optimizer},
    random::Rng,
};

fn block() -> Result<Sequential> {
    let mut rng = Rng::new(42);
    Ok(Sequential::new()
        .add(Linear::new(4, 8, true, &mut rng)?)
        .add(BatchNorm1d::with_momentum(8, 1e-5, None)?)
        .add(Tanh)
        .add(Dropout::new(0.2, 123)?)
        .add(Linear::new(8, 2, true, &mut rng)?))
}

fn main() -> Result<()> {
    let regular = block()?;
    let recomputed = CheckpointModule::new(block()?);
    let mut a = Adam::new(regular.parameters(), 0.01)?;
    let mut b = Adam::new(recomputed.parameters(), 0.01)?;
    let input = Tensor::new((0..16).map(|i| i as f64 / 16.).collect(), vec![4, 4])?;
    let target = Tensor::zeros(&[4, 2])?;
    for step in 0..20 {
        a.zero_grad();
        b.zero_grad();
        let ordinary = regular.forward(&input)?;
        let checkpointed = recomputed.forward(&input)?;
        assert_eq!(ordinary.data(), checkpointed.data());
        if step == 0 {
            println!(
                "Retained graph nodes: ordinary={}, recomputed={}",
                ordinary.graph_node_count(),
                checkpointed.graph_node_count()
            );
        }
        loss::mse(&ordinary, &target)?.backward()?;
        loss::mse(&checkpointed, &target)?.backward()?;
        for (left, right) in regular.parameters().iter().zip(recomputed.parameters()) {
            let error = left
                .grad()
                .unwrap()
                .iter()
                .zip(right.grad().unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(error < 1e-10);
        }
        a.step()?;
        b.step()?;
        assert_eq!(regular.rng_states(), recomputed.rng_states());
        for ((name, left), (other_name, right)) in regular
            .named_buffers()
            .into_iter()
            .zip(recomputed.named_buffers())
        {
            assert_eq!(name, other_name);
            assert_eq!(left.data(), right.data());
        }
    }
    println!("20 training steps agree; Dropout RNG and BatchNorm statistics preserved.");

    let mut config = RecurrentConfig::new(4, 8);
    config.proj_size = 3;
    let lstm = Lstm::new(config, &mut Rng::new(9))?;
    let sequence = Tensor::zeros(&[2, 5, 4])?;
    let (output, (hidden, cell)) = lstm.forward_with_state(&sequence, None)?;
    println!(
        "Projected LSTM: output={:?}, hidden={:?}, cell={:?}",
        output.shape(),
        hidden.shape(),
        cell.shape()
    );
    Ok(())
}
