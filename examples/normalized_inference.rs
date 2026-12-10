//! Train a Conv2d with explicit BatchNorm state, then fold it for deployment.
use std::collections::BTreeMap;
use xiyiml::{
    Result, Tensor,
    func::functional_call_with_buffers,
    loss,
    nn::{BatchNorm2d, Conv2d, Conv2dConfig, Module, fuse_conv_bn_eval},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

fn main() -> Result<()> {
    let conv = Conv2d::new(
        Conv2dConfig {
            out_channels: 2,
            padding: [1, 1],
            bias: false,
            ..Default::default()
        },
        &mut Rng::new(9),
    )?;
    let mut bn = BatchNorm2d::new(2, 1e-5, 0.2)?;
    bn.train();
    let mut parameters = conv.trainable_parameters()?;
    parameters.extend(bn.trainable_parameters()?);
    let mut optimizer = Adam::new(parameters, 0.025)?;
    let input = Tensor::new(
        (0..100).map(|i| (i as f64 * 0.33).sin()).collect(),
        [4, 1, 5, 5],
    )?;
    let target = Tensor::concat(&[input.clone(), input.neg()?], 1)?;
    let mut buffers = BTreeMap::new();
    let mut history = Vec::new();
    for _ in 0..50 {
        optimizer.zero_grad();
        let (out, next) =
            functional_call_with_buffers(&bn, &buffers, &conv.forward(&input)?, false)?;
        let loss = loss::mse(&out, &target)?;
        history.push(loss.item()?);
        loss.backward()?;
        optimizer.step()?;
        buffers = next;
    }
    assert!(history[49] < history[0] * 0.1);
    assert_eq!(bn.num_batches_tracked.data_i64()?, [0]);
    assert_eq!(buffers["num_batches_tracked"].data_i64()?, [50]);
    let mut state = bn.state_dict();
    state.extend(buffers);
    bn.load_state_dict(&state)?;
    bn.eval();
    let deployed = fuse_conv_bn_eval(&conv, &bn)?;
    let reference = no_grad(|| bn.forward(&conv.forward(&input)?))?;
    let predicted = no_grad(|| deployed.forward(&input))?;
    let max_error = reference
        .data()
        .iter()
        .zip(predicted.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(max_error < 1e-11);
    println!(
        "50 updates: MSE {:.6} -> {:.6}, folded eval max error {max_error:.3e}",
        history[0], history[49]
    );
    Ok(())
}
