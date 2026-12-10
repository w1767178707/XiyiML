//! Learn synthetic horizontal/vertical strokes through convolution and pooling.
use xiyiml::{
    Result, Tensor, loss,
    nn::{Conv2d, Conv2dConfig, Flatten, Linear, MaxPool2d, Module, Relu, Sequential},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(17);
    let mut images = vec![0.0; 48 * 6 * 6];
    let mut labels = Vec::new();
    for sample in 0..48 {
        let label = sample % 2;
        labels.push(label);
        let line = 1 + (sample / 2) % 4;
        for y in 0..6 {
            for x in 0..6 {
                let signal = if (label == 0 && y == line) || (label == 1 && x == line) {
                    1.0
                } else {
                    0.0
                };
                images[sample * 36 + y * 6 + x] = signal + 0.03 * (rng.uniform() - 0.5);
            }
        }
    }
    let inputs = Tensor::new(images, vec![48, 1, 6, 6])?;
    let mut network = Sequential::new()
        .add(Conv2d::new(
            Conv2dConfig {
                out_channels: 4,
                padding: [1, 1],
                ..Default::default()
            },
            &mut rng,
        )?)
        .add(Relu)
        .add(MaxPool2d::new([2, 2], [2, 2], [0, 0])?)
        .add(Flatten::default())
        .add(Linear::new(36, 2, true, &mut rng)?);
    let mut optimizer = Adam::new(network.parameters(), 0.02)?;
    network.train();
    for epoch in 0..150 {
        optimizer.zero_grad();
        let value = loss::cross_entropy(&network.forward(&inputs)?, &labels)?;
        value.backward()?;
        optimizer.clip_grad_norm(5.0)?;
        optimizer.step()?;
        if epoch % 30 == 0 {
            println!("epoch {epoch:3}: loss = {:.6}", value.item()?);
        }
    }
    network.eval();
    let predicted = no_grad(|| network.forward(&inputs))?.argmax(1)?;
    let correct = predicted
        .iter()
        .zip(&labels)
        .filter(|(a, b)| a == b)
        .count();
    println!("Synthetic training accuracy: {correct}/{}", labels.len());
    assert_eq!(correct, labels.len());
    Ok(())
}
