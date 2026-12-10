//! Train, persist, and reload a nonlinear classifier without any external data.
use xiyiml::{
    Result, Tensor, checkpoint, loss,
    nn::{Linear, Module, Sequential, Tanh},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    Ok(Sequential::new()
        .add(Linear::new(2, 8, true, &mut rng)?)
        .add(Tanh)
        .add(Linear::new(8, 2, true, &mut rng)?))
}

fn main() -> Result<()> {
    let x = Tensor::new(vec![0., 0., 0., 1., 1., 0., 1., 1.], vec![4, 2])?;
    let labels = [0, 1, 1, 0];
    let mut network = model(42)?;
    let mut optimizer = Adam::new(network.parameters(), 0.03)?;
    network.train();
    for step in 0..1000 {
        optimizer.zero_grad();
        let logits = network.forward(&x)?;
        let objective = loss::cross_entropy(&logits, &labels)?;
        objective.backward()?;
        optimizer.step()?;
        if step % 200 == 0 {
            println!("step {step:4}: loss = {:.6}", objective.item()?);
        }
    }
    network.eval();
    let prediction = no_grad(|| network.forward(&x))?;
    let classes = prediction.argmax(1)?;
    println!("XOR predictions: {classes:?}");
    assert_eq!(classes, labels);
    assert!(loss::cross_entropy(&prediction, &labels)?.item()? < 0.01);
    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_model("artifacts/xor.safetensors", &network)?;
    let mut restored = model(999)?;
    checkpoint::load_model("artifacts/xor.safetensors", &restored)?;
    restored.eval();
    let output = no_grad(|| restored.forward(&x))?;
    assert_eq!(output.data(), prediction.data());
    println!("Checkpoint roundtrip verified: artifacts/xor.safetensors");
    Ok(())
}
