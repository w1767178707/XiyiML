use std::path::Path;
use xiyiml::nn::{Linear, Module, ModuleExt};
use xiyiml::optim::{Optimizer, Sgd};
use xiyiml::random::Rng;
use xiyiml::{Result, Tensor, loss, train};

pub fn train() -> Result<Linear> {
    let model = Linear::new(1, 1, true, &mut Rng::new(42))?;
    let x = Tensor::new(vec![-1.0, 0.0, 1.0], vec![3, 1])?;
    let y = Tensor::new(vec![-1.0, 1.0, 3.0], vec![3, 1])?;
    let mut optimizer = Sgd::new(model.parameters(), 0.1)?;
    for _ in 0..100 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &y)?.backward()?;
        optimizer.step()?;
    }
    Ok(model)
}

pub fn predict(weights: &Path) -> Result<f64> {
    let mut model = Linear::new(1, 1, true, &mut Rng::new(0))?;
    model.load_for_inference(weights)?;
    let input = Tensor::new(vec![2.0], vec![1, 1])?;
    Ok(train::predict(&mut model, &input)?.data()[0])
}
