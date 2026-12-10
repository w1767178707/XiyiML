//! Compose F32 Transformer training, optimizer groups, and higher-order research.
use xiyiml::{
    DType, Result, Tensor,
    autograd::{GradcheckOptions, gradcheck},
    checkpoint, linalg, loss,
    nn::{Linear, Module, Sequential, TransformerConfig, TransformerEncoderLayer},
    no_grad,
    optim::{Adam, AdamConfig, Optimizer, ParameterGroup},
    random::Rng,
};

fn main() -> Result<()> {
    xiyiml::cpu::set_num_threads(2)?;
    let mut rng = Rng::new(2026);
    let mut config = TransformerConfig::new(8, 2);
    config.feedforward_dim = 16;
    config.dropout = 0.0;
    config.norm_first = true;
    let mut model = Sequential::new()
        .add(TransformerEncoderLayer::new(config, &mut rng)?)
        .add(Linear::new(8, 2, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let mut decay = Vec::new();
    let mut no_decay = Vec::new();
    for (name, tensor) in model.named_parameters() {
        if name.ends_with("bias") || name.contains("norm") {
            no_decay.push(tensor);
        } else {
            decay.push(tensor);
        }
    }
    let groups = vec![
        ParameterGroup::new(decay, 0.01, 0.001)?,
        ParameterGroup::new(no_decay, 0.01, 0.0)?,
    ];
    let mut optimizer = Adam::with_groups(
        groups,
        AdamConfig {
            decoupled_weight_decay: true,
            ..Default::default()
        },
    )?;
    let input = Tensor::randn(&[2, 3, 8], DType::F32, &mut rng)?;
    let labels = [0, 1, 0, 1, 1, 0];
    model.train();
    for step in 0..60 {
        optimizer.zero_grad();
        let logits = model.forward(&input)?.reshape(&[6, 2])?;
        let value = loss::cross_entropy(&logits, &labels)?;
        value.backward()?;
        optimizer.clip_grad_norm(2.0)?;
        optimizer.step()?;
        if step % 20 == 0 {
            println!("F32 Transformer step {step}: loss={:.6}", value.item()?);
        }
    }
    model.eval();
    let result = no_grad(|| model.forward(&input))?.reshape(&[6, 2])?;
    println!("Predictions: {:?}", result.argmax(1)?);
    assert_eq!(result.argmax(1)?, labels);
    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint(
        "artifacts/transformer-training.safetensors",
        &model,
        &optimizer,
    )?;

    let coordinate = Tensor::parameter(vec![-1., 0., 1.], vec![3])?;
    let objective = coordinate.sin()?.square()?.sum()?;
    let curvature = objective.hessian(&coordinate)?;
    println!("Hessian of sum(sin(x)^2): {:?}", curvature.data());
    let report = gradcheck(
        || coordinate.sin(),
        std::slice::from_ref(&coordinate),
        GradcheckOptions::default(),
    )?;
    assert!(report.passed());
    let a = Tensor::new(vec![3., 1., 1., 2.], vec![2, 2])?;
    let solution = linalg::solve(&a, &Tensor::new(vec![9., 8.], vec![2])?)?;
    println!("Linear system solution: {:?}", solution.data());
    Ok(())
}
