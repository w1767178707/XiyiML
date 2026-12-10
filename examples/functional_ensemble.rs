//! Fit three predictors using independent stacked leaves and a shared module definition.
use xiyiml::{
    Result, Tensor,
    func::{functional_call, stack_module_state},
    loss,
    nn::{Linear, Module},
    no_grad,
    optim::{Optimizer, Sgd},
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(37);
    let members = (0..3)
        .map(|_| Linear::new(1, 1, true, &mut rng))
        .collect::<Result<Vec<_>>>()?;
    let models: Vec<&dyn Module> = members.iter().map(|m| m as &dyn Module).collect();
    let state = stack_module_state(&models)?;
    let mut optimizer = Sgd::new(state.parameters().values().cloned().collect(), 0.3)?;
    let x = Tensor::new(vec![-1., -0.5, 0., 0.5, 1.], vec![5, 1])?;
    let targets = Tensor::stack(&[x.scale(2.0)?, x.add_scalar(1.0)?, x.scale(-1.5)?], 0)?;
    let predict = || -> Result<Tensor> {
        let predictions = (0..state.len())
            .map(|i| functional_call(models[0], &state.member(i)?, &x, true))
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&predictions, 0)
    };
    let source = no_grad(|| models[0].forward(&x))?.data();
    let initial = no_grad(|| loss::mse(&predict()?, &targets))?.item()?;
    for _ in 0..100 {
        optimizer.zero_grad();
        loss::mse(&predict()?, &targets)?.backward()?;
        optimizer.step()?;
    }
    let error = no_grad(|| loss::mse(&predict()?, &targets))?.item()?;
    assert!(error < initial * 1e-6 && error < 1e-7);
    assert_eq!(source, no_grad(|| models[0].forward(&x))?.data());
    assert!(
        models
            .iter()
            .flat_map(|m| m.parameters())
            .all(|p| p.grad().is_none())
    );
    println!("Three-member ensemble MSE: {initial:.8} -> {error:.4e}");
    Ok(())
}
