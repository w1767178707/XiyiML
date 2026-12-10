//! Compare two input perturbations at the same model prediction.
use xiyiml::{
    Result, Tensor, func,
    nn::{Linear, Module, Sequential, Tanh},
    no_grad,
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(24);
    let mut model = Sequential::new()
        .add(Linear::new(2, 8, true, &mut rng)?)
        .add(Tanh)
        .add(Linear::new(8, 3, true, &mut rng)?);
    model.eval();
    let input = Tensor::new(vec![0.2, -0.7], [1, 2])?;
    let (prediction, linear) = func::linearize(
        |args| Ok(vec![model.forward(&args[0])?]),
        std::slice::from_ref(&input),
    )?;
    println!("Prediction {:?}", prediction[0].data());
    for direction in [[1., 0.], [0.5, -1.]] {
        let v = Tensor::new(direction.to_vec(), [1, 2])?;
        let slope = linear.apply(std::slice::from_ref(&v), false)?.remove(0);
        let finite_difference = no_grad(|| {
            let increment = v.scale(1e-5)?;
            model
                .forward(&input.add(&increment)?)?
                .sub(&model.forward(&input.sub(&increment)?)?)?
                .scale(0.5e5)
        })?;
        assert!(
            slope
                .data()
                .iter()
                .zip(finite_difference.data())
                .all(|(a, b)| (a - b).abs() < 1e-7)
        );
        println!("Direction {direction:?}, output slopes {:?}", slope.data());
    }
    Ok(())
}
