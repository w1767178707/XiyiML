//! Reuse a single training loss to probe multiple parameter directions.
use xiyiml::{
    Result, Tensor,
    func::{self, GradOptions},
};

fn main() -> Result<()> {
    let features = Tensor::new(vec![1., 2., -1., 1., 2., 0.], [3, 2])?;
    let targets = Tensor::new(vec![1., -1., 0.5], [3, 1])?;
    let parameters = [Tensor::zeros(&[2, 1])?, Tensor::scalar(0.)];
    let loss = |p: &[Tensor]| {
        features
            .matmul(&p[0])?
            .add(&p[1])?
            .sub(&targets)?
            .square()?
            .mean()
    };
    let options = GradOptions {
        argnums: vec![0, 1],
        ..Default::default()
    };
    let (value, _, h) = func::linearize_gradient(loss, &parameters, &options)?;
    println!("Starting MSE {:.6}", value.item()?);
    for direction in [[1., 0.], [0., 1.]] {
        let projection = h.apply(
            &[Tensor::new(direction.to_vec(), [2, 1])?, Tensor::scalar(0.)],
            false,
        )?;
        println!(
            "Hessian × {direction:?}: weight {:?}, bias {:.6}",
            projection[0].data(),
            projection[1].item()?
        );
    }
    Ok(())
}
