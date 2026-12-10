//! Train bag embeddings and a differentiable spatial transformer on CPU.
use xiyiml::{
    Result, Tensor, loss,
    nn::*,
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(21);
    let embedding = EmbeddingBag::new(8, 4, EmbeddingBagMode::Mean, &mut rng)?.padding_idx(0)?;
    let model = Sequential::new()
        .add(embedding)
        .add(Linear::new(4, 2, true, &mut rng)?);
    let tokens = Tensor::from_i64(
        vec![
            1, 2, 0, 2, 3, 1, 3, 1, 0, 1, 1, 2, 4, 5, 0, 6, 4, 5, 5, 6, 0, 6, 6, 4,
        ],
        vec![8, 3],
    )?;
    let labels = [0, 0, 0, 0, 1, 1, 1, 1];
    let mut optimizer = Adam::new(model.parameters(), 0.04)?;
    for _ in 0..100 {
        optimizer.zero_grad();
        loss::cross_entropy(&model.forward(&tokens)?, &labels)?.backward()?;
        optimizer.step()?;
    }
    let predictions = no_grad(|| model.forward(&tokens))?.argmax(1)?;
    assert_eq!(predictions, labels);
    println!("EmbeddingBag classification: 8/8 synthetic bags correct.");

    let size = [1, 1, 7, 7];
    let pixels = (0..49)
        .map(|i| {
            let x = (i % 7) as f64;
            let y = (i / 7) as f64;
            (-0.25 * ((x - 2.0).powi(2) + (y - 3.0).powi(2))).exp()
                + 0.6 * (-0.5 * ((x - 5.0).powi(2) + (y - 1.0).powi(2))).exp()
        })
        .collect();
    let image = Tensor::new(pixels, size.to_vec())?;
    let target_theta = Tensor::new(vec![1., 0., 0.18, 0., 1., -0.12], vec![1, 2, 3])?;
    let target = grid_sample(
        &image,
        &affine_grid(&target_theta, &size, false)?,
        GridSampleMode::Bilinear,
        GridPaddingMode::Border,
        false,
    )?;
    let theta = Tensor::parameter(vec![1., 0., 0.02, 0., 1., -0.02], vec![1, 2, 3])?;
    let mut optimizer = Adam::new(vec![theta.clone()], 0.015)?;
    let sample = || {
        grid_sample(
            &image,
            &affine_grid(&theta, &size, false)?,
            GridSampleMode::Bilinear,
            GridPaddingMode::Border,
            false,
        )
    };
    let initial = loss::mse(&sample()?, &target)?.item()?;
    for _ in 0..140 {
        optimizer.zero_grad();
        loss::mse(&sample()?, &target)?.backward()?;
        optimizer.step()?;
    }
    let objective = loss::mse(&sample()?, &target)?;
    let error = objective.item()?;
    assert!(
        error < initial * 0.001,
        "affine image fit {initial} -> {error}"
    );
    let curvature = objective.hvp(&theta, &Tensor::ones(&[1, 2, 3])?, false)?;
    assert!(curvature.data().iter().all(|v| v.is_finite()));
    println!("Spatial transformer: MSE {initial:.3e} -> {error:.3e}; finite matrix-free HVP.");
    Ok(())
}
