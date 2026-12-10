//! Block-sparse count regression, spatial layers and elementary-function derivatives.
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    distributions::{Binomial, Distribution, Geometric, NegativeBinomial, Poisson},
    nn::{
        Celu, Hardshrink, Linear, Module, Sequential, Softmax2d, Softshrink, Threshold, Unflatten,
    },
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    sparse::{BscMatrix, BsrMatrix},
};

/// A fixed block pattern with trainable values, using the ordinary Module API.
#[derive(Debug)]
struct BlockProjection {
    values: Tensor,
}
impl BlockProjection {
    fn new() -> Result<Self> {
        Ok(Self {
            values: Tensor::parameter(
                vec![1., 0., 0., 1., 0.1, 0., 0., 0.1, 1., 0., 0., 1.],
                vec![3, 2, 2],
            )?,
        })
    }
    fn matrix(&self) -> Result<BsrMatrix> {
        BsrMatrix::new(vec![0, 2, 3], vec![0, 1, 1], self.values.clone(), [4, 4])
    }
}
impl Module for BlockProjection {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.matrix()?
            .matmul(&input.transpose(0, 1)?)?
            .transpose(0, 1)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.values.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("values".into(), self.values.clone())]
    }
}
fn model(seed: u64) -> Result<Sequential> {
    let mut rng = Rng::new(seed);
    Ok(Sequential::new()
        .add(Linear::new(2, 4, true, &mut rng)?)
        .add(Celu::new(0.75)?)
        .add(BlockProjection::new()?)
        .add(Softshrink::new(0.01)?)
        .add(Linear::new(4, 1, true, &mut rng)?))
}
fn rate(model: &impl Module, x: &Tensor) -> Result<Tensor> {
    model.forward(x)?.softplus(1., 20.)?.add_scalar(0.01)
}
fn count_training() -> Result<()> {
    let grid = Tensor::cartesian_prod(&[
        Tensor::linspace(-1., 1., 8, DType::F64)?,
        Tensor::linspace(-1., 1., 12, DType::F64)?,
    ])?;
    let y = grid.select(1, 0)?;
    let x = grid.select(1, 1)?;
    let radial = y.hypot(&x)?.asinh()?;
    let angular = y.atan2(&x)?.sin()?;
    let features = Tensor::stack(&[radial, angular], 1)?;
    let true_rate = features
        .matmul(&Tensor::new(vec![0.7, -0.4], vec![2, 1])?)?
        .add_scalar(0.6)?
        .exp()?;
    let counts = Poisson::new(&true_rate)?.sample(&[], &mut Rng::new(1300))?;
    assert!(!counts.requires_grad());
    let network = model(1301)?;
    let mut optimizer = Adam::new(network.parameters(), 0.025)?;
    let initial = Poisson::new(&rate(&network, &features)?)?
        .log_prob(&counts)?
        .neg()?
        .mean()?
        .item()?;
    for _ in 0..350 {
        optimizer.zero_grad();
        Poisson::new(&rate(&network, &features)?)?
            .log_prob(&counts)?
            .neg()?
            .mean()?
            .backward()?;
        optimizer.step()?;
    }
    let prediction = no_grad(|| rate(&network, &features))?;
    let final_loss = Poisson::new(&prediction)?
        .log_prob(&counts)?
        .neg()?
        .mean()?
        .item()?;
    assert!(final_loss < initial - 0.2, "NLL {initial} -> {final_loss}");
    let parameters = network.parameters();
    let blocks = parameters
        .iter()
        .find(|p| p.shape() == [3, 2, 2])
        .expect("block values");
    let objective = Poisson::new(&rate(&network, &features)?)?
        .log_prob(&counts)?
        .neg()?
        .mean()?;
    let hvp = objective.hvp(
        blocks,
        &Tensor::linspace(0.1, 0.4, blocks.numel(), DType::F64)?.reshape(&blocks.shape())?,
        false,
    )?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));
    let matrix = BsrMatrix::new(vec![0, 2, 3], vec![0, 1, 1], blocks.clone(), [4, 4])?;
    let columns = BscMatrix::from_coo(&matrix.to_coo()?, [2, 2])?;
    let rhs = Tensor::new((0..12).map(|i| i as f64 * 0.1 - 0.4).collect(), vec![4, 3])?;
    let diff = matrix
        .matmul(&rhs)?
        .sub(&columns.matmul(&rhs)?)?
        .abs()?
        .sum()?
        .item()?;
    assert!(diff < 1e-12);
    assert_eq!(
        matrix.transpose()?.transpose()?.values().data(),
        matrix.values().data()
    );
    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint(
        "artifacts/block-sparse-counts.safetensors",
        &network,
        &optimizer,
    )?;
    let restored = model(19)?;
    let mut restored_optimizer = Adam::new(restored.parameters(), 0.025)?;
    checkpoint::load_training_checkpoint(
        "artifacts/block-sparse-counts.safetensors",
        &restored,
        &mut restored_optimizer,
    )?;
    assert_eq!(rate(&restored, &features)?.data(), prediction.data());
    println!("block-sparse count regression: NLL {initial:.6} -> {final_loss:.6}");
    Ok(())
}
fn count_families() -> Result<()> {
    let logits = Tensor::parameter(vec![0.2], vec![])?;
    let trials = Tensor::full(&[], 12., DType::F64)?;
    let families: Vec<(&str, Box<dyn Distribution>)> = vec![
        ("Poisson", Box::new(Poisson::new(&logits.exp()?)?)),
        (
            "Binomial",
            Box::new(Binomial::from_logits(&trials, &logits)?),
        ),
        (
            "NegativeBinomial",
            Box::new(NegativeBinomial::from_logits(&trials, &logits)?),
        ),
        ("Geometric", Box::new(Geometric::from_logits(&logits)?)),
    ];
    let mut rng = Rng::new(1313);
    for (name, law) in families {
        let sample = law.sample(&[32], &mut rng)?;
        assert!(!sample.requires_grad());
        assert!(
            sample
                .data()
                .iter()
                .all(|v| v.is_finite() && *v >= 0. && v.fract() == 0.)
        );
        let score = law
            .log_prob(&sample)?
            .sum()?
            .gradients(std::slice::from_ref(&logits), None, false)?
            .remove(0);
        assert!(score.data().iter().all(|v| v.is_finite()), "{name}");
    }
    println!("four count families: integer sampling and differentiable likelihoods verified");
    Ok(())
}
fn spatial_and_elementary() -> Result<()> {
    let input = Tensor::parameter((0..12).map(|i| i as f64 * 0.1 - 0.3).collect(), vec![3, 4])?;
    let image = Unflatten::new(-1, vec![2, 2])?.forward(&input)?;
    assert_eq!(image.storage_id(), input.storage_id());
    let shrunk = Hardshrink::new(0.1)?.forward(&Threshold::new(0., 0.)?.forward(&image)?)?;
    let probabilities = Softmax2d.forward(&shrunk)?;
    assert!(
        probabilities
            .sum_axis(0, false)?
            .sub(&Tensor::full(&[2, 2], 1., DType::F64)?)?
            .abs()?
            .sum()?
            .item()?
            < 1e-12
    );
    let hvp = probabilities.square()?.sum()?.hvp(
        &input,
        &Tensor::full(&[3, 4], 0.2, DType::F64)?,
        false,
    )?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));
    let x = Tensor::new(vec![-0.5, -0.2, 0., 0.3, 0.6], vec![5])?;
    for restored in [
        x.tan()?.atan()?,
        x.sin()?.asin()?,
        x.sinh()?.asinh()?,
        x.tanh()?.atanh()?,
        x.exp2()?.log2()?,
        x.scale(std::f64::consts::LN_10)?.exp()?.log10()?,
    ] {
        assert!(restored.sub(&x)?.abs()?.sum()?.item()? < 1e-12);
    }
    for restored in [x.cos()?.acos()?, x.cosh()?.acosh()?] {
        assert!(restored.sub(&x.abs()?)?.abs()?.sum()?.item()? < 1e-12);
    }
    println!("spatial channel layers: shared views and HVP; elementary roundtrips verified");
    Ok(())
}
fn main() -> Result<()> {
    count_training()?;
    count_families()?;
    spatial_and_elementary()
}
