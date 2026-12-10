//! Half storage, per-sample/meta gradients, Gaussian events and integer CNNs.
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    distributions::{Distribution, LowRankMultivariateNormal, MultivariateNormal, kl_divergence},
    func::{self, GradOptions},
    loss,
    nn::{ConvNdConfig, Linear, Module},
    no_grad,
    optim::{Adam, Optimizer},
    quantization::QatConvNd,
    random::Rng,
};

fn half_regression() -> Result<()> {
    let mut values = Vec::new();
    let mut targets = Vec::new();
    for i in 0..32 {
        let a = (i % 8) as f64 / 7. - 0.5;
        let b = (i / 8) as f64 / 3. - 0.5;
        values.extend([a, b]);
        targets.push(0.7 * a - 0.3 * b + 0.2);
    }
    let x = Tensor::new_with_dtype(values, vec![32, 2], DType::BF16)?;
    let y = Tensor::new_with_dtype(targets, vec![32, 1], DType::BF16)?;
    let model = Linear::new(2, 1, true, &mut Rng::new(909))?;
    model.to_dtype(DType::BF16)?;
    let mut optimizer = Adam::new(model.parameters(), 0.03)?;
    for _ in 0..180 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &y)?.backward()?;
        optimizer.step()?;
    }
    let prediction = no_grad(|| model.forward(&x))?;
    let mse = loss::mse(&prediction.to_dtype(DType::F64)?, &y.to_dtype(DType::F64)?)?.item()?;
    assert!(mse < 0.005, "BF16 regression MSE={mse}");
    assert!(model.parameters().iter().all(|p| p.dtype() == DType::BF16));
    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint(
        "artifacts/bf16-training.safetensors",
        &model,
        &optimizer,
    )?;
    let restored = Linear::new(2, 1, true, &mut Rng::new(1))?;
    restored.to_dtype(DType::BF16)?;
    let mut restored_optimizer = Adam::new(restored.parameters(), 0.03)?;
    checkpoint::load_training_checkpoint(
        "artifacts/bf16-training.safetensors",
        &restored,
        &mut restored_optimizer,
    )?;
    assert_eq!(
        no_grad(|| restored.forward(&x))?.data_bf16_bits()?,
        prediction.data_bf16_bits()?
    );
    assert_eq!(optimizer.state_dict(), restored_optimizer.state_dict());
    println!("BF16 CPU regression: MSE={mse:.3e}, 2-byte storage and exact checkpoint reload.");
    Ok(())
}

fn meta_gaussian() -> Result<()> {
    let w = Tensor::parameter(vec![0.1, -0.2, 0.3, 0.1], vec![2, 2])?;
    let b = Tensor::parameter(vec![0., 0.], vec![2])?;
    let x = Tensor::new(
        vec![
            -0.5, 0.2, -0.2, -0.4, 0.1, 0.5, 0.3, -0.2, 0.4, 0.4, 0.5, -0.3,
        ],
        vec![6, 2],
    )?;
    let true_w = Tensor::new(vec![0.7, -0.2, 0.1, 0.5], vec![2, 2])?;
    let y = func::linear(&x, &true_w, Some(&Tensor::new(vec![0.1, -0.1], vec![2])?))?;
    let original = w.data();
    let options = GradOptions {
        argnums: vec![0, 1],
        create_graph: true,
        ..Default::default()
    };
    let inner = func::grad(
        |p| loss::mse(&func::linear(&x, &p[0], Some(&p[1]))?, &y),
        &[w.clone(), b.clone()],
        &options,
    )?;
    let fast_w = w.sub(&inner[0].scale(0.2)?)?;
    let fast_b = b.sub(&inner[1].scale(0.2)?)?;
    let loc = func::linear(&x, &fast_w, Some(&fast_b))?;
    let factor = Tensor::parameter(vec![0.15, -0.1], vec![2, 1])?;
    let posterior =
        LowRankMultivariateNormal::new(&loc, &factor, &Tensor::full(&[2], 0.3, DType::F64)?)?;
    let prior = MultivariateNormal::new(&Tensor::zeros(&[2])?, &Tensor::eye(2, DType::F64)?)?;
    let outer = posterior
        .log_prob(&y)?
        .neg()?
        .mean()?
        .add(&kl_divergence(&posterior, &prior)?.mean()?.scale(0.01)?)?;
    let meta_gradients = outer.gradients(&[w.clone(), b.clone(), factor], None, false)?;
    assert!(
        meta_gradients
            .iter()
            .flat_map(Tensor::data)
            .all(f64::is_finite)
    );
    let curvature = outer.hvp(&w, &Tensor::ones(&[2, 2])?, false)?;
    assert!(curvature.data().iter().all(|v| v.is_finite()));
    assert_eq!(original, w.data());
    assert!(w.grad().is_none() && b.grad().is_none());
    let per_sample = func::vmap_many(
        |a| {
            func::grad(
                |p| {
                    func::linear(&p[2], &p[0], Some(&p[1]))?
                        .sub(&p[3])?
                        .square()?
                        .mean()
                },
                a,
                &GradOptions {
                    argnums: vec![0, 1],
                    ..Default::default()
                },
            )
        },
        &[w, b, x, y],
        &[None, None, Some(0), Some(0)],
        &[0, 0],
    )?;
    assert_eq!(per_sample[0].shape(), [6, 2, 2]);
    assert_eq!(per_sample[1].shape(), [6, 2]);
    println!(
        "Differentiable inner step + Gaussian KL: finite meta-gradient/HVP; per-sample weight gradients {:?}.",
        per_sample[0].shape()
    );
    Ok(())
}

fn integer_convolution() -> Result<()> {
    let model = QatConvNd::new(ConvNdConfig::new(1, 1, vec![1, 1]), &mut Rng::new(910))?;
    model.to_dtype(DType::F32)?;
    let x = Tensor::new_with_dtype(
        (0..32).map(|i| ((i % 17) as f64 - 8.) * 0.125).collect(),
        vec![2, 1, 4, 4],
        DType::F32,
    )?;
    let y = x.scale(0.5)?.add_scalar(0.1)?;
    // Calibrate the expected optimization range before freezing weight qparams.
    model.float_layer().weight.assign(&[1.])?;
    let _ = model.forward(&x)?;
    model.float_layer().weight.assign(&[0.1])?;
    model.float_layer().bias.as_ref().unwrap().assign(&[0.])?;
    model.weight_fake_quant().enable_observer(false)?;
    let mut optimizer = Adam::new(model.parameters(), 0.05)?;
    for _ in 0..150 {
        optimizer.zero_grad();
        loss::mse(&model.forward(&x)?, &y)?.backward()?;
        optimizer.step()?;
    }
    model.freeze_observers()?;
    let floating = no_grad(|| model.forward(&x))?;
    let converted = model.convert()?;
    let integer = converted.forward(&x)?;
    let mse = loss::mse(&integer, &y)?.item()?;
    let difference = integer
        .data()
        .iter()
        .zip(floating.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(
        mse < 1e-4 && difference < 1e-5,
        "INT8 convolution MSE={mse}, difference={difference}"
    );
    checkpoint::save_model("artifacts/int8-convolution.safetensors", &converted)?;
    let restored = model.convert()?;
    checkpoint::load_model("artifacts/int8-convolution.safetensors", &restored)?;
    assert_eq!(integer.data(), restored.forward(&x)?.data());
    println!(
        "QAT -> checked integer Conv2d: MSE={mse:.3e}, fake/int8 error={difference:.2e}, checkpoint verified."
    );
    Ok(())
}

fn main() -> Result<()> {
    half_regression()?;
    meta_gaussian()?;
    integer_convolution()
}
