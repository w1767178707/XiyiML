//! Robust polynomial learning, sampled calculus, reusable LU and continuous laws.
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    distributions::{Cauchy, Distribution, Gumbel, HalfCauchy, HalfNormal, Kumaraswamy, Weibull},
    linalg,
    nn::{Linear, Module},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    tensor::GradientSpacing,
};

fn robust_curve() -> Result<()> {
    let count = 64;
    let coordinates = Tensor::linspace(-1., 1., count, DType::F64)?;
    let basis = coordinates.vander(Some(4), true)?;
    let truth = basis.matmul(&Tensor::new(vec![0.35, 0.6, -0.25, 0.1], vec![4, 1])?)?;
    let observations = Tensor::new(
        truth
            .data()
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.005 * (i as f64 * 1.7).sin() + if i % 13 == 0 { 3. } else { 0. })
            .collect(),
        vec![count, 1],
    )?;
    let spacing = [GradientSpacing::Coordinates(coordinates.clone())];
    let derivative = truth.gradient(&spacing, &[0], 2)?.remove(0);
    let cumulative = truth.cumulative_trapezoid_x(&coordinates, 0)?;
    let integral = truth.trapezoid_x(&coordinates, 0)?;
    let second_difference = truth.diff(2, 0, None, None)?;

    // Reuse the factorization for two RHS: ordinary fitting and clean fitting.
    let bt = basis.transpose(0, 1)?;
    let gram = bt
        .matmul(&basis)?
        .add(&Tensor::eye(4, DType::F64)?.scale(1e-8)?)?;
    let factors = linalg::lu_factor(&gram)?;
    let coefficients = linalg::lu_solve(
        &factors.lu,
        &factors.pivots,
        &bt.matmul(&observations)?,
        true,
        false,
    )?;
    let clean_coefficients = linalg::lu_solve(
        &factors.lu,
        &factors.pivots,
        &bt.matmul(&truth)?,
        true,
        false,
    )?;
    let ordinary_mse = basis
        .matmul(&coefficients)?
        .sub(&truth)?
        .square()?
        .mean()?
        .item()?;
    assert!(
        basis
            .matmul(&clean_coefficients)?
            .sub(&truth)?
            .square()?
            .mean()?
            .item()?
            < 1e-14
    );
    let unpacked = linalg::lu_unpack(&factors.lu, &factors.pivots)?;
    assert!(
        unpacked
            .p
            .matmul(&unpacked.l)?
            .matmul(&unpacked.u)?
            .sub(&gram)?
            .abs()?
            .sum()?
            .item()?
            < 1e-10
    );
    let diagnostics = linalg::lu_factor_ex(&gram, false)?;
    assert_eq!(diagnostics.info.data_i64()?, vec![0]);

    let model = Linear::new(4, 1, false, &mut Rng::new(1212))?;
    let mut optimizer = Adam::new(model.parameters(), 0.025)?;
    let scale = Tensor::full(&[], 0.05, DType::F64)?;
    for _ in 0..350 {
        optimizer.zero_grad();
        let curve = model.forward(&basis)?;
        let likelihood = Cauchy::new(&curve, &scale)?
            .log_prob(&observations)?
            .neg()?
            .mean()?;
        let slope = curve
            .gradient(&spacing, &[0], 2)?
            .remove(0)
            .sub(&derivative)?
            .square()?
            .mean()?;
        let area = curve
            .cumulative_trapezoid_x(&coordinates, 0)?
            .sub(&cumulative)?
            .square()?
            .mean()?;
        let boundary_area = curve
            .trapezoid_x(&coordinates, 0)?
            .sub(&integral)?
            .square()?
            .mean()?;
        let curvature = curve
            .diff(2, 0, None, None)?
            .sub(&second_difference)?
            .square()?
            .mean()?;
        likelihood
            .add(&slope.scale(0.03)?)?
            .add(&area.scale(0.03)?)?
            .add(&boundary_area.scale(0.03)?)?
            .add(&curvature.scale(0.03)?)?
            .backward()?;
        optimizer.step()?;
    }
    let prediction = no_grad(|| model.forward(&basis))?;
    let mse = prediction.sub(&truth)?.square()?.mean()?.item()?;
    assert!(
        mse < 1e-4 && mse < ordinary_mse * 0.02,
        "robust={mse}, ordinary={ordinary_mse}"
    );
    // Uniform dx and coordinate quadrature agree on this grid.
    let dx = 2. / (count - 1) as f64;
    assert!(
        (prediction.trapezoid(dx, 0)?.item()? - prediction.trapezoid_x(&coordinates, 0)?.item()?)
            .abs()
            < 1e-12
    );
    assert!(
        prediction
            .cumulative_trapezoid(dx, 0)?
            .sub(&prediction.cumulative_trapezoid_x(&coordinates, 0)?)?
            .abs()?
            .sum()?
            .item()?
            < 1e-11
    );
    let curve = model.forward(&basis)?;
    let energy = curve
        .gradient(&spacing, &[0], 2)?
        .remove(0)
        .square()?
        .trapezoid_x(&coordinates, 0)?
        .sum()?;
    let hvp = energy.hvp(
        &model.weight,
        &Tensor::new(vec![0.2, -0.1, 0.3, 0.4], model.weight.shape())?,
        false,
    )?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));
    std::fs::create_dir_all("artifacts")?;
    checkpoint::save_training_checkpoint(
        "artifacts/robust-calculus.safetensors",
        &model,
        &optimizer,
    )?;
    let restored = Linear::new(4, 1, false, &mut Rng::new(1))?;
    let mut restored_optimizer = Adam::new(restored.parameters(), 0.025)?;
    checkpoint::load_training_checkpoint(
        "artifacts/robust-calculus.safetensors",
        &restored,
        &mut restored_optimizer,
    )?;
    assert_eq!(restored.forward(&basis)?.data(), prediction.data());
    println!(
        "robust polynomial: MSE={mse:.3e}, ordinary least squares={ordinary_mse:.3e}; calculus HVP and resume verified"
    );
    Ok(())
}

fn continuous_laws() -> Result<()> {
    let scale = Tensor::parameter(vec![1.2], vec![])?;
    let zero = Tensor::full(&[], 0., DType::F64)?;
    let concentration = Tensor::full(&[], 1.8, DType::F64)?;
    let families: Vec<(&str, Box<dyn Distribution>)> = vec![
        ("Cauchy", Box::new(Cauchy::new(&zero, &scale)?)),
        ("HalfCauchy", Box::new(HalfCauchy::new(&scale)?)),
        ("HalfNormal", Box::new(HalfNormal::new(&scale)?)),
        ("Gumbel", Box::new(Gumbel::new(&zero, &scale)?)),
        ("Weibull", Box::new(Weibull::new(&scale, &concentration)?)),
        (
            "Kumaraswamy",
            Box::new(Kumaraswamy::new(&scale, &concentration)?),
        ),
    ];
    let p = Tensor::new(vec![0.2, 0.5, 0.8], vec![3])?;
    let mut rng = Rng::new(12);
    for (name, law) in families {
        let back = law.cdf(&law.icdf(&p)?)?;
        assert!(back.sub(&p)?.abs()?.sum()?.item()? < 1e-10, "{name}");
        let sample = law.rsample(&[8], &mut rng)?;
        let gradient = law
            .log_prob(&sample)?
            .mean()?
            .gradients(std::slice::from_ref(&scale), None, false)?
            .remove(0);
        assert!(
            sample
                .data()
                .iter()
                .chain(gradient.data().iter())
                .all(|x| x.is_finite()),
            "{name}"
        );
    }
    println!(
        "six continuous families: inverse-CDF roundtrips and pathwise density gradients verified"
    );
    Ok(())
}

fn structured_features() -> Result<()> {
    let a = Tensor::parameter(vec![0.2, -0.1, 0.4, 0.3], vec![2, 2])?;
    let operator = a.kron(&Tensor::new(vec![0.5, 1.], vec![2, 1])?)?;
    let natural = operator.logaddexp(&operator.neg()?)?;
    let bits = operator.logaddexp2(&operator.neg()?)?;
    let weight = Tensor::full(&[], 0.3, DType::F64)?;
    let blended = natural.lerp(&bits, &weight)?;
    let objective = blended
        .addcmul(&operator, &operator, 0.1)?
        .addcdiv(&operator, &operator.square()?.add_scalar(1.)?, 0.2)?
        .square()?
        .sum()?;
    let hvp = objective.hvp(
        &a,
        &Tensor::new(vec![0.1, 0.3, -0.2, 0.4], vec![2, 2])?,
        false,
    )?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));
    println!("Kronecker/log-domain/interpolation features: mixed HVP verified");
    Ok(())
}

fn main() -> Result<()> {
    robust_curve()?;
    continuous_laws()?;
    structured_features()
}
