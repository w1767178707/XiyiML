//! Matrix optimizers on orthogonal features, diagnostics and stable number tools.
use xiyiml::{
    DType, Result, Tensor, checkpoint, linalg, loss,
    nn::{Linear, Module},
    optim::{Adafactor, Muon, MuonConfig, Optimizer},
    random::Rng,
    special,
};

fn make_optimizer(muon: bool, model: &Linear) -> Result<Box<dyn Optimizer>> {
    if muon {
        Ok(Box::new(Muon::with_config(
            model.parameters(),
            MuonConfig {
                learning_rate: 0.03,
                weight_decay: 0.,
                ..Default::default()
            },
        )?))
    } else {
        Ok(Box::new(Adafactor::new(model.parameters(), 0.1)?))
    }
}
fn update(model: &Linear, optimizer: &mut dyn Optimizer, x: &Tensor, y: &Tensor) -> Result<()> {
    optimizer.zero_grad();
    loss::mse(&model.forward(x)?, y)?.backward()?;
    optimizer.step()
}
fn orthogonal_training() -> Result<()> {
    let points = Tensor::linspace(-0.8, 0.8, 64, DType::F64)?;
    let basis = Tensor::stack(
        &(0..6)
            .map(|n| special::legendre_polynomial_p(&points, n))
            .collect::<Result<Vec<_>>>()?,
        1,
    )?;
    let packed = linalg::geqrf(&basis)?;
    let q = linalg::householder_product(&packed.reflectors, &packed.tau)?;
    let error = q
        .transpose(0, 1)?
        .matmul(&q)?
        .sub(&Tensor::eye(6, DType::F64)?)?
        .abs()?
        .sum()?
        .item()?;
    assert!(error < 1e-11);
    let rotated = linalg::ormqr(&packed.reflectors, &packed.tau, &basis, true, true)?;
    assert!(rotated.narrow(0, 6, 58)?.abs()?.sum()?.item()? < 1e-10);
    let features = q.scale(8.)?;
    let target = features.matmul(&Tensor::new(
        vec![0.3, 0.7, -0.2, 0.1, 0.05, -0.03],
        vec![6, 1],
    )?)?;
    for muon in [false, true] {
        let name = if muon { "Muon" } else { "Adafactor" };
        let model = Linear::new(6, 1, false, &mut Rng::new(1414))?;
        let mut optimizer = make_optimizer(muon, &model)?;
        let before = loss::mse(&model.forward(&features)?, &target)?.item()?;
        for step in 0..400 {
            if step > 0 && step % 100 == 0 {
                optimizer.set_learning_rate(optimizer.learning_rate() * 0.2)?;
            }
            update(&model, optimizer.as_mut(), &features, &target)?;
        }
        let after = loss::mse(&model.forward(&features)?, &target)?.item()?;
        assert!(
            after < 1e-4 && after < before * 0.01,
            "{name}: {before} -> {after}"
        );
        std::fs::create_dir_all("artifacts")?;
        let path = format!("artifacts/geometry-{name}.safetensors");
        checkpoint::save_training_checkpoint(&path, &model, optimizer.as_ref())?;
        let restored = Linear::new(6, 1, false, &mut Rng::new(1))?;
        let mut resumed = make_optimizer(muon, &restored)?;
        checkpoint::load_training_checkpoint(&path, &restored, resumed.as_mut())?;
        assert_eq!(model.weight.data(), restored.weight.data());
        assert_eq!(optimizer.state_dict(), resumed.state_dict());
        update(&model, optimizer.as_mut(), &features, &target)?;
        update(&restored, resumed.as_mut(), &features, &target)?;
        assert_eq!(model.weight.data(), restored.weight.data());
        assert_eq!(optimizer.state_dict(), resumed.state_dict());
        println!(
            "{name} orthogonal regression: MSE {before:.3e} -> {after:.3e}; next update after restore identical"
        );
    }
    Ok(())
}
fn diagnostics_and_bessel() -> Result<()> {
    let a = Tensor::parameter(vec![2., 0.2, 0.2, 1.5], vec![2, 2])?;
    let b = Tensor::new(vec![1., -0.3], vec![2, 1])?;
    let solved = linalg::solve_ex(&a, &b, true, false)?;
    let inverse = linalg::inv_ex(&a, false)?;
    let cholesky = linalg::cholesky_ex(&a, false, false)?;
    for info in [&solved.info, &inverse.info, &cholesky.info] {
        assert_eq!(info.data_i64()?, vec![0]);
    }
    let objective = solved
        .result
        .square()?
        .sum()?
        .add(&inverse.result.square()?.sum()?)?
        .add(&cholesky.result.square()?.sum()?)?;
    let hvp = objective.hvp(
        &a,
        &Tensor::new(vec![0.2, -0.1, 0.3, 0.4], vec![2, 2])?,
        false,
    )?;
    assert!(hvp.data().iter().all(|v| v.is_finite()));
    let singular = Tensor::parameter(vec![0.; 4], vec![2, 2])?;
    let failed = linalg::inv_ex(&singular, false)?;
    assert!(failed.info.data_i64()?[0] > 0);
    assert!(failed.result.requires_grad());
    assert!(failed.result.sum()?.backward().is_err());
    let k = Tensor::parameter(vec![0.2, 0.8, 2., 8.], vec![4])?;
    let log_normalizer = special::i0e(&k)?.log()?.add(&k.abs()?)?;
    let ratio = special::i1e(&k)?.div(&special::i0e(&k)?)?;
    assert!(
        ratio
            .sub(&special::i1(&k)?.div(&special::i0(&k)?)?)?
            .abs()?
            .sum()?
            .item()?
            < 1e-12
    );
    let energy = log_normalizer.sub(&k.scale(0.7)?)?.sum()?;
    assert!(
        energy
            .hvp(&k, &Tensor::full(&[4], 0.3, DType::F64)?, false)?
            .data()
            .iter()
            .all(|x| x.is_finite())
    );
    assert!(
        special::i0e(&Tensor::new(vec![1000.], vec![])?)?
            .log()?
            .add_scalar(1000.)?
            .item()?
            .is_finite()
    );
    let x = Tensor::new(vec![-0.4, 0., 0.6], vec![3])?;
    for polynomial in [
        special::chebyshev_polynomial_t,
        special::chebyshev_polynomial_u,
        special::chebyshev_polynomial_v,
        special::chebyshev_polynomial_w,
        special::hermite_polynomial_h,
        special::hermite_polynomial_he,
        special::laguerre_polynomial_l,
        special::legendre_polynomial_p,
    ] {
        assert!(polynomial(&x, 4)?.data().iter().all(|x| x.is_finite()));
    }
    println!("diagnostics, reflector geometry and Bessel/polynomial HVPs verified");
    Ok(())
}
fn representation_tools() -> Result<()> {
    let x = Tensor::parameter(vec![-2.3, 0.125, 1.7, 123.], vec![2, 2])?;
    let (mantissa, exponent) = x.frexp()?;
    assert_eq!(mantissa.ldexp(&exponent)?.data(), x.data());
    let divisor = Tensor::new(vec![0.7, -1.2], vec![1, 2])?;
    let local = x
        .remainder(&divisor)?
        .square()?
        .sum()?
        .add(&x.fmod(&divisor)?.square()?.sum()?)?;
    assert!(
        local
            .hvp(&x, &Tensor::full(&[2, 2], 0.2, DType::F64)?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    let sign = x.signbit()?;
    let magnitude = x.copysign(&Tensor::full(&[], 1., DType::F64)?)?;
    assert_eq!(magnitude.data(), x.abs()?.data());
    assert_eq!(sign.data_bool()?, vec![true, false, false, false]);
    let quotient = x.detach().floor_divide(&divisor)?;
    assert_eq!(quotient.shape(), [2, 2]);
    assert_eq!(x.frac()?.add(&x.trunc()?)?.data(), x.data());
    assert_eq!(x.round_decimals(1)?.shape(), x.shape());
    let above = x
        .detach()
        .nextafter(&Tensor::full(&[], f64::INFINITY, DType::F64)?)?;
    assert!(above.data().iter().zip(x.data()).all(|(a, b)| *a > b));
    println!(
        "binary decomposition/reconstruction, remainder HVPs and representable neighbors verified"
    );
    Ok(())
}
fn main() -> Result<()> {
    orthogonal_training()?;
    diagnostics_and_bessel()?;
    representation_tools()
}
