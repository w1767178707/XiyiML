use std::collections::HashMap;
use xiyiml::{DType, Result, Tensor, distributions::*, random::Rng};
fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/distributions_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (name, values) = l.split_once('=').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|v| !v.is_empty())
                    .map(|v| v.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            a == b || a.is_nan() && b.is_nan() || (a - b).abs() <= tol * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn leaf(data: &[f64], shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(data.to_vec(), shape.to_vec())
}
fn check(name: &str, inputs: &[Tensor], out: Tensor) -> Result<()> {
    let f = fixtures();
    close(&out.data(), &f[&*format!("{name}.value")], 4e-11);
    let loss = out.tanh()?.square()?.sum()?;
    let gs = loss.gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, g) in gs.iter().enumerate() {
        close(&g.data(), &f[&*format!("{name}.grad{i}")], 1e-8);
        let direction = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| j as f64 * 0.07 + 0.13).collect(),
            g.shape(),
            g.dtype(),
        )?;
        dot = dot.add(&g.mul(&direction)?.sum()?)?;
    }
    let hs = dot.gradients_with_zeros(inputs, None, false)?;
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &f[&*format!("{name}.hvp{i}")], 2e-8);
    }
    Ok(())
}
fn scalar_case(name: &str) -> Result<()> {
    let a = if name == "exponential" {
        leaf(&[0.8, 1.6], &[2, 1])?
    } else if name == "uniform" {
        leaf(&[-1., -0.5], &[2, 1])?
    } else {
        leaf(&[-0.4, 0.7], &[2, 1])?
    };
    let b = if name == "uniform" {
        leaf(&[2., 2.5, 3.], &[1, 3])?
    } else {
        leaf(&[0.8, 1.2, 1.7], &[1, 3])?
    };
    let x = leaf(&[0.2, 0.6, 1.1, 0.8, 1.3, 2.1], &[2, 3])?;
    let d: Box<dyn Distribution> = match name {
        "normal" => Box::new(Normal::new(&a, &b)?),
        "uniform" => Box::new(Uniform::new(&a, &b)?),
        "laplace" => Box::new(Laplace::new(&a, &b)?),
        "lognormal" => Box::new(LogNormal::new(&a, &b)?),
        "exponential" => Box::new(Exponential::new(&a)?),
        _ => unreachable!(),
    };
    let mut inputs = vec![a.clone()];
    if name != "exponential" {
        inputs.push(b.clone());
    }
    inputs.push(x.clone());
    check(&format!("{name}.log_prob"), &inputs, d.log_prob(&x)?)?;
    let f = fixtures();
    close(&d.mean()?.data(), &f[&*format!("{name}.mean")], 1e-11);
    close(
        &d.variance()?.data(),
        &f[&*format!("{name}.variance")],
        1e-11,
    );
    close(&d.entropy()?.data(), &f[&*format!("{name}.entropy")], 1e-11);
    if name != "laplace" {
        check(&format!("{name}.cdf"), &inputs, d.cdf(&x)?)?;
    }
    let p = leaf(&[0.1, 0.4, 0.8], &[1, 3])?;
    inputs.pop();
    inputs.push(p.clone());
    check(&format!("{name}.icdf"), &inputs, d.icdf(&p)?)?;
    inputs.pop();
    let qa = a.scale(0.3)?.add(&Tensor::scalar(0.4))?;
    let qb = b.scale(1.3)?;
    let kl = match name {
        "normal" => kl_divergence(&Normal::new(&a, &b)?, &Normal::new(&qa, &qb)?)?,
        "uniform" => kl_divergence(
            &Uniform::new(&a, &b)?,
            &Uniform::new(&a.add(&Tensor::scalar(-0.4))?, &qb)?,
        )?,
        "laplace" => kl_divergence(&Laplace::new(&a, &b)?, &Laplace::new(&qa, &qb)?)?,
        "lognormal" => kl_divergence(&LogNormal::new(&a, &b)?, &LogNormal::new(&qa, &qb)?)?,
        "exponential" => kl_divergence(
            &Exponential::new(&a)?,
            &Exponential::new(&a.scale(1.3)?.add(&Tensor::scalar(0.2))?)?,
        )?,
        _ => unreachable!(),
    };
    check(&format!("{name}.kl"), &inputs, kl)
}
#[test]
fn continuous_densities_cdfs_kl_and_hvps_match_pytorch() -> Result<()> {
    for name in ["normal", "uniform", "laplace", "lognormal", "exponential"] {
        scalar_case(name)?;
    }
    Ok(())
}
#[test]
fn discrete_probs_and_logits_match_pytorch_including_hvps() -> Result<()> {
    let f = fixtures();
    for mode in ["probs", "logits"] {
        let p = if mode == "probs" {
            leaf(&[0.2, 0.7, 0.4, 0.6, 0.3, 0.8], &[2, 3])?
        } else {
            leaf(&[-2., 0.4, 1.2, 0.7, -1.8, 0.2], &[2, 3])?
        };
        let d = if mode == "probs" {
            Bernoulli::from_probs(&p)?
        } else {
            Bernoulli::from_logits(&p)?
        };
        let x = Tensor::new(vec![0., 1., 1., 1., 0., 1.], vec![2, 3])?;
        check(
            &format!("bernoulli.{mode}"),
            std::slice::from_ref(&p),
            d.log_prob(&x)?.add(&d.entropy()?)?,
        )?;
        let q = Bernoulli::from_logits(&p.scale(0.7)?.add(&Tensor::scalar(0.3))?)?;
        check(
            &format!("bernoulli.kl.{mode}"),
            std::slice::from_ref(&p),
            kl_divergence(&d, &q)?,
        )?;
        close(
            &d.mean()?.data(),
            &f[&*format!("bernoulli.mean.{mode}")],
            1e-12,
        );
        close(
            &d.variance()?.data(),
            &f[&*format!("bernoulli.variance.{mode}")],
            1e-12,
        );
        let d = if mode == "probs" {
            Categorical::from_probs(&p)?
        } else {
            Categorical::from_logits(&p)?
        };
        let x = Tensor::from_i64(vec![0, 2, 1, 1, 2, 0], vec![3, 2])?;
        check(
            &format!("categorical.{mode}"),
            std::slice::from_ref(&p),
            d.log_prob(&x)?.add(&d.entropy()?)?,
        )?;
        let q = Categorical::from_logits(&p.scale(0.7)?.add(&Tensor::scalar(0.3))?)?;
        check(
            &format!("categorical.kl.{mode}"),
            std::slice::from_ref(&p),
            kl_divergence(&d, &q)?,
        )?;
        let oh = if mode == "probs" {
            OneHotCategorical::from_probs(&p)?
        } else {
            OneHotCategorical::from_logits(&p)?
        };
        let mut data = vec![0.; 18];
        for (row, i) in x.data_i64()?.into_iter().enumerate() {
            data[row * 3 + i as usize] = 1.;
        }
        let x = Tensor::new(data, vec![3, 2, 3])?;
        check(
            &format!("onehot.{mode}"),
            std::slice::from_ref(&p),
            oh.log_prob(&x)?.add(&oh.entropy()?)?,
        )?;
        close(
            &oh.mean()?.data(),
            &f[&*format!("onehot.mean.{mode}")],
            1e-12,
        );
        close(
            &oh.variance()?.data(),
            &f[&*format!("onehot.variance.{mode}")],
            1e-12,
        );
    }
    Ok(())
}
#[test]
fn independent_reinterprets_batch_axes_and_preserves_gradients() -> Result<()> {
    let a = leaf(&[0.2, 0.4, 0.7, 0.9, -0.4, -0.3], &[2, 3])?;
    let b = leaf(&[0.8, 1.2, 1.5], &[3])?;
    let x = leaf(
        &[0.3, 0.8, -0.1, 0.2, 0.5, 0.7, 0.5, 0.4, 0.6, 0.8, 0.7, -0.6],
        &[2, 2, 3],
    )?;
    let d = Independent::new(Normal::new(&a, &b)?, 1)?;
    assert_eq!(d.batch_shape(), vec![2]);
    assert_eq!(d.event_shape(), vec![3]);
    assert!(d.has_rsample());
    check(
        "independent",
        &[a.clone(), b.clone(), x.clone()],
        d.log_prob(&x)?.add(&d.entropy()?)?,
    )?;
    let q = Independent::new(Normal::new(&a.scale(0.7)?, &b.scale(1.2)?)?, 1)?;
    let manual = kl_divergence(d.base_distribution(), q.base_distribution())?.sum_dim(-1, false)?;
    close(&kl_divergence(&d, &q)?.data(), &manual.data(), 1e-12);
    assert!(d.log_prob(&Tensor::zeros(&[3, 2])?).is_err());
    assert_eq!(d.sample(&[4], &mut Rng::new(4))?.shape(), vec![4, 2, 3]);
    assert!(Independent::new(Normal::new(&a, &b)?, 3).is_err());
    Ok(())
}
#[test]
fn samples_use_explicit_reproducible_rng_and_rsamples_keep_parameter_gradients() -> Result<()> {
    let loc = leaf(&[0.2, -0.7], &[2])?;
    let scale = leaf(&[0.8, 1.3], &[2])?;
    let normal = Normal::new(&loc, &scale)?;
    let mut rng = Rng::new(52);
    let sampled = normal.sample(&[5], &mut rng)?;
    assert!(!sampled.requires_grad());
    let state = rng.snapshot();
    let next = normal.sample(&[7], &mut rng)?;
    rng.restore(&state)?;
    close(&next.data(), &normal.sample(&[7], &mut rng)?.data(), 0.);
    let mut rng = Rng::new(22);
    let out = normal.rsample(&[4, 3], &mut rng)?;
    assert_eq!(out.shape(), vec![4, 3, 2]);
    assert!(out.requires_grad());
    let eps = Normal::new(&Tensor::zeros(&[2])?, &Tensor::ones(&[2])?)?
        .sample(&[4, 3], &mut Rng::new(22))?;
    let gs = out
        .sum()?
        .gradients(&[loc.clone(), scale.clone()], None, true)?;
    close(&gs[0].data(), &[12., 12.], 0.);
    close(&gs[1].data(), &eps.sum_dims(&[0, 1], false)?.data(), 1e-12);
    let uniform = Uniform::new(&loc, &loc.add(&scale)?)?;
    let exp = Exponential::new(&scale)?;
    let lap = Laplace::new(&loc, &scale)?;
    let log = LogNormal::new(&loc, &scale)?;
    for d in [&uniform as &dyn Distribution, &exp, &lap, &log] {
        assert!(d.rsample(&[3], &mut Rng::new(8))?.requires_grad());
        assert!(!d.sample(&[3], &mut Rng::new(8))?.requires_grad());
    }
    assert!(loc.grad().is_none());
    assert!(scale.grad().is_none());
    Ok(())
}
#[test]
fn sample_moments_and_discrete_frequencies_are_correct() -> Result<()> {
    let mut rng = Rng::new(817);
    let a = Tensor::scalar(0.7);
    let b = Tensor::scalar(1.3);
    let distributions: Vec<Box<dyn Distribution>> = vec![
        Box::new(Normal::new(&a, &b)?),
        Box::new(Uniform::new(&a, &Tensor::scalar(2.))?),
        Box::new(Exponential::new(&b)?),
        Box::new(Laplace::new(&a, &b)?),
        Box::new(LogNormal::new(&a.scale(0.1)?, &b.scale(0.2)?)?),
    ];
    for d in distributions {
        let x = d.sample(&[60_000], &mut rng)?;
        close(&x.mean()?.data(), &d.mean()?.data(), 0.015);
        close(
            &x.var_dims(&[0], 0, false)?.data(),
            &d.variance()?.data(),
            0.035,
        );
    }
    let probs = Tensor::new(vec![0., 0.2, 0.8], vec![3])?;
    let cat = Categorical::from_probs(&probs)?;
    let sample = cat.sample(&[40_000], &mut rng)?;
    assert_eq!(sample.dtype(), DType::I64);
    let mut counts = [0.; 3];
    for i in sample.data_i64()? {
        counts[i as usize] += 1. / 40_000.;
    }
    close(&counts, &[0., 0.2, 0.8], 0.01);
    let bern = Bernoulli::from_probs(&Tensor::new(vec![0., 0.3, 1.], vec![3])?)?;
    close(
        &bern.sample(&[40_000], &mut rng)?.mean_dim(0, false)?.data(),
        &[0., 0.3, 1.],
        0.01,
    );
    let oh = OneHotCategorical::from_probs(&probs)?;
    let samples = oh.sample(&[8], &mut rng)?;
    close(&samples.sum_dim(-1, false)?.data(), &[1.; 8], 0.);
    Ok(())
}
#[test]
fn probability_endpoints_and_support_validation_are_explicit() -> Result<()> {
    let p = Tensor::new(vec![0., 1., 0.3], vec![3])?;
    let d = Bernoulli::from_probs(&p)?;
    assert!(
        d.log_prob(&Tensor::new(vec![0., 1., 1.], vec![3])?)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    close(&kl_divergence(&d, &d)?.data(), &[0.; 3], 0.);
    let c = Categorical::from_probs(&Tensor::new(vec![0., 1., 0.], vec![3])?)?;
    close(&kl_divergence(&c, &c)?.data(), &[0.], 0.);
    assert!(
        kl_divergence(
            &c,
            &Categorical::from_probs(&Tensor::new(vec![1., 0., 0.], vec![3])?)?
        )?
        .item()?
        .is_infinite()
    );
    assert_eq!(d.enumerate_support(true)?.shape(), vec![2, 3]);
    assert_eq!(d.enumerate_support(false)?.shape(), vec![2, 1]);
    assert_eq!(c.enumerate_support(true)?.data_i64()?, vec![0, 1, 2]);
    assert_eq!(
        OneHotCategorical::from_probs(c.probs())?
            .enumerate_support(true)?
            .shape(),
        vec![3, 3]
    );
    assert!(c.log_prob(&Tensor::from_i64(vec![3], vec![1])?).is_err());
    assert!(c.log_prob(&Tensor::scalar(0.5)).is_err());
    assert!(d.log_prob(&Tensor::scalar(0.3)).is_err());
    assert!(d.rsample(&[], &mut Rng::new(1)).is_err());
    let u = Uniform::new(&Tensor::scalar(-1.), &Tensor::scalar(1.))?;
    assert_eq!(u.log_prob(&Tensor::scalar(1.))?.item()?, f64::NEG_INFINITY);
    assert!(u.log_prob(&Tensor::scalar(1.1)).is_err());
    let normal = Normal::new(&Tensor::scalar(0.), &Tensor::scalar(1.))?;
    let q = Tensor::new(vec![0., 1.], vec![2])?;
    assert_eq!(
        normal.icdf(&q)?.data(),
        vec![f64::NEG_INFINITY, f64::INFINITY]
    );
    assert!(normal.icdf(&Tensor::scalar(-0.1)).is_err());
    assert!(Normal::new(&p, &Tensor::scalar(0.)).is_err());
    assert!(Categorical::from_probs(&Tensor::zeros(&[2, 3])?).is_err());
    assert!(Bernoulli::from_probs(&Tensor::scalar(1.1)).is_err());
    Ok(())
}
#[test]
fn f32_strides_empty_shapes_and_invalid_sample_shapes_are_supported() -> Result<()> {
    assert!(
        Uniform::new(
            &Tensor::full(&[], -3e38, DType::F32)?,
            &Tensor::full(&[], 3e38, DType::F32)?
        )
        .is_err()
    );
    let loc = Tensor::new_with_dtype(vec![0.2, 0.4, 0.6, 0.8, 1., 1.2], vec![2, 3], DType::F32)?
        .transpose(0, 1)?;
    let scale = Tensor::full(&[1, 2], 0.7, DType::F32)?;
    let d = Normal::new(&loc, &scale)?;
    assert_eq!(d.log_prob(&loc)?.dtype(), DType::F32);
    assert_eq!(d.sample(&[2], &mut Rng::new(1))?.shape(), vec![2, 3, 2]);
    assert_eq!(d.expand(&[5, 3, 2])?.batch_shape(), vec![5, 3, 2]);
    let empty = Normal::new(&Tensor::zeros(&[0, 3])?, &Tensor::ones(&[3])?)?;
    let mut rng = Rng::new(9);
    let before = rng.snapshot();
    assert_eq!(empty.rsample(&[2], &mut rng)?.shape(), vec![2, 0, 3]);
    assert_eq!(before, rng.snapshot());
    assert!(d.sample(&[usize::MAX, 2], &mut rng).is_err());
    assert_eq!(before, rng.snapshot());
    assert!(Normal::new(&Tensor::scalar(0.), &scale).is_err());
    Ok(())
}

#[test]
fn concentration_families_match_pytorch_density_entropy_kl_and_hvps() -> Result<()> {
    let f = fixtures();
    for name in ["gamma", "beta"] {
        let a = leaf(&[0.7, 2.4], &[2, 1])?;
        let b = leaf(&[0.8, 1.4, 2.3], &[1, 3])?;
        let x = if name == "gamma" {
            leaf(&[0.2, 0.6, 1.1, 0.8, 1.3, 2.1], &[2, 3])?
        } else {
            leaf(&[0.1, 0.3, 0.6, 0.8, 0.2, 0.7], &[2, 3])?
        };
        let qa = a.scale(0.6)?.add_scalar(0.4)?;
        let qb = b.scale(1.2)?.add_scalar(0.3)?;
        let (d, kl): (Box<dyn Distribution>, Tensor) = if name == "gamma" {
            let d = Gamma::new(&a, &b)?;
            let kl = kl_divergence(&d, &Gamma::new(&qa, &qb)?)?;
            (Box::new(d), kl)
        } else {
            let d = Beta::new(&a, &b)?;
            let kl = kl_divergence(&d, &Beta::new(&qa, &qb)?)?;
            (Box::new(d), kl)
        };
        check(
            &format!("{name}.density"),
            &[a.clone(), b.clone(), x.clone()],
            d.log_prob(&x)?.add(&d.entropy()?)?,
        )?;
        check(&format!("{name}.kl"), &[a, b], kl)?;
        close(&d.mean()?.data(), &f[&*format!("{name}.mean")], 1e-11);
        close(
            &d.variance()?.data(),
            &f[&*format!("{name}.variance")],
            1e-11,
        );
    }
    let a = leaf(&[0.7, 1.3, 2.2, 1.5, 0.8, 3.2], &[2, 3])?;
    let x = leaf(
        &[0.2, 0.3, 0.5, 0.4, 0.1, 0.5, 0.1, 0.2, 0.7, 0.5, 0.3, 0.2],
        &[2, 2, 3],
    )?;
    let d = Dirichlet::new(&a)?;
    assert_eq!(d.batch_shape(), vec![2]);
    assert_eq!(d.event_shape(), vec![3]);
    check(
        "dirichlet.density",
        &[a.clone(), x.clone()],
        d.log_prob(&x)?.add(&d.entropy()?)?,
    )?;
    check(
        "dirichlet.kl",
        std::slice::from_ref(&a),
        kl_divergence(&d, &Dirichlet::new(&a.scale(0.6)?.add_scalar(0.4)?)?)?,
    )?;
    close(&d.mean()?.data(), &f["dirichlet.mean"], 1e-11);
    close(&d.variance()?.data(), &f["dirichlet.variance"], 1e-11);
    Ok(())
}
#[test]
fn concentration_sampling_matches_moments_and_is_not_silently_reparameterized() -> Result<()> {
    let a = leaf(&[0.2, 2., 20.], &[3])?;
    let b = Tensor::new(vec![0.8, 1.3, 3.], vec![3])?;
    let gamma = Gamma::new(&a, &b)?;
    let beta = Beta::new(&a, &b)?;
    let dir = Dirichlet::new(&a)?;
    let mut rng = Rng::new(724);
    for d in [&gamma as &dyn Distribution, &beta, &dir] {
        assert!(!d.has_rsample());
        assert!(d.rsample(&[], &mut rng).is_err());
        let samples = d.sample(&[40_000], &mut rng)?;
        assert!(!samples.requires_grad());
        close(
            &samples.mean_dim(0, false)?.data(),
            &d.mean()?.data(),
            0.025,
        );
        close(
            &samples.var_dims(&[0], 0, false)?.data(),
            &d.variance()?.data(),
            0.045,
        );
    }
    let samples = dir.sample(&[7], &mut rng)?;
    close(&samples.sum_dim(-1, false)?.data(), &[1.; 7], 1e-12);
    let state = rng.snapshot();
    let samples = gamma.sample(&[3], &mut rng)?;
    rng.restore(&state)?;
    close(&samples.data(), &gamma.sample(&[3], &mut rng)?.data(), 0.);
    assert!(a.grad().is_none());
    let f32a = a.to_dtype(DType::F32)?;
    let f32sample = Dirichlet::new(&f32a)?.sample(&[11], &mut rng)?;
    assert_eq!(f32sample.dtype(), DType::F32);
    close(&f32sample.sum_dim(-1, false)?.data(), &[1.; 11], 1e-6);
    Ok(())
}
#[test]
fn concentration_support_boundaries_and_empty_batches_are_explicit() -> Result<()> {
    let one = Tensor::scalar(1.);
    assert_eq!(
        Gamma::new(&Tensor::scalar(1e-320), &Tensor::scalar(1e308))?
            .sample(&[], &mut Rng::new(4))?
            .item()?,
        f64::MIN_POSITIVE
    );
    close(
        &Gamma::new(&one, &one)?
            .log_prob(&Tensor::scalar(0.))?
            .data(),
        &[0.],
        1e-14,
    );
    close(
        &Beta::new(&one, &one)?
            .log_prob(&Tensor::new(vec![0., 1.], vec![2])?)?
            .data(),
        &[0., 0.],
        1e-14,
    );
    close(
        &Dirichlet::new(&Tensor::ones(&[3])?)?
            .log_prob(&Tensor::new(vec![0., 0., 1.], vec![3])?)?
            .data(),
        &[2f64.ln()],
        1e-12,
    );
    assert!(
        Gamma::new(&one, &one)?
            .log_prob(&Tensor::scalar(-0.1))
            .is_err()
    );
    assert!(
        Beta::new(&one, &one)?
            .log_prob(&Tensor::scalar(1.1))
            .is_err()
    );
    assert!(
        Dirichlet::new(&Tensor::ones(&[3])?)?
            .log_prob(&Tensor::new(vec![0.2, 0.3, 0.6], vec![3])?)
            .is_err()
    );
    assert!(Gamma::new(&Tensor::scalar(0.), &one).is_err());
    assert!(Dirichlet::new(&Tensor::scalar(1.)).is_err());
    let dir = Dirichlet::new(&Tensor::ones(&[0, 3])?)?;
    let mut rng = Rng::new(42);
    let state = rng.snapshot();
    assert_eq!(dir.sample(&[4], &mut rng)?.shape(), vec![4, 0, 3]);
    assert_eq!(state, rng.snapshot());
    let d = Dirichlet::new(&Tensor::new(vec![1e-320, 1e-320], vec![2])?)?;
    assert!(d.sample(&[], &mut rng).is_err());
    Ok(())
}

#[test]
fn masked_categorical_logits_keep_entropy_kl_and_hvps_finite() -> Result<()> {
    let p = leaf(
        &[-2., f64::NEG_INFINITY, 0.8, f64::NEG_INFINITY, 0.4, -0.3],
        &[2, 3],
    )?;
    let d = Categorical::from_logits(&p)?;
    let q = Categorical::from_logits(&p.scale(0.6)?.add_scalar(0.4)?)?;
    let x = Tensor::from_i64(vec![0, 1, 2, 2], vec![2, 2])?;
    check(
        "categorical.masked",
        std::slice::from_ref(&p),
        d.log_prob(&x)?.add(&d.entropy()?)?,
    )?;
    check(
        "categorical.masked_kl",
        std::slice::from_ref(&p),
        kl_divergence(&d, &q)?,
    )?;
    let oh = OneHotCategorical::from_logits(&p)?;
    let values = Tensor::new(
        vec![1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.],
        vec![2, 2, 3],
    )?;
    check(
        "onehot.masked",
        std::slice::from_ref(&p),
        oh.log_prob(&values)?.add(&oh.entropy()?)?,
    )?;
    for d in [&d as &dyn Distribution, &oh] {
        assert!(d.entropy()?.data().iter().all(|v| v.is_finite()));
    }
    let sample = d.sample(&[4000], &mut Rng::new(53))?;
    for row in sample.data_i64()?.as_chunks::<2>().0 {
        assert_ne!(row[0], 1);
        assert_ne!(row[1], 0);
    }
    assert!(
        Categorical::from_logits(&Tensor::new(
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![2]
        )?)
        .is_err()
    );
    assert!(Categorical::from_logits(&Tensor::new(vec![1., f64::INFINITY], vec![2])?).is_err());
    assert!(Categorical::from_logits(&Tensor::new(vec![1., f64::NAN], vec![2])?).is_err());
    let impossible = Tensor::from_i64(vec![1, 0], vec![2])?;
    assert_eq!(d.log_prob(&impossible)?.data(), vec![f64::NEG_INFINITY; 2]);
    Ok(())
}
