use std::{collections::BTreeMap, rc::Rc};
use xiyiml::{
    DType, Result, Tensor,
    distributions::*,
    optim::{Adam, Optimizer},
    random::Rng,
};
fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/distribution_transforms_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (n, d) = s.split_once('|').unwrap();
            (
                n,
                d.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(name: &str, a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{name}[{i}]:{a}!={b}"
        );
    }
}
fn leaf(v: &[f64], s: &[usize]) -> Result<Tensor> {
    Tensor::parameter(v.to_vec(), s.to_vec())
}
fn seq(s: &[usize], shift: f64) -> Result<Tensor> {
    leaf(
        &(0..s.iter().product())
            .map(|i| (i % 11) as f64 * 0.07 - 0.3 + shift)
            .collect::<Vec<_>>(),
        s,
    )
}
fn check(name: &str, out: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let f = fixtures();
    close(name, &out.data(), &f[&format!("{name}.out")[..]], 2e-10);
    let gs = out
        .tanh()?
        .square()?
        .sum()?
        .gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::scalar(0.);
    for (i, g) in gs.iter().enumerate() {
        close(name, &g.data(), &f[&format!("{name}.g{i}")[..]], 3e-8);
        let d = Tensor::new(
            (0..g.numel()).map(|j| j as f64 * 0.027 + 0.19).collect(),
            g.shape(),
        )?;
        dot = dot.add(&g.mul(&d)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(name, &h.data(), &f[&format!("{name}.h{i}")[..]], 1e-7);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
fn boxed<T: Transform + 'static>(t: T) -> Rc<dyn Transform> {
    Rc::new(t)
}

#[test]
fn elementwise_transforms_inverse_jacobian_and_hvps_match_pytorch() -> Result<()> {
    let transforms: Vec<(&str, Rc<dyn Transform>)> = vec![
        ("exp", boxed(ExpTransform)),
        ("sigmoid", boxed(SigmoidTransform)),
        ("tanh", boxed(TanhTransform)),
        ("softplus", boxed(SoftplusTransform)),
        ("power", boxed(PowerTransform::new(-1.7)?)),
    ];
    for (name, t) in transforms {
        let x = leaf(
            if name == "power" {
                &[0.3, 0.8, 1.4]
            } else {
                &[-0.7, 0.2, 1.3]
            },
            &[3],
        )?;
        let y = t.forward(&x)?;
        let out = Tensor::concat(
            &[y.clone(), t.inverse(&y)?, t.log_abs_det_jacobian(&x, &y)?],
            0,
        )?;
        check(&format!("transform.{name}"), &out, &[x])?;
    }
    let x = seq(&[2, 3], 0.)?;
    let a = leaf(&[-0.2, 0.3], &[2, 1])?;
    let s = leaf(&[-1.3, 0.7, 1.7], &[1, 3])?;
    let affine = AffineTransform::new(&a, &s)?;
    let compose = ComposeTransform::new(vec![
        boxed(affine.clone()),
        boxed(TanhTransform),
        boxed(AffineTransform::new(
            &Tensor::scalar(0.2),
            &Tensor::scalar(1.3),
        )?),
    ]);
    for (name, t) in [("affine", &affine as &dyn Transform), ("compose", &compose)] {
        let y = t.forward(&x)?;
        let out = Tensor::concat(
            &[
                y.flatten()?,
                t.inverse(&y)?.flatten()?,
                t.log_abs_det_jacobian(&x, &y)?.flatten()?,
            ],
            0,
        )?;
        check(
            &format!("transform.{name}"),
            &out,
            &[x.clone(), a.clone(), s.clone()],
        )?;
    }
    Ok(())
}

#[test]
fn transformed_scalar_density_cdf_and_inverse_cdf_match_native() -> Result<()> {
    let l = leaf(&[-0.2, 0.3], &[2, 1])?;
    let s = leaf(&[0.7, 1.1, 1.4], &[1, 3])?;
    let a = leaf(&[-0.2, 0.1, 0.3], &[3])?;
    let b = leaf(&[1.2, 0.8, 1.4], &[3])?;
    let x = seq(&[4, 2, 3], 0.3)?;
    let d = TransformedDistribution::new(
        Normal::new(&l, &s)?,
        vec![boxed(TanhTransform), boxed(AffineTransform::new(&a, &b)?)],
    )?;
    assert_eq!(d.batch_shape(), [2, 3]);
    assert!(d.event_shape().is_empty());
    let inputs = [l.clone(), s.clone(), a.clone(), b.clone(), x.clone()];
    check("distribution.scalar", &d.log_prob(&x)?, &inputs)?;
    check("distribution.cdf", &d.cdf(&x)?, &inputs)?;
    let p = leaf(&[0.2, 0.5, 0.8], &[3])?;
    check("distribution.icdf", &d.icdf(&p)?, &[l, s, a, b, p])?;
    let negative = TransformedDistribution::new(
        Uniform::new(&Tensor::scalar(0.), &Tensor::scalar(1.))?,
        vec![boxed(AffineTransform::new(
            &Tensor::scalar(2.),
            &Tensor::scalar(-3.),
        )?)],
    )?;
    close(
        "decreasing CDF",
        &negative.cdf(&Tensor::scalar(0.4))?.data(),
        &[7. / 15.],
        1e-12,
    );
    let p = Tensor::new(vec![0.1, 0.7], vec![2])?;
    close(
        "decreasing ICDF",
        &negative.icdf(&p)?.data(),
        &[-0.7, 1.1],
        1e-12,
    );
    Ok(())
}

#[test]
fn vector_event_jacobians_and_affine_batch_expansion_match_native() -> Result<()> {
    let l = seq(&[2, 1, 3], 0.)?;
    let s = seq(&[1, 2, 3], 1.)?;
    let x = seq(&[4, 1, 2, 3], 1.4)?;
    let d = TransformedDistribution::new(
        Independent::new(Normal::new(&l, &s)?, 1)?,
        vec![
            boxed(AffineTransform::new(
                &Tensor::scalar(0.2),
                &Tensor::scalar(1.3),
            )?),
            boxed(ExpTransform),
        ],
    )?;
    assert_eq!(d.event_shape(), [3]);
    check("distribution.vector", &d.log_prob(&x)?, &[l, s, x])?;
    let l = seq(&[2, 3], 0.)?;
    let x = seq(&[4, 2, 3], 0.4)?;
    let d = TransformedDistribution::new(
        MultivariateNormal::from_scale_tril(&l, &Tensor::eye(3, DType::F64)?.scale(1.2)?)?,
        vec![boxed(TanhTransform)],
    )?;
    check("distribution.mvn", &d.log_prob(&x)?, &[l, x])?;
    let l = leaf(&[0.2], &[])?;
    let s = leaf(&[0.9], &[])?;
    let a = seq(&[2, 3], 0.)?;
    let b = leaf(&[0.7, 1.1, 1.4], &[3])?;
    let x = seq(&[2, 3], 0.6)?;
    let d = TransformedDistribution::new(
        Normal::new(&l, &s)?,
        vec![boxed(AffineTransform::new(&a, &b)?)],
    )?;
    assert_eq!(d.batch_shape(), [2, 3]);
    check("distribution.expand", &d.log_prob(&x)?, &[l, s, a, b, x])?;
    Ok(())
}

#[test]
fn scalar_vector_and_mvn_mixture_densities_statistics_and_hvps_match_native() -> Result<()> {
    let f = fixtures();
    let l = seq(&[2, 1, 3], 0.)?;
    let s = seq(&[1, 3], 1.)?;
    let w = seq(&[1, 4, 3], 0.)?;
    let x = seq(&[5, 1, 4], 0.6)?;
    let scalar = MixtureSameFamily::new(Categorical::from_logits(&w)?, Normal::new(&l, &s)?)?;
    assert_eq!(scalar.batch_shape(), [2, 4]);
    check(
        "mixture.cdf",
        &scalar.cdf(&x)?,
        &[l.clone(), s.clone(), w.clone(), x.clone()],
    )?;
    check("mixture.scalar", &scalar.log_prob(&x)?, &[l, s, w, x])?;
    let l = seq(&[2, 3, 2], 0.)?;
    let s = seq(&[3, 2], 1.)?;
    let w = seq(&[3], 0.)?;
    let x = seq(&[4, 2, 2], 0.6)?;
    let vector = MixtureSameFamily::new(
        Categorical::from_logits(&w)?,
        Independent::new(Normal::new(&l, &s)?, 1)?,
    )?;
    check("mixture.vector", &vector.log_prob(&x)?, &[l, s, w, x])?;
    let l = seq(&[3, 2], 0.)?;
    let w = seq(&[2, 1, 3], 0.)?;
    let x = seq(&[4, 2, 1, 2], 0.6)?;
    let mvn = MixtureSameFamily::new(
        Categorical::from_logits(&w)?,
        MultivariateNormal::from_scale_tril(&l, &Tensor::eye(2, DType::F64)?.scale(1.2)?)?,
    )?;
    check("mixture.mvn", &mvn.log_prob(&x)?, &[l, w, x])?;
    for (name, d) in [
        ("scalar", &scalar as &dyn Distribution),
        ("vector", &vector),
        ("mvn", &mvn),
    ] {
        close(
            name,
            &d.mean()?.data(),
            &f[&format!("mixture.{name}.mean")[..]],
            2e-10,
        );
        close(
            name,
            &d.variance()?.data(),
            &f[&format!("mixture.{name}.variance")[..]],
            2e-10,
        );
        assert!(!d.has_rsample());
        assert!(d.entropy().is_err());
    }
    Ok(())
}

#[test]
fn expanded_sampling_is_independent_reproducible_and_matches_mixture_moments() -> Result<()> {
    let normal = Normal::new(&Tensor::scalar(0.), &Tensor::scalar(1.))?;
    let d = TransformedDistribution::new(
        normal,
        vec![boxed(AffineTransform::new(
            &Tensor::zeros(&[2, 3])?,
            &Tensor::ones(&[3])?,
        )?)],
    )?;
    let mut rng = Rng::new(1010);
    let saved = rng.snapshot();
    let sample = d.sample(&[20000], &mut rng)?;
    rng.restore(&saved)?;
    assert_eq!(sample.data(), d.sample(&[20000], &mut rng)?.data());
    assert!(!sample.requires_grad());
    assert_eq!(sample.shape(), [20000, 2, 3]);
    assert_ne!(sample.select(1, 0)?.data(), sample.select(1, 1)?.data());
    close(
        "expanded mean",
        &sample.mean_dim(0, false)?.data(),
        &[0.; 6],
        0.04,
    );
    let d = MixtureSameFamily::new(
        Categorical::from_probs(&Tensor::new(vec![0.3, 0.7], vec![2])?)?,
        Normal::new(
            &Tensor::new(vec![-0.8, 0.6], vec![1, 2])?,
            &Tensor::new(vec![0.2, 0.3], vec![1, 2])?,
        )?,
    )?
    .expand_batch(&[2, 3])?;
    let saved = rng.snapshot();
    let sample = d.sample(&[15000], &mut rng)?;
    rng.restore(&saved)?;
    assert_eq!(sample.data(), d.sample(&[15000], &mut rng)?.data());
    assert_eq!(sample.shape(), [15000, 2, 3]);
    assert!(!sample.requires_grad());
    close(
        "mixture mean",
        &sample.mean_dim(0, false)?.data(),
        &d.mean()?.data(),
        0.025,
    );
    close(
        "mixture variance",
        &sample.var_dims(&[0], 0, false)?.data(),
        &d.variance()?.data(),
        0.035,
    );
    assert_ne!(sample.select(1, 0)?.data(), sample.select(1, 1)?.data());
    Ok(())
}

#[test]
fn saturated_tanh_joint_density_retains_preimage_gradients() -> Result<()> {
    let l = leaf(&[20.], &[])?;
    let d = TransformedDistribution::new(
        Normal::new(&l, &Tensor::scalar(0.1))?,
        vec![boxed(TanhTransform)],
    )?;
    let (y, log) = d.rsample_with_log_prob(&[8], &mut Rng::new(1011))?;
    assert!(y.data().iter().all(|&v| v == 1.));
    assert!(d.log_prob(&y).is_err());
    assert!(log.data().iter().all(|v| v.is_finite()));
    let g = log.sum()?.gradients(std::slice::from_ref(&l), None, true)?;
    close("saturated location slope", &g[0].data(), &[16.], 1e-10);
    let h = g[0].sum()?.gradients_with_zeros(&[l], None, false)?;
    assert!(h[0].data().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn density_training_learns_transformed_and_mixture_parameters() -> Result<()> {
    let mut rng = Rng::new(1012);
    let positive = Tensor::new(
        (0..96).map(|_| (0.4 + 0.3 * rng.normal()).exp()).collect(),
        vec![96],
    )?;
    let loc = leaf(&[0.], &[])?;
    let raw_scale = leaf(&[0.], &[])?;
    let mut opt = Adam::new(vec![loc.clone(), raw_scale.clone()], 0.05)?;
    let objective = || -> Result<Tensor> {
        let d = TransformedDistribution::new(
            Normal::new(&Tensor::scalar(0.), &Tensor::scalar(1.))?,
            vec![
                boxed(AffineTransform::new(&loc, &raw_scale.exp()?)?),
                boxed(ExpTransform),
            ],
        )?;
        d.log_prob(&positive)?.neg()?.mean()
    };
    let initial = objective()?.item()?;
    for _ in 0..120 {
        opt.zero_grad();
        objective()?.backward()?;
        opt.step()?;
    }
    assert!(objective()?.item()? < initial - 0.4);
    assert!((loc.item()? - 0.4).abs() < 0.15);
    assert!((raw_scale.exp()?.item()? - 0.3).abs() < 0.1);
    let x = Tensor::new(
        (0..96)
            .map(|i| {
                if i % 2 == 0 {
                    -0.8 + 0.15 * rng.normal()
                } else {
                    0.8 + 0.15 * rng.normal()
                }
            })
            .collect(),
        vec![96],
    )?;
    let loc = leaf(&[-0.4, 0.4], &[2])?;
    let scale = leaf(&[-0.4, -0.4], &[2])?;
    let logits = leaf(&[0., 0.], &[2])?;
    let mut opt = Adam::new(vec![loc.clone(), scale.clone(), logits.clone()], 0.04)?;
    let objective = || -> Result<Tensor> {
        MixtureSameFamily::new(
            Categorical::from_logits(&logits)?,
            Normal::new(&loc, &scale.exp()?)?,
        )?
        .log_prob(&x)?
        .neg()?
        .mean()
    };
    let initial = objective()?.item()?;
    for _ in 0..140 {
        opt.zero_grad();
        objective()?.backward()?;
        opt.step()?;
    }
    assert!(objective()?.item()? < initial - 0.5);
    assert!(loc.data()[0] < -0.6 && loc.data()[1] > 0.6);
    Ok(())
}

#[test]
fn f32_empty_batches_masks_and_invalid_domains_have_explicit_behavior() -> Result<()> {
    let mut rng = Rng::new(1013);
    let d = TransformedDistribution::new(
        Normal::new(
            &Tensor::full(&[0, 2], 0., DType::F32)?,
            &Tensor::full(&[2], 1., DType::F32)?,
        )?,
        vec![boxed(SigmoidTransform)],
    )?;
    let saved = rng.snapshot();
    assert_eq!(d.sample(&[3], &mut rng)?.shape(), [3, 0, 2]);
    assert_eq!(saved, rng.snapshot());
    assert_eq!(
        d.log_prob(&Tensor::full(&[3, 0, 2], 0.5, DType::F32)?)?
            .shape(),
        [3, 0, 2]
    );
    let d = MixtureSameFamily::new(
        Categorical::from_logits(&Tensor::new(vec![0., f64::NEG_INFINITY], vec![2])?)?,
        Normal::new(&Tensor::new(vec![0., 100.], vec![2])?, &Tensor::ones(&[2])?)?,
    )?;
    let sample = d.sample(&[1000], &mut rng)?;
    assert!(sample.data().iter().all(|&v| v.abs() < 6.));
    assert!(d.rsample(&[], &mut rng).is_err());
    assert!(ExpTransform.inverse(&Tensor::scalar(0.)).is_err());
    assert!(SigmoidTransform.inverse(&Tensor::scalar(1.)).is_err());
    assert!(TanhTransform.inverse(&Tensor::scalar(-1.)).is_err());
    assert!(PowerTransform::new(0.).is_err());
    assert!(AffineTransform::new(&Tensor::scalar(0.), &Tensor::scalar(0.)).is_err());
    assert!(
        TanhTransform
            .forward(&Tensor::full(&[], 0., DType::BF16)?)
            .is_err()
    );
    assert!(
        MixtureSameFamily::new(
            Categorical::from_probs(&Tensor::ones(&[2])?)?,
            Normal::new(&Tensor::zeros(&[3])?, &Tensor::ones(&[3])?)?
        )
        .is_err()
    );
    let base = Independent::new(Normal::new(&Tensor::zeros(&[1])?, &Tensor::ones(&[1])?)?, 1)?;
    assert!(
        TransformedDistribution::new(
            base,
            vec![boxed(AffineTransform::new(
                &Tensor::zeros(&[3])?,
                &Tensor::ones(&[3])?
            )?)]
        )
        .is_err()
    );
    let loc = Tensor::new_with_dtype(vec![0.1, 0.2, 0.3, 0.4], vec![2, 2], DType::F32)?
        .transpose(0, 1)?;
    loc.set_requires_grad(true)?;
    let d = TransformedDistribution::new(
        Normal::new(&loc, &Tensor::full(&[], 0.8, DType::F32)?)?,
        vec![
            boxed(TanhTransform),
            boxed(AffineTransform::new(
                &Tensor::full(&[], 0.2, DType::F32)?,
                &Tensor::full(&[], 1.4, DType::F32)?,
            )?),
        ],
    )?;
    let x = Tensor::full(&[2, 2], 0.3, DType::F32)?;
    let out = d.log_prob(&x)?;
    assert_eq!(out.dtype(), DType::F32);
    let h = out
        .sum()?
        .hvp(&loc, &Tensor::full(&[2, 2], 1., DType::F32)?, false)?;
    assert_eq!(h.dtype(), DType::F32);
    assert!(h.data().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn all_expandable_families_preserve_event_shape_and_generate_fresh_batch_noise() -> Result<()> {
    let scalar = Tensor::scalar(0.3);
    let one = Tensor::scalar(1.);
    let vector = Tensor::new(vec![0.2, 0.8], vec![2])?;
    let families: Vec<Box<dyn Distribution>> = vec![
        Box::new(Normal::new(&scalar, &one)?.expand_batch(&[2, 3])?),
        Box::new(Uniform::new(&Tensor::scalar(0.), &one)?.expand_batch(&[2, 3])?),
        Box::new(Bernoulli::from_probs(&scalar)?.expand_batch(&[2, 3])?),
        Box::new(Categorical::from_probs(&vector)?.expand_batch(&[2, 3])?),
        Box::new(OneHotCategorical::from_probs(&vector)?.expand_batch(&[2, 3])?),
        Box::new(Exponential::new(&one)?.expand_batch(&[2, 3])?),
        Box::new(Laplace::new(&scalar, &one)?.expand_batch(&[2, 3])?),
        Box::new(LogNormal::new(&scalar, &one)?.expand_batch(&[2, 3])?),
        Box::new(Gamma::new(&one, &one)?.expand_batch(&[2, 3])?),
        Box::new(Beta::new(&one, &one)?.expand_batch(&[2, 3])?),
        Box::new(Dirichlet::new(&vector)?.expand_batch(&[2, 3])?),
        Box::new(
            MultivariateNormal::new(&vector, &Tensor::eye(2, DType::F64)?)?
                .expand_batch(&[2, 3])?,
        ),
        Box::new(
            LowRankMultivariateNormal::new(
                &vector,
                &Tensor::zeros(&[2, 1])?,
                &Tensor::ones(&[2])?,
            )?
            .expand_batch(&[2, 3])?,
        ),
        Box::new(Independent::new(Normal::new(&vector, &one)?, 1)?.expand_batch(&[2, 3])?),
    ];
    let mut rng = Rng::new(1014);
    for d in families {
        assert_eq!(d.batch_shape(), [2, 3]);
        let mut shape = vec![4, 2, 3];
        shape.extend(d.event_shape());
        let sample = d.sample(&[4], &mut rng)?;
        assert_eq!(sample.shape(), shape);
        assert!(!sample.requires_grad());
        assert_eq!(d.log_prob(&sample)?.shape(), [4, 2, 3]);
    }
    Ok(())
}
