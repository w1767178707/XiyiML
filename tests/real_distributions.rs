use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    distributions::{
        Categorical, Cauchy, Distribution, ExpandableDistribution, Gumbel, HalfCauchy, HalfNormal,
        KlDivergence, Kumaraswamy, MixtureSameFamily, Weibull,
    },
    optim::{Adam, Optimizer},
    random::Rng,
};

fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/real_distributions_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (key, values) = s.split_once('|').unwrap();
            (
                key,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() < tol * (1. + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}
fn parameter(values: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(values, shape.to_vec(), dtype)?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn check(name: &str, y: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let refs = fixture();
    let tol = if y.dtype() == DType::F64 { 3e-8 } else { 8e-4 };
    close(&y.data(), &refs[&format!("{name}.out")[..]], tol);
    let weight = Tensor::linspace(0.7, 1.2, y.numel(), y.dtype())?.reshape(&y.shape())?;
    let gs = y
        .square()?
        .mul(&weight)?
        .sum()?
        .gradients_with_zeros(inputs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, (x, g)) in inputs.iter().zip(gs).enumerate() {
        close(&g.data(), &refs[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::linspace(0.2, 0.45, x.numel(), y.dtype())?.reshape(&x.shape())?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    let hs = dot.gradients_with_zeros(inputs, None, false)?;
    for (i, h) in hs.iter().enumerate() {
        close(&h.data(), &refs[&format!("{name}.h{i}")[..]], tol * 3.);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}

fn family(name: &str, p: &[Tensor]) -> Result<Box<dyn Distribution>> {
    Ok(match name {
        "Cauchy" => Box::new(Cauchy::new(&p[0], &p[1])?),
        "HalfCauchy" => Box::new(HalfCauchy::new(&p[0])?),
        "HalfNormal" => Box::new(HalfNormal::new(&p[0])?),
        "Gumbel" => Box::new(Gumbel::new(&p[0], &p[1])?),
        "Weibull" => Box::new(Weibull::new(&p[0], &p[1])?),
        "Kumaraswamy" => Box::new(Kumaraswamy::new(&p[0], &p[1])?),
        _ => unreachable!(),
    })
}
fn params(name: &str, dtype: DType) -> Result<Vec<Tensor>> {
    match name {
        "Cauchy" | "Gumbel" => Ok(vec![
            parameter(vec![-0.3, 0.4], &[2, 1], dtype)?,
            parameter(vec![0.7, 1.1, 1.4], &[1, 3], dtype)?,
        ]),
        "HalfCauchy" | "HalfNormal" => Ok(vec![parameter(vec![0.7, 1.1, 1.4], &[1, 3], dtype)?]),
        _ => Ok(vec![
            parameter(vec![0.8, 1.4], &[2, 1], dtype)?,
            parameter(vec![1.2, 1.7, 2.3], &[1, 3], dtype)?,
        ]),
    }
}

#[test]
fn six_native_families_match_density_cdf_quantile_stats_gradients_and_hvps() -> Result<()> {
    for dtype in [DType::F64, DType::F32] {
        for name in [
            "Cauchy",
            "HalfCauchy",
            "HalfNormal",
            "Gumbel",
            "Weibull",
            "Kumaraswamy",
        ] {
            let ps = params(name, dtype)?;
            let d = family(name, &ps)?;
            let suffix = if dtype == DType::F64 { "64" } else { "32" };
            let shape = d.batch_shape();
            let n = shape.iter().product();
            let source = Tensor::linspace(0.15, 0.75, n, dtype)?;
            let source = if ["Cauchy", "Gumbel"].contains(&name) {
                source.scale(2.)?.add_scalar(-0.7)?
            } else {
                source
            };
            let x = source
                .reshape(&shape)?
                .transpose(0, 1)?
                .copy()
                .transpose(0, 1)?
                .detach();
            x.set_requires_grad(true)?;
            let p = Tensor::linspace(0.12, 0.87, n, dtype)?.reshape(&shape)?;
            p.set_requires_grad(true)?;
            let mut inputs = ps.clone();
            inputs.push(x.clone());
            check(
                &format!("{name}{suffix}.logprob"),
                &d.log_prob(&x)?,
                &inputs,
            )?;
            check(&format!("{name}{suffix}.cdf"), &d.cdf(&x)?, &inputs)?;
            let mut inputs = ps.clone();
            inputs.push(p.clone());
            check(&format!("{name}{suffix}.icdf"), &d.icdf(&p)?, &inputs)?;
            if ["Cauchy", "HalfCauchy"].contains(&name) {
                check(&format!("{name}{suffix}.entropy"), &d.entropy()?, &ps)?;
            } else {
                check(
                    &format!("{name}{suffix}.stats"),
                    &Tensor::stack(&[d.mean()?, d.variance()?, d.entropy()?], 0)?,
                    &ps,
                )?;
            }
            assert!(d.has_rsample());
            assert!(d.event_shape().is_empty());
            close(
                &d.cdf(&d.icdf(&p)?)?.data(),
                &p.data(),
                if dtype == DType::F64 { 1e-10 } else { 2e-5 },
            );
        }
    }
    Ok(())
}

#[test]
fn five_analytic_kl_pairs_match_native_or_independent_expectation_and_hvps() -> Result<()> {
    for dtype in [DType::F64, DType::F32] {
        for name in ["Cauchy", "HalfCauchy", "HalfNormal", "Gumbel", "Weibull"] {
            let ps = params(name, dtype)?;
            let qs = ps
                .iter()
                .map(|p| {
                    parameter(
                        p.data().iter().map(|v| v + 0.25).collect(),
                        &p.shape(),
                        dtype,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let kl = match name {
                "Cauchy" => {
                    Cauchy::new(&ps[0], &ps[1])?.kl_divergence(&Cauchy::new(&qs[0], &qs[1])?)?
                }
                "HalfCauchy" => {
                    HalfCauchy::new(&ps[0])?.kl_divergence(&HalfCauchy::new(&qs[0])?)?
                }
                "HalfNormal" => {
                    HalfNormal::new(&ps[0])?.kl_divergence(&HalfNormal::new(&qs[0])?)?
                }
                "Gumbel" => {
                    Gumbel::new(&ps[0], &ps[1])?.kl_divergence(&Gumbel::new(&qs[0], &qs[1])?)?
                }
                _ => Weibull::new(&ps[0], &ps[1])?.kl_divergence(&Weibull::new(&qs[0], &qs[1])?)?,
            };
            let suffix = if dtype == DType::F64 { "64" } else { "32" };
            check(&format!("{name}{suffix}.kl"), &kl, &[ps, qs].concat())?;
        }
    }
    Ok(())
}

#[test]
fn endpoint_limits_support_validation_empty_batches_and_getters() -> Result<()> {
    let one = Tensor::new(vec![1.], vec![])?;
    let zero = Tensor::new(vec![0.], vec![])?;
    let p = Tensor::new(vec![0., 1.], vec![2])?;
    let c = Cauchy::new(&zero, &one)?;
    assert!(c.mean()?.item()?.is_nan());
    assert_eq!(c.variance()?.item()?, f64::INFINITY);
    assert_eq!(c.icdf(&p)?.data(), [f64::NEG_INFINITY, f64::INFINITY]);
    assert_eq!(
        c.cdf(&Tensor::new(
            vec![f64::NEG_INFINITY, f64::INFINITY],
            vec![2]
        )?)?
        .data(),
        [0., 1.]
    );
    assert_eq!(c.loc().item()?, 0.);
    assert_eq!(c.scale().item()?, 1.);
    let hc = HalfCauchy::new(&one)?;
    assert_eq!(hc.icdf(&p)?.data(), [0., f64::INFINITY]);
    assert_eq!(hc.mean()?.item()?, f64::INFINITY);
    assert_eq!(hc.scale().item()?, 1.);
    let hn = HalfNormal::new(&one)?;
    assert_eq!(hn.icdf(&p)?.data(), [0., f64::INFINITY]);
    assert_eq!(hn.scale().item()?, 1.);
    let g = Gumbel::new(&zero, &one)?;
    assert_eq!(g.icdf(&p)?.data(), [f64::NEG_INFINITY, f64::INFINITY]);
    assert_eq!(
        g.log_prob(&Tensor::new(
            vec![f64::NEG_INFINITY, f64::INFINITY],
            vec![2]
        )?)?
        .data(),
        [f64::NEG_INFINITY; 2]
    );
    assert_eq!(g.loc().item()?, 0.);
    assert_eq!(g.scale().item()?, 1.);
    let w = Weibull::new(&one, &one)?;
    assert_eq!(w.icdf(&p)?.data(), [0., f64::INFINITY]);
    assert_eq!(w.cdf(&p)?.data()[0], 0.);
    assert_eq!(
        w.log_prob(&Tensor::new(vec![f64::INFINITY], vec![1])?)?
            .item()?,
        f64::NEG_INFINITY
    );
    assert_eq!(w.scale().item()?, 1.);
    assert_eq!(w.concentration().item()?, 1.);
    let k = Kumaraswamy::new(&one, &one)?;
    assert_eq!(k.log_prob(&p)?.data(), [0., 0.]);
    assert_eq!(k.cdf(&p)?.data(), [0., 1.]);
    assert_eq!(k.icdf(&p)?.data(), [0., 1.]);
    assert!(k.kl_divergence(&k).is_err());
    assert_eq!(k.concentration1().item()?, 1.);
    assert_eq!(k.concentration0().item()?, 1.);
    for name in [
        "Cauchy",
        "HalfCauchy",
        "HalfNormal",
        "Gumbel",
        "Weibull",
        "Kumaraswamy",
    ] {
        let ps = params(name, DType::F64)?;
        let d = family(name, &ps)?;
        let bad = Tensor::new(vec![f64::NAN], vec![])?;
        assert!(d.log_prob(&bad).is_err());
        assert!(d.icdf(&Tensor::new(vec![-0.1], vec![])?).is_err());
        assert!(d.icdf(&Tensor::new(vec![1.1], vec![])?).is_err());
        let empty_shape = [vec![0], d.batch_shape()].concat();
        let empty = Tensor::new(vec![], empty_shape.clone())?;
        assert_eq!(d.log_prob(&empty)?.shape(), empty_shape);
        assert_eq!(d.sample(&[0], &mut Rng::new(1))?.shape(), empty_shape);
        assert!(d.enumerate_support(false).is_err());
    }
    assert!(HalfNormal::new(&zero).is_err());
    assert!(HalfCauchy::new(&one.to_dtype(DType::BF16)?).is_err());
    assert!(Cauchy::new(&zero, &one.to_dtype(DType::F32)?).is_err());
    assert!(
        HalfNormal::new(&one)?
            .log_prob(&Tensor::new(vec![-1.], vec![])?)
            .is_err()
    );
    assert!(Weibull::new(&one, &one)?.log_prob(&zero).is_err());
    Ok(())
}

fn sample_check<D: ExpandableDistribution>(d: D, mode: usize) -> Result<()> {
    let expanded = d.expand_batch(&[2, 3])?;
    let mut rng = Rng::new(1200 + mode as u64);
    let state = rng.snapshot();
    let samples = expanded.sample(&[4], &mut rng)?;
    rng.restore(&state)?;
    assert_eq!(samples.data(), expanded.sample(&[4], &mut rng)?.data());
    assert_eq!(samples.shape(), [4, 2, 3]);
    assert!(!samples.requires_grad());
    assert!(samples.data()[..6].windows(2).all(|w| w[0] != w[1]));
    let path = expanded.rsample(&[4], &mut rng)?;
    assert!(path.requires_grad());
    let n = 20_000;
    let draws = d.sample(&[n], &mut rng)?.data();
    if mode < 2 {
        let threshold = if mode == 0 { 0.2 } else { 1.1 };
        let proportion = draws.iter().filter(|&&v| v < threshold).count() as f64 / n as f64;
        assert!((proportion - 0.5).abs() < 0.02);
    } else {
        let mean = draws.iter().sum::<f64>() / n as f64;
        let variance = draws.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let wanted_mean = d.mean()?.item()?;
        let wanted_var = d.variance()?.item()?;
        assert!((mean - wanted_mean).abs() < 0.04 * (1. + wanted_mean.abs()));
        assert!((variance - wanted_var).abs() < 0.08 * (1. + wanted_var.abs()));
    }
    Ok(())
}

#[test]
fn sampling_statistics_rng_replay_independent_batch_expand_and_pathwise_graphs() -> Result<()> {
    let scale = parameter(vec![1.1], &[], DType::F64)?;
    let loc = parameter(vec![0.2], &[], DType::F64)?;
    let concentration = parameter(vec![1.7], &[], DType::F64)?;
    sample_check(Cauchy::new(&loc, &scale)?, 0)?;
    sample_check(HalfCauchy::new(&scale)?, 1)?;
    sample_check(HalfNormal::new(&scale)?, 2)?;
    sample_check(Gumbel::new(&loc, &scale)?, 3)?;
    sample_check(Weibull::new(&scale, &concentration)?, 4)?;
    sample_check(Kumaraswamy::new(&scale, &concentration)?, 5)?;
    for name in [
        "Cauchy",
        "HalfCauchy",
        "HalfNormal",
        "Gumbel",
        "Weibull",
        "Kumaraswamy",
    ] {
        let ps = params(name, DType::F64)?;
        let d = family(name, &ps)?;
        let out = d.rsample(&[3], &mut Rng::new(12))?.square()?.mean()?;
        let gs = out.gradients(&ps, None, true)?;
        assert!(gs.iter().flat_map(|g| g.data()).all(|v| v.is_finite()));
        let direction =
            Tensor::stack(&gs.iter().map(|g| g.sum()).collect::<Result<Vec<_>>>()?, 0)?.sum()?;
        let hs = direction.gradients_with_zeros(&ps, None, false)?;
        assert!(hs.iter().flat_map(|g| g.data()).all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn robust_cauchy_likelihood_trains_and_new_components_work_in_mixtures() -> Result<()> {
    let loc = Tensor::parameter(vec![-1.], vec![])?;
    let scale = Tensor::new(vec![0.4], vec![])?;
    let mut opt = Adam::new(vec![loc.clone()], 0.05)?;
    let observations = Tensor::new(
        (0..32).map(|i| if i == 0 { 15. } else { 0.5 }).collect(),
        vec![32],
    )?;
    let before = Cauchy::new(&loc, &scale)?
        .log_prob(&observations)?
        .neg()?
        .mean()?
        .item()?;
    for _ in 0..160 {
        opt.zero_grad();
        Cauchy::new(&loc, &scale)?
            .log_prob(&observations)?
            .neg()?
            .mean()?
            .backward()?;
        opt.step()?;
    }
    let after = Cauchy::new(&loc, &scale)?
        .log_prob(&observations)?
        .neg()?
        .mean()?
        .item()?;
    assert!(after < before - 1.);
    assert!((loc.item()? - 0.5).abs() < 0.02);
    let p = parameter(vec![-0.2, 0.3], &[2], DType::F64)?;
    let c = Gumbel::new(&p, &Tensor::new(vec![0.7, 1.2], vec![2])?)?;
    let mix = MixtureSameFamily::new(
        Categorical::from_logits(&Tensor::new(vec![0., 0.], vec![2])?)?,
        c,
    )?;
    mix.log_prob(&Tensor::new(vec![0.1, 0.4], vec![2])?)?
        .sum()?
        .backward()?;
    assert!(p.grad().unwrap().iter().all(|v| v.is_finite()));
    assert_eq!(mix.sample(&[7], &mut Rng::new(1))?.shape(), [7]);
    Ok(())
}

#[test]
fn endpoint_parameter_derivatives_are_finite_and_unverified_input_derivatives_error() -> Result<()>
{
    let scale = parameter(vec![1.3], &[], DType::F64)?;
    let loc = parameter(vec![-0.2], &[], DType::F64)?;
    let shape = parameter(vec![1.7], &[], DType::F64)?;
    let endpoints = Tensor::new(vec![0., 1.], vec![2])?;
    let tails = Tensor::new(vec![f64::NEG_INFINITY, f64::INFINITY], vec![2])?;
    let nonnegative = Tensor::new(vec![0., f64::INFINITY], vec![2])?;
    for (out, ps) in [
        (
            Cauchy::new(&loc, &scale)?.cdf(&tails)?,
            vec![loc.clone(), scale.clone()],
        ),
        (
            Gumbel::new(&loc, &scale)?.cdf(&tails)?,
            vec![loc.clone(), scale.clone()],
        ),
        (
            HalfCauchy::new(&scale)?.cdf(&nonnegative)?,
            vec![scale.clone()],
        ),
        (
            HalfNormal::new(&scale)?.cdf(&nonnegative)?,
            vec![scale.clone()],
        ),
        (
            Weibull::new(&scale, &shape)?.cdf(&nonnegative)?,
            vec![scale.clone(), shape.clone()],
        ),
        (
            Kumaraswamy::new(&scale, &shape)?.cdf(&endpoints)?,
            vec![scale.clone(), shape.clone()],
        ),
        (
            Kumaraswamy::new(&scale, &shape)?.icdf(&endpoints)?,
            vec![scale.clone(), shape.clone()],
        ),
    ] {
        for g in out.sum()?.gradients_with_zeros(&ps, None, true)? {
            assert_eq!(g.data(), vec![0.; g.numel()]);
        }
    }
    let p0 = parameter(vec![0.], &[], DType::F64)?;
    let one = Tensor::new(vec![1.], vec![])?;
    close(
        &HalfCauchy::new(&one)?
            .icdf(&p0)?
            .gradients(std::slice::from_ref(&p0), None, false)?[0]
            .data(),
        &[std::f64::consts::FRAC_PI_2],
        1e-12,
    );
    close(
        &HalfNormal::new(&one)?
            .icdf(&p0)?
            .gradients(std::slice::from_ref(&p0), None, false)?[0]
            .data(),
        &[(std::f64::consts::PI / 2.).sqrt()],
        1e-12,
    );
    for name in [
        "Cauchy",
        "HalfCauchy",
        "HalfNormal",
        "Gumbel",
        "Weibull",
        "Kumaraswamy",
    ] {
        let ps = params(name, DType::F64)?;
        let d = family(name, &ps)?;
        let p = parameter(vec![1.], &[], DType::F64)?;
        let out = d.icdf(&p)?;
        assert!(out.sum()?.backward().is_err());
        assert!(
            out.sum()?
                .gradients(std::slice::from_ref(&p), None, true)
                .is_err()
        );
    }
    assert!(
        Gumbel::new(&loc, &scale)?
            .log_prob(&tails)?
            .sum()?
            .backward()
            .is_err()
    );
    Ok(())
}

#[test]
fn validation_rejects_bad_parameters_and_expanded_empty_batches_keep_shape() -> Result<()> {
    for name in [
        "Cauchy",
        "HalfCauchy",
        "HalfNormal",
        "Gumbel",
        "Weibull",
        "Kumaraswamy",
    ] {
        for bad in [0., -1., f64::INFINITY, f64::NAN] {
            let mut ps = params(name, DType::F64)?;
            let index = usize::from(["Cauchy", "Gumbel"].contains(&name));
            ps[index] = Tensor::new(vec![bad], vec![])?;
            assert!(family(name, &ps).is_err());
        }
    }
    let scale = Tensor::new(vec![1.], vec![])?;
    let zero = Tensor::new(vec![0.], vec![])?;
    let empty = HalfNormal::new(&scale)?.expand_batch(&[0, 3])?;
    assert_eq!(empty.sample(&[2], &mut Rng::new(3))?.shape(), [2, 0, 3]);
    assert_eq!(empty.entropy()?.shape(), [0, 3]);
    let empty = Kumaraswamy::new(&scale, &scale)?.expand_batch(&[0, 3])?;
    assert_eq!(empty.rsample(&[2], &mut Rng::new(3))?.shape(), [2, 0, 3]);
    assert_eq!(empty.mean()?.shape(), [0, 3]);
    let c = Cauchy::new(&zero, &scale)?;
    assert_eq!(
        c.expand_batch(&[2, 0, usize::MAX])?
            .sample(&[1], &mut Rng::new(3))?
            .shape(),
        [1, 2, 0, usize::MAX]
    );
    assert!(c.expand_batch(&[2, usize::MAX, 0]).is_err());
    assert!(
        Cauchy::new(
            &Tensor::new(vec![0.; 2], vec![2])?,
            &Tensor::new(vec![1.; 3], vec![3])?
        )
        .is_err()
    );
    Ok(())
}
