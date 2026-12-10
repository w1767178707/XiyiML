use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    distributions::{
        Binomial, Distribution, ExpandableDistribution, Geometric, KlDivergence, NegativeBinomial,
        Poisson,
    },
    optim::{Adam, Optimizer},
    random::Rng,
};
fn fixture() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/count_distributions_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|l| {
            let (k, v) = l.split_once('|').unwrap();
            (
                k,
                v.split(',')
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
            a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1. + b.abs()),
            "{i}: {a} != {b}"
        );
    }
}
fn parameter(v: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(v, shape.to_vec(), dtype)?;
    x.set_requires_grad(true)?;
    Ok(x)
}
fn check(name: &str, y: Tensor, xs: &[Tensor]) -> Result<()> {
    let f = fixture();
    let tol = if y.dtype() == DType::F64 { 2e-8 } else { 5e-4 };
    close(&y.data(), &f[&format!("{name}.out")[..]], tol);
    let w = Tensor::linspace(0.7, 1.2, y.numel(), y.dtype())?.reshape(&y.shape())?;
    let gs = y
        .square()?
        .mul(&w)?
        .sum()?
        .gradients_with_zeros(xs, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, (x, g)) in xs.iter().zip(gs).enumerate() {
        close(&g.data(), &f[&format!("{name}.g{i}")[..]], tol);
        let v = Tensor::linspace(0.2, 0.45, x.numel(), x.dtype())?.reshape(&x.shape())?;
        dot = dot.add(&g.mul(&v)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(xs, None, false)?
        .iter()
        .enumerate()
    {
        close(&h.data(), &f[&format!("{name}.h{i}")[..]], tol * 3.);
    }
    assert!(xs.iter().all(|x| x.grad().is_none()));
    Ok(())
}

#[test]
fn poisson_and_count_density_stats_entropy_kl_hvps_match_torch() -> Result<()> {
    for (dtype, suffix) in [(DType::F64, "64"), (DType::F32, "32")] {
        let r = parameter(vec![0.7, 3.2], &[2, 1], dtype)?;
        let x = Tensor::new_with_dtype(vec![0., 1., 4., 2., 3., 5.], vec![2, 3], dtype)?;
        let d = Poisson::new(&r)?;
        check(
            &format!("poisson.log{suffix}"),
            d.log_prob(&x)?,
            std::slice::from_ref(&r),
        )?;
        check(
            &format!("poisson.stats{suffix}"),
            d.mean()?.add(&d.variance()?)?,
            std::slice::from_ref(&r),
        )?;
        let q = parameter(vec![1.2, 2.7, 4.], &[3], dtype)?;
        check(
            &format!("poisson.kl{suffix}"),
            d.kl_divergence(&Poisson::new(&q)?)?,
            &[r, q],
        )?;
        for binomial in [true, false] {
            let name = if binomial { "binomial" } else { "nb" };
            let n = parameter(vec![7., 11.], &[2, 1], dtype)?;
            let p = parameter(vec![0.2, 0.5, 0.8], &[3], dtype)?;
            let d: Box<dyn Distribution> = if binomial {
                Box::new(Binomial::from_probs(&n, &p)?)
            } else {
                Box::new(NegativeBinomial::from_probs(&n, &p)?)
            };
            check(
                &format!("{name}.log{suffix}"),
                d.log_prob(&x)?,
                &[n.clone(), p.clone()],
            )?;
            check(
                &format!("{name}.stats{suffix}"),
                d.mean()?.add(&d.variance()?)?,
                &[n.clone(), p],
            )?;
            let l = parameter(vec![-0.7, 0.3, 1.2], &[3], dtype)?;
            let d: Box<dyn Distribution> = if binomial {
                Box::new(Binomial::from_logits(&n, &l)?)
            } else {
                Box::new(NegativeBinomial::from_logits(&n, &l)?)
            };
            check(&format!("{name}.logits{suffix}"), d.log_prob(&x)?, &[n, l])?;
        }
        let p = parameter(vec![0.2, 0.5, 0.8], &[3], dtype)?;
        let n = Tensor::full(&[3], 7., dtype)?;
        let d = Binomial::from_probs(&n, &p)?;
        check(
            &format!("binomial.entropy{suffix}"),
            d.entropy()?,
            std::slice::from_ref(&p),
        )?;
        let q = parameter(vec![0.3, 0.7, 0.6], &[3], dtype)?;
        check(
            &format!("binomial.kl{suffix}"),
            d.kl_divergence(&Binomial::from_probs(&n, &q)?)?,
            &[p.clone(), q.clone()],
        )?;
        let g = Geometric::from_probs(&p)?;
        check(
            &format!("geo.log{suffix}"),
            g.log_prob(&x)?,
            std::slice::from_ref(&p),
        )?;
        check(
            &format!("geo.stats{suffix}"),
            g.mean()?.add(&g.variance()?)?,
            std::slice::from_ref(&p),
        )?;
        check(
            &format!("geo.entropy{suffix}"),
            g.entropy()?,
            std::slice::from_ref(&p),
        )?;
        check(
            &format!("geo.kl{suffix}"),
            g.kl_divergence(&Geometric::from_probs(&q)?)?,
            &[p, q],
        )?;
        let l = parameter(vec![-0.7, 0.3, 1.2], &[3], dtype)?;
        check(
            &format!("geo.logits{suffix}"),
            Geometric::from_logits(&l)?.log_prob(&x)?,
            &[l],
        )?;
    }
    Ok(())
}

#[test]
fn exact_parameter_boundaries_keep_mathematical_finite_derivatives() -> Result<()> {
    let r = Tensor::parameter(vec![0.], vec![])?;
    let zero = Tensor::full(&[], 0., DType::F64)?;
    let one = Tensor::full(&[], 1., DType::F64)?;
    let d = Poisson::new(&r)?;
    assert_eq!(d.log_prob(&zero)?.item()?, 0.);
    for graph in [false, true] {
        assert_eq!(
            d.log_prob(&zero)?
                .gradients(std::slice::from_ref(&r), None, graph)?[0]
                .item()?,
            -1.
        );
    }
    assert_eq!(d.log_prob(&one)?.item()?, f64::NEG_INFINITY);
    let p = Tensor::parameter(vec![0., 1.], vec![2])?;
    let n = Tensor::full(&[], 3., DType::F64)?;
    let b = Binomial::from_probs(&n, &p)?;
    let x = Tensor::new(vec![0., 3.], vec![2])?;
    assert_eq!(b.log_prob(&x)?.data(), vec![0., 0.]);
    for graph in [false, true] {
        assert_eq!(
            b.log_prob(&x)?
                .sum()?
                .gradients(std::slice::from_ref(&p), None, graph)?[0]
                .data(),
            vec![-3., 3.]
        );
    }
    assert_eq!(
        b.log_prob(&Tensor::new(vec![1., 2.], vec![2])?)?.data(),
        vec![f64::NEG_INFINITY; 2]
    );
    assert!(b.entropy()?.backward().is_err());
    let r = Tensor::parameter(vec![0.], vec![])?;
    let pp = Tensor::full(&[], 0.4, DType::F64)?;
    let nb = NegativeBinomial::from_probs(&r, &pp)?;
    assert_eq!(nb.log_prob(&zero)?.item()?, 0.);
    close(
        &nb.log_prob(&zero)?
            .gradients(std::slice::from_ref(&r), None, true)?[0]
            .data(),
        &[0.6_f64.ln()],
        1e-14,
    );
    assert_eq!(nb.log_prob(&one)?.item()?, f64::NEG_INFINITY);
    assert!(nb.log_prob(&one)?.backward().is_err());
    let p = Tensor::parameter(vec![1.], vec![])?;
    let g = Geometric::from_probs(&p)?;
    assert_eq!(g.log_prob(&zero)?.item()?, 0.);
    assert_eq!(
        g.log_prob(&zero)?.gradients(&[p], None, true)?[0].item()?,
        1.
    );
    Ok(())
}

fn moments(x: &Tensor) -> (f64, f64) {
    let v = x.data();
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let variance = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;
    (m, variance)
}
#[test]
fn bounded_samplers_statistical_moments_rng_replay_and_large_trials() -> Result<()> {
    let r = Tensor::full(&[], 25., DType::F64)?;
    let p = Tensor::full(&[], 0.3, DType::F64)?;
    let n = Tensor::full(&[], 17., DType::F64)?;
    let families: Vec<Box<dyn Distribution>> = vec![
        Box::new(Poisson::new(&r)?),
        Box::new(Binomial::from_probs(&n, &p)?),
        Box::new(NegativeBinomial::from_probs(&n, &p)?),
        Box::new(Geometric::from_probs(&p)?),
    ];
    for (i, d) in families.iter().enumerate() {
        let mut rng = Rng::new(1300 + i as u64);
        let state = rng.snapshot();
        let x = d.sample(&[20_000], &mut rng)?;
        let after = rng.snapshot();
        rng.restore(&state)?;
        assert_eq!(d.sample(&[20_000], &mut rng)?.data(), x.data());
        assert_eq!(rng.snapshot(), after);
        assert!(!x.requires_grad());
        assert!(x.data().iter().all(|v| v.fract() == 0. && *v >= 0.));
        let (m, v) = moments(&x);
        let mean = d.mean()?.item()?;
        let var = d.variance()?.item()?;
        assert!(
            (m - mean).abs() < 0.06 * (1. + mean),
            "{i}: mean{m}, expected{mean}"
        );
        assert!(
            (v - var).abs() < 0.10 * (1. + var),
            "{i}: variance{v}, expected{var}"
        );
        assert!(d.rsample(&[1], &mut rng).is_err());
    }
    let big = Binomial::from_probs(
        &Tensor::full(&[], 100_000_000., DType::F64)?,
        &Tensor::full(&[], 0.5, DType::F64)?,
    )?
    .sample(&[2000], &mut Rng::new(31))?;
    let (m, v) = moments(&big);
    assert!((m - 50_000_000.).abs() < 600.);
    assert!((v - 25_000_000.).abs() < 3_000_000.);
    let large = Poisson::new(&Tensor::full(&[], 1_000_000., DType::F64)?)?
        .sample(&[2000], &mut Rng::new(41))?;
    let (m, v) = moments(&large);
    assert!((m - 1_000_000.).abs() < 150.);
    assert!((v - 1_000_000.).abs() < 150_000.);
    Ok(())
}

#[test]
fn enumeration_expand_noncontiguous_and_validation() -> Result<()> {
    let n = Tensor::full(&[2, 1], 3., DType::F64)?;
    let p = Tensor::new(vec![0.2, 0.4, 0.6], vec![3])?;
    let d = Binomial::from_probs(&n, &p)?;
    assert_eq!(d.enumerate_support(true)?.shape(), [4, 2, 3]);
    assert_eq!(d.enumerate_support(false)?.shape(), [4, 1, 1]);
    let x = d.enumerate_support(true)?;
    close(
        &d.log_prob(&x)?.exp()?.sum_axis(0, false)?.data(),
        &[1.; 6],
        1e-13,
    );
    let d = Poisson::new(&Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3])?.transpose(0, 1)?)?;
    assert_eq!(d.mean()?.shape(), [3, 2]);
    let expanded =
        Geometric::from_probs(&Tensor::full(&[], 0.3, DType::F64)?)?.expand_batch(&[50])?;
    let draws = expanded.sample(&[2], &mut Rng::new(10))?;
    assert_eq!(draws.shape(), [2, 50]);
    assert!(draws.data().windows(2).any(|w| w[0] != w[1]));
    let empty = Poisson::new(&Tensor::new(vec![], vec![2, 0, 7])?)?;
    assert_eq!(empty.sample(&[4], &mut Rng::new(2))?.shape(), [4, 2, 0, 7]);
    let neg = Tensor::full(&[], -1., DType::F64)?;
    let zero = Tensor::full(&[], 0., DType::F64)?;
    let one = Tensor::full(&[], 1., DType::F64)?;
    assert!(Poisson::new(&neg).is_err());
    assert!(Geometric::from_probs(&zero).is_err());
    assert!(NegativeBinomial::from_probs(&one, &one).is_err());
    assert!(Binomial::from_probs(&Tensor::full(&[], 1.5, DType::F64)?, &one).is_err());
    assert!(
        Poisson::new(&one)?
            .log_prob(&Tensor::full(&[], 0.5, DType::F64)?)
            .is_err()
    );
    assert!(
        Poisson::new(&one)?
            .log_prob(&Tensor::full(&[], f64::INFINITY, DType::F64)?)
            .is_err()
    );
    assert!(
        Binomial::from_probs(&one, &one)?
            .log_prob(&Tensor::full(&[], 2., DType::F64)?)
            .is_err()
    );
    assert!(Poisson::new(&one.to_dtype(DType::F16)?).is_err());
    assert!(
        Binomial::from_probs(&Tensor::new(vec![2., 3.], vec![2])?, &one)?
            .enumerate_support(true)
            .is_err()
    );
    assert!(
        Poisson::new(&Tensor::full(&[], 100_000_001., DType::F64)?)?
            .sample(&[1], &mut Rng::new(3))
            .is_err()
    );
    assert!(
        Geometric::from_probs(&Tensor::full(&[], 1e-30, DType::F64)?)?
            .sample(&[1], &mut Rng::new(3))
            .is_err()
    );
    assert!(Poisson::new(&one)?.entropy().is_err());
    assert!(
        NegativeBinomial::from_probs(&one, &zero)?
            .entropy()
            .is_err()
    );
    assert!(Poisson::new(&one)?.cdf(&zero).is_err());
    Ok(())
}

#[test]
fn actual_poisson_and_negative_binomial_count_likelihood_training() -> Result<()> {
    for negative in [false, true] {
        let raw = Tensor::parameter(vec![0.], vec![])?;
        let mut opt = Adam::new(vec![raw.clone()], 0.06)?;
        let y = Tensor::new(vec![1., 2., 3., 4., 2., 3., 1., 4.], vec![8])?;
        for _ in 0..180 {
            opt.zero_grad();
            let d: Box<dyn Distribution> = if negative {
                Box::new(NegativeBinomial::from_logits(
                    &Tensor::full(&[], 4., DType::F64)?,
                    &raw,
                )?)
            } else {
                Box::new(Poisson::new(&raw.exp()?)?)
            };
            d.log_prob(&y)?.neg()?.mean()?.backward()?;
            opt.step()?;
        }
        let mean = if negative {
            NegativeBinomial::from_logits(&Tensor::full(&[], 4., DType::F64)?, &raw)?
                .mean()?
                .item()?
        } else {
            raw.exp()?.item()?
        };
        assert!((mean - 2.5).abs() < 0.002, "negative{negative}: {mean}");
    }
    Ok(())
}

#[test]
fn decomposition_tail_probabilities_zero_trial_kl_and_integer_sample_limits() -> Result<()> {
    let zero = Tensor::full(&[], 0., DType::F64)?;
    let one = Tensor::full(&[], 1., DType::F64)?;
    let p = Tensor::parameter(vec![0.], vec![])?;
    let a = Binomial::from_probs(&zero, &p)?;
    let b = Binomial::from_probs(&zero, &one)?;
    assert_eq!(a.kl_divergence(&b)?.item()?, 0.);
    assert_eq!(a.entropy()?.item()?, 0.);
    assert_eq!(
        a.kl_divergence(&b)?
            .gradients(std::slice::from_ref(&p), None, false)?[0]
            .item()?,
        0.
    );
    let empty = Tensor::new(vec![], vec![0, 3])?;
    let empty_law = Binomial::from_probs(&empty, &Tensor::full(&[], 0.2, DType::F64)?)?;
    assert_eq!(empty_law.entropy()?.shape(), vec![0, 3]);
    let rate = Tensor::parameter(vec![0.7], vec![])?;
    let law = Poisson::new(&rate)?;
    let binomial = Binomial::from_probs(
        &Tensor::full(&[], 50., DType::F64)?,
        &Tensor::full(&[], 0.03, DType::F64)?,
    )?;
    let nb = NegativeBinomial::from_probs(
        &Tensor::full(&[], 0.4, DType::F64)?,
        &Tensor::full(&[], 0.8, DType::F64)?,
    )?;
    for (i, d) in [&law as &dyn Distribution, &binomial, &nb]
        .iter()
        .enumerate()
    {
        let x = d.sample(&[30_000], &mut Rng::new(90 + i as u64))?;
        assert!(!x.requires_grad());
        let values = x.data();
        for k in 0..4 {
            let empirical =
                values.iter().filter(|&&v| v == k as f64).count() as f64 / values.len() as f64;
            let expected = d
                .log_prob(&Tensor::full(&[], k as f64, DType::F64)?)?
                .exp()?
                .item()?;
            assert!(
                (empirical - expected).abs() < 0.013,
                "family{i} k{k}: {empirical} != {expected}"
            );
        }
    }
    assert!(rate.grad().is_none());
    assert!(
        Poisson::new(&Tensor::full(&[], 20_000_000., DType::F32)?)?
            .sample(&[1], &mut Rng::new(55))
            .is_err()
    );
    assert_eq!(
        Binomial::from_probs(
            &Tensor::full(&[], 16_777_216., DType::F32)?,
            &Tensor::full(&[], 1., DType::F32)?
        )?
        .sample(&[2], &mut Rng::new(33))?
        .data(),
        vec![16_777_216.; 2]
    );
    assert!(
        Binomial::from_probs(&Tensor::full(&[], 100., DType::F64)?, &one)?
            .enumerate_support(true)
            .is_ok()
    );
    Ok(())
}
