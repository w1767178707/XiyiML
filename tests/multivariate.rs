use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor, distributions::*, random::Rng};

fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/multivariate_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (name, data) = s.split_once('|').unwrap();
            (
                name,
                data.split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(name: &str, a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1. + b.abs()),
            "{name}[{i}]: {a} != {b}"
        );
    }
}
fn leaf(shape: &[usize], shift: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i % 9) as f64 * 0.07 - 0.2 + shift)
            .collect(),
        shape.to_vec(),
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
        close(name, &g.data(), &f[&format!("{name}.g{i}")[..]], 1e-8);
        let direction = Tensor::new(
            (0..g.numel()).map(|j| j as f64 * 0.031 + 0.17).collect(),
            g.shape(),
        )?;
        dot = dot.add(&g.mul(&direction)?.sum()?)?;
    }
    for (i, h) in dot
        .gradients_with_zeros(inputs, None, false)?
        .iter()
        .enumerate()
    {
        close(name, &h.data(), &f[&format!("{name}.h{i}")[..]], 3e-8);
    }
    assert!(inputs.iter().all(|x| x.grad().is_none()));
    Ok(())
}
fn lower(raw: &Tensor) -> Result<Tensor> {
    let mask = Tensor::new(
        (0..9).map(|i| f64::from(i / 3 >= i % 3)).collect(),
        vec![3, 3],
    )?;
    raw.mul(&mask)?
        .add(&Tensor::eye(3, DType::F64)?.scale(1.4)?)
}

#[test]
fn dense_parameterizations_and_broadcast_properties_match_pytorch() -> Result<()> {
    let f = fixtures();
    for kind in ["covariance", "precision", "scale"] {
        let loc = leaf(&[2, 1, 3], 0.)?;
        let raw = leaf(&[1, 2, 3, 3], 0.)?;
        let x = leaf(&[4, 1, 2, 3], 0.6)?;
        let matrix = raw
            .matmul(&raw.transpose_dim(-2, -1)?)?
            .add(&Tensor::eye(3, DType::F64)?.scale(1.4)?)?;
        let d = match kind {
            "covariance" => MultivariateNormal::new(&loc, &matrix)?,
            "precision" => MultivariateNormal::from_precision_matrix(&loc, &matrix)?,
            _ => MultivariateNormal::from_scale_tril(&loc, &lower(&raw)?)?,
        };
        assert_eq!(d.batch_shape(), [2, 2]);
        assert_eq!(d.event_shape(), [3]);
        check(
            &format!("{kind}.density"),
            &d.log_prob(&x)?,
            &[loc, raw.clone(), x],
        )?;
        check(&format!("{kind}.entropy"), &d.entropy()?, &[raw])?;
        for (name, value) in [
            ("mean", d.mean()?),
            ("variance", d.variance()?),
            ("covariance_matrix", d.covariance_matrix()?),
            ("precision_matrix", d.precision_matrix()?),
            ("scale_tril", d.scale_tril().clone()),
        ] {
            close(
                name,
                &value.data(),
                &f[&format!("{kind}.{name}")[..]],
                2e-10,
            );
        }
    }
    Ok(())
}

#[test]
fn lowrank_density_properties_and_mixed_hvps_match_pytorch() -> Result<()> {
    let f = fixtures();
    let loc = leaf(&[2, 1, 3], 0.)?;
    let factor = leaf(&[1, 2, 3, 2], 0.)?;
    let diagonal = leaf(&[2, 1, 3], 1.)?;
    let x = leaf(&[4, 1, 2, 3], 0.6)?;
    let d = LowRankMultivariateNormal::new(&loc, &factor, &diagonal)?;
    assert_eq!(d.batch_shape(), [2, 2]);
    assert_eq!(d.rank(), 2);
    check(
        "lowrank.density",
        &d.log_prob(&x)?,
        &[loc, factor.clone(), diagonal.clone(), x],
    )?;
    check("lowrank.entropy", &d.entropy()?, &[factor, diagonal])?;
    for (name, value) in [
        ("mean", d.mean()?),
        ("variance", d.variance()?),
        ("covariance_matrix", d.covariance_matrix()?),
        ("precision_matrix", d.precision_matrix()?),
        ("scale_tril", d.scale_tril()?),
    ] {
        close(
            name,
            &value.data(),
            &f[&format!("lowrank.{name}")[..]],
            2e-10,
        );
    }
    Ok(())
}

#[test]
fn all_dense_lowrank_kl_pairs_match_native_and_mixed_derivatives() -> Result<()> {
    let loc = leaf(&[2, 1, 3], 0.)?;
    let factor = leaf(&[1, 2, 3, 2], 0.)?;
    let diagonal = leaf(&[2, 1, 3], 1.)?;
    let p = LowRankMultivariateNormal::new(&loc, &factor, &diagonal)?;
    let q = LowRankMultivariateNormal::new(
        &loc.scale(0.3)?.add_scalar(0.2)?,
        &factor.scale(0.7)?.add_scalar(0.05)?,
        &diagonal.scale(1.2)?.add_scalar(0.1)?,
    )?;
    let pd = MultivariateNormal::new(p.loc(), &p.covariance_matrix()?)?;
    let qd = MultivariateNormal::new(q.loc(), &q.covariance_matrix()?)?;
    let inputs = [loc, factor, diagonal];
    for (name, out) in [
        ("ll", kl_divergence(&p, &q)?),
        ("ld", kl_divergence(&p, &qd)?),
        ("dl", kl_divergence(&pd, &q)?),
        ("dd", kl_divergence(&pd, &qd)?),
    ] {
        check(&format!("kl.{name}"), &out, &inputs)?;
    }
    Ok(())
}

#[test]
fn vector_samples_have_expected_covariance_and_repeat_from_rng_state() -> Result<()> {
    let loc = Tensor::parameter(vec![0.2, -0.4, 0.7], vec![3])?;
    let factor = Tensor::parameter(vec![0.2, -0.3, 0.4], vec![3, 1])?;
    let diagonal = Tensor::parameter(vec![0.7, 1.1, 0.9], vec![3])?;
    let low = LowRankMultivariateNormal::new(&loc, &factor, &diagonal)?;
    let dense = MultivariateNormal::new(&loc, &low.covariance_matrix()?)?;
    let mut rng = Rng::new(901);
    for d in [&low as &dyn Distribution, &dense] {
        let state = rng.snapshot();
        let samples = d.sample(&[18000], &mut rng)?;
        assert!(!samples.requires_grad());
        rng.restore(&state)?;
        assert_eq!(samples.data(), d.sample(&[18000], &mut rng)?.data());
        close(
            "sample mean",
            &samples.mean_dim(0, false)?.data(),
            &loc.data(),
            0.03,
        );
        let covariance = samples.transpose(0, 1)?.cov(0, None, None)?;
        close(
            "sample covariance",
            &covariance.data(),
            &low.covariance_matrix()?.data(),
            0.05,
        );
        let samples = d.rsample(&[2, 3], &mut rng)?;
        assert_eq!(samples.shape(), [2, 3, 3]);
        assert!(samples.requires_grad());
        let grad = samples
            .sum()?
            .gradients(std::slice::from_ref(&loc), None, false)?;
        close("rsample location", &grad[0].data(), &[6.; 3], 1e-12);
    }
    Ok(())
}

#[test]
fn reparameterized_samples_propagate_covariance_curvature_without_leaf_mutation() -> Result<()> {
    let loc = leaf(&[3], 0.)?;
    let raw = leaf(&[3, 3], 0.)?;
    let d = MultivariateNormal::from_scale_tril(&loc, &lower(&raw)?)?;
    let sample = d.rsample(&[4], &mut Rng::new(902))?;
    let gradients = sample
        .square()?
        .sum()?
        .gradients(&[loc.clone(), raw.clone()], None, true)?;
    let second = gradients[1]
        .sum()?
        .gradients(std::slice::from_ref(&raw), None, false)?;
    assert!(second[0].data().iter().all(|v| v.is_finite()));
    assert!(second[0].data().iter().any(|v| v.abs() > 0.1));
    assert!(loc.grad().is_none() && raw.grad().is_none());
    Ok(())
}

#[test]
fn rank_zero_is_a_diagonal_gaussian_and_empty_batches_preserve_rng() -> Result<()> {
    let loc = leaf(&[3], 0.)?;
    let diag = leaf(&[3], 1.)?;
    let factor = Tensor::zeros(&[3, 0])?;
    let d = LowRankMultivariateNormal::new(&loc, &factor, &diag)?;
    let reference = Independent::new(Normal::new(&loc, &diag.sqrt()?)?, 1)?;
    let x = leaf(&[2, 3], 0.6)?;
    close(
        "rank0 density",
        &d.log_prob(&x)?.data(),
        &reference.log_prob(&x)?.data(),
        1e-12,
    );
    close(
        "rank0 entropy",
        &d.entropy()?.data(),
        &reference.entropy()?.data(),
        1e-12,
    );
    close(
        "rank0 precision",
        &d.precision_matrix()?.data(),
        &diag.reciprocal()?.diag(0)?.data(),
        1e-12,
    );
    close(
        "rank0 covariance",
        &d.covariance_matrix()?.data(),
        &diag.diag(0)?.data(),
        1e-12,
    );
    let mut rng = Rng::new(903);
    let low = d.expand(&[0])?;
    let dense =
        MultivariateNormal::from_scale_tril(&loc, &Tensor::eye(3, DType::F64)?)?.expand(&[0])?;
    let before = rng.snapshot();
    for d in [&low as &dyn Distribution, &dense] {
        assert_eq!(d.sample(&[4], &mut rng)?.shape(), [4, 0, 3]);
        assert_eq!(d.log_prob(&Tensor::zeros(&[4, 0, 3])?)?.shape(), [4, 0]);
        assert_eq!(d.entropy()?.shape(), [0]);
    }
    assert_eq!(rng.snapshot(), before);
    Ok(())
}

#[test]
fn large_lowrank_events_use_vector_workspaces_for_density_and_kl() -> Result<()> {
    let n = 10000;
    let loc = Tensor::parameter(vec![0.1; n], vec![n])?;
    let factor = Tensor::parameter(vec![0.002; n], vec![n, 1])?;
    let diag = Tensor::ones(&[n])?;
    let p = LowRankMultivariateNormal::new(&loc, &factor, &diag)?;
    let q =
        LowRankMultivariateNormal::new(&loc.scale(0.7)?, &factor.scale(0.9)?, &diag.scale(1.1)?)?;
    let objective = p
        .log_prob(&Tensor::zeros(&[n])?)?
        .add(&kl_divergence(&p, &q)?)?;
    assert!(objective.item()?.is_finite());
    let gs = objective.gradients(&[loc, factor], None, false)?;
    assert!(gs.iter().flat_map(|g| g.data()).all(f64::is_finite));
    Ok(())
}

#[test]
fn malformed_parameters_and_values_fail_before_sampling() -> Result<()> {
    let loc = Tensor::zeros(&[3])?;
    let identity = Tensor::eye(3, DType::F64)?;
    assert!(MultivariateNormal::new(&Tensor::zeros(&[])?, &identity).is_err());
    assert!(MultivariateNormal::new(&Tensor::zeros(&[0])?, &Tensor::zeros(&[0, 0])?).is_err());
    // Empty batches must not bypass checked event-matrix geometry.
    assert!(
        MultivariateNormal::from_scale_tril(
            &Tensor::zeros(&[0, usize::MAX])?,
            &Tensor::zeros(&[0, usize::MAX, usize::MAX])?,
        )
        .is_err()
    );
    assert!(MultivariateNormal::new(&loc, &identity.neg()?).is_err());
    assert!(MultivariateNormal::from_precision_matrix(&loc, &identity.neg()?).is_err());
    assert!(MultivariateNormal::from_scale_tril(&loc, &identity.add_scalar(0.1)?).is_err());
    assert!(MultivariateNormal::from_scale_tril(&loc, &identity.neg()?).is_err());
    assert!(
        LowRankMultivariateNormal::new(&loc, &Tensor::zeros(&[2, 1])?, &Tensor::ones(&[3])?)
            .is_err()
    );
    assert!(
        LowRankMultivariateNormal::new(&loc, &Tensor::zeros(&[3, 1])?, &Tensor::zeros(&[3])?)
            .is_err()
    );
    let d = MultivariateNormal::new(&loc, &identity)?;
    assert!(d.log_prob(&Tensor::zeros(&[2])?).is_err());
    assert!(
        d.log_prob(&Tensor::full(&[3], f64::INFINITY, DType::F64)?)
            .is_err()
    );
    assert!(d.log_prob(&Tensor::full(&[3], 0., DType::F32)?).is_err());
    assert!(
        kl_divergence(
            &d,
            &MultivariateNormal::new(&Tensor::zeros(&[2])?, &Tensor::eye(2, DType::F64)?)?
        )
        .is_err()
    );
    let mut rng = Rng::new(904);
    let before = rng.snapshot();
    assert!(d.sample(&[1; 32], &mut rng).is_err());
    assert_eq!(before, rng.snapshot());
    Ok(())
}

#[test]
fn f32_noncontiguous_parameters_keep_dtype_and_finite_higher_graphs() -> Result<()> {
    let loc = leaf(&[3, 2], 0.)?.transpose(0, 1)?.to_dtype(DType::F32)?;
    let factor = leaf(&[2, 3], 0.)?.transpose(0, 1)?.to_dtype(DType::F32)?;
    let diag = Tensor::full(&[3], 0.8, DType::F32)?;
    let d = LowRankMultivariateNormal::new(&loc, &factor, &diag)?;
    let dense = MultivariateNormal::new(&loc, &d.covariance_matrix()?)?;
    let x = Tensor::full(&[2, 3], 0.4, DType::F32)?;
    let out = d.log_prob(&x)?;
    assert_eq!(out.dtype(), DType::F32);
    close(
        "F32 density",
        &out.data(),
        &dense.log_prob(&x)?.data(),
        3e-5,
    );
    let h = out
        .sum()?
        .hvp(&loc, &Tensor::full(&[2, 3], 1., DType::F32)?, false)?;
    assert_eq!(h.dtype(), DType::F32);
    assert!(h.data().iter().all(|v| v.is_finite()));
    Ok(())
}
