use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor,
    autograd::CheckpointModule,
    checkpoint,
    nn::{Linear, Module, parametrize::*},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol * (1. + b.abs()), "{i}: {a} != {b}");
    }
}
fn leaf(shape: &[usize], offset: f64) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| (i as f64 * 0.23 + offset).sin() * 0.6)
            .collect(),
        shape.to_vec(),
    )
}
fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/parametrizations_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| {
            let (n, v) = s.split_once('=').unwrap();
            (n, v.split(',').map(|x| x.parse().unwrap()).collect())
        })
        .collect()
}
fn check(name: &str, y: &Tensor, inputs: &[Tensor]) -> Result<()> {
    let f = fixtures();
    close(&y.data(), &f[format!("{name}.output").as_str()], 2e-11);
    let g = y.tanh()?.square()?.sum()?.gradients(inputs, None, true)?;
    for (i, t) in g.iter().enumerate() {
        close(&t.data(), &f[format!("{name}.grad{i}").as_str()], 5e-10);
    }
    let dot = g
        .iter()
        .try_fold(Tensor::scalar(0.), |s, g| s.add(&g.sum()?.scale(0.2)?))?;
    let h = dot.gradients(inputs, None, false)?;
    for (i, t) in h.iter().enumerate() {
        close(&t.data(), &f[format!("{name}.hvp{i}").as_str()], 1e-8);
    }
    assert!(inputs.iter().all(|t| t.grad().is_none()));
    Ok(())
}
#[test]
fn weight_norm_preserves_original_and_matches_native_and_higher_torch() -> Result<()> {
    let f = fixtures();
    for (name, dim) in [("None", None), ("0", Some(0)), ("1", Some(1))] {
        let v = leaf(&[3, 4], 0.2)?;
        let x = leaf(&[2, 4], 0.4)?;
        let b = leaf(&[3], 0.7)?;
        let norm = WeightNorm::new(&v, dim)?;
        let magnitude = norm.magnitude.clone();
        magnitude.assign(&f[format!("weight.{name}.g").as_str()])?;
        let w = ParametrizedTensor::new(v.clone())?.add(norm);
        assert_eq!(w.original.id(), v.id());
        let y = x.matmul(&w.value()?.transpose(0, 1)?)?.add(&b)?;
        let inputs = [v, magnitude, x, b];
        check(&format!("weight.{name}"), &y, &inputs)?;
        let g = y.tanh()?.square()?.sum()?.gradients(&inputs, None, false)?;
        for (i, t) in g.iter().enumerate() {
            close(
                &t.data(),
                &f[format!("weight.{name}.native.grad{i}").as_str()],
                5e-10,
            );
        }
    }
    Ok(())
}
#[test]
fn spectral_norm_vectors_values_and_mixed_hvps_match_torch() -> Result<()> {
    let f = fixtures();
    for dim in [0, 1] {
        for training in [false, true] {
            let name = format!("spectral.{dim}.{}", usize::from(training));
            let v = leaf(&[3, 4], 0.2)?;
            let x = leaf(&[2, 4], 0.4)?;
            let b = leaf(&[3], 0.7)?;
            let mut norm = SpectralNorm::new(&v, dim, 2, 1e-12, &mut Rng::new(42))?;
            norm.u.assign(&f[format!("{name}.u0").as_str()])?;
            norm.v.assign(&f[format!("{name}.v0").as_str()])?;
            if !training {
                norm.eval();
            }
            let y = x.matmul(&norm.forward(&v)?.transpose(0, 1)?)?.add(&b)?;
            close(&norm.u.data(), &f[format!("{name}.u").as_str()], 2e-12);
            close(&norm.v.data(), &f[format!("{name}.v").as_str()], 2e-12);
            check(&name, &y, &[v, x, b])?;
        }
    }
    Ok(())
}
#[test]
fn constraints_chains_and_orthogonal_coordinate_hvps_match_torch() -> Result<()> {
    let v = leaf(&[2, 3], 0.2)?;
    check(
        "positive",
        &Positive::new(0.1)?.forward(&v)?,
        std::slice::from_ref(&v),
    )?;
    check(
        "unit",
        &UnitNorm::new(-1, 1e-8)?.forward(&v)?,
        std::slice::from_ref(&v),
    )?;
    let x = leaf(&[3, 3], 0.2)?;
    check(
        "symmetric",
        &Symmetric.forward(&x)?,
        std::slice::from_ref(&x),
    )?;
    let x = leaf(&[2, 3, 3], 0.2)?;
    let q = CayleyOrthogonal.forward(&x)?;
    check("cayley", &q, std::slice::from_ref(&x))?;
    let gram = q.transpose_dim(-2, -1)?.matmul(&q)?.data();
    for (i, &v) in gram.iter().enumerate() {
        assert!((v - if i % 9 / 3 == i % 3 { 1. } else { 0. }).abs() < 1e-12);
    }
    let positive = ParametrizedTensor::new(leaf(&[2, 3], 0.2)?)?
        .add(Positive::new(0.1)?)
        .add(UnitNorm::new(-1, 1e-8)?);
    let value = positive.value()?;
    assert!(value.data().iter().all(|&v| v > 0.0));
    close(
        &value.square()?.sum_dim(-1, false)?.data(),
        &[1., 1.],
        1e-12,
    );
    Ok(())
}
#[test]
fn spectral_double_forward_and_recompute_keep_independent_buffer_snapshots() -> Result<()> {
    let v = leaf(&[2, 3], 0.4)?;
    let norm = SpectralNorm::new(&v, 0, 1, 1e-12, &mut Rng::new(2))?;
    let first = norm.forward(&v)?;
    let second = norm.forward(&v)?;
    let loss = first.square()?.sum()?.add(&second.tanh()?.sum()?)?;
    let h = loss.hvp(&v, &Tensor::ones(&[2, 3])?, false)?;
    assert!(h.data().iter().all(|v| v.is_finite()));
    loss.backward()?;
    let layer = Linear::new(3, 2, true, &mut Rng::new(2))?;
    let model = CheckpointModule::new(ParametrizedLinear::spectral_norm(
        layer,
        0,
        1,
        1e-12,
        &mut Rng::new(3),
    )?);
    let x = leaf(&[4, 3], 0.7)?;
    let y = model.forward(&x)?;
    let saved = model
        .named_buffers()
        .iter()
        .map(|(_, t)| t.data())
        .collect::<Vec<_>>();
    y.square()?.sum()?.backward()?;
    assert_eq!(
        saved,
        model
            .named_buffers()
            .iter()
            .map(|(_, t)| t.data())
            .collect::<Vec<_>>()
    );
    assert!(x.grad().is_some());
    Ok(())
}
static ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-param-{}-{}.nfg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn model(seed: u64) -> Result<ParametrizedLinear> {
    ParametrizedLinear::spectral_norm(
        Linear::new(3, 2, true, &mut Rng::new(seed))?,
        0,
        2,
        1e-12,
        &mut Rng::new(seed + 1),
    )
}
fn update(model: &impl Module, opt: &mut impl Optimizer, input: &Tensor) -> Result<()> {
    opt.zero_grad();
    model.forward(input)?.square()?.mean()?.backward()?;
    opt.step()
}
#[test]
fn training_checkpoint_restores_parametrized_optimizer_and_spectral_trajectory() -> Result<()> {
    let a = model(2)?;
    let mut optimizer = Adam::new(a.parameters(), 0.01)?;
    let x = Tensor::new(vec![0.2, 0.4, 0.7, 0.3, -0.2, 0.5], vec![2, 3])?;
    for _ in 0..4 {
        update(&a, &mut optimizer, &x)?;
    }
    let path = Temp::new();
    checkpoint::save_training_checkpoint(&path.0, &a, &optimizer)?;
    let b = model(55)?;
    let ids = b.parameters().iter().map(Tensor::id).collect::<Vec<_>>();
    let mut restored = Adam::new(b.parameters(), 0.9)?;
    checkpoint::load_training_checkpoint(&path.0, &b, &mut restored)?;
    assert_eq!(
        ids,
        b.parameters().iter().map(Tensor::id).collect::<Vec<_>>()
    );
    update(&a, &mut optimizer, &x)?;
    update(&b, &mut restored, &x)?;
    assert_eq!(optimizer.state_dict(), restored.state_dict());
    for ((_, a), (_, b)) in a.state_dict().iter().zip(b.state_dict()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}
#[test]
fn vectors_deduplicate_ties_preserve_strides_and_reject_alias_conflicts_atomically() -> Result<()> {
    let a = Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], vec![2, 3])?;
    let transpose = a.transpose(0, 1)?.detach();
    let parameters = [a.clone(), a.clone(), transpose.clone()];
    let vector = parameters_to_vector(&parameters)?;
    assert_eq!(
        vector.data(),
        [1., 2., 3., 4., 5., 6., 1., 4., 2., 5., 3., 6.]
    );
    let values = Tensor::new(
        vec![10., 11., 12., 13., 14., 15., 10., 13., 11., 14., 12., 15.],
        vec![12],
    )?;
    vector_to_parameters(&values, &parameters)?;
    assert_eq!(a.data(), [10., 11., 12., 13., 14., 15.]);
    assert_eq!(transpose.strides(), [1, 3]);
    let before = a.data();
    let version = a.version();
    let bad = Tensor::new(
        vec![10., 11., 12., 13., 14., 15., 10., 13., 11., 14., 12., 99.],
        vec![12],
    )?;
    assert!(vector_to_parameters(&bad, &parameters).is_err());
    assert_eq!(a.data(), before);
    assert_eq!(a.version(), version);
    let source = a.flatten()?;
    vector_to_parameters(&source, std::slice::from_ref(&a))?;
    assert_eq!(a.data(), before);
    let output = parameters_to_vector(std::slice::from_ref(&a))?;
    output.square()?.sum()?.backward()?;
    assert!(a.grad().is_some());
    vector_to_parameters(&Tensor::zeros(&[0])?, &[])?;
    Ok(())
}
#[test]
fn pruning_masks_f32_modes_and_invalid_candidates_have_explicit_contracts() -> Result<()> {
    let a = Tensor::parameter(vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6], vec![2, 3])?;
    let mask = PruningMask::magnitude(&a, 0.5)?;
    assert_eq!(mask.mask.data(), [0., 0., 0., 1., 1., 1.]);
    let model = ParametrizedTensor::new(a.clone())?.add(mask);
    let value = model.value()?;
    value.sum()?.backward()?;
    assert_eq!(a.grad().unwrap(), [0., 0., 0., 1., 1., 1.]);
    let state = model
        .state_dict()
        .into_iter()
        .map(|(n, t)| (n, t.copy()))
        .collect::<std::collections::BTreeMap<_, _>>();
    state["0.mask"].assign(&[0.5; 6])?;
    state["original"].assign(&[9.; 6])?;
    let version = a.version();
    assert!(model.load_state_dict(&state).is_err());
    assert_eq!(a.version(), version);
    let mut layer = model_from_f32()?;
    layer.eval();
    let modes = layer.named_mode_states();
    layer.train();
    layer.load_mode_states(&modes)?;
    assert!(!layer.is_training());
    assert_eq!(
        layer
            .forward(&Tensor::full(&[2, 3], 0.2, DType::F32)?)?
            .dtype(),
        DType::F32
    );
    assert!(WeightNorm::new(&Tensor::zeros(&[2, 3])?, Some(0)).is_err());
    let mut rng = Rng::new(7);
    let saved = rng.state_dict();
    assert!(SpectralNorm::new(&Tensor::zeros(&[2, 3])?, 0, 1, 1e-12, &mut rng).is_err());
    assert_eq!(rng.state_dict(), saved);
    assert!(Positive::new(-1.0).is_err());
    assert!(PruningMask::new(Tensor::new(vec![0.5], vec![1])?).is_err());
    no_grad(|| layer.forward(&Tensor::full(&[2, 3], 0.2, DType::F32)?))?;
    Ok(())
}
fn model_from_f32() -> Result<ParametrizedLinear> {
    let model = model(6)?;
    model.to_dtype(DType::F32)?;
    Ok(model)
}

#[test]
fn arbitrary_weight_dimension_constraints_match_multidimensional_torch_hvps() -> Result<()> {
    let values = fixtures();
    let weight = leaf(&[2, 3, 4], 0.2)?;
    let norm = SpectralNorm::new(&weight, 1, 2, 1e-12, &mut Rng::new(5))?;
    norm.u.assign(&values["spectral.nd.u0"])?;
    norm.v.assign(&values["spectral.nd.v0"])?;
    check(
        "spectral.nd",
        &norm.forward(&weight)?,
        std::slice::from_ref(&weight),
    )?;
    let norm = WeightNorm::new(&weight, Some(1))?;
    norm.magnitude.assign(&values["weight.nd.g"])?;
    check(
        "weight.nd",
        &norm.forward(&weight)?,
        &[weight, norm.magnitude.clone()],
    )?;
    let zero = Tensor::parameter(vec![0.0], vec![1])?;
    let soft = Positive::new(0.0)?.forward(&zero)?;
    close(
        &soft.gradients(std::slice::from_ref(&zero), None, true)?[0].data(),
        &[0.5],
        1e-12,
    );
    close(&soft.hessian(&zero)?.data(), &[0.25], 1e-12);
    Ok(())
}
