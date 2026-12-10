use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Error, Result, Tensor,
    nn::{Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
    train::{AveragingStrategy, ModelAverager},
};

#[derive(Debug)]
struct Toy {
    weight: Tensor,
    mean: Tensor,
    count: Tensor,
    limit: Option<f64>,
}
impl Toy {
    fn new(dtype: DType) -> Result<Self> {
        Ok(Self {
            weight: Tensor::full(&[2], 0.0, dtype)?,
            mean: Tensor::full(&[1], 0.0, dtype)?,
            count: Tensor::from_i64(vec![0], vec![])?,
            limit: None,
        })
    }
    fn values(&self, step: usize) -> Result<()> {
        self.weight
            .assign(&[0.2 + step as f64 * 0.3, -0.4 + step as f64 * 0.2])?;
        self.mean.assign(&[0.5 + step as f64 * 0.4])?;
        self.count.assign_tensor(&Tensor::from_i64(
            vec![(1_i64 << 53) + step as i64],
            vec![],
        )?)
    }
}
impl Module for Toy {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.weight)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("mean".into(), self.mean.clone()),
            ("count".into(), self.count.clone()),
        ]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        if self
            .limit
            .is_some_and(|limit| state["weight"].data().iter().any(|&v| v > limit))
        {
            return Err(Error::InvalidArgument("semantic weight limit".into()));
        }
        Ok(())
    }
}
fn fixtures() -> HashMap<&'static str, Vec<f64>> {
    include_str!("fixtures/model_averaging_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let (n, v) = line.split_once('=').unwrap();
            (n, v.split(',').map(|v| v.parse().unwrap()).collect())
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{a} != {b}");
    }
}
fn snapshot(model: &impl Module) -> Result<Vec<u8>> {
    xiyiml::checkpoint::encode_named_tensors(
        &model
            .named_parameters()
            .into_iter()
            .chain(model.named_buffers())
            .collect::<Vec<_>>(),
    )
}

#[test]
fn swa_ema_parameter_and_buffer_trajectories_match_pytorch() -> Result<()> {
    let f = fixtures();
    for (dtype, prefix, tol) in [
        (DType::F64, "float64", 1e-12),
        (DType::F32, "float32", 2e-6),
    ] {
        for (name, strategy) in [
            ("swa", AveragingStrategy::Stochastic),
            ("ema", AveragingStrategy::Exponential { decay: 0.7 }),
            ("ema0", AveragingStrategy::Exponential { decay: 0.0 }),
            ("ema1", AveragingStrategy::Exponential { decay: 1.0 }),
        ] {
            for use_buffers in [false, true] {
                let model = Toy::new(dtype)?;
                let eval = Toy::new(dtype)?;
                let id = eval.weight.id();
                let mut average = ModelAverager::new(strategy, use_buffers)?;
                for step in 0..5 {
                    model.values(step)?;
                    let source = snapshot(&model)?;
                    average.update(&model)?;
                    assert_eq!(snapshot(&model)?, source);
                    assert_eq!(average.num_averaged(), step as u64 + 1);
                    average.copy_to(&eval)?;
                    assert_eq!(eval.weight.id(), id);
                    let key = format!("{prefix}.{name}.{}.{step}", usize::from(use_buffers));
                    close(
                        &eval.weight.data(),
                        &f[format!("{key}.weight").as_str()],
                        tol,
                    );
                    close(&eval.mean.data(), &f[format!("{key}.mean").as_str()], tol);
                    assert_eq!(eval.count.data_i64()?, vec![(1_i64 << 53) + step as i64]);
                }
            }
        }
    }
    Ok(())
}
#[test]
fn averaging_snapshots_are_independent_and_invalid_updates_are_transactional() -> Result<()> {
    let model = Toy::new(DType::F64)?;
    model.values(0)?;
    let eval = Toy::new(DType::F64)?;
    let mut avg = ModelAverager::new(AveragingStrategy::Stochastic, true)?;
    assert!(avg.copy_to(&eval).is_err());
    avg.update(&model)?;
    model.values(4)?;
    avg.copy_to(&eval)?;
    close(&eval.weight.data(), &[0.2, -0.4], 0.0);
    eval.weight.assign(&[9., 9.])?;
    avg.copy_to(&eval)?;
    close(&eval.weight.data(), &[0.2, -0.4], 0.0);
    let before = avg.to_bytes()?;
    model.weight.assign(&[f64::NAN, 0.0])?;
    assert!(avg.update(&model).is_err());
    assert_eq!(avg.to_bytes()?, before);
    model.weight.assign(&[1., 2.])?;
    model.weight.to_dtype_in_place(DType::F32)?;
    assert!(avg.update(&model).is_err());
    assert_eq!(avg.to_bytes()?, before);
    assert!(ModelAverager::new(AveragingStrategy::Exponential { decay: -0.1 }, false).is_err());
    assert!(ModelAverager::new(AveragingStrategy::Exponential { decay: f64::NAN }, false).is_err());
    Ok(())
}
#[test]
fn averaging_copy_checks_semantics_without_partial_parameter_or_buffer_writes() -> Result<()> {
    let source = Toy::new(DType::F64)?;
    source.values(4)?;
    let mut avg = ModelAverager::new(AveragingStrategy::Stochastic, true)?;
    avg.update(&source)?;
    let mut target = Toy::new(DType::F64)?;
    target.limit = Some(0.3);
    let bytes = snapshot(&target)?;
    let versions = target
        .named_parameters()
        .into_iter()
        .chain(target.named_buffers())
        .map(|(_, t)| t.version())
        .collect::<Vec<_>>();
    assert!(avg.copy_to(&target).is_err());
    assert_eq!(snapshot(&target)?, bytes);
    assert_eq!(
        versions,
        target
            .named_parameters()
            .into_iter()
            .chain(target.named_buffers())
            .map(|(_, t)| t.version())
            .collect::<Vec<_>>()
    );
    Ok(())
}
#[derive(Debug)]
struct Pair {
    a: Tensor,
    b: Tensor,
}
impl Module for Pair {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.matmul(&self.a)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("a".into(), self.a.clone()), ("b".into(), self.b.clone())]
    }
}
#[test]
fn copy_into_strided_and_tied_models_preserves_aliases_or_rejects_conflicts() -> Result<()> {
    let a = Tensor::parameter(vec![1., 2., 3., 4.], vec![2, 2])?;
    let b = a.transpose(0, 1)?.detach();
    let source = Pair {
        a: a.clone(),
        b: b.clone(),
    };
    let mut avg = ModelAverager::new(AveragingStrategy::Stochastic, false)?;
    avg.update(&source)?;
    let x = Tensor::parameter(vec![0.; 4], vec![2, 2])?;
    let y = x.transpose(0, 1)?.detach();
    let target = Pair { a: x.clone(), b: y };
    let id = target.a.id();
    avg.copy_to(&target)?;
    assert_eq!(target.a.id(), id);
    assert_eq!(target.b.strides(), [1, 2]);
    assert_eq!(target.a.data(), a.data());
    let independent = Pair {
        a: Tensor::ones(&[2, 2])?,
        b: Tensor::full(&[2, 2], 9.0, DType::F64)?,
    };
    let mut conflict = ModelAverager::new(AveragingStrategy::Stochastic, false)?;
    conflict.update(&independent)?;
    let before = snapshot(&target)?;
    let version = target.a.version();
    assert!(conflict.copy_to(&target).is_err());
    assert_eq!(snapshot(&target)?, before);
    assert_eq!(target.a.version(), version);
    let tied = Pair {
        a: x.clone(),
        b: x.clone(),
    };
    assert!(avg.copy_to(&tied).is_err());
    assert_eq!(target.a.version(), version);
    Ok(())
}
static ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-average-{}-{}.nfg",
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
#[test]
fn averaging_state_file_and_bytes_restore_exact_future_updates() -> Result<()> {
    let model = Toy::new(DType::F32)?;
    let mut avg = ModelAverager::new(AveragingStrategy::Exponential { decay: 0.83 }, true)?;
    for step in 0..3 {
        model.values(step)?;
        avg.update(&model)?;
    }
    let bytes = avg.to_bytes()?;
    let mut restored = ModelAverager::from_bytes(&bytes)?;
    let records = avg.state_dict()?;
    let mut from_state = ModelAverager::from_state_dict(records)?;
    let path = Temp::new();
    avg.save(&path.0)?;
    let mut from_file = ModelAverager::load(&path.0)?;
    for step in 3..7 {
        model.values(step)?;
        for value in [&mut avg, &mut restored, &mut from_state, &mut from_file] {
            value.update(&model)?;
        }
    }
    assert_eq!(avg.to_bytes()?, restored.to_bytes()?);
    assert_eq!(avg.to_bytes()?, from_state.to_bytes()?);
    assert_eq!(avg.to_bytes()?, from_file.to_bytes()?);
    let mut bad = bytes;
    let middle = bad.len() / 2;
    bad[middle] ^= 1;
    assert!(ModelAverager::from_bytes(&bad).is_err());
    Ok(())
}
#[test]
fn averaging_model_can_be_evaluated_without_replacing_trainable_parameters() -> Result<()> {
    let model = Linear::new(2, 1, false, &mut Rng::new(3))?;
    let eval = Linear::new(2, 1, false, &mut Rng::new(8))?;
    let mut optimizer = Sgd::new(model.parameters(), 0.2)?;
    let mut avg = ModelAverager::new(AveragingStrategy::Stochastic, false)?;
    let x = Tensor::new(vec![1., 0., 0., 1., 1., 1.], vec![3, 2])?;
    let y = Tensor::new(vec![1., 2., 3.], vec![3, 1])?;
    let ids = model
        .parameters()
        .iter()
        .map(Tensor::id)
        .collect::<Vec<_>>();
    for step in 0..80 {
        optimizer.zero_grad();
        xiyiml::loss::mse(&model.forward(&x)?, &y)?.backward()?;
        optimizer.step()?;
        if step >= 40 {
            avg.update(&model)?;
        }
    }
    let original = snapshot(&model)?;
    avg.copy_to(&eval)?;
    assert_eq!(snapshot(&model)?, original);
    assert_eq!(
        ids,
        model
            .parameters()
            .iter()
            .map(Tensor::id)
            .collect::<Vec<_>>()
    );
    assert!(xiyiml::loss::mse(&eval.forward(&x)?, &y)?.item()? < 0.1);
    Ok(())
}

#[test]
fn averaging_count_keeps_all_u64_bits_and_overflow_does_not_commit() -> Result<()> {
    let model = Toy::new(DType::F64)?;
    model.values(0)?;
    let mut avg = ModelAverager::new(AveragingStrategy::Stochastic, true)?;
    avg.update(&model)?;
    let records = avg.state_dict()?;
    records
        .iter()
        .find(|(n, _)| n == "parameter/weight")
        .unwrap()
        .1
        .assign(&[99., 99.])?;
    let eval = Toy::new(DType::F64)?;
    avg.copy_to(&eval)?;
    assert_eq!(eval.weight.data(), [0.2, -0.4]);
    let near_max = avg.state_dict()?;
    near_max
        .iter()
        .find(|(n, _)| n == "averager/count")
        .unwrap()
        .1
        .assign_tensor(&Tensor::from_i64(
            vec![i64::from(u32::MAX) - 1, i64::from(u32::MAX)],
            vec![2],
        )?)?;
    let mut avg = ModelAverager::from_state_dict(near_max)?;
    assert_eq!(avg.num_averaged(), u64::MAX - 1);
    avg.update(&model)?;
    assert_eq!(avg.num_averaged(), u64::MAX);
    let bytes = avg.to_bytes()?;
    let roundtrip = ModelAverager::from_bytes(&bytes)?;
    assert_eq!(roundtrip.num_averaged(), u64::MAX);
    model.values(2)?;
    assert!(avg.update(&model).is_err());
    assert_eq!(avg.to_bytes()?, bytes);
    let invalid = avg.state_dict()?;
    invalid
        .iter()
        .find(|(n, _)| n == "averager/count")
        .unwrap()
        .1
        .assign_tensor(&Tensor::from_i64(vec![-1, 0], vec![2])?)?;
    assert!(ModelAverager::from_state_dict(invalid).is_err());
    let empty = ModelAverager::new(AveragingStrategy::Stochastic, false)?;
    let mut restored = ModelAverager::from_bytes(&empty.to_bytes()?)?;
    assert_eq!(restored.num_averaged(), 0);
    restored.update(&model)?;
    Ok(())
}

#[test]
fn copy_schema_is_checked_before_calling_shape_assuming_semantic_hooks() -> Result<()> {
    let model = Pair {
        a: Tensor::ones(&[2, 2])?,
        b: Tensor::ones(&[2, 2])?,
    };
    let mut avg = ModelAverager::new(AveragingStrategy::Stochastic, false)?;
    avg.update(&model)?;
    let mut target = Toy::new(DType::F64)?;
    target.limit = Some(1.0);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| avg.copy_to(&target)));
    assert!(
        outcome.is_ok(),
        "invalid source schema must not reach semantic hooks"
    );
    assert!(outcome.unwrap().is_err());
    Ok(())
}
