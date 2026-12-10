use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs,
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::*,
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
    safetensors,
};
fn fixtures() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/lazy_layers_cpu.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (n, v) = l.split_once('|').unwrap();
            (
                n,
                v.split(',')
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
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{i}: {a} != {b} tol {tol}"
        );
    }
}
fn config<const D: usize>(transposed: bool) -> LazyConvConfig<D> {
    let mut c = LazyConvConfig::new(6, [2; D]);
    c.groups = 2;
    if transposed {
        c.stride = [2; D];
        c.padding = [1; D];
        c.output_padding = [1; D];
    }
    c
}
fn factory(name: &str) -> Result<Box<dyn Module>> {
    let bn = LazyBatchNormConfig {
        eps: 0.003,
        momentum: None,
        ..Default::default()
    };
    let instance = LazyInstanceNormConfig {
        eps: 0.003,
        momentum: 0.2,
        affine: true,
        track_running_stats: true,
    };
    Ok(match name {
        "linear" => Box::new(LazyLinear::new(4, true, 7)?),
        "conv1" => Box::new(LazyConv1d::new(config(false), 7)?),
        "conv2" => Box::new(LazyConv2d::new(config(false), 7)?),
        "conv3" => Box::new(LazyConv3d::new(config(false), 7)?),
        "transpose1" => Box::new(LazyConvTranspose1d::new(config(true), 7)?),
        "transpose2" => Box::new(LazyConvTranspose2d::new(config(true), 7)?),
        "transpose3" => Box::new(LazyConvTranspose3d::new(config(true), 7)?),
        "bn1" => Box::new(LazyBatchNorm1d::with_config(bn)?),
        "bn2" => Box::new(LazyBatchNorm2d::with_config(bn)?),
        "bn3" => Box::new(LazyBatchNorm3d::with_config(bn)?),
        "in1" => Box::new(LazyInstanceNorm1d::with_config(instance)?),
        "in2" => Box::new(LazyInstanceNorm2d::with_config(instance)?),
        "in3" => Box::new(LazyInstanceNorm3d::with_config(instance)?),
        _ => unreachable!(),
    })
}
fn check(case: &str) -> Result<()> {
    let refs = fixtures();
    let shape = match case {
        "linear" => vec![2, 3],
        "conv1" => vec![2, 4, 3],
        "conv2" => vec![2, 4, 3, 3],
        "conv3" => vec![2, 4, 3, 3, 3],
        "transpose1" => vec![2, 4, 2],
        "transpose2" => vec![2, 4, 2, 2],
        "transpose3" => vec![2, 4, 2, 2, 2],
        "bn1" | "in1" => vec![2, 3, 4],
        "bn2" | "in2" => vec![2, 3, 2, 3],
        _ => vec![2, 3, 2, 2, 2],
    };
    for dtype in [DType::F64, DType::F32] {
        let name = format!("{case}.{}", if dtype == DType::F64 { "f64" } else { "f32" });
        let input = Tensor::new_with_dtype(
            refs[format!("{name}.x").as_str()].clone(),
            shape.clone(),
            dtype,
        )?;
        input.set_requires_grad(true)?;
        let module = factory(case)?;
        assert!(module.trainable_parameters().is_err());
        module.to_dtype(dtype)?;
        no_grad(|| module.forward(&input))?;
        module.validate_initialized()?;
        let state = module
            .state_dict()
            .into_iter()
            .map(|(n, t)| {
                let values = refs[format!("{name}.state.{n}").as_str()].clone();
                Tensor::new_with_dtype(values, t.shape(), t.dtype()).map(|v| (n, v))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        module.load_state_dict(&state)?;
        let out = module.forward(&input)?;
        let tol = if dtype == DType::F64 { 4e-9 } else { 2e-3 };
        close(&out.data(), &refs[format!("{name}.out").as_str()], tol);
        for (key, value) in module.named_buffers() {
            close(
                &value.data(),
                &refs[format!("{name}.buffer.{key}").as_str()],
                tol,
            );
        }
        let mut args = vec![input];
        args.extend(module.parameters());
        let seed = Tensor::new_with_dtype(
            (0..out.numel()).map(|i| 0.2 + i as f64 * 0.003).collect(),
            out.shape(),
            dtype,
        )?;
        let gradients = out
            .square()?
            .mul(&seed)?
            .sum()?
            .gradients(&args, None, true)?;
        let mut dot = Tensor::full(&[], 0.0, dtype)?;
        for (i, g) in gradients.iter().enumerate() {
            close(&g.data(), &refs[format!("{name}.g{i}").as_str()], tol);
            let v = Tensor::new_with_dtype(
                (0..g.numel()).map(|j| 0.11 + j as f64 * 0.015).collect(),
                g.shape(),
                dtype,
            )?;
            dot = dot.add(&g.mul(&v)?.sum()?)?;
        }
        for (i, h) in dot.gradients(&args, None, false)?.iter().enumerate() {
            close(&h.data(), &refs[format!("{name}.h{i}").as_str()], tol * 2.0);
        }
    }
    Ok(())
}
#[test]
fn linear_and_convolution_lazy_forward_joint_hvp_match_native() -> Result<()> {
    for c in ["linear", "conv1", "conv2", "conv3"] {
        check(c)?;
    }
    Ok(())
}
#[test]
fn transposed_convolution_lazy_forward_joint_hvp_match_native() -> Result<()> {
    for c in ["transpose1", "transpose2", "transpose3"] {
        check(c)?;
    }
    Ok(())
}
#[test]
fn batch_norm_lazy_buffers_and_joint_hvp_match_native() -> Result<()> {
    for c in ["bn1", "bn2", "bn3"] {
        check(c)?;
    }
    Ok(())
}
#[test]
fn instance_norm_lazy_buffers_and_joint_hvp_match_native() -> Result<()> {
    for c in ["in1", "in2", "in3"] {
        check(c)?;
    }
    Ok(())
}

#[test]
fn materialize_is_atomic_and_preserves_dtype_mode_and_normalization_statistics() -> Result<()> {
    let mut layer = LazyLinear::new(2, true, 9)?;
    layer.eval();
    layer.to_dtype(DType::F32)?;
    let rng = layer.rng_states();
    assert!(
        layer
            .materialize(&Tensor::new(vec![1.0], vec![1])?)
            .is_err()
    );
    assert!(!layer.is_initialized());
    assert_eq!(layer.rng_states(), rng);
    let input = Tensor::new_with_dtype(vec![0.1; 6], vec![2, 3], DType::F32)?;
    layer.materialize(&input)?;
    assert_eq!(layer.in_features(), Some(3));
    assert_eq!(layer.dtype(), DType::F32);
    assert!(!layer.is_training());
    let names = layer.named_parameters();
    let id = names[0].1.id();
    layer.materialize(&Tensor::zeros(&[99])?)?; // already materialized is a no-op
    assert_eq!(layer.named_parameters()[0].1.id(), id);
    assert!(
        layer
            .forward(&Tensor::new_with_dtype(
                vec![0.0; 8],
                vec![2, 4],
                DType::F32
            )?)
            .is_err()
    );
    let bn = LazyBatchNorm1d::new(1e-5)?;
    bn.materialize(&Tensor::new(vec![1., 2., 4., 7., 3., 5.], vec![3, 2])?)?;
    let state = bn.state_dict();
    assert_eq!(state["num_batches_tracked"].data_i64()?, vec![0]);
    assert_eq!(state["running_mean"].data(), vec![0., 0.]);
    bn.forward(&Tensor::new(vec![1., 2., 4., 7., 3., 5.], vec![3, 2])?)?;
    assert_eq!(bn.state_dict()["num_batches_tracked"].data_i64()?, vec![1]);
    let failing = LazyBatchNorm1d::new(1e-5)?;
    assert!(failing.forward(&Tensor::ones(&[1, 3])?).is_err());
    assert!(!failing.is_initialized());
    Ok(())
}

#[test]
fn unbatched_convolutions_and_instance_norm_keep_expected_shapes() -> Result<()> {
    let a = LazyConv1d::new(LazyConvConfig::new(2, [2]), 1)?;
    assert_eq!(a.forward(&Tensor::ones(&[3, 4])?)?.shape(), vec![2, 3]);
    let b = LazyConv2d::new(LazyConvConfig::new(2, [2, 2]), 1)?;
    assert_eq!(
        b.forward(&Tensor::ones(&[3, 4, 4])?)?.shape(),
        vec![2, 3, 3]
    );
    let c = LazyConv3d::new(LazyConvConfig::new(2, [2, 2, 2]), 1)?;
    assert_eq!(
        c.forward(&Tensor::ones(&[3, 3, 3, 3])?)?.shape(),
        vec![2, 2, 2, 2]
    );
    let transpose = LazyConvTranspose2d::new(LazyConvConfig::new(2, [2, 2]), 1)?;
    assert_eq!(
        transpose.forward(&Tensor::ones(&[3, 2, 2])?)?.shape(),
        vec![2, 3, 3]
    );
    let instance = LazyInstanceNorm2d::new(1e-5)?;
    assert_eq!(
        instance
            .forward(&Tensor::new(
                (0..24).map(|i| i as f64 * 0.1).collect(),
                vec![2, 3, 4]
            )?)?
            .shape(),
        vec![2, 3, 4]
    );
    assert_eq!(instance.num_features(), Some(2));
    assert!(instance.parameters().is_empty());
    assert!(instance.named_buffers().is_empty());
    Ok(())
}

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-lazy-{}-{}.nfg",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn partial_models_reject_binding_serialization_and_training_until_materialized() -> Result<()> {
    let mut model = Sequential::new()
        .add(Linear::new(2, 3, true, &mut Rng::new(2))?)
        .add(LazyLinear::new(1, true, 7)?);
    let path = Temp::new();
    assert!(!model.parameters().is_empty());
    assert!(model.trainable_parameters().is_err());
    assert!(model.try_state_dict().is_err());
    assert!(checkpoint::save_model(&path.0, &model).is_err());
    assert!(!path.0.exists());
    assert!(safetensors::save_model(&path.0, &model, BTreeMap::new()).is_err());
    assert!(!path.0.exists());
    let before = model
        .named_parameters()
        .iter()
        .map(|(_, t)| t.data())
        .collect::<Vec<_>>();
    let mut incomplete = Adam::new(model.parameters(), 0.01)?;
    let data = xiyiml::data::TensorDataset::new(Tensor::ones(&[4, 2])?, Tensor::ones(&[4, 1])?)?;
    let cfg = xiyiml::train::TrainConfig {
        epochs: 1,
        ..Default::default()
    };
    assert!(
        xiyiml::train::fit(
            &mut model,
            &mut incomplete,
            &data,
            None,
            xiyiml::train::Task::Regression,
            &cfg
        )
        .is_err()
    );
    assert_eq!(
        before,
        model
            .named_parameters()
            .iter()
            .map(|(_, t)| t.data())
            .collect::<Vec<_>>()
    );
    no_grad(|| model.forward(data.inputs()))?;
    let mut complete = Adam::new(model.trainable_parameters()?, 0.01)?;
    xiyiml::train::fit(
        &mut model,
        &mut complete,
        &data,
        None,
        xiyiml::train::Task::Regression,
        &cfg,
    )?;
    checkpoint::save_model(&path.0, &model)?;
    Ok(())
}

#[test]
fn materialized_lazy_model_optimizer_and_rng_checkpoint_next_step_are_exact() -> Result<()> {
    let build = |seed: u64| -> Result<_> {
        Ok(Sequential::new()
            .add(LazyLinear::new(3, true, seed)?)
            .add(Tanh)
            .add(LazyLinear::new(1, true, seed + 1)?))
    };
    let input = Tensor::new(vec![0.2, -0.1, 0.7, 0.3, -0.4, 0.9], vec![3, 2])?;
    let target = Tensor::new(vec![0.1, -0.2, 0.5], vec![3, 1])?;
    let model = build(3)?;
    no_grad(|| model.forward(&input))?;
    let mut optimizer = Adam::new(model.trainable_parameters()?, 0.02)?;
    for _ in 0..3 {
        optimizer.zero_grad();
        xiyiml::loss::mse(&model.forward(&input)?, &target)?.backward()?;
        optimizer.step()?;
    }
    let path = Temp::new();
    checkpoint::save_training_checkpoint(&path.0, &model, &optimizer)?;
    let restored = build(91)?;
    assert!(checkpoint::load_model(&path.0, &restored).is_err());
    no_grad(|| restored.forward(&input))?;
    let mut restored_optimizer = Adam::new(restored.trainable_parameters()?, 0.02)?;
    checkpoint::load_training_checkpoint(&path.0, &restored, &mut restored_optimizer)?;
    assert_eq!(model.rng_states(), restored.rng_states());
    for (model, optimizer) in [
        (&model, &mut optimizer),
        (&restored, &mut restored_optimizer),
    ] {
        optimizer.zero_grad();
        xiyiml::loss::mse(&model.forward(&input)?, &target)?.backward()?;
        optimizer.step()?;
    }
    assert_eq!(optimizer.state_dict(), restored_optimizer.state_dict());
    for (a, b) in model.parameters().iter().zip(restored.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}

#[test]
fn failed_convolution_inference_does_not_consume_rng_and_retry_is_reproducible() -> Result<()> {
    let layer = LazyConv2d::new(config(false), 42)?;
    let before = layer.rng_states();
    assert!(layer.forward(&Tensor::ones(&[2, 3, 3, 3])?).is_err());
    assert!(layer.forward(&Tensor::ones(&[2, 4, 1, 1])?).is_err());
    assert!(!layer.is_initialized());
    assert_eq!(layer.rng_states(), before);
    let input = Tensor::ones(&[2, 4, 3, 3])?;
    let first = layer.forward(&input)?;
    let other = LazyConv2d::new(config(false), 42)?;
    let second = other.forward(&input)?;
    assert_eq!(first.data(), second.data());
    assert_eq!(layer.rng_states(), other.rng_states());
    assert!(LazyLinear::new(0, true, 1).is_err());
    assert!(layer.to_dtype(DType::I64).is_err());
    assert!(LazyBatchNorm2d::new(f64::NAN).is_err());
    Ok(())
}

#[test]
fn lazy_amp_and_checkpoint_module_materialization_respect_the_explicit_boundary() -> Result<()> {
    let layer = LazyLinear::new(2, true, 6)?;
    layer.to_dtype(DType::F32)?;
    let input =
        Tensor::new_with_dtype(vec![0.1, 0.3, -0.4, 0.7, 0.2, -0.1], vec![2, 3], DType::F32)?;
    let output = xiyiml::amp::autocast(Default::default(), || layer.forward(&input))?;
    assert!(layer.is_initialized());
    assert_eq!(output.dtype(), DType::BF16);
    output.to_dtype(DType::F32)?.square()?.sum()?.backward()?;
    assert!(
        layer.parameters().iter().all(|p| p.dtype() == DType::F32
            && p.grad().is_some_and(|g| g.iter().all(|v| v.is_finite())))
    );
    let wrapped = xiyiml::autograd::CheckpointModule::new(LazyLinear::new(2, true, 6)?);
    assert!(wrapped.forward(&Tensor::ones(&[2, 3])?).is_err());
    no_grad(|| wrapped.forward(&Tensor::ones(&[2, 3])?))?;
    wrapped.validate_initialized()?;
    let x = Tensor::parameter(vec![0.3; 6], vec![2, 3])?;
    let value = wrapped.forward(&x)?.square()?.sum()?;
    let h = value.hvp(&x, &x.ones_like()?, false)?;
    assert!(h.data().iter().all(|v| v.is_finite()));
    let mut norm = LazyBatchNorm2d::new(1e-5)?;
    norm.eval();
    norm.to_dtype(DType::F32)?;
    let output = norm.forward(&Tensor::new_with_dtype(
        vec![0.2; 24],
        vec![2, 3, 2, 2],
        DType::F32,
    )?)?;
    assert_eq!(output.dtype(), DType::F32);
    assert!(!norm.is_training());
    assert_eq!(
        norm.state_dict()["num_batches_tracked"].data_i64()?,
        vec![0]
    );
    Ok(())
}

#[test]
fn outer_dtype_migration_reaches_uninitialized_layers_through_nested_containers() -> Result<()> {
    let build = |seed| -> Result<_> {
        let network = Rc::new(RefCell::new(
            Sequential::new()
                .add(LazyLinear::new(4, true, seed)?)
                .add(Tanh)
                .add(LazyLinear::new(2, true, seed + 1)?),
        ));
        let mut list = ModuleList::new();
        list.push(xiyiml::autograd::CheckpointModule::from_shared(
            network.clone(),
            Default::default(),
        ));
        let mut dictionary = ModuleDict::new();
        dictionary.insert("stages", list)?;
        Ok((dictionary, network))
    };
    let input =
        Tensor::new_with_dtype(vec![0.2, -0.1, 0.6, 0.3, -0.5, 0.7], vec![2, 3], DType::F32)?;
    let target = Tensor::new_with_dtype(vec![0.1, 0.3, -0.2, 0.6], vec![2, 2], DType::F32)?;
    let (model, network) = build(11)?;
    assert!(model.parameters().is_empty());
    model.to_dtype(DType::F32)?;
    no_grad(|| network.borrow().forward(&input))?;
    assert!(model.parameters().iter().all(|p| p.dtype() == DType::F32));
    let mut optimizer = Adam::new(model.trainable_parameters()?, 0.02)?;
    let output = xiyiml::amp::autocast(Default::default(), || network.borrow().forward(&input))?;
    assert_eq!(output.dtype(), DType::BF16);
    xiyiml::loss::mse(&output.to_dtype(DType::F32)?, &target)?.backward()?;
    optimizer.step()?;
    let path = Temp::new();
    checkpoint::save_training_checkpoint(&path.0, &model, &optimizer)?;
    let (restored, restored_network) = build(97)?;
    restored.to_dtype(DType::F32)?;
    no_grad(|| restored_network.borrow().forward(&input))?;
    let mut restored_optimizer = Adam::new(restored.trainable_parameters()?, 0.02)?;
    checkpoint::load_training_checkpoint(&path.0, &restored, &mut restored_optimizer)?;
    for (network, optimizer) in [
        (&network, &mut optimizer),
        (&restored_network, &mut restored_optimizer),
    ] {
        optimizer.zero_grad();
        xiyiml::loss::mse(&network.borrow().forward(&input)?, &target)?.backward()?;
        optimizer.step()?;
    }
    assert_eq!(optimizer.state_dict(), restored_optimizer.state_dict());
    assert_eq!(model.rng_states(), restored.rng_states());
    for (left, right) in model.parameters().iter().zip(restored.parameters()) {
        assert_eq!(left.data(), right.data());
    }
    // The hook itself must keep the stored preference and current tensors in
    // agreement, even when invoked directly after initialization.
    restored.apply_dtype_preference(DType::F64)?;
    assert!(
        restored
            .parameters()
            .iter()
            .all(|p| p.dtype() == DType::F64)
    );
    assert_eq!(
        restored_network
            .borrow()
            .forward(&input.to_dtype(DType::F64)?)?
            .dtype(),
        DType::F64
    );
    Ok(())
}
