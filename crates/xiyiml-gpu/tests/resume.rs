use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig},
    checkpoint::{load_named_tensors, save_named_tensors},
    nn::{self, Module},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuAdam, GpuEma, GpuMlp, GpuTrainingState, Target};

struct File(PathBuf);
impl File {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("xiyiml-{}-{name}", std::process::id())))
    }
    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.0).unwrap()
    }
}
impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn recurrent_and_attention_dropout_replay_after_checkpoint_or_failed_step() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(240);
    let mut cfg = nn::RecurrentConfig::new(4, 4);
    cfg.dropout = 0.4;
    cfg.num_layers = 3;
    let gru = nn::Gru::new(cfg, &mut rng)?;
    let mut cfg = nn::MultiheadAttentionConfig::new(4, 2);
    cfg.dropout = 0.5;
    let attn = nn::MultiheadAttention::with_extras(
        cfg,
        nn::AttentionExtras {
            add_bias_kv: true,
            add_zero_attn: true,
        },
        &mut rng,
    )?;
    let graph = nn::ForwardGraph::build(|g, x| {
        let a = g.apply(x, &gru)?;
        let b = g.apply(a, &gru)?;
        let y = g.multihead_attention(a, b, b, &attn, true)?;
        g.multihead_attention(y, y, y, &attn, false)
    })?;
    graph.to_dtype(DType::F32)?;
    let mut live = gpu.accelerate_graph(&graph)?;
    let mut resumed = gpu.accelerate_graph(&graph)?;
    let x = gpu.upload(&Tensor::from_f32_values(
        (0..48).map(|i| i as f32 / 31. - 0.6).collect(),
        vec![2, 6, 4],
    )?)?;
    let checkpoint = File::new("attention-recurrent.nfg");
    live.step_gradients(&[&x], &[&x], 0.01)?;
    live.save_checkpoint(&checkpoint.0, &GpuTrainingState::default())?;
    let _ = resumed.load_checkpoint(&checkpoint.0)?;
    let bad = x.reshape(&[12, 4])?;
    assert!(resumed.vjp(&[&x], &[&bad]).is_err());
    let a = live.vjp(&[&x], &[&x])?;
    let b = resumed.vjp(&[&x], &[&x])?;
    assert_eq!(a.outputs[0].to_cpu()?.data(), b.outputs[0].to_cpu()?.data());
    for (left, right) in a
        .inputs
        .iter()
        .chain(&a.parameters)
        .zip(b.inputs.iter().chain(&b.parameters))
    {
        assert_eq!(
            left.as_ref().unwrap().to_cpu()?.data(),
            right.as_ref().unwrap().to_cpu()?.data()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn graph_adamw_amsgrad_streams_bn_shared_ema_and_bad_data() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(183);
    let projection = nn::Linear::new(7, 7, true, &mut rng)?;
    let fractional =
        nn::FractionalMaxPool2d::new([2; 2], nn::FractionalPoolOutput::Size([3; 2]), 93)?;
    let rrelu = nn::RRelu::new(0.1, 0.5, 47)?;
    let dropout = nn::Dropout::new(0.27, u64::MAX - 7)?;
    let norm = nn::BatchNorm1d::new(9, 1e-5, 0.2)?;
    let head = nn::Linear::new(9, 3, true, &mut rng)?;
    let graph = nn::ForwardGraph::build(|g, x| {
        let p = g.apply_named(x, "projection", &projection)?;
        let y = g.apply(p, &fractional)?;
        let flat = g.reshape(y, &[-1, 9])?;
        let h = g.apply_named(flat, "norm", &norm)?;
        let h = g.apply(h, &rrelu)?;
        let a = g.apply(h, &dropout)?;
        let b = g.apply(h, &dropout)?;
        let a = g.apply_named(a, "left", &head)?;
        let b = g.apply_named(b, "right", &head)?;
        g.add(a, b)
    })?;
    graph.to_dtype(DType::F32)?;
    let x = gpu.upload(&Tensor::from_f32_values(
        (0..196).map(|i| (i % 13) as f32 / 7. - 1.).collect(),
        vec![4, 1, 7, 7],
    )?)?;
    let target = Target::Classes(&[2, 0, 1, 1]);
    let mut full = gpu.accelerate_graph(&graph)?;
    let mut other = gpu.accelerate_graph(&graph)?;
    let mut data_rng = Rng::new(u64::MAX);
    data_rng.normal();
    let mut state = GpuTrainingState {
        epoch: 18,
        batch: 47,
        rng: Some(data_rng),
        ema: Some(GpuEma::new(&full, 0.8, true)?),
        ..Default::default()
    };
    let checkpoint = File::new("graph-resume.safetensors");
    let after = File::new("graph-final.nfg");
    assert!(other.save_checkpoint(&checkpoint.0, &state).is_err());
    let mut opt = full.adam(AdamConfig {
        weight_decay: 0.13,
        decoupled_weight_decay: true,
        amsgrad: true,
        beta1: 0.71,
        beta2: 0.93,
        epsilon: 1e-6,
        ..Default::default()
    })?;
    for _ in 0..3 {
        opt.step(&x, target)?;
        state.ema.as_mut().unwrap().update()?;
    }
    opt.set_learning_rate(0.0123)?;
    opt.save_checkpoint(&checkpoint.0, &state)?;
    assert!(other.load_checkpoint(&checkpoint.0).is_err());
    let mut restored = other.adam(Default::default())?;
    // Populate the previous optimizer's cached bindings before replacing it.
    restored.step(&x, target)?;
    let mut resume = restored.load_checkpoint(&checkpoint.0)?;
    assert_eq!(restored.steps(), 3);
    assert_eq!(restored.config().learning_rate, 0.0123);
    assert!(restored.config().amsgrad && restored.config().decoupled_weight_decay);
    assert_eq!((resume.epoch, resume.batch), (18, 47));
    assert_eq!(
        state.rng.as_mut().unwrap().normal(),
        resume.rng.as_mut().unwrap().normal()
    );
    for _ in 0..3 {
        let a = opt.step(&x, target)?.to_cpu()?.item()?;
        let b = restored.step(&x, target)?.to_cpu()?.item()?;
        assert_eq!(a, b);
        state.ema.as_mut().unwrap().update()?;
        resume.ema.as_mut().unwrap().update()?;
    }
    opt.save_checkpoint(&after.0, &state)?;
    let expected = after.bytes();
    restored.save_checkpoint(&after.0, &resume)?;
    assert_eq!(expected, after.bytes());

    // A bad moment or an unexpected key cannot change any live weights,
    // streams, step, moments or running buffers.
    let mut bad = load_named_tensors(&checkpoint.0)?;
    bad.push(("extra".into(), Tensor::new(vec![0.], vec![1])?));
    save_named_tensors(&checkpoint.0, &bad)?;
    assert!(restored.load_checkpoint(&checkpoint.0).is_err());
    bad.pop();
    let (_, v) = bad
        .iter_mut()
        .find(|(k, _)| k.starts_with("adam/second/"))
        .unwrap();
    *v = Tensor::from_f32_values(vec![-1.; v.numel()], v.shape())?;
    save_named_tensors(&checkpoint.0, &bad)?;
    assert!(restored.load_checkpoint(&checkpoint.0).is_err());
    restored.save_checkpoint(&after.0, &resume)?;
    assert_eq!(expected, after.bytes());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mlp_restores_adam_variants_and_validates_frozen_slots() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(123);
    let model = nn::Sequential::new()
        .add(nn::Linear::new(2, 4, false, &mut rng)?)
        .add(nn::Relu)
        .add(nn::Linear::new(4, 2, true, &mut rng)?);
    model.to_dtype(DType::F32)?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![2, 2])?)?;
    let file = File::new("mlp-resume.nfg");
    let target = Target::Classes(&[1, 0]);
    for (decoupled, amsgrad) in [(false, false), (true, false), (false, true)] {
        model.parameters()[2].set_requires_grad(false)?;
        let mut original = gpu.accelerate(&model)?;
        let mut opt = original.adam(AdamConfig {
            decoupled_weight_decay: decoupled,
            amsgrad,
            weight_decay: 0.1,
            ..Default::default()
        })?;
        opt.step_many(&x, target, 4)?;
        opt.save_checkpoint(&file.0, &GpuTrainingState::default())?;
        let expected = opt.step_many(&x, target, 4)?.to_cpu()?.data();
        drop(opt);
        let mut fresh = gpu.accelerate(&model)?;
        let mut opt = fresh.adam(Default::default())?;
        opt.step(&x, target)?;
        let _state = opt.load_checkpoint(&file.0)?;
        assert_eq!(opt.step_many(&x, target, 4)?.to_cpu()?.data(), expected);
        assert_eq!(opt.steps(), 8);
        drop(opt);
        model.parameters()[2].set_requires_grad(true)?;
        let mut wrong = fresh.adam(Default::default())?;
        assert!(wrong.load_checkpoint(&file.0).is_err());
        assert_eq!(wrong.steps(), 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn standalone_mlp_rebinds_moments_before_continuing() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(123);
    let l1 = nn::Linear::new(2, 3, false, &mut rng)?;
    let l2 = nn::Linear::new(3, 2, true, &mut rng)?;
    l1.to_dtype(DType::F32)?;
    l2.to_dtype(DType::F32)?;
    let model = || GpuMlp::from_cpu(&gpu, &[&l1, &l2]);
    let mut first = GpuAdam::new(
        model()?,
        AdamConfig {
            amsgrad: true,
            ..Default::default()
        },
    )?;
    let mut second = GpuAdam::new(model()?, Default::default())?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![2, 2])?)?;
    let file = File::new("standalone-resume.nfg");
    let target = Target::Classes(&[1, 0]);
    first.step(&x, target)?;
    first.step(&x, target)?;
    first.save_checkpoint(&file.0, &GpuTrainingState::default())?;
    second.step(&x, target)?;
    let _state = second.load_checkpoint(&file.0)?;
    assert_eq!(second.steps(), 2);
    assert!(second.config().amsgrad);
    for _ in 0..3 {
        assert_eq!(
            first.step(&x, target)?.to_cpu()?.item()?,
            second.step(&x, target)?.to_cpu()?.item()?
        );
    }
    let extra = [("order".into(), Tensor::from_i64(vec![1, 0], vec![2])?)];
    first.save_checkpoint_with_extras(&file.0, &GpuTrainingState::default(), &extra)?;
    let (_, loaded) = second.load_checkpoint_with_extras(&file.0)?;
    assert_eq!(loaded[0].1.data_i64()?, [1, 0]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn named_state_round_trips_and_corruption_precedes_any_live_write() -> Result<()> {
    let gpu = Gpu::new()?;
    let linear = nn::Linear::new(2, 2, true, &mut Rng::new(91))?;
    linear.to_dtype(DType::F32)?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![2, 2])?)?;
    let mut model = gpu.accelerate(&linear)?;
    let extras = [
        ("state/hidden".into(), x.to_cpu()?),
        (
            "data/order".into(),
            Tensor::from_i64(vec![2, 0, 1], vec![3])?,
        ),
        (
            "gpu/version".into(),
            Tensor::from_i64(vec![i64::MAX], vec![])?,
        ),
    ];
    let state = GpuTrainingState {
        epoch: 8,
        batch: 2,
        ..Default::default()
    };
    let file = File::new("named-state.safetensors");
    model.save_checkpoint(&file.0, &state)?;
    let legacy = file.bytes();
    let (saved, empty) = model.load_checkpoint_with_extras(&file.0)?;
    assert_eq!(saved.epoch, 8);
    assert!(empty.is_empty());
    model.save_checkpoint_with_extras(&file.0, &state, &[])?;
    assert_eq!(legacy, file.bytes());
    model.save_checkpoint_with_extras(&file.0, &state, &extras)?;
    let original = file.bytes();
    for bad in [
        vec![extras[0].clone(), extras[0].clone()],
        vec![(String::new(), extras[0].1.clone())],
    ] {
        assert!(
            model
                .save_checkpoint_with_extras(&file.0, &state, &bad)
                .is_err()
        );
        assert_eq!(original, file.bytes());
    }
    let before = model.forward(&x)?.to_cpu()?.data();
    model.step(&x, Target::Classes(&[0, 0]), 0.1)?;
    let live = model.forward(&x)?.to_cpu()?.data();
    assert_ne!(live, before);
    assert!(model.load_checkpoint(&file.0).is_err());
    assert_eq!(model.forward(&x)?.to_cpu()?.data(), live);
    let valid = load_named_tensors(&file.0)?;
    for i in 0..3 {
        let mut bad = valid.clone();
        let pos = bad
            .iter()
            .position(|(k, _)| k == "extra/data/order")
            .unwrap();
        match i {
            0 => {
                bad.remove(pos);
            }
            1 => bad[pos].0 = "extra/data/different".into(),
            _ => bad[pos].1 = Tensor::from_i64(vec![2, 1, 0], vec![3])?,
        }
        save_named_tensors(&file.0, &bad)?;
        assert!(model.load_checkpoint_with_extras(&file.0).is_err());
        assert_eq!(model.forward(&x)?.to_cpu()?.data(), live);
    }
    save_named_tensors(&file.0, &valid)?;
    let (saved, values) = model.load_checkpoint_with_extras(&file.0)?;
    assert_eq!(saved.batch, 2);
    assert_eq!(model.forward(&x)?.to_cpu()?.data(), before);
    assert_eq!(values[0].0, "data/order");
    assert_eq!(values[0].1.data_i64()?, [2, 0, 1]);
    assert_eq!(values[1].1.data_i64()?, [i64::MAX]);
    assert_eq!(values[2].1.data_f32_bits()?, extras[0].1.data_f32_bits()?);
    let mut opt = model.adam(Default::default())?;
    opt.save_checkpoint_with_extras(&file.0, &state, &extras)?;
    opt.step(&x, Target::Classes(&[1, 1]))?;
    assert!(opt.load_checkpoint(&file.0).is_err());
    assert_eq!(opt.steps(), 1);
    let (_, loaded) = opt.load_checkpoint_with_extras(&file.0)?;
    assert_eq!(opt.steps(), 0);
    assert_eq!(loaded.len(), 3);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn scaled_sgd_continues_at_the_same_growth_interval() -> Result<()> {
    let gpu = Gpu::new()?;
    eprintln!("{} SHADER_F16={}", gpu.name(), gpu.supports_f16());
    if !gpu.supports_f16() {
        return Ok(());
    }
    let linear = nn::Linear::new(2, 2, true, &mut Rng::new(92))?;
    linear.to_dtype(DType::F32)?;
    let x = gpu.upload(&Tensor::from_f32_values(
        vec![0.25, 0.5, -0.5, 0.75],
        vec![2, 2],
    )?)?;
    let mut full = gpu.accelerate(&linear)?;
    let mut other = gpu.accelerate(&linear)?;
    let mut state = GpuTrainingState {
        scaler: Some(GradScaler::new(GradScalerConfig {
            growth_interval: 2,
            init_scale: 8.,
            ..Default::default()
        })?),
        ..Default::default()
    };
    let target = Target::Mse(&x);
    full.mixed_precision_step(&x, target, 0.1, state.scaler.as_mut().unwrap())?;
    let file = File::new("scaled-resume.safetensors");
    full.save_checkpoint(&file.0, &state)?;
    let mut resumed = other.load_checkpoint(&file.0)?;
    let scaler = resumed.scaler.as_mut().unwrap();
    let (a, status) = full.mixed_precision_step(&x, target, 0.1, state.scaler.as_mut().unwrap())?;
    let (b, outcome) = other.mixed_precision_step(&x, target, 0.1, scaler)?;
    assert_eq!(status, outcome);
    assert_eq!(scaler.get_scale(), 16.);
    assert_eq!(a.to_cpu()?.item()?, b.to_cpu()?.item()?);
    assert_eq!(
        full.forward(&x)?.to_cpu()?.data(),
        other.forward(&x)?.to_cpu()?.data()
    );
    let mut bad = load_named_tensors(&file.0)?;
    let (_, value) = bad.iter_mut().find(|(k, _)| k == "gpu/scaler").unwrap();
    *value = Tensor::from_i64(vec![0; 65], vec![65])?;
    save_named_tensors(&file.0, &bad)?;
    assert!(other.load_checkpoint(&file.0).is_err());
    assert_eq!(
        full.forward(&x)?.to_cpu()?.data(),
        other.forward(&x)?.to_cpu()?.data()
    );
    Ok(())
}
