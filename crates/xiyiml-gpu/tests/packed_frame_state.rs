use std::{net::TcpListener, thread, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    amp::{GradScaler, GradScalerConfig, StepOutcome},
    checkpoint,
    nn::{self, Module},
    optim::AdamConfig,
    snn::{
        Neuron, SpikingLayer,
        layer::{FrameBatchNorm2d, SequenceSteps},
    },
};
use xiyiml_gpu::{Gpu, GpuTrainingState, Target};

fn layer() -> Result<FrameBatchNorm2d> {
    let bn = FrameBatchNorm2d::dynamic(
        nn::BatchNorm2d::new(1, 1e-5, 0.5)?,
        &SequenceSteps::default(),
    );
    bn.to_dtype(DType::F32)?;
    Ok(bn)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn frame_statistics_follow_successful_steps_and_restored_buffers() -> Result<()> {
    let gpu = Gpu::new()?;
    let shape = &[2, 3, 1, 1, 2];
    let input = Tensor::from_f32_values((1..=12).map(|i| i as f32 / 8.).collect(), shape.to_vec())?;
    let target = gpu.upload(&Tensor::full(shape, 0., DType::F32)?)?;
    let bad = gpu.upload(&Tensor::full(shape, f64::NAN, DType::F32)?)?;
    for dtype in [DType::F16, DType::BF16] {
        let x = gpu.upload16(&input.to_dtype(dtype)?)?;
        let source = layer()?;
        let mut net = gpu.accelerate16(&source, dtype)?;
        let mut opt = net.adam(AdamConfig::default())?;
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 4.,
            ..Default::default()
        })?;
        // Reject a valid forward with a non-finite objective. Neither the
        // counter nor the statistics may escape from the failed candidate.
        assert_eq!(
            opt.step(&x, Target::Mse(&bad), &mut scaler)?.1,
            StepOutcome::SkippedNonFinite
        );
        opt.model().sync_to_cpu()?;
        assert_eq!(source.module.num_batches_tracked.data_i64()?, [0]);
        assert_eq!(source.module.running_mean.data(), [0.]);
        assert_eq!(source.module.running_var.data(), [1.]);
        assert_eq!(
            opt.step(&x, Target::Mse(&target), &mut scaler)?.1,
            StepOutcome::Applied
        );
        opt.model().sync_to_cpu()?;
        assert_eq!(source.module.num_batches_tracked.data_i64()?, [3]);
        assert!(source.module.running_mean.item()? > 0.5);

        let path = std::env::temp_dir().join(format!(
            "xiyi-frame-state-{}-{dtype:?}.safetensors",
            std::process::id()
        ));
        opt.save_checkpoint(&path, &GpuTrainingState::default(), None)?;
        let fresh = layer()?;
        let mut restored = gpu.accelerate16(&fresh, dtype)?;
        let (mut other, _, _) = restored.resume_adam(&path)?;
        std::fs::remove_file(path)?;
        opt.try_set_training(false)?;
        other.try_set_training(false)?;
        let reference = opt.model().forward(&x)?.to_cpu()?;
        let actual = other.model().forward(&x)?.to_cpu()?;
        assert_eq!(actual.data(), reference.data());

        other.try_set_training(true)?;
        let gradients = other.model().vjp(&[&x], &[&x])?;
        assert_eq!(
            other.apply_gradients(&gradients.parameters)?,
            StepOutcome::Applied
        );
        other.model().forward(&x)?;
        other.model().sync_to_cpu()?;
        assert_eq!(fresh.module.num_batches_tracked.data_i64()?, [9]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn sync_batch_norm_eval_never_silently_becomes_local_training() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let timeout = Duration::from_secs(30);
    let peer = thread::spawn(move || nn::CpuProcessGroup::connect(addr, 1, 2, timeout));
    let group = nn::CpuProcessGroup::from_listener(listener, 2, timeout)?;
    let _peer = peer.join().unwrap()?;
    let mut sync = nn::SyncBatchNorm::new(2, 1e-5, None, group)?;
    sync.to_dtype(DType::F32)?;
    sync.eval();
    let gpu = Gpu::new()?;
    let mut model = gpu.accelerate16(&sync, DType::F16)?;
    let input = gpu.upload16(&Tensor::full(&[2, 2], 1., DType::F16)?)?;
    let expected = model.forward(&input)?.to_cpu()?;
    assert!(model.try_set_training(true).is_err());
    assert_eq!(model.forward(&input)?.to_cpu()?.data(), expected.data());
    model.train();
    let before = gpu.transfer_stats();
    assert!(model.forward(&input).is_err());
    assert_eq!(gpu.transfer_stats().since(before).submissions, 0);
    model.eval();
    assert_eq!(model.forward(&input)?.to_cpu()?.data(), expected.data());
    model.sync_to_cpu()?;
    assert_eq!(sync.local_norm().num_batches_tracked.data_i64()?, [0]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan SHADER_F16"]
fn native_plif_checkpoint_ignores_device_counters_and_initial_logit() -> Result<()> {
    let gpu = Gpu::new()?;
    let build = |tau, decay| {
        let bn = layer()?;
        let cell = SpikingLayer::sequence(Neuron::parametric_lif(
            tau,
            decay,
            Default::default(),
            DType::F32,
        )?);
        let graph = nn::ForwardGraph::build(|g, x| {
            let y = g.apply(x, &bn)?;
            g.apply(y, &cell)
        })?;
        gpu.accelerate_graph16(&graph, DType::F16)
    };
    let mut original = build(2., false)?;
    let mut opt = original.adam(AdamConfig::default())?;
    let shape = &[2, 3, 1, 1, 2];
    let input = Tensor::from_f32_values((1..=12).map(|i| i as f32 / 8.).collect(), shape.to_vec())?;
    let x = gpu.upload16(&input.to_dtype(DType::F16)?)?;
    let mut tape = opt.model().spike_tape()?;
    tape.forward(&x)?;
    let grads = tape.backward(&[&x], &[])?;
    drop(tape);
    assert_eq!(
        opt.apply_gradients(&grads.parameters)?,
        StepOutcome::Applied
    );
    let path =
        std::env::temp_dir().join(format!("xiyi-bn-plif-{}.safetensors", std::process::id()));
    opt.save_checkpoint(&path, &GpuTrainingState::default(), None)?;
    // Binding and uploading a fresh graph changes the device counters. A
    // different decay convention is an architecture mismatch, a different
    // initial value of a trainable decay logit is not.
    let mut wrong = build(3., true)?;
    assert!(wrong.resume_adam(&path).is_err());
    let mut restored = build(3., false)?;
    let (mut loaded, _, _) = restored.resume_adam(&path)?;
    // Rebuild a v1 plan with the old derived Debug representations. The
    // actual parameter data and optimizer history stay unchanged.
    let mut records = checkpoint::load_named_tensors(&path)?;
    let idx = records
        .iter()
        .position(|(k, _)| k == "packed/schema")
        .unwrap();
    let text: String = records[idx]
        .1
        .data_i64()?
        .into_iter()
        .map(|x| char::from(x as u8))
        .collect();
    let (prefix, tail) = text.split_once("NativeScan { params: [").unwrap();
    let (fields, suffix) = tail.split_once(']').unwrap();
    let mut values = fields
        .split(", ")
        .map(|s| s.parse::<u32>().unwrap())
        .collect::<Vec<_>>();
    values[6] = 0.5f32.to_bits();
    values[18] = 1;
    values[20] = 0.125f32.to_bits();
    let saved = format!(
        "{prefix}NativeScan {{ gpu: Gpu(Context {{ counters: Counters {{ upload: 27 }} }}, Isolated), params: {values:?}{suffix}"
    );
    let pair =
        r#"(Tensor { shape: [1] }, GpuTensor { gpu: Gpu(Context { label: "])" }, Isolated) })"#;
    let legacy = saved.replace(
        "running: [] }, 0..3",
        &format!("running: [{pair}, {pair}, {pair}] }}"),
    );
    assert_ne!(legacy, saved);
    let mut write = |plan: &str| -> Result<()> {
        records[idx].1 = Tensor::from_i64(plan.bytes().map(i64::from).collect(), vec![plan.len()])?;
        checkpoint::save_named_tensors(&path, &records)
    };
    write(&legacy)?;
    assert!(wrong.resume_adam(&path).is_err());
    let mut matching = build(4., false)?;
    let (mut old, _, _) = matching.resume_adam(&path)?;
    assert_eq!(loaded.parameter_steps(), old.parameter_steps());
    // An unfamiliar device representation or a changed running layout
    // must not be silently accepted even if names and shapes are identical.
    for damaged in [
        legacy.replace("NativeScan { gpu: Gpu(", "NativeScan { gpu: Unknown("),
        legacy.replace(&format!(", {pair}, {pair}"), &format!(", {pair}")),
        legacy.replace("eps: 1e-5", "eps: 1e-4"),
    ] {
        assert_ne!(damaged, legacy);
        write(&damaged)?;
        assert!(old.load_checkpoint(&path).is_err());
    }
    for state in [&mut loaded, &mut old] {
        assert_eq!(
            state.apply_gradients(&grads.parameters)?,
            StepOutcome::Applied
        );
    }
    assert_eq!(
        opt.apply_gradients(&grads.parameters)?,
        StepOutcome::Applied
    );
    for (a, b) in loaded
        .model()
        .parameters()
        .iter()
        .zip(old.model().parameters())
    {
        assert_eq!(a.to_cpu()?.data(), b.to_cpu()?.data());
    }
    std::fs::remove_file(path)?;
    assert_eq!(opt.steps(), loaded.steps());
    for (a, b) in opt
        .model()
        .parameters()
        .iter()
        .zip(loaded.model().parameters())
    {
        assert_eq!(a.to_cpu()?.data(), b.to_cpu()?.data());
    }
    opt.try_set_training(false)?;
    loaded.try_set_training(false)?;
    assert_eq!(
        opt.model().forward(&x)?.to_cpu()?.data(),
        loaded.model().forward(&x)?.to_cpu()?.data()
    );
    Ok(())
}
