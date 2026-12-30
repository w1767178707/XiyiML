use std::path::Path;
use xiyiml::{
    DType, Result, Tensor, checkpoint,
    nn::{self, Module},
    optim::AdamConfig,
    snn::layer::{FrameBatchNorm2d, SequenceSteps},
};
use xiyiml_gpu::{Gpu, GpuTrainingState};

fn change_plan(path: &Path, edit: impl FnOnce(String) -> String) -> Result<()> {
    let mut records = checkpoint::load_named_tensors(path)?;
    let plan = &mut records
        .iter_mut()
        .find(|x| x.0 == "packed/schema")
        .unwrap()
        .1;
    let input: String = plan
        .data_i64()?
        .into_iter()
        .map(|b| char::from(b as u8))
        .collect();
    let output = edit(input);
    *plan = Tensor::from_i64(output.bytes().map(i64::from).collect(), [output.len()])?;
    checkpoint::save_named_tensors(path, &records)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn frame_replay_freezes_only_running_statistics_until_migration() -> Result<()> {
    let gpu = Gpu::new()?;
    let dir = std::env::temp_dir();
    let file = |label: &str| {
        dir.join(format!(
            "xiyi-frame-replay-{}-{label}.safetensors",
            std::process::id()
        ))
    };
    let old = file("v1");
    let current = file("current");
    let converted = file("converted");
    let source = FrameBatchNorm2d::dynamic(
        nn::BatchNorm2d::new(1, 1e-5, 0.5)?,
        &SequenceSteps::default(),
    );
    source.to_dtype(DType::F32)?;
    let x = gpu.upload16(
        &Tensor::from_f32_values(
            (1..=12).map(|i| i as f32 / 8.).collect(),
            vec![2, 3, 1, 1, 2],
        )?
        .to_dtype(DType::F16)?,
    )?;
    let mut graph = gpu.accelerate16(&source, DType::F16)?;
    let progress = GpuTrainingState::default();
    let adam = graph.adam(AdamConfig::default())?;
    adam.save_checkpoint(&current, &progress, None)?;
    adam.save_checkpoint(&old, &progress, None)?;
    let legacy_plan = |s: String| {
        let entry = "(Tensor {}, GpuTensor {})";
        s.replace(
            "framewise: true, local_training: true, ",
            "framewise: true, ",
        )
        .replace(
            "running: [] }, 0..3",
            &format!("running: [{entry}, {entry}, {entry}] }}"),
        )
    };
    change_plan(&old, legacy_plan)?;
    assert!(graph.resume_adam_frame_v1(&current).is_err());
    let (normal, _, _) = graph.resume_adam(&old)?;
    assert!(!normal.model().replays_frame_v1());
    let y = normal.model().forward(&x)?.to_cpu()?;
    normal.model().sync_to_cpu()?;
    assert_eq!(source.module.num_batches_tracked.data_i64()?, [3]);

    let (mut opt, _, _) = graph.resume_adam_frame_v1(&old)?;
    assert!(opt.model().replays_frame_v1());
    let actual = opt.model().forward(&x)?.to_cpu()?;
    assert_eq!(actual.data(), y.data());
    opt.model().sync_to_cpu()?;
    assert_eq!(source.module.num_batches_tracked.data_i64()?, [0]);
    assert_eq!(source.module.running_mean.data(), [0.]);
    assert_eq!(source.module.running_var.data(), [1.]);
    opt.try_set_training(false)?;
    assert_ne!(opt.model().forward(&x)?.to_cpu()?.data(), y.data());
    opt.try_set_training(true)?;
    opt.save_checkpoint(&converted, &progress, None)?;
    let (restored, scheduler) = opt.load_checkpoint(&current)?;
    assert_eq!(restored.batch, progress.batch);
    assert!(scheduler.is_none());
    assert!(!opt.model().replays_frame_v1());

    let (mut replay, _, _) = graph.resume_adam(&converted)?;
    assert!(replay.model().replays_frame_v1());
    // A failed restore cannot silently flip the mode or change the buffers.
    change_plan(&converted, |s| s.replace("eps: 1e-5", "eps: 1e-4"))?;
    assert!(replay.load_checkpoint(&converted).is_err());
    assert!(replay.model().replays_frame_v1());
    replay.finish_frame_replay();
    assert!(!replay.model().replays_frame_v1());
    replay.model().forward(&x)?;
    replay.model().sync_to_cpu()?;
    assert_eq!(source.module.num_batches_tracked.data_i64()?, [3]);
    // A training loop with sampler state also needs to opt in on first import.
    let order = [("order".into(), Tensor::from_i64(vec![4, 3, 7], [3])?)];
    replay.save_checkpoint_with_extras(&old, &progress, None, &order)?;
    change_plan(&old, legacy_plan)?;
    assert!(replay.load_checkpoint(&old).is_err());
    assert!(!replay.model().replays_frame_v1());
    let (state, schedule, extras) = replay.load_checkpoint_with_extras_frame_v1(&old)?;
    assert!(replay.model().replays_frame_v1());
    assert_eq!(extras[0].0, "order");
    assert_eq!(extras[0].1.data_i64()?, [4, 3, 7]);
    replay.save_checkpoint_with_extras(&converted, &state, schedule.as_ref(), &extras)?;
    replay.finish_frame_replay();
    let (_, _, restored) = replay.load_checkpoint_with_extras(&converted)?;
    assert!(replay.model().replays_frame_v1());
    assert_eq!(restored[0].1.data_i64()?, [4, 3, 7]);
    for p in [old, current, converted] {
        std::fs::remove_file(p)?;
    }
    Ok(())
}
