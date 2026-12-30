use std::path::PathBuf;
use xiyiml::{
    DType, Result, Tensor,
    checkpoint::{load_named_tensors, save_named_tensors},
    nn::{self, Module},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu, GpuTrainingState};

struct File(PathBuf);
impl File {
    fn new(name: &str) -> Self {
        Self(
            std::env::temp_dir().join(format!("xiyiml-layout64-{}-{name}.nfg", std::process::id())),
        )
    }
}
impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn model(seed: u64, dropout: f64, momentum: f64, stride: usize) -> Result<nn::Sequential> {
    let mut cfg = nn::ConvNdConfig::new(2, 3, [1]);
    cfg.stride = vec![stride];
    let m = nn::Sequential::new()
        .add(nn::ConvNd::new(cfg, &mut Rng::new(seed))?)
        .add(nn::BatchNorm1d::new(3, 1e-5, momentum)?)
        .add(nn::Dropout::new(dropout, seed)?);
    m.to_dtype(DType::F64)?;
    Ok(m)
}

#[test]
#[ignore = "requires Vulkan shader_float64"]
fn same_shapes_different_behavior_is_rejected_before_copy() -> Result<()> {
    let gpu = Gpu::new()?;
    let file = File::new("options");
    let state = GpuTrainingState::default();
    let source = model(21, 0.25, 0.1, 1)?;
    Device::Gpu(&gpu)
        .bind_f64(&source)?
        .save_checkpoint(&file.0, &state)?;
    let mut eval = model(8, 0.25, 0.1, 1)?;
    eval.eval();
    for changed in [
        eval,
        model(8, 0.5, 0.1, 1)?,
        model(8, 0.25, 0.4, 1)?,
        model(8, 0.25, 0.1, 2)?,
    ] {
        let before = changed.parameters()[0].data();
        let mut runner = Device::Gpu(&gpu).bind_f64(&changed)?;
        assert!(runner.load_checkpoint(&file.0).is_err());
        runner.sync_to_cpu()?;
        assert_eq!(changed.parameters()[0].data(), before);
    }
    // Parameter values and RNG seed are restored data, not part of the signature.
    let same = model(9, 0.25, 0.1, 1)?;
    let mut runner = Device::Gpu(&gpu).bind_f64(&same)?;
    let _state = runner.load_checkpoint(&file.0)?;
    runner.sync_to_cpu()?;
    assert_eq!(same.parameters()[0].data(), source.parameters()[0].data());
    assert_eq!(same.rng_states(), source.rng_states());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shader_float64"]
fn restore_evaluation_buffers_and_export_weights() -> Result<()> {
    let gpu = Gpu::new()?;
    let snapshot = File::new("frozen");
    let weights = File::new("exported");
    let count = (1i64 << 56) + 73;
    macro_rules! roundtrip {
        ($ctor:expr) => {{
            let mut a = $ctor;
            let mut b = $ctor;
            for m in [&mut a, &mut b] {
                m.eval();
                m.to_dtype(DType::F64)?;
            }
            a.running_mean.assign(&[1.25, 2.5])?;
            a.running_var.assign(&[0.25, 0.7])?;
            a.num_batches_tracked
                .assign_tensor(&Tensor::from_i64(vec![count], vec![])?)?;
            Device::Gpu(&gpu)
                .bind_f64(&a)?
                .save_checkpoint(&snapshot.0, &GpuTrainingState::default())?;
            let mut runner = Device::Gpu(&gpu).bind_f64(&b)?;
            let _state = runner.load_checkpoint(&snapshot.0)?;
            runner.save_weights(&weights.0)?;
            let restored = $ctor;
            restored.to_dtype(DType::F64)?;
            xiyiml::checkpoint::load_model(&weights.0, &restored)?;
            assert_eq!(restored.running_mean.data(), a.running_mean.data());
            assert_eq!(restored.running_var.data(), a.running_var.data());
            assert_eq!(restored.num_batches_tracked.data_i64()?, [count]);
        }};
    }
    roundtrip!(nn::BatchNorm1d::new(2, 1e-5, 0.1)?);
    roundtrip!(
        nn::InstanceNorm1d::new(2, 1e-5)?
            .affine(true)
            .track_running_stats(true)
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shader_float64"]
fn invalid_amsgrad_maximum_preserves_model_optimizer_buffers_and_rng() -> Result<()> {
    let gpu = Gpu::new()?;
    let good = File::new("adam");
    let bad = File::new("malformed");
    let m = model(42, 0.25, 0.1, 1)?;
    let mut runner = Device::Gpu(&gpu).bind_f64(&m)?;
    let mut adam = runner.adam(AdamConfig {
        amsgrad: true,
        ..Default::default()
    })?;
    let x = Tensor::new((0..16).map(|i| (i as f64).sin()).collect(), [2, 2, 4])?;
    let y = Tensor::full(&[2, 3, 4], 0.3, DType::F64)?;
    adam.train_mse_batch(&x, &y)?;
    adam.save_checkpoint(&good.0, &GpuTrainingState::default())?;
    let mut records = load_named_tensors(&good.0)?;
    let moments = &mut records
        .iter_mut()
        .find(|(k, _)| k == "graph64/moment/0")
        .unwrap()
        .1;
    let n = moments.shape()[1];
    let mut values = moments.data();
    values[n] = 1.;
    values[2 * n] = 0.5;
    moments.assign(&values)?;
    save_named_tensors(&bad.0, &records)?;
    let _ = adam.train_mse_batch(&x, &y)?;
    assert!(adam.load_checkpoint(&bad.0).is_err());
    assert_eq!(adam.steps(), 2);
    let actual = adam.train_mse_batch(&x, &y)?;
    let _state = adam.load_checkpoint(&good.0)?;
    adam.train_mse_batch(&x, &y)?;
    assert_eq!(actual, adam.train_mse_batch(&x, &y)?);
    Ok(())
}
