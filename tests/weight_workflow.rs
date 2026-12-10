use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Result, Tensor,
    checkpoint::{self, WeightFormat},
    data::TensorDataset,
    loss,
    nn::{Dropout, Linear, Module, ModuleExt, ParameterDict, Sequential},
    optim::{Adam, Optimizer},
    random::Rng,
    safetensors::{self, SafeTensorFile, SafeTensors},
    train::{self, FitOptions, TrainingState, WeightCheckpoint},
};
struct Dir(PathBuf);
impl Dir {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "xiyiml-weights-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn model(seed: u64) -> Result<Sequential> {
    Ok(Sequential::new()
        .add(Linear::new(2, 1, true, &mut Rng::new(seed))?)
        .add(Dropout::new(0.25, seed)?))
}
#[test]
fn default_weights_are_plain_safetensors_and_explicit_legacy_files_load_by_content() -> Result<()> {
    let tmp = Dir::new()?;
    let m = model(1)?;
    let mut dst = model(2)?;
    let p = tmp.0.join("weights");
    let x = Tensor::new(vec![1., -1.], vec![1, 2])?;
    m.save_weights(&p)?;
    let file = SafeTensorFile::open(&p)?;
    let expected = m.state_dict();
    assert_eq!(
        file.tensors().keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    let id = dst.parameters()[0].id();
    let streams = dst.rng_states();
    dst.load_for_inference(&p)?;
    assert!(!dst.is_training());
    assert_eq!(dst.rng_states(), streams);
    assert_eq!(dst.parameters()[0].id(), id);
    assert_eq!(dst.parameters()[0].data(), m.parameters()[0].data());
    let path = tmp.0.join("alternate");
    checkpoint::save_model_with_format(&path, &m, WeightFormat::Nfg)?;
    assert!(fs::read(&path)?.starts_with(b"NFRGANN\0"));
    dst.train();
    assert!(checkpoint::load_model_with_format(&path, &dst, WeightFormat::SafeTensors).is_err());
    dst.load_weights(&path)?;
    assert_eq!(dst.rng_states(), m.rng_states());
    assert!(dst.is_training());
    // A legacy suffix is an explicit opt-in for new writes.
    m.save_weights(tmp.0.join("copy.NFG"))?;
    assert!(fs::read(tmp.0.join("copy.NFG"))?.starts_with(b"NFRGANN\0"));
    dst.eval();
    let prediction = train::predict(&mut dst, &x)?;
    assert!(!prediction.requires_grad());
    let graph = dst.parameters()[0].square()?.sum()?;
    let wrong = SafeTensors::new([("unknown".into(), Tensor::scalar(0.))], BTreeMap::new())?;
    safetensors::save(&p, &wrong)?;
    dst.train();
    assert!(dst.load_for_inference(&p).is_err());
    assert!(dst.is_training());
    graph.backward()?;
    Ok(())
}
#[test]
fn inference_load_reports_shape_and_dtype_mismatches_before_changing_the_model() -> Result<()> {
    let tmp = Dir::new()?;
    let path = tmp.0.join("weights.safetensors");
    let mut dst = model(7)?;
    let versions = |m: &Sequential| {
        m.parameters()
            .iter()
            .map(Tensor::version)
            .collect::<Vec<_>>()
    };
    let before = versions(&dst);
    for (bias, message) in [
        (
            Tensor::zeros(&[2])?,
            "shape mismatch for \"0.bias\": model expects [1], checkpoint has [2]",
        ),
        (
            Tensor::zeros(&[1])?.to_dtype(DType::F32)?,
            "dtype mismatch for \"0.bias\": model expects F64, checkpoint has F32",
        ),
    ] {
        let saved = SafeTensors::new(
            [
                ("0.weight".into(), Tensor::ones(&[1, 2])?),
                ("0.bias".into(), bias),
            ],
            BTreeMap::new(),
        )?;
        safetensors::save(&path, &saved)?;
        let error = dst.load_for_inference(&path).unwrap_err();
        assert_eq!(error.to_string(), format!("invalid checkpoint: {message}"));
        assert_eq!(versions(&dst), before);
        assert!(dst.is_training());
    }
    Ok(())
}

#[test]
fn a_default_full_checkpoint_can_resume_adam_or_supply_only_inference_weights() -> Result<()> {
    let tmp = Dir::new()?;
    let path = tmp.0.join("resume.safetensors");
    let mut src = model(4)?;
    let mut opt = Adam::new(src.parameters(), 0.05)?;
    let x = Tensor::new(vec![1., -1., 0.5, 2.], vec![2, 2])?;
    let y = Tensor::zeros(&[2, 1])?;
    let step = |m: &Sequential, opt: &mut Adam| -> Result<()> {
        opt.zero_grad();
        loss::mse(&m.forward(&x)?, &y)?.backward()?;
        opt.step()
    };
    step(&src, &mut opt)?;
    let mut meta = checkpoint::TrainingMetadata::default();
    meta.training.global_step = 1;
    checkpoint::save_training_checkpoint_with_metadata(&path, &src, &opt, &meta)?;
    let mut file = SafeTensorFile::open(&path)?;
    assert!(file.tensors().keys().any(|s| s.starts_with("optimizer/")));
    let first = file
        .tensors()
        .keys()
        .find(|s| s.starts_with("parameter/"))
        .unwrap()
        .clone();
    let dtype = file.tensors()[&first].dtype;
    assert_eq!(dtype, file.read_tensor(&first)?.dtype());
    assert!(file.read_tensor("missing").is_err());
    let mut deployed = model(99)?;
    let streams = deployed.rng_states();
    deployed.load_for_inference(&path)?;
    assert_eq!(deployed.rng_states(), streams);
    assert_eq!(
        train::predict(&mut deployed, &x)?.data(),
        train::with_eval(&mut src, |m| m.forward(&x))?.data()
    );
    let restored = model(40)?;
    let mut resumed = Adam::new(restored.parameters(), 0.3)?;
    let loaded =
        checkpoint::load_training_checkpoint_with_metadata(&path, &restored, &mut resumed)?;
    assert_eq!(loaded.training, meta.training);
    assert_eq!(restored.rng_states(), src.rng_states());
    step(&src, &mut opt)?;
    step(&restored, &mut resumed)?;
    assert_eq!(resumed.state_dict(), opt.state_dict());
    for (a, b) in restored.parameters().iter().zip(src.parameters()) {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}
#[test]
fn hugging_face_omitted_alias_requires_matching_target_layout_and_metadata() -> Result<()> {
    let w = Tensor::parameter(vec![0., 0.], vec![2])?;
    let tied = ParameterDict::from_parameters([("a", w.clone()), ("b", w.clone())])?;
    let values = SafeTensors::new(
        [("a".into(), Tensor::ones(&[2])?)],
        BTreeMap::from([("b".into(), "a".into())]),
    )?;
    values.restore_model(&tied)?;
    assert_eq!(w.data(), vec![1., 1.]);
    let separate = ParameterDict::from_parameters([
        ("a", w.clone()),
        ("b", Tensor::parameter(vec![0., 0.], vec![2])?),
    ])?;
    let version = w.version();
    assert!(values.restore_model(&separate).is_err());
    assert_eq!(version, w.version());
    Ok(())
}

#[test]
fn indexed_file_reads_check_the_header_then_only_the_requested_payload() -> Result<()> {
    let dir = Dir::new()?;
    let path = dir.0.join("indexed.safetensors");
    let data = SafeTensors::new(
        [
            ("a".into(), Tensor::from_i64(vec![i64::MAX], vec![1])?),
            ("b".into(), Tensor::from_bool(vec![true], vec![1])?),
        ],
        BTreeMap::new(),
    )?;
    let mut bytes = safetensors::encode(&data)?;
    *bytes.last_mut().unwrap() = 2; // Invalid BOOL in the unused tensor.
    fs::write(&path, &bytes)?;
    let mut indexed = SafeTensorFile::open(&path)?;
    assert_eq!(indexed.tensors()["b"].data_offsets(), 8..9);
    assert_eq!(indexed.read_tensor("a")?.data_i64()?, [i64::MAX]);
    assert!(indexed.read_tensor("b").is_err());
    assert!(indexed.read_all().is_err());
    bytes.pop(); // Offsets that exceed the file are rejected even before a partial read.
    fs::write(&path, &bytes)?;
    assert!(SafeTensorFile::open(&path).is_err());
    Ok(())
}
#[test]
fn trainer_exports_successful_step_epoch_and_best_validation_weights() -> Result<()> {
    let dir = Dir::new()?;
    let data = TensorDataset::new(Tensor::ones(&[4, 2])?, Tensor::zeros(&[4, 1])?)?;
    let path = dir.0.join("trained");
    assert!(WeightCheckpoint::every_steps(&path, 0).is_err());
    assert!(WeightCheckpoint::every_epochs(&path, 0).is_err());
    for mut callback in [
        WeightCheckpoint::every_steps(&path, 2)?,
        WeightCheckpoint::every_epochs(&path, 1)?,
        WeightCheckpoint::best_validation(&path),
    ] {
        let mut m = Linear::new(2, 1, true, &mut Rng::new(6))?;
        let mut opt = Adam::new(m.parameters(), 0.01)?;
        let mut state = TrainingState::default();
        let mut options = FitOptions::new(&mut state);
        options.callback = Some(&mut callback);
        train::fit_with_options(
            &mut m,
            &mut opt,
            &data,
            Some(&data),
            &mut loss::mse,
            &train::TrainConfig {
                epochs: 1,
                batch_size: 2,
                ..Default::default()
            },
            &mut options,
        )?;
        let weights = safetensors::load(&path)?;
        assert_eq!(weights.tensors["weight"].data(), m.weight.data());
        fs::remove_file(&path)?;
    }
    Ok(())
}
