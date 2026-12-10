use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Error, Result, Tensor,
    autograd::CheckpointModule,
    checkpoint::{self, TrainingMetadata},
    nn::{Dropout, Module, ModuleDict, ModuleList, Residual, Sequential},
    optim::{Adam, Optimizer},
    random::RngState,
    train::BestSnapshot,
};
static ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-semantic-{}-{}.nfg",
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
#[derive(Debug)]
struct Semantic {
    weight: Tensor,
    counter: Tensor,
    dropout: Dropout,
}
impl Semantic {
    fn new(weight: f64, counter: i64, seed: u64) -> Result<Self> {
        Ok(Self {
            weight: Tensor::parameter(vec![weight], vec![])?,
            counter: Tensor::from_i64(vec![counter], vec![])?,
            dropout: Dropout::new(0.2, seed)?,
        })
    }
}
impl Module for Semantic {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.dropout.forward(&x.mul(&self.weight)?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("counter".into(), self.counter.clone())]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let counter = state
            .get("counter")
            .ok_or_else(|| Error::InvalidArgument("missing semantic counter".into()))?;
        if !counter.shape().is_empty() || counter.data_i64()?[0] < 0 {
            return Err(Error::InvalidArgument(
                "semantic counter must be nonnegative scalar".into(),
            ));
        }
        Ok(())
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.dropout.rng_states()
    }
    fn validate_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.dropout.validate_rng_states(s)
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.dropout.load_rng_states(s)
    }
    fn train(&mut self) {
        self.dropout.train();
    }
    fn eval(&mut self) {
        self.dropout.eval();
    }
    fn is_training(&self) -> bool {
        self.dropout.is_training()
    }
}
fn values(m: &impl Module) -> Vec<(String, DType, Vec<f64>, u64)> {
    m.named_parameters()
        .into_iter()
        .chain(m.named_buffers())
        .map(|(n, t)| (n, t.dtype(), t.data(), t.version()))
        .collect()
}
fn bad_file(path: &Temp, counter_name: &str) -> Result<()> {
    let records = checkpoint::load_named_tensors(&path.0)?;
    let counter = &records
        .iter()
        .find(|(n, _)| n == counter_name)
        .expect("counter saved")
        .1;
    counter.assign_tensor(&Tensor::from_i64(vec![-1], vec![])?)?;
    checkpoint::save_named_tensors(&path.0, &records)
}
#[test]
fn direct_state_semantics_reject_before_any_assignments() -> Result<()> {
    let target = Semantic::new(2.0, 3, 7)?;
    let source = Semantic::new(99.0, -1, 13)?;
    let before = values(&target);
    let rng = target.rng_states();
    assert!(
        target
            .load_state_dict(&source.state_dict())
            .unwrap_err()
            .to_string()
            .contains("semantic counter")
    );
    assert_eq!(values(&target), before);
    assert_eq!(target.rng_states(), rng);
    let valid = Semantic::new(4., 8, 3)?;
    target.load_state_dict(&valid.state_dict())?;
    assert_eq!(target.weight.data(), [4.]);
    assert_eq!(target.counter.data_i64()?, [8]);
    Ok(())
}
#[test]
fn generic_model_load_valid_checksum_bad_counter_is_transactional() -> Result<()> {
    let path = Temp::new();
    let source = Semantic::new(99., 5, 33)?;
    let target = Semantic::new(2., 3, 5)?;
    checkpoint::save_model(&path.0, &source)?;
    bad_file(&path, "buffer/counter")?;
    let before = values(&target);
    let rng = target.rng_states();
    assert!(
        checkpoint::load_model(&path.0, &target)
            .unwrap_err()
            .to_string()
            .contains("semantic counter")
    );
    assert_eq!(values(&target), before);
    assert_eq!(target.rng_states(), rng);
    Ok(())
}
fn nested(weight: f64, counter: i64, seed: u64) -> Result<ModuleDict> {
    let inner = CheckpointModule::new(Semantic::new(weight, counter, seed)?);
    let sequential = Sequential::new().add(Residual { branch: inner });
    let mut list = ModuleList::new();
    list.push(sequential);
    let mut dict = ModuleDict::new();
    dict.insert("blocks", list)?;
    Ok(dict)
}
#[test]
fn nested_containers_residual_and_recompute_delegate_semantics() -> Result<()> {
    let path = Temp::new();
    let source = nested(99., 5, 13)?;
    let target = nested(2., 3, 5)?;
    checkpoint::save_model(&path.0, &source)?;
    bad_file(&path, "buffer/blocks.0.0.counter")?;
    let before = values(&target);
    let rng = target.rng_states();
    assert!(
        checkpoint::load_model(&path.0, &target)
            .unwrap_err()
            .to_string()
            .contains("semantic counter")
    );
    assert_eq!(values(&target), before);
    assert_eq!(target.rng_states(), rng);
    let mut state = source.state_dict();
    state.insert(
        "blocks.0.0.counter".into(),
        Tensor::from_i64(vec![-1], vec![])?,
    );
    assert!(target.load_state_dict(&state).is_err());
    assert_eq!(values(&target), before);
    Ok(())
}
#[test]
fn training_and_best_restore_reject_semantics_before_optimizer_model_or_rng_commit() -> Result<()> {
    let path = Temp::new();
    let source = Semantic::new(9., 4, 13)?;
    let target = Semantic::new(2., 3, 5)?;
    let mut a = Adam::new(source.parameters(), 0.4)?;
    let mut b = Adam::new(target.parameters(), 0.01)?;
    source.weight.set_grad(vec![3.])?;
    a.step()?;
    a.step()?;
    target.weight.set_grad(vec![0.7])?;
    b.step()?;
    checkpoint::save_training_checkpoint_with_metadata(
        &path.0,
        &source,
        &a,
        &TrainingMetadata::default(),
    )?;
    bad_file(&path, "buffer/counter")?;
    let before = values(&target);
    let rng = target.rng_states();
    let optimizer = b.state_dict();
    assert!(checkpoint::load_training_checkpoint_with_metadata(&path.0, &target, &mut b).is_err());
    assert_eq!(values(&target), before);
    assert_eq!(target.rng_states(), rng);
    assert_eq!(b.state_dict(), optimizer);
    let best = BestSnapshot::from_bytes(fs::read(&path.0)?)?;
    assert!(best.restore(&target, &mut b).is_err());
    assert_eq!(values(&target), before);
    assert_eq!(target.rng_states(), rng);
    assert_eq!(b.state_dict(), optimizer);
    Ok(())
}
#[derive(Debug)]
struct SharedName {
    parameter: Tensor,
    buffer: Tensor,
}
impl Module for SharedName {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.parameter)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.parameter.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("same".into(), self.parameter.clone())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("same".into(), self.buffer.clone())]
    }
}
#[test]
fn default_semantic_hook_preserves_separate_checkpoint_namespaces() -> Result<()> {
    let source = SharedName {
        parameter: Tensor::parameter(vec![9.], vec![])?,
        buffer: Tensor::from_i64(vec![7], vec![])?,
    };
    let target = SharedName {
        parameter: Tensor::parameter(vec![2.], vec![])?,
        buffer: Tensor::from_i64(vec![3], vec![])?,
    };
    let path = Temp::new();
    checkpoint::save_model(&path.0, &source)?;
    checkpoint::load_model(&path.0, &target)?;
    assert_eq!(target.parameter.data(), [9.]);
    assert_eq!(target.buffer.data_i64()?, [7]);
    Ok(())
}
