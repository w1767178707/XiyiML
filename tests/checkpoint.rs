use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use xiyiml::{
    Result, Tensor,
    checkpoint::*,
    nn::Module,
    optim::{Adam, Optimizer, Sgd, SgdConfig},
};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TestPath(PathBuf);

impl TestPath {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-checkpoint-test-{}-{}.nfrg",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        )))
    }
}

impl Drop for TestPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Debug)]
struct TestModel {
    weight: Tensor,
    buffer: Tensor,
}

impl TestModel {
    fn new() -> Result<Self> {
        Ok(Self {
            weight: Tensor::parameter(vec![1.5, -2.0], vec![2])?,
            buffer: Tensor::new(vec![0.125], vec![1])?,
        })
    }
}

impl Module for TestModel {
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
        vec![("running_mean".into(), self.buffer.clone())]
    }
    fn train(&mut self) {}
    fn eval(&mut self) {}
}

fn entries() -> Result<Vec<(String, Tensor)>> {
    Ok(vec![
        (
            "weights".into(),
            Tensor::new(vec![1.0, -2.0, 3.25, -0.0], vec![2, 2])?,
        ),
        ("标量".into(), Tensor::scalar(7.0)),
    ])
}

#[test]
fn deterministic_roundtrip_preserves_names_shapes_and_bits() -> Result<()> {
    let original = entries()?;
    let mut reordered = original.clone();
    reordered.reverse();
    let bytes = encode_named_tensors(&original)?;
    assert_eq!(bytes, encode_named_tensors(&reordered)?);
    let loaded = decode_named_tensors(&bytes)?;
    for (name, tensor) in original {
        let (_, decoded) = loaded.iter().find(|(other, _)| *other == name).unwrap();
        assert_eq!(tensor.shape(), decoded.shape());
        assert_eq!(
            tensor
                .data()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            decoded
                .data()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(!decoded.requires_grad());
    }
    Ok(())
}

#[test]
fn model_roundtrip_preserves_parameter_identity_and_buffers() -> Result<()> {
    let model = TestModel::new()?;
    let identity = model.weight.id();
    let path = TestPath::new();
    save_model(&path.0, &model)?;
    model.weight.assign(&[9.0, 10.0])?;
    model.buffer.assign(&[99.0])?;
    load_model(&path.0, &model)?;
    assert_eq!(model.weight.data(), [1.5, -2.0]);
    assert_eq!(model.buffer.data(), [0.125]);
    assert_eq!(model.weight.id(), identity);
    assert!(model.weight.requires_grad());
    // Replacing an existing file must work on both Unix and Windows.
    save_model(&path.0, &model)?;
    load_model(&path.0, &model)?;
    Ok(())
}

#[test]
fn all_prefix_truncations_and_accidental_corruption_are_rejected() -> Result<()> {
    let bytes = encode_named_tensors_with_format(&entries()?, WeightFormat::Nfg)?;
    for length in 0..bytes.len() {
        assert!(
            decode_named_tensors(&bytes[..length]).is_err(),
            "accepted length {length}"
        );
    }
    for index in 0..bytes.len() {
        let mut damaged = bytes.clone();
        damaged[index] ^= 0x40;
        assert!(
            decode_named_tensors(&damaged).is_err(),
            "accepted corruption at {index}"
        );
    }
    Ok(())
}

#[test]
fn bad_schema_is_transactional() -> Result<()> {
    let first = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
    let second = Tensor::parameter(vec![3.0], vec![1])?;
    let targets = vec![("a".into(), first.clone()), ("b".into(), second.clone())];
    let saved = vec![
        ("a".into(), Tensor::new(vec![10.0, 20.0], vec![2])?),
        ("b".into(), Tensor::new(vec![30.0, 40.0], vec![2])?),
    ];
    assert!(restore_named_tensors(&targets, &saved).is_err());
    assert_eq!(first.data(), [1.0, 2.0]);
    assert_eq!(second.data(), [3.0]);
    let wrong_names = vec![
        ("a".into(), saved[0].1.clone()),
        ("c".into(), Tensor::scalar(9.0)),
    ];
    assert!(restore_named_tensors(&targets, &wrong_names).is_err());
    assert_eq!(first.data(), [1.0, 2.0]);
    Ok(())
}

#[test]
fn tied_parameters_require_consistent_checkpoint_values() -> Result<()> {
    let shared = Tensor::parameter(vec![1.0], vec![1])?;
    let targets = vec![("a".into(), shared.clone()), ("b".into(), shared.clone())];
    let saved = vec![
        ("a".into(), Tensor::new(vec![3.0], vec![1])?),
        ("b".into(), Tensor::new(vec![4.0], vec![1])?),
    ];
    assert!(restore_named_tensors(&targets, &saved).is_err());
    assert_eq!(shared.data(), [1.0]);
    let consistent = vec![
        ("a".into(), saved[0].1.clone()),
        ("b".into(), saved[0].1.clone()),
    ];
    restore_named_tensors(&targets, &consistent)?;
    assert_eq!(shared.data(), [3.0]);
    Ok(())
}

#[test]
fn limits_duplicates_and_nonfinite_values_are_rejected() -> Result<()> {
    let tensors = entries()?;
    let bytes = encode_named_tensors(&tensors)?;
    let limits = CheckpointLimits {
        max_bytes: bytes.len() - 1,
        ..CheckpointLimits::default()
    };
    assert!(decode_named_tensors_with_limits(&bytes, limits).is_err());
    assert!(encode_named_tensors_with_limits(&tensors, limits).is_err());
    let limits = CheckpointLimits {
        max_elements: 1,
        ..CheckpointLimits::default()
    };
    assert!(decode_named_tensors_with_limits(&bytes, limits).is_err());
    assert!(
        encode_named_tensors(&[
            ("same".into(), Tensor::scalar(1.0)),
            ("same".into(), Tensor::scalar(2.0))
        ])
        .is_err()
    );
    assert!(encode_named_tensors(&[(String::new(), Tensor::scalar(1.0))]).is_err());
    assert!(encode_named_tensors(&[("nan".into(), Tensor::scalar(f64::NAN))]).is_err());
    Ok(())
}

fn repair_checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let sum = bytes[..end]
        .iter()
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        });
    bytes[end..].copy_from_slice(&sum.to_le_bytes());
}

#[test]
fn structurally_invalid_records_are_rejected_even_with_valid_checksum() -> Result<()> {
    let original =
        encode_named_tensors_with_format(&[("a".into(), Tensor::scalar(2.0))], WeightFormat::Nfg)?;
    let mutate = |start: usize, data: &[u8]| {
        let mut bytes = original.clone();
        bytes[start..start + data.len()].copy_from_slice(data);
        repair_checksum(&mut bytes);
        assert!(decode_named_tensors(&bytes).is_err());
    };
    mutate(0, b"X");
    mutate(8, &99_u32.to_le_bytes()); // unknown format version
    mutate(12, &u32::MAX.to_le_bytes()); // impossible record count
    mutate(16, &u32::MAX.to_le_bytes()); // impossible name size
    mutate(20, &[0xff]); // invalid UTF-8
    mutate(21, &[0xff]); // unknown dtype
    mutate(22, &u32::MAX.to_le_bytes()); // excessive rank
    mutate(26, &2_u64.to_le_bytes()); // shape/element mismatch
    mutate(34, &f64::NAN.to_le_bytes());
    let mut trailing = original[..original.len() - 8].to_vec();
    trailing.push(1);
    trailing.extend_from_slice(&[0; 8]);
    repair_checksum(&mut trailing);
    assert!(decode_named_tensors(&trailing).is_err());
    Ok(())
}

#[test]
fn version_one_checkpoints_remain_readable() -> Result<()> {
    let mut bytes = b"NFRGANN\0".to_vec();
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(b"a");
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u64.to_le_bytes());
    bytes.extend_from_slice(&2_u64.to_le_bytes());
    bytes.extend_from_slice(&1.25_f64.to_le_bytes());
    bytes.extend_from_slice(&(-0.5_f64).to_le_bytes());
    bytes.extend_from_slice(&[0; 8]);
    repair_checksum(&mut bytes);
    let values = decode_named_tensors(&bytes)?;
    assert_eq!(values[0].0, "a");
    assert_eq!(values[0].1.data(), [1.25, -0.5]);
    let path = TestPath::new();
    fs::write(&path.0, &bytes)?;
    assert_eq!(load_named_tensors(&path.0)?[0].1.data(), [1.25, -0.5]);
    Ok(())
}

#[test]
fn typed_streaming_roundtrip_preserves_exact_integer_bits_and_views() -> Result<()> {
    use xiyiml::tensor::DType;
    let integers = Tensor::from_i64(
        vec![
            i64::MIN,
            i64::MAX,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
        ],
        vec![2, 2],
    )?
    .transpose(0, 1)?;
    let values = vec![
        ("int".into(), integers.clone()),
        (
            "bool".into(),
            Tensor::from_bool(vec![true, false, true], vec![3])?,
        ),
        (
            "f32".into(),
            Tensor::new_with_dtype(vec![0.1, -1.5], vec![2], DType::F32)?,
        ),
    ];
    let path = TestPath::new();
    save_named_tensors(&path.0, &values)?;
    assert_eq!(
        fs::read(&path.0)?,
        encode_named_tensors_with_format(&values, WeightFormat::Nfg)?
    );
    for decoded in [
        decode_named_tensors(&fs::read(&path.0)?)?,
        load_named_tensors(&path.0)?,
    ] {
        for (name, original) in &values {
            let tensor = &decoded.iter().find(|(other, _)| other == name).unwrap().1;
            assert_eq!(tensor.dtype(), original.dtype());
            assert_eq!(tensor.shape(), original.shape());
            match tensor.dtype() {
                DType::I64 => assert_eq!(tensor.data_i64()?, original.data_i64()?),
                DType::Bool => assert_eq!(tensor.data_bool()?, original.data_bool()?),
                _ => assert_eq!(tensor.data(), original.data()),
            }
        }
    }
    let target = Tensor::from_i64(vec![0; 4], vec![2, 2])?;
    restore_named_tensors(
        &[("x".into(), target.clone())],
        &[("x".into(), integers.clone())],
    )?;
    assert_eq!(target.data_i64()?, integers.data_i64()?);
    Ok(())
}

fn training_step(model: &TestModel, optimizer: &mut impl Optimizer) -> Result<()> {
    optimizer.zero_grad();
    let input = Tensor::new(vec![0.5, -0.75], vec![2])?;
    model.forward(&input)?.powf(2.0)?.mean()?.backward()?;
    optimizer.step()
}

#[test]
fn training_checkpoint_resumes_adam_exactly() -> Result<()> {
    let original = TestModel::new()?;
    let mut optimizer = Adam::adamw(original.parameters(), 0.01, 0.02)?;
    for _ in 0..4 {
        training_step(&original, &mut optimizer)?;
    }
    let path = TestPath::new();
    save_training_checkpoint(&path.0, &original, &optimizer)?;

    let restored = TestModel::new()?;
    restored.weight.assign(&[99.0, -99.0])?;
    let mut resumed = Adam::new(restored.parameters(), 0.9)?;
    load_training_checkpoint(&path.0, &restored, &mut resumed)?;
    assert_eq!(original.weight.data(), restored.weight.data());
    assert_eq!(optimizer.state_dict(), resumed.state_dict());
    for _ in 0..5 {
        training_step(&original, &mut optimizer)?;
        training_step(&restored, &mut resumed)?;
        assert_eq!(original.weight.data(), restored.weight.data());
        assert_eq!(optimizer.state_dict(), resumed.state_dict());
    }
    Ok(())
}

#[test]
fn optimizer_only_roundtrip_preserves_sgd_momentum_and_u64_steps() -> Result<()> {
    let model = TestModel::new()?;
    let mut optimizer = Sgd::with_config(
        model.parameters(),
        SgdConfig {
            momentum: 0.9,
            nesterov: true,
            ..SgdConfig::default()
        },
    )?;
    training_step(&model, &mut optimizer)?;
    let mut state = optimizer.state_dict();
    state.step = u64::MAX - 3;
    state.parameter_steps[0] = state.step;
    optimizer.load_state_dict(&state)?;
    let path = TestPath::new();
    save_optimizer(&path.0, &optimizer)?;
    let mut restored = Sgd::new(model.parameters(), 0.123)?;
    load_optimizer(&path.0, &mut restored)?;
    assert_eq!(restored.state_dict(), optimizer.state_dict());
    Ok(())
}

#[test]
fn incompatible_optimizer_does_not_partially_restore_model() -> Result<()> {
    let source = TestModel::new()?;
    source.weight.assign(&[7.0, 8.0])?;
    let source_optimizer = Adam::new(source.parameters(), 0.01)?;
    let path = TestPath::new();
    save_training_checkpoint(&path.0, &source, &source_optimizer)?;
    let target = TestModel::new()?;
    let mut incompatible = Sgd::new(target.parameters(), 0.2)?;
    let before = incompatible.state_dict();
    assert!(load_training_checkpoint(&path.0, &target, &mut incompatible).is_err());
    assert_eq!(target.weight.data(), [1.5, -2.0]);
    assert_eq!(incompatible.state_dict(), before);
    Ok(())
}

#[derive(Debug)]
struct TwoParameters {
    a: Tensor,
    b: Tensor,
}

impl TwoParameters {
    fn new() -> Result<Self> {
        Ok(Self {
            a: Tensor::parameter(vec![1.0], vec![1])?,
            b: Tensor::parameter(vec![2.0], vec![1])?,
        })
    }
}

impl Module for TwoParameters {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.a)?.add(&self.b)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("a".into(), self.a.clone()), ("b".into(), self.b.clone())]
    }
}

#[test]
fn same_shape_optimizer_reordering_is_rejected() -> Result<()> {
    let source = TwoParameters::new()?;
    let optimizer = Adam::new(vec![source.b.clone(), source.a.clone()], 0.01)?;
    let path = TestPath::new();
    save_training_checkpoint(&path.0, &source, &optimizer)?;
    let target = TwoParameters::new()?;
    let mut reordered = Adam::new(target.parameters(), 0.01)?;
    assert!(load_training_checkpoint(&path.0, &target, &mut reordered).is_err());
    let unrelated = Tensor::parameter(vec![1.0], vec![1])?;
    let unbound = Adam::new(vec![unrelated], 0.01)?;
    assert!(save_training_checkpoint(&path.0, &target, &unbound).is_err());
    Ok(())
}
