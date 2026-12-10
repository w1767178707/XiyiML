use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use xiyiml::{
    DType, Error, Result, Tensor,
    nn::{Module, ParameterDict},
    safetensors::*,
};

const FIXTURE: &[u8] = include_bytes!("fixtures/safetensors_cpu.safetensors");
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "xiyiml-safe-{}-{}.safetensors",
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
fn file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}
fn assert_equal(a: &SafeTensors, b: &SafeTensors) -> Result<()> {
    assert_eq!(a.metadata, b.metadata);
    assert_eq!(
        a.tensors.keys().collect::<Vec<_>>(),
        b.tensors.keys().collect::<Vec<_>>()
    );
    for (name, x) in &a.tensors {
        let y = &b.tensors[name];
        assert_eq!(x.dtype(), y.dtype());
        assert_eq!(x.shape(), y.shape());
        match x.dtype() {
            DType::F16 => assert_eq!(x.data_f16_bits()?, y.data_f16_bits()?),
            DType::BF16 => assert_eq!(x.data_bf16_bits()?, y.data_bf16_bits()?),
            DType::F32 => assert_eq!(x.data_f32_bits()?, y.data_f32_bits()?),
            DType::F64 => assert_eq!(
                x.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                y.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            ),
            DType::I64 => assert_eq!(x.data_i64()?, y.data_i64()?),
            DType::Bool => assert_eq!(x.data_bool()?, y.data_bool()?),
        }
    }
    Ok(())
}

#[test]
fn official_python_fixture_round_trips_all_storage_bits_and_unicode_metadata() -> Result<()> {
    let original = decode(FIXTURE)?;
    assert_eq!(original.tensors.len(), 11);
    assert_eq!(
        original.tensors["i64.exact"].data_i64()?,
        vec![
            i64::MIN,
            i64::MAX,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            0
        ]
    );
    assert_eq!(original.tensors["f32.bits"].data_f32_bits()?[6], 0x7f800001);
    assert!(
        original
            .tensors
            .values()
            .all(|t| t.is_leaf() && !t.requires_grad())
    );
    assert_equal(&original, &decode(&encode(&original)?)?)?;
    Ok(())
}

#[test]
fn noncontiguous_views_pack_logical_order_and_keep_raw_float_payloads() -> Result<()> {
    let raw = Tensor::from_f32_bits(vec![0x7f800001, 0xff800001, 0x80000000, 1], vec![2, 2])?;
    let half = Tensor::from_f16_bits(vec![0x7d01, 0xfd01, 0x8000, 1], vec![2, 2])?;
    let ints = Tensor::from_i64(
        vec![i64::MAX, i64::MIN, 9_007_199_254_740_993, 0],
        vec![2, 2],
    )?;
    let values = SafeTensors::new(
        [
            ("raw".into(), raw.transpose(0, 1)?),
            ("half".into(), half.transpose(0, 1)?),
            ("int".into(), ints.transpose(0, 1)?),
        ],
        BTreeMap::new(),
    )?;
    let restored = decode(&encode(&values)?)?;
    assert_equal(&values, &restored)?;
    assert_eq!(
        restored.tensors["raw"].data_f32_bits()?,
        vec![0x7f800001, 0x80000000, 0xff800001, 1]
    );
    assert!(restored.tensors.values().all(Tensor::is_contiguous));
    Ok(())
}

#[test]
fn arbitrary_json_key_order_surrogates_and_empty_tensor_offsets_are_valid() -> Result<()> {
    let bytes = file(
        r#"{"a\ud83e\udd80":{"data_offsets":[0,8],"shape":[],"dtype":"I64"},"empty":{"shape":[4,0],"dtype":"F32","data_offsets":[8,8]},"__metadata__":{"\u0061":"\ud83e\udd80"}}  
    "#,
        &i64::MAX.to_le_bytes(),
    );
    let decoded = decode(&bytes)?;
    assert_eq!(decoded.tensors["a🦀"].data_i64()?, vec![i64::MAX]);
    assert_eq!(decoded.metadata["a"], "🦀");
    assert_eq!(decoded.tensors["empty"].shape(), vec![4, 0]);
    let empty = SafeTensors::default();
    assert_equal(&empty, &decode(&encode(&empty)?)?)?;
    Ok(())
}

#[test]
fn malformed_header_shapes_offsets_and_trailing_payload_are_rejected() {
    for header in [
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
        r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"unknown":0}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1e0],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[18446744073709551616],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[18446744073709551615,0],"data_offsets":[0,0]}}"#,
        r#"{"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]},}"#,
        r#"{} {}"#,
        r#" { }"#,
        r#"{"__metadata__":{"a":1}}"#,
        r#"{"__metadata__":{"a":"1","\u0061":"2"}}"#,
        r#"{"__metadata__":{},"__metadata__":{}}"#,
        r#"{"\ud800":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"\udc00":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"\ud800\u0041":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"\x00":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
    ] {
        assert!(decode(&file(header, &[0; 4])).is_err(), "accepted {header}");
    }
    assert!(decode(&file("{}", &[0])).is_err());
    assert!(
        decode(&file(
            r#"{"x":{"dtype":"BOOL","shape":[1],"data_offsets":[0,1]}}"#,
            &[2]
        ))
        .is_err()
    );
    assert!(decode(&[0; 8]).is_err());
    let mut oversized = vec![0; 16];
    oversized[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(decode(&oversized).is_err());
    let mut utf8 = file("{}", &[]);
    utf8[8] = 0xff;
    assert!(decode(&utf8).is_err());
    let nested = format!("{{\"x\":{}0{}}}", "[".repeat(5000), "]".repeat(5000));
    assert!(decode(&file(&nested, &[])).is_err());
}

#[test]
fn bounded_decoder_rejects_every_truncation_and_never_panics_on_header_mutations() {
    for end in 0..FIXTURE.len() {
        assert!(
            decode(&FIXTURE[..end]).is_err(),
            "accepted truncation at {end}"
        );
    }
    let header = u64::from_le_bytes(FIXTURE[..8].try_into().unwrap()) as usize;
    for at in 0..header + 8 {
        for replacement in [0, 0xff, b'{', b'[', b'"', b'\\', b'0'] {
            let mut bytes = FIXTURE.to_vec();
            bytes[at] = replacement;
            assert!(
                std::panic::catch_unwind(|| decode(&bytes)).is_ok(),
                "panicked at byte {at}, replacement {replacement}"
            );
        }
    }
}

#[test]
fn unsupported_dtypes_are_explicit_and_resource_limits_apply_before_decode() -> Result<()> {
    let error = decode(&file(
        r#"{"x":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0; 4],
    ))
    .unwrap_err();
    assert!(error.to_string().contains("unsupported dtype"));
    let limits = SafeTensorLimits::default();
    for restricted in [
        SafeTensorLimits {
            max_file_bytes: FIXTURE.len() - 1,
            ..limits
        },
        SafeTensorLimits {
            max_header_bytes: 2,
            ..limits
        },
        SafeTensorLimits {
            max_tensors: 1,
            ..limits
        },
        SafeTensorLimits {
            max_rank: 0,
            ..limits
        },
        SafeTensorLimits {
            max_elements: 1,
            ..limits
        },
        SafeTensorLimits {
            max_name_bytes: 1,
            ..limits
        },
        SafeTensorLimits {
            max_metadata_entries: 0,
            ..limits
        },
        SafeTensorLimits {
            max_metadata_bytes: 1,
            ..limits
        },
    ] {
        assert!(decode_with_limits(FIXTURE, restricted).is_err());
        assert!(encode_with_limits(&decode(FIXTURE)?, restricted).is_err());
    }
    let x = Tensor::new(vec![1.], vec![1])?;
    assert!(
        SafeTensors::new(
            [("a".into(), x.clone()), ("a".into(), x.clone())],
            BTreeMap::new()
        )
        .is_err()
    );
    assert!(SafeTensors::new([("__metadata__".into(), x)], BTreeMap::new()).is_err());
    Ok(())
}

#[test]
fn atomic_file_replacement_and_invalid_exports_preserve_the_previous_file() -> Result<()> {
    let path = Temp::new();
    let original = decode(FIXTURE)?;
    save(&path.0, &original)?;
    assert_equal(&original, &load(&path.0)?)?;
    let previous = fs::read(&path.0)?;
    let mut invalid = original.clone();
    invalid
        .tensors
        .insert("__metadata__".into(), Tensor::scalar(0.));
    assert!(save(&path.0, &invalid).is_err());
    assert_eq!(fs::read(&path.0)?, previous);
    save(&path.0, &SafeTensors::default())?;
    assert!(load(&path.0)?.tensors.is_empty());
    assert!(
        load_with_limits(
            &path.0,
            SafeTensorLimits {
                max_file_bytes: 10,
                ..Default::default()
            }
        )
        .is_err()
    );
    Ok(())
}

#[derive(Debug)]
struct Positive {
    value: Tensor,
}
impl Module for Positive {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.value)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.value.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("value".into(), self.value.clone())]
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        if state
            .get("value")
            .is_none_or(|v| v.data().iter().any(|&x| x <= 0.))
        {
            return Err(Error::InvalidArgument("positive value required".into()));
        }
        Ok(())
    }
}
#[test]
fn model_loading_checks_names_shapes_dtype_aliases_and_custom_invariants_atomically() -> Result<()>
{
    let p = Tensor::parameter(vec![1., 2.], vec![2])?;
    let model = ParameterDict::from_parameters([("left", p.clone()), ("right", p.clone())])?;
    let mut weights = SafeTensors::new(
        [
            ("left".into(), Tensor::new(vec![3., 4.], vec![2])?),
            ("right".into(), Tensor::new(vec![3., 4.], vec![2])?),
        ],
        BTreeMap::new(),
    )?;
    weights.restore_model(&model)?;
    assert_eq!(p.data(), vec![3., 4.]);
    weights
        .tensors
        .insert("right".into(), Tensor::new(vec![5., 6.], vec![2])?);
    assert!(weights.restore_model(&model).is_err());
    assert_eq!(p.data(), vec![3., 4.]);
    weights.tensors.remove("right");
    assert!(weights.restore_model(&model).is_err());
    assert_eq!(p.data(), vec![3., 4.]);
    weights.tensors.insert(
        "right".into(),
        Tensor::new_with_dtype(vec![3., 4.], vec![2], DType::F32)?,
    );
    assert!(weights.restore_model(&model).is_err());
    weights
        .tensors
        .insert("right".into(), Tensor::new(vec![f64::NAN, 4.], vec![2])?);
    assert!(weights.restore_model(&model).is_err());
    assert_eq!(p.data(), vec![3., 4.]);
    let model = Positive {
        value: Tensor::parameter(vec![2.], vec![])?,
    };
    let invalid = SafeTensors::new([("value".into(), Tensor::scalar(-1.))], BTreeMap::new())?;
    assert!(invalid.restore_model(&model).is_err());
    assert_eq!(model.value.item()?, 2.);
    let path = Temp::new();
    save_model(
        &path.0,
        &model,
        BTreeMap::from([("source".into(), "torch".into())]),
    )?;
    model.value.assign(&[10.])?;
    let metadata = load_model(&path.0, &model)?;
    assert_eq!(model.value.item()?, 2.);
    assert_eq!(metadata["source"], "torch");
    Ok(())
}

#[test]
fn rust_written_file_preserves_the_reference_storage_bytes() -> Result<()> {
    let weights = decode(FIXTURE)?;
    let temp = Temp::new();
    let path = std::env::var_os("XIYIML_SAFETENSORS_TEST_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.0.clone());
    save(&path, &weights)?;
    assert_equal(&load(path)?, &weights)
}
