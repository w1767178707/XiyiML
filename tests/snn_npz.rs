use std::{
    fs,
    time::{SystemTime, UNIX_EPOCH},
};
use xiyiml::{DType, Result, Tensor, snn::events::*};
fn fixture(name: &str) -> &'static str {
    let prefix = format!("{name}\t");
    include_str!("fixtures/snn_npz.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap()
}
fn bytes(name: &str) -> Vec<u8> {
    let hex = fixture(name);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}
const NPZ: EventFormat = EventFormat::Npz {
    width: 10,
    height: 10,
};

#[test]
fn numpy_events_mixed_endian_structured_and_es_coordinates() -> Result<()> {
    for name in ["stored", "compressed", "structured"] {
        for format in [NPZ, EventFormat::DvsLip, EventFormat::AslDvs] {
            let data = EventStream::parse(&bytes(name), format)?;
            assert_eq!(
                data.events()
                    .iter()
                    .map(|e| (e.time, e.x, e.y, e.positive))
                    .collect::<Vec<_>>(),
                [
                    (1, 2, 1, true),
                    (2, 6, 9, true),
                    (2, 1, 3, false),
                    (4, 2, 3, true)
                ]
            );
        }
    }
    let stream = EventStream::parse(&bytes("es"), EventFormat::EsImageNet)?;
    assert_eq!(stream.dimensions(), (256, 256));
    let values = stream
        .events()
        .iter()
        .flat_map(|e| [e.time, e.x as u64, e.y as u64, u64::from(e.positive)])
        .collect::<Vec<_>>();
    assert_eq!(
        values,
        fixture("es_values")
            .split(',')
            .map(|v| v.parse::<u64>().unwrap())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn numpy_fortran_frames_and_dynamic_deflate() -> Result<()> {
    let data = decode_npz_frames(&bytes("frames"), DType::F32)?;
    assert_eq!(data.shape(), [3, 2, 2, 4]);
    let values = fixture("values")
        .split(',')
        .map(|v| v.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(data.data(), values);
    let large = decode_npz_frames(&bytes("dynamic"), DType::F64)?;
    assert_eq!(large.data(), (0..4096).map(f64::from).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn numeric_roundtrips_preserve_timestamps_and_logical_layout() -> Result<()> {
    for packed in [false, true] {
        let exact = Tensor::from_i64(vec![i64::MIN, i64::MAX], [2])?;
        assert_eq!(
            decode_npz_frames(&encode_npz_frames(&exact, packed)?, DType::I64)?.data_i64()?,
            exact.data_i64()?
        );
        let bits = Tensor::from_bool(vec![false, true], [2])?;
        assert_eq!(
            decode_npz_frames(&encode_npz_frames(&bits, packed)?, DType::Bool)?.data_bool()?,
            [false, true]
        );
        let stream = EventStream::new(
            10,
            10,
            vec![Event {
                time: u64::MAX,
                x: 7,
                y: 2,
                positive: true,
            }],
        )?;
        let out = EventStream::parse(&stream.to_npz(packed)?, NPZ)?;
        assert_eq!(stream.events(), out.events());
        let silent = EventStream::new(10, 10, vec![])?;
        assert!(
            EventStream::parse(&silent.to_npz(packed)?, NPZ)?
                .events()
                .is_empty()
        );
        for dtype in [DType::F64, DType::F32, DType::F16] {
            let data = Tensor::new_with_dtype(
                (0..512).map(|i| (i % 19) as f64 / 7.).collect(),
                [16, 32],
                dtype,
            )?
            .transpose(0, 1)?;
            let bytes = encode_npz_frames(&data, packed)?;
            let y = decode_npz_frames(&bytes, dtype)?;
            assert_eq!(data.shape(), y.shape());
            assert_eq!(data.data(), y.data());
        }
    }
    let z = Tensor::zeros(&[1024, 8])?;
    assert!(encode_npz_frames(&z, true)?.len() * 10 < encode_npz_frames(&z, false)?.len());
    Ok(())
}

#[test]
fn local_npz_file_api_and_default_frame_dtype() -> Result<()> {
    let dir = std::env::temp_dir().join(format!(
        "xiyi-npz-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir)?;
    let class = dir.join("0");
    fs::create_dir(&class)?;
    let p = class.join("sample.npz");
    let stream = EventStream::parse(&bytes("stored"), NPZ)?;
    stream.save_npz(&p, true)?;
    let ds = EventDataset::from_folders(&dir, NPZ)?;
    let (x, labels) = ds
        .batches(1, Binning::Count(3), DType::F64, None)?
        .next()
        .unwrap()?;
    assert_eq!(labels.data_i64()?, [0]);
    assert_eq!(x.sum()?.item()?, 4.);
    save_npz_frames(&p, &x, false)?;
    let y = load_npz_frames(&p)?;
    fs::remove_file(&p)?;
    fs::remove_dir(&class)?;
    fs::remove_dir(&dir)?;
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!(x.data(), y.data());
    Ok(())
}

#[test]
fn rejects_non_numeric_unsafe_or_inconsistent_archives() -> Result<()> {
    for name in ["object", "traversal", "shape"] {
        assert!(decode_npz_frames(&bytes(name), DType::F64).is_err());
        assert!(EventStream::parse(&bytes(name), NPZ).is_err());
    }
    let b = bytes("compressed");
    for i in 0..b.len() {
        assert!(EventStream::parse(&b[..i], NPZ).is_err());
    }
    let mut corrupt = bytes("stored");
    corrupt[76] ^= 4;
    assert!(EventStream::parse(&corrupt, NPZ).is_err());
    let mut oversized = bytes("frames");
    let directory = oversized
        .windows(4)
        .position(|w| w == b"PK\x01\x02")
        .unwrap();
    oversized[directory + 24..directory + 28].fill(255);
    assert!(decode_npz_frames(&oversized, DType::F32).is_err());
    Ok(())
}
