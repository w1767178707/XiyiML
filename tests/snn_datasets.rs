use xiyiml::{DType, Result, Tensor, snn::events::*};

fn fixture(k: &str) -> &'static str {
    include_str!("fixtures/snn_datasets.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{k}\t")))
        .unwrap()
}
fn bytes(k: &str) -> Vec<u8> {
    fixture(k)
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}
fn compare(k: &str, x: &Tensor) {
    let mut pairs = fixture(k).split_whitespace();
    let frames = pairs.next().unwrap().parse::<usize>().unwrap();
    assert_eq!(x.shape(), [frames, 700]);
    let mut expected = vec![0.; frames * 700];
    for p in pairs {
        let (index, count) = p.split_once(':').unwrap();
        expected[index.parse::<usize>().unwrap()] = count.parse::<f64>().unwrap();
    }
    assert_eq!(x.data(), expected, "{k}");
}

#[test]
fn shd_and_ssc_vlen_samples_and_time_boundaries_match_spikingjelly() -> Result<()> {
    use AuditoryBinning::*;
    use AuditoryFormat::*;
    for (key, fmt) in [
        ("shd", SpikingHeidelbergDigits),
        ("ssc", SpikingSpeechCommands),
    ] {
        let d = AuditoryDataset::from_bytes(bytes(key), fmt)?;
        assert_eq!(d.len(), 4);
        assert_eq!(d.label(2)?, if key == "ssc" { 34 } else { 19 });
        for i in 0..3 {
            let (s, _) = d.get(i)?;
            for (name, bin) in [
                ("number", Count(4)),
                ("time", Time(4)),
                ("ms", DurationMs(2)),
            ] {
                let frame = s.frames(bin, DType::F32)?;
                if i != 2 || name != "ms" {
                    compare(&format!("{key}.{i}.{name}"), &frame);
                } else {
                    assert_eq!(frame.shape(), [1, 700]);
                }
            }
        }
        assert!(d.get(3)?.0.times().is_empty());
        assert!(d.get(4).is_err());
        let (x, y, lengths) = d
            .batches(4, DurationMs(2), DType::F32, None)?
            .next()
            .unwrap()?;
        assert_eq!(x.shape(), [4, 5, 700]);
        assert_eq!(lengths.data_i64()?, [3, 5, 1, 1]);
        assert_eq!(y.data_i64()?[0], 4);
        assert_eq!(x.sum()?.item()?, 9.);
    }
    assert!(AuditoryDataset::from_bytes(bytes("ssc"), SpikingHeidelbergDigits).is_err());
    Ok(())
}

#[test]
fn weighted_duplicate_events_receive_the_same_adjoint() -> Result<()> {
    let d = AuditoryDataset::from_bytes(bytes("shd"), AuditoryFormat::SpikingHeidelbergDigits)?;
    let s = d.get(0)?.0;
    let w = Tensor::parameter(vec![1., 2., 3., 4., 5.], [5])?;
    s.weighted_frames(AuditoryBinning::DurationMs(2), &w)?
        .square()?
        .sum()?
        .backward()?;
    assert_eq!(w.grad().unwrap(), [2., 10., 10., 8., 10.]);
    assert!(AuditorySample::new(vec![1., 0.], vec![1, 2]).is_err());
    assert!(AuditorySample::new(vec![0.], vec![700]).is_err());
    assert!(
        s.frames(AuditoryBinning::Time(usize::MAX), DType::F64)
            .is_err()
    );
    Ok(())
}
#[test]
fn matlab_coordinates_match_scipy_spikingjelly_conversion() -> Result<()> {
    let expected = EventStream::parse(&bytes("asl"), EventFormat::AslDvs)?;
    for k in ["mat0", "mat1"] {
        let data = bytes(k);
        let x = EventStream::parse(&data, EventFormat::AslDvs)?;
        assert_eq!(x.events(), expected.events());
        assert_eq!(x.dimensions(), (240, 180));
        assert!(EventStream::parse(&data[..data.len() - 1], EventFormat::AslDvs).is_err());
    }
    let b = EventStream::parse(&bytes("bullying"), EventFormat::Bullying10k)?;
    assert_eq!(b.dimensions(), (346, 260));
    assert_eq!(
        b.events()[0],
        Event {
            time: 10,
            x: 345,
            y: 259,
            positive: false
        }
    );
    Ok(())
}

#[test]
fn local_split_manifests_frame_caches_and_padded_batches() -> Result<()> {
    use std::fs;
    let temp = std::env::temp_dir().join(format!(
        "xiyi-events-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&temp)?;
    let root = temp.join("recordings");
    fs::create_dir_all(root.join("action_300"))?;
    fs::write(root.join("action_300/x.npz"), bytes("asl"))?;
    fs::write(root.join("train_label.txt"), "action_300/x 300\n")?;
    let d = EventDataset::hardvs(&root, EventSplit::Train)?;
    assert_eq!(d.samples()[0].label, 299);
    fs::write(root.join("test_label.txt"), "action_300/../../other 300\n")?;
    assert!(EventDataset::hardvs(&root, EventSplit::Test).is_err());
    let dest = temp.join("cache");
    let cached = d.cache_frames(&dest, Binning::Count(2), DType::F32, true)?;
    let (x, y) = cached.get(0, DType::F64)?;
    assert_eq!(x.shape(), [2, 2, 260, 346]);
    assert_eq!(x.sum()?.item()?, 4.);
    assert_eq!(y, 299);
    assert!(
        d.cache_frames(&dest, Binning::Count(2), DType::F32, true)
            .is_err()
    );
    assert_eq!(
        FrameDataset::open(&dest)?.get(0, DType::F64)?.0.data(),
        x.data()
    );
    let root = temp.join("categories");
    fs::create_dir_all(root.join("kicking/one"))?;
    for i in 0..6 {
        fs::write(root.join(format!("kicking/one/{i}.npy")), bytes("bullying"))?;
    }
    assert_eq!(
        EventDataset::bullying10k(&root, EventSplit::Train)?
            .samples()
            .len(),
        4
    );
    let test = EventDataset::bullying10k(&root, EventSplit::Test)?;
    assert_eq!(test.samples().len(), 2);
    assert_eq!(test.samples()[0].label, 9);
    let ready = temp.join("bullying_raw");
    fs::create_dir_all(ready.join("train/3"))?;
    fs::create_dir_all(ready.join("test/9"))?;
    fs::write(ready.join("train/3/a.npy"), bytes("bullying"))?;
    for i in 0..2 {
        fs::write(ready.join(format!("test/9/{i}.npy")), bytes("bullying"))?;
    }
    let train = EventDataset::from_split(&ready, EventFormat::Bullying10k, EventSplit::Train)?;
    assert_eq!(train.get(0)?.1, 3);
    let test = EventDataset::bullying10k(&ready, EventSplit::Test)?;
    assert_eq!(test.len(), 2);
    assert_eq!(test.get(1)?.1, 9);
    fs::create_dir_all(ready.join("test/10"))?;
    assert!(EventDataset::bullying10k(&ready, EventSplit::Test).is_err());
    assert!(EventDataset::bullying10k(&ready, EventSplit::Validation).is_err());
    let data = temp.join("shd.h5");
    fs::write(&data, bytes("shd"))?;
    let d = AuditoryDataset::open(&data, AuditoryFormat::SpikingHeidelbergDigits)?;
    let cache = d.cache_frames(
        temp.join("auditory"),
        AuditoryBinning::DurationMs(2),
        DType::F64,
        false,
    )?;
    for (x, y) in d
        .batches(3, AuditoryBinning::DurationMs(2), DType::F32, Some(42))?
        .zip(cache.padded_batches(3, DType::F32, Some(42))?)
    {
        let (a, b, c) = x?;
        let (e, f, g) = y?;
        assert_eq!(a.data(), e.data());
        assert_eq!(b.data(), f.data());
        assert_eq!(c.data(), g.data());
    }
    drop(d);
    fs::remove_dir_all(temp)?;
    Ok(())
}

#[test]
fn reject_truncated_hdf5_headers_and_inconsistent_heap_records() {
    use AuditoryFormat::SpikingHeidelbergDigits;
    let raw = bytes("shd");
    for size in [0, 8, 90, raw.len() - 1] {
        assert!(
            AuditoryDataset::from_bytes(raw[..size].to_vec(), SpikingHeidelbergDigits).is_err()
        );
    }
    let mut raw = raw;
    let index = raw.windows(4).position(|b| b == b"GCOL").unwrap();
    raw[index + 8..index + 16].fill(255);
    assert!(AuditoryDataset::from_bytes(raw, SpikingHeidelbergDigits).is_err());
}
