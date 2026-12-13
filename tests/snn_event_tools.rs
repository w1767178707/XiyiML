use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
use xiyiml::{DType, Result, Tensor, nn::Module, random::Rng, snn::events::*};

fn expected(name: &str) -> Vec<i64> {
    let prefix = format!("{name}\t");
    include_str!("fixtures/snn_event_tools.tsv")
        .lines()
        .find_map(|row| row.strip_prefix(&prefix))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn numbers(name: &str) -> Vec<f64> {
    expected(name).into_iter().map(|n| n as f64).collect()
}
fn check_events(s: &EventStream, name: &str) {
    let values = s
        .events()
        .iter()
        .flat_map(|e| [e.time as i64, e.x as i64, e.y as i64, i64::from(e.positive)])
        .collect::<Vec<_>>();
    assert_eq!(values, expected(name));
}
fn atis() -> Vec<u8> {
    vec![
        0, 0, 128, 0, 10, 1, 0, 0, 0, 10, 0, 1, 0, 0, 14, 0, 1, 0, 0, 14, 1, 1, 128, 0, 17, 1, 0,
        128, 0, 22,
    ]
}
fn nav() -> Vec<u8> {
    [(43u64, 303u64, 239u64, 1u64), (59, 5, 7, 0), (59, 3, 1, 1)]
        .into_iter()
        .flat_map(|(t, x, y, p)| (t | x << 32 | y << 41 | p << 49).to_le_bytes())
        .collect()
}
const FORMAT: EventFormat = EventFormat::Atis {
    width: 2,
    height: 2,
};

#[test]
fn atis_and_nav_gesture_match_spikingjelly() -> Result<()> {
    let bytes = atis();
    let s = EventStream::parse(&bytes, FORMAT)?;
    check_events(&s, "atis");
    let c = EventStream::parse(&[239, 179, 255, 255, 255], EventFormat::NCaltech101)?;
    assert_eq!(c.dimensions(), (240, 180));
    assert_eq!(c.events()[0].time, 0x7f_ffff);
    assert!(EventStream::parse(&[240, 179, 255, 255, 255], EventFormat::NCaltech101).is_err());
    let raw = EventStream::parse(
        &[2, 240, 128, 0, 1],
        EventFormat::Atis {
            width: 3,
            height: 241,
        },
    )?;
    assert_eq!(raw.events()[0].y, 240);
    assert!(EventStream::parse(&bytes[..bytes.len() - 1], FORMAT).is_err());
    let mut with_header = b"% Data\n\x00\x08".to_vec();
    with_header.extend(nav());
    for bytes in [nav(), with_header] {
        let s = EventStream::parse(&bytes, EventFormat::NavGesture)?;
        assert_eq!(s.dimensions(), (304, 240));
        check_events(&s, "nav");
    }
    assert!(EventStream::parse(b"% Data\n\x00\x01", EventFormat::NavGesture).is_err());
    assert!(EventStream::parse(&nav()[..7], EventFormat::NavGesture).is_err());
    Ok(())
}

#[test]
fn duration_terminal_boundaries_segment_indices_and_collisions() -> Result<()> {
    let s = EventStream::parse(&atis(), FORMAT)?;
    for (mode, name) in [
        (Binning::SpikingJellyTime(4), "time"),
        (Binning::Count(4), "number"),
        (Binning::SpikingJellyDuration(3), "duration3"),
        (Binning::SpikingJellyDuration(5), "duration5"),
    ] {
        let frames = s.frames(mode, DType::F64)?;
        assert_eq!(frames.data(), numbers(name));
        let ranges = s.segments(mode)?;
        if matches!(mode, Binning::Count(_) | Binning::SpikingJellyTime(_)) {
            let indices = ranges
                .iter()
                .flat_map(|r| [r.start as i64, r.end as i64])
                .collect::<Vec<_>>();
            assert_eq!(indices, expected(&format!("range_{name}")));
        }
        for (i, range) in ranges.into_iter().enumerate() {
            let frame = s.segment_frame(range, DType::F64)?;
            assert_eq!(frame.data(), frames.select(0, i as isize)?.data());
        }
    }
    assert_eq!(
        s.segment_frame(2..5, DType::F32)?.data(),
        numbers("segment")
    );
    assert!(s.segment_frame(0..7, DType::F64).is_err());
    assert_eq!(s.frames(Binning::Duration(3), DType::F64)?.shape()[0], 5);
    assert_eq!(s.segments(Binning::Count(8))?[7], 0..6);
    assert_eq!(s.segments(Binning::SpikingJellyTime(18))?[17], 0..6);
    let mode = Binning::SpikingJellyDuration(3);
    assert_eq!(
        s.frames_in(0..100, mode, DType::F32)?.data(),
        numbers("duration3")
    );
    assert_eq!(s.frames_in(10..11, mode, DType::F32)?.shape(), [1, 2, 2, 2]);
    assert_eq!(s.frames_in(100..103, mode, DType::F32)?.sum()?.item()?, 0.);
    assert!(
        s.frames(Binning::SpikingJellyDuration(0), DType::F32)
            .is_err()
    );
    let w = Tensor::parameter(vec![1.; 6], [6])?;
    s.weighted_frames(mode, &w)?.square()?.sum()?.backward()?;
    assert_eq!(w.grad().unwrap(), [2., 2., 4., 4., 2., 2.]);
    Ok(())
}

#[test]
fn stratified_split_is_disjoint_and_covers_all_classes() -> Result<()> {
    let labels = [1, 0, 2, 1, 2, 1, 0, 0, 2, 2];
    let split = |seed| split_to_train_test_set(0.6, &labels, 4, seed);
    let (train, test) = split(None)?;
    let indices = |key| {
        expected(key)
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>()
    };
    assert_eq!(train, indices("train"));
    assert_eq!(test, indices("test"));
    let (mut a, mut b) = split(Some(7))?;
    assert_eq!(split(Some(7))?, (a.clone(), b.clone()));
    assert_eq!(a.len(), train.len());
    assert_eq!(b.len(), test.len());
    a.append(&mut b);
    a.sort_unstable();
    assert_eq!(a, (0..labels.len()).collect::<Vec<_>>());
    assert!(split_to_train_test_set(f64::NAN, &labels, 4, None).is_err());
    assert!(split_to_train_test_set(1., &labels, 2, None).is_err());
    Ok(())
}

#[test]
fn padded_sequences_labels_gradients_and_both_mask_horizons() -> Result<()> {
    let mut batch = Vec::new();
    for (i, t) in [2, 4, 1, 3].into_iter().enumerate() {
        batch.push((
            Tensor::parameter((0..2 * t).map(|j| (10 * i + j) as f64).collect(), [t, 2])?,
            i as i64,
        ));
    }
    let (x, y, len) = pad_sequence_collate(&batch)?;
    assert_eq!(x.data(), numbers("padded"));
    assert_eq!(y.data_i64()?, [0, 1, 2, 3]);
    assert_eq!(len.data_i64()?, expected("lengths"));
    for (t, name) in [(None, "mask"), (Some(6), "extended")] {
        let mask = padded_sequence_mask(&len, t)?;
        assert_eq!(mask.shape(), [t.unwrap_or(4), 4]);
        assert_eq!(
            mask.data_bool()?,
            expected(name).iter().map(|&n| n > 0).collect::<Vec<_>>()
        );
    }
    x.square()?.sum()?.backward()?;
    for (sample, _) in batch {
        assert_eq!(sample.grad().unwrap(), sample.scale(2.)?.data());
    }
    assert!(pad_sequence_collate(&[]).is_err());
    assert!(padded_sequence_mask(&Tensor::from_i64(vec![-1], [1])?, None).is_err());
    assert!(padded_sequence_mask(&Tensor::ones(&[2])?, None).is_err());
    Ok(())
}

#[test]
fn temporal_subset_has_shared_sorted_indices_and_replayable_adjoint() -> Result<()> {
    let x = Tensor::parameter((0..24).map(f64::from).collect(), [2, 6, 2])?;
    // SplitMix64 seed 6 and NumPy seed 7 both select frames 0, 3 and 5.
    let layer = RandomTemporalDelete::new(3, true, 6);
    let rng = layer.rng_states();
    let y = layer.forward(&x)?;
    assert_eq!(y.data(), numbers("kept"));
    y.square()?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), numbers("adjoint"));
    layer.load_rng_states(&rng)?;
    assert_eq!(layer.forward(&x)?.data(), y.data());
    let mut rng = Rng::new(6);
    let z = random_temporal_delete(&x.transpose(0, 1)?, 3, false, &mut rng)?;
    assert_eq!(z.transpose(0, 1)?.data(), y.data());
    let before = rng.state_dict();
    assert!(random_temporal_delete(&x, 7, true, &mut rng).is_err());
    assert_eq!(rng.state_dict(), before);
    assert_eq!(
        random_temporal_delete(&x, 0, true, &mut rng)?.shape(),
        [2, 0, 2]
    );
    assert_eq!(
        random_temporal_delete(&x, 6, true, &mut rng)?.data(),
        x.data()
    );
    Ok(())
}

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn variable_event_batches_pack_each_sample_once_and_pad_on_the_right() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "xiyiml-event-tools-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let root = Temp(root);
    let class = root.0.join("gestures");
    fs::create_dir(&class)?;
    fs::write(class.join("03_ri_record.dat"), nav())?;
    let gestures = EventDataset::nav_gesture(&root.0)?;
    assert_eq!(gestures.samples()[0].label, 3);
    let mut expected = Vec::new();
    let mode = Binning::SpikingJellyDuration(3);
    for (i, end) in [4, 6, 2, 5, 3].into_iter().enumerate() {
        let bytes = &atis()[..end * 5];
        fs::write(class.join(format!("{i}.bin")), bytes)?;
        let s = EventStream::parse(bytes, FORMAT)?;
        expected.push((s.frames(mode, DType::F32)?, 0));
    }
    let set = EventDataset::from_folders(&root.0, FORMAT)?;
    let (a, b) = set.split_to_train_test_set(0.5, 1, None)?;
    assert_eq!((a.samples().len(), b.samples().len()), (3, 2));
    assert!(
        set.batches(4, mode, DType::F32, None)?
            .next()
            .unwrap()
            .is_err()
    );
    let mut it = set.padded_batches(4, mode, DType::F32, None)?;
    assert_eq!(it.len(), 2);
    for chunk in expected.chunks(4) {
        let (x, y, len) = it.next().unwrap()?;
        let reference = pad_sequence_collate(chunk)?;
        assert_eq!(x.shape(), reference.0.shape());
        assert_eq!(x.data(), reference.0.data());
        assert_eq!(y.data_i64()?, reference.1.data_i64()?);
        assert_eq!(len.data_i64()?, reference.2.data_i64()?);
    }
    assert!(it.next().is_none());
    let caltech = EventDataset::from_folders(&root.0, EventFormat::NCaltech101)?;
    assert_eq!(caltech.samples().len(), 5);
    Ok(())
}
