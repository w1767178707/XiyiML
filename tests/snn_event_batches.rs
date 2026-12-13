use std::{fs, path::PathBuf};
use xiyiml::{DType, Result, Tensor, snn::events::*};

#[test]
fn absolute_bins_keep_silence_and_mask_only_outside_gradients() -> Result<()> {
    let stream = EventStream::new(
        1,
        1,
        [1, 15, 15, 19, 20]
            .into_iter()
            .map(|time| Event {
                time,
                x: 0,
                y: 0,
                positive: false,
            })
            .collect(),
    )?;
    assert_eq!(
        stream
            .frames_in(10..20, Binning::Time(5), DType::F32)?
            .data(),
        [0., 0., 0., 0., 2., 0., 0., 0., 1., 0.]
    );
    assert_eq!(
        stream
            .frames_in(10..25, Binning::Duration(4), DType::F64)?
            .data(),
        [0., 0., 2., 0., 2., 0., 0., 0.]
    );
    let w = Tensor::parameter(vec![1., 2., 3., 4., 5.], [5])?;
    stream
        .weighted_frames_in(10..20, Binning::Time(5), &w)?
        .square()?
        .sum()?
        .backward()?;
    assert_eq!(w.grad().unwrap(), [0., 10., 10., 8., 0.]);
    w.zero_grad();
    stream
        .weighted_frames_in(22..30, Binning::Count(2), &w)?
        .sum()?
        .backward()?;
    assert_eq!(w.grad().unwrap(), [0.; 5]);
    assert!(
        stream
            .frames_in(3..3, Binning::Time(2), DType::F64)
            .is_err()
    );
    assert_eq!(stream.time_surface(0, 3., DType::F64)?.data(), [0., 0.]);
    assert_eq!(stream.time_surface(15, 3., DType::F64)?.data(), [1., 0.]);
    assert_eq!(
        stream.time_surface(18, 3., DType::F64)?.data(),
        [(-1f64).exp(), 0.]
    );
    assert!(stream.time_surface(0, f64::NAN, DType::F32).is_err());
    Ok(())
}
struct Dir(PathBuf);

#[test]
fn weighted_collisions_validate_storage_and_propagate_hessians() -> Result<()> {
    let event = Event {
        time: 3,
        x: 0,
        y: 0,
        positive: true,
    };
    let s = EventStream::new(1, 1, vec![event; 2])?;
    let overflow = Tensor::full(&[2], 40000., DType::F16)?;
    assert!(s.weighted_frames(Binning::Time(1), &overflow).is_err());
    let x = Tensor::parameter(vec![2., -0.25], [2])?;
    let y = s.weighted_frames(Binning::Time(1), &x)?;
    let dx = y
        .square()?
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?;
    assert_eq!(dx[0].data(), [3.5, 3.5]);
    let second = dx[0]
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?;
    assert_eq!(second[0].data(), [4., 4.]);
    Ok(())
}

#[test]
fn spikingjelly_integer_intervals_assign_remainder_to_last_frame() -> Result<()> {
    let sample = EventStream::new(
        1,
        1,
        [0, 14, 15, 16, 24]
            .into_iter()
            .map(|time| Event {
                time,
                x: 0,
                y: 0,
                positive: false,
            })
            .collect(),
    )?;
    let bins = Binning::SpikingJellyTime(2);
    let selected = sample.frames_in(10..20, bins, DType::F32)?;
    assert_eq!(selected.data(), [1., 0., 2., 0.]);
    assert_eq!(
        selected.data(),
        sample.window(10, 20)?.frames(bins, DType::F32)?.data()
    );
    let events = [0, 2, 5].map(|time| Event {
        time,
        x: 0,
        y: 0,
        positive: false,
    });
    let stream = EventStream::new(1, 1, events.to_vec())?;
    let counts = |bin| stream.frames(bin, DType::F64)?.sum_dim(1, false);
    assert_eq!(counts(Binning::Time(2))?.data(), [2., 1.]);
    assert_eq!(counts(Binning::SpikingJellyTime(2))?.data(), [1., 2.]);
    assert_eq!(
        counts(Binning::SpikingJellyTime(6))?.data(),
        [0., 0., 0., 0., 0., 3.]
    );
    assert!(counts(Binning::SpikingJellyTime(0)).is_err());
    Ok(())
}
impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("xiyi-{name}-{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn folders_labels_partial_batches_and_lazy_failures() -> Result<()> {
    let d = Dir::new("events");
    for (i, label) in [9, 2, 9, 0, 3].into_iter().enumerate() {
        let folder = d.0.join(label.to_string());
        fs::create_dir_all(&folder)?;
        fs::write(
            folder.join(format!("{i}.bin")),
            [1, 1, 0, 0, 1, label, 1, 0, 0, i as u8 + 2],
        )?;
        fs::write(folder.join("notes.txt"), b"ignored")?;
    }
    let data = EventDataset::from_folders(&d.0, EventFormat::NMnist)?;
    let iter = |seed| data.batches(2, Binning::Time(2), DType::F32, seed);
    let mut batches = iter(None)?;
    assert_eq!(batches.len(), 3);
    let (x, y) = batches.next().unwrap()?;
    assert_eq!(x.shape(), [2, 2, 2, 34, 34]);
    assert_eq!(x.dtype(), DType::F32);
    assert_eq!(y.data_i64()?, [0, 2]);
    assert_eq!(x.data()[34 * 34 * 2 + 34], 1.);
    let (x, y) = batches.last().unwrap()?;
    assert_eq!(x.shape(), [1, 2, 2, 34, 34]);
    assert_eq!(y.data_i64()?, [9]);
    let sequence = || {
        iter(Some(234))?
            .map(|b| b?.1.data_i64())
            .collect::<Result<Vec<_>>>()
    };
    assert_eq!(sequence()?, sequence()?);
    assert!(
        data.batches(2, Binning::Duration(1), DType::F64, None)?
            .next()
            .unwrap()
            .is_err()
    );
    assert!(data.batches(0, Binning::Time(1), DType::F64, None).is_err());
    fs::write(&data.samples()[0].path, [5])?;
    let mut batches = iter(None)?;
    assert!(batches.next().unwrap().is_err());
    assert!(batches.next().unwrap().is_ok());
    Ok(())
}
#[test]
fn gesture_split_respects_half_open_labels_and_never_rebases() -> Result<()> {
    let d = Dir::new("gestures");
    let mut bytes = Vec::new();
    for value in [1u32, 8, 4, 0, 2, 2, 2, 1, 15, 3, 20] {
        bytes.extend(value.to_le_bytes());
    }
    let csv = d.0.join("trial_labels.csv");
    let split = d.0.join("trials_to_train.txt");
    fs::write(d.0.join("trial.aedat"), bytes)?;
    fs::write(
        &csv,
        "class,startTime_usec,endTime_usec\r\n1,10,20\r\n11,20,30\r\n",
    )?;
    fs::write(&split, "trial.aedat\n")?;
    let data = EventDataset::gesture_split(&split)?;
    let (x, y) = data
        .batches(4, Binning::Time(2), DType::F32, None)?
        .next()
        .unwrap()?;
    assert_eq!(y.data_i64()?, [0, 10]);
    assert_eq!(
        x.reshape(&[8, 128 * 128])?.sum_dim(1, false)?.data(),
        [0., 0., 1., 0., 0., 1., 0., 0.]
    );
    for malformed in ["0,1,2", "12,1,2", "3,10,10", "1,,2", "1,1,2,3", "1,3"] {
        fs::write(&csv, malformed)?;
        assert!(EventDataset::gesture_split(&split).is_err());
    }
    fs::write(&split, "../trial.aedat")?;
    assert!(EventDataset::gesture_split(&split).is_err());
    Ok(())
}
