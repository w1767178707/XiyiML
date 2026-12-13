use std::{
    fs,
    io::Read,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
use xiyiml::{
    DType, Result, Tensor,
    datasets::audio::{SpeechCommands, SpeechSplit},
    random::Rng,
    snn::events::{resources::*, *},
};

struct Tmp(PathBuf);
impl Tmp {
    fn new(key: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "xiyi-src-{key}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn item(key: &str) -> &'static str {
    [
        include_str!("fixtures/snn_events_resources.tsv"),
        include_str!("fixtures/snn_npz.tsv"),
        include_str!("fixtures/snn_datasets.tsv"),
    ]
    .iter()
    .flat_map(|s| s.lines())
    .find_map(|s| s.strip_prefix(&format!("{key}\t")))
    .unwrap()
}
fn fixture(key: &str) -> Vec<u8> {
    let s = item(key);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn verified_zip_to_train_and_test_with_local_reader() -> Result<()> {
    let tmp = Tmp::new("zip");
    let root = &tmp.0;
    let res = [
        DatasetResource {
            file: "Train.zip",
            url: "digits",
            md5: item("digits.md5"),
        },
        DatasetResource {
            file: "Test.zip",
            url: "test",
            md5: item("test.md5"),
        },
    ];
    let mut calls = 0;
    let dest = root.join("output");
    assert_eq!(
        prepare_zips(
            &res,
            root.join("archives"),
            &dest,
            ZipLimits::default(),
            |r| {
                calls += 1;
                Ok(std::io::Cursor::new(fixture(r.url)))
            }
        )?,
        3
    );
    assert_eq!(calls, 2);
    for (split, labels) in [(EventSplit::Train, vec![3, 7]), (EventSplit::Test, vec![3])] {
        let d = EventDataset::from_split(&dest, EventFormat::NMnist, split)?;
        let (x, y) = d
            .batches(3, Binning::Count(2), DType::F32, None)?
            .next()
            .unwrap()?;
        assert_eq!(y.data_i64()?, labels);
        assert_eq!(x.sum()?.item()?, 2. * labels.len() as f64);
    }
    let file = res[0].fetch(root.join("archives"), |_| -> Result<fs::File> {
        panic!("unexpected download")
    })?;
    fs::write(&file, b"bad")?;
    assert!(
        res[0]
            .fetch(root.join("archives"), |_| Ok(std::io::empty()))
            .is_err()
    );
    assert_eq!(fs::read(file)?, b"bad");
    let long = DatasetResource {
        file: "long.bin",
        url: "long",
        md5: item("long.md5"),
    };
    assert!(long.fetch(root, |_| Ok(std::io::empty())).is_err());
    assert!(!root.join("long.bin").exists());
    let file = long.fetch(root, |_| Ok(std::io::repeat(b'0').take(65597)))?;
    long.verify(file)?;
    assert_eq!(
        (CIFAR10_DVS.len(), BULLYING10K.len(), AUDITORY.len()),
        (10, 10, 5)
    );
    Ok(())
}

#[test]
fn rejects_archive_escape_links_corruption_and_oversize_members() -> Result<()> {
    let tmp = Tmp::new("invalid-zip");
    let root = &tmp.0;
    let archive = root.join("source.zip");
    for key in ["dot", "path", "backslash", "link", "corrupt"] {
        fs::write(&archive, fixture(key))?;
        assert!(
            extract_zips([&archive], root.join(key), ZipLimits::default()).is_err(),
            "{key}"
        );
        assert!(!root.join("outside.bin").exists());
    }
    fs::write(&archive, fixture("digits"))?;
    for (k, limits) in [
        ZipLimits {
            total: 19,
            ..Default::default()
        },
        ZipLimits {
            member: 9,
            ..Default::default()
        },
        ZipLimits {
            entries: 1,
            ..Default::default()
        },
    ]
    .into_iter()
    .enumerate()
    {
        assert!(extract_zips([&archive], root.join(format!("limit{k}")), limits).is_err())
    }
    Ok(())
}
#[test]
fn tebn_uses_file_ids_and_real_class_labels_for_subsets() -> Result<()> {
    let root = Tmp::new("tebn");
    for (class, ids) in [("truck", vec![99, 100, 999]), ("cat", vec![0, 900])] {
        let folder = root.0.join(class);
        fs::create_dir(&folder)?;
        for id in ids {
            fs::write(folder.join(format!("cifar10_{class}_{id}.aedat")), [0; 8])?;
        }
    }
    for (split, labels) in [
        (EventSplit::Test, vec![3, 9]),
        (EventSplit::Train, vec![3, 9, 9]),
    ] {
        let ds = EventDataset::from_split(&root.0, EventFormat::Cifar10Dvs, split)?;
        assert_eq!(
            ds.samples().iter().map(|s| s.label).collect::<Vec<_>>(),
            labels
        );
        assert_eq!(ds.get(0)?.0.events().len(), 1);
    }
    assert!(EventDataset::cifar10_tebn(&root.0, EventSplit::Validation).is_err());
    fs::write(root.0.join("cat/cifar10_cat_1000.aedat"), [])?;
    assert!(EventDataset::cifar10_tebn(&root.0, EventSplit::Train).is_err());
    let packed = Tmp::new("tebn-npz");
    fs::create_dir_all(packed.0.join("test/frog"))?;
    fs::write(
        packed.0.join("test/frog/cifar10_frog_0.npz"),
        fixture("compressed"),
    )?;
    let ds = EventDataset::cifar10_tebn(&packed.0, EventSplit::Test)?;
    assert_eq!(ds.get(0)?.1, 6);
    Ok(())
}

#[test]
fn validation_manifest_and_missing_lip_classes_do_not_shift_labels() -> Result<()> {
    let tmp = Tmp::new("validation");
    let root = &tmp.0;
    for class in ["class1", "class2", "class10"] {
        fs::create_dir_all(root.join("train").join(class))?;
    }
    fs::write(root.join("train/class2/one.npz"), fixture("es"))?;
    fs::create_dir(root.join("val"))?;
    fs::write(root.join("val/one.npz"), fixture("es"))?;
    let labels = root.join("vallabel.txt");
    fs::write(&labels, "one.npz 2\n")?;
    for split in [EventSplit::Train, EventSplit::Validation, EventSplit::Test] {
        let ds = EventDataset::es_imagenet(root, split)?;
        assert_eq!(ds.get(0)?.1, 2);
    }
    for invalid in ["one.npz 5", "../one.npz 2", "one.npz 2\none.npz 1"] {
        fs::write(&labels, invalid)?;
        assert!(EventDataset::es_imagenet(root, EventSplit::Test).is_err());
    }
    fs::create_dir_all(root.join("test/class2"))?;
    fs::write(root.join("test/class2/one.npy"), fixture("structured"))?;
    let lip = EventDataset::from_split(root, EventFormat::DvsLip, EventSplit::Test)?;
    assert_eq!(lip.get(0)?.1, 2);
    Ok(())
}

#[test]
fn window_bounds_are_preserved_across_event_and_parallel_frame_caches() -> Result<()> {
    let tmp = Tmp::new("convert");
    let root = &tmp.0;
    let path = root.join("source.bin");
    let raw: Vec<u8> = (0..10).flat_map(|v| [0, 0, 0, 0, v]).collect();
    fs::write(&path, &raw)?;
    let ds = EventDataset::new(
        EventFormat::NMnist,
        [0..4, 4..16, 20..32, 30..31]
            .into_iter()
            .enumerate()
            .map(|(i, r)| EventSample {
                path: path.clone(),
                label: i as i64,
                window: Some(r),
            })
            .collect(),
    )?;
    let cache = root.join("events");
    assert!(ds.cache_events(&cache, true, 0).is_err());
    ds.cache_events(&cache, true, 2)?;
    let cached = EventDataset::open_cache(&cache)?;
    let seq = ds.cache_frames(root.join("seq"), Binning::Duration(2), DType::F32, true)?;
    let par = cached.cache_frames_parallel(
        root.join("par"),
        Binning::Duration(2),
        DType::F32,
        true,
        3,
    )?;
    let custom = ds.cache_frames_with(root.join("custom"), true, |stream, label| {
        Tensor::new(vec![label as f64, stream.events().len() as f64], [2, 1])
    })?;
    for (i, n) in [4, 6, 0, 0].into_iter().enumerate() {
        let (x, k) = cached.get(i)?;
        assert_eq!(k, i as i64);
        assert_eq!(x.events(), ds.get(i)?.0.events());
        assert_eq!(x.events().len(), n);
        let a = seq.get(i, DType::F32)?.0;
        let b = par.get(i, DType::F32)?.0;
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.data(), b.data());
        assert_eq!(custom.get(i, DType::F32)?.0.data(), [i as f64, n as f64]);
    }
    assert_eq!(par.get(2, DType::F32)?.0.shape()[0], 6);
    assert!(cached.get(4).is_err());
    assert_eq!(fs::read(path)?, raw);
    assert!(
        ds.cache_frames_with(root.join("bad"), false, |_, _| Tensor::new(vec![1.], [5]))
            .is_err()
    );
    assert!(FrameDataset::open(root.join("bad")).is_err());
    Ok(())
}
#[test]
fn official_auditory_splits_and_custom_integrator() -> Result<()> {
    use AuditoryFormat::*;
    let tmp = Tmp::new("auditory");
    let root = &tmp.0;
    fs::write(root.join("ssc_valid.h5"), fixture("ssc"))?;
    fs::write(root.join("shd_train.h5"), fixture("shd"))?;
    assert!(
        AuditoryDataset::from_split(root, SpikingHeidelbergDigits, EventSplit::Validation).is_err()
    );
    for (split, fmt, id) in [
        (EventSplit::Train, SpikingHeidelbergDigits, 19),
        (EventSplit::Validation, SpikingSpeechCommands, 34),
    ] {
        let d = AuditoryDataset::from_split(root, fmt, split)?;
        let c = d.cache_frames_with(root.join(format!("{fmt:?}")), false, |s, _| {
            Tensor::new(vec![s.units().len() as f64], [1])
        })?;
        assert_eq!(c.get(2, DType::F64)?.1, id);
    }
    Ok(())
}

fn wav(samples: &[i16]) -> Vec<u8> {
    let size = (samples.len() * 2) as u32;
    let mut data = b"RIFF".to_vec();
    data.extend((36 + size).to_le_bytes());
    data.extend(b"WAVEfmt ");
    data.extend(16u32.to_le_bytes());
    data.extend([1, 0, 1, 0]);
    data.extend(16000u32.to_le_bytes());
    data.extend(32000u32.to_le_bytes());
    data.extend([2, 0, 16, 0]);
    data.extend(b"data");
    data.extend(size.to_le_bytes());
    for sample in samples {
        data.extend(sample.to_le_bytes())
    }
    data
}
#[test]
fn speech_command_peak_normalization_group_weights_and_seeded_silence() -> Result<()> {
    let tmp = Tmp::new("audio");
    let root = &tmp.0;
    for key in ["yes", "no", "_background_noise_"] {
        fs::create_dir(root.join(key))?;
    }
    for f in [
        "yes/x_nohash_1.wav",
        "yes/b_nohash_0.wav",
        "no/a_nohash_0.wav",
    ] {
        fs::write(root.join(f), wav(&[0, 1024, -2048, 512]))?;
    }
    fs::write(
        root.join("_background_noise_/background.wav"),
        wav(&[1, 2, 3, 4, 5]),
    )?;
    fs::write(root.join("testing_list.txt"), "")?;
    fs::write(root.join("validation_list.txt"), "")?;
    let labels = |k: &str| match k {
        "yes" => Some(4),
        "no" => Some(12),
        "_silence_" => Some(19),
        _ => None,
    };
    let d = SpeechCommands::open(root, SpeechSplit::Training, labels, 1, 4)?;
    assert_eq!(d.labels(), [12, 4, 4, 19]);
    assert_eq!(d.weights(), [0.4, 0.2, 0.2, 0.4]);
    assert_eq!(d.get(1, &mut Rng::new(9))?.0.data(), [0., 0.5, -1., 0.25]);
    let first = d.get(3, &mut Rng::new(8))?.0;
    assert_eq!(first.shape(), [1, 4]);
    assert_eq!(first.data(), d.get(3, &mut Rng::new(8))?.0.data());
    assert_eq!(first.data()[3], 1.);
    fs::write(
        root.join("training_list.txt"),
        "yes/x_nohash_1.wav\nno/a_nohash_0.wav\n",
    )?;
    let sub = SpeechCommands::open(root, SpeechSplit::Training, labels, 0, 3)?;
    assert_eq!(sub.labels(), [4, 12]);
    assert_eq!(
        sub.get_with(0, &mut Rng::new(0), Tensor::abs)?.0.data(),
        [0., 0.5, 1., 0.25]
    );
    fs::write(root.join("testing_list.txt"), "yes/x_nohash_1.wav\n")?;
    assert!(SpeechCommands::open(root, SpeechSplit::Training, labels, 0, 3).is_err());
    Ok(())
}

#[test]
fn folder_sampling_and_file_integration_keep_the_original_layout() -> Result<()> {
    let tmp = Tmp::new("subset");
    let root = &tmp.0;
    let source = root.join("raw");
    for label in ["cat", "dog"] {
        let folder = source.join(label);
        fs::create_dir_all(&folder)?;
        for i in 0..5 {
            fs::write(
                folder.join(format!("{i}.bin")),
                [1, 2, 0, 0, 1, 2, 2, 128, 0, 5],
            )?;
        }
    }
    fs::create_dir(source.join("empty"))?;
    create_same_directory_structure(&source, root.join("structure"))?;
    assert!(root.join("structure/empty").is_dir());
    assert!(create_same_directory_structure(&source, source.join("nested")).is_err());
    for (key, mode) in [("links", SubsetMode::HardLink), ("copy", SubsetMode::Copy)] {
        assert_eq!(
            create_sub_dataset(&source, root.join(key), 0.5, mode, Some(4))?,
            4
        );
        assert_eq!(
            EventDataset::from_folders(root.join(key), EventFormat::NMnist)?.len(),
            4
        );
    }
    for label in ["cat", "dog"] {
        for i in 0..5 {
            let f = format!("{label}/{i}.bin");
            assert_eq!(
                root.join("links").join(&f).exists(),
                root.join("copy").join(&f).exists()
            );
        }
    }
    let (path, n) = integrate_events_file(
        source.join("cat/2.bin"),
        EventFormat::NMnist,
        root,
        Binning::Duration(2),
        DType::F32,
        true,
    )?;
    assert_eq!(n, 3);
    assert_eq!(path, root.join("2_3.npz"));
    assert_eq!(load_npz_frames(path)?.sum()?.item()?, 2.);
    Ok(())
}
#[test]
fn polarity_planes_export_sensor_sized_png_and_looped_gif() -> Result<()> {
    let tmp = Tmp::new("polarity");
    let x = Tensor::new(
        vec![
            0., 1., 2., 0., 1., 0., 1., 0., 0.5, 0., 1., 0., 1., 0., 0., 0.,
        ],
        [2, 2, 2, 2],
    )?;
    let mut saved = Vec::new();
    play_frames(&x, |i, w, h, frame| {
        assert_eq!((i, w, h), (saved.len(), 2, 2));
        saved.push(frame.to_vec());
        Ok(())
    })?;
    assert_eq!(saved[0], [0, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 0]);
    assert_eq!(&saved[1][..3], &[0, 128, 255]);
    let paths = save_as_pic(&x, &tmp.0, "spikes")?;
    assert_eq!(paths.len(), 2);
    let png = fs::read(&paths[0])?;
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png[16..24], &[0, 0, 0, 2, 0, 0, 0, 2]);
    let dest = tmp.0.join("spikes.gif");
    save_gif(&x, &dest, 4)?;
    let gif = fs::read(&dest)?;
    assert_eq!(&gif[..10], b"GIF89a\x02\x00\x02\x00");
    assert_eq!(
        gif.windows(4).filter(|w| *w == [0x21, 0xf9, 4, 4]).count(),
        2
    );
    assert_eq!(gif.last(), Some(&0x3b));
    assert!(save_as_pic(&x, &tmp.0, "../outside").is_err());
    assert!(save_gif(&x, &dest, 1).is_err());
    assert!(
        play_frames(
            &Tensor::new(vec![f64::NAN, 0.], [1, 2, 1, 1])?,
            |_, _, _, _| Ok(())
        )
        .is_err()
    );
    Ok(())
}
