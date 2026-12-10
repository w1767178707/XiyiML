use std::fs;
use std::path::{Path, PathBuf};
use xiyiml::data::Dataset;
use xiyiml::datasets::Split;
use xiyiml::datasets::vision::*;
use xiyiml::{DType, Result};

struct Temp(PathBuf);
impl Temp {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("xiyiml 视觉 {} {name}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

#[test]
fn moving_mnist_reads_time_major_frames_and_forecasting_targets() -> Result<()> {
    let tmp = Temp::new("moving");
    let path = tmp.0.join("我的序列.npy");
    let header = b"{'shape': (20, 2, 64, 64), 'descr': '|u1', 'fortran_order': False, }\n";
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header);
    for time in 0..20 {
        for sequence in 0..2 {
            bytes.extend(std::iter::repeat_n(2 * time + sequence, 4096));
        }
    }
    fs::write(&path, &bytes)?;
    {
        let full = moving_mnist(&path, None, 10)?;
        assert_eq!(full.len(), 2);
        assert_eq!(full.get(0)?.shape(), [20, 1, 64, 64]);
        let sample = full.forecast(1, 9)?;
        assert_eq!(sample.input.shape(), [9, 1, 64, 64]);
        assert_eq!(sample.target.shape(), [11, 1, 64, 64]);
        assert_eq!(sample.target.data()[0], f64::from(19f32 / 255.));
        assert!(full.forecast(1, 20).is_err());
        assert!(full.get(2).is_err());
    }
    let first = moving_mnist(&path, Some(Split::Train), 9)?.frames_u8(1)?;
    let last = moving_mnist(&path, Some(Split::Test), 9)?.frames_u8(1)?;
    assert_eq!(first.len(), 9 * 4096);
    assert_eq!(last.len(), 11 * 4096);
    assert_eq!(
        (
            first[0],
            first[first.len() - 1],
            last[0],
            last[last.len() - 1]
        ),
        (1, 17, 19, 39)
    );
    assert!(moving_mnist(&path, None, 20).is_err());
    fs::write(&path, &bytes[..bytes.len() - 1])?;
    assert!(moving_mnist(&path, None, 10).is_err());
    let i = bytes.windows(3).position(|w| w == b"|u1").unwrap();
    bytes[i + 1] = b'i';
    fs::write(&path, bytes)?;
    assert!(moving_mnist(&path, None, 10).is_err());
    Ok(())
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_idx(path: &Path, header: &[u32], payload: &[u8]) {
    let mut bytes: Vec<_> = header.iter().flat_map(|word| word.to_be_bytes()).collect();
    bytes.extend_from_slice(payload);
    fs::write(path, bytes).unwrap();
}

#[test]
fn cifar_planar_rgb_shards_and_both_target_levels() -> Result<()> {
    let tmp = Temp::new("cifar");
    let dir = &tmp.0;
    for i in 1..=5 {
        let mut row = vec![0; 3073];
        row[0] = i;
        row[1 + 1024 + 32 + 2] = 255;
        fs::write(dir.join(format!("data_batch_{i}.bin")), row)?;
    }
    let data = cifar10(dir, Split::Train)?;
    assert_eq!(data.len(), 5);
    for index in [4, 0, 3, 3] {
        let sample = data.get(index)?;
        assert_eq!(sample.input.dtype(), DType::F32);
        assert_eq!(sample.input.shape(), [3, 32, 32]);
        assert_eq!(sample.input.data()[1024 + 32 + 2], 1.);
        assert_eq!(sample.target.data_i64()?, [(index + 1) as i64]);
    }
    assert!(data.get(5).is_err());
    let mut row = vec![0; 3074];
    row[0] = 19;
    row[1] = 99;
    row[2] = 128;
    fs::write(dir.join("test.bin"), &row)?;
    for (level, label) in [(Cifar100Target::Fine, 99), (Cifar100Target::Coarse, 19)] {
        let sample = cifar100(dir, Split::Test, level)?.get(0)?;
        assert_eq!(sample.target.data_i64()?, [label]);
        assert_eq!(sample.input.data()[0], f64::from(128f32 / 255.));
    }
    row[0] = 20;
    fs::write(dir.join("test.bin"), &row)?;
    assert!(
        cifar100(dir, Split::Test, Cifar100Target::Fine)?
            .get(0)
            .is_err()
    );
    fs::write(dir.join("test.bin"), &row[..3073])?;
    assert!(cifar100(dir, Split::Test, Cifar100Target::Fine).is_err());
    Ok(())
}

#[test]
fn idx_families_preserve_emnist_labels_and_axes() -> Result<()> {
    let tmp = Temp::new("idx");
    let dir = &tmp.0;
    let mut pixels = vec![0; 784];
    pixels[58] = 255;
    for (kind, stem, max) in [
        (MnistKind::Mnist, "t10k", 9),
        (MnistKind::FashionMnist, "t10k", 9),
        (MnistKind::KMnist, "t10k", 9),
        (
            MnistKind::Emnist(EmnistSplit::Letters),
            "emnist-letters-test",
            26,
        ),
        (
            MnistKind::Emnist(EmnistSplit::ByClass),
            "emnist-byclass-test",
            61,
        ),
        (
            MnistKind::Emnist(EmnistSplit::ByMerge),
            "emnist-bymerge-test",
            46,
        ),
        (
            MnistKind::Emnist(EmnistSplit::Balanced),
            "emnist-balanced-test",
            46,
        ),
        (
            MnistKind::Emnist(EmnistSplit::Digits),
            "emnist-digits-test",
            9,
        ),
        (
            MnistKind::Emnist(EmnistSplit::Mnist),
            "emnist-mnist-test",
            9,
        ),
    ] {
        let labels = dir.join(format!("{stem}-labels-idx1-ubyte"));
        let images = dir.join(format!("{stem}-images-idx3-ubyte"));
        write_idx(&images, &[2051, 1, 28, 28], &pixels);
        write_idx(&labels, &[2049, 1], &[max]);
        let data = mnist(dir, kind, Split::Test)?;
        assert_eq!(data.image_shape(), [1, 28, 28]);
        let sample = data.get(0)?;
        assert_eq!(sample.input.data()[58], 1.);
        assert_eq!(sample.target.data_i64()?, [i64::from(max)]);
        drop(data);
        write_idx(&labels, &[2049, 1], &[max + 1]);
        assert!(mnist(dir, kind, Split::Test)?.get(0).is_err());
        write_idx(&labels, &[2049, 2], &[0, 0]);
        assert!(mnist(dir, kind, Split::Test).is_err());
    }
    Ok(())
}

#[test]
fn qmnist_signed_metadata_and_split_boundaries() -> Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let tmp = Temp::new("qmnist");
    let dir = &tmp.0;
    let images = dir.join("qmnist-test-images-idx3-ubyte");
    write_idx(&images, &[2051, 60000, 28, 28], &[]);
    fs::OpenOptions::new()
        .write(true)
        .open(&images)?
        .set_len(16 + 60000 * 784)?;
    let labels = dir.join("qmnist-test-labels-idx2-int");
    write_idx(&labels, &[0x0c02, 60000, 8], &[]);
    {
        let mut file = fs::OpenOptions::new().write(true).open(&labels)?;
        file.set_len(12 + 60000 * 32)?;
        for (row, class) in [(9999, 8i32), (10000, 7), (59999, 4)] {
            file.seek(SeekFrom::Start(12 + 32 * row))?;
            for field in [class, -123, i32::MAX, 70, 2, 0, 1, 0] {
                file.write_all(&field.to_be_bytes())?;
            }
        }
    }
    let first = qmnist(dir, QmnistSplit::Test10k, QmnistTarget::Class)?;
    assert_eq!(first.len(), 10000);
    assert_eq!(first.get(9999)?.target.data_i64()?, [8]);
    let remainder = qmnist(dir, QmnistSplit::Test50k, QmnistTarget::Metadata)?;
    assert_eq!(remainder.len(), 50000);
    let target = remainder.get(0)?.target;
    assert_eq!(target.shape(), [8]);
    assert_eq!(
        target.data_i64()?,
        [7, -123, i64::from(i32::MAX), 70, 2, 0, 1, 0]
    );
    assert_eq!(remainder.get(49999)?.target.data_i64()?[0], 4);
    assert!(remainder.get(50000).is_err());
    Ok(())
}

#[test]
fn stl10_transposes_each_plane_and_appends_unlabeled_after_fold() -> Result<()> {
    let tmp = Temp::new("stl10");
    let dir = &tmp.0;
    let mut pixels = vec![0; 3 * 3 * 96 * 96];
    let source = 3 * 96 * 96 + 2 * 96 * 96 + 5 * 96 + 3;
    pixels[source] = 255;
    fs::write(dir.join("train_X.bin"), pixels)?;
    fs::write(dir.join("train_y.bin"), [1, 10, 2])?;
    fs::write(dir.join("fold_indices.txt"), "1 0\n2")?;
    fs::write(dir.join("unlabeled_X.bin"), vec![42; 3 * 96 * 96])?;
    let data = stl10(dir, Stl10Split::TrainAndUnlabeled, Some(0))?;
    assert_eq!(data.len(), 3);
    let first = data.get(0)?;
    assert_eq!(first.input.shape(), [3, 96, 96]);
    assert_eq!(first.input.data()[2 * 96 * 96 + 3 * 96 + 5], 1.);
    assert_eq!(first.input.data()[2 * 96 * 96 + 5 * 96 + 3], 0.);
    assert_eq!(first.target.data_i64()?, [9]);
    assert_eq!(data.get(1)?.target.data_i64()?, [0]);
    assert_eq!(data.get(2)?.target.data_i64()?, [-1]);
    assert!(stl10(dir, Stl10Split::Unlabeled, Some(0)).is_err());
    assert!(stl10(dir, Stl10Split::Train, Some(10)).is_err());
    fs::write(dir.join("fold_indices.txt"), "3")?;
    assert!(stl10(dir, Stl10Split::Train, Some(0)).is_err());
    Ok(())
}
#[test]
fn photo_patches_and_chairs_preserve_axis_and_split() -> xiyiml::Result<()> {
    use xiyiml::datasets::vision::{ChairsSplit, flying_chairs, photo_tour};
    let d = std::env::temp_dir().join(format!("xiyi-chairs-photo-{}", std::process::id()));
    let folder = d.join("data");
    std::fs::create_dir_all(&folder)?;
    let mut image = b"P6\n# comment\n2 1\n255\n".to_vec();
    image.extend([0, 0, 255, 255, 0, 0]);
    for name in ["00001_img1.ppm", "00001_img2.ppm"] {
        std::fs::write(folder.join(name), &image)?;
    }
    let mut flow = b"PIEH".to_vec();
    flow.extend(2i32.to_le_bytes());
    flow.extend(1i32.to_le_bytes());
    for v in [1.0_f32, 3.0, 2.0, 4.0] {
        flow.extend(v.to_le_bytes());
    }
    std::fs::write(folder.join("00001_flow.flo"), &flow)?;
    std::fs::write(d.join("FlyingChairs_train_val.txt"), "2\n")?;
    assert!(flying_chairs(&d, ChairsSplit::Training)?.is_empty());
    let p = flying_chairs(&d, ChairsSplit::Validation)?.get(0)?;
    assert_eq!(p.first.shape(), [3, 1, 2]);
    assert_eq!(p.first.data(), [0., 1., 0., 0., 1., 0.]);
    assert_eq!(p.flow.data(), [1., 2., 3., 4.]);
    let mut bmp = vec![0u8; 54 + 128 * 64];
    bmp[..2].copy_from_slice(b"BM");
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&128u32.to_le_bytes());
    bmp[22..26].copy_from_slice(&64u32.to_le_bytes());
    bmp[26] = 1;
    bmp[28] = 8;
    bmp[54 + 128 * 63 + 64] = 255;
    std::fs::write(d.join("patches0000.bmp"), bmp)?;
    std::fs::write(d.join("info.txt"), "7 0\n9 0\n")?;
    std::fs::write(d.join("m50_100000_100000_0.txt"), "0 7 0 1 9 0\n")?;
    let photo = photo_tour(&d)?;
    assert_eq!(photo.labels(), [7, 9]);
    let (a, b, is_match) = photo.pair(0)?;
    assert!(!is_match);
    assert_eq!(a.data()[0], 0.);
    assert_eq!(b.data()[0], 1.);
    std::fs::remove_dir_all(d)?;
    Ok(())
}
