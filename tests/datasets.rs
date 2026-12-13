use std::fs;
use xiyiml::data::Dataset;
use xiyiml::datasets::{Split, fashion_mnist_sample, load_mnist_idx, semeion};
use xiyiml::{DType, Result};

#[test]
fn offline_images_and_labels_match_the_original_splits() -> Result<()> {
    let digits = semeion()?;
    assert_eq!((digits.len(), digits.dimensions()), (1593, (16, 16)));
    let (images, labels) = digits.batch(&[1592, 0, 1592])?;
    assert_eq!(images.dtype(), DType::F32);
    assert_eq!(images.shape(), [3, 1, 16, 16]);
    assert_eq!(labels, [9, 0, 9]);
    let pixels = images.data();
    assert_eq!(pixels[..256].iter().sum::<f64>(), 91.);
    assert_eq!(pixels[256..512].iter().sum::<f64>(), 124.);
    assert_eq!(pixels[..256], pixels[512..]);
    assert!(digits.batch(&[1593]).is_err());
    for (split, count, first_sum) in [(Split::Train, 100, 76247), (Split::Test, 20, 33456)] {
        let data = fashion_mnist_sample(split)?;
        assert_eq!(data.dimensions(), (28, 28));
        assert_eq!(data.len(), 10 * count);
        let first = data.get(0)?;
        assert_eq!(first.input.shape(), [1, 28, 28]);
        assert!(first.target.shape().is_empty());
        assert_eq!(first.target.data_i64()?, [9]);
        assert_eq!(
            (first.input.data().iter().sum::<f64>() * 255.).round() as u32,
            first_sum
        );
        let indices: Vec<_> = (0..data.len()).collect();
        let mut classes = [0; 10];
        for batch in indices.chunks(17) {
            for label in data.batch(batch)?.1 {
                classes[label] += 1;
            }
        }
        assert_eq!(classes, [count; 10]);
    }
    Ok(())
}

#[test]
fn idx_reads_arbitrary_file_names_and_rejects_malformed_files() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("xiyiml idx 数据 {}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let inputs = dir.join("photos");
    let targets = dir.join("类别.raw");
    let valid_x = [0, 0, 8, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 255];
    let valid_y = [0, 0, 8, 1, 0, 0, 0, 1, 7];
    fs::write(&inputs, valid_x)?;
    fs::write(&targets, valid_y)?;
    let sample = load_mnist_idx(&inputs, &targets)?.get(0)?;
    assert_eq!(sample.input.data(), [0., 1.]);
    assert_eq!(sample.target.data_i64()?, [7]);
    for corrupt in [
        &valid_y[..4],
        &valid_y[..8],
        &[0, 0, 8, 1, 0, 0, 0, 2, 7],
        &[0, 0, 8, 1, 0, 0, 0, 1, 10],
    ] {
        fs::write(&targets, corrupt)?;
        assert!(load_mnist_idx(&inputs, &targets).is_err());
    }
    fs::write(&targets, valid_y)?;
    fs::write(&inputs, [0xff; 16])?;
    assert!(load_mnist_idx(&inputs, &targets).is_err());
    fs::write(
        &inputs,
        [
            0, 0, 8, 3, 0, 0, 0, 1, 255, 255, 255, 255, 255, 255, 255, 255,
        ],
    )?;
    assert!(load_mnist_idx(&inputs, &targets).is_err());
    fs::remove_file(inputs)?;
    fs::remove_file(targets)?;
    fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn image_batches_and_parallel_workers_preserve_pixel_bits_and_sample_order() -> Result<()> {
    use std::sync::Arc;
    use xiyiml::data::{BatchConfig, DataLoader, ParallelDataLoader, ParallelLoaderConfig};
    let images = Arc::new(fashion_mnist_sample(Split::Test)?);
    let bytes = include_bytes!("../datasets/fashion-mnist/test-images.idx3");
    let config = BatchConfig {
        batch_size: 17,
        shuffle: true,
        seed: 37,
        drop_last: false,
    };
    let mut local = DataLoader::new(&*images, config)?;
    let threaded = ParallelDataLoader::new(
        Arc::clone(&images),
        config,
        ParallelLoaderConfig {
            workers: 3,
            prefetch_factor: 2,
        },
    )?;
    for batch in threaded {
        let parallel = batch?;
        let serial = local.next().unwrap()?;
        assert_eq!(parallel.indices, serial.indices);
        assert_eq!(parallel.targets.data_i64()?, serial.targets.data_i64()?);
        let expected: Vec<_> = serial
            .indices
            .iter()
            .flat_map(|&i| {
                bytes[16 + i * 784..16 + (i + 1) * 784]
                    .iter()
                    .map(|&v| ((f64::from(v) / 255.) as f32).to_bits())
            })
            .collect();
        assert_eq!(serial.inputs.data_f32_bits()?, expected);
        assert_eq!(parallel.inputs.data_f32_bits()?, expected);
    }
    assert!(local.next().is_none());
    assert!(images.stacked_batch(&[]).unwrap().is_err());
    Ok(())
}
