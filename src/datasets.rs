//! Bundled datasets and readers for local, extracted vision, audio and text corpora.
pub mod archive;
pub mod audio;
pub mod cnndm;
pub mod glue;
pub mod squad;
pub mod text;
pub mod vision;

/// TSV inventory of TorchVision 0.29, TorchAudio 2.11 and TorchText 0.18 datasets.
/// Columns give the domain, upstream name, availability and Rust reader.
pub const PYTORCH_CATALOG_TSV: &str = include_str!("../datasets/pytorch-catalog.tsv");

use crate::data::{Dataset, OwnedSample, OwnedTensor, OwnedTensorData, Sample, ThreadDataset};
use crate::{Error, Result, Tensor, random::Rng};
use std::borrow::Cow;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
}

/// Grayscale pixels are stored as bytes and converted to F32 only when sampled.
#[derive(Debug)]
pub struct ImageDataset {
    height: usize,
    width: usize,
    pixels: Cow<'static, [u8]>,
    labels: Cow<'static, [u8]>,
}

impl ImageDataset {
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Borrow unnormalized grayscale pixels in sample order and their class labels.
    pub fn as_bytes(&self) -> (&[u8], &[u8]) {
        (&self.pixels, &self.labels)
    }

    /// Image dimensions in (height, width) order.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.height, self.width)
    }

    fn row(&self, index: usize) -> Result<(impl Iterator<Item = f32> + '_, u8)> {
        let &label = self
            .labels
            .get(index)
            .ok_or_else(|| Error::InvalidArgument(format!("image index {index} out of range")))?;
        let width = self.height * self.width;
        let start = index * width;
        let pixels = self.pixels[start..start + width]
            .iter()
            .map(|&p| f32::from(p) / 255.);
        Ok((pixels, label))
    }

    /// Gather a batch in caller-specified order as normalized F32 NCHW and class indices.
    pub fn batch(&self, indices: &[usize]) -> Result<(Tensor, Vec<usize>)> {
        let stride = self.height * self.width;
        let count = indices
            .len()
            .checked_mul(stride)
            .ok_or_else(|| Error::InvalidShape("image batch size overflow".into()))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::InvalidShape("image batch exceeds allocation capacity".into()))?;
        let mut labels = Vec::with_capacity(indices.len());
        for &index in indices {
            let (pixels, label) = self.row(index)?;
            labels.push(usize::from(label));
            values.extend(pixels);
        }
        let images =
            Tensor::from_f32_values(values, vec![indices.len(), 1, self.height, self.width])?;
        Ok((images, labels))
    }
}

impl Dataset for ImageDataset {
    fn len(&self) -> usize {
        self.labels.len()
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let (pixels, label) = self.row(index)?;
        Ok(Sample {
            input: Tensor::from_f32_values(pixels.collect(), vec![1, self.height, self.width])?,
            target: Tensor::from_i64(vec![i64::from(label)], [])?,
        })
    }

    fn stacked_batch(&self, indices: &[usize]) -> Option<Result<(Tensor, Tensor)>> {
        Some((|| {
            if indices.is_empty() {
                return Err(Error::InvalidArgument(
                    "cannot collate an empty batch".into(),
                ));
            }
            let (inputs, labels) = self.batch(indices)?;
            let targets = Tensor::from_i64(
                labels.into_iter().map(|v| v as i64).collect(),
                [indices.len()],
            )?;
            Ok((inputs, targets))
        })())
    }
}

impl ThreadDataset for ImageDataset {
    fn len(&self) -> usize {
        self.labels.len()
    }

    fn get_owned(&self, index: usize, _rng: &mut Rng) -> Result<OwnedSample> {
        let (pixels, label) = self.row(index)?;
        Ok(OwnedSample {
            input: OwnedTensor::new(
                OwnedTensorData::F32(pixels.collect()),
                vec![1, self.height, self.width],
            )?,
            target: OwnedTensor::new(OwnedTensorData::I64(vec![i64::from(label)]), vec![])?,
        })
    }
}

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("invalid IDX dataset: {reason}"))
}

fn word(header: &[u8], offset: usize) -> usize {
    u32::from_be_bytes(header[offset..offset + 4].try_into().unwrap()) as usize
}

fn dimensions(images: &[u8], labels: &[u8]) -> Result<(usize, usize, usize, usize)> {
    if images.len() < 16 || labels.len() < 8 {
        return Err(invalid("truncated header"));
    }
    if word(images, 0) != 2051 || word(labels, 0) != 2049 {
        return Err(invalid(
            "expected uncompressed unsigned-byte image and label files",
        ));
    }
    let count = word(images, 4);
    let height = word(images, 8);
    let width = word(images, 12);
    if count == 0 || count != word(labels, 4) || height == 0 || width == 0 {
        return Err(invalid("empty dimensions or mismatched sample counts"));
    }
    let size = count
        .checked_mul(height)
        .and_then(|x| x.checked_mul(width))
        .filter(|&x| x <= isize::MAX as usize)
        .ok_or_else(|| invalid("image dimensions overflow"))?;
    Ok((count, height, width, size))
}

fn from_parts(
    height: usize,
    width: usize,
    pixels: Cow<'static, [u8]>,
    labels: Cow<'static, [u8]>,
) -> Result<ImageDataset> {
    if labels.iter().any(|&label| label >= 10) {
        return Err(invalid("class label outside 0..10"));
    }
    Ok(ImageDataset {
        height,
        width,
        pixels,
        labels,
    })
}

fn embedded(images: &'static [u8], labels: &'static [u8]) -> Result<ImageDataset> {
    let (n, h, w, size) = dimensions(images, labels)?;
    if images.len() - 16 != size || labels.len() - 8 != n {
        return Err(invalid("payload length differs from header"));
    }
    from_parts(h, w, (&images[16..]).into(), (&labels[8..]).into())
}

/// All 1,593 SEMEION digits in their original order. The dataset has no official split.
pub fn semeion() -> Result<ImageDataset> {
    embedded(
        include_bytes!("../datasets/semeion/images.idx3"),
        include_bytes!("../datasets/semeion/labels.idx1"),
    )
}

/// The first 100 training or 20 test examples of each Fashion-MNIST class in source order.
pub fn fashion_mnist_sample(split: Split) -> Result<ImageDataset> {
    match split {
        Split::Train => embedded(
            include_bytes!("../datasets/fashion-mnist/train-images.idx3"),
            include_bytes!("../datasets/fashion-mnist/train-labels.idx1"),
        ),
        Split::Test => embedded(
            include_bytes!("../datasets/fashion-mnist/test-images.idx3"),
            include_bytes!("../datasets/fashion-mnist/test-labels.idx1"),
        ),
    }
}

/// Read an uncompressed IDX3 image file and IDX1 label file, such as an official MNIST or Fashion-MNIST split.
pub fn load_mnist_idx(images: impl AsRef<Path>, labels: impl AsRef<Path>) -> Result<ImageDataset> {
    let mut images = File::open(images)?;
    let mut labels = File::open(labels)?;
    let mut ih = [0; 16];
    let mut lh = [0; 8];
    images.read_exact(&mut ih)?;
    labels.read_exact(&mut lh)?;
    let (n, h, w, size) = dimensions(&ih, &lh)?;
    if images.metadata()?.len() != size as u64 + 16 || labels.metadata()?.len() != n as u64 + 8 {
        return Err(invalid("file length differs from dimensions"));
    }
    fn read_payload(file: &mut File, size: usize) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|_| invalid("data exceeds allocation capacity"))?;
        data.resize(size, 0);
        file.read_exact(&mut data)?;
        Ok(data)
    }
    from_parts(
        h,
        w,
        read_payload(&mut images, size)?.into(),
        read_payload(&mut labels, n)?.into(),
    )
}
