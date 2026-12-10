//! Local readers for extracted torchvision classification datasets.
//! Supply the directory containing the raw files. Inputs are F32 CHW in [0, 1].
mod flying_chairs;
mod grayscale;
pub use flying_chairs::{ChairsSplit, FlowPair, FlyingChairs, flying_chairs};
mod moving_mnist;
mod photo_tour;
pub use grayscale::{FerRecord, fer2013, usps};
pub use moving_mnist::{MovingMnist, moving_mnist};
pub use photo_tour::{PhotoTour, photo_tour};

use super::Split;
use crate::data::{Dataset, Sample};
use crate::{Error, Result, Tensor};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use std::sync::Mutex;

#[derive(Debug)]
struct Records {
    reader: Mutex<BufReader<File>>,
    offset: u64,
    size: usize,
    count: usize,
}

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("invalid vision dataset: {reason}"))
}

impl Records {
    fn new(file: File, offset: u64, size: usize) -> Result<Self> {
        let bytes = file
            .metadata()?
            .len()
            .checked_sub(offset)
            .ok_or_else(|| invalid("truncated header"))?;
        if bytes == 0 || !bytes.is_multiple_of(size as u64) {
            return Err(invalid("empty or partial record"));
        }
        let count = usize::try_from(bytes / size as u64)
            .map_err(|_| invalid("record count exceeds address space"))?;
        Ok(Self {
            reader: Mutex::new(BufReader::new(file)),
            offset,
            size,
            count,
        })
    }

    fn read(&self, row: usize, out: &mut [u8]) -> Result<()> {
        debug_assert!(row < self.count && out.len() == self.size);
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| invalid("file reader lock poisoned"))?;
        let position = self.offset + row as u64 * self.size as u64;
        if reader.stream_position()? != position {
            reader.seek(SeekFrom::Start(position))?;
        }
        reader.read_exact(out)?;
        Ok(())
    }
}

fn idx(path: &Path, magic: u32, dimensions: &[u32], size: usize) -> Result<Records> {
    let mut file = File::open(path)?;
    let mut word = || -> Result<u32> {
        let mut bytes = [0; 4];
        file.read_exact(&mut bytes)?;
        Ok(u32::from_be_bytes(bytes))
    };
    if word()? != magic {
        return Err(invalid("incorrect IDX type or rank"));
    }
    let count = word()? as usize;
    for &dimension in dimensions {
        if word()? != dimension {
            return Err(invalid("unexpected IDX dimensions"));
        }
    }
    let records = Records::new(file, 8 + dimensions.len() as u64 * 4, size)?;
    if count != records.count {
        return Err(invalid("IDX count disagrees with file length"));
    }
    Ok(records)
}

#[derive(Debug, Clone, Copy)]
pub enum Cifar100Target {
    Fine,
    Coarse,
}

#[derive(Debug, Clone, Copy)]
pub enum QmnistTarget {
    Class,
    Metadata,
}

#[derive(Debug)]
enum Targets {
    Cifar10,
    Cifar100(Cifar100Target),
    Byte {
        file: Records,
        min: u8,
        max: u8,
        subtract: u8,
    },
    Qmnist(Records, QmnistTarget),
    Unlabeled,
}

impl Targets {
    fn get(&self, row: usize, record: &[u8]) -> Result<Tensor> {
        let label = match self {
            Self::Cifar10 if record[0] < 10 => i64::from(record[0]),
            Self::Cifar100(mode) if record[0] < 20 && record[1] < 100 => i64::from(match mode {
                Cifar100Target::Fine => record[1],
                Cifar100Target::Coarse => record[0],
            }),
            Self::Byte {
                file,
                min,
                max,
                subtract,
            } => {
                let mut value = [0];
                file.read(row, &mut value)?;
                if value[0] < *min || value[0] > *max {
                    return Err(invalid("class label out of range"));
                }
                i64::from(value[0] - subtract)
            }
            Self::Qmnist(file, mode) => {
                let mut bytes = [0; 32];
                file.read(row, &mut bytes)?;
                let mut fields = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| i64::from(i32::from_be_bytes(b)));
                let class = fields.next().unwrap();
                if !(0..10).contains(&class) {
                    return Err(invalid("QMNIST class label out of range"));
                }
                if matches!(mode, QmnistTarget::Metadata) {
                    return Tensor::from_i64(std::iter::once(class).chain(fields).collect(), [8]);
                }
                class
            }
            Self::Unlabeled => -1,
            _ => return Err(invalid("CIFAR class label out of range")),
        };
        Tensor::from_i64(vec![label], [])
    }
}

#[derive(Debug)]
enum Rows {
    Contiguous(Range<usize>),
    Fold(Vec<usize>),
}

impl Rows {
    fn len(&self) -> usize {
        match self {
            Self::Contiguous(r) => r.len(),
            Self::Fold(indices) => indices.len(),
        }
    }

    fn at(&self, index: usize) -> usize {
        match self {
            Self::Contiguous(r) => r.start + index,
            Self::Fold(indices) => indices[index],
        }
    }
}

#[derive(Debug)]
struct Part {
    images: Records,
    targets: Targets,
    rows: Rows,
}

impl Part {
    fn new(images: Records, targets: Targets) -> Result<Self> {
        if let Targets::Byte { file, .. } | Targets::Qmnist(file, _) = &targets
            && file.count != images.count
        {
            return Err(invalid("different image and target counts"));
        }
        let rows = Rows::Contiguous(0..images.count);
        Ok(Self {
            images,
            targets,
            rows,
        })
    }
}

/// Random-access image dataset. Only sampled records are read into memory.
#[derive(Debug)]
pub struct VisionDataset {
    parts: Vec<Part>,
    shape: [usize; 3],
    transpose: bool,
    count: usize,
}

impl VisionDataset {
    fn new(parts: Vec<Part>, shape: [usize; 3], transpose: bool) -> Result<Self> {
        let count = parts
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.rows.len()))
            .ok_or_else(|| invalid("sample count overflow"))?;
        Ok(Self {
            parts,
            shape,
            transpose,
            count,
        })
    }

    pub fn image_shape(&self) -> [usize; 3] {
        self.shape
    }
}

impl Dataset for VisionDataset {
    fn len(&self) -> usize {
        self.count
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let mut local = index;
        for part in &self.parts {
            if local >= part.rows.len() {
                local -= part.rows.len();
                continue;
            }
            let row = part.rows.at(local);
            let mut record = vec![0; part.images.size];
            part.images.read(row, &mut record)?;
            let target = part.targets.get(row, &record)?;
            let [channels, height, width] = self.shape;
            let pixels = &record[record.len() - channels * height * width..];
            let values = if self.transpose {
                let mut values = Vec::with_capacity(pixels.len());
                for plane in pixels.chunks_exact(height * width) {
                    for y in 0..height {
                        for x in 0..width {
                            values.push(f32::from(plane[x * height + y]) / 255.);
                        }
                    }
                }
                values
            } else {
                pixels.iter().map(|&b| f32::from(b) / 255.).collect()
            };
            return Ok(Sample {
                input: Tensor::from_f32_values(values, self.shape.to_vec())?,
                target,
            });
        }
        Err(invalid(&format!("sample index {index} out of range")))
    }
}

/// Read the official CIFAR-10 binary distribution (data_batch_1.bin … data_batch_5.bin or test_batch.bin).
pub fn cifar10(raw_dir: impl AsRef<Path>, split: Split) -> Result<VisionDataset> {
    let names = match split {
        Split::Train => (1..=5).map(|i| format!("data_batch_{i}.bin")).collect(),
        Split::Test => vec!["test_batch.bin".into()],
    };
    let mut parts = Vec::new();
    for name in names {
        let images = Records::new(File::open(raw_dir.as_ref().join(name))?, 0, 3073)?;
        parts.push(Part::new(images, Targets::Cifar10)?);
    }
    VisionDataset::new(parts, [3, 32, 32], false)
}

/// Read train.bin or test.bin from the official CIFAR-100 binary distribution.
pub fn cifar100(
    raw_dir: impl AsRef<Path>,
    split: Split,
    target: Cifar100Target,
) -> Result<VisionDataset> {
    let name = match split {
        Split::Train => "train.bin",
        Split::Test => "test.bin",
    };
    let images = Records::new(File::open(raw_dir.as_ref().join(name))?, 0, 3074)?;
    VisionDataset::new(
        vec![Part::new(images, Targets::Cifar100(target))?],
        [3, 32, 32],
        false,
    )
}

#[derive(Debug, Clone, Copy)]
pub enum EmnistSplit {
    ByClass,
    ByMerge,
    Balanced,
    Letters,
    Digits,
    Mnist,
}

#[derive(Debug, Clone, Copy)]
pub enum MnistKind {
    Mnist,
    FashionMnist,
    KMnist,
    Emnist(EmnistSplit),
}

/// Read uncompressed 28×28 IDX files. EMNIST matches torchvision's stored orientation
/// and numbering, including the letters split's class indices 1 through 26.
pub fn mnist(raw_dir: impl AsRef<Path>, kind: MnistKind, split: Split) -> Result<VisionDataset> {
    let stem = match split {
        Split::Train => "train",
        Split::Test => "t10k",
    };
    let (prefix, min, max) = match kind {
        MnistKind::Emnist(emnist) => {
            let (group, min, max) = match emnist {
                EmnistSplit::ByClass => ("byclass", 0, 61),
                EmnistSplit::ByMerge => ("bymerge", 0, 46),
                EmnistSplit::Balanced => ("balanced", 0, 46),
                EmnistSplit::Letters => ("letters", 1, 26),
                EmnistSplit::Digits => ("digits", 0, 9),
                EmnistSplit::Mnist => ("mnist", 0, 9),
            };
            let stem = match split {
                Split::Train => "train",
                Split::Test => "test",
            };
            (format!("emnist-{group}-{stem}"), min, max)
        }
        _ => (stem.to_owned(), 0, 9),
    };
    let dir = raw_dir.as_ref();
    let images = idx(
        &dir.join(format!("{prefix}-images-idx3-ubyte")),
        2051,
        &[28, 28],
        784,
    )?;
    let file = idx(
        &dir.join(format!("{prefix}-labels-idx1-ubyte")),
        2049,
        &[],
        1,
    )?;
    let part = Part::new(
        images,
        Targets::Byte {
            file,
            min,
            max,
            subtract: 0,
        },
    )?;
    VisionDataset::new(vec![part], [1, 28, 28], false)
}

#[derive(Clone, Copy, Debug)]
pub enum QmnistSplit {
    Train,
    Test,
    Test10k,
    Test50k,
    Nist,
}

/// Load the original QMNIST IDX files, preserving all eight signed fields in metadata mode.
pub fn qmnist(
    raw_dir: impl AsRef<Path>,
    split: QmnistSplit,
    target: QmnistTarget,
) -> Result<VisionDataset> {
    let dir = raw_dir.as_ref();
    let prefix = match split {
        QmnistSplit::Train => "qmnist-train",
        QmnistSplit::Nist => "xnist",
        _ => "qmnist-test",
    };
    let images = idx(
        &dir.join(format!("{prefix}-images-idx3-ubyte")),
        2051,
        &[28, 28],
        784,
    )?;
    let labels = idx(
        &dir.join(format!("{prefix}-labels-idx2-int")),
        0x0c02,
        &[8],
        32,
    )?;
    let mut part = Part::new(images, Targets::Qmnist(labels, target))?;
    if matches!(split, QmnistSplit::Test10k | QmnistSplit::Test50k) {
        if part.images.count != 60_000 {
            return Err(invalid(
                "QMNIST test10k and test50k require the 60,000-image test set",
            ));
        }
        part.rows = Rows::Contiguous(match split {
            QmnistSplit::Test10k => 0..10_000,
            _ => 10_000..60_000,
        });
    }
    VisionDataset::new(vec![part], [1, 28, 28], false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stl10Split {
    Train,
    Test,
    Unlabeled,
    TrainAndUnlabeled,
}

/// Read STL-10 binary files. Class indices are zero-based and unlabeled samples have target -1.
/// fold selects one of the ten published training folds.
pub fn stl10(
    raw_dir: impl AsRef<Path>,
    split: Stl10Split,
    fold: Option<usize>,
) -> Result<VisionDataset> {
    let dir = raw_dir.as_ref();
    if let Some(fold) = fold
        && (fold >= 10 || matches!(split, Stl10Split::Unlabeled | Stl10Split::Test))
    {
        return Err(invalid("fold must select a training fold from 0 to 9"));
    }
    let names: &[&str] = match split {
        Stl10Split::Train => &["train"],
        Stl10Split::Test => &["test"],
        Stl10Split::Unlabeled => &["unlabeled"],
        Stl10Split::TrainAndUnlabeled => &["train", "unlabeled"],
    };
    let mut parts = Vec::new();
    for &name in names {
        let images = Records::new(
            File::open(dir.join(format!("{name}_X.bin")))?,
            0,
            3 * 96 * 96,
        )?;
        let targets = if name == "unlabeled" {
            Targets::Unlabeled
        } else {
            let file = Records::new(File::open(dir.join(format!("{name}_y.bin")))?, 0, 1)?;
            Targets::Byte {
                file,
                min: 1,
                max: 10,
                subtract: 1,
            }
        };
        let mut part = Part::new(images, targets)?;
        if name == "train"
            && let Some(fold) = fold
        {
            let text = std::fs::read_to_string(dir.join("fold_indices.txt"))?;
            let line = text
                .lines()
                .nth(fold)
                .ok_or_else(|| invalid("missing STL-10 fold"))?;
            let indices: Vec<usize> = line
                .split_whitespace()
                .map(|s| s.parse::<usize>())
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| invalid("invalid fold index"))?;
            if indices.is_empty() || indices.iter().any(|&i| i >= part.images.count) {
                return Err(invalid("empty or out-of-range STL-10 fold"));
            }
            part.rows = Rows::Fold(indices);
        }
        parts.push(part);
    }
    VisionDataset::new(parts, [3, 96, 96], true)
}
