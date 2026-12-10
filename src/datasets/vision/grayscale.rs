use crate::datasets::{ImageDataset, Split, from_parts, text::Delimited};
use crate::{DType, Error, Result, Tensor};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Read an extracted LIBSVM USPS training or test file into a 16×16 image dataset.
pub fn usps(path: impl AsRef<Path>) -> Result<ImageDataset> {
    let mut pixels = Vec::new();
    let mut labels = Vec::new();
    for (index, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let invalid = || Error::InvalidArgument(format!("invalid USPS record {}", index + 1));
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        let label = fields
            .next()
            .and_then(|s| s.parse::<u8>().ok())
            .filter(|label| (1..=10).contains(label))
            .ok_or_else(invalid)?;
        for i in 1..=256 {
            let (key, value) = fields
                .next()
                .and_then(|s| s.split_once(':'))
                .ok_or_else(invalid)?;
            let value = value.parse::<f32>().map_err(|_| invalid())?;
            if key.parse::<usize>().ok() != Some(i) || !(-1.0..=1.0).contains(&value) {
                return Err(invalid());
            }
            pixels.push(((value + 1.0) * 0.5 * 255.0) as u8);
        }
        if fields.next().is_some() {
            return Err(invalid());
        }
        labels.push(label - 1);
    }
    if labels.is_empty() {
        return Err(Error::InvalidArgument("empty USPS dataset".into()));
    }
    from_parts(16, 16, pixels.into(), labels.into())
}

#[derive(Debug)]
pub struct FerRecord {
    /// Normalized grayscale F32 tensor in CHW order.
    pub image: Tensor,
    pub emotion: Option<u8>,
}

/// Stream FER2013's combined CSV, or supply the corresponding separate train/test CSV.
pub fn fer2013(
    path: impl AsRef<Path>,
    split: Split,
) -> Result<impl Iterator<Item = Result<FerRecord>>> {
    let mut rows = Delimited::new(BufReader::new(File::open(path)?), b',');
    let header = rows
        .next()
        .transpose()?
        .ok_or_else(|| Error::InvalidArgument("empty FER2013 file".into()))?;
    let column = |name| {
        header
            .iter()
            .position(|s| s.trim().trim_start_matches('\u{feff}') == name)
    };
    let pixels = column("pixels")
        .ok_or_else(|| Error::InvalidArgument("missing FER2013 pixels column".into()))?;
    let usage = column("Usage");
    let label = column("emotion");
    if split == Split::Train && label.is_none() {
        return Err(Error::InvalidArgument(
            "FER2013 training split requires an emotion column".into(),
        ));
    }
    Ok(rows.enumerate().filter_map(move |(index, row)| {
        let read = || -> Result<Option<FerRecord>> {
            let fields = row?;
            let invalid =
                || Error::InvalidArgument(format!("invalid FER2013 record {}", index + 1));
            if fields.len() != header.len() {
                return Err(invalid());
            }
            if let Some(i) = usage {
                let part = match fields[i].trim() {
                    "Training" => Split::Train,
                    "PrivateTest" | "PublicTest" => Split::Test,
                    _ => return Err(invalid()),
                };
                if part != split {
                    return Ok(None);
                }
            }
            let emotion = label
                .map(|i| {
                    fields[i]
                        .trim()
                        .parse::<u8>()
                        .ok()
                        .filter(|&x| x < 7)
                        .ok_or_else(invalid)
                })
                .transpose()?;
            let mut values = Vec::with_capacity(48 * 48);
            for value in fields[pixels].split_ascii_whitespace() {
                if values.len() == 48 * 48 {
                    return Err(invalid());
                }
                values.push(f64::from(value.parse::<u8>().map_err(|_| invalid())?) / 255.0);
            }
            if values.len() != 48 * 48 {
                return Err(invalid());
            }
            Ok(Some(FerRecord {
                image: Tensor::new_with_dtype(values, [1, 48, 48], DType::F32)?,
                emotion,
            }))
        };
        read().transpose()
    }))
}
