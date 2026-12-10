use crate::{Error, Result, Tensor};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

fn invalid(s: &str) -> Error {
    Error::InvalidArgument(format!("invalid PhotoTour dataset: {s}"))
}

#[derive(Debug)]
struct Sheet {
    path: PathBuf,
    start: usize,
    width: usize,
    height: usize,
    offset: u64,
    top_down: bool,
}

#[derive(Debug)]
pub struct PhotoTour {
    sheets: Vec<Sheet>,
    labels: Vec<u64>,
    matches: Vec<(usize, usize, bool)>,
}

impl PhotoTour {
    pub fn labels(&self) -> &[u64] {
        &self.labels
    }
    pub fn matches(&self) -> &[(usize, usize, bool)] {
        &self.matches
    }
    /// Read one 64×64 F32 patch, preserving the source order within each BMP sheet.
    pub fn patch(&self, index: usize) -> Result<Tensor> {
        if index >= self.labels.len() {
            return Err(invalid("patch index out of range"));
        }
        let sheet = &self.sheets[self.sheets.partition_point(|s| s.start <= index) - 1];
        let within = index - sheet.start;
        let x = (within % (sheet.width / 64)) * 64;
        let y = (within / (sheet.width / 64)) * 64;
        let mut file = File::open(&sheet.path)?;
        let mut pixels = Vec::with_capacity(4096);
        let mut row = [0u8; 64];
        for iy in y..y + 64 {
            let sy = if sheet.top_down {
                iy
            } else {
                sheet.height - 1 - iy
            };
            file.seek(SeekFrom::Start(
                sheet.offset + (sy * sheet.width + x) as u64,
            ))?;
            file.read_exact(&mut row)?;
            pixels.extend(row.iter().map(|&p| f32::from(p) / 255.0));
        }
        Tensor::from_f32_values(pixels, vec![1, 64, 64])
    }
    pub fn pair(&self, index: usize) -> Result<(Tensor, Tensor, bool)> {
        let &(a, b, same) = self
            .matches
            .get(index)
            .ok_or_else(|| invalid("match index out of range"))?;
        Ok((self.patch(a)?, self.patch(b)?, same))
    }
}

/// Open one extracted Liberty, Notre Dame, Yosemite or Harris variant directory.
pub fn photo_tour(root: impl AsRef<Path>) -> Result<PhotoTour> {
    let root = root.as_ref();
    let mut paths = Vec::new();
    for e in fs::read_dir(root)? {
        let e = e?;
        if e.path().extension().is_some_and(|s| s == "bmp") {
            paths.push(e.path());
        }
    }
    paths.sort();
    let mut sheets = Vec::new();
    let mut capacity = 0usize;
    for path in paths {
        let mut file = File::open(&path)?;
        let mut h = [0u8; 54];
        file.read_exact(&mut h)?;
        let dword = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        let width = dword(18) as i32;
        let signed_height = dword(22) as i32;
        let height = signed_height.unsigned_abs() as usize;
        let offset = u64::from(dword(10));
        if &h[..2] != b"BM"
            || dword(14) < 40
            || h[26..30] != [1, 0, 8, 0]
            || dword(30) != 0
            || offset < 14 + u64::from(dword(14))
            || width <= 0
            || width % 64 != 0
            || height == 0
            || !height.is_multiple_of(64)
        {
            return Err(invalid("expected an uncompressed 8-bit tiled BMP"));
        }
        let width = width as usize;
        let size = width
            .checked_mul(height)
            .ok_or_else(|| invalid("BMP dimensions overflow"))?;
        if file.metadata()?.len() < offset + size as u64 {
            return Err(invalid("truncated BMP"));
        }
        sheets.push(Sheet {
            path,
            width,
            height,
            offset,
            start: capacity,
            top_down: signed_height < 0,
        });
        capacity = capacity
            .checked_add(size / 4096)
            .ok_or_else(|| invalid("too many patches"))?;
    }
    let mut labels = Vec::new();
    for line in BufReader::new(File::open(root.join("info.txt"))?).lines() {
        let line = line?;
        labels.push(
            line.split_ascii_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| invalid("missing point ID"))?,
        );
    }
    if labels.is_empty() || labels.len() > capacity {
        return Err(invalid("info.txt does not match BMP capacity"));
    }
    let mut matches = Vec::new();
    for line in BufReader::new(File::open(root.join("m50_100000_100000_0.txt"))?).lines() {
        let line = line?;
        let cols: Vec<_> = line.split_ascii_whitespace().collect();
        if cols.len() < 5 {
            return Err(invalid("truncated match row"));
        }
        let ix = |s: &str| {
            s.parse::<usize>()
                .ok()
                .filter(|&n| n < labels.len())
                .ok_or_else(|| invalid("invalid match index"))
        };
        matches.push((ix(cols[0])?, ix(cols[3])?, cols[1] == cols[4]));
    }
    Ok(PhotoTour {
        sheets,
        labels,
        matches,
    })
}
