use crate::{Error, Result, Tensor};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ChairsSplit {
    Training,
    Validation,
}
#[derive(Debug)]
pub struct FlowPair {
    pub first: Tensor,
    pub second: Tensor,
    pub flow: Tensor,
}
#[derive(Debug)]
pub struct FlyingChairs {
    files: Vec<[PathBuf; 3]>,
}
fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("invalid FlyingChairs data: {reason}"))
}

impl FlyingChairs {
    pub fn len(&self) -> usize {
        self.files.len()
    }
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
    /// Images are normalized RGB CHW. Flow is `[2,H,W]` in original pixel units.
    pub fn get(&self, index: usize) -> Result<FlowPair> {
        let [a, b, f] = self
            .files
            .get(index)
            .ok_or_else(|| invalid("index out of range"))?;
        let first = ppm(a)?;
        let second = ppm(b)?;
        let flow = flo(f)?;
        if first.shape() != second.shape() || first.shape()[1..] != flow.shape()[1..] {
            return Err(invalid("image and flow dimensions disagree"));
        }
        Ok(FlowPair {
            first,
            second,
            flow,
        })
    }
}

pub fn flying_chairs(root: impl AsRef<Path>, split: ChairsSplit) -> Result<FlyingChairs> {
    let root = root.as_ref();
    let directory = root.join("data");
    let mut flows = Vec::new();
    for entry in fs::read_dir(&directory)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file()
            && path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.ends_with("_flow.flo"))
        {
            flows.push(path);
        }
    }
    flows.sort();
    let manifest = fs::read_to_string(root.join("FlyingChairs_train_val.txt"))?;
    let mut selections = manifest.split_ascii_whitespace();
    let mut files = Vec::new();
    for f in flows {
        let selected = match selections.next() {
            Some("1") => ChairsSplit::Training,
            Some("2") => ChairsSplit::Validation,
            _ => return Err(invalid("missing or invalid split flag")),
        };
        if selected == split {
            let prefix = f
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_suffix("_flow.flo"))
                .ok_or_else(|| invalid("invalid flow name"))?;
            files.push([
                directory.join(format!("{prefix}_img1.ppm")),
                directory.join(format!("{prefix}_img2.ppm")),
                f,
            ]);
        }
    }
    if selections.next().is_some() {
        return Err(invalid("split file has more rows than flows"));
    }
    Ok(FlyingChairs { files })
}

fn ppm_token<'a>(data: &mut &'a [u8]) -> Result<&'a [u8]> {
    loop {
        *data = data.trim_ascii_start();
        if data.first() != Some(&b'#') {
            break;
        }
        let end = data
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| invalid("truncated PPM comment"))?;
        *data = &data[end + 1..];
    }
    let end = data
        .iter()
        .position(|b| b.is_ascii_whitespace())
        .ok_or_else(|| invalid("truncated PPM header"))?;
    let token = &data[..end];
    let skip = if data[end..].starts_with(b"\r\n") {
        2
    } else {
        1
    };
    *data = &data[end + skip..];
    Ok(token)
}
fn ppm(path: &Path) -> Result<Tensor> {
    let storage = fs::read(path)?;
    let mut data = storage.as_slice();
    if ppm_token(&mut data)? != b"P6" {
        return Err(invalid("expected binary RGB PPM"));
    }
    let dimension = |bytes: &[u8]| {
        std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid image dimension"))
    };
    let width = dimension(ppm_token(&mut data)?)?;
    let height = dimension(ppm_token(&mut data)?)?;
    if ppm_token(&mut data)? != b"255"
        || height.checked_mul(width).and_then(|n| n.checked_mul(3)) != Some(data.len())
    {
        return Err(invalid("invalid PPM payload"));
    }
    let mut pixels = Vec::with_capacity(data.len());
    for c in 0..3 {
        pixels.extend(
            data.as_chunks::<3>()
                .0
                .iter()
                .map(|rgb| f32::from(rgb[c]) / 255.0),
        );
    }
    Tensor::from_f32_values(pixels, vec![3, height, width])
}
fn flo(path: &Path) -> Result<Tensor> {
    let bytes = fs::read(path)?;
    if bytes.len() < 12 || &bytes[..4] != b"PIEH" {
        return Err(invalid("expected Middlebury .flo"));
    }
    let width = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let height = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let data = &bytes[12..];
    if width == 0
        || height == 0
        || height.checked_mul(width).and_then(|n| n.checked_mul(8)) != Some(data.len())
    {
        return Err(invalid("invalid flow dimensions"));
    }
    let mut values = Vec::with_capacity(data.len() / 4);
    for offset in [0, 4] {
        values.extend(
            data.as_chunks::<8>()
                .0
                .iter()
                .map(|xy| f32::from_le_bytes(xy[offset..offset + 4].try_into().unwrap())),
        );
    }
    Tensor::from_f32_values(values, vec![2, height, width])
}
