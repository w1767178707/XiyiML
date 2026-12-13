use super::{dataset::files, *};
use crate::random::Rng;
use std::{
    fs::{self, File},
    io::{self, Write},
    path::PathBuf,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubsetMode {
    Copy,
    HardLink,
    #[cfg(any(unix, windows))]
    SymbolicLink,
}

fn target(root: &Path, output: &Path) -> Result<PathBuf> {
    let parent = output.parent().ok_or_else(invalid)?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let path = parent
        .canonicalize()?
        .join(output.file_name().ok_or_else(invalid)?);
    if path.starts_with(root) || !root.is_dir() {
        return Err(invalid());
    }
    fs::create_dir(&path)?;
    Ok(path)
}

fn walk(
    source: &Path,
    output: &Path,
    mut process: impl FnMut(&Path, &Path) -> Result<usize>,
) -> Result<usize> {
    let source = source.canonicalize()?;
    let dest = target(&source, output)?;
    let mut dirs = vec![(source, dest)];
    let mut n = 0;
    while let Some((src, dst)) = dirs.pop() {
        n += process(&src, &dst)?;
        for dir in files(&src, true)?.into_iter().rev() {
            let out = dst.join(dir.file_name().ok_or_else(invalid)?);
            fs::create_dir(&out)?;
            dirs.push((dir, out));
        }
    }
    Ok(n)
}

/// Replicate the visible directory hierarchy in a new location. Directory links are skipped.
pub fn create_same_directory_structure(
    source: impl AsRef<Path>,
    output: impl AsRef<Path>,
) -> Result<()> {
    walk(source.as_ref(), output.as_ref(), |_, _| Ok(0)).map(|_| ())
}

/// Select floor(ratio * count) files in each directory, optionally shuffling with a seed.
pub fn create_sub_dataset(
    source: impl AsRef<Path>,
    output: impl AsRef<Path>,
    ratio: f64,
    mode: SubsetMode,
    seed: Option<u64>,
) -> Result<usize> {
    if !(0.0..=1.0).contains(&ratio) {
        return Err(invalid());
    }
    let mut rng = seed.map(Rng::new);
    walk(source.as_ref(), output.as_ref(), |src, dst| {
        let mut samples = files(src, false)?;
        let n = (ratio * samples.len() as f64) as usize;
        if let Some(rng) = &mut rng {
            rng.shuffle(&mut samples)
        }
        for file in samples.into_iter().take(n) {
            let path = dst.join(file.file_name().ok_or_else(invalid)?);
            match mode {
                SubsetMode::Copy => {
                    io::copy(&mut File::open(&file)?, &mut File::create_new(path)?)?;
                }
                SubsetMode::HardLink => fs::hard_link(&file, path)?,
                #[cfg(windows)]
                SubsetMode::SymbolicLink => std::os::windows::fs::symlink_file(&file, path)?,
                #[cfg(unix)]
                SubsetMode::SymbolicLink => std::os::unix::fs::symlink(&file, path)?,
            }
        }
        Ok(n)
    })
}

/// Write one frame archive to an existing output directory, suffixing duration bins with their count.
pub fn integrate_events_file(
    input: impl AsRef<Path>,
    format: EventFormat,
    output: impl AsRef<Path>,
    binning: Binning,
    dtype: DType,
    compressed: bool,
) -> Result<(PathBuf, usize)> {
    let input = input.as_ref();
    let x = EventStream::load(input, format)?.frames(binning, dtype)?;
    let count = x.shape()[0];
    let mut name = input.file_stem().ok_or_else(invalid)?.to_owned();
    if matches!(
        binning,
        Binning::Duration(_) | Binning::SpikingJellyDuration(_)
    ) {
        name.push(format!("_{count}"))
    }
    name.push(".npz");
    let path = output.as_ref().join(name);
    let encoded = encode_npz_frames(&x, compressed)?;
    File::create_new(&path)?.write_all(&encoded)?;
    Ok((path, count))
}
