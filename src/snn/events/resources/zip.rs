use super::{Error, Path, Result};
use crate::snn::events::npz::archive::crc;
use crate::snn::exchange::hdf5::inflate;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

#[derive(Debug, Clone, Copy)]
pub struct ZipLimits {
    /// Limit on compressed and decoded bytes of a single member.
    pub member: u64,
    pub total: u64,
    pub entries: usize,
}
impl Default for ZipLimits {
    fn default() -> Self {
        Self {
            member: 512 << 20,
            total: 16 << 30,
            entries: 200_000,
        }
    }
}
fn bad() -> Error {
    Error::Format("invalid or unsupported event ZIP or extraction limit exceeded".into())
}
fn u16at(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(data[at..at + 2].try_into().unwrap())
}
fn u32at(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
}
fn u64at(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at + 8].try_into().unwrap())
}
fn block(f: &mut File, pos: u64, len: u64) -> Result<Vec<u8>> {
    let size = usize::try_from(len).map_err(|_| bad())?;
    f.seek(SeekFrom::Start(pos))?;
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(|_| bad())?;
    out.resize(size, 0);
    f.read_exact(&mut out)?;
    Ok(out)
}
fn zip64(mut extra: &[u8], sizes: &mut [u64]) -> Result<()> {
    if !sizes.contains(&u64::from(u32::MAX)) {
        return Ok(());
    }
    while extra.len() >= 4 {
        let (tag, len) = (u16at(extra, 0), usize::from(u16at(extra, 2)));
        let (mut field, rest) = extra[4..].split_at_checked(len).ok_or_else(bad)?;
        if tag == 1 {
            for value in sizes.iter_mut().filter(|n| **n == u64::from(u32::MAX)) {
                let (n, tail) = field.split_at_checked(8).ok_or_else(bad)?;
                *value = u64at(n, 0);
                field = tail;
            }
            return Ok(());
        }
        extra = rest;
    }
    Err(bad())
}
fn target(root: &Path, filename: &[u8]) -> Result<PathBuf> {
    let text = std::str::from_utf8(filename).map_err(|_| bad())?;
    let mut path = root.to_owned();
    for part in text.strip_suffix('/').unwrap_or(text).split('/') {
        let stem = part
            .split('.')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        if part.is_empty()
            || part.ends_with(['.', ' '])
            || part
                .chars()
                .any(|s| s.is_control() || ":<>?*\"|\\".contains(s))
            || matches!(
                stem.as_str(),
                "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
            )
            || ["COM", "LPT"].iter().any(|prefix| {
                stem.strip_prefix(prefix)
                    .is_some_and(|id| id.len() == 1 && id.as_bytes()[0].is_ascii_digit())
            })
        {
            return Err(bad());
        }
        path.push(part);
    }
    Ok(path)
}

fn directory(f: &mut File) -> Result<(usize, u64, u64)> {
    let size = f.metadata()?.len();
    let start = size.saturating_sub(65535 + 22);
    let tail = block(f, start, size - start)?;
    let off = tail
        .windows(22)
        .enumerate()
        .rev()
        .find(|(i, w)| {
            w.starts_with(b"PK\x05\x06") && *i + 22 + usize::from(u16at(w, 20)) == tail.len()
        })
        .map(|(i, _)| i)
        .ok_or_else(bad)?;
    let end = start + off as u64;
    let e = &tail[off..];
    if u32at(e, 4) != 0 || u16at(e, 8) != u16at(e, 10) {
        return Err(bad());
    }
    let n = u16at(e, 10);
    let dir_size = u32at(e, 12);
    let at = u32at(e, 16);
    let (n, at, dir_size, end) = if n == u16::MAX || dir_size == u32::MAX || at == u32::MAX {
        let locator = block(f, end.checked_sub(20).ok_or_else(bad)?, 20)?;
        let start = u64at(&locator, 8);
        if !locator.starts_with(b"PK\x06\x07")
            || u32at(&locator, 4) != 0
            || u32at(&locator, 16) != 1
        {
            return Err(bad());
        }
        let record = block(f, start, 56)?;
        if !record.starts_with(b"PK\x06\x06")
            || u64at(&record, 4) < 44
            || start
                .checked_add(32)
                .and_then(|v| v.checked_add(u64at(&record, 4)))
                != Some(end)
            || u64at(&record, 16) != 0
            || u64at(&record, 24) != u64at(&record, 32)
        {
            return Err(bad());
        }
        (
            u64at(&record, 32),
            u64at(&record, 48),
            u64at(&record, 40),
            start,
        )
    } else {
        (u64::from(n), u64::from(at), u64::from(dir_size), end)
    };
    if n == 0 || at.checked_add(dir_size) != Some(end) {
        return Err(bad());
    }
    Ok((usize::try_from(n).map_err(|_| bad())?, at, end))
}

fn unpack(file: &Path, root: &Path, budget: &mut ZipLimits) -> Result<usize> {
    let mut f = File::open(file)?;
    let (entries, start, end) = directory(&mut f)?;
    budget.entries = budget.entries.checked_sub(entries).ok_or_else(bad)?;
    let mut at = start;
    let mut files = 0;
    for _ in 0..entries {
        let info = block(&mut f, at, 46)?;
        let flags = u16at(&info, 8);
        let method = u16at(&info, 10);
        let checksum = u32at(&info, 16);
        let n = u64::from(u16at(&info, 28));
        let extra = u64::from(u16at(&info, 30));
        let kind = (u32at(&info, 38) >> 16) & 0xf000;
        if !info.starts_with(b"PK\x01\x02")
            || !matches!(method, 0 | 8)
            || flags & !0x80e != 0
            || u16at(&info, 34) != 0
            || n == 0
            || n > 4096
            || !matches!(kind, 0 | 0x4000 | 0x8000)
        {
            return Err(bad());
        }
        let entry = block(&mut f, at + 46, n + extra)?;
        let (filename, fields) = entry.split_at(n as usize);
        let dest = target(root, filename)?;
        at = at
            .checked_add(46 + n + extra + u64::from(u16at(&info, 32)))
            .filter(|&v| v <= end)
            .ok_or_else(bad)?;
        let mut values = [
            u64::from(u32at(&info, 24)),
            u64::from(u32at(&info, 20)),
            u64::from(u32at(&info, 42)),
        ];
        zip64(fields, &mut values)?;
        let [size, compressed, offset] = values;
        if offset >= start || compressed > budget.member || size > budget.member {
            return Err(bad());
        }
        budget.total = budget.total.checked_sub(size).ok_or_else(bad)?;
        let local = block(&mut f, offset, 30)?;
        if !local.starts_with(b"PK\x03\x04")
            || u16at(&local, 6) != flags
            || u16at(&local, 8) != method
            || u64::from(u16at(&local, 26)) != n
        {
            return Err(bad());
        }
        let extra = u64::from(u16at(&local, 28));
        let data = block(&mut f, offset + 30, n + extra)?;
        if &data[..n as usize] != filename {
            return Err(bad());
        }
        if flags & 8 == 0 {
            let mut local_sizes = [u64::from(u32at(&local, 22)), u64::from(u32at(&local, 18))];
            zip64(&data[n as usize..], &mut local_sizes)?;
            if local_sizes != [size, compressed] || u32at(&local, 14) != checksum {
                return Err(bad());
            }
        }
        let begin = offset.checked_add(30 + n + extra).ok_or_else(bad)?;
        if begin.checked_add(compressed).is_none_or(|v| v > start) {
            return Err(bad());
        }
        let raw = block(&mut f, begin, compressed)?;
        let bytes = match method {
            0 if compressed == size => raw,
            8 => {
                inflate::raw(&raw, usize::try_from(size).map_err(|_| bad())?).map_err(|_| bad())?
            }
            _ => return Err(bad()),
        };
        if crc(&bytes) != checksum {
            return Err(bad());
        }
        if filename.ends_with(b"/") {
            if size != 0 {
                return Err(bad());
            }
            fs::create_dir_all(&dest)?;
        } else {
            fs::create_dir_all(dest.parent().ok_or_else(bad)?)?;
            File::create_new(&dest)?.write_all(&bytes)?;
            files += 1;
        }
    }
    if at != end {
        return Err(bad());
    }
    Ok(files)
}

/// Extract a set of local, single-disk ZIP archives into one new directory.
/// Stored and DEFLATE members are checked individually. Limits apply across the whole set.
/// An interrupted or invalid extraction leaves the new directory incomplete.
pub fn extract_zips<P: AsRef<Path>>(
    archives: impl IntoIterator<Item = P>,
    root: impl AsRef<Path>,
    mut limits: ZipLimits,
) -> Result<usize> {
    let root = root.as_ref();
    fs::create_dir(root)?;
    let mut count = 0;
    for path in archives {
        count += unpack(path.as_ref(), root, &mut limits)?
    }
    if count == 0 {
        return Err(bad());
    }
    Ok(count)
}
