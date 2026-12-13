//! Green for negative events, blue for positive events, intensity clipped to [0, 1].
use super::{
    Path, Result, Tensor,
    dataset::child_name,
    invalid,
    npz::archive::{crc, deflate},
};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Write,
    path::PathBuf,
};

fn dims(x: &Tensor) -> Result<(usize, usize)> {
    let [t, 2, h, w] = x.shape()[..] else {
        return Err(invalid());
    };
    if t == 0
        || h == 0
        || w == 0
        || h > 65535
        || w > 65535
        || h.checked_mul(w).is_none_or(|n| n > 16_777_216)
    {
        return Err(invalid());
    }
    Ok((w, h))
}

/// Deliver RGB8 frames in order. The caller controls playback timing.
pub fn play_frames(
    x: &Tensor,
    mut display: impl FnMut(usize, usize, usize, &[u8]) -> Result<()>,
) -> Result<()> {
    let (w, h) = dims(x)?;
    let n = w * h;
    let mut rgb = vec![0; n * 3];
    let scalar = |v: f64| -> Result<u8> {
        if !v.is_finite() || v < 0. {
            return Err(invalid());
        }
        Ok((v.min(1.) * 255.).round() as u8)
    };
    for t in 0..x.shape()[0] {
        let frame = x.select(0, t as isize)?.data();
        for (i, pixel) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            pixel[1] = scalar(frame[i])?;
            pixel[2] = scalar(frame[n + i])?;
        }
        display(t, w, h, &rgb)?
    }
    Ok(())
}
fn chunk(png: &mut Vec<u8>, tag: &[u8; 4], bytes: &[u8]) {
    png.extend((bytes.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(tag);
    png.extend(bytes);
    png.extend(crc(&png[start..]).to_be_bytes());
}
fn png(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut image = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = (w as u32).to_be_bytes().to_vec();
    header.extend((h as u32).to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut image, b"IHDR", &header);
    let mut scanlines = Vec::with_capacity(rgb.len() + h);
    for row in rgb.chunks_exact(3 * w) {
        scanlines.push(0);
        scanlines.extend(row);
    }
    let mut data = vec![0x78, 0x01];
    data.extend(deflate(&scanlines));
    let (mut a, mut b) = (1u32, 0u32);
    for x in scanlines {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    data.extend(((b << 16) | a).to_be_bytes());
    chunk(&mut image, b"IDAT", &data);
    chunk(&mut image, b"IEND", &[]);
    image
}

/// Save one sensor-resolution PNG per frame, named prefix_0.png, prefix_1.png and so on.
pub fn save_as_pic(x: &Tensor, dir: impl AsRef<Path>, prefix: &str) -> Result<Vec<PathBuf>> {
    let dir = dir.as_ref();
    child_name(prefix)?;
    let mut paths = Vec::new();
    play_frames(x, |t, w, h, rgb| {
        if t == 0 {
            fs::create_dir_all(dir)?
        }
        let path = dir.join(format!("{prefix}_{t}.png"));
        File::create_new(&path)?.write_all(&png(w, h, rgb))?;
        paths.push(path);
        Ok(())
    })?;
    Ok(paths)
}

fn palette(rgb: &[u8]) -> ([u8; 768], Vec<u8>) {
    let mut table = [0; 768];
    let mut codes = HashMap::new();
    let mut indices = Vec::with_capacity(rgb.len() / 3);
    let pixels = rgb.as_chunks::<3>().0;
    for pixel in pixels {
        let n = codes.len();
        let code = *codes.entry(*pixel).or_insert(n);
        if code == 256 {
            for (i, entry) in table.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *entry = [0, (i as u8 >> 4) * 17, (i as u8 & 15) * 17]
            }
            indices.clear();
            indices.extend(pixels.iter().map(|p| (p[1] & 240) | (p[2] >> 4)));
            break;
        }
        table[3 * code..3 * code + 3].copy_from_slice(pixel);
        indices.push(code as u8);
    }
    (table, indices)
}

fn lzw(input: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let (mut pending, mut bits) = (0u32, 0u32);
    let mut emit = |code: u16, size: u32| {
        pending |= u32::from(code) << bits;
        bits += size;
        while bits >= 8 {
            bytes.push(pending as u8);
            pending >>= 8;
            bits -= 8
        }
    };
    let mut table = HashMap::<(u16, u8), u16>::new();
    let (mut next, mut width) = (258u16, 9);
    let mut prefix = u16::from(input[0]);
    emit(256, width);
    for &value in &input[1..] {
        if let Some(&code) = table.get(&(prefix, value)) {
            prefix = code;
            continue;
        }
        emit(prefix, width);
        if next < 4096 {
            // The decoder adds each dictionary entry one symbol later.
            if next == 1 << width {
                width += 1
            }
            table.insert((prefix, value), next);
            next += 1;
        } else {
            emit(256, width);
            table.clear();
            next = 258;
            width = 9;
        }
        prefix = u16::from(value);
    }
    emit(prefix, width);
    if width < 12 && next == 1 << width {
        width += 1
    }
    emit(257, width);
    if bits > 0 {
        bytes.push(pending as u8);
    }
    bytes
}

/// Save an indefinitely looping GIF with centisecond timing. Frames using more than
/// 256 colors are quantized to 16 intensities per polarity.
pub fn save_gif(x: &Tensor, path: impl AsRef<Path>, delay_cs: u16) -> Result<()> {
    let (w, h) = dims(x)?;
    if delay_cs == 0 {
        return Err(invalid());
    }
    let mut out = std::io::BufWriter::new(File::create_new(path)?);
    let dims = [(w as u16).to_le_bytes(), (h as u16).to_le_bytes()].concat();
    out.write_all(b"GIF89a")?;
    out.write_all(&dims)?;
    out.write_all(&[0x70, 0, 0])?;
    out.write_all(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")?;
    play_frames(x, |_, _, _, rgb| {
        out.write_all(&[0x21, 0xf9, 4, 4])?;
        out.write_all(&delay_cs.to_le_bytes())?;
        out.write_all(&[0, 0, 0x2c, 0, 0, 0, 0])?;
        out.write_all(&dims)?;
        out.write_all(&[0x87])?;
        let (table, indices) = palette(rgb);
        out.write_all(&table)?;
        out.write_all(&[8])?;
        for block in lzw(&indices).chunks(255) {
            out.write_all(&[block.len() as u8])?;
            out.write_all(block)?;
        }
        out.write_all(&[0])?;
        Ok(())
    })?;
    out.write_all(&[0x3b])?;
    out.flush()?;
    Ok(())
}
