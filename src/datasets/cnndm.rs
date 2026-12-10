//! CNN/Daily Mail articles and highlights from extracted story files and a split URL list.
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, ErrorKind};
use std::path::Path;

#[derive(Debug, PartialEq, Eq)]
pub struct Story {
    pub article: String,
    pub highlights: String,
}

// Upstream names each story with the SHA-1 of its URL.
fn filename(url: &[u8]) -> String {
    let mut state = [
        0x67452301_u32,
        0xefcdab89,
        0x98badcfe,
        0x10325476,
        0xc3d2e1f0,
    ];
    let mut padded = url.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&(url.len() as u64).wrapping_mul(8).to_be_bytes());
    for block in padded.as_chunks::<64>().0 {
        let mut words = [0u32; 80];
        for (i, bytes) in block.as_chunks::<4>().0.iter().enumerate() {
            words[i] = u32::from_be_bytes(*bytes);
        }
        for i in 16..80 {
            words[i] = (words[i - 3] ^ words[i - 8] ^ words[i - 14] ^ words[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (i, word) in words.into_iter().enumerate() {
            let (f, k) = match i {
                0..20 => ((b & c) | ((!b) & d), 0x5a827999),
                20..40 => (b ^ c ^ d, 0x6ed9eba1),
                40..60 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            (a, b, c, d, e) = (next, a, b.rotate_left(30), c, d);
        }
        for (s, value) in state.iter_mut().zip([a, b, c, d, e]) {
            *s = s.wrapping_add(value);
        }
    }
    let [a, b, c, d, e] = state;
    format!("{a:08x}{b:08x}{c:08x}{d:08x}{e:08x}.story")
}

pub fn read_story(path: impl AsRef<Path>) -> io::Result<Story> {
    let mut story = Story {
        article: String::new(),
        highlights: String::new(),
    };
    let mut highlight = false;
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("@highlight") {
            highlight = true;
            continue;
        }
        let part = if highlight {
            &mut story.highlights
        } else {
            &mut story.article
        };
        if !part.is_empty() {
            part.push(' ');
        }
        part.push_str(line);
        if !line.contains("@highlight")
            && !line.ends_with(['.', '!', '?', '\'', '`', '"', '’', '”', ')'])
        {
            part.push_str(" .");
        }
    }
    Ok(story)
}

/// Iterate a publisher's stories in split-list order. URLs absent from the
/// extracted archive are skipped, as in TorchText's intersection with the archive.
/// To read a combined split, chain the CNN iterator followed by the Daily Mail iterator.
pub fn open(
    directory: impl AsRef<Path>,
    urls: impl AsRef<Path>,
) -> io::Result<impl Iterator<Item = io::Result<Story>>> {
    let directory = directory.as_ref().to_owned();
    if !fs::metadata(&directory)?.is_dir() {
        return Err(io::Error::new(
            ErrorKind::NotADirectory,
            "expected the directory containing .story files",
        ));
    }
    let urls = BufReader::new(File::open(urls)?).lines();
    Ok(urls.filter_map(move |line| {
        let url = match line {
            Ok(url) if url.is_empty() => return None,
            Ok(url) => url,
            Err(err) => return Some(Err(err)),
        };
        let result = read_story(directory.join(filename(url.as_bytes())));
        match result {
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            other => Some(other),
        }
    }))
}
