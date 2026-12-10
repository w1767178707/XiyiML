use super::{AudioDataset, TranscriptPair, Waveform, invalid, read_wav, stem, wav_paths};
use crate::{Result, Tensor};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct LibriTtsItem {
    pub speaker_id: u32,
    pub chapter_id: u32,
    pub utterance_id: String,
}

#[derive(Debug)]
pub struct LibriTtsDataset(AudioDataset<LibriTtsItem>);

impl LibriTtsDataset {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn metadata(&self, index: usize) -> Result<(&Path, &LibriTtsItem)> {
        self.0.metadata(index)
    }

    pub fn get(&self, index: usize) -> Result<(Waveform, &LibriTtsItem, TranscriptPair)> {
        let (path, item) = self.metadata(index)?;
        let read_line = |ext| -> Result<String> {
            use std::io::{BufRead, BufReader};
            let mut text = String::new();
            BufReader::new(fs::File::open(path.with_extension(ext))?).read_line(&mut text)?;
            if text.ends_with("\r\n") {
                text.truncate(text.len() - 2);
                text.push('\n');
            }
            Ok(text)
        };
        let transcript = TranscriptPair {
            transcript: read_line("original.txt")?,
            normalized_transcript: read_line("normalized.txt")?,
        };
        Ok((read_wav(path)?, item, transcript))
    }
}

/// Open a LibriTTS split directory, e.g. `LibriTTS/dev-clean`.
pub fn libri_tts(root: impl AsRef<Path>) -> Result<LibriTtsDataset> {
    let mut entries = Vec::new();
    for speaker in fs::read_dir(root)? {
        let speaker = speaker?;
        if !speaker.metadata()?.is_dir() {
            continue;
        }
        for chapter in fs::read_dir(speaker.path())? {
            let chapter = chapter?;
            if !chapter.metadata()?.is_dir() {
                continue;
            }
            for path in wav_paths(&chapter.path())? {
                let name = stem(&path)?;
                let mut parts = name.split('_');
                let (Some(s), Some(c), Some(segment), Some(utterance), None) = (
                    parts.next(),
                    parts.next(),
                    parts.next(),
                    parts.next(),
                    parts.next(),
                ) else {
                    return Err(invalid("invalid LibriTTS utterance ID"));
                };
                if speaker.file_name() != s
                    || chapter.file_name() != c
                    || segment.is_empty()
                    || utterance.is_empty()
                {
                    return Err(invalid(
                        "LibriTTS utterance ID disagrees with speaker/chapter layout",
                    ));
                }
                let item = LibriTtsItem {
                    speaker_id: s
                        .parse()
                        .map_err(|_| invalid("invalid LibriTTS speaker ID"))?,
                    chapter_id: c
                        .parse()
                        .map_err(|_| invalid("invalid LibriTTS chapter ID"))?,
                    utterance_id: name.to_owned(),
                };
                entries.push((path, item));
            }
        }
    }
    entries.sort_unstable_by(|a, b| a.1.utterance_id.cmp(&b.1.utterance_id));
    Ok(LibriTtsDataset(AudioDataset {
        entries,
        expected_rate: None,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixTask {
    SeparateClean,
    SeparateNoisy,
    EnhanceSingle,
    EnhanceBoth,
}

#[derive(Debug)]
pub struct LibriMixDataset(AudioDataset<Vec<PathBuf>>);

impl LibriMixDataset {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn metadata(&self, index: usize) -> Result<(&Path, &[PathBuf])> {
        let (path, sources) = self.0.metadata(index)?;
        Ok((path, sources))
    }
    pub fn get(&self, index: usize) -> Result<(Waveform, Vec<Tensor>)> {
        let (mix, paths) = self.0.get(index)?;
        let mut sources = Vec::with_capacity(paths.len());
        for path in paths {
            let src = read_wav(path)?;
            if src.sample_rate != mix.sample_rate || src.samples.shape() != mix.samples.shape() {
                return Err(invalid(format!(
                    "{} does not match mixture rate or dimensions",
                    path.display()
                )));
            }
            sources.push(src.samples);
        }
        Ok((mix, sources))
    }
}

/// Open a generated LibriMix split such as `Libri2Mix/wav8k/min/test`.
pub fn libri_mix(
    root: impl AsRef<Path>,
    speakers: usize,
    sample_rate: u32,
    task: MixTask,
) -> Result<LibriMixDataset> {
    if !matches!(speakers, 2 | 3) || !matches!(sample_rate, 8000 | 16000) {
        return Err(invalid(
            "LibriMix expects 2 or 3 speakers and 8000 Hz or 16000 Hz audio",
        ));
    }
    let root = root.as_ref();
    let mixed = match task {
        MixTask::SeparateClean => "mix_clean",
        MixTask::EnhanceSingle => "mix_single",
        _ => "mix_both",
    };
    let source_dirs = if task == MixTask::EnhanceBoth {
        vec![root.join("mix_clean")]
    } else {
        (1..=speakers).map(|i| root.join(format!("s{i}"))).collect()
    };
    let mut entries = Vec::new();
    for path in wav_paths(&root.join(mixed))? {
        let file = path.file_name().expect("directory entry has a filename");
        let sources = source_dirs.iter().map(|dir| dir.join(file)).collect();
        entries.push((path, sources));
    }
    Ok(LibriMixDataset(AudioDataset {
        entries,
        expected_rate: Some(sample_rate),
    }))
}
