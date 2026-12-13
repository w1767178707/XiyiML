//! Lazy access to extracted speech corpora. Directory arguments point inside the archive.
use crate::{Error, Result};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

mod corpora;
mod libri;
mod speech;
pub use corpora::{
    CmuDictionary, DrRecording, DrVctk, FluentCommand, Musdb, MusdbSplit, QuesstItem, QuesstSet,
    cmudict, dr_vctk, fluent_speech_commands, musdb_hq, quesst14,
};
pub use corpora::{DialogKind, Emotion, iemocap};
pub use speech::SpeechCommands;
mod vox;
mod wav;
pub use libri::{LibriMixDataset, LibriTtsDataset, LibriTtsItem, MixTask, libri_mix, libri_tts};
pub use vox::{
    VoxPair, VoxRecording, VoxVerification, voxceleb1_identification, voxceleb1_verification,
};
pub use wav::{Waveform, read_wav};

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}

#[derive(Debug)]
pub struct AudioDataset<M> {
    entries: Vec<(PathBuf, M)>,
    expected_rate: Option<u32>,
}

impl<M> AudioDataset<M> {
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Access a file path and its labels without decoding audio.
    pub fn metadata(&self, index: usize) -> Result<(&Path, &M)> {
        let (path, labels) = self
            .entries
            .get(index)
            .ok_or_else(|| invalid(format!("audio index {index} out of range")))?;
        Ok((path, labels))
    }

    pub fn get(&self, index: usize) -> Result<(Waveform, &M)> {
        let (path, labels) = self.metadata(index)?;
        let wave = read_wav(path)?;
        if let Some(rate) = self.expected_rate
            && wave.sample_rate != rate
        {
            return Err(invalid(format!(
                "{}: expected {rate} Hz, found {} Hz",
                path.display(),
                wave.sample_rate
            )));
        }
        Ok((wave, labels))
    }
}

fn wav_paths(root: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "wav") && entry.metadata()?.is_file() {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn stem(path: &Path) -> Result<&str> {
    path.file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| invalid("invalid audio filename"))
}

/// Open the extracted `waves_yesno` directory. Labels follow the eight words in each clip.
pub fn yesno(root: impl AsRef<Path>) -> Result<AudioDataset<[u8; 8]>> {
    let mut entries = Vec::new();
    for path in wav_paths(root.as_ref())? {
        let mut values = stem(&path)?.split('_');
        let mut labels = [0; 8];
        for label in &mut labels {
            *label = match values.next() {
                Some("0") => 0,
                Some("1") => 1,
                _ => {
                    return Err(invalid(format!(
                        "invalid YESNO labels in {}",
                        path.display()
                    )));
                }
            };
        }
        if values.next().is_some() {
            return Err(invalid("expected eight YESNO labels"));
        }
        entries.push((path, labels));
    }
    Ok(AudioDataset {
        entries,
        expected_rate: None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechSplit {
    All,
    Training,
    Validation,
    Testing,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SpeechCommand {
    pub label: String,
    pub speaker_id: String,
    pub utterance_number: u32,
}

fn single_component(s: &str) -> bool {
    !s.is_empty() && s != "." && s != ".." && !s.contains(['/', '\\', ':', '\0'])
}

fn split_list(root: &Path, file: &str) -> Result<Vec<PathBuf>> {
    fs::read_to_string(root.join(file))?
        .lines()
        .map(|line| {
            let (label, file) = line
                .trim()
                .split_once('/')
                .ok_or_else(|| invalid("invalid SpeechCommands split path"))?;
            if !single_component(label) || !single_component(file) || !file.ends_with(".wav") {
                return Err(invalid(
                    "expected a label and a WAV filename in the split list",
                ));
            }
            Ok(root.join(label).join(file))
        })
        .collect()
}

/// Open `speech_commands_v0.02` (or v0.01). Validation and testing preserve manifest order.
pub fn speech_commands(
    root: impl AsRef<Path>,
    split: SpeechSplit,
) -> Result<AudioDataset<SpeechCommand>> {
    let root = root.as_ref();
    let paths = match split {
        SpeechSplit::Validation => split_list(root, "validation_list.txt")?,
        SpeechSplit::Testing => split_list(root, "testing_list.txt")?,
        SpeechSplit::All | SpeechSplit::Training => {
            let mut excluded = HashSet::new();
            if split == SpeechSplit::Training {
                excluded.extend(split_list(root, "validation_list.txt")?);
                excluded.extend(split_list(root, "testing_list.txt")?);
            }
            let mut paths = Vec::new();
            for entry in fs::read_dir(root)? {
                let entry = entry?;
                if entry.file_name() == "_background_noise_" || !entry.metadata()?.is_dir() {
                    continue;
                }
                for path in wav_paths(&entry.path())? {
                    if stem(&path)?.contains("_nohash_") && !excluded.contains(&path) {
                        paths.push(path);
                    }
                }
            }
            paths.sort();
            paths
        }
    };
    speech_metadata(paths)
}

fn speech_metadata(paths: Vec<PathBuf>) -> Result<AudioDataset<SpeechCommand>> {
    let mut entries = Vec::with_capacity(paths.len());
    for path in paths {
        let label = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|x| x.to_str())
            .ok_or_else(|| invalid("invalid class label"))?
            .to_owned();
        let name = stem(&path)?;
        let (speaker, utterance) = name
            .strip_suffix(".wav")
            .unwrap_or(name)
            .split_once("_nohash_")
            .ok_or_else(|| invalid("missing SpeechCommands speaker/utterance separator"))?;
        let metadata = SpeechCommand {
            label,
            speaker_id: speaker.to_owned(),
            utterance_number: utterance
                .parse()
                .map_err(|_| invalid("invalid SpeechCommands utterance number"))?,
        };
        entries.push((path, metadata));
    }
    Ok(AudioDataset {
        entries,
        expected_rate: Some(16_000),
    })
}

#[derive(Debug, PartialEq, Eq)]
pub struct TranscriptPair {
    pub transcript: String,
    pub normalized_transcript: String,
}

/// Open the extracted LJSpeech-1.1 directory containing `metadata.csv` and `wavs/`.
pub fn ljspeech(root: impl AsRef<Path>) -> Result<AudioDataset<TranscriptPair>> {
    let root = root.as_ref();
    let mut entries = Vec::new();
    for (line, row) in fs::read_to_string(root.join("metadata.csv"))?
        .lines()
        .enumerate()
    {
        let mut fields = row.split('|');
        let id = fields.next().unwrap_or_default();
        let (Some(transcript), Some(normalized), None) =
            (fields.next(), fields.next(), fields.next())
        else {
            return Err(invalid(format!(
                "invalid LJSpeech metadata at line {}",
                line + 1
            )));
        };
        if !single_component(id) {
            return Err(invalid("invalid LJSpeech file ID"));
        }
        entries.push((
            root.join("wavs").join(format!("{id}.wav")),
            TranscriptPair {
                transcript: transcript.to_owned(),
                normalized_transcript: normalized.to_owned(),
            },
        ));
    }
    Ok(AudioDataset {
        entries,
        expected_rate: None,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub struct ArcticTranscript {
    pub utterance_id: String,
    pub transcript: String,
}

/// Open an extracted CMU ARCTIC speaker directory containing `etc/txt.done.data` and `wav/`.
pub fn cmu_arctic(root: impl AsRef<Path>) -> Result<AudioDataset<ArcticTranscript>> {
    let root = root.as_ref();
    let mut entries = Vec::new();
    for (index, row) in fs::read_to_string(root.join("etc/txt.done.data"))?
        .lines()
        .enumerate()
    {
        let malformed = || invalid(format!("invalid CMU ARCTIC record at line {}", index + 1));
        let row = row
            .trim()
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(malformed)?
            .trim();
        let (file_id, text) = row.split_once(char::is_whitespace).ok_or_else(malformed)?;
        let id = file_id
            .strip_prefix("arctic_")
            .filter(|s| single_component(s))
            .ok_or_else(malformed)?;
        let transcript = text
            .trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .ok_or_else(malformed)?;
        entries.push((
            root.join("wav").join(format!("{file_id}.wav")),
            ArcticTranscript {
                utterance_id: id.to_owned(),
                transcript: transcript.to_owned(),
            },
        ));
    }
    Ok(AudioDataset {
        entries,
        expected_rate: None,
    })
}
