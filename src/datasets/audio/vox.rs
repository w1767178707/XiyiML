use super::{AudioDataset, SpeechSplit, Waveform, invalid, read_wav, single_component};
use crate::Result;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct VoxRecording {
    pub speaker_id: u32,
    pub file_id: String,
}

fn recording(root: &Path, path: &str) -> Result<(PathBuf, VoxRecording)> {
    let mut parts = path.split('/');
    let (Some(speaker), Some(video), Some(file), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(invalid(
            "expected speaker/video/utterance.wav in VoxCeleb manifest",
        ));
    };
    if ![speaker, video, file].into_iter().all(single_component) {
        return Err(invalid("invalid VoxCeleb path component"));
    }
    // TorchAudio maps id10006 to label 6 and retains the full prefix in the file ID.
    let speaker_id = speaker
        .strip_prefix("id1")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid("invalid VoxCeleb1 speaker ID"))?;
    let id = file
        .strip_suffix(".wav")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("expected a WAV filename in VoxCeleb manifest"))?;
    Ok((
        root.join(path),
        VoxRecording {
            speaker_id,
            file_id: format!("{speaker}-{video}-{id}"),
        },
    ))
}

/// Open a VoxCeleb1 `wav` directory with its `iden_split.txt` identification manifest.
pub fn voxceleb1_identification(
    wav_dir: impl AsRef<Path>,
    manifest: impl AsRef<Path>,
    split: SpeechSplit,
) -> Result<AudioDataset<VoxRecording>> {
    let root = wav_dir.as_ref();
    let mut entries = Vec::new();
    for line in BufReader::new(File::open(manifest)?).lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let (Some(code), Some(path), None) = (fields.next(), fields.next(), fields.next()) else {
            return Err(invalid("invalid VoxCeleb1 identification row"));
        };
        let official = match code {
            "1" => SpeechSplit::Training,
            "2" => SpeechSplit::Validation,
            "3" => SpeechSplit::Testing,
            _ => return Err(invalid("invalid VoxCeleb1 split code")),
        };
        if split == SpeechSplit::All || split == official {
            entries.push(recording(root, path)?);
        }
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(AudioDataset {
        entries,
        expected_rate: Some(16000),
    })
}

#[derive(Debug)]
pub struct VoxPair {
    pub same_speaker: bool,
    pub first_id: String,
    pub second_id: String,
    pub second_path: PathBuf,
}

#[derive(Debug)]
pub struct VoxVerification(AudioDataset<VoxPair>);

impl VoxVerification {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn metadata(&self, index: usize) -> Result<(&Path, &VoxPair)> {
        self.0.metadata(index)
    }
    pub fn get(&self, index: usize) -> Result<(Waveform, Waveform, &VoxPair)> {
        let (first, meta) = self.0.get(index)?;
        let second = read_wav(&meta.second_path)?;
        if first.sample_rate != second.sample_rate {
            return Err(invalid("expected VoxCeleb1 verification audio at 16000 Hz"));
        }
        Ok((first, second, meta))
    }
}

/// Open a VoxCeleb1 `wav` directory with its `veri_test.txt` pair manifest.
pub fn voxceleb1_verification(
    wav_dir: impl AsRef<Path>,
    manifest: impl AsRef<Path>,
) -> Result<VoxVerification> {
    let root = wav_dir.as_ref();
    let mut entries = Vec::new();
    for line in BufReader::new(File::open(manifest)?).lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let (Some(label), Some(first), Some(second), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(invalid("invalid VoxCeleb1 verification row"));
        };
        let same_speaker = match label {
            "0" => false,
            "1" => true,
            _ => return Err(invalid("expected binary VoxCeleb1 verification label")),
        };
        let (path, first) = recording(root, first)?;
        let (second_path, second) = recording(root, second)?;
        entries.push((
            path,
            VoxPair {
                same_speaker,
                first_id: first.file_id,
                second_id: second.file_id,
                second_path,
            },
        ));
    }
    Ok(VoxVerification(AudioDataset {
        entries,
        expected_rate: Some(16000),
    }))
}
