use super::{
    AudioDataset, SpeechCommand, SpeechSplit, invalid, read_wav, speech_commands, speech_metadata,
    split_list, wav_paths,
};
use crate::{Result, Tensor, random::Rng};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// Waveform classification with explicit class grouping and seeded background crops.
#[derive(Debug)]
pub struct SpeechCommands {
    commands: AudioDataset<SpeechCommand>,
    noise: Vec<PathBuf>,
    labels: Vec<i64>,
    weights: Vec<f64>,
    silence_size: usize,
}

impl SpeechCommands {
    /// Group command words by returning the same label. Silence uses the "_silence_" key.
    pub fn open(
        root: impl AsRef<Path>,
        split: SpeechSplit,
        mut label: impl FnMut(&str) -> Option<i64>,
        silence_count: usize,
        silence_size: usize,
    ) -> Result<Self> {
        let root = root.as_ref();
        if silence_size == 0 {
            return Err(invalid("silence length must be positive"));
        }
        let commands = if split == SpeechSplit::Training && root.join("training_list.txt").is_file()
        {
            let files = split_list(root, "training_list.txt")?;
            let mut seen = BTreeSet::new();
            for f in ["validation_list.txt", "testing_list.txt"] {
                if root.join(f).is_file() {
                    seen.extend(split_list(root, f)?);
                }
            }
            for f in &files {
                if !seen.insert(f.to_owned()) || f.starts_with(root.join("_background_noise_")) {
                    return Err(invalid("overlapping SpeechCommands training labels"));
                }
            }
            speech_metadata(files)?
        } else {
            speech_commands(root, split)?
        };
        let mut names = BTreeMap::new();
        let mut labels = Vec::new();
        let count = commands
            .len()
            .checked_add(silence_count)
            .ok_or_else(|| invalid("too many speech samples"))?;
        labels
            .try_reserve_exact(count)
            .map_err(|_| invalid("too many speech samples"))?;
        let mut lookup = |name: &str| -> Result<i64> {
            if let Some(&id) = names.get(name) {
                return Ok(id);
            }
            let id = label(name)
                .filter(|&v| v >= 0)
                .ok_or_else(|| invalid(format!("missing SpeechCommands class {name}")))?;
            names.insert(name.to_owned(), id);
            Ok(id)
        };
        for (_, command) in &commands.entries {
            labels.push(lookup(&command.label)?);
        }
        let noise = if silence_count > 0 {
            let id = lookup("_silence_")?;
            labels.resize(count, id);
            let files = wav_paths(&root.join("_background_noise_"))?;
            if files.is_empty() {
                return Err(invalid("missing background noise files"));
            }
            files
        } else {
            Vec::new()
        };
        let mut counts = BTreeMap::<_, usize>::new();
        for &id in &labels {
            *counts.entry(id).or_default() += 1
        }
        let scale = counts.values().map(|&n| 1. / n as f64).sum::<f64>();
        let weights = labels
            .iter()
            .map(|id| (1. / counts[id] as f64) / scale)
            .collect();
        Ok(Self {
            commands,
            noise,
            labels,
            weights,
            silence_size,
        })
    }
    pub fn len(&self) -> usize {
        self.labels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
    pub fn labels(&self) -> &[i64] {
        &self.labels
    }
    /// Per-example sampling weights. Each class has equal total weight.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Peak-normalized F32 waveform in `[channels, samples]` order, sampled at 16 kHz.
    pub fn get(&self, i: usize, rng: &mut Rng) -> Result<(Tensor, i64)> {
        let label = *self
            .labels
            .get(i)
            .ok_or_else(|| invalid("speech index out of range"))?;
        let audio = if i < self.commands.len() {
            self.commands.get(i)?.0.samples
        } else {
            let noise = read_wav(&self.noise[rng.index(self.noise.len())?])?;
            if noise.sample_rate != 16_000 {
                return Err(invalid("expected 16 kHz background noise"));
            }
            let n = noise.samples.shape()[1]
                .checked_sub(self.silence_size)
                .ok_or_else(|| invalid("noise shorter than requested crop"))?;
            noise
                .samples
                .narrow(1, rng.index(n + 1)?, self.silence_size)?
        };
        if audio.numel() == 0 {
            return Err(invalid("empty speech waveform"));
        }
        let mut samples = audio.data_f32_bits()?;
        let mut peak = 0f32;
        for &x in &samples {
            let v = f32::from_bits(x).abs();
            if !v.is_finite() {
                return Err(invalid("nonfinite speech waveform"));
            }
            peak = peak.max(v);
        }
        if peak > 0. {
            for x in &mut samples {
                *x = (f32::from_bits(*x) / peak).to_bits()
            }
        }
        Ok((Tensor::from_f32_bits(samples, audio.shape())?, label))
    }

    pub fn get_with(
        &self,
        i: usize,
        rng: &mut Rng,
        transform: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, i64)> {
        let (waveform, label) = self.get(i, rng)?;
        Ok((transform(&waveform)?, label))
    }
}
