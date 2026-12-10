use super::{AudioDataset, SpeechSplit, Waveform, invalid, read_wav, single_component};
use crate::datasets::{Split, text::Delimited};
use crate::{Result, Tensor};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub enum DialogKind {
    All,
    Scripted,
    Improvised,
}
#[derive(Debug)]
pub struct Emotion {
    pub speaker: String,
    pub utterance: String,
    pub label: String,
}

/// Read licensed IEMOCAP sessions in the requested order. The six consensus labels
/// and speaker IDs follow TorchAudio's IEMOCAP evaluation protocol.
pub fn iemocap(
    root: impl AsRef<Path>,
    sessions: &[u8],
    kind: DialogKind,
) -> Result<AudioDataset<Emotion>> {
    let mut entries = Vec::new();
    for &session in sessions {
        if !(1..=5).contains(&session) {
            return Err(invalid("IEMOCAP session must be 1 through 5"));
        }
        let folder = root.as_ref().join(format!("Session{session}"));
        let mut labels = std::collections::BTreeMap::new();
        for item in fs::read_dir(folder.join("dialog/EmoEvaluation"))? {
            let path = item?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("txt") {
                continue;
            }
            let marker = match kind {
                DialogKind::All => "",
                DialogKind::Scripted => "script",
                DialogKind::Improvised => "impro",
            };
            if !super::stem(&path)?.contains(marker) {
                continue;
            }
            for line in BufReader::new(File::open(&path)?).lines() {
                let line = line?;
                if !line.starts_with('[') {
                    continue;
                }
                let mut cols = line.split('\t').skip(1);
                let (Some(id), Some(label)) = (cols.next(), cols.next()) else {
                    return Err(invalid("malformed IEMOCAP evaluation"));
                };
                if ["neu", "hap", "ang", "sad", "exc", "fru"].contains(&label) {
                    labels.insert(id.to_owned(), label.to_owned());
                }
            }
        }
        let mut paths = Vec::new();
        for item in fs::read_dir(folder.join("sentences/wav"))? {
            let item = item?;
            if item.file_type()?.is_dir() {
                paths.extend(super::wav_paths(&item.path())?);
            }
        }
        paths.sort();
        for path in paths {
            let id = super::stem(&path)?;
            if let Some(label) = labels.remove(id) {
                let speaker = id.split('_').next().unwrap_or(id).to_owned();
                let item = Emotion {
                    speaker,
                    utterance: id.to_owned(),
                    label,
                };
                entries.push((path, item));
            }
        }
    }
    Ok(AudioDataset {
        entries,
        expected_rate: Some(16_000),
    })
}

#[derive(Debug)]
pub struct FluentCommand {
    pub file_id: String,
    pub speaker: String,
    pub transcript: String,
    pub action: String,
    pub object: String,
    pub location: String,
}

pub fn fluent_speech_commands(
    root: impl AsRef<Path>,
    split: SpeechSplit,
) -> Result<AudioDataset<FluentCommand>> {
    let root = root.as_ref();
    let name = match split {
        SpeechSplit::Training => "train",
        SpeechSplit::Validation => "valid",
        SpeechSplit::Testing => "test",
        SpeechSplit::All => return Err(invalid("choose one Fluent speech split")),
    };
    let mut rows = Delimited::new(
        BufReader::new(File::open(
            root.join("data").join(format!("{name}_data.csv")),
        )?),
        b',',
    );
    let header = rows
        .next()
        .transpose()?
        .ok_or_else(|| invalid("empty Fluent CSV"))?;
    let mut columns = [0; 6];
    for (dst, key) in columns.iter_mut().zip([
        "path",
        "speakerId",
        "transcription",
        "action",
        "object",
        "location",
    ]) {
        *dst = header
            .iter()
            .position(|s| s.trim_start_matches('\u{feff}') == key)
            .ok_or_else(|| invalid(format!("missing Fluent column {key}")))?;
    }
    let mut entries = Vec::new();
    for row in rows {
        let row = row?;
        if row.len() != header.len() {
            return Err(invalid("Fluent CSV row has wrong field count"));
        }
        let [path, speaker, transcript, action, object, location] =
            columns.map(|i| row[i].as_str());
        let file = path.rsplit('/').next().unwrap_or_default();
        let id = file
            .strip_suffix(".wav")
            .ok_or_else(|| invalid("expected a Fluent WAV file"))?;
        if !single_component(id) || !single_component(speaker) {
            return Err(invalid("invalid Fluent speaker or file ID"));
        }
        entries.push((
            root.join("wavs/speakers").join(speaker).join(file),
            FluentCommand {
                file_id: id.into(),
                speaker: speaker.into(),
                transcript: transcript.into(),
                action: action.into(),
                object: object.into(),
                location: location.into(),
            },
        ));
    }
    Ok(AudioDataset {
        entries,
        expected_rate: Some(16_000),
    })
}

#[derive(Debug, Clone, Copy)]
pub enum QuesstSet {
    Documents,
    Development,
    Evaluation,
}
#[derive(Debug)]
pub struct QuesstItem {
    pub utterance: String,
    pub language: String,
}

pub fn quesst14(
    root: impl AsRef<Path>,
    set: QuesstSet,
    language: Option<&str>,
) -> Result<AudioDataset<QuesstItem>> {
    if let Some(language) = language
        && ![
            "albanian",
            "basque",
            "czech",
            "nnenglish",
            "romanian",
            "slovak",
        ]
        .contains(&language)
    {
        return Err(invalid("unknown QUESST14 language"));
    }
    let root = root.as_ref();
    let name = match set {
        QuesstSet::Documents => "utterances",
        QuesstSet::Development => "dev",
        QuesstSet::Evaluation => "eval",
    };
    let mut entries = Vec::new();
    for line in BufReader::new(File::open(
        root.join("scoring")
            .join(format!("language_key_{name}.lst")),
    )?)
    .lines()
    {
        let line = line?;
        let mut fields = line.split_ascii_whitespace();
        let (Some(path), Some(lang), None) = (fields.next(), fields.next(), fields.next()) else {
            return Err(invalid("malformed QUESST14 language key"));
        };
        let (_, relative) = path
            .split_once('/')
            .ok_or_else(|| invalid("expected QUESST14 archive-relative path"))?;
        if !relative.split('/').all(single_component) {
            return Err(invalid("invalid QUESST14 audio path"));
        }
        if language.is_some_and(|s| s != lang) {
            continue;
        }
        let path = root.join(relative);
        let utterance = super::stem(&path)?.to_owned();
        entries.push((
            path,
            QuesstItem {
                utterance,
                language: lang.into(),
            },
        ));
    }
    Ok(AudioDataset {
        entries,
        expected_rate: Some(8_000),
    })
}

#[derive(Debug)]
pub struct DrRecording {
    pub speaker: String,
    pub utterance: String,
    pub source: String,
    pub channel: i32,
    pub clean: PathBuf,
    pub recorded: PathBuf,
}

#[derive(Debug)]
pub struct DrVctk {
    records: Vec<DrRecording>,
}
impl DrVctk {
    pub fn records(&self) -> &[DrRecording] {
        &self.records
    }
    pub fn get(&self, index: usize) -> Result<(Waveform, Waveform, &DrRecording)> {
        let r = self
            .records
            .get(index)
            .ok_or_else(|| invalid("DR-VCTK index out of range"))?;
        Ok((read_wav(&r.clean)?, read_wav(&r.recorded)?, r))
    }
}

pub fn dr_vctk(root: impl AsRef<Path>, split: Split) -> Result<DrVctk> {
    let root = root.as_ref();
    let (name, headers) = match split {
        Split::Train => ("train", 2),
        Split::Test => ("test", 1),
    };
    let config = File::open(
        root.join("configurations")
            .join(format!("{name}_ch_log.txt")),
    )?;
    let mut records = Vec::new();
    for (i, line) in BufReader::new(config).lines().enumerate() {
        let line = line?;
        if i < headers || line.is_empty() {
            continue;
        }
        let mut fields = line.trim().split('\t');
        let (Some(file), Some(source), Some(channel), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(invalid("invalid DR-VCTK config row"));
        };
        let (speaker, utterance) = file
            .strip_suffix(".wav")
            .and_then(|f| f.split_once('_'))
            .filter(|_| single_component(file))
            .ok_or_else(|| invalid("invalid DR-VCTK filename"))?;
        records.push(DrRecording {
            speaker: speaker.into(),
            utterance: utterance.into(),
            source: source.into(),
            channel: channel
                .parse()
                .map_err(|_| invalid("invalid DR-VCTK channel"))?,
            clean: root.join(format!("clean_{name}set_wav_16k")).join(file),
            recorded: root
                .join(format!("device-recorded_{name}set_wav_16k"))
                .join(file),
        });
    }
    records.sort_by(|a, b| a.clean.cmp(&b.clean));
    Ok(DrVctk { records })
}

#[derive(Debug)]
pub struct CmuDictionary {
    pub entries: Vec<(String, Vec<String>)>,
    pub symbols: Vec<String>,
}

/// CMUdict 0.7b uses Latin-1 and allows multiple pronunciations for the same word.
pub fn cmudict(
    dictionary: impl AsRef<Path>,
    symbols: impl AsRef<Path>,
    exclude_punctuation: bool,
) -> Result<CmuDictionary> {
    let symbols = fs::read_to_string(symbols)?
        .lines()
        .map(|s| s.trim().to_owned())
        .collect();
    let mut entries = Vec::new();
    for bytes in BufReader::new(File::open(dictionary)?).split(b'\n') {
        let line: String = bytes?.into_iter().map(char::from).collect();
        let line = line.trim();
        if line.is_empty() || line.starts_with(";;;") {
            continue;
        }
        let (word, phones) = line
            .split_once("  ")
            .ok_or_else(|| invalid("invalid CMUdict entry"))?;
        let word = word
            .strip_suffix(')')
            .and_then(|s| s.rsplit_once('('))
            .filter(|(_, n)| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
            .map_or(word, |(base, _)| base);
        let word = if let Some(punct) = punctuation(word) {
            if exclude_punctuation {
                continue;
            }
            punct
        } else {
            word
        };
        entries.push((
            word.into(),
            phones.split_ascii_whitespace().map(str::to_owned).collect(),
        ));
    }
    Ok(CmuDictionary { entries, symbols })
}

fn punctuation(word: &str) -> Option<&str> {
    if !PUNCTUATION.split_ascii_whitespace().any(|p| p == word) {
        return None;
    }
    if word.starts_with("...") {
        Some("...")
    } else if word.starts_with("--") {
        Some("--")
    } else {
        word.get(..1)
    }
}
const PUNCTUATION: &str = r#"!EXCLAMATION-POINT "CLOSE-QUOTE "DOUBLE-QUOTE "END-OF-QUOTE "END-QUOTE "IN-QUOTES "QUOTE "UNQUOTE #HASH-MARK #POUND-SIGN #SHARP-SIGN %PERCENT &AMPERSAND 'END-INNER-QUOTE 'END-QUOTE 'INNER-QUOTE 'QUOTE 'SINGLE-QUOTE (BEGIN-PARENS (IN-PARENTHESES (LEFT-PAREN (OPEN-PARENTHESES (PAREN (PARENS (PARENTHESES )CLOSE-PAREN )CLOSE-PARENTHESES )END-PAREN )END-PARENS )END-PARENTHESES )END-THE-PAREN )PAREN )PARENS )RIGHT-PAREN )UN-PARENTHESES +PLUS ,COMMA --DASH -DASH -HYPHEN ...ELLIPSIS .DECIMAL .DOT .FULL-STOP .PERIOD .POINT /SLASH :COLON ;SEMI-COLON ?QUESTION-MARK {BRACE {LEFT-BRACE {OPEN-BRACE }CLOSE-BRACE }RIGHT-BRACE"#;

#[derive(Debug, Clone, Copy)]
pub enum MusdbSplit {
    TrainAll,
    Train,
    Validation,
    Test,
}
#[derive(Debug)]
pub struct Musdb {
    songs: Vec<PathBuf>,
    sources: Vec<String>,
}
impl Musdb {
    pub fn songs(&self) -> &[PathBuf] {
        &self.songs
    }
    /// Returns F32 audio with axes `[sources, channels, frames]` at 44.1 kHz.
    pub fn get(&self, index: usize) -> Result<Tensor> {
        let song = self
            .songs
            .get(index)
            .ok_or_else(|| invalid("MUSDB index out of range"))?;
        let mut waves = Vec::new();
        for source in &self.sources {
            let wave = read_wav(song.join(format!("{source}.wav")))?;
            if wave.sample_rate != 44100 {
                return Err(invalid("expected 44.1 kHz MUSDB stems"));
            }
            waves.push(wave.samples);
        }
        Tensor::stack(&waves, 0)
    }
}

const MUSDB_VALID: [&str; 14] = [
    "Actions - One Minute Smile",
    "Clara Berry And Wooldog - Waltz For My Victims",
    "Johnny Lokke - Promises & Lies",
    "Patrick Talbot - A Reason To Leave",
    "Triviul - Angelsaint",
    "Alexander Ross - Goodbye Bolero",
    "Fergessen - Nos Palpitants",
    "Leaf - Summerghost",
    "Skelpolu - Human Mistakes",
    "Young Griffo - Pennies",
    "ANiMAL - Rockshow",
    "James May - On The Line",
    "Meaxic - Take A Step",
    "Traffic Experiment - Sirens",
];

pub fn musdb_hq(root: impl AsRef<Path>, split: MusdbSplit, sources: &[&str]) -> Result<Musdb> {
    let path = root.as_ref().join(if matches!(split, MusdbSplit::Test) {
        "test"
    } else {
        "train"
    });
    let sources = if sources.is_empty() {
        &["bass", "drums", "other", "vocals"]
    } else {
        sources
    };
    if !sources.iter().all(|s| single_component(s)) {
        return Err(invalid("invalid MUSDB source name"));
    }
    let mut songs = Vec::new();
    for item in fs::read_dir(&path)? {
        let item = item?;
        let name = item.file_name();
        let name = name
            .to_str()
            .ok_or_else(|| invalid("invalid MUSDB song name"))?;
        if !item.file_type()?.is_dir() || name.starts_with('.') {
            continue;
        }
        if (matches!(split, MusdbSplit::Train) && MUSDB_VALID.contains(&name))
            || (matches!(split, MusdbSplit::Validation) && !MUSDB_VALID.contains(&name))
        {
            continue;
        }
        songs.push(item.path());
    }
    if matches!(split, MusdbSplit::Validation) {
        songs.sort_by_key(|p| {
            MUSDB_VALID
                .iter()
                .position(|s| Some(*s) == p.file_name().and_then(|n| n.to_str()))
        });
    } else {
        songs.sort();
    }
    Ok(Musdb {
        songs,
        sources: sources.iter().map(|s| (*s).to_owned()).collect(),
    })
}
