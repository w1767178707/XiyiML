//! Stream individual, extracted benchmark files used by TorchText 0.18.
use super::text::Delimited;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    CoLA,
    MNLI,
    MRPC,
    QNLI,
    QQP,
    RTE,
    SST2,
    STSB,
    WNLI,
}

/// The public QNLI, RTE, SST-2 and WNLI test files omit their labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Targets {
    Labeled,
    Unlabeled,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Class(u8),
    Similarity(f64),
}

#[derive(Debug, PartialEq)]
pub struct Record {
    /// Source identifier for CoLA, or the upstream example ID when provided.
    pub id: Option<String>,
    pub sentence: String,
    pub pair: Option<String>,
    pub target: Option<Target>,
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn binary(value: &str) -> io::Result<Target> {
    match value {
        "0" => Ok(Target::Class(0)),
        "1" => Ok(Target::Class(1)),
        _ => Err(invalid("expected binary label 0 or 1")),
    }
}

fn entailment(value: &str) -> io::Result<Target> {
    match value {
        "entailment" => Ok(Target::Class(0)),
        "not_entailment" => Ok(Target::Class(1)),
        _ => Err(invalid("unknown entailment label")),
    }
}

impl Task {
    fn parse(self, fields: &[String], targets: Targets) -> io::Result<Option<Record>> {
        let col = |i: usize| {
            fields
                .get(i)
                .map(String::as_str)
                .ok_or_else(|| invalid("missing TSV column"))
        };
        let labeled = targets == Targets::Labeled;
        let (id, sentence, pair, target) = match self {
            Self::CoLA => (Some(col(0)?), col(3)?, None, Some(binary(col(1)?)?)),
            Self::MNLI => {
                let label = match col(0)? {
                    "entailment" => 0,
                    "neutral" => 1,
                    "contradiction" => 2,
                    "-" => return Ok(None),
                    _ => return Err(invalid("unknown MultiNLI gold label")),
                };
                (None, col(5)?, Some(col(6)?), Some(Target::Class(label)))
            }
            Self::MRPC => (None, col(3)?, Some(col(4)?), Some(binary(col(0)?)?)),
            Self::QQP => (
                Some(col(0)?),
                col(3)?,
                Some(col(4)?),
                Some(binary(col(5)?)?),
            ),
            Self::STSB => {
                let score: f64 = col(4)?
                    .parse()
                    .map_err(|_| invalid("invalid STS Benchmark score"))?;
                if !(0.0..=5.0).contains(&score) {
                    return Err(invalid("STS Benchmark score outside 0..=5"));
                }
                (
                    Some(col(3)?),
                    col(5)?,
                    Some(col(6)?),
                    Some(Target::Similarity(score)),
                )
            }
            Self::SST2 => {
                if labeled {
                    (None, col(0)?.trim(), None, Some(binary(col(1)?)?))
                } else {
                    (Some(col(0)?), col(1)?.trim(), None, None)
                }
            }
            Self::QNLI | Self::RTE | Self::WNLI => {
                let target = if !labeled {
                    None
                } else if self == Self::WNLI {
                    Some(binary(col(3)?)?)
                } else {
                    Some(entailment(col(3)?)?)
                };
                (Some(col(0)?), col(1)?, Some(col(2)?), target)
            }
        };
        Ok(Some(Record {
            id: id.map(str::to_owned),
            sentence: sentence.to_owned(),
            pair: pair.map(str::to_owned),
            target,
        }))
    }
}

/// Use the source corpus layout for CoLA, MultiNLI, MRPC, QQP and STS Benchmark,
/// and GLUE TSV files for QNLI, RTE, SST-2 and WNLI. Input order is preserved.
pub fn open(
    path: impl AsRef<Path>,
    task: Task,
    targets: Targets,
) -> io::Result<impl Iterator<Item = io::Result<Record>>> {
    if targets == Targets::Unlabeled
        && !matches!(task, Task::QNLI | Task::RTE | Task::SST2 | Task::WNLI)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "this corpus uses labeled files",
        ));
    }
    let reader = BufReader::new(File::open(path)?);
    let mut rows: Box<dyn Iterator<Item = io::Result<Vec<String>>>> = match task {
        Task::QQP | Task::SST2 | Task::WNLI => Box::new(Delimited::new(reader, b'\t')),
        _ => Box::new(
            reader
                .lines()
                .map(|line| Ok(line?.split('\t').map(str::to_owned).collect())),
        ),
    };
    let has_header = !matches!(task, Task::STSB | Task::CoLA);
    if has_header {
        let header = rows
            .next()
            .ok_or_else(|| invalid("missing benchmark header"))??;
        let column = header
            .first()
            .map(|s| s.trim_start_matches('\u{feff}'))
            .unwrap_or_default();
        let expected = match task {
            Task::MNLI => "gold_label",
            Task::MRPC => "Quality",
            Task::QQP => "id",
            Task::SST2 if targets == Targets::Labeled => "sentence",
            _ => "index",
        };
        if !column.eq_ignore_ascii_case(expected) {
            return Err(invalid("unexpected benchmark header"));
        }
        if matches!(task, Task::QNLI | Task::RTE | Task::WNLI | Task::SST2) {
            let has_labels = header.last().is_some_and(|s| s == "label");
            if has_labels != (targets == Targets::Labeled) {
                return Err(invalid("target setting differs from the TSV header"));
            }
        }
    }
    Ok(rows.enumerate().filter_map(move |(index, row)| {
        let parsed = row.and_then(|fields| task.parse(&fields, targets));
        parsed
            .map_err(|err| {
                io::Error::new(err.kind(), format!("{task:?} record {}: {err}", index + 1))
            })
            .transpose()
    }))
}
