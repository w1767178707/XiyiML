//! Streaming readers for local, extracted TorchText corpora. Inputs are UTF-8.
pub mod iwslt;
use super::Split;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::Path;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[derive(Debug)]
pub(super) struct Delimited<R> {
    reader: R,
    delimiter: u8,
    line: Vec<u8>,
    line_number: usize,
    finished: bool,
}

#[derive(PartialEq)]
enum FieldState {
    Start,
    Unquoted,
    Quoted,
    Closed,
}

impl<R: BufRead> Delimited<R> {
    pub(super) fn new(reader: R, delimiter: u8) -> Self {
        Self {
            reader,
            delimiter,
            line: Vec::new(),
            line_number: 0,
            finished: false,
        }
    }

    fn record(&mut self) -> io::Result<Option<Vec<String>>> {
        use FieldState::*;
        let mut fields = Vec::new();
        let mut field = Vec::new();
        let mut state = Start;
        loop {
            self.line.clear();
            if self.reader.read_until(b'\n', &mut self.line)? == 0 {
                return if state == Quoted {
                    Err(invalid("unterminated quoted field"))
                } else {
                    Ok(None)
                };
            }
            self.line_number += 1;
            let line = self
                .line
                .strip_suffix(b"\r\n")
                .or_else(|| self.line.strip_suffix(b"\n"))
                .unwrap_or(&self.line);
            for &byte in line {
                if byte == self.delimiter && state != Quoted {
                    fields.push(
                        String::from_utf8(std::mem::take(&mut field))
                            .map_err(|e| invalid(e.to_string()))?,
                    );
                    state = Start;
                    continue;
                }
                state = match (state, byte) {
                    (Start, b'"') => Quoted,
                    (Closed, b'"') => {
                        field.push(b'"');
                        Quoted
                    }
                    (Quoted, b'"') => Closed,
                    (Closed, _) => return Err(invalid("unexpected character after closing quote")),
                    (Quoted, other) => {
                        field.push(other);
                        Quoted
                    }
                    (_, other) => {
                        field.push(other);
                        Unquoted
                    }
                };
            }
            if state == Quoted {
                field.extend_from_slice(&self.line[line.len()..]);
                continue;
            }
            if !line.is_empty() || !fields.is_empty() || state != Start {
                fields.push(String::from_utf8(field).map_err(|e| invalid(e.to_string()))?);
            }
            return Ok(Some(fields));
        }
    }
}

impl<R: BufRead> Iterator for Delimited<R> {
    type Item = io::Result<Vec<String>>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        match self.record() {
            Ok(Some(row)) => Some(Ok(row)),
            Ok(None) => {
                self.finished = true;
                None
            }
            Err(error) => {
                self.finished = true;
                Some(Err(io::Error::new(
                    error.kind(),
                    format!("record ending at line {}: {error}", self.line_number),
                )))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Classification {
    AgNews,
    Dbpedia,
    SogouNews,
    AmazonReviewFull,
    AmazonReviewPolarity,
    YelpReviewFull,
    YelpReviewPolarity,
    YahooAnswers,
}

/// Labels retain TorchText's one-based class IDs.
#[derive(Debug, PartialEq, Eq)]
pub struct LabeledText {
    pub label: usize,
    pub text: String,
}

fn split_name(split: Split) -> &'static str {
    match split {
        Split::Train => "train",
        Split::Test => "test",
    }
}

impl Classification {
    pub fn classes(self) -> usize {
        match self {
            Self::AgNews => 4,
            Self::Dbpedia => 14,
            Self::SogouNews | Self::AmazonReviewFull | Self::YelpReviewFull => 5,
            Self::AmazonReviewPolarity | Self::YelpReviewPolarity => 2,
            Self::YahooAnswers => 10,
        }
    }

    /// Open train.csv or test.csv in the directory containing the extracted split files.
    pub fn open(
        self,
        directory: impl AsRef<Path>,
        split: Split,
    ) -> io::Result<impl Iterator<Item = io::Result<LabeledText>>> {
        self.open_file(
            directory
                .as_ref()
                .join(format!("{}.csv", split_name(split))),
        )
    }

    pub fn open_file(
        self,
        path: impl AsRef<Path>,
    ) -> io::Result<impl Iterator<Item = io::Result<LabeledText>>> {
        let reader = BufReader::new(File::open(path)?);
        let columns = match self {
            Self::YelpReviewFull | Self::YelpReviewPolarity => 2,
            Self::YahooAnswers => 4,
            _ => 3,
        };
        Ok(Delimited::new(reader, b',')
            .enumerate()
            .map(move |(i, row)| {
                let row = row?;
                if row.len() != columns {
                    return Err(invalid(format!(
                        "record {}: expected {columns} columns, found {}",
                        i + 1,
                        row.len()
                    )));
                }
                let label = row[0]
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=self.classes()).contains(n))
                    .ok_or_else(|| {
                        invalid(format!(
                            "record {}: invalid class label {:?}",
                            i + 1,
                            row[0]
                        ))
                    })?;
                Ok(LabeledText {
                    label,
                    text: row[1..].join(" "),
                })
            }))
    }
}

/// Read each .txt review under aclImdb/{train,test}/{neg,pos}. Stable filename order within each label.
pub fn imdb(
    directory: impl AsRef<Path>,
    split: Split,
) -> io::Result<impl Iterator<Item = io::Result<LabeledText>>> {
    let root = directory.as_ref().join(split_name(split));
    let mut reviews = Vec::new();
    for (label, folder) in [(1, "neg"), (2, "pos")] {
        let mut files = Vec::new();
        for entry in fs::read_dir(root.join(folder))? {
            let entry = entry?;
            if entry.path().extension().is_some_and(|ext| ext == "txt")
                && entry.file_type()?.is_file()
            {
                files.push((label, entry.path()));
            }
        }
        files.sort_unstable();
        reviews.extend(files);
    }
    Ok(reviews.into_iter().map(|(label, path)| {
        Ok(LabeledText {
            label,
            text: fs::read_to_string(path)?,
        })
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorpusSplit {
    Train,
    Valid,
    Test,
}

/// Stream the extracted enwik9 file, retaining XML markup and blank lines.
pub fn enwik9(path: impl AsRef<Path>) -> io::Result<impl Iterator<Item = io::Result<String>>> {
    Ok(BufReader::new(File::open(path)?).lines())
}

/// Open the extracted CC100 language file, e.g. zh-Hans.txt. Blank document separators are retained.
pub fn cc100(
    directory: impl AsRef<Path>,
    language: &str,
) -> io::Result<impl Iterator<Item = io::Result<(&str, String)>>> {
    const CODES: &str = "am ar as az be bg bn bn_rom br bs ca cs cy da de el en eo es et eu fa ff fi fr fy ga gd gl gn gu ha he hi hi_rom hr ht hu hy id ig is it ja jv ka kk km kn ko ku ky la lg li ln lo lt lv mg mk ml mn mr ms my my_zaw ne nl no ns om or pa pl ps pt qu rm ro ru sa sc sd si sk sl so sq sr ss su sv sw ta ta_rom te te_rom th tl tn tr ug uk ur ur_rom uz vi wo xh yi yo zh-Hans zh-Hant zu";
    if !CODES.split_ascii_whitespace().any(|code| code == language) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown CC100 language code {language:?}"),
        ));
    }
    let reader = BufReader::new(File::open(
        directory.as_ref().join(format!("{language}.txt")),
    )?);
    Ok(reader
        .lines()
        .map(move |line| line.map(|text| (language, text))))
}

impl CorpusSplit {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Valid => "valid",
            Self::Test => "test",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanguageModel {
    WikiText2,
    WikiText103,
    PennTreebank,
}

impl LanguageModel {
    /// Pass the directory containing wiki.*.tokens or ptb.*.txt. WikiText retains line endings.
    pub fn open(
        self,
        directory: impl AsRef<Path>,
        split: CorpusSplit,
    ) -> io::Result<impl Iterator<Item = io::Result<String>>> {
        let name = match self {
            Self::PennTreebank => format!("ptb.{}.txt", split.name()),
            Self::WikiText2 | Self::WikiText103 => format!("wiki.{}.tokens", split.name()),
        };
        let mut reader = BufReader::new(File::open(directory.as_ref().join(name))?);
        let mut finished = false;
        Ok(std::iter::from_fn(move || {
            if finished {
                return None;
            }
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    finished = true;
                    None
                }
                Ok(_) => Some(Ok(if self == Self::PennTreebank {
                    line.trim().to_owned()
                } else {
                    line
                })),
                Err(error) => {
                    finished = true;
                    Some(Err(error))
                }
            }
        }))
    }
}

/// One sentence in source order, with one `[word, tag, tag]` triple per token.
pub type TaggedSentence = Vec<[String; 3]>;

fn tagged_file(
    path: &Path,
    delimiter: char,
) -> io::Result<impl Iterator<Item = io::Result<TaggedSentence>> + use<>> {
    let mut lines = BufReader::new(File::open(path)?).lines().enumerate();
    let mut finished = false;
    Ok(std::iter::from_fn(move || {
        if finished {
            return None;
        }
        let mut sentence = Vec::new();
        for (index, line) in lines.by_ref() {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    finished = true;
                    return Some(Err(e));
                }
            };
            if line.is_empty() {
                if sentence.is_empty() {
                    continue;
                }
                return Some(Ok(sentence));
            }
            let mut fields = line.split(delimiter);
            match (fields.next(), fields.next(), fields.next(), fields.next()) {
                (Some(word), Some(a), Some(b), None)
                    if !word.is_empty() && !a.is_empty() && !b.is_empty() =>
                {
                    sentence.push([word.to_owned(), a.to_owned(), b.to_owned()]);
                }
                _ => {
                    finished = true;
                    return Some(Err(invalid(format!(
                        "expected three token columns on line {}",
                        index + 1
                    ))));
                }
            }
        }
        finished = true;
        (!sentence.is_empty()).then_some(Ok(sentence))
    }))
}

/// Read the English UD v2 three-column files (word, universal POS, language-specific POS).
pub fn udpos(
    directory: impl AsRef<Path>,
    split: CorpusSplit,
) -> io::Result<impl Iterator<Item = io::Result<TaggedSentence>>> {
    let name = if split == CorpusSplit::Valid {
        "dev"
    } else {
        split.name()
    };
    let root = directory.as_ref();
    match tagged_file(&root.join(format!("en-ud-tag.v2.{name}.txt")), '\t') {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            tagged_file(&root.join(format!("{name}.txt")), '\t')
        }
        result => result,
    }
}

/// Read the extracted CoNLL-2000 split (word, POS, chunk).
pub fn conll2000_chunking(
    directory: impl AsRef<Path>,
    split: Split,
) -> io::Result<impl Iterator<Item = io::Result<TaggedSentence>>> {
    tagged_file(
        &directory
            .as_ref()
            .join(format!("{}.txt", split_name(split))),
        ' ',
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Multi30kSource {
    German,
    English,
}

/// Read aligned German/English captions in the requested direction. Unequal row counts are errors.
pub fn multi30k(
    directory: impl AsRef<Path>,
    split: CorpusSplit,
    source: Multi30kSource,
) -> io::Result<impl Iterator<Item = io::Result<(String, String)>>> {
    let prefix = if split == CorpusSplit::Valid {
        "val"
    } else {
        split.name()
    };
    let open = |language: &str| -> io::Result<_> {
        Ok(BufReader::new(File::open(
            directory.as_ref().join(format!("{prefix}.{language}")),
        )?)
        .lines())
    };
    let mut en = open("en")?;
    let mut de = open("de")?;
    let mut finished = false;
    Ok(std::iter::from_fn(move || {
        if finished {
            return None;
        }
        let result = match (en.next(), de.next()) {
            (None, None) => {
                finished = true;
                return None;
            }
            (Some(Err(e)), _) | (_, Some(Err(e))) => Err(e),
            (Some(Ok(a)), Some(Ok(b))) => Ok(if source == Multi30kSource::English {
                (a, b)
            } else {
                (b, a)
            }),
            _ => Err(invalid(
                "Multi30k English and German files have unequal line counts",
            )),
        };
        finished = result.is_err();
        Some(result)
    }))
}
