//! Parallel TED transcripts in the original extracted IWSLT train.tags and evaluation XML files.
use super::invalid;
use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edition {
    Iwslt2016,
    Iwslt2017,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    Train,
    Dev2010,
    Test2010,
    Test2011,
    Test2012,
    Test2013,
    Test2014,
}

impl Set {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Dev2010 => "dev2010",
            Self::Test2010 => "tst2010",
            Self::Test2011 => "tst2011",
            Self::Test2012 => "tst2012",
            Self::Test2013 => "tst2013",
            Self::Test2014 => "tst2014",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Segment {
    doc: Option<String>,
    id: Option<String>,
    text: String,
}

type Segments = Box<dyn Iterator<Item = io::Result<Segment>>>;

fn tags(path: &Path) -> io::Result<Segments> {
    let mut talk = None;
    let metadata = [
        "<url",
        "<keywords",
        "<talkid",
        "<description",
        "<reviewer",
        "<translator",
        "<title",
        "<speaker",
        "<doc",
        "</doc",
    ];
    let lines = BufReader::new(File::open(path)?).lines();
    Ok(Box::new(lines.filter_map(move |line| {
        let line = match line {
            Ok(line) => line,
            Err(e) => return Some(Err(e)),
        };
        let s = line.trim();
        if let Some(id) = s
            .strip_prefix("<talkid>")
            .and_then(|s| s.strip_suffix("</talkid>"))
        {
            talk = Some(id.trim().to_owned());
        }
        if metadata.iter().any(|tag| s.contains(tag)) {
            return None;
        }
        Some(Ok(Segment {
            doc: talk.clone(),
            id: None,
            text: format!("{s}\n"),
        }))
    })))
}

fn unescape(text: &str) -> io::Result<String> {
    let mut rest = text;
    let mut result = String::with_capacity(rest.len());
    while let Some((before, after)) = rest.split_once('&') {
        result.push_str(before);
        let (entity, end) = after
            .split_once(';')
            .ok_or_else(|| invalid("unfinished XML entity"))?;
        let value = match entity {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "quot" => '"',
            "apos" => '\'',
            number if number.starts_with('#') => {
                let n = if let Some(hex) = number.strip_prefix("#x") {
                    u32::from_str_radix(hex, 16)
                } else {
                    number[1..].parse()
                };
                n.ok()
                    .and_then(char::from_u32)
                    .filter(|c| {
                        matches!(*c, '\t' | '\n' | '\r')
                            || *c >= ' ' && *c != '\u{fffe}' && *c != '\u{ffff}'
                    })
                    .ok_or_else(|| invalid("invalid XML character reference"))?
            }
            _ => return Err(invalid(format!("unsupported XML entity &{entity};"))),
        };
        result.push(value);
        rest = end;
    }
    result.push_str(rest);
    Ok(result)
}

fn tag_end(s: &str) -> io::Result<usize> {
    let mut quote = None;
    for (offset, b) in s.bytes().enumerate() {
        match (quote, b) {
            (None, b'>') => return Ok(offset),
            (None, b'\'' | b'"') => quote = Some(b),
            (Some(q), _) if q == b => quote = None,
            _ => {}
        }
    }
    Err(invalid("unterminated XML tag"))
}

fn attribute(mut attributes: &str, key: &str) -> io::Result<Option<String>> {
    let mut found = None;
    while !attributes.trim().is_empty() {
        let (name, rest) = attributes
            .split_once('=')
            .ok_or_else(|| invalid("invalid XML attribute"))?;
        let rest = rest.trim_start();
        let quote = rest
            .chars()
            .next()
            .filter(|c| *c == '"' || *c == '\'')
            .ok_or_else(|| invalid("unquoted XML attribute"))?;
        let (value, end) = rest[1..]
            .split_once(quote)
            .ok_or_else(|| invalid("unfinished XML attribute"))?;
        if name.trim() == key {
            if found.is_some() {
                return Err(invalid(format!("duplicate XML attribute {key}")));
            }
            found = Some(unescape(value)?);
        }
        attributes = end;
    }
    Ok(found)
}

// Evaluation sets are small XML documents. Parse complete records before yielding aligned segments.
fn xml(path: &Path) -> io::Result<Segments> {
    let input = fs::read_to_string(path)?
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let mut rest = input.trim_start_matches('\u{feff}');
    let mut stack = Vec::new();
    let mut segment: Option<Segment> = None;
    let mut doc = None;
    let mut result = Vec::new();
    let mut root_seen = false;
    while !rest.is_empty() {
        let (text, after) = rest.split_once('<').unwrap_or((rest, ""));
        if let Some(seg) = &mut segment {
            seg.text.push_str(&unescape(text)?);
        } else if stack.is_empty() && !text.trim().is_empty() {
            return Err(invalid("text outside XML root"));
        }
        if after.is_empty() {
            if rest.ends_with('<') {
                return Err(invalid("unfinished XML markup"));
            }
            break;
        }
        if let Some(comment) = after.strip_prefix("!--") {
            rest = comment
                .split_once("-->")
                .ok_or_else(|| invalid("unfinished XML comment"))?
                .1;
            continue;
        }
        if let Some(cdata) = after.strip_prefix("![CDATA[") {
            let (value, end) = cdata
                .split_once("]]>")
                .ok_or_else(|| invalid("unfinished CDATA"))?;
            if let Some(seg) = &mut segment {
                seg.text.push_str(value);
            }
            rest = end;
            continue;
        }
        if let Some(pi) = after.strip_prefix('?') {
            rest = pi
                .split_once("?>")
                .ok_or_else(|| invalid("unfinished XML instruction"))?
                .1;
            continue;
        }
        let end = tag_end(after)?;
        let tag = after[..end].trim();
        rest = &after[end + 1..];
        if tag.starts_with("!DOCTYPE ") && !tag.contains('[') {
            continue;
        }
        if tag.starts_with('!') {
            return Err(invalid("unsupported XML declaration"));
        }
        if let Some(close) = tag.strip_prefix('/') {
            if stack.pop() != Some(close) {
                return Err(invalid("mismatched XML end tag"));
            }
            match close {
                "seg" => {
                    let mut seg = segment
                        .take()
                        .ok_or_else(|| invalid("unexpected segment end"))?;
                    seg.text = format!("{}\n", seg.text.trim());
                    result.push(seg);
                }
                "doc" => doc = None,
                _ => {}
            }
            continue;
        }
        if segment.is_some() {
            return Err(invalid("nested XML markup in IWSLT segment"));
        }
        let empty = tag.ends_with('/');
        let tag = tag.trim_end_matches('/').trim_end();
        let (name, attrs) = tag.split_once(char::is_whitespace).unwrap_or((tag, ""));
        if name.is_empty() {
            return Err(invalid("empty XML tag"));
        }
        if stack.is_empty() {
            if root_seen {
                return Err(invalid("multiple XML roots"));
            }
            root_seen = true;
        }
        match name {
            "doc" if !empty => doc = attribute(attrs, "docid")?,
            "seg" => {
                if stack.last() != Some(&"doc") || empty {
                    return Err(invalid(
                        "expected a text segment directly inside an IWSLT doc",
                    ));
                }
                let id =
                    attribute(attrs, "id")?.ok_or_else(|| invalid("IWSLT segment has no id"))?;
                segment = Some(Segment {
                    doc: doc.clone(),
                    id: Some(id),
                    text: String::new(),
                });
            }
            _ => {}
        }
        if !empty {
            stack.push(name);
        }
    }
    if !stack.is_empty() || result.is_empty() {
        return Err(invalid("unfinished or empty IWSLT XML"));
    }
    Ok(Box::new(result.into_iter().map(Ok)))
}

impl Edition {
    /// Supply the directory containing the extracted language-pair files. Each string ends in LF.
    pub fn open<P: AsRef<Path>>(
        self,
        directory: P,
        source: &str,
        target: &str,
        set: Set,
    ) -> io::Result<impl Iterator<Item = io::Result<(String, String)>> + use<P>> {
        let other = if source == "en" { target } else { source };
        let allowed = match self {
            Self::Iwslt2016 => {
                (source == "en" || target == "en")
                    && ["ar", "de", "fr", "cs"].contains(&other)
                    && !(other == "cs" && set == Set::Test2014)
            }
            Self::Iwslt2017 => {
                [source, target]
                    .iter()
                    .all(|lang| ["en", "de", "nl", "ro", "it"].contains(lang))
                    && matches!(set, Set::Train | Set::Dev2010 | Set::Test2010)
            }
        };
        if !allowed || source == target {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unsupported IWSLT edition, language pair or evaluation set",
            ));
        }
        let year = if self == Self::Iwslt2016 { 16 } else { 17 };
        let paths = |a: &str, b: &str| -> [PathBuf; 2] {
            [source, target].map(|language| {
                directory.as_ref().join(if set == Set::Train {
                    format!("train.tags.{a}-{b}.{language}")
                } else {
                    format!("IWSLT{year}.TED.{}.{a}-{b}.{language}.xml", set.name())
                })
            })
        };
        let forward = paths(source, target);
        let [a, b] = if forward[0].try_exists()? || forward[1].try_exists()? {
            forward
        } else {
            paths(target, source)
        };
        let read = if set == Set::Train { tags } else { xml };
        let mut left = read(&a)?;
        let mut right = read(&b)?;
        let mut finished = false;
        Ok(std::iter::from_fn(move || {
            if finished {
                return None;
            }
            let pair = match (left.next(), right.next()) {
                (None, None) => {
                    finished = true;
                    return None;
                }
                (Some(Err(e)), _) | (_, Some(Err(e))) => Err(e),
                (Some(Ok(a)), Some(Ok(b))) if a.doc == b.doc && a.id == b.id => {
                    Ok((a.text, b.text))
                }
                _ => Err(invalid(
                    "unaligned IWSLT talks, segment IDs or record counts",
                )),
            };
            finished = pair.is_err();
            Some(pair)
        }))
    }
}
