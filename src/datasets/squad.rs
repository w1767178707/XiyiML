//! Streaming readers for Stanford SQuAD 1.1 and 2.0 train and dev JSON.
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    pub text: String,
    /// Original zero-based Unicode character offset in the passage.
    pub answer_start: usize,
}

impl Answer {
    /// UTF-8 byte range if the annotation matches this passage exactly.
    pub fn byte_range(&self, context: &str) -> Option<Range<usize>> {
        let start = context
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(context.len()))
            .nth(self.answer_start)?;
        let end = start.checked_add(self.text.len())?;
        (context.get(start..end) == Some(self.text.as_str())).then_some(start..end)
    }
}

#[derive(Debug, Clone)]
pub struct Question {
    pub title: Arc<str>,
    pub context: Arc<str>,
    pub id: String,
    pub question: String,
    pub answers: Vec<Answer>,
    pub is_impossible: bool,
    pub plausible_answers: Vec<Answer>,
}

const ARTICLE_LIMIT: usize = 32 * 1024 * 1024;
struct Json {
    input: BufReader<File>,
    remaining: usize,
}

impl Json {
    fn peek(&mut self) -> io::Result<Option<u8>> {
        Ok(self.input.fill_buf()?.first().copied())
    }

    fn byte(&mut self) -> io::Result<u8> {
        if self.remaining == 0 {
            return Err(invalid("SQuAD JSON object exceeds 32 MiB"));
        }
        let b = self
            .peek()?
            .ok_or_else(|| invalid("unexpected end of SQuAD JSON"))?;
        self.input.consume(1);
        self.remaining -= 1;
        Ok(b)
    }

    fn space(&mut self) -> io::Result<()> {
        while matches!(self.peek()?, Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.byte()?;
        }
        Ok(())
    }

    fn take(&mut self, b: u8) -> io::Result<bool> {
        self.space()?;
        if self.peek()? == Some(b) {
            self.byte()?;
            return Ok(true);
        }
        Ok(false)
    }

    fn expect(&mut self, b: u8) -> io::Result<()> {
        if self.take(b)? {
            Ok(())
        } else {
            Err(invalid("unexpected SQuAD JSON token"))
        }
    }

    fn hex(&mut self) -> io::Result<u32> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = char::from(self.byte()?)
                .to_digit(16)
                .ok_or_else(|| invalid("invalid JSON Unicode escape"))?;
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn string(&mut self) -> io::Result<String> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        loop {
            match self.byte()? {
                b'"' => {
                    return String::from_utf8(out)
                        .map_err(|_| invalid("invalid UTF-8 in JSON string"));
                }
                0..=31 => return Err(invalid("unescaped control character in JSON string")),
                b'\\' => match self.byte()? {
                    b @ (b'"' | b'\\' | b'/') => out.push(b),
                    b'b' => out.push(8),
                    b'f' => out.push(12),
                    b'n' => out.push(10),
                    b'r' => out.push(13),
                    b't' => out.push(9),
                    b'u' => {
                        let mut code = self.hex()?;
                        if (0xd800..=0xdbff).contains(&code) {
                            if self.byte()? != b'\\' || self.byte()? != b'u' {
                                return Err(invalid("unpaired JSON surrogate"));
                            }
                            let low = self.hex()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err(invalid("unpaired JSON surrogate"));
                            }
                            code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                        }
                        let c =
                            char::from_u32(code).ok_or_else(|| invalid("invalid JSON scalar"))?;
                        out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                    _ => return Err(invalid("invalid JSON escape")),
                },
                b => out.push(b),
            }
        }
    }

    fn uint(&mut self) -> io::Result<usize> {
        self.space()?;
        let first = self.byte()?;
        if !first.is_ascii_digit() {
            return Err(invalid("expected unsigned answer_start"));
        }
        let mut value = usize::from(first - b'0');
        while self.peek()?.is_some_and(|b| b.is_ascii_digit()) {
            if first == b'0' {
                return Err(invalid("leading zero in answer_start"));
            }
            let digit = usize::from(self.byte()? - b'0');
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or_else(|| invalid("answer_start overflow"))?;
        }
        Ok(value)
    }

    fn boolean(&mut self) -> io::Result<bool> {
        self.space()?;
        let (value, rest): (_, &[u8]) = match self.byte()? {
            b't' => (true, b"rue"),
            b'f' => (false, b"alse"),
            _ => return Err(invalid("expected boolean")),
        };
        for &b in rest {
            if self.byte()? != b {
                return Err(invalid("invalid JSON boolean"));
            }
        }
        Ok(value)
    }

    fn fields(&mut self, mut f: impl FnMut(&mut Self, &str) -> io::Result<()>) -> io::Result<()> {
        self.expect(b'{')?;
        if self.take(b'}')? {
            return Ok(());
        }
        let mut keys = Vec::new();
        loop {
            let key = self.string()?;
            if keys.contains(&key) {
                return Err(invalid("duplicate SQuAD field"));
            }
            self.expect(b':')?;
            f(self, &key)?;
            keys.push(key);
            if self.take(b'}')? {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }

    fn list<T>(&mut self, mut f: impl FnMut(&mut Self) -> io::Result<T>) -> io::Result<Vec<T>> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        if self.take(b']')? {
            return Ok(values);
        }
        loop {
            values.push(f(self)?);
            if self.take(b']')? {
                return Ok(values);
            }
            self.expect(b',')?;
        }
    }
}

fn required<T>(value: Option<T>, name: &str) -> io::Result<T> {
    value.ok_or_else(|| invalid(&format!("missing SQuAD field {name}")))
}

fn answer(json: &mut Json) -> io::Result<Answer> {
    let (mut text, mut start) = (None, None);
    json.fields(|j, k| {
        match k {
            "text" => text = Some(j.string()?),
            "answer_start" => start = Some(j.uint()?),
            _ => return Err(invalid("unknown SQuAD answer field")),
        };
        Ok(())
    })?;
    Ok(Answer {
        text: required(text, "text")?,
        answer_start: required(start, "answer_start")?,
    })
}

struct RawQuestion {
    id: String,
    question: String,
    answers: Vec<Answer>,
    impossible: bool,
    plausible: Vec<Answer>,
}

fn question(json: &mut Json) -> io::Result<RawQuestion> {
    let (mut id, mut question, mut answers) = (None, None, None);
    let (mut impossible, mut plausible) = (false, Vec::new());
    json.fields(|j, k| {
        match k {
            "id" => id = Some(j.string()?),
            "question" => question = Some(j.string()?),
            "answers" => answers = Some(j.list(answer)?),
            "is_impossible" => impossible = j.boolean()?,
            "plausible_answers" => plausible = j.list(answer)?,
            _ => return Err(invalid("unknown SQuAD question field")),
        };
        Ok(())
    })?;
    Ok(RawQuestion {
        id: required(id, "id")?,
        question: required(question, "question")?,
        answers: required(answers, "answers")?,
        impossible,
        plausible,
    })
}

fn paragraph(json: &mut Json) -> io::Result<(Arc<str>, Vec<RawQuestion>)> {
    let (mut context, mut qas) = (None, None);
    json.fields(|j, k| {
        match k {
            "context" => context = Some(j.string()?.into()),
            "qas" => qas = Some(j.list(question)?),
            _ => return Err(invalid("unknown SQuAD paragraph field")),
        };
        Ok(())
    })?;
    Ok((required(context, "context")?, required(qas, "qas")?))
}

fn article(json: &mut Json) -> io::Result<Vec<Question>> {
    let mut title: Option<Arc<str>> = None;
    let mut paragraphs = None;
    json.fields(|j, k| {
        match k {
            "title" => title = Some(j.string()?.into()),
            "paragraphs" => paragraphs = Some(j.list(paragraph)?),
            _ => return Err(invalid("unknown SQuAD article field")),
        };
        Ok(())
    })?;
    let title = required(title, "title")?;
    let mut records = Vec::new();
    for (context, questions) in required(paragraphs, "paragraphs")? {
        records.extend(questions.into_iter().map(|q| Question {
            title: Arc::clone(&title),
            context: Arc::clone(&context),
            id: q.id,
            question: q.question,
            answers: q.answers,
            is_impossible: q.impossible,
            plausible_answers: q.plausible,
        }));
    }
    Ok(records)
}

/// Read an official train-v1.1.json, dev-v1.1.json, train-v2.0.json or dev-v2.0.json
/// file at any path. Parses one article at a time (up to 32 MiB of JSON per article).
/// Unanswerable examples keep their empty answers and separate plausible_answers.
pub fn squad(path: impl AsRef<Path>) -> io::Result<impl Iterator<Item = io::Result<Question>>> {
    let mut json = Json {
        input: BufReader::new(File::open(path)?),
        remaining: ARTICLE_LIMIT,
    };
    json.expect(b'{')?;
    let mut version = false;
    loop {
        let key = json.string()?;
        json.expect(b':')?;
        match key.as_str() {
            "version" if !version => {
                json.string()?;
                version = true;
            }
            "data" => {
                json.expect(b'[')?;
                break;
            }
            _ => return Err(invalid("unknown or duplicate SQuAD root field")),
        }
        json.expect(b',')?;
    }
    let mut first = true;
    let mut done = false;
    let mut pending = Vec::new().into_iter();
    Ok(std::iter::from_fn(move || {
        if done {
            return None;
        }
        let next = (|| -> io::Result<Option<Question>> {
            loop {
                if let Some(q) = pending.next() {
                    return Ok(Some(q));
                }
                json.remaining = ARTICLE_LIMIT;
                if json.take(b']')? {
                    if json.take(b',')? {
                        if version || json.string()? != "version" {
                            return Err(invalid("unknown or duplicate SQuAD root field"));
                        }
                        json.expect(b':')?;
                        json.string()?;
                    }
                    json.expect(b'}')?;
                    json.space()?;
                    if json.peek()?.is_some() {
                        return Err(invalid("trailing bytes after SQuAD JSON"));
                    }
                    return Ok(None);
                }
                if !first {
                    json.expect(b',')?;
                }
                first = false;
                pending = article(&mut json)?.into_iter();
            }
        })();
        match next {
            Ok(Some(q)) => Some(Ok(q)),
            Ok(None) => {
                done = true;
                None
            }
            Err(e) => {
                done = true;
                Some(Err(e))
            }
        }
    }))
}
