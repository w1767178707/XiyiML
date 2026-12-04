//! A schema-specific JSON parser. It never evaluates code or recurses over
//! arbitrary JSON, and all collections have explicit resource bounds.
use super::*;
use std::fmt::Write as _;

pub(super) fn quoted(out: &mut String, value: &str, limit: usize) -> Result<()> {
    let required = value.chars().try_fold(2usize, |n, c| {
        let width = match c {
            '"' | '\\' | '\n' | '\r' | '\t' | '\u{0008}' | '\u{000c}' => 2,
            c if c < '\u{0020}' => 6,
            c => c.len_utf8(),
        };
        n.checked_add(width)
            .ok_or_else(|| invalid("JSON string size overflow"))
    })?;
    if out.len().checked_add(required).is_none_or(|n| n > limit) {
        return Err(invalid("header exceeds limit"));
    }
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            c if c < '\u{0020}' => {
                write!(out, "\\u{:04x}", c as u32).expect("string writer");
            }
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}
struct Parser<'a> {
    text: &'a str,
    at: usize,
    limits: SafeTensorLimits,
}
impl Parser<'_> {
    fn byte(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }
    fn whitespace(&mut self) {
        while self
            .byte()
            .is_some_and(|b| matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        {
            self.at += 1;
        }
    }
    fn take(&mut self, byte: u8) -> bool {
        self.whitespace();
        if self.byte() == Some(byte) {
            self.at += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, byte: u8) -> Result<()> {
        if self.take(byte) {
            Ok(())
        } else {
            Err(invalid("unexpected JSON token"))
        }
    }
    fn string(&mut self, max: usize) -> Result<String> {
        self.expect(b'"')?;
        let mut value = String::new();
        loop {
            let byte = self
                .byte()
                .ok_or_else(|| invalid("unterminated JSON string"))?;
            self.at += 1;
            match byte {
                b'"' => return Ok(value),
                b'\\' => {
                    let escape = self
                        .byte()
                        .ok_or_else(|| invalid("truncated JSON escape"))?;
                    self.at += 1;
                    match escape {
                        b'"' => value.push('"'),
                        b'\\' => value.push('\\'),
                        b'/' => value.push('/'),
                        b'b' => value.push('\u{0008}'),
                        b'f' => value.push('\u{000c}'),
                        b'n' => value.push('\n'),
                        b'r' => value.push('\r'),
                        b't' => value.push('\t'),
                        b'u' => {
                            let high = self.hex4()?;
                            let code = if (0xd800..=0xdbff).contains(&high) {
                                if self.text.as_bytes().get(self.at..self.at + 2) != Some(b"\\u") {
                                    return Err(invalid("unpaired Unicode surrogate"));
                                }
                                self.at += 2;
                                let low = self.hex4()?;
                                if !(0xdc00..=0xdfff).contains(&low) {
                                    return Err(invalid("unpaired Unicode surrogate"));
                                }
                                0x10000
                                    + (u32::from(high) - 0xd800) * 1024
                                    + (u32::from(low) - 0xdc00)
                            } else {
                                u32::from(high)
                            };
                            value.push(
                                char::from_u32(code)
                                    .ok_or_else(|| invalid("invalid Unicode scalar"))?,
                            );
                        }
                        _ => return Err(invalid("invalid JSON escape")),
                    }
                }
                0..=0x1f => return Err(invalid("unescaped control in JSON string")),
                0x20..=0x7f => value.push(char::from(byte)),
                _ => {
                    self.at -= 1;
                    let c = self.text[self.at..]
                        .chars()
                        .next()
                        .expect("validated UTF-8 character");
                    self.at += c.len_utf8();
                    value.push(c);
                }
            }
            if value.len() > max {
                return Err(invalid("JSON string exceeds limit"));
            }
        }
    }
    fn hex4(&mut self) -> Result<u16> {
        let mut code = 0;
        for _ in 0..4 {
            let b = self
                .byte()
                .ok_or_else(|| invalid("truncated Unicode escape"))?;
            self.at += 1;
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(invalid("invalid Unicode hex digit")),
            };
            code = code * 16 + u16::from(digit);
        }
        Ok(code)
    }
    fn integer(&mut self) -> Result<usize> {
        self.whitespace();
        let start = self.at;
        let mut value = 0usize;
        while let Some(b @ b'0'..=b'9') = self.byte() {
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(usize::from(b - b'0')))
                .ok_or_else(|| invalid("JSON integer overflow"))?;
            self.at += 1;
        }
        if self.at == start || (self.at - start > 1 && self.text.as_bytes()[start] == b'0') {
            return Err(invalid("expected canonical unsigned JSON integer"));
        }
        Ok(value)
    }
    fn numbers(&mut self, max: usize) -> Result<Vec<usize>> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        if self.take(b']') {
            return Ok(values);
        }
        loop {
            if values.len() == max {
                return Err(invalid("JSON integer array exceeds limit"));
            }
            values.push(self.integer()?);
            if self.take(b']') {
                return Ok(values);
            }
            self.expect(b',')?;
        }
    }
    fn info(&mut self) -> Result<TensorInfo> {
        self.expect(b'{')?;
        let mut keys = BTreeSet::new();
        let (mut dtype, mut shape, mut offsets) = (None, None, None);
        loop {
            let key = self.string(32)?;
            if !keys.insert(key.clone()) {
                return Err(invalid("duplicate tensor field"));
            }
            self.expect(b':')?;
            match key.as_str() {
                "dtype" => dtype = Some(parse_dtype(&self.string(32)?)?),
                "shape" => shape = Some(self.numbers(self.limits.max_rank)?),
                "data_offsets" => offsets = Some(self.numbers(2)?),
                _ => return Err(invalid("unknown tensor field")),
            }
            if self.take(b'}') {
                break;
            }
            self.expect(b',')?;
        }
        let offsets = offsets
            .filter(|v| v.len() == 2)
            .ok_or_else(|| invalid("tensor requires two data offsets"))?;
        Ok(TensorInfo {
            dtype: dtype.ok_or_else(|| invalid("missing dtype"))?,
            shape: shape.ok_or_else(|| invalid("missing shape"))?,
            begin: offsets[0],
            end: offsets[1],
        })
    }
    fn metadata(&mut self) -> Result<BTreeMap<String, String>> {
        self.expect(b'{')?;
        let mut out = BTreeMap::new();
        if self.take(b'}') {
            return Ok(out);
        }
        let mut count = 0usize;
        loop {
            if out.len() == self.limits.max_metadata_entries {
                return Err(invalid("metadata entry limit"));
            }
            let key = self.string(self.limits.max_metadata_bytes)?;
            self.expect(b':')?;
            let value = self.string(self.limits.max_metadata_bytes)?;
            count = count
                .checked_add(key.len())
                .and_then(|v| v.checked_add(value.len()))
                .ok_or_else(|| invalid("metadata overflow"))?;
            if count > self.limits.max_metadata_bytes {
                return Err(invalid("metadata byte limit"));
            }
            if out.insert(key, value).is_some() {
                return Err(invalid("duplicate metadata key"));
            }
            if self.take(b'}') {
                return Ok(out);
            }
            self.expect(b',')?;
        }
    }
}
pub(super) fn parse(
    text: &str,
    limits: SafeTensorLimits,
) -> Result<(BTreeMap<String, TensorInfo>, BTreeMap<String, String>)> {
    let mut parser = Parser {
        text,
        at: 0,
        limits,
    };
    parser.expect(b'{')?;
    let mut infos = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    let mut names = BTreeSet::new();
    if !parser.take(b'}') {
        loop {
            // The reserved key is accepted even with a zero tensor-name limit.
            let name = parser.string(limits.max_name_bytes.max(12))?;
            if name != "__metadata__" && name.len() > limits.max_name_bytes {
                return Err(invalid("tensor name limit"));
            }
            if !names.insert(name.clone()) {
                return Err(invalid("duplicate top-level key"));
            }
            parser.expect(b':')?;
            if name == "__metadata__" {
                metadata = parser.metadata()?;
            } else {
                if infos.len() == limits.max_tensors {
                    return Err(invalid("tensor count limit"));
                }
                infos.insert(name, parser.info()?);
            }
            if parser.take(b'}') {
                break;
            }
            parser.expect(b',')?;
        }
    }
    parser.whitespace();
    if parser.at != text.len() {
        return Err(invalid("trailing JSON tokens"));
    }
    Ok((infos, metadata))
}
