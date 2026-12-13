use super::{MAX, Result, bad};

pub(super) fn header(desc: &str, dims: &[usize], size: usize) -> Result<Vec<u8>> {
    if size > MAX {
        return Err(bad());
    }
    let shape = dims
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let shape = if dims.len() == 1 {
        format!("{shape},")
    } else {
        shape
    };
    let text = format!("{{'descr': '{desc}', 'fortran_order': False, 'shape': ({shape}), }}");
    let total = (11 + text.len()).next_multiple_of(64);
    let mut out = Vec::with_capacity(total + size);
    out.extend(b"\x93NUMPY\x01\x00");
    out.extend(((total - 10) as u16).to_le_bytes());
    out.extend(text.as_bytes());
    out.resize(total - 1, b' ');
    out.push(b'\n');
    Ok(out)
}

struct Parser<'a>(&'a str);
impl<'a> Parser<'a> {
    fn eat(&mut self, c: char) -> bool {
        self.0 = self.0.trim_start();
        if let Some(s) = self.0.strip_prefix(c) {
            self.0 = s;
            true
        } else {
            false
        }
    }
    fn need(&mut self, c: char) -> Result<()> {
        if self.eat(c) { Ok(()) } else { Err(bad()) }
    }
    fn quoted(&mut self) -> Result<&'a str> {
        let q = if self.eat('\'') {
            '\''
        } else {
            self.need('"')?;
            '"'
        };
        let (s, rest) = self.0.split_once(q).ok_or_else(bad)?;
        self.0 = rest;
        Ok(s)
    }
    fn shape(&mut self) -> Result<Vec<usize>> {
        self.need('(')?;
        let mut dims = Vec::new();
        while !self.eat(')') {
            if dims.len() >= 32 {
                return Err(bad());
            }
            let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
            let value = self.0[..n].parse::<usize>().map_err(|_| bad())?;
            if value > MAX {
                return Err(bad());
            }
            dims.push(value);
            self.0 = &self.0[n..];
            if !self.eat(',') {
                self.need(')')?;
                break;
            }
        }
        Ok(dims)
    }
    fn fields(&mut self) -> Result<Vec<(&'a str, Scalar)>> {
        if !self.eat('[') {
            return Ok(vec![("", Scalar::parse(self.quoted()?)?)]);
        }
        let mut fields = Vec::new();
        while !self.eat(']') {
            self.need('(')?;
            let name = self.quoted()?;
            if name.is_empty() || fields.len() >= 16 || fields.iter().any(|&(s, _)| s == name) {
                return Err(bad());
            }
            self.need(',')?;
            fields.push((name, Scalar::parse(self.quoted()?)?));
            self.need(')')?;
            if !self.eat(',') {
                self.need(']')?;
                break;
            }
        }
        if fields.is_empty() {
            return Err(bad());
        }
        Ok(fields)
    }
}
#[derive(Clone, Copy)]
struct Scalar {
    kind: u8,
    width: usize,
    big: bool,
}
impl Scalar {
    fn parse(desc: &str) -> Result<Self> {
        let [order, kind, n] = *desc.as_bytes() else {
            return Err(bad());
        };
        if !matches!(order, b'<' | b'>' | b'=' | b'|')
            || (!matches!(n, b'1' | b'2' | b'4' | b'8'))
            || (order == b'|' && n != b'1')
            || !matches!(
                (kind, n),
                (b'u' | b'i', _) | (b'b', b'1') | (b'f', b'2' | b'4' | b'8')
            )
        {
            return Err(bad());
        }
        Ok(Self {
            kind,
            width: usize::from(n - b'0'),
            big: order == b'>' || (order == b'=' && cfg!(target_endian = "big")),
        })
    }
    fn read(self, b: &[u8]) -> Value {
        let mut bytes = [0; 8];
        bytes[..b.len()].copy_from_slice(b);
        if self.big {
            bytes[..b.len()].reverse();
        }
        let raw = u64::from_le_bytes(bytes);
        match self.kind {
            b'f' => Value::Float(match self.width {
                2 => crate::dtype::half::decode(raw as u16, false),
                4 => f32::from_bits(raw as u32) as f64,
                _ => f64::from_bits(raw),
            }),
            b'i' => {
                let shift = 64 - self.width * 8;
                Value::Signed(((raw << shift) as i64) >> shift)
            }
            b'b' => Value::Unsigned(u64::from(raw != 0)),
            _ => Value::Unsigned(raw),
        }
    }
}
pub(super) enum Value {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}
impl Value {
    pub fn number(self) -> f64 {
        match self {
            Self::Float(v) => v,
            Self::Signed(v) => v as f64,
            Self::Unsigned(v) => v as f64,
        }
    }
    pub fn index(self) -> Result<u64> {
        match self {
            Self::Unsigned(v) => Ok(v),
            Self::Signed(v) => u64::try_from(v).map_err(|_| bad()),
            Self::Float(v) if v >= 0. && v < u64::MAX as f64 && v.fract() == 0. => Ok(v as u64),
            _ => Err(bad()),
        }
    }
}

pub(super) struct Array<'a> {
    pub dims: Vec<usize>,
    pub count: usize,
    fields: Vec<(&'a str, Scalar)>,
    fortran: bool,
    raw: &'a [u8],
    stride: usize,
}
impl<'a> Array<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if !bytes.starts_with(b"\x93NUMPY")
            || bytes.len() < 12
            || bytes[7] != 0
            || bytes.len() > MAX
        {
            return Err(bad());
        }
        let (start, size) = match bytes[6] {
            1 => (
                10,
                u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize,
            ),
            2 | 3 => (
                12,
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            ),
            _ => return Err(bad()),
        };
        if size > 65536 || start + size > bytes.len() || bytes[start + size - 1] != b'\n' {
            return Err(bad());
        }
        let mut s = Parser(std::str::from_utf8(&bytes[start..start + size]).map_err(|_| bad())?);
        s.need('{')?;
        let (mut shape, mut fields, mut order) = (None, None, None);
        while !s.eat('}') {
            let key = s.quoted()?;
            s.need(':')?;
            match key {
                "descr" if fields.is_none() => fields = Some(s.fields()?),
                "shape" if shape.is_none() => shape = Some(s.shape()?),
                "fortran_order" if order.is_none() => {
                    s.0 = s.0.trim_start();
                    if let Some(rest) = s.0.strip_prefix("False") {
                        order = Some(false);
                        s.0 = rest;
                    } else if let Some(rest) = s.0.strip_prefix("True") {
                        order = Some(true);
                        s.0 = rest;
                    } else {
                        return Err(bad());
                    }
                }
                _ => return Err(bad()),
            }
            if !s.eat(',') {
                s.need('}')?;
                break;
            }
        }
        let dims = shape.ok_or_else(bad)?;
        let fields = fields.ok_or_else(bad)?;
        let fortran = order.ok_or_else(bad)? && dims.len() > 1;
        let count = dims
            .iter()
            .try_fold(1usize, |v, &n| v.checked_mul(n))
            .ok_or_else(bad)?;
        let stride = fields.iter().map(|(_, s)| s.width).sum();
        let raw = &bytes[start + size..];
        if !s.0.trim().is_empty() || count.checked_mul(stride) != Some(raw.len()) || count > MAX / 8
        {
            return Err(bad());
        }
        Ok(Self {
            dims,
            count,
            fields,
            fortran,
            raw,
            stride,
        })
    }
    pub fn field(&self, name: &str) -> Result<Column<'_>> {
        let mut offset = 0;
        for &(key, kind) in &self.fields {
            if key == name {
                return Ok(Column {
                    array: self,
                    offset,
                    kind,
                });
            }
            offset += kind.width;
        }
        Err(bad())
    }
}
pub(super) struct Column<'a> {
    array: &'a Array<'a>,
    offset: usize,
    kind: Scalar,
}
impl Column<'_> {
    pub fn get(&self, i: usize) -> Value {
        let mut index = i;
        if self.array.fortran {
            let mut n = i;
            index = 0;
            for &d in self.array.dims.iter().rev() {
                index = index * d + n % d;
                n /= d;
            }
        }
        let first = index * self.array.stride + self.offset;
        self.kind
            .read(&self.array.raw[first..first + self.kind.width])
    }
}
