use crate::{DType, Error, Result, Tensor};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Compression {
    Auto,
    Boolean,
    Uint8,
    Bit,
    Sparse,
    Dense,
}

#[derive(Debug, Clone)]
enum Payload {
    Boolean(Vec<u8>),
    Uint8(Vec<u8>),
    Bit(Vec<u8>),
    Sparse(Vec<usize>),
    Float(Vec<f32>),
    Double(Vec<f64>),
}

/// Detached activation snapshot. Explicit spike codecs reject values outside their domain.
#[derive(Debug, Clone)]
pub struct CompressedActivation {
    shape: Vec<usize>,
    dtype: DType,
    payload: Payload,
}

fn dense(dtype: DType, values: &[f64]) -> Payload {
    if dtype == DType::F64 {
        Payload::Double(values.to_vec())
    } else {
        Payload::Float(values.iter().map(|&x| x as f32).collect())
    }
}

fn encode(values: &[f64], dtype: DType, method: Compression) -> Option<Payload> {
    if method == Compression::Dense {
        return Some(dense(dtype, values));
    }
    let mut binary = true;
    let mut spikes = 0;
    for &x in values {
        if x == 1. {
            spikes += 1;
        } else if x != 0. || x.is_sign_negative() {
            if x != f64::from(x as u8) || x.is_sign_negative() {
                return (method == Compression::Auto).then(|| dense(dtype, values));
            }
            binary = false;
        }
    }
    if !binary && !matches!(method, Compression::Auto | Compression::Uint8) {
        return None;
    }
    let bytes = values.len().div_ceil(8);
    let method = match method {
        Compression::Auto if !binary => Compression::Uint8,
        Compression::Auto if spikes <= bytes.saturating_sub(1) / size_of::<usize>() => {
            Compression::Sparse
        }
        Compression::Auto => Compression::Bit,
        other => other,
    };
    Some(match method {
        Compression::Sparse => {
            let mut indices = Vec::with_capacity(spikes);
            indices.extend(
                values
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &x)| (x == 1.).then_some(i)),
            );
            Payload::Sparse(indices)
        }
        Compression::Boolean => Payload::Boolean(values.iter().map(|&x| x as u8).collect()),
        Compression::Uint8 => Payload::Uint8(values.iter().map(|&x| x as u8).collect()),
        Compression::Bit => Payload::Bit(
            values
                .chunks(8)
                .map(|chunk| {
                    chunk
                        .iter()
                        .enumerate()
                        .fold(0, |byte, (i, &v)| byte | ((v as u8) << i))
                })
                .collect(),
        ),
        Compression::Auto | Compression::Dense => unreachable!(),
    })
}

impl CompressedActivation {
    pub fn compress(tensor: &Tensor, method: Compression) -> Result<Self> {
        if !tensor.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "expected a floating activation".into(),
            ));
        }
        let payload = tensor
            .with_f64_data(|v| encode(v, tensor.dtype(), method))
            .ok_or_else(|| {
                Error::InvalidArgument("lossy activation compression requested".into())
            })?;
        Ok(Self {
            dtype: tensor.dtype(),
            shape: tensor.shape(),
            payload,
        })
    }

    pub(super) fn capture(output: &Tensor, data: &[f64]) -> Self {
        let dtype = output.dtype();
        let payload =
            encode(data, dtype, Compression::Auto).expect("automatic codec has a dense fallback");
        Self {
            shape: output.shape(),
            dtype,
            payload,
        }
    }

    pub fn method(&self) -> Compression {
        match self.payload {
            Payload::Sparse(_) => Compression::Sparse,
            Payload::Bit(_) => Compression::Bit,
            Payload::Boolean(_) => Compression::Boolean,
            Payload::Uint8(_) => Compression::Uint8,
            Payload::Float(_) | Payload::Double(_) => Compression::Dense,
        }
    }

    pub fn payload_bytes(&self) -> usize {
        match &self.payload {
            Payload::Sparse(v) => size_of_val(v.as_slice()),
            Payload::Bit(v) | Payload::Boolean(v) | Payload::Uint8(v) => v.len(),
            Payload::Float(v) => size_of_val(v.as_slice()),
            Payload::Double(v) => size_of_val(v.as_slice()),
        }
    }

    fn values(&self) -> impl Iterator<Item = f64> + '_ {
        let mut cursor = 0;
        (0..self.shape.iter().product()).map(move |i| match &self.payload {
            Payload::Sparse(v) => {
                let present = v.get(cursor) == Some(&i);
                cursor += usize::from(present);
                f64::from(present)
            }
            Payload::Bit(v) => f64::from((v[i >> 3] >> (i & 7)) & 1),
            Payload::Boolean(v) | Payload::Uint8(v) => f64::from(v[i]),
            Payload::Float(v) => f64::from(v[i]),
            Payload::Double(v) => v[i],
        })
    }

    pub(super) fn matches(&self, values: &[f64]) -> bool {
        self.values()
            .zip(values)
            .all(|(a, &b)| a == b || (a.is_nan() && b.is_nan()))
    }

    pub fn decompress(&self) -> Result<Tensor> {
        Tensor::new_with_dtype(self.values().collect(), self.shape.clone(), self.dtype)
    }
}
