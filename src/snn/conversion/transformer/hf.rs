//! Weight reader shared by the offline Hugging Face importers.
use super::invalid;
use crate::{DType, Result, Tensor, nn::Linear};
use xiyiml_cpu_ann::safetensors::SafeTensorFile;

pub(super) fn field<T: std::str::FromStr>(value: Option<&str>) -> Result<T> {
    value
        .and_then(|x| x.parse().ok())
        .ok_or_else(|| invalid("invalid Hugging Face model metadata"))
}

pub(super) struct Weights {
    file: SafeTensorFile,
    dtype: DType,
}

impl Weights {
    pub(super) fn new(file: SafeTensorFile) -> Result<Self> {
        let first = file
            .tensors()
            .values()
            .next()
            .ok_or_else(|| invalid("empty model"))?;
        let dtype = match first.dtype {
            DType::F32 | DType::F64 => first.dtype,
            DType::F16 | DType::BF16 => DType::F32,
            _ => return Err(invalid("expected floating point model weights")),
        };
        if file
            .tensors()
            .values()
            .any(|info| info.dtype != first.dtype)
        {
            return Err(invalid("expected one uniform weight dtype"));
        }
        Ok(Self { file, dtype })
    }
    pub(super) fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        if self
            .file
            .tensors()
            .get(name)
            .is_none_or(|t| t.shape != shape)
        {
            return Err(invalid(&format!("missing or incompatible weight {name}")));
        }
        let t = self.file.read_tensor(name)?.to_dtype(self.dtype)?;
        t.set_requires_grad(true)?;
        Ok(t)
    }
    pub(super) fn checked(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let t = self.tensor(name, shape)?;
        if !t.cpu_read(
            |x| x.iter().all(|v| v.is_finite()),
            |x| x.iter().all(|v| v.is_finite()),
        )? {
            return Err(invalid(&format!("non-finite weight {name}")));
        }
        Ok(t)
    }
    pub(super) fn linear(
        &mut self,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Linear> {
        Linear::from_weights(
            self.tensor(&format!("{name}.weight"), &[output, input])?,
            if bias {
                Some(self.tensor(&format!("{name}.bias"), &[output])?)
            } else {
                None
            },
        )
    }
}
