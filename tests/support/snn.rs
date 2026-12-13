use std::collections::BTreeMap;
use xiyiml::{DType, Result, Tensor};

pub(super) fn fixture(text: &'static str) -> BTreeMap<&'static str, Vec<Vec<f64>>> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split('\t');
            let name = fields.next().unwrap();
            let tensors = fields
                .map(|field| field.split(',').map(|v| v.parse().unwrap()).collect())
                .collect();
            (name, tensors)
        })
        .collect()
}

pub(super) fn tensor(data: &[f64], shape: &[usize], dtype: DType, grad: bool) -> Result<Tensor> {
    let t = Tensor::from_slice(data, shape)?.to_dtype(dtype)?;
    t.set_requires_grad(grad)?;
    Ok(t)
}
