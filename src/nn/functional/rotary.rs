use crate::{Error, Result, Tensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryLayout {
    Interleaved,
    SplitHalf,
}

/// Rotate the first 2×R features. Cosine and sine end in R and their leading
/// dimensions broadcast to the input, e.g. `[S,R]` for `[B,H,S,D]`.
pub fn rotary_embedding(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    layout: RotaryLayout,
) -> Result<Tensor> {
    let shape = x.shape();
    let table = cos.shape();
    if !x.dtype().is_floating()
        || cos.dtype() != x.dtype()
        || sin.dtype() != x.dtype()
        || table != sin.shape()
        || table.is_empty()
        || table.len() > shape.len()
    {
        return Err(Error::InvalidArgument(
            "RoPE requires compatible floating input and frequency tables".into(),
        ));
    }
    let axis = shape.len() - 1;
    let pairs = table[table.len() - 1];
    let width = pairs
        .checked_mul(2)
        .filter(|&d| d > 0 && d <= shape[axis])
        .ok_or_else(|| Error::InvalidShape("rotary width must be positive and fit input".into()))?;
    if table[..table.len() - 1]
        .iter()
        .zip(&shape[shape.len() - table.len()..axis])
        .any(|(&a, &b)| a != 1 && a != b)
    {
        return Err(Error::InvalidShape(
            "rotary table cannot broadcast to input".into(),
        ));
    }
    let prefix = x.narrow(axis, 0, width)?;
    let (a, b) = match layout {
        RotaryLayout::SplitHalf => (
            prefix.narrow(axis, 0, pairs)?,
            prefix.narrow(axis, pairs, pairs)?,
        ),
        RotaryLayout::Interleaved => {
            let mut axes = shape[..axis].to_vec();
            axes.extend([pairs, 2]);
            let grouped = prefix.reshape(&axes)?;
            (grouped.select(-1, 0)?, grouped.select(-1, 1)?)
        }
    };
    let first = a.mul(cos)?.sub(&b.mul(sin)?)?;
    let second = b.mul(cos)?.add(&a.mul(sin)?)?;
    let rotated = match layout {
        RotaryLayout::SplitHalf => Tensor::concat(&[first, second], axis)?,
        RotaryLayout::Interleaved => {
            Tensor::stack(&[first, second], axis + 1)?.reshape(&prefix.shape())?
        }
    };
    if width == shape[axis] {
        Ok(rotated)
    } else {
        Tensor::concat(
            &[rotated, x.narrow(axis, width, shape[axis] - width)?],
            axis,
        )
    }
}
