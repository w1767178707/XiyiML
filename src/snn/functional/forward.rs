use crate::{Error, Result, Tensor};

fn shape() -> Error {
    Error::InvalidShape("expected a nonempty time axis and compatible frame dimensions".into())
}

// Avoid scattering each frame's gradient into the full sequence.
pub(super) fn visit(
    x: &Tensor,
    axis: usize,
    steps: usize,
    chunk: Option<usize>,
    f: &mut impl FnMut(&Tensor) -> Result<()>,
) -> Result<()> {
    let width = chunk.unwrap_or(1);
    let parts = steps.div_ceil(width);
    if parts > 12 && x.requires_grad() && crate::is_grad_enabled() {
        let mid = parts / 2 * width;
        visit(&x.narrow(axis, 0, mid)?, axis, mid, chunk, f)?;
        visit(
            &x.narrow(axis, mid, steps - mid)?,
            axis,
            steps - mid,
            chunk,
            f,
        )
    } else {
        for t in (0..steps).step_by(width) {
            if chunk.is_some() {
                f(&x.narrow(axis, t, width.min(steps - t))?)?;
            } else {
                f(&x.select(axis as isize, t as isize)?)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn map_frames(
    x: &Tensor,
    axis: usize,
    last: bool,
    mut f: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let &steps = x.shape().get(axis).filter(|&&t| t > 0).ok_or_else(shape)?;
    let mut out = Vec::with_capacity(steps);
    visit(x, axis, steps, None, &mut |frame| {
        out.push(f(frame)?);
        Ok(())
    })?;
    Tensor::stack(&out, if last { out[0].ndim() } else { axis })
}

pub fn multi_step_forward(x: &Tensor, f: impl FnMut(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    map_frames(x, 0, false, f)
}

pub fn t_last_multi_step_forward(
    x: &Tensor,
    f: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    map_frames(x, x.ndim().saturating_sub(1), true, f)
}

/// Apply an independent function per time slice, including functions reducing the batch.
pub fn t_last_seq_to_ann_forward(
    x: &Tensor,
    f: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    t_last_multi_step_forward(x, f)
}

/// Time-last counterpart of seq_to_ann_forward_many. Each returned tensor
/// gets its own trailing time axis, even when outputs have different ranks.
pub fn t_last_seq_to_ann_forward_many(
    x: &Tensor,
    mut f: impl FnMut(&Tensor) -> Result<Vec<Tensor>>,
) -> Result<Vec<Tensor>> {
    let steps = *x.shape().last().filter(|&&n| n > 0).ok_or_else(shape)?;
    let mut outputs = Vec::<Vec<Tensor>>::new();
    visit(x, x.ndim() - 1, steps, None, &mut |frame| {
        let values = f(frame)?;
        if outputs.is_empty() {
            if values.is_empty() {
                return Err(shape());
            }
            outputs.resize_with(values.len(), || Vec::with_capacity(steps));
        }
        if outputs.len() != values.len() {
            return Err(shape());
        }
        for (seq, v) in outputs.iter_mut().zip(values) {
            seq.push(v)
        }
        Ok(())
    })?;
    outputs
        .into_iter()
        .map(|seq| Tensor::stack(&seq, seq[0].ndim()))
        .collect()
}

pub fn chunk_multi_step_forward(
    x: &Tensor,
    chunk: usize,
    mut f: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    super::chunk_forward(x, chunk, None, |a, _| Ok((f(a)?, ())), |s| s).map(|r| r.0)
}

fn leading(x: &Tensor) -> Result<[usize; 2]> {
    match x.shape()[..] {
        [s, b, ..] if s > 0 && b > 0 && s.checked_mul(b).is_some() => Ok([s, b]),
        _ => Err(shape()),
    }
}

fn fold(x: &Tensor, [s, b]: [usize; 2]) -> Result<Tensor> {
    let dims = x.shape();
    if dims.get(..2) != Some(&[s, b]) {
        return Err(shape());
    }
    x.reshape(&[&[s * b], &dims[2..]].concat())
}

fn unfold(y: Tensor, leading: [usize; 2]) -> Result<Tensor> {
    let dims = y.shape();
    if dims.first() != Some(&(leading[0] * leading[1])) {
        return Err(shape());
    }
    y.reshape(&[leading.as_slice(), &dims[1..]].concat())
}

pub fn seq_to_ann_forward(x: &Tensor, f: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let dims = leading(x)?;
    unfold(f(&fold(x, dims)?)?, dims)
}

pub fn seq_to_ann_forward_many(
    inputs: &[Tensor],
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Tensor>> {
    let dims = leading(inputs.first().ok_or_else(shape)?)?;
    let merged = inputs
        .iter()
        .map(|x| fold(x, dims))
        .collect::<Result<Vec<_>>>()?;
    f(&merged)?.into_iter().map(|y| unfold(y, dims)).collect()
}
