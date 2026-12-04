use crate::{Error, Result, Tensor, func::FunctionalState, random::Rng};

pub(crate) fn with_layer_rng(
    state: &FunctionalState<'_>,
    draws: bool,
    f: impl FnOnce(&mut Rng) -> Result<Tensor>,
) -> Result<Tensor> {
    if draws {
        state.with_rng("rng", f)
    } else {
        f(&mut Rng::new(0))
    }
}

fn probability(p: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&p) {
        return Err(Error::InvalidArgument(
            "dropout probability must be in [0,1]".into(),
        ));
    }
    Ok(())
}

/// Inverted elementwise dropout with an explicit reproducible generator.
pub fn dropout(x: &Tensor, p: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    inverted(x, p, training, x.ndim(), rng)
}

fn inverted(
    x: &Tensor,
    p: f64,
    training: bool,
    independent_axes: usize,
    rng: &mut Rng,
) -> Result<Tensor> {
    probability(p)?;
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        return x.scale(0.0);
    }
    let mut shape = x.shape();
    shape[independent_axes..].fill(1);
    let count = super::super::checked_elements(&shape)?;
    let mut next = rng.clone();
    let keep = 1.0 - p;
    let scale = 1.0 / keep;
    let mask = (0..count)
        .map(|_| if next.uniform() < keep { scale } else { 0.0 })
        .collect();
    let y = x.mul(&Tensor::new_with_dtype(mask, shape, x.dtype())?)?;
    *rng = next;
    Ok(y)
}

/// Drop full channels of a `[C,L]` or `[N,C,L]` input.
pub fn dropout1d(x: &Tensor, p: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    if !(2..=3).contains(&x.ndim()) {
        return Err(Error::InvalidShape(
            "dropout1d expects [C,L] or [N,C,L]".into(),
        ));
    }
    inverted(x, p, training, x.ndim() - 1, rng)
}

/// Drop full channels of `[N,C,H,W]`. For rank three, PyTorch's historical
/// Dropout2d convention interprets the axes as `[N,C,L]`.
pub fn dropout2d(x: &Tensor, p: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    if !(3..=4).contains(&x.ndim()) {
        return Err(Error::InvalidShape(
            "dropout2d expects [N,C,L] or [N,C,H,W]".into(),
        ));
    }
    inverted(x, p, training, 2, rng)
}

/// Drop independent channels for `[C,D,H,W]` or `[N,C,D,H,W]`.
pub fn dropout3d(x: &Tensor, p: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    if !(4..=5).contains(&x.ndim()) {
        return Err(Error::InvalidShape(
            "dropout3d expects [C,D,H,W] or [N,C,D,H,W]".into(),
        ));
    }
    inverted(x, p, training, x.ndim() - 3, rng)
}

/// SELU dropout with a separate draw for each element.
pub fn alpha_dropout(x: &Tensor, p: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    alpha(x, p, training, false, rng)
}

/// SELU dropout sharing one draw across all spatial positions per batch/channel.
pub fn feature_alpha_dropout(x: &Tensor, p: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    alpha(x, p, training, true, rng)
}

fn alpha(x: &Tensor, p: f64, training: bool, feature: bool, rng: &mut Rng) -> Result<Tensor> {
    probability(p)?;
    if !x.dtype().is_floating() || feature && x.ndim() < 2 {
        return Err(Error::InvalidShape(
            "alpha dropout needs floating input; feature mode requires rank >= 2".into(),
        ));
    }
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        return x.scale(0.0);
    }
    let mut shape = x.shape();
    if feature {
        shape[2..].fill(1);
    }
    let keep = 1.0 - p;
    let alpha = -1.7580993408473766_f64;
    let scale = 1.0 / (keep * (1.0 + p * alpha * alpha)).sqrt();
    let bias = -scale * alpha * p;
    let mut next = rng.clone();
    let count = super::super::checked_elements(&shape)?;
    let mask = (0..count)
        .map(|_| f64::from(next.uniform() < keep))
        .collect();
    let mask = Tensor::new_with_dtype(mask, shape, x.dtype())?;
    let dropped = mask.neg()?.add_scalar(1.0)?.scale(alpha)?;
    let y = x
        .mul(&mask)?
        .add(&dropped)?
        .scale(scale)?
        .add_scalar(bias)?;
    *rng = next;
    Ok(y)
}

/// Randomized leaky ReLU. Each nonpositive element draws its own training
/// slope. Evaluation uses the arithmetic mean of the bounds.
pub fn rrelu(x: &Tensor, lower: f64, upper: f64, training: bool, rng: &mut Rng) -> Result<Tensor> {
    if !x.dtype().is_floating()
        || !lower.is_finite()
        || !upper.is_finite()
        || lower < 0.0
        || lower > upper
    {
        return Err(Error::InvalidArgument(
            "RReLU needs floating input and finite, ordered, nonnegative bounds".into(),
        ));
    }
    let mut next = rng.clone();
    let slopes = x
        .data()
        .into_iter()
        .map(|v| {
            if v > 0.0 {
                1.0
            } else if training {
                lower + (upper - lower) * next.uniform()
            } else {
                lower * 0.5 + upper * 0.5
            }
        })
        .collect();
    let y = x.mul(&Tensor::new_with_dtype(slopes, x.shape(), x.dtype())?)?;
    *rng = next;
    Ok(y)
}
