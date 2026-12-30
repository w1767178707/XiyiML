use crate::{DType, Error, Result, Tensor, is_grad_enabled, random::Rng};

fn floating(x: &Tensor) -> Result<()> {
    if x.dtype().is_floating() {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "activation requires a floating tensor".into(),
        ))
    }
}

fn integer(value: f64) -> Result<i64> {
    if value.is_finite() && value >= i64::MIN as f64 && value < -(i64::MIN as f64) {
        Ok(value as i64)
    } else {
        Err(Error::InvalidArgument(
            "activation scalar exceeds I64 range".into(),
        ))
    }
}

fn map_i64(x: &Tensor, f: impl Fn(i64) -> i64) -> Result<Tensor> {
    Tensor::from_i64(x.data_i64()?.into_iter().map(f).collect(), x.shape())
}

fn scalar_range(value: f64, dtype: DType) -> Result<()> {
    if value.is_finite() && dtype.max_finite().is_some_and(|limit| value.abs() > limit) {
        Err(Error::InvalidArgument(
            "activation scalar exceeds the dtype range".into(),
        ))
    } else {
        Ok(())
    }
}

fn inplace_masked(
    input: &mut Tensor,
    forward: impl Fn(f64) -> f64,
    passes_gradient: impl Fn(f64) -> bool,
) -> Result<()> {
    floating(input)?;
    if input.map_contiguous_inplace(&forward) {
        return Ok(());
    }
    input.inplace_update(|x| masked(x, forward, passes_gradient))
}

fn masked(
    x: &Tensor,
    forward: impl Fn(f64) -> f64,
    passes_gradient: impl Fn(f64) -> bool,
) -> Result<Tensor> {
    let data = x.data();
    let out = data.iter().copied().map(forward).collect();
    if !is_grad_enabled() || !x.requires_grad() {
        return Tensor::new_with_dtype(out, x.shape(), x.dtype());
    }
    let mask: Vec<_> = data.into_iter().map(passes_gradient).collect();
    let selector = Tensor::from_bool(mask.clone(), x.shape())?;
    Ok(
        Tensor::operation_with_dtype(out, x.shape(), x.dtype(), vec![x.clone()], move |g| {
            Ok(vec![
                g.iter()
                    .zip(&mask)
                    .map(|(&g, &keep)| if keep { g } else { 0. })
                    .collect(),
            ])
        })?
        .with_graph_backward(move |g| {
            Ok(vec![Tensor::where_cond(&selector, g, &g.zeros_like()?)?])
        }),
    )
}

/// Replace values at or below the threshold in the existing storage.
pub fn threshold_(input: &mut Tensor, threshold: f64, value: f64) -> Result<()> {
    if input.dtype() == DType::I64 {
        let (threshold, value) = (integer(threshold)?, integer(value)?);
        return input.inplace_update(|x| map_i64(x, |v| if v <= threshold { value } else { v }));
    }
    scalar_range(value, input.dtype())?;
    let threshold = if input.dtype() == DType::F64 {
        threshold
    } else {
        scalar_range(threshold, DType::F32)?;
        f64::from(threshold as f32)
    };
    inplace_masked(
        input,
        |v| if v <= threshold { value } else { v },
        |v| v.partial_cmp(&threshold).is_none_or(|ord| ord.is_gt()),
    )
}

/// Rectify a floating or I64 tensor in place.
///
/// All six in-place activations preserve the tensor's identity and storage and advance
/// its version once. Inference and `no_grad` can update non-overlapping views.
/// During training the destination must be an unaliased non-leaf. A live clone,
/// view, detached alias or downstream graph sharing that destination prevents the
/// edit. Use `copy()` when an independent, differentiable destination is needed.
///
/// ```
/// use xiyiml::{Tensor, nn::functional::relu_};
/// # fn main() -> xiyiml::Result<()> {
/// let weight = Tensor::parameter(vec![-1., 3.], [2])?;
/// let mut scores = weight.scale(2.)?;
/// relu_(&mut scores)?;
/// scores.sum()?.backward()?;
/// assert_eq!(weight.grad().unwrap(), [0., 2.]);
/// # Ok(()) }
/// ```
pub fn relu_(input: &mut Tensor) -> Result<()> {
    if input.dtype() == DType::I64 {
        return input.inplace_update(|x| map_i64(x, |v| v.max(0)));
    }
    inplace_masked(
        input,
        |v| if v < 0. { 0. } else { v },
        |v| v > 0. || v.is_nan(),
    )
}

/// Clamp in place. Values at either bound receive a zero gradient.
pub fn hardtanh_(input: &mut Tensor, min: f64, max: f64) -> Result<()> {
    if input.dtype() == DType::I64 {
        let (min, max) = (integer(min)?, integer(max)?);
        return input.inplace_update(|x| map_i64(x, |v| v.max(min).min(max)));
    }
    floating(input)?;
    scalar_range(min, input.dtype())?;
    scalar_range(max, input.dtype())?;
    let min = Tensor::full(&[], min, input.dtype())?.item()?;
    let max = Tensor::full(&[], max, input.dtype())?.item()?;
    inplace_masked(
        input,
        |v| {
            if v.is_nan() || min.is_nan() || max.is_nan() {
                f64::NAN
            } else {
                v.max(min).min(max)
            }
        },
        |v| v > min && v < max,
    )
}

fn supported_slope(x: &Tensor, slope: f64) -> Result<()> {
    floating(x)?;
    if is_grad_enabled() && x.requires_grad() && slope < 0. {
        return Err(Error::Autograd(
            "in-place activation backward requires a nonnegative slope".into(),
        ));
    }
    Ok(())
}

/// Exponential linear unit in place. Backward uses the stored output precision.
pub fn elu_(input: &mut Tensor, alpha: f64) -> Result<()> {
    supported_slope(input, alpha)?;
    let forward = |v: f64| if v > 0. { v } else { alpha * v.exp_m1() };
    if input.map_contiguous_inplace(forward) {
        return Ok(());
    }
    input.inplace_update(|x| {
        let values = x.data().into_iter().map(forward).collect();
        let result = Tensor::new_with_dtype(values, x.shape(), x.dtype())?;
        if !is_grad_enabled() || !x.requires_grad() {
            return Ok(result);
        }
        let y = result.data();
        let slopes: Vec<_> = y
            .iter()
            .map(|&v| if v > 0. { 1. } else { v + alpha })
            .collect();
        let negative = Tensor::from_bool(
            y.iter().map(|&v| v <= 0. || v.is_nan()).collect(),
            x.shape(),
        )?;
        let saved = x.clone();
        Ok(
            Tensor::operation_with_dtype(y, x.shape(), x.dtype(), vec![x.clone()], move |g| {
                Ok(vec![g.iter().zip(&slopes).map(|(g, s)| g * s).collect()])
            })?
            .with_graph_backward(move |g| {
                let safe = Tensor::where_cond(&negative, &saved, &saved.zeros_like()?)?;
                let slope = Tensor::where_cond(
                    &negative,
                    &safe.elu(alpha)?.add_scalar(alpha)?,
                    &Tensor::full(&[], 1., saved.dtype())?,
                )?;
                Ok(vec![g.mul(&slope)?])
            }),
        )
    })
}

fn leaky(x: &Tensor, slope: f64) -> Result<Tensor> {
    let positive = Tensor::from_bool(x.data().iter().map(|&v| v > 0.).collect(), x.shape())?;
    Tensor::where_cond(&positive, x, &x.scale(slope)?)
}

/// Apply a leaky rectifier in place.
pub fn leaky_relu_(input: &mut Tensor, negative_slope: f64) -> Result<()> {
    supported_slope(input, negative_slope)?;
    if input.map_contiguous_inplace(|v| if v > 0. { v } else { v * negative_slope }) {
        return Ok(());
    }
    input.inplace_update(|x| leaky(x, negative_slope))
}

/// Randomized leaky ReLU in place. The RNG advances only on a successful training call.
pub fn rrelu_(
    input: &mut Tensor,
    lower: f64,
    upper: f64,
    training: bool,
    rng: &mut Rng,
) -> Result<()> {
    floating(input)?;
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(Error::InvalidArgument(
            "RReLU requires finite ordered bounds".into(),
        ));
    }
    if !training {
        return leaky_relu_(input, lower * 0.5 + upper * 0.5);
    }
    let mut next = rng.clone();
    input.inplace_update(|x| {
        let slopes = x
            .data()
            .into_iter()
            .map(|v| {
                if v <= 0. {
                    let u = next.uniform();
                    lower * (1. - u) + upper * u
                } else {
                    1.
                }
            })
            .collect();
        x.mul(&Tensor::new_with_dtype(slopes, x.shape(), x.dtype())?)
    })?;
    *rng = next;
    Ok(())
}

/// Scaled exponential linear unit using the same storage and alias checks as ELU.
pub fn selu_(input: &mut Tensor) -> Result<()> {
    floating(input)?;
    input.inplace_update(super::selu)
}

/// Continuous exponential linear unit in place.
pub fn celu_(input: &mut Tensor, alpha: f64) -> Result<()> {
    floating(input)?;
    input.inplace_update(|x| super::celu(x, alpha))
}
