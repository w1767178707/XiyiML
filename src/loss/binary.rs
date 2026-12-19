//! Stable BCE with logits. Reuse the exponential from softplus when
//! computing the logit derivative and leave unused gradient slots absent.
use super::{
    BinaryCrossEntropyOptions, Reduction, broadcast_constant, matching_shape, reduce, scale_seed,
};
use crate::{DType, Error, Result, Tensor};

pub(super) fn logits(
    x: &Tensor,
    y: &Tensor,
    options: Option<&BinaryCrossEntropyOptions>,
) -> Result<Tensor> {
    let _profile =
        crate::profiler::record_operation("loss::binary_cross_entropy_with_logits", &[x, y]);
    matching_shape(x, y)?;
    let expand = |t: &Tensor| broadcast_constant(Some(t), x.shape_ref());
    let weights = options
        .and_then(|o| o.weight.as_ref())
        .map(expand)
        .transpose()?;
    let positive = options
        .and_then(|o| o.pos_weight.as_ref())
        .map(expand)
        .transpose()?;
    let dtype = x.dtype().promote(y.dtype());
    let reduction = options.map_or(Reduction::Mean, |o| o.reduction);
    // The direct mean accumulates F64 normalized terms. The options API
    // rounds element losses to the output dtype before tensor reduction.
    let direct = options.is_none();
    let scalar =
        direct || (dtype == DType::F32 && matches!(reduction, Reduction::Mean | Reduction::Sum));
    let need_x = crate::is_grad_enabled() && x.requires_grad();
    let need_y = crate::is_grad_enabled() && y.requires_grad();
    let n = x.numel();
    let mut values = Vec::with_capacity(if scalar { 1 } else { n });
    let mut total = 0.;
    let mut dx = need_x.then(|| Vec::with_capacity(n));
    let mut dy = need_y.then(|| Vec::with_capacity(n));
    let mut element = |i: usize, logit: f64, label: f64| -> Result<()> {
        if !logit.is_finite() || !(0.0..=1.0).contains(&label) {
            return Err(Error::InvalidArgument(
                "expected finite logits and binary targets in [0,1]".into(),
            ));
        }
        let w = weights.as_ref().map_or(1., |v| v[i]);
        let p = positive.as_ref().map_or(1., |v| v[i]);
        let e = (-logit.abs()).exp();
        let tail = e.ln_1p();
        let pos = logit.max(0.) + tail;
        let neg = (-logit).max(0.) + tail;
        if direct {
            total += (logit.max(0.) - logit * label + tail) / n as f64;
        } else {
            let term = w * ((1. - label) * pos + p * label * neg);
            if scalar {
                total += f64::from(term as f32);
            } else {
                values.push(term);
            }
        }
        if let Some(v) = &mut dx {
            let (a, b) = if logit >= 0. { (1., e) } else { (e, 1.) };
            let slope = w * ((1. - label) * a - p * label * b) / (1. + e);
            v.push(if direct { slope / n as f64 } else { slope });
        }
        if let Some(v) = &mut dy {
            v.push(if direct { -logit } else { w * (p * neg - pos) });
        }
        Ok(())
    };
    if x.dtype() == DType::F32 && y.dtype() == DType::F32 {
        x.with_f32_data(|a| {
            y.with_f32_data(|b| {
                a.iter()
                    .zip(b)
                    .enumerate()
                    .try_for_each(|(i, (&u, &v))| element(i, u.into(), v.into()))
            })
        })?;
    } else {
        x.with_f64_data(|a| {
            y.with_f64_data(|b| {
                a.iter()
                    .zip(b)
                    .enumerate()
                    .try_for_each(|(i, (&u, &v))| element(i, u, v))
            })
        })?;
    }
    let split_mean = scalar && !direct && reduction == Reduction::Mean;
    if split_mean {
        total /= n as f64;
    }
    if scalar {
        values.push(total);
    }
    let shape = if scalar { vec![] } else { x.shape() };
    let mut out = Tensor::new_with_dtype(values, shape, dtype)?;
    if need_x || need_y {
        let (left, right) = (x.clone(), y.clone());
        out = out.with_optional_vjp(
            vec![x.clone(), y.clone()],
            move |g| {
                let scale = |v: &Vec<f64>| -> Vec<f64> {
                    if scalar {
                        v.iter().map(|a| a * g[0]).collect()
                    } else {
                        v.iter().zip(g).map(|(a, b)| a * b).collect()
                    }
                };
                let gy = dy.as_ref().map(|v| {
                    if direct {
                        v.iter().map(|a| a * g[0] / n as f64).collect()
                    } else {
                        scale(v)
                    }
                });
                Ok(vec![dx.as_ref().map(scale), gy])
            },
            move |g| {
                let logits = left.to_dtype(DType::F64)?;
                let mut seed = g.to_dtype(DType::F64)?;
                if direct {
                    seed = seed.scale(1. / n as f64)?;
                }
                if let Some(w) = &weights {
                    seed = seed.mul(&Tensor::new(w.clone(), left.shape())?)?;
                }
                let pos = positive
                    .as_ref()
                    .map(|v| Tensor::new(v.clone(), left.shape()))
                    .transpose()?;
                let weighted = |t: Tensor| if let Some(p) = &pos { t.mul(p) } else { Ok(t) };
                let gx = need_x
                    .then(|| -> Result<Tensor> {
                        let labels = right.to_dtype(DType::F64)?;
                        let a = labels.neg()?.add_scalar(1.)?.mul(&logits.sigmoid()?)?;
                        let b = weighted(labels)?.mul(&logits.neg()?.sigmoid()?)?;
                        seed.mul(&a.sub(&b)?)
                    })
                    .transpose()?;
                let gy = need_y
                    .then(|| -> Result<Tensor> {
                        if pos.is_none() {
                            return seed.mul(&logits.neg()?);
                        }
                        let a = weighted(logits.neg()?.softplus(1., f64::MAX)?)?;
                        seed.mul(&a.sub(&logits.softplus(1., f64::MAX)?)?)
                    })
                    .transpose()?;
                Ok(vec![gx, gy])
            },
        );
        if split_mean {
            out = scale_seed(out, total, 1. / n as f64)?;
        }
    }
    if scalar {
        Ok(out)
    } else {
        reduce(out, reduction)
    }
}
