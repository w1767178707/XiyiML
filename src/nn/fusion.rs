//! Fold an evaluation-mode BatchNorm into the preceding affine transform.
use super::{BatchNorm1d, BatchNorm2d, Conv2d, Linear, Module};
use crate::{DType, Error, Result, Tensor, amp, no_grad};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Make an independent Linear for inference with fixed BatchNorm statistics.
/// For `[N,F]` activations, BatchNorm must normalize F. A singleton BatchNorm
/// also folds when used as a shared scale/offset on a valid channel axis.
/// For higher ranks the caller must ensure that both transforms act on the
/// same feature axis, or that BatchNorm applies a single shared transform.
pub fn fuse_linear_bn_eval(layer: &Linear, bn: &BatchNorm1d) -> Result<Linear> {
    let shape = [layer.out_features(), layer.in_features()];
    if bn.num_features() != shape[0] && bn.num_features() != 1 {
        return Err(invalid("Linear and BatchNorm feature dimensions disagree"));
    }
    let (weight, bias) = folded(&layer.weight, layer.bias.as_ref(), &shape, bn)?;
    Ok(layer.with_fused_parameters(weight, bias))
}

/// Fold a following BatchNorm2d into an independent Conv2d. Groups, stride,
/// dilation and padding are preserved. F32/F64 parameters must share a dtype.
pub fn fuse_conv_bn_eval(layer: &Conv2d, bn: &BatchNorm2d) -> Result<Conv2d> {
    let c = layer.config();
    if c.out_channels != bn.num_features() {
        return Err(invalid("Conv2d and BatchNorm channel dimensions disagree"));
    }
    let shape = [
        c.out_channels,
        c.in_channels / c.groups,
        c.kernel_size[0],
        c.kernel_size[1],
    ];
    let (weight, bias) = folded(&layer.weight, layer.bias.as_ref(), &shape, bn)?;
    Ok(layer.with_fused_parameters(weight, bias))
}

fn folded(
    weight: &Tensor,
    bias: Option<&Tensor>,
    shape: &[usize],
    bn: &BatchNorm1d,
) -> Result<(Tensor, Tensor)> {
    if bn.is_training() || bn.named_buffers().is_empty() {
        return Err(invalid(
            "folding requires BatchNorm in eval mode with tracked running statistics",
        ));
    }
    let dtype = weight.dtype();
    let features = bn.num_features();
    let affine = !bn.named_parameters().is_empty();
    let valid = |t: &Tensor, expected: &[usize]| {
        t.shape() == expected && t.dtype() == dtype && t.is_leaf() && t.all_finite()
    };
    if !matches!(dtype, DType::F32 | DType::F64)
        || !valid(weight, shape)
        || bias.is_some_and(|b| !valid(b, &[shape[0]]))
        || !valid(&bn.running_mean, &[features])
        || !valid(&bn.running_var, &[features])
        || bn.running_var.data().iter().any(|&v| v < 0.0)
        || (affine && (!valid(&bn.weight, &[features]) || !valid(&bn.bias, &[features])))
        || bn.num_batches_tracked.dtype() != DType::I64
        || bn.num_batches_tracked.ndim() != 0
        || bn.num_batches_tracked.data_i64()?[0] < 0
    {
        return Err(invalid(
            "invalid parameters, dtype or running statistics for BatchNorm folding",
        ));
    }
    let (w, b) = amp::disabled(|| {
        no_grad(|| -> Result<_> {
            let inv_std = bn.running_var.add_scalar(bn.eps())?.rsqrt()?;
            let scale = if affine {
                inv_std.mul(&bn.weight)?
            } else {
                inv_std
            };
            let mut axes = vec![1; shape.len()];
            axes[0] = features;
            let w = weight.mul(&scale.reshape(&axes)?)?;
            let b = match bias {
                Some(b) => b.clone(),
                None => Tensor::full(&[shape[0]], 0.0, dtype)?,
            };
            let b = b.sub(&bn.running_mean)?.mul(&scale)?;
            Ok((w, if affine { b.add(&bn.bias)? } else { b }))
        })
    })?;
    if !w.all_finite() || !b.all_finite() {
        return Err(invalid("folded parameters exceed the output dtype range"));
    }
    w.set_requires_grad(weight.requires_grad())?;
    b.set_requires_grad(bias.is_some_and(Tensor::requires_grad))?;
    Ok((w, b))
}
