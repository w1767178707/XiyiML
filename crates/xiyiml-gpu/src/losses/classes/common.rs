// Shared F32 and F64 classification objectives. Each parent module
// supplies its own scalar type, device allocation and shader cache.
use super::*;
use xiyiml::snn::TemporalCrossEntropy;

#[derive(Debug, Clone, Default)]
pub struct ClassOptions<'a> {
    pub weight: Option<&'a GpuTensor>,
    pub label_smoothing: Real,
    pub reduction: Reduction,
}

pub fn cross_entropy(
    logits: &GpuTensor,
    targets: &ClassTargets,
    options: &ClassOptions<'_>,
) -> Result<Objective> {
    classes(
        logits,
        Targets::Indices(targets),
        options,
        ClassMode::CrossEntropy,
    )
}

pub fn cross_entropy_soft_targets(
    logits: &GpuTensor,
    targets: &GpuTensor,
    options: &ClassOptions<'_>,
) -> Result<Objective> {
    classes(
        logits,
        Targets::Soft(targets),
        options,
        ClassMode::CrossEntropy,
    )
}

pub fn nll_loss(
    log_probs: &GpuTensor,
    targets: &ClassTargets,
    weight: Option<&GpuTensor>,
    reduction: Reduction,
) -> Result<Objective> {
    classes(
        log_probs,
        Targets::Indices(targets),
        &ClassOptions {
            weight,
            reduction,
            ..Default::default()
        },
        ClassMode::Nll,
    )
}

/// Mean cross entropy over time and non-class sites. Labels are stored
/// once in batch-major spatial order, without a time axis. Create them with
/// `ClassTargets::new(gpu, labels, classes, Some(-100))` for CPU-style masking.
/// Returns one logit gradient in the same layout as the input.
pub fn temporal_cross_entropy(
    logits: &GpuTensor,
    targets: &ClassTargets,
    layout: TemporalCrossEntropy,
) -> Result<Objective> {
    classes(
        logits,
        Targets::Indices(targets),
        &Default::default(),
        ClassMode::Temporal {
            layout,
            target_grad: false,
        },
    )
}

/// Mean cross entropy with shared floating targets [batch, classes, ...].
/// The returned objective seeds a single graph output (logits).
pub fn temporal_cross_entropy_soft_targets(
    logits: &GpuTensor,
    targets: &GpuTensor,
    layout: TemporalCrossEntropy,
) -> Result<Objective> {
    classes(
        logits,
        Targets::Soft(targets),
        &Default::default(),
        ClassMode::Temporal {
            layout,
            target_grad: false,
        },
    )
}

/// Like [temporal_cross_entropy_soft_targets] for a graph that produces both
/// logits and targets. The second gradient sums all contributions over time.
pub fn temporal_cross_entropy_soft_targets_vjp(
    logits: &GpuTensor,
    targets: &GpuTensor,
    layout: TemporalCrossEntropy,
) -> Result<Objective> {
    classes(
        logits,
        Targets::Soft(targets),
        &Default::default(),
        ClassMode::Temporal {
            layout,
            target_grad: true,
        },
    )
}

enum ClassMode {
    CrossEntropy,
    Nll,
    Temporal {
        layout: TemporalCrossEntropy,
        target_grad: bool,
    },
}

enum Targets<'a> {
    Indices(&'a ClassTargets),
    Soft(&'a GpuTensor),
}

fn check_weights(input: &GpuTensor, weight: Option<&GpuTensor>, classes: usize) -> Result<()> {
    check(input.gpu(), &[input])?;
    if let Some(w) = weight {
        check(input.gpu(), &[w])?;
        if w.shape() != [classes] {
            return Err(invalid("expected one weight per class"));
        }
    }
    Ok(())
}

fn classes(
    x: &GpuTensor,
    targets: Targets<'_>,
    opts: &ClassOptions<'_>,
    mode: ClassMode,
) -> Result<Objective> {
    let gpu = x.gpu();
    let nll = matches!(mode, ClassMode::Nll);
    let (axis, time_axis, steps, batch, target_grad) = match mode {
        ClassMode::Temporal {
            layout,
            target_grad,
        } => {
            if x.shape().len() < 3 || x.shape().contains(&0) {
                return Err(invalid(
                    "temporal cross entropy needs nonempty batch, time and class axes",
                ));
            }
            let t = usize::from(matches!(layout, TemporalCrossEntropy::BatchFirst));
            (2, t, x.shape()[t], x.shape()[1 - t], target_grad)
        }
        _ => (usize::from(x.shape().len() > 1), 0, 1, 0, false),
    };
    let c = *x
        .shape()
        .get(axis)
        .ok_or_else(|| invalid("classification needs a class axis"))?;
    let inner = x.shape()[axis + 1..].iter().product::<usize>();
    check_weights(x, opts.weight, c)?;
    if !(0.0..=1.0).contains(&opts.label_smoothing) {
        return Err(invalid("label smoothing must be in [0,1]"));
    }
    let soft = matches!(targets, Targets::Soft(_));
    let (labels, valid): (&Buffer, usize) = match targets {
        Targets::Indices(y) => {
            y.check_count(gpu, c, x.numel() / c / steps)?;
            (&y.labels, y.valid * steps)
        }
        Targets::Soft(y) => {
            check(gpu, &[y])?;
            if batch != 0 {
                if y.shape().first() != Some(&batch) || y.shape()[1..] != x.shape()[2..] {
                    return Err(invalid(
                        "soft temporal targets must be [batch, classes, ...]",
                    ));
                }
            } else if y.shape() != x.shape() {
                return Err(invalid("soft targets must match logits"));
            }
            (y.buffer(), x.numel() / c)
        }
    };
    gpu.segment(|| {
        let logp = if nll { x.clone() } else { x.log_softmax(axis)? };
        let losses = GpuTensor::allocate(gpu, x.shape())?;
        let dlogp = GpuTensor::allocate(gpu, x.shape())?;
        // Normalize d(log p) before the softmax VJP. This preserves the
        // exact zeros on ignored rows and unselected NLL classes even if
        // the selected weights sum to zero.
        // Weighted smoothing divides the hard and uniform objectives separately.
        // A zero or cancelling class weight makes combining them before division
        // observably different (NaN versus +/- infinity).
        let mut hard_loss = None;
        let denom = if opts.reduction == Reduction::Mean
            && !soft
            && (valid == 0 || opts.weight.is_some())
        {
            // Temporal labels are stored once. The only temporal case using
            // this denominator is a fully ignored batch, whose sum is zero.
            let rows = GpuTensor::allocate(gpu, &[x.numel() / c / steps])?;
            if opts.label_smoothing != 0. {
                hard_loss = Some(GpuTensor::allocate(gpu, rows.shape())?);
            }
            run(
                gpu,
                &programs(gpu).weights,
                WEIGHT_SHADER,
                rows.numel(),
                &[
                    rows.numel() as u32,
                    c as u32,
                    inner as u32,
                    hard_loss.is_some() as u32,
                ],
                &[
                    labels,
                    opts.weight.unwrap_or(x).buffer(),
                    rows.buffer(),
                    logp.buffer(),
                    hard_loss.as_ref().map_or(&gpu.0.dummy, |t| t.buffer()),
                ],
            )?;
            Some(rows.sum()?)
        } else {
            None
        };
        let factor = match opts.reduction {
            Reduction::Mean if denom.is_none() => 1. / valid as Real,
            Reduction::BatchMean if axis != 0 => 1. / x.shape()[0] as Real,
            _ => 1.,
        };
        let base = packed(
            [
                x.numel() as u32,
                c as u32,
                inner as u32,
                soft as u32,
                opts.weight.is_some() as u32,
                denom.is_some() as u32 + hard_loss.is_some() as u32,
            ],
            opts.label_smoothing,
            factor,
        );
        // Keep the F32/F64 scalar pair naturally aligned after the layout.
        let mut params = [0; 12];
        params[..6].copy_from_slice(&base[..6]);
        params[6] = if time_axis == 1 { steps as u32 } else { 1 };
        params[7] = batch as u32;
        params[8..].copy_from_slice(&base[6..]);
        run(
            gpu,
            &programs(gpu).classes,
            CLASS_SHADER,
            x.numel(),
            &params,
            &[
                logp.buffer(),
                labels,
                opts.weight.unwrap_or(x).buffer(),
                losses.buffer(),
                dlogp.buffer(),
                denom.as_ref().unwrap_or(x).buffer(),
                if soft { labels } else { x.buffer() },
            ],
        )?;
        let grad = if nll {
            dlogp
        } else {
            logp.log_softmax_vjp(axis, &dlogp)?
        };
        let loss = match opts.reduction {
            Reduction::None => losses.sum_dim(axis as isize, false)?,
            _ if let Some(d) = denom => {
                let loss = losses.sum()?.div(&d)?;
                if let Some(hard) = hard_loss {
                    hard.sum()?
                        .div(&d)?
                        .scale(1. - opts.label_smoothing)?
                        .add(&loss.scale(opts.label_smoothing / c as Real)?)?
                } else {
                    loss
                }
            }
            _ if factor != 1. => losses.sum()?.scale(factor)?,
            _ => losses.sum()?,
        };
        let mut gradients = vec![grad];
        if target_grad {
            gradients.push(logp.sum_dim(time_axis as isize, false)?.scale(-factor)?);
        }
        Ok((loss, gradients))
    })
}

/// Linear projection plus classification. Returns gradients for input,
/// projection weight and (if supplied) bias. The weight shape is [C,...,F].
pub fn linear_cross_entropy(
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
    targets: &ClassTargets,
    options: &ClassOptions<'_>,
) -> Result<Objective> {
    linear(input, weight, bias, Targets::Indices(targets), options)
}

/// Linear cross entropy with a probability tensor matching the projected
/// logits. Class weights and label smoothing have the same semantics as
/// cross_entropy_soft_targets.
pub fn linear_cross_entropy_soft_targets(
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
    targets: &GpuTensor,
    options: &ClassOptions<'_>,
) -> Result<Objective> {
    linear(input, weight, bias, Targets::Soft(targets), options)
}

fn linear(
    input: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
    targets: Targets<'_>,
    options: &ClassOptions<'_>,
) -> Result<Objective> {
    let gpu = input.gpu();
    check(gpu, &[input, weight])?;
    if !(1..=2).contains(&input.shape().len())
        || weight.shape().len() < 2
        || input.shape().last() != weight.shape().last()
    {
        return Err(invalid(
            "linear CE requires [F]/[N,F] input and [C,...,F] weight",
        ));
    }
    let features = *input.shape().last().unwrap();
    let batch = input.numel() / features;
    let out = weight.numel() / features;
    let tail = &weight.shape()[..weight.shape().len() - 1];
    if input.shape().len() == 1 && tail.len() > 1 {
        return Err(invalid("unbatched linear CE requires [C,F] weight"));
    }
    if let Some(b) = bias {
        check(gpu, &[b])?;
        if b.shape() != tail {
            return Err(invalid("linear CE bias must match [C,...]"));
        }
    }
    gpu.segment(|| {
        let x = input.reshape(&[batch, features])?;
        let w = weight.reshape(&[out, features])?;
        let mut logits = x.matmul_transposed(&w)?;
        if let Some(b) = bias {
            logits = logits.add(&b.reshape(&[out])?)?;
        }
        let mut shape = input.shape()[..input.shape().len() - 1].to_vec();
        shape.extend_from_slice(tail);
        let (value, grad) = classes(
            &logits.reshape(&shape)?,
            targets,
            options,
            ClassMode::CrossEntropy,
        )?;
        let dy = grad[0].reshape(&[batch, out])?;
        let dx = dy.matmul(&w)?.reshape(input.shape())?;
        let dw = dy
            .matrix_product(&x, true, false)?
            .reshape(weight.shape())?;
        let mut gradients = vec![dx, dw];
        if bias.is_some() {
            gradients.push(dy.sum_dim(0, false)?.reshape(tail)?);
        }
        Ok((value, gradients))
    })
}

pub fn multi_margin_loss(
    x: &GpuTensor,
    targets: &ClassTargets,
    p: u32,
    margin: Real,
    weight: Option<&GpuTensor>,
    reduction: Reduction,
) -> Result<Objective> {
    let c = *x
        .shape()
        .last()
        .ok_or_else(|| invalid("multi-margin needs a class axis"))?;
    targets.check(x, c)?;
    if !matches!(p, 1 | 2) || targets.count != targets.valid || !margin.is_finite() {
        return Err(invalid(
            "multi-margin requires p=1 or 2, no ignored indices and a finite margin",
        ));
    }
    margins(x, &targets.labels, p, margin, weight, reduction)
}

/// Each row lists positive class indices, terminated and padded with -1.
pub fn multilabel_margin_loss(
    x: &GpuTensor,
    targets: &[i64],
    reduction: Reduction,
) -> Result<Objective> {
    let c = *x
        .shape()
        .last()
        .ok_or_else(|| invalid("multilabel margin needs a class axis"))?;
    if targets.len() != x.numel() || targets.iter().any(|&v| v < -1 || v >= c as i64) {
        return Err(invalid(
            "multilabel margin expects one valid padded target per input element",
        ));
    }
    let words = targets.iter().map(|&v| v as u32).collect::<Vec<_>>();
    let labels = x.gpu().init(&words, Usage::STORAGE);
    margins(x, &labels, 0, 1., None, reduction)
}

fn margins(
    x: &GpuTensor,
    labels: &Buffer,
    p: u32,
    margin: Real,
    weight: Option<&GpuTensor>,
    reduction: Reduction,
) -> Result<Objective> {
    if !(1..=2).contains(&x.shape().len()) {
        return Err(invalid("margin scores require a vector or matrix"));
    }
    let c = *x.shape().last().unwrap();
    check_weights(x, weight, c)?;
    let gpu = x.gpu();
    gpu.segment(|| {
        let out = GpuTensor::allocate(gpu, &x.shape()[..x.shape().len() - 1])?;
        let dx = GpuTensor::allocate(gpu, x.shape())?;
        let present = gpu.allocate(if p == 0 { x.shape() } else { &[] })?;
        run(
            gpu,
            &programs(gpu).margins,
            MARGIN_SHADER,
            out.numel(),
            &packed(
                [
                    out.numel() as u32,
                    c as u32,
                    p,
                    weight.is_some() as u32,
                    0,
                    0,
                ],
                margin,
                scale(&out, reduction),
            ),
            &[
                x.buffer(),
                labels,
                weight.unwrap_or(x).buffer(),
                out.buffer(),
                dx.buffer(),
                present.buffer(),
            ],
        )?;
        Ok((reduce(out, reduction)?, vec![dx]))
    })
}
