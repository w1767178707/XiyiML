use super::*;

#[derive(Default)]
struct Point<'a> {
    kind: u32,
    param: Real,
    full: bool,
    weight: Option<&'a GpuTensor>,
    aux: Option<&'a GpuTensor>,
}

impl Point<'_> {
    fn new(kind: u32) -> Self {
        Self {
            kind,
            ..Default::default()
        }
    }

    fn apply(self, x: &GpuTensor, y: &GpuTensor, reduction: Reduction) -> Result<Objective> {
        let gpu = &x.gpu;
        check(gpu, &[x, y])?;
        if !self.param.is_finite() {
            return Err(invalid("loss parameter must be finite"));
        }
        if matches!(self.kind, 4..=6) && x.shape != y.shape {
            return Err(invalid("BCE requires equal input and target shapes"));
        }
        let gaussian = self.kind == 11;
        let multilabel = self.kind == 6;
        let (shape, _) = map::broadcast_params(0, x.shape(), y.shape())?;
        if multilabel && shape.is_empty() {
            return Err(invalid("multilabel requires a class axis"));
        }
        gpu.segment(|| {
            let x_full = x.broadcast_to(&shape)?;
            let y = y.broadcast_to(&shape)?;
            let prepare = |w: Option<&GpuTensor>| {
                if let Some(w) = w {
                    check(gpu, &[w])?;
                    w.broadcast_to(&shape)
                } else {
                    Ok(x_full.clone())
                }
            };
            let weight = prepare(self.weight)?;
            let aux = prepare(self.aux)?;
            let loss = GpuTensor::allocate(gpu, &shape)?;
            let grad = GpuTensor::allocate(gpu, &shape)?;
            let aux_grad = GpuTensor::allocate(gpu, if gaussian { &shape } else { &[] })?;
            let mut factor = scale(&loss, reduction);
            if multilabel && reduction != Reduction::Mean {
                factor /= *shape.last().unwrap() as Real;
                if reduction == Reduction::BatchMean && shape.len() == 1 {
                    factor = 1. / shape[0] as Real;
                }
            }
            run(
                gpu,
                &programs(gpu).point,
                loss_source!("point.wgsl"),
                loss.numel(),
                &packed(
                    [
                        loss.numel() as u32,
                        self.kind,
                        self.full as u32,
                        self.weight.is_some() as u32,
                        self.aux.is_some() as u32,
                        0,
                    ],
                    self.param,
                    factor,
                ),
                &[
                    x_full.buffer(),
                    y.buffer(),
                    weight.buffer(),
                    aux.buffer(),
                    loss.buffer(),
                    grad.buffer(),
                    aux_grad.buffer(),
                ],
            )?;
            let mut grads = vec![grad.fold_to(&x.shape)?];
            if gaussian {
                grads.push(aux_grad.fold_to(&self.aux.unwrap().shape)?);
            }
            let values = if multilabel {
                loss.mean_dim(-1, false)?
            } else {
                loss
            };
            Ok((reduce(values, reduction)?, grads))
        })
    }
}

pub fn mse_with_reduction(x: &GpuTensor, y: &GpuTensor, reduction: Reduction) -> Result<Objective> {
    Point::new(0).apply(x, y, reduction)
}

pub fn mae_with_reduction(x: &GpuTensor, y: &GpuTensor, reduction: Reduction) -> Result<Objective> {
    Point::new(1).apply(x, y, reduction)
}

pub fn huber_loss(
    x: &GpuTensor,
    y: &GpuTensor,
    delta: Real,
    reduction: Reduction,
) -> Result<Objective> {
    if delta <= 0. {
        return Err(invalid("Huber delta must be positive"));
    }
    Point {
        param: delta,
        ..Point::new(2)
    }
    .apply(x, y, reduction)
}

pub fn smooth_l1_loss(
    x: &GpuTensor,
    y: &GpuTensor,
    beta: Real,
    reduction: Reduction,
) -> Result<Objective> {
    if beta < 0. {
        return Err(invalid("SmoothL1 beta must be nonnegative"));
    }
    Point {
        param: beta,
        ..Point::new(if beta == 0. { 1 } else { 3 })
    }
    .apply(x, y, reduction)
}

pub fn binary_cross_entropy(
    input: &GpuTensor,
    targets: &GpuTensor,
    weight: Option<&GpuTensor>,
    reduction: Reduction,
) -> Result<Objective> {
    Point {
        weight,
        ..Point::new(4)
    }
    .apply(input, targets, reduction)
}

pub fn binary_cross_entropy_with_logits(
    logits: &GpuTensor,
    targets: &GpuTensor,
    weight: Option<&GpuTensor>,
    pos_weight: Option<&GpuTensor>,
    reduction: Reduction,
) -> Result<Objective> {
    Point {
        weight,
        aux: pos_weight,
        ..Point::new(5)
    }
    .apply(logits, targets, reduction)
}

pub fn multilabel_soft_margin_loss(
    input: &GpuTensor,
    targets: &GpuTensor,
    class_weight: Option<&GpuTensor>,
    reduction: Reduction,
) -> Result<Objective> {
    Point {
        weight: class_weight,
        ..Point::new(6)
    }
    .apply(input, targets, reduction)
}

pub fn kl_div(
    log_probabilities: &GpuTensor,
    targets: &GpuTensor,
    log_target: bool,
    reduction: Reduction,
) -> Result<Objective> {
    Point::new(if log_target { 8 } else { 7 }).apply(log_probabilities, targets, reduction)
}

pub fn poisson_nll_loss(
    input: &GpuTensor,
    targets: &GpuTensor,
    log_input: bool,
    full: bool,
    epsilon: Real,
    reduction: Reduction,
) -> Result<Objective> {
    if epsilon <= 0. {
        return Err(invalid("Poisson epsilon must be positive"));
    }
    Point {
        full,
        param: epsilon,
        ..Point::new(if log_input { 9 } else { 10 })
    }
    .apply(input, targets, reduction)
}

/// Returns gradients for the mean and variance, in that order. The variance
/// clamp has an identity derivative. Per-example variances may omit the final axis.
pub fn gaussian_nll_loss(
    input: &GpuTensor,
    targets: &GpuTensor,
    variance: &GpuTensor,
    full: bool,
    epsilon: Real,
    reduction: Reduction,
) -> Result<Objective> {
    if epsilon <= 0. {
        return Err(invalid("Gaussian epsilon must be positive"));
    }
    let mut shape = variance.shape.clone();
    if input
        .shape
        .split_last()
        .is_some_and(|(_, prefix)| prefix == shape)
    {
        shape.push(1);
    }
    let var = variance.reshape(&shape)?;
    let (value, mut grad) = Point {
        full,
        param: epsilon,
        aux: Some(&var),
        ..Point::new(11)
    }
    .apply(input, targets, reduction)?;
    grad[1] = grad[1].reshape(&variance.shape)?;
    Ok((value, grad))
}

pub fn soft_margin_loss(
    input: &GpuTensor,
    targets: &GpuTensor,
    reduction: Reduction,
) -> Result<Objective> {
    Point::new(12).apply(input, targets, reduction)
}

pub fn hinge_embedding_loss(
    input: &GpuTensor,
    targets: &GpuTensor,
    margin: Real,
    reduction: Reduction,
) -> Result<Objective> {
    Point {
        param: margin,
        ..Point::new(13)
    }
    .apply(input, targets, reduction)
}

/// Gradients are returned for both score tensors.
pub fn margin_ranking_loss(
    first: &GpuTensor,
    second: &GpuTensor,
    targets: &GpuTensor,
    margin: Real,
    reduction: Reduction,
) -> Result<Objective> {
    check(&first.gpu, &[first, second, targets])?;
    first.gpu.segment(|| {
        let (value, grad) = Point {
            param: margin,
            ..Point::new(14)
        }
        .apply(&first.sub(second)?, targets, reduction)?;
        Ok((
            value,
            vec![
                grad[0].fold_to(&first.shape)?,
                grad[0].fold_to(&second.shape)?.scale(-1.)?,
            ],
        ))
    })
}
