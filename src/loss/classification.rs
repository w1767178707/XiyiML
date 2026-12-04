use crate::{DType, Error, Result, Tensor};

/// Stable mean cross entropy for `[batch, classes]` logits and integer labels.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Result<Tensor> {
    compute::<false>(logits, targets).map(|(loss, _)| loss)
}

/// Mean cross entropy and the fraction of correct top-1 predictions. Equal
/// logits select the first class, following `argmax`. The loss supports higher
/// derivatives and the accuracy is a detached scalar metric.
pub fn cross_entropy_with_accuracy(logits: &Tensor, targets: &[usize]) -> Result<(Tensor, f64)> {
    let (loss, correct) = compute::<true>(logits, targets)?;
    Ok((loss, correct as f64 / targets.len() as f64))
}

fn compute<const ACCURACY: bool>(logits: &Tensor, targets: &[usize]) -> Result<(Tensor, usize)> {
    if !logits.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "cross entropy requires floating logits".into(),
        ));
    }
    if crate::amp::promote_precision(&[logits]) {
        return crate::amp::disabled(|| {
            compute::<ACCURACY>(&logits.to_dtype(DType::F32)?, targets)
        });
    }
    let shape = logits.shape();
    if shape.len() != 2 || shape[0] != targets.len() || shape.contains(&0) {
        return Err(Error::InvalidShape(
            "cross entropy expects nonempty [batch, classes] logits and one label per row".into(),
        ));
    }
    let classes = shape[1];
    if targets.iter().any(|&label| label >= classes) {
        return Err(Error::InvalidArgument("class label is out of range".into()));
    }
    let track = crate::is_grad_enabled() && logits.requires_grad();
    let (loss, correct, derivative) = if logits.dtype() == DType::F32 {
        logits.with_f32_data(|x| rows::<ACCURACY, _>(x, targets, classes, track))
    } else {
        logits.with_f64_data(|x| rows::<ACCURACY, _>(x, targets, classes, track))
    }?;
    let Some(derivative) = derivative else {
        return Ok((
            Tensor::new_with_dtype(vec![loss], vec![], logits.dtype())?,
            correct,
        ));
    };
    let input = logits.clone();
    // Keep the first target inline so a single example needs no label buffer.
    let (first, rest) = (targets[0], targets[1..].to_vec());
    let loss = Tensor::operation_with_graph(
        vec![loss],
        vec![],
        vec![logits.clone()],
        move |g| {
            let dx = if g[0] == 1. {
                derivative.clone()
            } else {
                derivative.iter().map(|v| v * g[0]).collect()
            };
            Ok(vec![dx])
        },
        move |g| {
            let batch = rest.len() + 1;
            let mut one_hot = vec![0.; input.numel()];
            one_hot[first] = 1.;
            for (i, &target) in rest.iter().enumerate() {
                one_hot[(i + 1) * classes + target] = 1.;
            }
            let centered = input
                .to_dtype(DType::F64)?
                .softmax(1)?
                .sub(&Tensor::new(one_hot, [batch, classes])?)?;
            let dx = centered
                .div(&Tensor::scalar(batch as f64))?
                .mul(&g.to_dtype(DType::F64)?)?;
            Ok(vec![dx.to_dtype(input.dtype())?])
        },
    )?;
    Ok((loss, correct))
}

fn rows<const ACCURACY: bool, T: Copy + Into<f64>>(
    values: &[T],
    targets: &[usize],
    classes: usize,
    track: bool,
) -> Result<(f64, usize, Option<Vec<f64>>)> {
    let batch = targets.len() as f64;
    let mut derivative = track.then(|| Vec::with_capacity(values.len()));
    let mut loss = 0.;
    let mut correct = 0;
    for (row, &target) in values.chunks_exact(classes).zip(targets) {
        let mut maximum = f64::NEG_INFINITY;
        for &x in row {
            let x = x.into();
            if !x.is_finite() {
                return Err(Error::InvalidArgument("logits must be finite".into()));
            }
            maximum = maximum.max(x);
        }
        let target_value = row[target].into();
        if ACCURACY
            && target_value == maximum
            && !row[..target].iter().any(|&x| x.into() == maximum)
        {
            correct += 1;
        }
        let exponentials = row.iter().map(|&x| (x.into() - maximum).exp());
        let total = if let Some(dx) = &mut derivative {
            let start = dx.len();
            dx.extend(exponentials);
            let row_dx = &mut dx[start..];
            let total = row_dx.iter().sum::<f64>();
            for (column, value) in row_dx.iter_mut().enumerate() {
                *value = (*value / total - f64::from(column == target)) / batch;
            }
            total
        } else {
            exponentials.sum()
        };
        loss += (maximum - target_value + total.ln()) / batch;
    }
    if !loss.is_finite() {
        return Err(Error::InvalidArgument("cross entropy overflowed".into()));
    }
    Ok((loss, correct, derivative))
}
