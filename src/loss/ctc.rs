//! Log-space connectionist temporal classification for variable-length sequences.
use super::{Reduction, reduce};
use crate::{Error, Result, Tensor};
#[derive(Clone, Debug)]
pub struct CtcOptions {
    pub blank: usize,
    pub reduction: Reduction,
    pub zero_infinity: bool,
}
impl Default for CtcOptions {
    fn default() -> Self {
        Self {
            blank: 0,
            reduction: Reduction::Mean,
            zero_infinity: false,
        }
    }
}
fn logadd(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}
/// Tensor-target CTC accepts padded `[N,S]` or concatenated `[sum(lengths)]`
/// I64 labels. Lengths are I64 vectors, or scalars for one sequence. Unbatched
/// log probabilities `[T,C]` return a scalar even with `Reduction::None`.
pub fn ctc_loss_tensor(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    options: &CtcOptions,
) -> Result<Tensor> {
    let (batch, unbatched) = match log_probs.shape().as_slice() {
        [_, _] => (1, true),
        [_, n, _] => (*n, false),
        _ => {
            return Err(Error::InvalidShape(
                "CTC log probabilities must have shape [T,C] or [T,N,C]".into(),
            ));
        }
    };
    if !log_probs.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "CTC requires floating log probabilities".into(),
        ));
    }
    let lengths = |value: &Tensor| -> Result<Vec<usize>> {
        if value.ndim() > 1 || value.numel() != batch {
            return Err(Error::InvalidShape(
                "CTC lengths need one entry per sequence".into(),
            ));
        }
        value
            .data_i64()?
            .into_iter()
            .map(|len| {
                usize::try_from(len)
                    .map_err(|_| Error::InvalidArgument("invalid CTC length".into()))
            })
            .collect()
    };
    let input_lengths = lengths(input_lengths)?;
    let target_lengths = lengths(target_lengths)?;
    let labels = targets.data_i64()?;
    let width = match targets.shape().as_slice() {
        [count]
            if target_lengths
                .iter()
                .try_fold(0usize, |a, &n| a.checked_add(n))
                == Some(*count) =>
        {
            None
        }
        [rows, width] if *rows == batch && target_lengths.iter().all(|n| n <= width) => {
            Some(*width)
        }
        _ => {
            return Err(Error::InvalidShape(
                "CTC target dimensions do not match target lengths".into(),
            ));
        }
    };
    let mut offset = 0;
    let mut sequences = Vec::with_capacity(batch);
    for len in target_lengths {
        let active = labels[offset..offset + len]
            .iter()
            .map(|&index| {
                usize::try_from(index)
                    .map_err(|_| Error::InvalidArgument("negative CTC class index".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        sequences.push(active);
        offset += width.unwrap_or(len);
    }
    let log_probs = if unbatched {
        log_probs.unsqueeze(1)?
    } else {
        log_probs.clone()
    };
    let value = ctc_loss(&log_probs, &sequences, &input_lengths, options)?;
    if unbatched && options.reduction == Reduction::None {
        value.squeeze(Some(0))
    } else {
        Ok(value)
    }
}
/// Inputs are normalized log probabilities `[time,batch,classes]`. Each target
/// omits blanks. The mean divides each sequence loss by `max(target_length,1)`
/// before averaging the batch, matching PyTorch CTCLoss.
pub fn ctc_loss(
    log_probabilities: &Tensor,
    targets: &[Vec<usize>],
    input_lengths: &[usize],
    options: &CtcOptions,
) -> Result<Tensor> {
    let shape = log_probabilities.shape();
    if shape.len() != 3 {
        return Err(Error::InvalidShape(
            "CTC expects [time,batch,classes]".into(),
        ));
    }
    let (time, batch, classes) = (shape[0], shape[1], shape[2]);
    if options.blank >= classes
        || targets.len() != batch
        || input_lengths.len() != batch
        || input_lengths.iter().any(|&l| l > time)
        || targets
            .iter()
            .flatten()
            .any(|&t| t >= classes || t == options.blank)
    {
        return Err(Error::InvalidArgument(
            "invalid CTC lengths, targets or blank index".into(),
        ));
    }
    let data = log_probabilities.data();
    if data.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err(Error::InvalidArgument(
            "CTC log probabilities contain NaN or positive infinity".into(),
        ));
    }
    let tracking = crate::is_grad_enabled() && log_probabilities.requires_grad();
    let mut losses = vec![0.0; batch];
    let mut dx = if tracking {
        vec![0.0; data.len()]
    } else {
        Vec::new()
    };
    for n in 0..batch {
        let length = input_lengths[n];
        let target = &targets[n];
        // Repeated adjacent labels need an intervening blank. An impossible
        // target has a known loss and gradient without constructing the lattice.
        let repeated = target.windows(2).filter(|pair| pair[0] == pair[1]).count();
        let impossible = target.len() > length || repeated > length - target.len();
        let fail = |dx: &mut [f64]| {
            if options.zero_infinity {
                return 0.0;
            }
            if tracking {
                for t in 0..length {
                    let row = (t * batch + n) * classes;
                    dx[row..row + classes].fill(f64::NAN);
                }
            }
            f64::INFINITY
        };
        if impossible {
            losses[n] = fail(&mut dx);
            continue;
        }
        if length == 0 {
            continue;
        }
        let states = target
            .len()
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| Error::InvalidShape("CTC state count overflow".into()))?;
        // The posterior needs all alpha rows. Loss-only evaluation keeps the
        // current row and reads predecessors right-to-left before overwriting.
        let rows = if tracking { length } else { length.min(1) };
        let elements = rows
            .checked_mul(states)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("CTC lattice size overflow".into()))?;
        let label = |s: usize| {
            if s.is_multiple_of(2) {
                options.blank
            } else {
                target[s / 2]
            }
        };
        let emission = |t: usize, s: usize| data[(t * batch + n) * classes + label(s)];
        let mut alpha = vec![f64::NEG_INFINITY; elements];
        alpha[0] = emission(0, 0);
        if states > 1 {
            alpha[1] = emission(0, 1);
        }
        for t in 1..length {
            let previous = if tracking { (t - 1) * states } else { 0 };
            let current = if tracking { t * states } else { 0 };
            let reachable = states.min(t.saturating_add(1).saturating_mul(2));
            for s in (0..reachable).rev() {
                let mut value = alpha[previous + s];
                if s > 0 {
                    value = logadd(value, alpha[previous + s - 1]);
                }
                if s > 1 && label(s) != options.blank && label(s) != label(s - 2) {
                    value = logadd(value, alpha[previous + s - 2]);
                }
                alpha[current + s] = value + emission(t, s);
            }
        }
        let last = (rows - 1) * states;
        let mut log_z = alpha[last + states - 1];
        if states > 1 {
            log_z = logadd(log_z, alpha[last + states - 2]);
        }
        if log_z == f64::NEG_INFINITY {
            losses[n] = fail(&mut dx);
            continue;
        }
        losses[n] = -log_z;
        if !tracking {
            continue;
        }
        let mut beta = vec![f64::NEG_INFINITY; states];
        beta[states - 1] = 0.0;
        if states > 1 {
            beta[states - 2] = 0.0;
        }
        for t in (0..length).rev() {
            for c in 0..classes {
                let i = (t * batch + n) * classes + c;
                // Native CTC's log-probability VJP is undefined at log(0),
                // including when other classes still give a finite sequence loss.
                dx[i] = if data[i] == f64::NEG_INFINITY {
                    f64::NAN
                } else {
                    data[i].exp()
                };
            }
            for s in 0..states {
                let posterior = (alpha[t * states + s] + beta[s] - log_z).exp();
                dx[(t * batch + n) * classes + label(s)] -= posterior;
                // This row is consumed left-to-right so the successor states
                // s+1 and s+2 still hold their original values.
                if t == 0 {
                    continue;
                }
                let mut value = beta[s] + emission(t, s);
                if s + 1 < states {
                    value = logadd(value, beta[s + 1] + emission(t, s + 1));
                }
                if s + 2 < states && label(s) != options.blank && label(s) != label(s + 2) {
                    value = logadd(value, beta[s + 2] + emission(t, s + 2));
                }
                beta[s] = value;
            }
        }
    }
    if options.reduction == Reduction::Mean {
        for (n, loss) in losses.iter_mut().enumerate() {
            let divisor = targets[n].len().max(1) as f64;
            *loss /= divisor;
            if !tracking {
                continue;
            }
            for t in 0..time {
                for c in 0..classes {
                    dx[(t * batch + n) * classes + c] /= divisor;
                }
            }
        }
    }
    if !tracking {
        return reduce(
            Tensor::new_with_dtype(losses, [batch], log_probabilities.dtype())?,
            options.reduction,
        );
    }
    let raw = Tensor::operation(
        losses,
        vec![batch],
        vec![log_probabilities.clone()],
        move |g| {
            Ok(vec![
                dx.iter()
                    .enumerate()
                    .map(|(i, v)| v * g[(i / classes) % batch])
                    .collect(),
            ])
        },
    )?;
    reduce(raw, options.reduction)
}
