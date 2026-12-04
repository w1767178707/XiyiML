//! Explicit, seeded parameter initialization. Writes preserve Tensor identity and
//! invalidate old graphs; failed initialization leaves both values and RNG intact.
use crate::{Error, Result, Tensor, linalg, random::Rng};

#[derive(Clone, Copy, Debug)]
pub enum Nonlinearity {
    Linear,
    Sigmoid,
    Tanh,
    Relu,
    LeakyRelu(f64),
    Selu,
}
#[derive(Clone, Copy, Debug)]
pub enum FanMode {
    FanIn,
    FanOut,
}
pub fn calculate_gain(nonlinearity: Nonlinearity) -> Result<f64> {
    Ok(match nonlinearity {
        Nonlinearity::Linear | Nonlinearity::Sigmoid => 1.0,
        Nonlinearity::Tanh => 5.0 / 3.0,
        Nonlinearity::Relu => 2.0_f64.sqrt(),
        Nonlinearity::LeakyRelu(slope) if slope.is_finite() => 2.0_f64.sqrt() / slope.hypot(1.0),
        Nonlinearity::LeakyRelu(_) => {
            return Err(Error::InvalidArgument(
                "leaky ReLU slope must be finite".into(),
            ));
        }
        Nonlinearity::Selu => 0.75,
    })
}
pub fn calculate_fan_in_and_fan_out(tensor: &Tensor) -> Result<(usize, usize)> {
    let shape = tensor.shape();
    if shape.len() < 2 {
        return Err(Error::InvalidShape(
            "fan calculation requires rank at least two".into(),
        ));
    }
    let overflow = || Error::InvalidShape("fan size overflow".into());
    let receptive = shape[2..]
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d).ok_or_else(overflow))?;
    Ok((
        shape[1].checked_mul(receptive).ok_or_else(overflow)?,
        shape[0].checked_mul(receptive).ok_or_else(overflow)?,
    ))
}
fn validate(tensor: &Tensor) -> Result<()> {
    if !tensor.dtype().is_floating() || !tensor.is_leaf() {
        return Err(Error::InvalidArgument(
            "initialization requires a floating leaf tensor".into(),
        ));
    }
    Ok(())
}
fn assign(tensor: &Tensor, values: Vec<f64>) -> Result<()> {
    if values
        .iter()
        .any(|&x| !tensor.dtype().can_represent_finite(x))
    {
        return Err(Error::InvalidArgument(
            "initialization produced nonfinite or unrepresentable values".into(),
        ));
    }
    tensor.assign(&values)
}
fn randomize(
    tensor: &Tensor,
    rng: &mut Rng,
    generate: impl FnOnce(&mut Rng) -> Result<Vec<f64>>,
) -> Result<()> {
    validate(tensor)?;
    let mut candidate = rng.clone();
    let values = generate(&mut candidate)?;
    assign(tensor, values)?;
    *rng = candidate;
    Ok(())
}
pub fn constant(tensor: &Tensor, value: f64) -> Result<()> {
    validate(tensor)?;
    assign(tensor, vec![value; tensor.numel()])
}
pub fn zeros(tensor: &Tensor) -> Result<()> {
    constant(tensor, 0.0)
}
pub fn ones(tensor: &Tensor) -> Result<()> {
    constant(tensor, 1.0)
}
pub fn uniform(tensor: &Tensor, low: f64, high: f64, rng: &mut Rng) -> Result<()> {
    if !low.is_finite() || !high.is_finite() || low > high {
        return Err(Error::InvalidArgument(
            "uniform bounds must be finite and ordered".into(),
        ));
    }
    randomize(tensor, rng, |r| {
        Ok((0..tensor.numel())
            .map(|_| {
                let u = r.uniform();
                (1.0 - u) * low + u * high
            })
            .collect())
    })
}
pub fn normal(tensor: &Tensor, mean: f64, std: f64, rng: &mut Rng) -> Result<()> {
    if !mean.is_finite() || !std.is_finite() || std < 0.0 {
        return Err(Error::InvalidArgument(
            "normal needs finite mean and nonnegative std".into(),
        ));
    }
    randomize(tensor, rng, |r| {
        Ok((0..tensor.numel())
            .map(|_| mean + std * r.normal())
            .collect())
    })
}
fn positive_gain(gain: f64) -> Result<()> {
    if !gain.is_finite() || gain < 0.0 {
        return Err(Error::InvalidArgument(
            "gain must be finite and nonnegative".into(),
        ));
    }
    Ok(())
}
pub fn xavier_uniform(tensor: &Tensor, gain: f64, rng: &mut Rng) -> Result<()> {
    positive_gain(gain)?;
    let (input, output) = calculate_fan_in_and_fan_out(tensor)?;
    if tensor.numel() == 0 {
        return constant(tensor, 0.0);
    }
    let bound = gain * (6.0 / (input as f64 + output as f64)).sqrt();
    uniform(tensor, -bound, bound, rng)
}
pub fn xavier_normal(tensor: &Tensor, gain: f64, rng: &mut Rng) -> Result<()> {
    positive_gain(gain)?;
    let (input, output) = calculate_fan_in_and_fan_out(tensor)?;
    if tensor.numel() == 0 {
        return constant(tensor, 0.0);
    }
    normal(
        tensor,
        0.0,
        gain * (2.0 / (input as f64 + output as f64)).sqrt(),
        rng,
    )
}
fn kaiming_std(tensor: &Tensor, mode: FanMode, nonlinearity: Nonlinearity) -> Result<f64> {
    let (input, output) = calculate_fan_in_and_fan_out(tensor)?;
    let fan = match mode {
        FanMode::FanIn => input,
        FanMode::FanOut => output,
    };
    let gain = calculate_gain(nonlinearity)?;
    if fan == 0 {
        return Ok(0.0);
    }
    Ok(gain / (fan as f64).sqrt())
}
pub fn kaiming_uniform(
    tensor: &Tensor,
    mode: FanMode,
    nonlinearity: Nonlinearity,
    rng: &mut Rng,
) -> Result<()> {
    let bound = 3.0_f64.sqrt() * kaiming_std(tensor, mode, nonlinearity)?;
    uniform(tensor, -bound, bound, rng)
}
pub fn kaiming_normal(
    tensor: &Tensor,
    mode: FanMode,
    nonlinearity: Nonlinearity,
    rng: &mut Rng,
) -> Result<()> {
    normal(tensor, 0.0, kaiming_std(tensor, mode, nonlinearity)?, rng)
}
pub fn eye(tensor: &Tensor) -> Result<()> {
    validate(tensor)?;
    let shape = tensor.shape();
    if shape.len() != 2 {
        return Err(Error::InvalidShape(
            "eye initialization requires a matrix".into(),
        ));
    }
    let mut values = vec![0.0; tensor.numel()];
    for i in 0..shape[0].min(shape[1]) {
        values[i * shape[1] + i] = 1.0;
    }
    assign(tensor, values)
}
pub fn dirac(tensor: &Tensor, groups: usize) -> Result<()> {
    validate(tensor)?;
    let shape = tensor.shape();
    if !(3..=5).contains(&shape.len()) || groups == 0 || !shape[0].is_multiple_of(groups) {
        return Err(Error::InvalidShape("Dirac initialization needs 3D/4D/5D convolution weights and output channels divisible by positive groups".into()));
    }
    let mut values = vec![0.0; tensor.numel()];
    let channels = shape[0] / groups;
    if values.is_empty() {
        return Ok(());
    }
    for group in 0..groups {
        for channel in 0..channels.min(shape[1]) {
            let mut at = (group * channels + channel) * shape[1] + channel;
            for &dim in &shape[2..] {
                at = at * dim + dim / 2;
            }
            if !values.is_empty() {
                values[at] = 1.0;
            }
        }
    }
    assign(tensor, values)
}
/// A semi-orthogonal flattened matrix, with QR signs corrected before scaling.
pub fn orthogonal(tensor: &Tensor, gain: f64, rng: &mut Rng) -> Result<()> {
    if !gain.is_finite() {
        return Err(Error::InvalidArgument(
            "orthogonal gain must be finite".into(),
        ));
    }
    validate(tensor)?;
    let shape = tensor.shape();
    if shape.len() < 2 {
        return Err(Error::InvalidShape(
            "orthogonal initialization requires rank at least two".into(),
        ));
    }
    if tensor.numel() == 0 {
        return Ok(());
    }
    let rows = shape[0];
    let cols = tensor.numel() / rows;
    randomize(tensor, rng, |r| {
        let transpose = rows < cols;
        let (m, n) = if transpose {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let sample = Tensor::new((0..m * n).map(|_| r.normal()).collect(), vec![m, n])?;
        let (q, upper) = linalg::qr(&sample)?;
        let upper = upper.data();
        let mut values = q.data();
        for i in 0..m {
            for j in 0..n {
                values[i * n + j] *= gain * if upper[j * n + j] >= 0.0 { 1.0 } else { -1.0 };
            }
        }
        if transpose {
            let mut transposed = vec![0.0; values.len()];
            for i in 0..m {
                for j in 0..n {
                    transposed[j * m + i] = values[i * n + j];
                }
            }
            values = transposed;
        }
        Ok(values)
    })
}
/// Initialize a matrix with a per-column fraction of exact zeros.
pub fn sparse(tensor: &Tensor, sparsity: f64, std: f64, rng: &mut Rng) -> Result<()> {
    let shape = tensor.shape();
    if shape.len() != 2
        || !sparsity.is_finite()
        || !(0.0..=1.0).contains(&sparsity)
        || !std.is_finite()
        || std < 0.0
    {
        return Err(Error::InvalidArgument(
            "sparse initialization needs a matrix, sparsity in [0,1] and finite nonnegative std"
                .into(),
        ));
    }
    randomize(tensor, rng, |r| {
        let mut values: Vec<_> = (0..tensor.numel()).map(|_| std * r.normal()).collect();
        if values.is_empty() {
            return Ok(values);
        }
        let zero_count = (sparsity * shape[0] as f64).ceil() as usize;
        let mut rows: Vec<_> = (0..shape[0]).collect();
        for column in 0..shape[1] {
            r.shuffle(&mut rows);
            for &row in &rows[..zero_count] {
                values[row * shape[1] + column] = 0.0;
            }
        }
        Ok(values)
    })
}
/// Sample a bounded normal without an unbounded rejection loop. Uses uniform
/// rejection for narrow central intervals and exponential rejection in tails.
pub fn trunc_normal(
    tensor: &Tensor,
    mean: f64,
    std: f64,
    low: f64,
    high: f64,
    rng: &mut Rng,
) -> Result<()> {
    if !mean.is_finite()
        || !std.is_finite()
        || std <= 0.0
        || !low.is_finite()
        || !high.is_finite()
        || low >= high
    {
        return Err(Error::InvalidArgument(
            "truncated normal requires finite parameters, positive std and low < high".into(),
        ));
    }
    let a = (low - mean) / std;
    let b = (high - mean) / std;
    if !a.is_finite() || !b.is_finite() || a >= b {
        return Err(Error::InvalidArgument(
            "standardized truncated normal bounds overflow".into(),
        ));
    }
    randomize(tensor, rng, |r| {
        let mut values = Vec::with_capacity(tensor.numel());
        for _ in 0..tensor.numel() {
            let (a, b, sign) = if b < 0.0 { (-b, -a, -1.0) } else { (a, b, 1.0) };
            let mode = a.max(0.0);
            let tail = a > 1.0 && b - a > 1.0 / a;
            let rate = if tail {
                0.5 * a + 0.5 * a.hypot(2.0)
            } else {
                0.0
            };
            let mut sample = None;
            for _ in 0..1_000_000 {
                let x = if tail {
                    a - (1.0 - r.uniform()).ln() / rate
                } else if b - a < 2.0 || a > 0.0 {
                    a + (b - a) * r.uniform()
                } else {
                    r.normal()
                };
                if x < a || x > b {
                    continue;
                }
                let accepted = if tail {
                    r.uniform() <= (-0.5 * (x - rate).powi(2)).exp()
                } else if b - a < 2.0 || a > 0.0 {
                    r.uniform() <= (-0.5 * (x - mode) * (x + mode)).exp()
                } else {
                    true
                };
                if accepted {
                    sample = Some((mean + std * sign * x).clamp(low, high));
                    break;
                }
            }
            values.push(sample.ok_or_else(|| {
                Error::InvalidArgument("truncated normal sampling did not converge".into())
            })?);
        }
        Ok(values)
    })
}
