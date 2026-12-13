use super::*;

/// Evaluate one monotonic piece at time t. Return the signed response and its time derivative.
/// The second callback writes the response derivatives with respect to one parameter row.
pub trait Response {
    fn evaluate(&self, time: f64, piece: usize, parameters: &[f64]) -> (f64, f64);
    fn derivatives(&self, time: f64, piece: usize, parameters: &[f64], gradient: &mut [f64]);
}

pub(super) fn rising(
    mut lo: f64,
    mut hi: f64,
    mut f: impl FnMut(f64) -> (f64, f64),
) -> Result<f64> {
    let mut t = lo + (hi - lo) * 0.5;
    for _ in 0..2200 {
        if t <= lo || t >= hi || hi - lo <= 4. * f64::EPSILON * hi.abs().max(lo.abs()) {
            return Ok(hi);
        }
        let (y, slope) = f(t);
        if !y.is_finite() {
            return Err(invalid("nonfinite response during root search"));
        }
        if y == 0. {
            return Ok(t);
        }
        if y < 0. {
            lo = t;
        } else {
            hi = t;
        }
        let trial = t - y / slope;
        let width = hi - lo;
        t = if slope > 0. && trial > lo + width * 0.1 && trial < hi - width * 0.1 {
            trial
        } else {
            lo + 0.5 * width
        };
    }
    Err(invalid("first-spike root did not converge"))
}

/// Solve independent rows with fixed monotonic boundaries. Mark extrema to exclude
/// tangential contacts. Silent rows return positive infinity and have zero gradient.
pub fn first_spike_time<R: Response + 'static>(
    response: R,
    boundaries: &Tensor,
    extrema: Option<&Tensor>,
    parameters: &Tensor,
) -> Result<Tensor> {
    let shape = boundaries.shape();
    let ps = parameters.shape();
    let dtype = parameters.dtype();
    if shape.len() < 2
        || shape.last().copied().unwrap_or(0) < 2
        || ps.len() != shape.len()
        || ps[..ps.len() - 1] != shape[..shape.len() - 1]
        || ps.last() == Some(&0)
        || !matches!(dtype, DType::F32 | DType::F64)
        || boundaries.dtype() != dtype
        || boundaries.requires_grad()
    {
        return Err(invalid(
            "fixed monotone interval grid and parameter rows required",
        ));
    }
    let n = *shape.last().unwrap();
    let width = *ps.last().unwrap();
    let output = shape[..shape.len() - 1].to_vec();
    let rows = checked(&output)?;
    let mark = if let Some(m) = extrema {
        let mut dims = output.clone();
        dims.extend([n - 1, 2]);
        if m.shape() != dims || m.dtype() != DType::Bool {
            return Err(invalid("extrema must mark both ends of each interval"));
        }
        Some(m.data_bool()?)
    } else {
        None
    };
    let xs = boundaries.data();
    let params = parameters.data();
    finite(dtype, &xs)?;
    finite(dtype, &params)?;
    let mut roots = vec![f64::INFINITY; rows];
    let mut pieces = vec![0; rows];
    let eps = if dtype == DType::F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    for (row, grid) in xs.chunks_exact(n).enumerate() {
        if !grid.is_sorted() {
            return Err(invalid("decreasing root boundaries"));
        }
        let p = &params[row * width..(row + 1) * width];
        for (piece, pair) in grid.windows(2).enumerate() {
            let (l, r) = (pair[0], pair[1]);
            if l == r {
                continue;
            }
            let f = |t| response.evaluate(t, piece, p);
            let a = f(l).0;
            let b = f(r).0;
            if !a.is_finite() || !b.is_finite() {
                return Err(invalid("invalid response at interval boundary"));
            }
            let marked = |side: usize| {
                mark.as_ref()
                    .is_some_and(|m| m[2 * (row * (n - 1) + piece) + side])
            };
            let reaches = if marked(1) {
                b > 64. * eps * (1. + a.abs() + b.abs())
            } else {
                b >= 0.
            };
            if (a < 0. && reaches) || (a == 0. && b > 0. && !marked(0)) {
                let root = if a == 0. {
                    l
                } else if b == 0. {
                    r
                } else {
                    rising(l, r, f)?
                };
                let (res, slope) = f(root);
                if !res.is_finite()
                    || !slope.is_finite()
                    || res.abs()
                        > 64. * eps * (1. + a.abs().min(b.abs()) + slope.abs() * root.abs())
                {
                    return Err(invalid("nonzero residual at first spike"));
                }
                roots[row] = root;
                pieces[row] = piece;
                break;
            }
        }
    }
    Tensor::operation(roots.clone(), output, vec![parameters.clone()], move |g| {
        let mut dp = vec![0.; params.len()];
        for (i, grad) in dp.chunks_exact_mut(width).enumerate() {
            if g[i] == 0. || !roots[i].is_finite() {
                continue;
            }
            let p = &params[i * width..(i + 1) * width];
            let slope = response.evaluate(roots[i], pieces[i], p).1;
            if !valid(slope) {
                return Err(invalid("singular spike time derivative"));
            }
            response.derivatives(roots[i], pieces[i], p, grad);
            for x in grad {
                *x *= -g[i] / slope;
            }
        }
        finite(dtype, &dp)?;
        Ok(vec![dp])
    })
}
