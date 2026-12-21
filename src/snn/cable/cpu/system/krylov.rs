//! Restarted GMRES for the noncontractive feedback path. Krylov vectors
//! grow linearly with network size, the triangular factor has fixed size.
use crate::Result;

// Short cyclic feedback networks can require the full Krylov space.
// A restart before the cycle closes stalls even on a nonsingular system.
pub(super) const RESTART: usize = 32;

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn axpy(dst: &mut [f64], a: f64, src: &[f64]) {
    for (d, x) in dst.iter_mut().zip(src) {
        *d += a * x;
    }
}

pub(super) fn solve(
    rhs: &[f64],
    max: usize,
    tolerance: f64,
    mut apply: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<Option<Vec<f64>>> {
    let scale = rhs.iter().map(|v| v.abs()).fold(0., f64::max);
    let n = rhs.len();
    let mut x = vec![0.; n];
    if scale == 0. && rhs.iter().all(|v| *v == 0.) {
        return Ok(Some(x));
    }
    // Normalize to avoid squaring the upstream gradient's magnitude.
    let b: Vec<_> = rhs.iter().map(|v| v / scale).collect();
    let mut residual = b.clone();
    let width = RESTART.min(n).min(max);
    let mut basis = vec![vec![0.; n]; width];
    let mut w = vec![0.; n];
    let mut remaining = max;
    while remaining > 0 {
        let mut h = [[0.; RESTART]; RESTART];
        let mut rotations = [(0., 0.); RESTART];
        let mut g = [0.; RESTART + 1];
        g[0] = dot(&residual, &residual).sqrt();
        if !(g[0] > 0. && g[0].is_finite()) {
            return Ok(None);
        }
        for (v, r) in basis[0].iter_mut().zip(&residual) {
            *v = r / g[0];
        }
        let mut count = width.min(remaining);
        for j in 0..count {
            apply(&basis[j], &mut w)?;
            // Modified Gram-Schmidt and Givens rotations maintain a small
            // triangular least-squares problem, even for directed synapses.
            for i in 0..=j {
                h[i][j] = dot(&w, &basis[i]);
                axpy(&mut w, -h[i][j], &basis[i]);
            }
            let norm = dot(&w, &w).sqrt();
            for i in 0..j {
                let (c, s) = rotations[i];
                let (a, b) = (h[i][j], h[i + 1][j]);
                h[i][j] = c * a + s * b;
                h[i + 1][j] = c * b - s * a;
            }
            let pivot = h[j][j].hypot(norm);
            // The preconditioned operator is I minus a feedback term.
            // Do not invert cancellation noise at a singular fixed point.
            if !(pivot > 16. * f64::EPSILON && pivot.is_finite()) {
                return Ok(None);
            }
            let (c, s) = (h[j][j] / pivot, norm / pivot);
            rotations[j] = (c, s);
            h[j][j] = pivot;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            if g[j + 1].abs() <= tolerance || norm == 0. {
                count = j + 1;
                break;
            }
            if j + 1 < count {
                for (v, x) in basis[j + 1].iter_mut().zip(&w) {
                    *v = x / norm;
                }
            }
        }
        for i in (0..count).rev() {
            let tail = dot(&h[i][i + 1..count], &g[i + 1..count]);
            g[i] = (g[i] - tail) / h[i][i];
            axpy(&mut x, g[i], &basis[i]);
        }
        // Check the original operator, not just the projected residual.
        apply(&x, &mut residual)?;
        for (r, b) in residual.iter_mut().zip(&b) {
            *r = b - *r;
        }
        if residual.iter().all(|v| v.abs() <= tolerance) {
            for v in &mut x {
                *v *= scale;
            }
            return Ok(Some(x));
        }
        remaining -= count;
    }
    Ok(None)
}
