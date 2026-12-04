//! Real Gaussian vector events with differentiable dense and low-rank algebra.
use super::*;
use crate::linalg;

fn trans(x: &Tensor) -> Result<Tensor> {
    x.transpose_dim(-2, -1)
}
fn event_size(loc: &Tensor) -> Result<usize> {
    floating(loc)?;
    loc.shape()
        .last()
        .copied()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("Gaussian vector events must have a positive dimension"))
}
fn with_tail(batch: &[usize], tail: &[usize]) -> Result<Vec<usize>> {
    extended(&[], batch, tail)
}
fn vector_value(x: &Tensor, loc: &Tensor) -> Result<()> {
    value(x, loc.dtype(), f64::is_finite)?;
    if x.shape().last() != loc.shape().last() {
        return Err(invalid("Gaussian value event dimension mismatch"));
    }
    Ok(())
}
fn lower_factor(x: &Tensor, n: usize) -> Result<()> {
    floating(x)?;
    let width = shape_size(&[n, n])?;
    let shape = x.shape();
    if shape.len() < 2 || shape[shape.len() - 2..] != [n, n] {
        return Err(invalid("Gaussian scale_tril must end in [event,event]"));
    }
    for matrix in x.data().chunks_exact(width) {
        for i in 0..n {
            if matrix[i * n + i] <= 0. {
                return Err(invalid("Gaussian scale_tril needs a positive diagonal"));
            }
            if (i + 1..n).any(|j| matrix[i * n + j] != 0.) {
                return Err(invalid("Gaussian scale_tril must be lower triangular"));
            }
        }
    }
    Ok(())
}
fn matrix_parameter(loc: &Tensor, matrix: &Tensor) -> Result<usize> {
    let n = event_size(loc)?;
    shape_size(&[n, n])?;
    floating(matrix)?;
    let shape = matrix.shape();
    if matrix.dtype() != loc.dtype() || shape.len() < 2 || shape[shape.len() - 2..] != [n, n] {
        return Err(invalid(
            "Gaussian matrix needs matching dtype and event dimensions",
        ));
    }
    Ok(n)
}

/// A Gaussian with one vector-valued event. Construct from exactly one of a
/// covariance, precision, or lower Cholesky factor. Parameters are broadcast
/// across batch axes. Rebuild after a parameter update, as for other distributions.
#[derive(Clone, Debug)]
pub struct MultivariateNormal {
    loc: Tensor,
    scale_tril: Tensor,
}
impl MultivariateNormal {
    pub fn new(loc: &Tensor, covariance_matrix: &Tensor) -> Result<Self> {
        Self::from_covariance_matrix(loc, covariance_matrix)
    }
    pub fn from_covariance_matrix(loc: &Tensor, covariance: &Tensor) -> Result<Self> {
        matrix_parameter(loc, covariance)?;
        Self::from_scale_tril(loc, &linalg::cholesky(covariance, false)?)
    }
    pub fn from_precision_matrix(loc: &Tensor, precision: &Tensor) -> Result<Self> {
        matrix_parameter(loc, precision)?;
        // Cholesky validates symmetry/positive definiteness before inversion.
        let factor = linalg::cholesky(precision, false)?;
        let n = event_size(loc)?;
        let covariance = linalg::cholesky_solve(
            &Tensor::eye(n, precision.dtype())?.expand(&precision.shape())?,
            &factor,
            false,
        )?;
        Self::from_covariance_matrix(loc, &covariance)
    }
    pub fn from_scale_tril(loc: &Tensor, scale_tril: &Tensor) -> Result<Self> {
        let n = matrix_parameter(loc, scale_tril)?;
        lower_factor(scale_tril, n)?;
        let ls = loc.shape();
        let ms = scale_tril.shape();
        let batch = broadcast(&ls[..ls.len() - 1], &ms[..ms.len() - 2])?;
        Ok(Self {
            loc: loc.expand(&with_tail(&batch, &[n])?)?,
            scale_tril: scale_tril.expand(&with_tail(&batch, &[n, n])?)?,
        })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn scale_tril(&self) -> &Tensor {
        &self.scale_tril
    }
    pub fn covariance_matrix(&self) -> Result<Tensor> {
        self.scale_tril.matmul(&trans(&self.scale_tril)?)
    }
    pub fn precision_matrix(&self) -> Result<Tensor> {
        let n = self.event_shape()[0];
        self.precision_apply(&Tensor::eye(n, self.loc.dtype())?.expand(&self.scale_tril.shape())?)
    }
    pub fn expand(&self, batch: &[usize]) -> Result<Self> {
        let n = self.event_shape()[0];
        Self::from_scale_tril(
            &self.loc.expand(&with_tail(batch, &[n])?)?,
            &self.scale_tril.expand(&with_tail(batch, &[n, n])?)?,
        )
    }
}

trait Gaussian {
    fn location(&self) -> &Tensor;
    fn logdet(&self) -> Result<Tensor>;
    fn mahalanobis(&self, diff: &Tensor) -> Result<Tensor>;
    fn precision_apply(&self, b: &Tensor) -> Result<Tensor>;
    fn precision_diagonal(&self) -> Result<Tensor>;
    fn trace_under<Q: Gaussian>(&self, q: &Q) -> Result<Tensor>;
}
impl Gaussian for MultivariateNormal {
    fn location(&self) -> &Tensor {
        &self.loc
    }
    fn logdet(&self) -> Result<Tensor> {
        self.scale_tril
            .diagonal(0, -2, -1)?
            .log()?
            .sum_dim(-1, false)?
            .scale(2.)
    }
    fn mahalanobis(&self, diff: &Tensor) -> Result<Tensor> {
        linalg::solve_triangular(&self.scale_tril, &diff.unsqueeze(-1)?, false, true, false)?
            .square()?
            .sum_dims(&[-2, -1], false)
    }
    fn precision_apply(&self, b: &Tensor) -> Result<Tensor> {
        linalg::cholesky_solve(b, &self.scale_tril, false)
    }
    fn precision_diagonal(&self) -> Result<Tensor> {
        let n = self.event_shape()[0];
        linalg::solve_triangular(
            &self.scale_tril,
            &Tensor::eye(n, self.loc.dtype())?.expand(&self.scale_tril.shape())?,
            false,
            true,
            false,
        )?
        .square()?
        .sum_dim(-2, false)
    }
    fn trace_under<Q: Gaussian>(&self, q: &Q) -> Result<Tensor> {
        q.precision_apply(&self.covariance_matrix()?)?
            .diagonal(0, -2, -1)?
            .sum_dim(-1, false)
    }
}
impl Distribution for MultivariateNormal {
    fn batch_shape(&self) -> Vec<usize> {
        let mut s = self.loc.shape();
        s.pop();
        s
    }
    fn event_shape(&self) -> Vec<usize> {
        vec![*self.loc.shape().last().unwrap()]
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.loc.clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.scale_tril.square()?.sum_dim(-1, false)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.logdet()?
            .add_scalar(self.event_shape()[0] as f64 * (1. + TAU.ln()))?
            .scale(0.5)
    }
    /// Finite values only; event dimension must match. Sample/batch axes broadcast.
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        vector_value(x, &self.loc)?;
        self.mahalanobis(&x.sub(&self.loc)?)?
            .add(&self.logdet()?)?
            .add_scalar(self.event_shape()[0] as f64 * TAU.ln())?
            .scale(-0.5)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        lower_factor(&self.scale_tril, self.event_shape()[0])?;
        floating(&self.loc)?;
        let shape = extended(sample, &self.batch_shape(), &self.event_shape())?;
        let eps = noise(&shape, self.loc.dtype(), rng, true)?;
        self.scale_tril
            .matmul(&eps.unsqueeze(-1)?)?
            .squeeze(Some(-1))?
            .add(&self.loc)
    }
}

/// Covariance `F F^T + diag(d)`. Density, entropy, sampling and low-rank/low-rank
/// KL use Woodbury/determinant identities without a dense event workspace.
/// Dense properties and KL pairs involving a dense Gaussian may allocate D².
#[derive(Clone, Debug)]
pub struct LowRankMultivariateNormal {
    loc: Tensor,
    cov_factor: Tensor,
    cov_diag: Tensor,
    capacitance_tril: Option<Tensor>,
}
impl LowRankMultivariateNormal {
    pub fn new(loc: &Tensor, cov_factor: &Tensor, cov_diag: &Tensor) -> Result<Self> {
        let n = event_size(loc)?;
        floating(cov_factor)?;
        positive(cov_diag)?;
        let (ls, fs, ds) = (loc.shape(), cov_factor.shape(), cov_diag.shape());
        if fs.len() < 2
            || fs[fs.len() - 2] != n
            || ds.last() != Some(&n)
            || loc.dtype() != cov_factor.dtype()
            || loc.dtype() != cov_diag.dtype()
        {
            return Err(invalid(
                "low-rank Gaussian parameters need matching dtype and event dimension",
            ));
        }
        let rank = fs[fs.len() - 1];
        let batch = broadcast(
            &broadcast(&ls[..ls.len() - 1], &fs[..fs.len() - 2])?,
            &ds[..ds.len() - 1],
        )?;
        let loc = loc.expand(&with_tail(&batch, &[n])?)?;
        let cov_factor = cov_factor.expand(&with_tail(&batch, &[n, rank])?)?;
        let cov_diag = cov_diag.expand(&with_tail(&batch, &[n])?)?;
        let capacitance_tril = if rank == 0 {
            None
        } else {
            let capacitance = trans(&cov_factor)?
                .matmul(&cov_factor.div(&cov_diag.unsqueeze(-1)?)?)?
                .add(&Tensor::eye(rank, loc.dtype())?)?;
            Some(linalg::cholesky(&capacitance, false)?)
        };
        Ok(Self {
            loc,
            cov_factor,
            cov_diag,
            capacitance_tril,
        })
    }
    pub fn loc(&self) -> &Tensor {
        &self.loc
    }
    pub fn cov_factor(&self) -> &Tensor {
        &self.cov_factor
    }
    pub fn cov_diag(&self) -> &Tensor {
        &self.cov_diag
    }
    pub fn rank(&self) -> usize {
        *self.cov_factor.shape().last().unwrap()
    }
    pub fn covariance_matrix(&self) -> Result<Tensor> {
        self.cov_factor
            .matmul(&trans(&self.cov_factor)?)?
            .add(&self.cov_diag.diag_embed(0, -2, -1)?)
    }
    pub fn scale_tril(&self) -> Result<Tensor> {
        linalg::cholesky(&self.covariance_matrix()?, false)
    }
    pub fn precision_matrix(&self) -> Result<Tensor> {
        let n = self.event_shape()[0];
        let identity =
            Tensor::eye(n, self.loc.dtype())?.expand(&with_tail(&self.batch_shape(), &[n, n])?)?;
        self.precision_apply(&identity)
    }
    pub fn expand(&self, batch: &[usize]) -> Result<Self> {
        let (n, r) = (self.event_shape()[0], self.rank());
        Self::new(
            &self.loc.expand(&with_tail(batch, &[n])?)?,
            &self.cov_factor.expand(&with_tail(batch, &[n, r])?)?,
            &self.cov_diag.expand(&with_tail(batch, &[n])?)?,
        )
    }
}
impl Gaussian for LowRankMultivariateNormal {
    fn location(&self) -> &Tensor {
        &self.loc
    }
    fn logdet(&self) -> Result<Tensor> {
        let diagonal = self.cov_diag.log()?.sum_dim(-1, false)?;
        match &self.capacitance_tril {
            None => Ok(diagonal),
            Some(l) => diagonal.add(
                &l.diagonal(0, -2, -1)?
                    .log()?
                    .sum_dim(-1, false)?
                    .scale(2.)?,
            ),
        }
    }
    fn mahalanobis(&self, diff: &Tensor) -> Result<Tensor> {
        let diag = diff.square()?.div(&self.cov_diag)?.sum_dim(-1, false)?;
        let Some(l) = &self.capacitance_tril else {
            return Ok(diag);
        };
        let rhs = trans(&self.cov_factor)?.matmul(&diff.div(&self.cov_diag)?.unsqueeze(-1)?)?;
        let correction = linalg::solve_triangular(l, &rhs, false, true, false)?
            .square()?
            .sum_dims(&[-2, -1], false)?;
        diag.sub(&correction)
    }
    fn precision_apply(&self, b: &Tensor) -> Result<Tensor> {
        let divided = b.div(&self.cov_diag.unsqueeze(-1)?)?;
        let Some(l) = &self.capacitance_tril else {
            return Ok(divided);
        };
        let rhs = trans(&self.cov_factor)?.matmul(&divided)?;
        divided.sub(
            &self
                .cov_factor
                .div(&self.cov_diag.unsqueeze(-1)?)?
                .matmul(&linalg::cholesky_solve(&rhs, l, false)?)?,
        )
    }
    fn precision_diagonal(&self) -> Result<Tensor> {
        let diagonal = self.cov_diag.reciprocal()?;
        let Some(l) = &self.capacitance_tril else {
            return Ok(diagonal);
        };
        let rhs = trans(&self.cov_factor.div(&self.cov_diag.unsqueeze(-1)?)?)?;
        diagonal.sub(
            &linalg::solve_triangular(l, &rhs, false, true, false)?
                .square()?
                .sum_dim(-2, false)?,
        )
    }
    fn trace_under<Q: Gaussian>(&self, q: &Q) -> Result<Tensor> {
        let diag = self
            .cov_diag
            .mul(&q.precision_diagonal()?)?
            .sum_dim(-1, false)?;
        if self.rank() == 0 {
            return Ok(diag);
        }
        diag.add(
            &self
                .cov_factor
                .mul(&q.precision_apply(&self.cov_factor)?)?
                .sum_dims(&[-2, -1], false)?,
        )
    }
}
impl Distribution for LowRankMultivariateNormal {
    fn batch_shape(&self) -> Vec<usize> {
        let mut s = self.loc.shape();
        s.pop();
        s
    }
    fn event_shape(&self) -> Vec<usize> {
        vec![*self.loc.shape().last().unwrap()]
    }
    fn has_rsample(&self) -> bool {
        true
    }
    fn mean(&self) -> Result<Tensor> {
        Ok(self.loc.clone())
    }
    fn variance(&self) -> Result<Tensor> {
        self.cov_factor
            .square()?
            .sum_dim(-1, false)?
            .add(&self.cov_diag)
    }
    fn entropy(&self) -> Result<Tensor> {
        self.logdet()?
            .add_scalar(self.event_shape()[0] as f64 * (1. + TAU.ln()))?
            .scale(0.5)
    }
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        vector_value(x, &self.loc)?;
        self.mahalanobis(&x.sub(&self.loc)?)?
            .add(&self.logdet()?)?
            .add_scalar(self.event_shape()[0] as f64 * TAU.ln())?
            .scale(-0.5)
    }
    fn rsample(&self, sample: &[usize], rng: &mut Rng) -> Result<Tensor> {
        floating(&self.loc)?;
        floating(&self.cov_factor)?;
        positive(&self.cov_diag)?;
        let vector_shape = extended(sample, &self.batch_shape(), &self.event_shape())?;
        let rank_shape = extended(sample, &self.batch_shape(), &[self.rank()])?;
        let rank_noise = noise(&rank_shape, self.loc.dtype(), rng, true)?;
        let diag_noise = noise(&vector_shape, self.loc.dtype(), rng, true)?;
        self.cov_factor
            .matmul(&rank_noise.unsqueeze(-1)?)?
            .squeeze(Some(-1))?
            .add(&self.cov_diag.sqrt()?.mul(&diag_noise)?)?
            .add(&self.loc)
    }
}

fn gaussian_kl<P: Gaussian, Q: Gaussian>(p: &P, q: &Q) -> Result<Tensor> {
    if p.location().shape().last() != q.location().shape().last()
        || p.location().dtype() != q.location().dtype()
    {
        return Err(invalid(
            "Gaussian KL needs matching event dimensions and dtype",
        ));
    }
    let n = *p.location().shape().last().unwrap() as f64;
    p.trace_under(q)?
        .add(&q.mahalanobis(&p.location().sub(q.location())?)?)?
        .add(&q.logdet()?)?
        .sub(&p.logdet()?)?
        .add_scalar(-n)?
        .scale(0.5)
}
impl KlDivergence for MultivariateNormal {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        gaussian_kl(self, q)
    }
}
impl KlDivergence for LowRankMultivariateNormal {
    fn kl_divergence(&self, q: &Self) -> Result<Tensor> {
        gaussian_kl(self, q)
    }
}
impl KlDivergence<MultivariateNormal> for LowRankMultivariateNormal {
    fn kl_divergence(&self, q: &MultivariateNormal) -> Result<Tensor> {
        gaussian_kl(self, q)
    }
}
impl KlDivergence<LowRankMultivariateNormal> for MultivariateNormal {
    fn kl_divergence(&self, q: &LowRankMultivariateNormal) -> Result<Tensor> {
        gaussian_kl(self, q)
    }
}
