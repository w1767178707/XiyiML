//! Pairwise SNN objectives. Keep both branches of the self-similarity derivative.
use super::*;
use xiyiml::snn::functional::{Kernel as SpikeKernel, SimilarityLoss};

enum Pair {
    Dot,
    Polynomial(f32),
    Sigmoid(f32),
    Gaussian(f32),
}
impl Pair {
    fn new(k: SpikeKernel) -> Result<Self> {
        match k {
            SpikeKernel::Linear => Ok(Self::Dot),
            SpikeKernel::Polynomial(n) if n <= 1 << 24 => Ok(Self::Polynomial(n as f32)),
            SpikeKernel::Sigmoid(a) if (a as f32).is_finite() => Ok(Self::Sigmoid(a as f32)),
            SpikeKernel::Gaussian(s)
                if s > 0. && s.is_finite() && ((-0.5 / s / s) as f32).is_finite() =>
            {
                Ok(Self::Gaussian((-0.5 / s / s) as f32))
            }
            _ => Err(invalid("invalid F32 spike kernel parameter")),
        }
    }

    // Return the untransformed score as well as the value needed for the VJP.
    fn evaluate(&self, x: &GpuTensor, y: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let dot = x.matmul_transposed(y)?;
        let result = match *self {
            Self::Dot => dot.clone(),
            Self::Polynomial(0.) => dot.affine(0., 1.)?,
            Self::Polynomial(n) => dot.powf(n)?,
            Self::Sigmoid(a) => dot.scale(a)?.sigmoid()?,
            Self::Gaussian(a) => {
                let xx = x.square()?.sum_dim(1, true)?;
                let yy = if std::ptr::eq(x, y) {
                    xx.transpose(0, 1)?
                } else {
                    y.square()?.sum_dim(1, false)?
                };
                let dist = xx.add(&yy)?.sub(&dot.scale(2.)?)?;
                let result = dist.clamp(0., f32::MAX)?.scale(a)?.exp()?;
                return Ok((dist, result));
            }
        };
        Ok((dot, result))
    }
}

/// Pairwise F32 kernel matrix for [N,D] and [M,D] rows.
pub fn kernel_dot_product(x: &GpuTensor, y: &GpuTensor, kernel: SpikeKernel) -> Result<GpuTensor> {
    check(&x.gpu, &[x, y])?;
    if x.shape.len() != 2 || y.shape.len() != 2 || x.shape[1] != y.shape[1] {
        return Err(invalid("expected two matrices with the same feature width"));
    }
    x.gpu.segment(|| Ok(Pair::new(kernel)?.evaluate(x, y)?.1))
}

fn symmetric(x: &GpuTensor) -> Result<GpuTensor> {
    x.add(&x.transpose(0, 1)?)
}

/// Mean pairwise loss on [batch,...] spikes and [batch,classes] F32 labels.
/// The returned gradient is with respect to spikes. Labels are constant.
pub fn spike_similar_loss(
    spikes: &GpuTensor,
    labels: &GpuTensor,
    kernel: SpikeKernel,
    kind: SimilarityLoss,
) -> Result<Objective> {
    check(&spikes.gpu, &[spikes, labels])?;
    if spikes.shape.len() < 2 || labels.shape.len() != 2 || labels.shape[0] != spikes.shape[0] {
        return Err(invalid(
            "expected [batch,...] spikes and [batch,classes] labels",
        ));
    }
    let pair = Pair::new(kernel)?;
    spikes.gpu.segment(|| {
        let n = spikes.shape[0];
        let x = spikes.reshape(&[n, spikes.numel() / n])?;
        let target = labels.matmul_transposed(labels)?.clamp(f32::MIN, 1.)?;
        let (raw, mut score) = pair.evaluate(&x, &x)?;
        let mut cosine = None;
        if matches!(pair, Pair::Dot) {
            let norms = x.square()?.sum_dim(1, true)?.sqrt()?;
            let denom = norms.matmul_transposed(&norms)?.affine(1., 1e-8)?;
            let ratio = raw.div(&denom)?;
            score = ratio.clamp(-1., 1.)?;
            cosine = Some((norms, denom, ratio));
        }
        let (value, mut grads) = match kind {
            SimilarityLoss::Mse => mse_with_reduction(&score, &target, Reduction::Mean),
            SimilarityLoss::L1 => mae_with_reduction(&score, &target, Reduction::Mean),
            SimilarityLoss::Bce => binary_cross_entropy(&score, &target, None, Reduction::Mean),
        }?;
        let grad = grads.remove(0);
        let dx = match pair {
            Pair::Dot => {
                let (norms, denom, ratio) = cosine.unwrap();
                // op 60 differentiates an inclusive clamp. The norm derivative
                // of an exactly silent row is zero, while d(dot)/dx still applies.
                let g = ratio.map(60, -1., 1., Some(&grad))?.div(&denom)?;
                let dn = symmetric(&g.mul(&ratio)?)?.matmul(&norms)?;
                let scale = dn.div(&norms.clamp(f32::MIN_POSITIVE, f32::MAX)?)?;
                symmetric(&g)?.matmul(&x)?.sub(&x.mul(&scale)?)?
            }
            Pair::Polynomial(0.) => x.scale(0.)?,
            Pair::Polynomial(p) => symmetric(&raw.powf_vjp(p, &grad)?)?.matmul(&x)?,
            Pair::Sigmoid(a) => {
                let g = grad.mul(&score)?.mul(&score.affine(-1., 1.)?)?.scale(a)?;
                symmetric(&g)?.matmul(&x)?
            }
            Pair::Gaussian(a) => {
                let g = raw.map(60, 0., f32::MAX, Some(&grad.mul(&score)?))?;
                let g = symmetric(&g)?;
                x.mul(&g.sum_dim(1, true)?)?
                    .sub(&g.matmul(&x)?)?
                    .scale(2. * a)?
            }
        };
        Ok((value, vec![dx.reshape(spikes.shape())?]))
    })
}
