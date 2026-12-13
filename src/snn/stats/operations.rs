use super::{LayerStats, add, invalid, overflow};
use crate::{
    Result, Tensor,
    nn::{BatchNorm1d, Module},
};

/// Logical work under the binary-spike convention. FLOPs count dense
/// arithmetic. MACs and ACs distinguish analog products from spike additions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Operations {
    pub flops: u64,
    pub macs: u64,
    pub acs: u64,
}

fn product(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(1u64, |v, n| v.checked_mul(*n).ok_or_else(overflow))
}

fn binary(values: &[f64]) -> Result<Option<u64>> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite matrix entry"));
    }
    Ok(values
        .iter()
        .all(|v| *v == 0. || *v == 1.)
        .then(|| values.iter().filter(|v| **v == 1.).count() as u64))
}

impl Operations {
    pub fn checked_add(self, other: Self) -> Result<Self> {
        Ok(Self {
            flops: self.flops.checked_add(other.flops).ok_or_else(overflow)?,
            macs: self.macs.checked_add(other.macs).ok_or_else(overflow)?,
            acs: self.acs.checked_add(other.acs).ok_or_else(overflow)?,
        })
    }

    /// Matrix products and equal-batch BMM. Either operand can carry spikes.
    pub fn matmul(x: &Tensor, y: &Tensor) -> Result<Self> {
        Self::matrix(x, y, None, 1., 0.)
    }

    /// Count beta * bias + alpha * (x @ y), including bias broadcasting.
    pub fn addmm(bias: &Tensor, x: &Tensor, y: &Tensor, alpha: f64, beta: f64) -> Result<Self> {
        Self::matrix(x, y, Some(bias), alpha, beta)
    }

    fn matrix(
        x: &Tensor,
        y: &Tensor,
        bias: Option<&Tensor>,
        alpha: f64,
        beta: f64,
    ) -> Result<Self> {
        let a = x.shape();
        let b = y.shape();
        let ([batch @ .., m, k], [other @ .., inner, n]) = (a.as_slice(), b.as_slice()) else {
            return Err(invalid("expected matrices"));
        };
        if batch != other
            || k != inner
            || x.numel() == 0
            || y.numel() == 0
            || !alpha.is_finite()
            || !beta.is_finite()
        {
            return Err(invalid("invalid batched matrix operands"));
        }
        let outputs = product(&[(x.numel() / k) as u64, *n as u64])?;
        let dense = product(&[outputs, *k as u64])?;
        let mut flops = product(&[dense, 2])?;
        if let Some(bias) = bias {
            let mut target = batch.to_vec();
            target.extend([*m, *n]);
            let dims = bias.shape();
            if dims.len() > target.len()
                || dims
                    .iter()
                    .rev()
                    .zip(target.iter().rev())
                    .any(|(&i, &o)| i != 1 && i != o)
            {
                return Err(invalid("bias does not broadcast to matrix output"));
            }
            if alpha != 1. {
                add(&mut flops, outputs, 1)?;
            }
            if beta != 0. {
                add(&mut flops, outputs, 1)?;
                if beta != 1. {
                    add(&mut flops, bias.numel() as u64, 1)?;
                }
            }
        }
        let (left, right) = (x.data(), y.data());
        let (mut macs, mut acs) = (0, 0);
        match (binary(&left)?, binary(&right)?) {
            (None, None) => macs = dense,
            (Some(nnz), None) if alpha == 1. => add(&mut acs, nnz, *n as u64)?,
            (None, Some(nnz)) if alpha == 1. => add(&mut acs, nnz, *m as u64)?,
            (Some(_), Some(_)) => {
                // Sum over reduction channels without constructing an output tensor.
                let mut hits = vec![0u64; *k];
                for (a, b) in left.chunks_exact(m * k).zip(right.chunks_exact(k * n)) {
                    hits.fill(0);
                    for row in a.chunks_exact(*k) {
                        for (count, &v) in hits.iter_mut().zip(row) {
                            *count += v as u64
                        }
                    }
                    for (&count, row) in hits.iter().zip(b.chunks_exact(*n)) {
                        add(
                            &mut acs,
                            count,
                            row.iter().filter(|v| **v == 1.).count() as u64,
                        )?;
                    }
                }
            }
            _ => {}
        }
        Ok(Self { flops, macs, acs })
    }

    /// Affine normalization, running state updates and arithmetic over all examples.
    pub fn batch_norm(x: &Tensor, layer: &BatchNorm1d) -> Result<Self> {
        let n = x.numel() as u64;
        let c = layer.num_features() as u64;
        if n == 0 || x.shape().get(1) != Some(&layer.num_features()) {
            return Err(invalid("expected [batch, channel, ...]"));
        }
        let tracking = !layer.named_buffers().is_empty();
        let training = layer.is_training() || !tracking;
        let affine = !layer.parameters().is_empty();
        let updates = training && tracking;
        let mut macs = if affine { n } else { 0 };
        let mut acs = 0;
        let mut flops = 0;
        if updates {
            add(&mut macs, c, 2)?;
        }
        add(&mut acs, n, if training { 3 } else { 1 })?;
        add(&mut acs, c, if updates { 2 } else { u64::from(!training) })?;
        add(&mut flops, n, if training { 5 } else { 2 })?;
        if affine {
            add(&mut flops, n, 2)?;
        }
        add(
            &mut flops,
            c,
            if updates {
                10
            } else if training {
                4
            } else {
                2
            },
        )?;
        Ok(Self { flops, macs, acs })
    }

    /// Dot products only, for [batch, heads, tokens, width]. Allows grouped queries.
    pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, backward: bool) -> Result<Self> {
        let (&[b, h, t, d], &[kb, g, s, kd], &[vb, vg, vs, vd]) =
            (&q.shape()[..], &k.shape()[..], &v.shape()[..])
        else {
            return Err(invalid("expected rank-four attention inputs"));
        };
        if q.numel() == 0
            || k.numel() == 0
            || v.numel() == 0
            || b != kb
            || b != vb
            || g != vg
            || !h.is_multiple_of(g)
            || d != kd
            || s != vs
        {
            return Err(invalid("incompatible attention axes"));
        }
        let mut width = 0;
        add(&mut width, d as u64, if backward { 3 } else { 1 })?;
        add(&mut width, vd as u64, if backward { 2 } else { 1 })?;
        let macs = product(&[b as u64, h as u64, t as u64, s as u64, width])?;
        Ok(Self {
            flops: product(&[macs, 2])?,
            macs,
            acs: 0,
        })
    }

    /// Per-output reductions in a fixed window. Max comparisons count as FLOPs.
    pub fn pool(output: &Tensor, kernel: &[usize], average: bool) -> Result<Self> {
        if kernel.is_empty() || kernel.contains(&0) || kernel.len() > output.ndim() {
            return Err(invalid("invalid pool kernel"));
        }
        let taps = kernel
            .iter()
            .try_fold(1u64, |a, &b| a.checked_mul(b as u64).ok_or_else(overflow))?;
        Self::pool_work(
            product(&[output.numel() as u64, taps])?,
            output.numel() as u64,
            average,
        )
    }

    /// Count overlapping adaptive windows using the exact number of shared boundaries.
    pub fn adaptive_pool(
        x: &Tensor,
        output: &Tensor,
        spatial: usize,
        average: bool,
    ) -> Result<Self> {
        let (a, b) = (x.shape(), output.shape());
        if spatial == 0
            || a.len() != b.len()
            || spatial > a.len()
            || x.numel() == 0
            || output.numel() == 0
        {
            return Err(invalid("invalid adaptive pooling geometry"));
        }
        let leading = a.len() - spatial;
        if a[..leading] != b[..leading] {
            return Err(invalid("inconsistent pooling batch axes"));
        }
        let mut elements = 1;
        for (i, (&n, &m)) in a.iter().zip(&b).enumerate() {
            let mut u = n;
            let mut v = m;
            if i >= leading {
                while v != 0 {
                    (u, v) = (v, u % v);
                }
            } else {
                u = m;
            }
            elements = product(&[elements, n as u64 + (m - u) as u64])?;
        }
        Self::pool_work(elements, output.numel() as u64, average)
    }

    fn pool_work(elements: u64, out: u64, average: bool) -> Result<Self> {
        let reductions = elements.checked_sub(out).ok_or_else(overflow)?;
        Ok(if average {
            Self {
                flops: elements,
                macs: 0,
                acs: reductions,
            }
        } else {
            Self {
                flops: reductions,
                macs: 0,
                acs: 0,
            }
        })
    }
}

impl LayerStats {
    /// Dense reference FLOPs for linear and convolutional synapses.
    pub fn dense_flops(&self) -> Result<u64> {
        let mut count = self.bias_adds;
        add(&mut count, self.dense_macs, 2)?;
        Ok(count)
    }
}
