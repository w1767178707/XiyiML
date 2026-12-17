use super::{training::LayerStep, *};

/// Partial derivatives for two independent inputs and a bilinear table.
#[derive(Debug)]
pub struct BilinearGrad {
    pub grad_left: GpuTensor,
    pub grad_right: GpuTensor,
    pub grad_weight: GpuTensor,
    pub grad_bias: Option<GpuTensor>,
}

struct Pair<'a> {
    left: &'a GpuTensor,
    right: &'a GpuTensor,
    weight: &'a GpuTensor,
    rows: usize,
    a: usize,
    b: usize,
    out: usize,
    shape: Vec<usize>,
}

impl<'a> Pair<'a> {
    fn new(
        left: &'a GpuTensor,
        right: &'a GpuTensor,
        weight: &'a GpuTensor,
        bias: Option<&GpuTensor>,
    ) -> Result<Self> {
        for t in [right, weight].into_iter().chain(bias) {
            left.gpu.check(t)?;
        }
        let &[out, a, b] = weight.shape() else {
            return Err(invalid("bilinear weight must have shape [out, in1, in2]"));
        };
        let mut shape = left.shape().to_vec();
        if shape.pop() != Some(a)
            || right.shape().split_last() != Some((&b, shape.as_slice()))
            || bias.is_some_and(|v| v.shape() != [out])
        {
            return Err(Error::InvalidShape(
                "bilinear input or bias mismatch".into(),
            ));
        }
        shape.push(out);
        Ok(Self {
            left,
            right,
            weight,
            rows: left.numel() / a,
            a,
            b,
            out,
            shape,
        })
    }

    fn outer(&self, u: &GpuTensor, v: &GpuTensor) -> Result<GpuTensor> {
        let m = u.numel() / self.rows;
        let n = v.numel() / self.rows;
        u.reshape(&[self.rows, m, 1])?
            .mul(&v.reshape(&[self.rows, 1, n])?)?
            .reshape(&[self.rows, m * n])
    }

    fn projected_right(&self) -> Result<GpuTensor> {
        self.right
            .reshape(&[self.rows, self.b])?
            .linear(&self.weight.reshape(&[self.out * self.a, self.b])?, None)?
            .reshape(&[self.rows, self.out, self.a])
    }

    fn forward(&self, bias: Option<&GpuTensor>) -> Result<GpuTensor> {
        // Materialize at most rows * in1 * min(in2, out) elements per contraction.
        if self.b <= self.out {
            self.outer(self.left, self.right)?
                .linear(&self.weight.reshape(&[self.out, self.a * self.b])?, bias)?
                .reshape(&self.shape)
        } else {
            let y = self
                .projected_right()?
                .bmm(&self.left.reshape(&[self.rows, self.a, 1])?)?
                .reshape(&self.shape)?;
            match bias {
                Some(b) => y.add(b),
                None => Ok(y),
            }
        }
    }

    fn gradient(&self, grad: &GpuTensor) -> Result<GpuTensor> {
        self.left.gpu.check(grad)?;
        if grad.shape() != self.shape {
            return Err(Error::InvalidShape(
                "bilinear gradient shape mismatch".into(),
            ));
        }
        grad.reshape(&[self.rows, self.out])
    }

    fn inputs(&self, dy: &GpuTensor, dz: Option<&GpuTensor>) -> Result<(GpuTensor, GpuTensor)> {
        let (da, db) = if let Some(dz) = dz {
            let da = self.projected_right()?.matrix_product(
                &dy.reshape(&[self.rows, self.out, 1])?,
                true,
                false,
            )?;
            let db = dz.matmul(&self.weight.reshape(&[self.out * self.a, self.b])?)?;
            (da, db)
        } else {
            let dxy = dy
                .matmul(&self.weight.reshape(&[self.out, self.a * self.b])?)?
                .reshape(&[self.rows, self.a, self.b])?;
            let da = dxy.bmm(&self.right.reshape(&[self.rows, self.b, 1])?)?;
            let db = self.left.reshape(&[self.rows, 1, self.a])?.bmm(&dxy)?;
            (da, db)
        };
        Ok((
            da.reshape(self.left.shape())?,
            db.reshape(self.right.shape())?,
        ))
    }

    fn table(&self, dy: &GpuTensor, dz: Option<&GpuTensor>) -> Result<GpuTensor> {
        let dw = if let Some(dz) = dz {
            dz.matrix_product(&self.right.reshape(&[self.rows, self.b])?, true, false)?
        } else {
            dy.matrix_product(&self.outer(self.left, self.right)?, true, false)?
        };
        dw.reshape(self.weight.shape())
    }

    fn projected_grad(&self, dy: &GpuTensor) -> Result<Option<GpuTensor>> {
        (self.b > self.out)
            .then(|| self.outer(dy, self.left))
            .transpose()
    }
}

impl GpuTensor {
    /// Apply `left[..., i] * weight[o, i, j] * right[..., j]` summed over i and j.
    /// Both inputs must have identical leading dimensions.
    pub fn bilinear(&self, right: &Self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        let pair = Pair::new(self, right, weight, bias)?;
        self.gpu.segment(|| pair.forward(bias))
    }

    /// Compute input and parameter gradients in one submission. If the inputs
    /// are tied, add the two partial derivatives to obtain their total gradient.
    pub fn bilinear_vjp(
        &self,
        right: &Self,
        weight: &Self,
        bias: Option<&Self>,
        grad: &Self,
    ) -> Result<BilinearGrad> {
        let pair = Pair::new(self, right, weight, bias)?;
        let dy = pair.gradient(grad)?;
        self.gpu.segment(|| {
            let dz = pair.projected_grad(&dy)?;
            let (grad_left, grad_right) = pair.inputs(&dy, dz.as_ref())?;
            Ok(BilinearGrad {
                grad_left,
                grad_right,
                grad_weight: pair.table(&dy, dz.as_ref())?,
                grad_bias: bias.map(|_| dy.sum_dim(0, false)).transpose()?,
            })
        })
    }
}

pub(super) fn reverse(
    x: &GpuTensor,
    weight: &GpuTensor,
    bias: Option<&GpuTensor>,
    grad: &GpuTensor,
    params: &[Tensor],
    mut step: LayerStep<'_>,
    need_input: bool,
) -> Result<Option<GpuTensor>> {
    let pair = Pair::new(x, x, weight, bias)?;
    let dy = pair.gradient(grad)?;
    let train = params[0].requires_grad();
    let dz = if need_input || train {
        pair.projected_grad(&dy)?
    } else {
        None
    };
    let dx = if need_input {
        let (a, b) = pair.inputs(&dy, dz.as_ref())?;
        Some(a.add(&b)?)
    } else {
        None
    };
    if train {
        step.apply(0, weight, &pair.table(&dy, dz.as_ref())?)?;
    }
    if let Some(b) = bias
        && params[1].requires_grad()
    {
        step.apply(1, b, &dy)?;
    }
    Ok(dx)
}
