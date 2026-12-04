use super::ComplexTensor;
use crate::{Error, Result, Tensor, amp, is_grad_enabled, no_grad};

impl ComplexTensor {
    /// Construct from broadcastable magnitudes and angles in radians.
    /// Magnitudes should be nonnegative and both inputs must have the same floating dtype.
    pub fn polar(radius: &Tensor, angle: &Tensor) -> Result<Self> {
        if !radius.dtype().is_floating() || radius.dtype() != angle.dtype() {
            return Err(Error::InvalidArgument(
                "polar requires matching floating dtypes".into(),
            ));
        }
        // PyTorch defines the radial gradient at zero as zero even at nonzero phase.
        let radius = if is_grad_enabled() && radius.requires_grad() {
            let zero = radius.eq_tensor(&Tensor::scalar(0.))?;
            Tensor::where_cond(&zero, &radius.detach(), radius)?
        } else {
            radius.clone()
        };
        Self::new(radius.mul(&angle.cos()?)?, radius.mul(&angle.sin()?)?)
    }

    /// Principal phase in radians, including the signed-zero branch cut.
    pub fn angle(&self) -> Result<Tensor> {
        let phase = self
            .real
            .data()
            .iter()
            .zip(self.imag.data())
            .map(|(&r, i)| i.atan2(r))
            .collect();
        self.component_with_gradient(phase, |z, g| {
            let magnitude = z.abs()?;
            let zero = magnitude.eq_tensor(&Tensor::scalar(0.))?;
            // Complex angle backward on CPU uses the reciprocal squared modulus.
            // Overflow of that reciprocal gives NaN for nonzero tiny inputs.
            let inverse = magnitude.square()?.reciprocal()?;
            let inverse = Tensor::where_cond(
                &inverse.isfinite()?,
                &inverse,
                &Tensor::full(&[], f64::NAN, z.dtype())?,
            )?;
            Ok(vec![
                g.mul(&z.imag)?
                    .neg()?
                    .mul(&inverse)?
                    .masked_fill(&zero, 0.)?,
                g.mul(&z.real)?.mul(&inverse)?.masked_fill(&zero, 0.)?,
            ])
        })
    }

    fn component_with_gradient(
        &self,
        values: Vec<f64>,
        rule: impl Fn(&Self, &Tensor) -> Result<Vec<Tensor>> + Copy + 'static,
    ) -> Result<Tensor> {
        if !is_grad_enabled() || !(self.real.requires_grad() || self.imag.requires_grad()) {
            return Tensor::new_with_dtype(values, self.shape(), self.dtype());
        }
        let input = self.clone();
        let graph_input = self.clone();
        Tensor::operation_with_dtype(
            values,
            self.shape(),
            self.dtype(),
            vec![self.real.clone(), self.imag.clone()],
            move |seed| {
                no_grad(|| {
                    let g = Tensor::new_with_dtype(seed.to_vec(), input.shape(), input.dtype())?;
                    Ok(rule(&input, &g)?.iter().map(Tensor::data).collect())
                })
            },
        )
        .map(|out| out.with_graph_backward(move |g| rule(&graph_input, g)))
    }

    /// Read real/imaginary pairs from the final axis of a floating tensor.
    /// Accepts strided inputs. The conversion preserves gradients.
    pub fn from_interleaved(pairs: &Tensor) -> Result<Self> {
        if pairs.shape().last() != Some(&2) {
            return Err(Error::InvalidShape(
                "interleaved complex input needs a final axis of length two".into(),
            ));
        }
        if !pairs.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "complex components require floating values".into(),
            ));
        }
        Self::new(pairs.select(-1, 0)?, pairs.select(-1, 1)?)
    }

    /// Pack both components into a real tensor with a new final axis of length two.
    /// The packed tensor owns its storage.
    pub fn to_interleaved(&self) -> Result<Tensor> {
        Tensor::stack(&[self.real.clone(), self.imag.clone()], self.real.ndim())
    }

    /// The unit complex number with the input phase. Zeros map to zero with zero gradient.
    pub fn sgn(&self) -> Result<Self> {
        let (r, i) = self
            .real
            .data()
            .iter()
            .zip(self.imag.data())
            .map(|(&r, i)| {
                let norm = r.hypot(i);
                if norm == 0. {
                    (0., 0.)
                } else {
                    (r / norm, i / norm)
                }
            })
            .unzip();
        Self::new(
            self.component_with_gradient(r, |z, g| z.sgn_component_gradient(g, false))?,
            self.component_with_gradient(i, |z, g| z.sgn_component_gradient(g, true))?,
        )
    }

    // Apply (I - u uᵀ) / |z| using the unit direction u. Squaring the original
    // magnitude here would lose finite first derivatives at both extremes.
    fn sgn_component_gradient(&self, g: &Tensor, imaginary: bool) -> Result<Vec<Tensor>> {
        let unit = self.sgn()?;
        let magnitude = self.abs()?;
        let zero = magnitude.eq_tensor(&Tensor::scalar(0.))?;
        let denom = magnitude.masked_fill(&zero, 1.)?;
        let u = if imaginary { &unit.imag } else { &unit.real };
        let diagonal = u
            .square()?
            .neg()?
            .add_scalar(1.)?
            .mul(g)?
            .div(&denom)?
            .masked_fill(&zero, 0.)?;
        let cross = unit
            .real
            .mul(&unit.imag)?
            .neg()?
            .mul(g)?
            .div(&denom)?
            .masked_fill(&zero, 0.)?;
        Ok(if imaginary {
            vec![cross, diagonal]
        } else {
            vec![diagonal, cross]
        })
    }

    /// Conjugate transpose over the final two axes of a matrix or batch of matrices.
    pub fn adjoint(&self) -> Result<Self> {
        if self.real.ndim() == 0 {
            return self.conj();
        }
        Self::new(
            self.real.transpose_dim(-2, -1)?,
            self.imag.transpose_dim(-2, -1)?.neg()?,
        )
    }

    fn contract(
        &self,
        other: &Self,
        conjugate_left: bool,
        op: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Self> {
        amp::disabled(|| {
            let rr = op(&self.real, &other.real)?;
            let ii = op(&self.imag, &other.imag)?;
            let ri = op(&self.real, &other.imag)?;
            let ir = op(&self.imag, &other.real)?;
            if conjugate_left {
                Self::new(rr.add(&ii)?, ri.sub(&ir)?)
            } else {
                Self::new(rr.sub(&ii)?, ri.add(&ir)?)
            }
        })
    }

    /// Bilinear dot product of equal-length vectors.
    pub fn dot(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        self.contract(other, false, Tensor::dot)
    }

    /// Hermitian dot product of equal-length vectors, conjugating the left operand.
    pub fn vdot(&self, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        self.contract(other, true, Tensor::dot)
    }

    /// Hermitian dot product along one axis, broadcasting batch dimensions.
    pub fn vecdot(&self, other: &Self, dim: isize) -> Result<Self> {
        let rank = self.real.ndim().max(other.real.ndim());
        super::axis(dim, rank.max(1))?;
        if self.real.ndim() == 1 && other.real.ndim() == 1 {
            return self.vdot(other);
        }
        let product = self.conj()?.mul(other)?;
        if rank == 0 {
            return Ok(product);
        }
        Self::new(
            product.real.sum_dim(dim, false)?,
            product.imag.sum_dim(dim, false)?,
        )
    }

    /// Contract the final axes without conjugation, or multiply if either input is scalar.
    pub fn inner(&self, other: &Self) -> Result<Self> {
        self.contract(other, false, Tensor::inner)
    }

    /// Matrix of all pairwise products of two vectors, without conjugation.
    pub fn outer(&self, other: &Self) -> Result<Self> {
        self.contract(other, false, Tensor::outer)
    }

    /// Bilinear contraction over corresponding pairs of axes, including negative indices.
    pub fn tensordot(&self, other: &Self, left: &[isize], right: &[isize]) -> Result<Self> {
        self.contract(other, false, |a, b| a.tensordot(b, left, right))
    }
}
