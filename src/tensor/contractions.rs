//! Dense real tensor contractions and scaled matrix products.
use super::{DType, Tensor, broadcast_shape, elements, is_grad_enabled};
use crate::{Error, Result, amp};

fn shape_error(message: &str) -> Error {
    Error::InvalidShape(message.into())
}

fn ranks(a: &Tensor, b: &Tensor, left: usize, right: usize) -> Result<()> {
    if a.ndim() != left || b.ndim() != right {
        return Err(shape_error(&format!(
            "expected operand ranks {left} and {right}"
        )));
    }
    Ok(())
}

fn dimensions(dims: &[isize], rank: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut selected = Vec::with_capacity(dims.len());
    for &d in dims {
        let index = if d < 0 { d + rank as isize } else { d };
        if index < 0 || index >= rank as isize || selected.contains(&(index as usize)) {
            return Err(shape_error("tensordot axes must be distinct and in range"));
        }
        selected.push(index as usize);
    }
    let free = (0..rank).filter(|i| !selected.contains(i)).collect();
    Ok((selected, free))
}

fn as_matrix(x: &Tensor, axes: &[usize], shape: [usize; 2]) -> Result<Tensor> {
    if axes.iter().copied().eq(0..axes.len()) {
        x.reshape(&shape)
    } else {
        x.permute(axes)?.reshape(&shape)
    }
}

fn sum_contracted_axis(x: &Tensor, axis: usize) -> Result<Tensor> {
    // A zero axis can hide enormous later dimensions in an empty view.
    // Check the two loop extents and the retained output before reducing it.
    let mut shape = x.shape();
    elements(&shape[..axis])?;
    elements(&shape[axis + 1..])?;
    shape[axis] = 1;
    elements(&shape)?;
    x.sum_axis(axis, true)
}

impl Tensor {
    /// Scalar dot product of two real vectors with the same length and dtype.
    pub fn dot(&self, other: &Tensor) -> Result<Tensor> {
        ranks(self, other, 1, 1)?;
        amp::disabled(|| self.matmul(other))
    }

    /// Matrix-vector multiplication. The operands must have rank two and one.
    pub fn mv(&self, vector: &Tensor) -> Result<Tensor> {
        ranks(self, vector, 2, 1)?;
        amp::disabled(|| self.matmul(vector))
    }

    /// Multiply two matrices, rejecting vector and batched operands.
    pub fn mm(&self, other: &Tensor) -> Result<Tensor> {
        ranks(self, other, 2, 2)?;
        self.matmul(other)
    }

    /// Multiply corresponding matrices in two rank-three batches of equal length.
    pub fn bmm(&self, other: &Tensor) -> Result<Tensor> {
        ranks(self, other, 3, 3)?;
        if self.shape()[0] != other.shape()[0] {
            return Err(shape_error("bmm requires equal batch sizes"));
        }
        self.matmul(other)
    }

    /// All pairwise products of elements in two one-dimensional tensors.
    pub fn outer(&self, other: &Tensor) -> Result<Tensor> {
        ranks(self, other, 1, 1)?;
        self.unsqueeze(1)?.mul(other)
    }

    /// Contract the last dimension of each input, or multiply if either is scalar.
    pub fn inner(&self, other: &Tensor) -> Result<Tensor> {
        if self.ndim() == 0 || other.ndim() == 0 {
            // A wrapped scalar uses the vector's dtype within the same
            // numeric category, as in torch.inner on a scalar and a vector.
            let (scalar, other) = if self.ndim() == 0 {
                (self, other)
            } else {
                (other, self)
            };
            if other.ndim() > 0 && other.dtype().is_floating() && scalar.dtype().is_floating() {
                return scalar.to_dtype(other.dtype())?.mul(other);
            }
            return self.mul(other);
        }
        if self.shape().last() != other.shape().last() {
            return Err(shape_error("inner requires equal final dimensions"));
        }
        self.tensordot(other, &[-1], &[-1])
    }

    /// Contract the final `count` axes of this tensor with the first `count` of other.
    pub fn tensordot_dims(&self, other: &Tensor, count: usize) -> Result<Tensor> {
        if count > self.ndim().min(other.ndim()) {
            return Err(shape_error("contraction count exceeds tensor rank"));
        }
        let left: Vec<_> = (self.ndim() - count..self.ndim())
            .map(|i| i as isize)
            .collect();
        let right: Vec<_> = (0..count).map(|i| i as isize).collect();
        self.tensordot(other, &left, &right)
    }

    /// Contract corresponding axis pairs, preserving the original order of each
    /// input's remaining dimensions. Accepts negative axes and broadcasts a
    /// singleton contracted dimension by summing the opposite axis first.
    pub fn tensordot(&self, other: &Tensor, left: &[isize], right: &[isize]) -> Result<Tensor> {
        if left.len() != right.len() {
            return Err(shape_error(
                "tensordot needs equally many axes on both sides",
            ));
        }
        if self.dtype() != other.dtype() || self.dtype() == DType::Bool {
            return Err(Error::InvalidArgument(
                "tensordot requires the same numeric dtype".into(),
            ));
        }
        let (left, free_a) = dimensions(left, self.ndim())?;
        let (right, free_b) = dimensions(right, other.ndim())?;
        let sa = self.shape();
        let sb = other.shape();
        let a_dims: Vec<_> = free_a.iter().map(|&i| sa[i]).collect();
        let b_dims: Vec<_> = free_b.iter().map(|&i| sb[i]).collect();
        let output: Vec<_> = a_dims.iter().chain(&b_dims).copied().collect();
        elements(&output)?;
        let mut a = self.clone();
        let mut b = other.clone();
        let mut shared = Vec::with_capacity(left.len());
        for (&i, &j) in left.iter().zip(&right) {
            match (sa[i], sb[j]) {
                (x, y) if x == y => shared.push(x),
                (1, _) => {
                    b = sum_contracted_axis(&b, j)?;
                    shared.push(1);
                }
                (_, 1) => {
                    a = sum_contracted_axis(&a, i)?;
                    shared.push(1);
                }
                _ => {
                    return Err(shape_error(
                        "tensordot contracted dimensions must match or be singleton",
                    ));
                }
            }
        }
        let k = elements(&shared)?;
        let rows = elements(&a_dims)?;
        let cols = elements(&b_dims)?;
        let a = as_matrix(&a, &[free_a, left].concat(), [rows, k])?;
        let b = as_matrix(&b, &[right, free_b].concat(), [k, cols])?;
        a.mm(&b)?.reshape(&output)
    }

    /// beta × self + alpha × matrix @ vector. The addend may broadcast to the output.
    pub fn addmv(&self, matrix: &Tensor, vector: &Tensor, beta: f64, alpha: f64) -> Result<Tensor> {
        scaled_product(self, matrix, vector, beta, alpha, Product::Mv)
    }
    /// beta × self + alpha × left @ right for rank-two matrix operands.
    pub fn addmm(&self, left: &Tensor, right: &Tensor, beta: f64, alpha: f64) -> Result<Tensor> {
        scaled_product(self, left, right, beta, alpha, Product::Mm)
    }
    /// beta × self + alpha × outer(left, right), including I64 and Bool inputs.
    pub fn addr(&self, left: &Tensor, right: &Tensor, beta: f64, alpha: f64) -> Result<Tensor> {
        scaled_product(self, left, right, beta, alpha, Product::Outer)
    }
    /// beta × self + alpha × bmm(left, right), retaining the batch dimension.
    pub fn baddbmm(&self, left: &Tensor, right: &Tensor, beta: f64, alpha: f64) -> Result<Tensor> {
        scaled_product(self, left, right, beta, alpha, Product::Batch)
    }
    /// beta × self + alpha × sum(bmm(left, right), dim=0).
    pub fn addbmm(&self, left: &Tensor, right: &Tensor, beta: f64, alpha: f64) -> Result<Tensor> {
        scaled_product(self, left, right, beta, alpha, Product::ReducedBatch)
    }
}

#[derive(Clone, Copy)]
enum Product {
    Mv,
    Mm,
    Outer,
    Batch,
    ReducedBatch,
}

fn scaled(x: &Tensor, factor: f64) -> Result<Tensor> {
    if factor == 1. {
        return Ok(x.clone());
    }
    match x.dtype() {
        DType::I64 => x.mul(&Tensor::from_i64(vec![factor as i64], vec![])?),
        DType::Bool => x.mul(&Tensor::from_bool(vec![factor != 0.], vec![])?),
        _ => x.scale(factor),
    }
}

// Keep the result bits without reading the ignored tensor or materializing a mask.
// Gradients still include a correctly shaped zero for that operand.
fn ignore(x: &Tensor, result: Tensor) -> Tensor {
    if !is_grad_enabled() || !x.requires_grad() {
        return result;
    }
    let shape = x.shape();
    let (n, dtype) = (x.numel(), x.dtype());
    result
        .detach()
        .with_backward(vec![result, x.clone()], move |g| {
            Ok(vec![g.to_vec(), vec![0.; n]])
        })
        .with_graph_backward(move |g| Ok(vec![g.clone(), Tensor::full(&shape, 0., dtype)?]))
}

fn scaled_product(
    input: &Tensor,
    a: &Tensor,
    b: &Tensor,
    beta: f64,
    alpha: f64,
    op: Product,
) -> Result<Tensor> {
    if matches!(op, Product::Mm | Product::Batch | Product::ReducedBatch)
        && let Some(dtype) = amp::lower_precision(&[input, a, b])
    {
        return amp::disabled(|| {
            scaled_product(
                &input.to_dtype(dtype)?,
                &a.to_dtype(dtype)?,
                &b.to_dtype(dtype)?,
                beta,
                alpha,
                op,
            )
        });
    }
    let dtype = input.dtype();
    if a.dtype() != dtype || b.dtype() != dtype {
        return Err(Error::InvalidArgument(
            "scaled products require a common dtype".into(),
        ));
    }
    if !dtype.is_floating()
        && [alpha, beta].iter().any(|&c| {
            c.fract() != 0. || !(-9223372036854775808.0..9223372036854775808.0).contains(&c)
        })
    {
        return Err(Error::InvalidArgument(
            "integer product coefficients must be representable I64 values".into(),
        ));
    }
    // Retain wide intermediates through the scale/add/reduction to avoid
    // prematurely rounding (or overflowing) a product in the output dtype.
    let wide = if dtype.is_floating() {
        DType::F64
    } else {
        dtype
    };
    let (a, b) = (a.to_dtype(wide)?, b.to_dtype(wide)?);
    let prod = match op {
        Product::Mm => a.mm(&b)?,
        Product::Mv => a.mv(&b)?,
        Product::Batch => a.bmm(&b)?,
        Product::ReducedBatch => {
            ranks(&a, &b, 3, 3)?;
            let (sa, sb) = (a.shape(), b.shape());
            if sa[0] != sb[0] || sa[2] != sb[1] {
                return Err(shape_error("addbmm batch and inner dimensions must match"));
            }
            // Fold batch and K into one contraction; the B×M×N intermediate
            // is never materialized when only its batch sum is requested.
            a.tensordot(&b, &[0, 2], &[0, 1])?
        }
        Product::Outer => a.outer(&b)?,
    };
    let shape = prod.shape();
    if broadcast_shape(&input.shape(), &shape)? != shape {
        return Err(shape_error("addend cannot broadcast to the product shape"));
    }
    let result = if alpha == 0. && matches!(op, Product::Mv | Product::Mm | Product::ReducedBatch) {
        ignore(&prod, prod.zeros_like()?)
    } else {
        scaled(&prod, alpha)?
    };
    let out = if beta == 0. {
        ignore(input, result)
    } else {
        scaled(&input.to_dtype(wide)?, beta)?.add(&result)?
    };
    out.to_dtype(dtype)
}
