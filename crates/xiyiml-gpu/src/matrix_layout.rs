use super::*;

macro_rules! matrix_layout {
    ($tensor:ty) => {
        impl $tensor {
            pub fn flatten_range(&self, start: isize, end: isize) -> Result<Self> {
                let (a, b) = (self.reduction_axis(start)?, self.reduction_axis(end)?);
                if a > b {
                    return Err(invalid("flatten start exceeds end"));
                }
                let mut shape = self.shape.clone();
                let width = shape[a..=b].iter().product();
                shape.splice(a..=b, [width]);
                self.reshape(&shape)
            }

            pub fn tril(&self, offset: isize) -> Result<Self> {
                self.triangle(offset, false)
            }
            pub fn triu(&self, offset: isize) -> Result<Self> {
                self.triangle(offset, true)
            }
            fn triangle(&self, offset: isize, upper: bool) -> Result<Self> {
                let [.., rows, cols] = self.shape.as_slice() else {
                    return Err(invalid("triangular masks require matrices"));
                };
                let mut p = [0; 40];
                p[1] = if upper { 10 } else { 9 };
                p[2] = *rows as u32;
                p[3] = *cols as u32;
                p[4] = offset.clamp(-(*rows as isize), *cols as isize) as u32;
                self.layout_result(&self.shape, p, None)
            }

            pub fn diag(&self, offset: isize) -> Result<Self> {
                match self.shape.len() {
                    1 => self.diag_embed(offset, -2, -1),
                    2 => self.diagonal(offset, 0, 1),
                    _ => Err(invalid("diag expects a vector or a matrix")),
                }
            }
            pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
                let (shape, mut p) = diagonal_plan(&self.shape, offset, dim1, dim2)?;
                p[1] = 11;
                self.rearranged(&shape, p)
            }
            pub fn diag_embed(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
                let Some((&n, batch)) = self.shape.split_last() else {
                    return Err(invalid("diag_embed needs a vector axis"));
                };
                let width = n
                    .checked_add(offset.unsigned_abs())
                    .ok_or_else(|| invalid("diagonal size overflow"))?;
                let (a, b) = matrix_axes(self.shape.len() + 1, dim1, dim2)?;
                let mut shape = batch.to_vec();
                shape.insert(a.min(b), width);
                shape.insert(a.max(b), width);
                self.diagonal_scatter(&shape, offset, dim1, dim2)
            }
            pub(super) fn diagonal_scatter(
                &self,
                shape: &[usize],
                offset: isize,
                dim1: isize,
                dim2: isize,
            ) -> Result<Self> {
                self.gpu.bytes(shape)?;
                let (expected, mut p) = diagonal_plan(shape, offset, dim1, dim2)?;
                if self.shape != expected {
                    return Err(invalid("diagonal gradient shape mismatch"));
                }
                p[1] = 12;
                self.layout_result(shape, p, None)
            }
        }
    };
}
matrix_layout!(GpuTensor);
matrix_layout!(GpuCableTensor64);

fn matrix_axes(rank: usize, dim1: isize, dim2: isize) -> Result<(usize, usize)> {
    let a = super::layout::axis(dim1, rank)?;
    let b = super::layout::axis(dim2, rank)?;
    if a == b {
        return Err(invalid("diagonal axes must differ"));
    }
    Ok((a, b))
}

fn diagonal_plan(
    shape: &[usize],
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> Result<(Vec<usize>, [u32; 40])> {
    let (a, b) = matrix_axes(shape.len(), dim1, dim2)?;
    let rows = shape[a].saturating_sub(if offset < 0 { offset.unsigned_abs() } else { 0 });
    let cols = shape[b].saturating_sub(if offset > 0 { offset as usize } else { 0 });
    let n = rows.min(cols);
    if n == 0 {
        return Err(invalid("GPU diagonal must be nonempty"));
    }
    let mut output = shape.to_vec();
    output.remove(a.max(b));
    output.remove(a.min(b));
    output.push(n);
    let mut p = [0; 40];
    p[2] = shape[a] as u32;
    p[3] = shape[b] as u32;
    p[4] = offset as u32;
    p[8] = shape[a + 1..].iter().product::<usize>() as u32;
    p[9] = shape[b + 1..].iter().product::<usize>() as u32;
    p[10] = n as u32;
    p[11] = u32::from(a < b);
    let stride = if offset < 0 { p[8] } else { p[9] };
    p[12] = offset.unsigned_abs() as u32 * stride;
    if n > 1 {
        p[13] = p[8] + p[9];
    }
    // If all remaining axes form one run, each batch advances by a
    // constant input stride. This includes every 2-D and 3-D diagonal.
    let (lo, hi) = (a.min(b), a.max(b));
    p[14] = if lo + 2 == shape.len() {
        p[2] * p[3]
    } else if hi == 1 {
        1
    } else if lo == 0 && hi + 1 == shape.len() {
        shape[hi] as u32
    } else {
        0
    };
    Ok((output, p))
}
