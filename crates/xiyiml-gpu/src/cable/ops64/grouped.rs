use super::*;

// Shared grouped products use the same axis, shape and context checks as
// individual resident matrix operations.
impl V {
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let mut out = self.swap(dim0, dim1)?;
        out.tokens = self.tokens;
        Ok(out)
    }

    pub fn concat(&self, other: &Self, axis: usize) -> Result<Self> {
        other.check(self.gpu())?;
        let tokens = match (self.tokens, other.tokens) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (None, None) => None,
            _ => return Err(invalid("cannot concatenate token IDs and floating tensors")),
        };
        let mut out = self.concat64(other, axis)?;
        out.tokens = tokens;
        Ok(out)
    }

    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.shape.len() != 3 || rhs.shape.len() != 3 || self.shape[0] != rhs.shape[0] {
            return Err(invalid(
                "bmm requires rank-three tensors with equal batch sizes",
            ));
        }
        self.matmul(rhs)
    }

    pub(crate) fn narrow_vjp(&self, axis: usize, start: usize, width: usize) -> Result<Self> {
        let mut shape = self.shape.clone();
        if axis >= shape.len() || shape[axis] > width || start > width - shape[axis] {
            return Err(invalid("invalid scatter range for F64 narrow"));
        }
        shape[axis] = width;
        self.scatter64(&shape, axis, start)
    }
}
