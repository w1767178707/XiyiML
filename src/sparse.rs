//! Sparse CPU tensors with explicit integer coordinates and differentiable values.
//!
//! COO/CSR matrix multiplication visits stored entries directly; it never creates
//! a dense copy of the sparse matrix. Values are real floating scalars.
use crate::{DType, Error, Result, Tensor};
use std::collections::BTreeMap;
mod blocks;
mod embedding;
pub use blocks::{BscMatrix, BsrMatrix};
mod ops;
pub use embedding::{
    RowSparseGradient, SparseAdam, SparseAdamConfig, SparseAdamRowState, SparseAdamState,
    SparseEmbedding,
};
pub use ops::CscMatrix;

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn checked_size(shape: &[usize]) -> Result<usize> {
    if shape.len() > 32 {
        return Err(Error::InvalidShape("sparse rank exceeds 32".into()));
    }
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("sparse logical size overflows".into()))
    })
}
fn validate_values(values: &Tensor, nnz: usize) -> Result<()> {
    if !values.dtype().is_floating() || values.shape() != [nnz] {
        return Err(Error::InvalidShape(
            "sparse values must be a floating [nnz] tensor".into(),
        ));
    }
    Ok(())
}
fn linear_indices(indices: &[Vec<usize>], shape: &[usize], nnz: usize) -> Vec<usize> {
    (0..nnz)
        .map(|entry| {
            indices
                .iter()
                .zip(shape)
                .fold(0, |offset, (axis, &dim)| offset * dim + axis[entry])
        })
        .collect()
}

/// Coordinate-format tensor. `indices[axis][entry]` is an exact integer index.
/// Duplicate coordinates are valid and denote sums, as in PyTorch COO tensors.
#[derive(Clone, Debug)]
pub struct CooTensor {
    indices: Vec<Vec<usize>>,
    values: Tensor,
    shape: Vec<usize>,
    coalesced: bool,
}
impl CooTensor {
    pub fn new(
        indices: Vec<Vec<usize>>,
        values: Tensor,
        shape: impl Into<Vec<usize>>,
    ) -> Result<Self> {
        let shape = shape.into();
        checked_size(&shape)?;
        let nnz = values.numel();
        validate_values(&values, nnz)?;
        if indices.len() != shape.len()
            || indices
                .iter()
                .zip(&shape)
                .any(|(axis, &dim)| axis.len() != nnz || axis.iter().any(|&i| i >= dim))
        {
            return Err(Error::InvalidShape(
                "COO coordinates disagree with rank, nnz, or bounds".into(),
            ));
        }
        let linear = linear_indices(&indices, &shape, nnz);
        let coalesced = linear.windows(2).all(|w| w[0] < w[1]);
        Ok(Self {
            indices,
            values,
            shape,
            coalesced,
        })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn indices(&self) -> &[Vec<usize>] {
        &self.indices
    }
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn nnz(&self) -> usize {
        self.values.numel()
    }
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }
    pub fn is_coalesced(&self) -> bool {
        self.coalesced
    }
    /// Sort coordinates and sum duplicates, retaining derivatives to every input value.
    pub fn coalesce(&self) -> Result<Self> {
        validate_values(&self.values, self.nnz())?;
        if self.coalesced {
            return Ok(self.clone());
        }
        let linear = linear_indices(&self.indices, &self.shape, self.nnz());
        let mut groups = BTreeMap::<usize, usize>::new();
        for &i in &linear {
            groups.insert(i, 0);
        }
        for (group, (_, value)) in groups.iter_mut().enumerate() {
            *value = group;
        }
        let mapping = linear.iter().map(|i| groups[i] as i64).collect();
        let values = Tensor::full(&[groups.len()], 0.0, self.dtype())?.scatter_add(
            0,
            &Tensor::from_i64(mapping, vec![self.nnz()])?,
            &self.values,
        )?;
        let mut indices = vec![Vec::with_capacity(groups.len()); self.shape.len()];
        for &linear in groups.keys() {
            let mut remainder = linear;
            for axis in (0..self.shape.len()).rev() {
                indices[axis].push(remainder % self.shape[axis]);
                remainder /= self.shape[axis];
            }
        }
        Self::new(indices, values, self.shape.clone())
    }
    /// Materialize a dense tensor, summing repeated coordinates.
    pub fn to_dense(&self) -> Result<Tensor> {
        validate_values(&self.values, self.nnz())?;
        let n = checked_size(&self.shape)?;
        let indices = linear_indices(&self.indices, &self.shape, self.nnz())
            .into_iter()
            .map(|i| i as i64)
            .collect();
        Tensor::full(&[n], 0.0, self.dtype())?
            .scatter_add(
                0,
                &Tensor::from_i64(indices, vec![self.nnz()])?,
                &self.values,
            )?
            .reshape(&self.shape)
    }
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        if a >= self.shape.len() || b >= self.shape.len() {
            return Err(Error::InvalidShape(
                "sparse transpose axis out of range".into(),
            ));
        }
        let mut shape = self.shape.clone();
        shape.swap(a, b);
        let mut indices = self.indices.clone();
        indices.swap(a, b);
        Self::new(indices, self.values.clone(), shape)
    }
    /// Sparse-dense matrix multiplication, including a rank-one dense RHS.
    /// Both values and the dense operand have numerical and differentiable VJPs.
    pub fn matmul(&self, dense: &Tensor) -> Result<Tensor> {
        validate_values(&self.values, self.nnz())?;
        if self.shape.len() != 2 {
            return Err(Error::InvalidShape(
                "sparse matmul requires a rank-two sparse matrix".into(),
            ));
        }
        if dense.ndim() == 1 {
            let n = dense.numel();
            return self
                .matmul(&dense.reshape(&[n, 1])?)?
                .reshape(&[self.shape[0]]);
        }
        let ds = dense.shape();
        if ds.len() != 2 || ds[0] != self.shape[1] || dense.dtype() != self.dtype() {
            return Err(Error::InvalidShape(
                "sparse-dense matrix dimensions or dtypes disagree".into(),
            ));
        }
        let (rows, columns, width) = (self.shape[0], self.shape[1], ds[1]);
        checked_size(&[rows, width])?;
        let row_indices = self.indices[0].clone();
        let col_indices = self.indices[1].clone();
        let values = self.values.data();
        let b = dense.data();
        let mut result = vec![0.0; rows * width];
        for (entry, &value) in values.iter().enumerate() {
            let row = row_indices[entry];
            let column = col_indices[entry];
            for j in 0..width {
                result[row * width + j] += value * b[column * width + j];
            }
        }
        let graph_rows = row_indices.clone();
        let graph_cols = col_indices.clone();
        let input_values = self.values.clone();
        let input_dense = dense.clone();
        Tensor::operation_with_graph(
            result,
            vec![rows, width],
            vec![self.values.clone(), dense.clone()],
            move |g| {
                let mut dv = vec![0.0; values.len()];
                let mut db = vec![0.0; columns * width];
                for (entry, &value) in values.iter().enumerate() {
                    let row = row_indices[entry];
                    let column = col_indices[entry];
                    for j in 0..width {
                        let gradient = g[row * width + j];
                        dv[entry] += gradient * b[column * width + j];
                        db[column * width + j] += gradient * value;
                    }
                }
                Ok(vec![dv, db])
            },
            move |g| {
                let dv = g
                    .gather_rows(&graph_rows)?
                    .mul(&input_dense.gather_rows(&graph_cols)?)?
                    .sum_axis(1, false)?;
                let transpose = Self::new(
                    vec![graph_cols.clone(), graph_rows.clone()],
                    input_values.clone(),
                    vec![columns, rows],
                )?;
                Ok(vec![dv, transpose.matmul(g)?])
            },
        )
    }
    pub fn to_csr(&self) -> Result<CsrMatrix> {
        if self.shape.len() != 2 {
            return Err(Error::InvalidShape(
                "CSR conversion requires a matrix".into(),
            ));
        }
        let coalesced = self.coalesce()?;
        let rows = self.shape[0];
        let count = rows
            .checked_add(1)
            .filter(|&n| n <= isize::MAX as usize / size_of::<usize>())
            .ok_or_else(|| Error::InvalidShape("CSR row-pointer size overflows".into()))?;
        let mut row_ptr = vec![0; count];
        for &row in &coalesced.indices[0] {
            row_ptr[row + 1] += 1;
        }
        for row in 0..rows {
            row_ptr[row + 1] += row_ptr[row];
        }
        CsrMatrix::new(
            row_ptr,
            coalesced.indices[1].clone(),
            coalesced.values,
            [self.shape[0], self.shape[1]],
        )
    }
    pub fn sum(&self) -> Result<Tensor> {
        validate_values(&self.values, self.nnz())?;
        self.values.sum()
    }
}

/// Compressed sparse rows. Unsorted columns and duplicate entries are accepted;
/// `coalesce` sorts columns and sums duplicates before canonical conversion.
#[derive(Clone, Debug)]
pub struct CsrMatrix {
    row_ptr: Vec<usize>,
    columns: Vec<usize>,
    values: Tensor,
    shape: [usize; 2],
}
impl CsrMatrix {
    pub fn new(
        row_ptr: Vec<usize>,
        columns: Vec<usize>,
        values: Tensor,
        shape: [usize; 2],
    ) -> Result<Self> {
        checked_size(&shape)?;
        validate_values(&values, columns.len())?;
        if shape[0].checked_add(1) != Some(row_ptr.len())
            || row_ptr.first() != Some(&0)
            || row_ptr.last() != Some(&columns.len())
            || row_ptr.windows(2).any(|w| w[0] > w[1])
            || columns.iter().any(|&c| c >= shape[1])
        {
            return Err(Error::InvalidShape(
                "invalid CSR row pointers, column indices, or dimensions".into(),
            ));
        }
        Ok(Self {
            row_ptr,
            columns,
            values,
            shape,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }
    pub fn column_indices(&self) -> &[usize] {
        &self.columns
    }
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn nnz(&self) -> usize {
        self.columns.len()
    }
    pub fn is_canonical(&self) -> bool {
        (0..self.shape[0]).all(|r| {
            self.columns[self.row_ptr[r]..self.row_ptr[r + 1]]
                .windows(2)
                .all(|w| w[0] < w[1])
        })
    }
    pub fn to_coo(&self) -> Result<CooTensor> {
        let mut rows = Vec::with_capacity(self.nnz());
        for r in 0..self.shape[0] {
            rows.extend(std::iter::repeat_n(
                r,
                self.row_ptr[r + 1] - self.row_ptr[r],
            ));
        }
        CooTensor::new(
            vec![rows, self.columns.clone()],
            self.values.clone(),
            self.shape.to_vec(),
        )
    }
    pub fn coalesce(&self) -> Result<Self> {
        self.to_coo()?.to_csr()
    }
    pub fn to_dense(&self) -> Result<Tensor> {
        self.to_coo()?.to_dense()
    }
    pub fn matmul(&self, dense: &Tensor) -> Result<Tensor> {
        self.to_coo()?.matmul(dense)
    }
    pub fn transpose(&self) -> Result<Self> {
        self.to_coo()?.transpose(0, 1)?.to_csr()
    }
}
