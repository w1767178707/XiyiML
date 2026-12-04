//! Sparse-preserving graph operations. Coordinate metadata is discrete.
use super::*;
use crate::tensor::ScatterReduction;
use std::collections::BTreeSet;

const DEFAULT_MULTIPLY_LIMIT: usize = 1_000_000;

fn axis(dim: isize, rank: usize) -> Result<usize> {
    let d = if dim < 0 { rank as isize + dim } else { dim };
    if d < 0 || d as usize >= rank {
        return Err(invalid("sparse dimension is outside rank"));
    }
    Ok(d as usize)
}
fn matching(a: &CooTensor, b: &CooTensor) -> Result<()> {
    if a.shape != b.shape || a.dtype() != b.dtype() {
        return Err(invalid("sparse operands need equal shape and dtype"));
    }
    Ok(())
}

impl CooTensor {
    /// Reduce selected coordinate axes, coalescing the remaining coordinates.
    /// No dense extent is allocated. Empty dims reduce all axes, matching dense
    /// sum_dims. A complete reduction returns rank-zero COO (`sum()` is dense).
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let axes = if dims.is_empty() {
            (0..self.shape.len()).collect()
        } else {
            dims.iter()
                .map(|&d| axis(d, self.shape.len()))
                .collect::<Result<BTreeSet<_>>>()?
        };
        if !dims.is_empty() && axes.len() != dims.len() {
            return Err(invalid("sparse reduction axes must be unique"));
        }
        let mut shape = Vec::new();
        let mut indices = Vec::new();
        for (a, &n) in self.shape.iter().enumerate() {
            if axes.contains(&a) {
                if keepdim {
                    shape.push(1);
                    indices.push(vec![0; self.nnz()]);
                }
            } else {
                shape.push(n);
                indices.push(self.indices[a].clone());
            }
        }
        Self::new(indices, self.values.clone(), shape)?.coalesce()
    }

    fn normalized(&self, dim: isize, log: bool) -> Result<Self> {
        let a = axis(dim, self.shape.len())?;
        let coalesced = self.coalesce()?;
        if coalesced.nnz() == 0 {
            return Ok(coalesced);
        }
        let mut groups = BTreeMap::<Vec<usize>, usize>::new();
        let mut group_ids = Vec::with_capacity(coalesced.nnz());
        for i in 0..coalesced.nnz() {
            let key = coalesced
                .indices
                .iter()
                .enumerate()
                .filter_map(|(d, v)| (d != a).then_some(v[i]))
                .collect();
            let next = groups.len();
            group_ids.push(*groups.entry(key).or_insert(next) as i64);
        }
        let index = Tensor::from_i64(group_ids, vec![coalesced.nnz()])?;
        // Vectorized grouped reductions keep graph size independent of the
        // number of rows; workspaces have nnz/group lengths, not logical extents.
        let maximum = Tensor::full(&[groups.len()], f64::NEG_INFINITY, self.dtype())?
            .scatter_reduce(0, &index, &coalesced.values, ScatterReduction::Amax, false)?;
        let shifted = coalesced.values.sub(&maximum.gather(0, &index)?)?;
        let exponential = shifted.exp()?;
        let denominator = Tensor::full(&[groups.len()], 0., self.dtype())?
            .scatter_add(0, &index, &exponential)?
            .gather(0, &index)?;
        let values = if log {
            shifted.sub(&denominator.log()?)?
        } else {
            exponential.div(&denominator)?
        };
        Self::new(coalesced.indices, values, coalesced.shape)
    }
    /// Normalize stored values along one sparse axis. Duplicate coordinates are
    /// summed first; absent entries contribute exp(-inf)=0 and stay absent.
    /// Empty groups remain absent. `to_dense()` still fills absent entries with 0.
    pub fn softmax(&self, dim: isize) -> Result<Self> {
        self.normalized(dim, false)
    }
    /// Sparse log-softmax with the same structural support as coalesced input.
    /// Absent coordinates are not materialized (ordinary to_dense fills them with 0).
    pub fn log_softmax(&self, dim: isize) -> Result<Self> {
        self.normalized(dim, true)
    }

    /// Union of supports, summing duplicate coordinates. Explicit zeros remain.
    pub fn add(&self, other: &Self) -> Result<Self> {
        matching(self, other)?;
        let indices = self
            .indices
            .iter()
            .zip(&other.indices)
            .map(|(a, b)| a.iter().chain(b).copied().collect())
            .collect();
        Self::new(
            indices,
            Tensor::concat(&[self.values.clone(), other.values.clone()], 0)?,
            self.shape.clone(),
        )?
        .coalesce()
    }
    /// Elementwise intersection of coalesced supports. Both value inputs retain
    /// gradients; a disjoint intersection produces differentiable empty values.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        matching(self, other)?;
        let (a, b) = (self.coalesce()?, other.coalesce()?);
        let ka = linear_indices(&a.indices, &a.shape, a.nnz());
        let kb = linear_indices(&b.indices, &b.shape, b.nnz());
        let (mut i, mut j) = (0, 0);
        let (mut ai, mut bi) = (Vec::new(), Vec::new());
        while i < ka.len() && j < kb.len() {
            match ka[i].cmp(&kb[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    ai.push(i);
                    bi.push(j);
                    i += 1;
                    j += 1;
                }
            }
        }
        let indices = a
            .indices
            .iter()
            .map(|v| ai.iter().map(|&i| v[i]).collect())
            .collect();
        Self::new(
            indices,
            a.values
                .index_select(0, &ai)?
                .mul(&b.values.index_select(0, &bi)?)?,
            a.shape,
        )
    }
    /// COO matrix product. Work/graph size follows matched stored contribution
    /// paths, never the dense matrix extent. The default budget is one million.
    pub fn matmul_sparse(&self, other: &Self) -> Result<Self> {
        self.matmul_sparse_with_limit(other, DEFAULT_MULTIPLY_LIMIT)
    }
    /// Explicit resource budget for intermediate multiplication contributions.
    /// Preflight checks the complete count before allocating contribution maps.
    pub fn matmul_sparse_with_limit(&self, other: &Self, max_contributions: usize) -> Result<Self> {
        if self.shape.len() != 2
            || other.shape.len() != 2
            || self.shape[1] != other.shape[0]
            || self.dtype() != other.dtype()
        {
            return Err(invalid(
                "sparse matrix product needs matching inner dimensions and dtype",
            ));
        }
        let shape = vec![self.shape[0], other.shape[1]];
        checked_size(&shape)?;
        let (a, b) = (self.coalesce()?, other.coalesce()?);
        let mut right = BTreeMap::<usize, Vec<usize>>::new();
        for (j, &row) in b.indices[0].iter().enumerate() {
            right.entry(row).or_default().push(j);
        }
        let mut count = 0usize;
        for k in &a.indices[1] {
            count = count
                .checked_add(right.get(k).map_or(0, Vec::len))
                .filter(|&n| n <= max_contributions)
                .ok_or_else(|| invalid("sparse product contribution budget exceeded"))?;
        }
        checked_size(&[count])?;
        let (mut ai, mut bi, mut rows, mut cols) = (
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
        );
        for (i, &k) in a.indices[1].iter().enumerate() {
            if let Some(group) = right.get(&k) {
                for &j in group {
                    ai.push(i);
                    bi.push(j);
                    rows.push(a.indices[0][i]);
                    cols.push(b.indices[1][j]);
                }
            }
        }
        Self::new(
            vec![rows, cols],
            a.values
                .index_select(0, &ai)?
                .mul(&b.values.index_select(0, &bi)?)?,
            shape,
        )?
        .coalesce()
    }
    pub fn to_csc(&self) -> Result<CscMatrix> {
        if self.shape.len() != 2 {
            return Err(invalid("CSC conversion needs a rank-two tensor"));
        }
        let a = self.coalesce()?;
        let count = self.shape[1]
            .checked_add(1)
            .ok_or_else(|| invalid("CSC pointer size overflows"))?;
        checked_size(&[count])?;
        let mut order = (0..a.nnz()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| (a.indices[1][i], a.indices[0][i]));
        let mut ptr = vec![0; count];
        for &col in &a.indices[1] {
            ptr[col + 1] += 1;
        }
        for col in 0..self.shape[1] {
            ptr[col + 1] += ptr[col];
        }
        let rows = order.iter().map(|&i| a.indices[0][i]).collect();
        CscMatrix::new(
            ptr,
            rows,
            a.values.index_select(0, &order)?,
            [self.shape[0], self.shape[1]],
        )
    }
}

/// Compressed sparse columns. Unsorted rows and duplicates are accepted;
/// conversion/coalesce sorts and sums them. Values remain differentiable.
#[derive(Clone, Debug)]
pub struct CscMatrix {
    col_ptr: Vec<usize>,
    rows: Vec<usize>,
    values: Tensor,
    shape: [usize; 2],
}
impl CscMatrix {
    pub fn new(
        col_ptr: Vec<usize>,
        rows: Vec<usize>,
        values: Tensor,
        shape: [usize; 2],
    ) -> Result<Self> {
        checked_size(&shape)?;
        validate_values(&values, rows.len())?;
        if shape[1].checked_add(1) != Some(col_ptr.len())
            || col_ptr.first() != Some(&0)
            || col_ptr.last() != Some(&rows.len())
            || col_ptr.windows(2).any(|w| w[0] > w[1])
            || rows.iter().any(|&r| r >= shape[0])
        {
            return Err(invalid("invalid CSC pointers, rows or dimensions"));
        }
        Ok(Self {
            col_ptr,
            rows,
            values,
            shape,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn column_ptr(&self) -> &[usize] {
        &self.col_ptr
    }
    pub fn row_indices(&self) -> &[usize] {
        &self.rows
    }
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn nnz(&self) -> usize {
        self.rows.len()
    }
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }
    pub fn is_canonical(&self) -> bool {
        (0..self.shape[1]).all(|c| {
            self.rows[self.col_ptr[c]..self.col_ptr[c + 1]]
                .windows(2)
                .all(|w| w[0] < w[1])
        })
    }
    pub fn to_coo(&self) -> Result<CooTensor> {
        let mut cols = Vec::with_capacity(self.nnz());
        for c in 0..self.shape[1] {
            cols.extend(std::iter::repeat_n(
                c,
                self.col_ptr[c + 1] - self.col_ptr[c],
            ));
        }
        CooTensor::new(
            vec![self.rows.clone(), cols],
            self.values.clone(),
            self.shape.to_vec(),
        )
    }
    pub fn coalesce(&self) -> Result<Self> {
        self.to_coo()?.to_csc()
    }
    pub fn to_csr(&self) -> Result<CsrMatrix> {
        self.to_coo()?.to_csr()
    }
    pub fn to_dense(&self) -> Result<Tensor> {
        self.to_coo()?.to_dense()
    }
    /// Direct stored-entry traversal via COO metadata, not a dense conversion.
    pub fn matmul(&self, dense: &Tensor) -> Result<Tensor> {
        self.to_coo()?.matmul(dense)
    }
    pub fn transpose(&self) -> Result<Self> {
        self.to_coo()?.transpose(0, 1)?.to_csc()
    }
    /// Transposition reinterprets column pointers as row pointers and shares values.
    pub fn transpose_to_csr(&self) -> Result<CsrMatrix> {
        CsrMatrix::new(
            self.col_ptr.clone(),
            self.rows.clone(),
            self.values.clone(),
            [self.shape[1], self.shape[0]],
        )
    }
    pub fn softmax(&self, dim: isize) -> Result<Self> {
        self.to_coo()?.softmax(dim)?.to_csc()
    }
    pub fn log_softmax(&self, dim: isize) -> Result<Self> {
        self.to_coo()?.log_softmax(dim)?.to_csc()
    }
}
impl CsrMatrix {
    pub fn to_csc(&self) -> Result<CscMatrix> {
        self.to_coo()?.to_csc()
    }
    pub fn transpose_to_csc(&self) -> Result<CscMatrix> {
        CscMatrix::new(
            self.row_ptr.clone(),
            self.columns.clone(),
            self.values.clone(),
            [self.shape[1], self.shape[0]],
        )
    }
    pub fn softmax(&self, dim: isize) -> Result<Self> {
        self.to_coo()?.softmax(dim)?.to_csr()
    }
    pub fn log_softmax(&self, dim: isize) -> Result<Self> {
        self.to_coo()?.log_softmax(dim)?.to_csr()
    }
}
