//! Two-dimensional block-compressed layouts. Block support is discrete metadata.
use super::*;

#[derive(Clone, Debug)]
struct Blocks {
    ptr: Vec<usize>,
    indices: Vec<usize>,
    values: Tensor,
    shape: [usize; 2],
    block: [usize; 2],
    row_major: bool,
}

fn geometry(shape: [usize; 2], block: [usize; 2]) -> Result<()> {
    checked_size(&shape)?;
    if block.contains(&0)
        || !shape[0].is_multiple_of(block[0])
        || !shape[1].is_multiple_of(block[1])
    {
        return Err(invalid(
            "block dimensions must be positive and divide the matrix dimensions",
        ));
    }
    checked_size(&block)?;
    Ok(())
}

// Half gradients must accumulate before narrowing. In particular, two products
// smaller than the minimum half subnormal can have a representable sum.
// This local F64 working graph follows the reference kernel's accumulation,
// retaining derivatives through casts without materializing the sparse matrix.
fn half_vjp(
    values: &Tensor,
    dense: &Tensor,
    seed: &Tensor,
    rows: &[usize],
    cols: &[usize],
    shape: [usize; 2],
) -> Result<Vec<Tensor>> {
    let work_values = values.to_dtype(DType::F64)?;
    let work_dense = dense.to_dtype(DType::F64)?;
    let work_seed = seed.to_dtype(DType::F64)?;
    let dv = work_seed
        .gather_rows(rows)?
        .mul(&work_dense.gather_rows(cols)?)?
        .sum_axis(1, false)?
        .reshape(&values.shape())?
        .to_dtype(values.dtype())?;
    let transpose = CooTensor::new(
        vec![cols.to_vec(), rows.to_vec()],
        work_values.flatten()?,
        vec![shape[1], shape[0]],
    )?;
    let db = transpose.matmul(&work_seed)?.to_dtype(dense.dtype())?;
    Ok(vec![dv, db])
}

impl Blocks {
    fn new(
        ptr: Vec<usize>,
        indices: Vec<usize>,
        values: Tensor,
        shape: [usize; 2],
        row_major: bool,
    ) -> Result<Self> {
        let vs = values.shape();
        if vs.len() != 3 {
            return Err(invalid(
                "block values must have shape [nnzb, block_rows, block_columns]",
            ));
        }
        let out = Self {
            ptr,
            indices,
            values,
            shape,
            block: [vs[1], vs[2]],
            row_major,
        };
        out.validate()?;
        Ok(out)
    }
    fn validate(&self) -> Result<()> {
        geometry(self.shape, self.block)?;
        let major = usize::from(!self.row_major);
        let minor = 1 - major;
        let major_count = self.shape[major] / self.block[major];
        let minor_count = self.shape[minor] / self.block[minor];
        if !self.values.dtype().is_floating()
            || self.values.shape() != [self.indices.len(), self.block[0], self.block[1]]
            || major_count.checked_add(1) != Some(self.ptr.len())
            || self.ptr.first() != Some(&0)
            || self.ptr.last() != Some(&self.indices.len())
            || self.ptr.windows(2).any(|w| w[0] > w[1])
            || self.indices.iter().any(|&i| i >= minor_count)
        {
            return Err(invalid(
                "invalid block-compressed pointers, indices, values, or dtype",
            ));
        }
        Ok(())
    }
    fn coordinates(&self) -> Result<(Vec<usize>, Vec<usize>)> {
        self.validate()?;
        let [br, bc] = self.block;
        let mut rows = Vec::with_capacity(self.values.numel());
        let mut cols = Vec::with_capacity(self.values.numel());
        for major in 0..self.ptr.len() - 1 {
            for entry in self.ptr[major]..self.ptr[major + 1] {
                let minor = self.indices[entry];
                let (block_row, block_col) = if self.row_major {
                    (major, minor)
                } else {
                    (minor, major)
                };
                for row in 0..br {
                    for col in 0..bc {
                        rows.push(block_row * br + row);
                        cols.push(block_col * bc + col);
                    }
                }
            }
        }
        Ok((rows, cols))
    }
    fn raw_coo(&self) -> Result<CooTensor> {
        let (rows, cols) = self.coordinates()?;
        CooTensor::new(vec![rows, cols], self.values.flatten()?, self.shape)
    }
    fn canonical(&self) -> bool {
        (0..self.ptr.len() - 1).all(|major| {
            self.indices[self.ptr[major]..self.ptr[major + 1]]
                .windows(2)
                .all(|w| w[0] < w[1])
        })
    }
    fn from_coo(input: &CooTensor, block: [usize; 2], row_major: bool) -> Result<Self> {
        if input.shape().len() != 2 {
            return Err(invalid(
                "block conversion requires a two-dimensional COO tensor",
            ));
        }
        let shape = [input.shape()[0], input.shape()[1]];
        geometry(shape, block)?;
        validate_values(input.values(), input.nnz())?;
        let mut groups = BTreeMap::<(usize, usize), usize>::new();
        for (&row, &col) in input.indices()[0].iter().zip(&input.indices()[1]) {
            let (r, c) = (row / block[0], col / block[1]);
            groups.insert(if row_major { (r, c) } else { (c, r) }, 0);
        }
        for (i, group) in groups.values_mut().enumerate() {
            *group = i;
        }
        let area = checked_size(&block)?;
        let size = checked_size(&[groups.len(), block[0], block[1]])?;
        let map = input.indices()[0]
            .iter()
            .zip(&input.indices()[1])
            .map(|(&row, &col)| {
                let (r, c) = (row / block[0], col / block[1]);
                let key = if row_major { (r, c) } else { (c, r) };
                (groups[&key] * area + (row % block[0]) * block[1] + col % block[1]) as i64
            })
            .collect();
        let values = Tensor::full(&[size], 0., input.dtype())?
            .scatter_add(
                0,
                &Tensor::from_i64(map, vec![input.nnz()])?,
                input.values(),
            )?
            .reshape(&[groups.len(), block[0], block[1]])?;
        let major_axis = usize::from(!row_major);
        let length = (shape[major_axis] / block[major_axis])
            .checked_add(1)
            .ok_or_else(|| invalid("block pointer size overflows"))?;
        checked_size(&[length])?;
        let mut ptr = vec![0; length];
        let mut indices = Vec::with_capacity(groups.len());
        for &(major, minor) in groups.keys() {
            ptr[major + 1] += 1;
            indices.push(minor);
        }
        for i in 1..ptr.len() {
            ptr[i] += ptr[i - 1];
        }
        Self::new(ptr, indices, values, shape, row_major)
    }
    fn from_dense(input: &Tensor, block: [usize; 2], row_major: bool) -> Result<Self> {
        if input.ndim() != 2 || !input.dtype().is_floating() {
            return Err(invalid("dense block conversion requires a floating matrix"));
        }
        let shape = [input.shape()[0], input.shape()[1]];
        geometry(shape, block)?;
        let major_axis = usize::from(!row_major);
        let minor_axis = 1 - major_axis;
        let length = (shape[major_axis] / block[major_axis])
            .checked_add(1)
            .ok_or_else(|| invalid("block pointer size overflows"))?;
        checked_size(&[length])?;
        let mut ptr = vec![0; length];
        let mut indices = vec![];
        let mut map = vec![];
        let values = input.data();
        for major in 0..length - 1 {
            // The outer axis is the compressed block axis, never the dense extent.
            for minor in 0..shape[minor_axis] / block[minor_axis] {
                let (r, c) = if row_major {
                    (major, minor)
                } else {
                    (minor, major)
                };
                let nonzero = (0..block[0]).any(|i| {
                    (0..block[1])
                        .any(|j| values[(r * block[0] + i) * shape[1] + c * block[1] + j] != 0.)
                });
                if nonzero {
                    indices.push(minor);
                    for i in 0..block[0] {
                        for j in 0..block[1] {
                            map.push((r * block[0] + i) * shape[1] + c * block[1] + j);
                        }
                    }
                }
            }
            ptr[major + 1] = indices.len();
        }
        let nnzb = indices.len();
        let values = input
            .flatten()?
            .index_select(0, &map)?
            .reshape(&[nnzb, block[0], block[1]])?;
        Self::new(ptr, indices, values, shape, row_major)
    }
    fn transposed(&self) -> Result<Self> {
        self.validate()?;
        Self::new(
            self.ptr.clone(),
            self.indices.clone(),
            self.values.transpose(1, 2)?,
            [self.shape[1], self.shape[0]],
            !self.row_major,
        )
    }
    fn matmul(&self, dense: &Tensor) -> Result<Tensor> {
        self.validate()?;
        if dense.ndim() == 1 {
            return self
                .matmul(&dense.reshape(&[dense.numel(), 1])?)?
                .reshape(&[self.shape[0]]);
        }
        let ds = dense.shape();
        if ds.len() != 2 || ds[0] != self.shape[1] || dense.dtype() != self.values.dtype() {
            return Err(invalid(
                "block matmul requires matching floating dtypes and matrix dimensions",
            ));
        }
        let _profile =
            crate::profiler::record_operation("sparse::block_matmul", &[&self.values, dense]);
        let (rows, cols, width) = (self.shape[0], self.shape[1], ds[1]);
        let mut result = vec![0.; checked_size(&[rows, width])?];
        let values = self.values.data();
        let b = dense.data();
        let [br, bc] = self.block;
        for major in 0..self.ptr.len() - 1 {
            for entry in self.ptr[major]..self.ptr[major + 1] {
                let minor = self.indices[entry];
                let (r, c) = if self.row_major {
                    (major, minor)
                } else {
                    (minor, major)
                };
                for i in 0..br {
                    for j in 0..bc {
                        let v = values[(entry * br + i) * bc + j];
                        for k in 0..width {
                            result[(r * br + i) * width + k] += v * b[(c * bc + j) * width + k];
                        }
                    }
                }
            }
        }
        let dtype = self.values.dtype();
        if !crate::tensor::is_grad_enabled()
            || !(self.values.requires_grad() || dense.requires_grad())
        {
            return Tensor::new_with_dtype(result, [rows, width], dtype);
        }
        let coordinates = std::rc::Rc::new(self.coordinates()?);
        let graph_coordinates = coordinates.clone();
        let input_values = self.values.clone();
        let input_dense = dense.clone();
        let numeric_values = input_values.clone();
        let numeric_dense = input_dense.clone();
        let value_shape = self.values.shape();
        let half = matches!(dtype, DType::F16 | DType::BF16);
        Tensor::operation_with_graph(
            result,
            vec![rows, width],
            vec![self.values.clone(), dense.clone()],
            move |g| {
                let (row_indices, col_indices) = coordinates.as_ref();
                if half {
                    return crate::no_grad(|| {
                        let seed = Tensor::new_with_dtype(g.to_vec(), vec![rows, width], dtype)?;
                        Ok(half_vjp(
                            &numeric_values,
                            &numeric_dense,
                            &seed,
                            row_indices,
                            col_indices,
                            [rows, cols],
                        )?
                        .iter()
                        .map(Tensor::data)
                        .collect())
                    });
                }
                let mut dv = vec![0.; values.len()];
                let mut db = vec![0.; checked_size(&[cols, width])?];
                for (entry, (&row, &col)) in row_indices.iter().zip(col_indices).enumerate() {
                    for k in 0..width {
                        dv[entry] += g[row * width + k] * b[col * width + k];
                        db[col * width + k] += g[row * width + k] * values[entry];
                    }
                }
                Ok(vec![dv, db])
            },
            move |g| {
                let (graph_rows, graph_cols) = graph_coordinates.as_ref();
                if half {
                    return half_vjp(
                        &input_values,
                        &input_dense,
                        g,
                        graph_rows,
                        graph_cols,
                        [rows, cols],
                    );
                }
                let dv = g
                    .gather_rows(graph_rows)?
                    .mul(&input_dense.gather_rows(graph_cols)?)?
                    .sum_axis(1, false)?
                    .reshape(&value_shape)?;
                let transpose = CooTensor::new(
                    vec![graph_cols.clone(), graph_rows.clone()],
                    input_values.flatten()?,
                    vec![cols, rows],
                )?;
                Ok(vec![dv, transpose.matmul(g)?])
            },
        )
    }
}

/// Two-dimensional block compressed sparse rows, with dense scalar blocks.
/// Unsorted and duplicate block columns are accepted and denote addition.
#[derive(Clone, Debug)]
pub struct BsrMatrix(Blocks);

/// Two-dimensional block compressed sparse columns, with dense scalar blocks.
/// Unsorted and duplicate block rows are accepted and denote addition.
#[derive(Clone, Debug)]
pub struct BscMatrix(Blocks);

macro_rules! block_api {
    ($name:ident, $row_major:expr) => {
        impl $name {
            /// Values have shape (nnzb, block_rows, block_columns). Positive block
            /// sizes must divide the matrix dimensions; only floating values.
            pub fn new(
                ptr: Vec<usize>,
                indices: Vec<usize>,
                values: Tensor,
                shape: [usize; 2],
            ) -> Result<Self> {
                Ok(Self(Blocks::new(ptr, indices, values, shape, $row_major)?))
            }
            /// Preserve every block containing an explicit COO coordinate, even
            /// zero-valued coordinates. Missing cells are zero; duplicates add.
            pub fn from_coo(input: &CooTensor, block_shape: [usize; 2]) -> Result<Self> {
                Ok(Self(Blocks::from_coo(input, block_shape, $row_major)?))
            }
            /// Keep blocks with any element !=0, including NaN/Inf. Selection is
            /// discrete; gradients flow through all cells of retained blocks.
            pub fn from_dense(input: &Tensor, block_shape: [usize; 2]) -> Result<Self> {
                Ok(Self(Blocks::from_dense(input, block_shape, $row_major)?))
            }
            pub fn shape(&self) -> [usize; 2] {
                self.0.shape
            }
            pub fn block_shape(&self) -> [usize; 2] {
                self.0.block
            }
            pub fn values(&self) -> &Tensor {
                &self.0.values
            }
            pub fn nnzb(&self) -> usize {
                self.0.indices.len()
            }
            pub fn dtype(&self) -> DType {
                self.0.values.dtype()
            }
            pub fn is_canonical(&self) -> bool {
                self.0.canonical()
            }
            pub fn coalesce(&self) -> Result<Self> {
                if self.is_canonical() {
                    self.0.validate()?;
                    return Ok(self.clone());
                }
                Self::from_coo(&self.0.raw_coo()?, self.0.block)
            }
            /// Coalesced scalar COO, retaining explicit zeros inside stored blocks.
            pub fn to_coo(&self) -> Result<CooTensor> {
                self.0.raw_coo()?.coalesce()
            }
            pub fn to_csr(&self) -> Result<CsrMatrix> {
                self.to_coo()?.to_csr()
            }
            pub fn to_csc(&self) -> Result<CscMatrix> {
                self.to_coo()?.to_csc()
            }
            pub fn to_dense(&self) -> Result<Tensor> {
                self.0.raw_coo()?.to_dense()
            }
            /// Visit stored blocks directly. Graph VJPs use fixed-support gathers
            /// and sparse transpose products, never a dense copy of the matrix.
            pub fn matmul(&self, dense: &Tensor) -> Result<Tensor> {
                self.0.matmul(dense)
            }
        }
    };
}
block_api!(BsrMatrix, true);
block_api!(BscMatrix, false);

impl BsrMatrix {
    pub fn row_ptr(&self) -> &[usize] {
        &self.0.ptr
    }
    pub fn column_indices(&self) -> &[usize] {
        &self.0.indices
    }
    /// Exchange compressed axis and transpose each block as a shared-storage view.
    pub fn transpose(&self) -> Result<BscMatrix> {
        Ok(BscMatrix(self.0.transposed()?))
    }
    pub fn to_bsc(&self) -> Result<BscMatrix> {
        BscMatrix::from_coo(&self.0.raw_coo()?, self.0.block)
    }
}
impl BscMatrix {
    pub fn column_ptr(&self) -> &[usize] {
        &self.0.ptr
    }
    pub fn row_indices(&self) -> &[usize] {
        &self.0.indices
    }
    /// Exchange compressed axis and transpose each block as a shared-storage view.
    pub fn transpose(&self) -> Result<BsrMatrix> {
        Ok(BsrMatrix(self.0.transposed()?))
    }
    pub fn to_bsr(&self) -> Result<BsrMatrix> {
        BsrMatrix::from_coo(&self.0.raw_coo()?, self.0.block)
    }
}
