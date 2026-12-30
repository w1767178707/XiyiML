//! Row-backed embeddings and a lazy masked SparseAdam update path.
use super::{checked_size, invalid};
use crate::{DType, Error, Result, Tensor, nn::Module, random::Rng};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};
mod optimizer;

/// A row-sparse gradient; duplicate row IDs are summed by `coalesce`.
#[derive(Clone, Debug)]
pub struct RowSparseGradient {
    rows: Vec<usize>,
    values: Tensor,
    shape: [usize; 2],
}
impl RowSparseGradient {
    pub fn new(rows: Vec<usize>, values: Tensor, shape: [usize; 2]) -> Result<Self> {
        checked_size(&shape)?;
        if !values.dtype().is_floating()
            || values.shape() != [rows.len(), shape[1]]
            || rows.iter().any(|&r| r >= shape[0])
        {
            return Err(Error::InvalidShape(
                "row-sparse gradient dimensions, dtype or indices disagree".into(),
            ));
        }
        Ok(Self {
            rows,
            values,
            shape,
        })
    }
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub fn coalesce(&self) -> Result<Self> {
        if self.rows.windows(2).all(|w| w[0] < w[1]) {
            return Ok(self.clone());
        }
        let mut groups: BTreeMap<usize, usize> = self.rows.iter().map(|&r| (r, 0)).collect();
        for (i, (_, group)) in groups.iter_mut().enumerate() {
            *group = i;
        }
        let index = self
            .rows
            .iter()
            .flat_map(|r| std::iter::repeat_n(groups[r] as i64, self.shape[1]))
            .collect();
        let values = Tensor::full(&[groups.len(), self.shape[1]], 0.0, self.values.dtype())?
            .scatter_add(
                0,
                &Tensor::from_i64(index, self.values.shape())?,
                &self.values,
            )?;
        Self::new(groups.into_keys().collect(), values, self.shape)
    }
    /// Explicitly materialize the full gradient. SparseAdam does not call this.
    pub fn to_dense(&self) -> Result<Tensor> {
        let index = self
            .rows
            .iter()
            .flat_map(|&r| std::iter::repeat_n(r as i64, self.shape[1]))
            .collect();
        Tensor::full(&self.shape, 0.0, self.values.dtype())?.scatter_add(
            0,
            &Tensor::from_i64(index, self.values.shape())?,
            &self.values,
        )
    }
}

#[derive(Debug)]
struct Table {
    rows: Vec<Tensor>,
    empty_anchor: Tensor,
    empty_gradient: Cell<bool>,
    width: usize,
    padding: Cell<Option<usize>>,
    touched: RefCell<BTreeSet<usize>>,
    parents: RefCell<BTreeSet<usize>>,
}
/// Dense parameter rows with genuinely row-sparse gradients. Unlike the regular
/// Embedding, the table is a collection of row leaves, not one contiguous Tensor.
/// Clones alias the same table. Only looked-up rows enter the graph or optimizer.
#[derive(Clone, Debug)]
pub struct SparseEmbedding {
    table: Rc<Table>,
}
impl SparseEmbedding {
    pub fn new(vocabulary: usize, width: usize, rng: &mut Rng) -> Result<Self> {
        Self::new_with_dtype(vocabulary, width, DType::F64, rng)
    }
    pub fn new_with_dtype(
        vocabulary: usize,
        width: usize,
        dtype: DType,
        rng: &mut Rng,
    ) -> Result<Self> {
        if vocabulary == 0 || width == 0 || !dtype.is_floating() {
            return Err(invalid(
                "sparse embedding requires positive dimensions and floating dtype",
            ));
        }
        checked_size(&[vocabulary, width])?;
        let rows = (0..vocabulary)
            .map(|_| {
                let t = Tensor::new_with_dtype(
                    (0..width).map(|_| rng.normal()).collect(),
                    vec![width],
                    dtype,
                )?;
                t.set_requires_grad(true)?;
                Ok(t)
            })
            .collect::<Result<Vec<_>>>()?;
        let empty_anchor = Tensor::new_with_dtype(vec![], vec![0], dtype)?;
        empty_anchor.set_requires_grad(true)?;
        let table = Rc::new(Table {
            rows,
            empty_anchor,
            empty_gradient: Cell::new(false),
            width,
            padding: Cell::new(None),
            touched: RefCell::new(BTreeSet::new()),
            parents: RefCell::new(BTreeSet::new()),
        });
        for (row, parameter) in table.rows.iter().enumerate() {
            let weak = Rc::downgrade(&table);
            let _ = parameter.register_post_accumulate_grad_hook(move || {
                if let Some(table) = weak.upgrade() {
                    table.parents.borrow_mut().insert(row);
                    if Some(row) != table.padding.get() {
                        table.touched.borrow_mut().insert(row);
                    }
                }
            })?;
        }
        let weak = Rc::downgrade(&table);
        let _ = table
            .empty_anchor
            .register_post_accumulate_grad_hook(move || {
                if let Some(table) = weak.upgrade() {
                    table.empty_gradient.set(true);
                }
            })?;
        Ok(Self { table })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.table.rows.len(), self.table.width]
    }
    pub fn dtype(&self) -> DType {
        self.table.rows[0].dtype()
    }
    pub fn padding_idx(self, index: usize) -> Result<Self> {
        if index >= self.table.rows.len() {
            return Err(invalid("padding index is outside vocabulary"));
        }
        self.table.rows[index].assign(&vec![0.0; self.table.width])?;
        self.table.padding.set(Some(index));
        Ok(self)
    }
    pub fn row(&self, index: usize) -> Result<Tensor> {
        self.table
            .rows
            .get(index)
            .cloned()
            .ok_or_else(|| invalid("embedding row outside vocabulary"))
    }
    pub fn to_dense(&self) -> Result<Tensor> {
        Tensor::stack(&self.table.rows, 0)
    }
    pub fn lookup(&self, indices: &[usize]) -> Result<Tensor> {
        let shape = self.shape();
        let dtype = self.dtype();
        if indices.iter().any(|&i| i >= shape[0]) {
            return Err(invalid("embedding token outside vocabulary"));
        }
        let padding = self.table.padding.get();
        let mut positions = BTreeMap::<usize, Vec<usize>>::new();
        let mut output = Vec::with_capacity(indices.len() * shape[1]);
        for (position, &row) in indices.iter().enumerate() {
            let t = &self.table.rows[row];
            if t.shape() != [shape[1]] || t.dtype() != dtype {
                return Err(Error::InvalidShape(
                    "embedding row has an incompatible shape or dtype".into(),
                ));
            }
            output.extend(t.data());
            if Some(row) != padding {
                positions.entry(row).or_default().push(position);
            }
        }
        // A zero-element leaf marks a defined empty sparse gradient without
        // pretending a real vocabulary row was touched. Bookkeeping occurs only
        // after actual leaf accumulation, never during forward/functional VJPs.
        let empty = positions.is_empty();
        let parents = if empty {
            self.table.empty_anchor.to_dtype_in_place(dtype)?;
            self.table
                .empty_anchor
                .set_requires_grad(self.table.rows[padding.unwrap_or(0)].requires_grad())?;
            vec![self.table.empty_anchor.clone()]
        } else {
            positions
                .keys()
                .map(|&row| self.table.rows[row].clone())
                .collect()
        };
        let groups: Vec<Vec<usize>> = positions.into_values().collect();
        let graph_groups = groups.clone();
        let width = shape[1];
        let result = Tensor::operation_with_graph(
            output,
            vec![indices.len(), width],
            parents,
            move |g| {
                if empty {
                    return Ok(vec![Vec::new()]);
                }
                Ok(groups
                    .iter()
                    .map(|positions| {
                        let mut row = vec![0.0; width];
                        for &position in positions {
                            for j in 0..width {
                                row[j] += g[position * width + j];
                            }
                        }
                        row
                    })
                    .collect())
            },
            move |g| {
                if empty {
                    return Ok(vec![Tensor::full(&[0], 0.0, g.dtype())?]);
                }
                graph_groups
                    .iter()
                    .map(|positions| g.gather_rows(positions)?.sum_axis(0, false))
                    .collect()
            },
        )?;
        Ok(result)
    }
    /// Sum or average bags with row-sparse weight gradients. The bag layout
    /// follows nn::EmbeddingBag, including optional offsets and sample weights.
    /// Use padding_idx on this table to exclude a row from both the reduction
    /// and its gradient. Max pooling is unavailable with sparse gradients.
    pub fn forward_bags(
        &self,
        input: &Tensor,
        offsets: Option<&Tensor>,
        per_sample_weights: Option<&Tensor>,
        mode: crate::nn::EmbeddingBagMode,
        include_last_offset: bool,
    ) -> Result<Tensor> {
        use crate::nn::{
            EmbeddingBagMode,
            functional::{EmbeddingBagOptions, embedding_bag},
        };
        if mode == EmbeddingBagMode::Max {
            return Err(invalid(
                "max embedding bags do not support sparse gradients",
            ));
        }
        if input.dtype() != DType::I64 || !(1..=2).contains(&input.ndim()) {
            return Err(invalid(
                "sparse embedding bags require 1D or 2D I64 indices",
            ));
        }
        // Build an autograd-connected compact table. Both its activation and
        // dense local VJP scale with unique tokens rather than vocabulary size.
        let mut rows = Vec::new();
        let mut compact = BTreeMap::new();
        let ids = input
            .data_i64()?
            .into_iter()
            .map(|i| {
                let row = usize::try_from(i)
                    .ok()
                    .filter(|&r| r < self.shape()[0])
                    .ok_or_else(|| invalid("embedding bag index outside vocabulary"))?;
                Ok(*compact.entry(row).or_insert_with(|| {
                    rows.push(row);
                    (rows.len() - 1) as i64
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        let padding_idx = self
            .table
            .padding
            .get()
            .and_then(|i| compact.get(&i))
            .map(|&id| id as isize);
        embedding_bag(
            &Tensor::from_i64(ids, input.shape())?,
            &self.lookup(&rows)?,
            offsets,
            per_sample_weights,
            EmbeddingBagOptions {
                mode,
                padding_idx,
                include_last_offset,
                scale_grad_by_freq: false,
            },
        )
    }
    /// Collect only defined touched-row gradients, without scanning the vocabulary.
    /// `Some(empty)` denotes a defined empty sparse gradient; `None` means no backward.
    pub fn sparse_grad(&self) -> Result<Option<RowSparseGradient>> {
        if !self.table.empty_gradient.get()
            && !self
                .table
                .parents
                .borrow()
                .iter()
                .any(|&r| self.table.rows[r].grad().is_some())
        {
            return Ok(None);
        }
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for &row in self.table.touched.borrow().iter() {
            if Some(row) == self.table.padding.get() {
                continue;
            }
            if let Some(gradient) = self.table.rows[row].grad() {
                rows.push(row);
                values.extend(gradient);
            }
        }
        let count = rows.len();
        Ok(Some(RowSparseGradient::new(
            rows,
            Tensor::new_with_dtype(values, vec![count, self.table.width], self.dtype())?,
            self.shape(),
        )?))
    }
    pub fn zero_grad(&self) {
        self.table.empty_anchor.zero_grad();
        self.table.empty_gradient.set(false);
        let parents = std::mem::take(&mut *self.table.parents.borrow_mut());
        for row in parents {
            self.table.rows[row].zero_grad();
        }
        self.table.touched.borrow_mut().clear();
    }
}
impl Module for SparseEmbedding {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.requires_grad() {
            return Err(invalid("embedding indices cannot require gradients"));
        }
        let indices = if input.dtype() == DType::I64 {
            input
                .data_i64()?
                .into_iter()
                .map(|i| usize::try_from(i).map_err(|_| invalid("negative embedding token")))
                .collect::<Result<Vec<_>>>()?
        } else {
            input
                .data()
                .into_iter()
                .map(|x| {
                    if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x < self.shape()[0] as f64 {
                        Ok(x as usize)
                    } else {
                        Err(invalid("invalid embedding token"))
                    }
                })
                .collect::<Result<Vec<_>>>()?
        };
        let mut shape = input.shape();
        shape.push(self.table.width);
        self.lookup(&indices)?.reshape(&shape)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.table.rows.clone()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.table
            .rows
            .iter()
            .enumerate()
            .map(|(i, t)| (format!("row.{i}"), t.clone()))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SparseAdamConfig {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub maximize: bool,
}
impl Default for SparseAdamConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            maximize: false,
        }
    }
}
impl SparseAdamConfig {
    fn validate(&self) -> Result<()> {
        if !self.learning_rate.is_finite()
            || self.learning_rate < 0.0
            || !self.beta1.is_finite()
            || !(0.0..1.0).contains(&self.beta1)
            || !self.beta2.is_finite()
            || !(0.0..1.0).contains(&self.beta2)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(invalid(
                "invalid SparseAdam learning rate, betas or epsilon",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct SparseAdamRowState {
    pub first: Vec<f64>,
    pub second: Vec<f64>,
}
/// Moments are allocated only for rows which have received an update.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseAdamState {
    pub step: u64,
    pub shape: [usize; 2],
    pub dtype: DType,
    pub padding_idx: Option<usize>,
    pub config: SparseAdamConfig,
    pub rows: BTreeMap<usize, SparseAdamRowState>,
}
/// Masked Adam with a single table update counter, matching PyTorch SparseAdam.
/// Untouched rows retain both their values and moments. The inherent state API
/// is row-sparse; the Optimizer trait also supports generic trainers/checkpoints.
#[derive(Debug)]
pub struct SparseAdam {
    embedding: SparseEmbedding,
    state: SparseAdamState,
    parameters: Vec<Tensor>,
}
impl SparseAdam {
    pub fn new(embedding: &SparseEmbedding, learning_rate: f64) -> Result<Self> {
        Self::with_config(
            embedding,
            SparseAdamConfig {
                learning_rate,
                ..Default::default()
            },
        )
    }
    pub fn with_config(embedding: &SparseEmbedding, config: SparseAdamConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            embedding: embedding.clone(),
            parameters: embedding.table.rows.clone(),
            state: SparseAdamState {
                step: 0,
                shape: embedding.shape(),
                dtype: embedding.dtype(),
                padding_idx: embedding.table.padding.get(),
                config,
                rows: BTreeMap::new(),
            },
        })
    }
    pub fn zero_grad(&self) {
        self.embedding.zero_grad();
    }
    pub fn learning_rate(&self) -> f64 {
        self.state.config.learning_rate
    }
    pub fn set_learning_rate(&mut self, value: f64) -> Result<()> {
        let mut config = self.state.config.clone();
        config.learning_rate = value;
        config.validate()?;
        self.state.config = config;
        Ok(())
    }
    pub fn allocated_rows(&self) -> usize {
        self.state.rows.len()
    }
    pub fn state_dict(&self) -> SparseAdamState {
        let mut state = self.state.clone();
        state.dtype = self.embedding.dtype();
        state
    }
    pub fn load_state_dict(&mut self, state: &SparseAdamState) -> Result<()> {
        state.config.validate()?;
        if state.shape != self.embedding.shape()
            || state.dtype != self.embedding.dtype()
            || state.padding_idx != self.embedding.table.padding.get()
            || state.step == 0 && !state.rows.is_empty()
        {
            return Err(invalid(
                "SparseAdam state does not match its embedding table",
            ));
        }
        let width = state.shape[1];
        for (&row, moments) in &state.rows {
            if row >= state.shape[0]
                || Some(row) == state.padding_idx
                || moments.first.len() != width
                || moments.second.len() != width
                || moments
                    .first
                    .iter()
                    .chain(&moments.second)
                    .any(|v| !v.is_finite())
                || moments.second.iter().any(|&v| v < 0.0)
            {
                return Err(invalid("invalid SparseAdam row moments"));
            }
        }
        self.state = state.clone();
        Ok(())
    }
    pub fn step(&mut self) -> Result<()> {
        if let Some(gradient) = self.embedding.sparse_grad()? {
            self.step_with_gradient(&gradient)?;
        }
        Ok(())
    }
    pub fn step_with_gradient(&mut self, gradient: &RowSparseGradient) -> Result<()> {
        if gradient.shape() != self.state.shape
            || gradient.values.dtype() != self.embedding.dtype()
            || self.state.padding_idx != self.embedding.table.padding.get()
        {
            return Err(invalid("SparseAdam gradient or table schema changed"));
        }
        let gradient = gradient.coalesce()?;
        let next = self
            .state
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("SparseAdam step counter overflow"))?;
        let c = &self.state.config;
        let step_size = c.learning_rate * (1.0 - c.beta2.powf(next as f64)).sqrt()
            / (1.0 - c.beta1.powf(next as f64));
        let width = self.state.shape[1];
        let g = gradient.values.data();
        let mut candidates = Vec::new();
        for (entry, &row) in gradient.rows.iter().enumerate() {
            if Some(row) == self.state.padding_idx {
                continue;
            }
            let parameter = &self.embedding.table.rows[row];
            if !parameter.is_leaf()
                || !parameter.requires_grad()
                || parameter.dtype() != self.embedding.dtype()
                || parameter.shape() != [width]
            {
                return Err(invalid(
                    "SparseAdam needs compatible trainable floating row leaves",
                ));
            }
            let values = parameter.data();
            if values.iter().any(|x| !x.is_finite()) {
                return Err(invalid("SparseAdam parameter contains nonfinite values"));
            }
            let mut moments =
                self.state
                    .rows
                    .get(&row)
                    .cloned()
                    .unwrap_or_else(|| SparseAdamRowState {
                        first: vec![0.0; width],
                        second: vec![0.0; width],
                    });
            let mut updated = Vec::with_capacity(width);
            for j in 0..width {
                let grad = if c.maximize {
                    -g[entry * width + j]
                } else {
                    g[entry * width + j]
                };
                if !grad.is_finite() {
                    return Err(invalid("SparseAdam gradient contains nonfinite values"));
                }
                moments.first[j] += (1.0 - c.beta1) * (grad - moments.first[j]);
                moments.second[j] += (1.0 - c.beta2) * (grad * grad - moments.second[j]);
                let value = values[j]
                    - step_size * moments.first[j] / (moments.second[j].sqrt() + c.epsilon);
                if !moments.first[j].is_finite()
                    || !moments.second[j].is_finite()
                    || !parameter.dtype().can_represent_finite(value)
                {
                    return Err(invalid("SparseAdam update would produce nonfinite values"));
                }
                updated.push(value);
            }
            candidates.push((row, updated, moments));
        }
        for (row, updated, moments) in candidates {
            self.embedding.table.rows[row].assign(&updated)?;
            self.state.rows.insert(row, moments);
        }
        self.state.step = next;
        self.state.dtype = self.embedding.dtype();
        Ok(())
    }
}
