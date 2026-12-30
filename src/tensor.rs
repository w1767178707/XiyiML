//! CPU tensors with shared strided storage and reverse-mode differentiation.
//!
//! Rust cloning shares tensor identity. `detach` shares storage without a graph;
//! `copy` creates independent storage. Graphs are local to a thread; models can run on different
//! threads. Backward accumulates leaf gradients, so call `zero_grad` each step.
use crate::{Error, Result};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, HashSet},
    fmt,
    rc::{Rc, Weak},
    sync::Arc,
};
mod activation;
pub(crate) use activation::{gate_block, positive_part, positive_part_f32};
mod calculus;
mod contractions;
mod dense_binary;
mod elementary;
mod extensions;
use crate::dtype::half;
mod extrema;
mod indexing;
mod inplace;
mod number_ops;
mod numeric_utils;
mod ops;
mod reindex;

fn axis(dim: isize, rank: usize) -> Result<usize> {
    let d = if dim < 0 { rank as isize + dim } else { dim };
    if d < 0 || d as usize >= rank {
        return Err(Error::InvalidShape("axis outside tensor rank".into()));
    }
    Ok(d as usize)
}

mod research_ops;
mod search_hist;
mod selection;
mod shape_utils;
mod softmax;
mod statistics;
mod update;
pub use calculus::GradientSpacing;
pub use extensions::ScatterReduction;
pub use indexing::TensorIndex;
pub use statistics::{QuantileInterpolation, UniqueResult};
pub(crate) use update::ContiguousUpdate;

thread_local! { static TRACK_GRAD: Cell<bool> = const { Cell::new(true) }; }

/// Disable graph construction for the duration of a closure (nesting and panic safe).
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    set_grad_enabled(false, f)
}
/// Enable graph construction temporarily, including inside a no_grad scope.
pub fn enable_grad<T>(f: impl FnOnce() -> T) -> T {
    set_grad_enabled(true, f)
}
/// Whether new operations currently record an autograd graph on this thread.
pub fn is_grad_enabled() -> bool {
    TRACK_GRAD.get()
}
/// Scoped gradient mode, restored on return or unwinding.
pub fn set_grad_enabled<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            TRACK_GRAD.set(self.0);
        }
    }
    let _guard = Guard(TRACK_GRAD.replace(enabled));
    f()
}

type Backward = dyn Fn(&[f64]) -> Result<Vec<Vec<f64>>>;
type GraphBackward = dyn Fn(&Tensor) -> Result<Vec<Tensor>>;
type Contributions = Result<Vec<Option<Vec<f64>>>>;
type BorrowedBackward = dyn Fn(&[f64]) -> Contributions;
type SharedBackward = dyn Fn(&[f64], Option<&Arc<Vec<f64>>>) -> Contributions;

#[derive(Clone)]
enum OptionalBackward {
    Borrowed(Rc<BorrowedBackward>),
    Shared(Rc<SharedBackward>),
}
impl OptionalBackward {
    fn apply(&self, seed: &[f64]) -> Contributions {
        match self {
            Self::Borrowed(rule) => rule(seed),
            Self::Shared(rule) => rule(seed, None),
        }
    }
}
type TensorVjp = dyn Fn(&[(Tensor, u64)], &Tensor) -> Result<Vec<Option<Tensor>>>;
type OptionalGraphBackward = dyn Fn(&Tensor) -> Result<Vec<Option<Tensor>>>;
type PostHook = Rc<dyn Fn()>;

// The first contribution used to be added to a zero-filled allocation. Keep
// the IEEE result (including signed zero) while taking over its buffer.
fn first_gradient(mut contribution: Vec<f64>) -> Vec<f64> {
    for value in &mut contribution {
        *value += 0.0;
    }
    contribution
}

pub use crate::dtype::DType;

#[derive(Clone, Debug)]
enum Buffer {
    F16(Vec<u16>),
    BF16(Vec<u16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}
impl Buffer {
    fn destination(dtype: DType, count: usize) -> (Option<Self>, bool) {
        if !matches!(dtype, DType::F32 | DType::F64)
            || !REUSE_BYTES.contains(&count.saturating_mul(dtype.element_size()))
        {
            return (None, false);
        }
        let bytes = count * dtype.element_size();
        let buffer = CPU_DESTINATIONS
            .try_with(|cache| {
                let mut cache = cache.borrow_mut();
                let index = cache
                    .iter()
                    .rposition(|v| v.dtype() == dtype && v.byte_len() == bytes)?;
                Some(cache.remove(index))
            })
            .ok()
            .flatten();
        (buffer, true)
    }

    fn recycle(self) {
        // Keep the working set bounded even for changing batch sizes. Only
        // exact-capacity buffers are admitted so the byte budget is physical.
        let bytes = self.byte_len();
        if !REUSE_BYTES.contains(&bytes)
            || !match &self {
                Self::F32(v) => v.len() == v.capacity(),
                Self::F64(v) => v.len() == v.capacity(),
                _ => false,
            }
        {
            return;
        }
        let _ = CPU_DESTINATIONS.try_with(|cache| {
            let mut cache = cache.borrow_mut();
            while cache.len() >= 3
                || cache.iter().map(Self::byte_len).sum::<usize>() + bytes > *REUSE_BYTES.end()
            {
                cache.remove(0);
            }
            cache.push(self);
        });
    }
    fn empty_f32(count: usize) -> (Vec<f32>, bool) {
        let (cached, recycle) = Self::destination(DType::F32, count);
        let mut values = match cached {
            Some(Self::F32(v)) => v,
            _ => Vec::new(),
        };
        values.clear();
        (values, recycle)
    }
    fn byte_len(&self) -> usize {
        let n = match self {
            Self::F16(v) | Self::BF16(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
        };
        n * self.dtype().element_size()
    }
    fn dtype(&self) -> DType {
        match self {
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
        }
    }
    fn value(&self, i: usize) -> f64 {
        match self {
            Self::F16(v) => half::decode(v[i], false),
            Self::BF16(v) => half::decode(v[i], true),
            Self::F32(v) => f64::from(v[i]),
            Self::F64(v) => v[i],
            Self::I64(v) => v[i] as f64,
            Self::Bool(v) => f64::from(v[i]),
        }
    }
    fn from_values(values: Vec<f64>, dtype: DType) -> Result<Self> {
        Ok(match dtype {
            DType::F16 => Self::F16(values.into_iter().map(|x| half::encode(x, false)).collect()),
            DType::BF16 => Self::BF16(values.into_iter().map(|x| half::encode(x, true)).collect()),
            DType::F64 => Self::F64(values),
            DType::F32 => Self::F32(values.into_iter().map(|x| x as f32).collect()),
            DType::I64 => {
                if values
                    .iter()
                    .any(|x| !x.is_finite() || *x < i64::MIN as f64 || *x >= -(i64::MIN as f64))
                {
                    return Err(Error::InvalidArgument("integer conversion needs finite representable values; use from_i64 for exact integers".into()));
                }
                Self::I64(values.into_iter().map(|x| x as i64).collect())
            }
            DType::Bool => Self::Bool(values.into_iter().map(|x| x != 0.0).collect()),
        })
    }
}
#[derive(Debug)]
struct Storage {
    data: RefCell<Buffer>,
    version: Cell<u64>,
    profiler_memory: RefCell<crate::profiler::StorageTracker>,
    recycle: bool,
}

// A forward output, temporary F32 seed and F64 adjoint can coexist in
// the original 8 MiB per-thread budget. Views must release storage first.
thread_local! {
    static CPU_DESTINATIONS: RefCell<Vec<Buffer>> = const { RefCell::new(Vec::new()) };
    static JOIN_GRADS: RefCell<JoinGradients> = const { RefCell::new(JoinGradients {
        width: 0, limit: 0, buffers: Vec::new(),
    }) };
}
const REUSE_BYTES: std::ops::RangeInclusive<usize> = (256 << 10)..=(8 << 20);

// Keep up to 4 MiB of equal-size gradient buffers between backward passes.
pub(crate) struct JoinGradients {
    width: usize,
    limit: usize,
    buffers: Vec<Vec<f64>>,
}
impl JoinGradients {
    const MIN: usize = 2048;
    const MAX: usize = (4 << 20) / size_of::<f64>();
    const LARGE: usize = (128 << 10) / size_of::<f64>();

    // Dense weight VJPs also return an owned F64 buffer. Share the existing
    // bounded pool with concatenation, without evicting a set of join buffers.
    pub(crate) fn weight(width: usize) -> Vec<f64> {
        Self::weight_prefix(width, width)
    }

    // All weight callers overwrite every output, so reused entries can keep
    // their length and skip a redundant zero fill before the contraction.
    // The caller appends complete worker blocks. Reserve the whole gradient
    // once, but initialize only the part computed on this thread.
    pub(crate) fn weight_prefix(width: usize, len: usize) -> Vec<f64> {
        debug_assert!(len <= width);
        if (Self::LARGE..=Self::MAX).contains(&width) {
            let owned = JOIN_GRADS.with_borrow_mut(|pool| {
                if pool.width == width {
                    pool.buffers.pop()
                } else {
                    if pool.limit <= 1 {
                        pool.buffers.clear();
                        pool.width = width;
                        pool.limit = 1;
                    }
                    None
                }
            });
            if let Some(mut values) = owned {
                values.resize(len, 0.);
                return values;
            }
        }
        if len == width {
            vec![0.; width]
        } else {
            let mut values = Vec::with_capacity(width);
            values.resize(len, 0.);
            values
        }
    }

    fn acquire(width: usize, count: usize) -> Vec<Vec<f64>> {
        let mut rows = JOIN_GRADS
            .try_with(|pool| {
                let mut pool = pool.borrow_mut();
                if pool.width != width {
                    pool.buffers.clear();
                    pool.width = width;
                }
                pool.limit = count.min(64).min(Self::MAX / width);
                std::mem::take(&mut pool.buffers)
            })
            .unwrap_or_default();
        // Concatenation appends to each buffer instead of overwriting it.
        rows.iter_mut().for_each(Vec::clear);
        rows.resize_with(count, || Vec::with_capacity(width));
        rows
    }
    fn release(values: Vec<f64>) {
        if !(Self::MIN..=Self::MAX).contains(&values.capacity()) {
            return;
        }
        let _ = JOIN_GRADS.try_with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.width == values.capacity() && pool.buffers.len() < pool.limit {
                pool.buffers.push(values);
            }
        });
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if !self.recycle {
            return;
        }
        std::mem::replace(self.data.get_mut(), Buffer::F64(Vec::new())).recycle();
    }
}
struct Node {
    cache_identity: Cell<u64>,
    storage: Rc<Storage>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    grad: RefCell<Option<Vec<f64>>>,
    requires_grad: Cell<bool>,
    parents: Vec<(Tensor, u64)>,
    saved_output_version: Option<u64>,
    backward: Option<Rc<Backward>>,
    graph_backward: Option<Rc<GraphBackward>>,
    optional_backward: Option<OptionalBackward>,
    tensor_vjp: Option<Rc<TensorVjp>>,
    optional_graph_backward: Option<Rc<OptionalGraphBackward>>,
    retain_gradient: Cell<bool>,
    post_hooks: RefCell<Vec<Option<PostHook>>>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.graph_backward.take();
        self.backward.take();
        self.optional_graph_backward.take();
        self.optional_backward.take();
        // Releasing an Rc chain recursively would overflow on long BPTT graphs.
        // Only unwrap uniquely owned nodes: shared branches remain alive normally.
        let mut pending = std::mem::take(&mut self.parents);
        while let Some((parent, _)) = pending.pop() {
            if let Ok(mut node) = Rc::try_unwrap(parent.0) {
                node.graph_backward.take();
                node.backward.take();
                node.optional_graph_backward.take();
                node.optional_backward.take();
                pending.append(&mut node.parents);
            }
        }
    }
}

#[derive(Clone)]
pub struct Tensor(Rc<Node>);

/// Explicitly removable hook. Dropping the handle leaves the hook registered.
#[derive(Clone)]
pub struct GradHookHandle {
    node: Weak<Node>,
    index: usize,
}
impl fmt::Debug for GradHookHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GradHookHandle")
            .field("index", &self.index)
            .finish_non_exhaustive()
    }
}
impl GradHookHandle {
    pub fn remove(&self) {
        if let Some(node) = self.node.upgrade()
            && let Some(slot) = node.post_hooks.borrow_mut().get_mut(self.index)
        {
            *slot = None;
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.0.shape)
            .field("requires_grad", &self.requires_grad())
            .field("dtype", &self.dtype())
            .field("strides", &self.0.strides)
            .field("data", &self.data())
            .finish()
    }
}

pub(crate) fn elements(shape: &[usize]) -> Result<usize> {
    if shape.len() > 32 {
        return Err(Error::InvalidShape("rank must be <= 32".into()));
    }
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&v| v <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| Error::InvalidShape("tensor size overflow".into()))
    })
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        result[i] = result[i + 1].saturating_mul(shape[i + 1]);
    }
    result
}

fn logical_len(shape: &[usize]) -> usize {
    // A permutation can move the zero behind dimensions whose product
    // alone would overflow, even though the view needs no storage.
    if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}

fn contiguous_layout(shape: &[usize], layout: &[usize]) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let mut expected = 1;
    for (&d, &s) in shape.iter().zip(layout).rev() {
        if d != 1 && s != expected {
            return false;
        }
        expected *= d;
    }
    true
}

/// Read a strided view in logical order. Used for tensor data and inverse
/// permutations of borrowed numeric gradients (which have no Tensor storage).
fn collect_values<T: Copy, U>(
    storage: &[T],
    shape: &[usize],
    layout: &[usize],
    start: usize,
    convert: impl Fn(T) -> U,
) -> Vec<U> {
    let count = logical_len(shape);
    if count == 0 {
        return Vec::new();
    }
    if contiguous_layout(shape, layout) {
        return storage[start..start + count]
            .iter()
            .copied()
            .map(convert)
            .collect();
    }
    if let [rows, cols] = *shape {
        // Includes transposed Linear weights, offset views, and zero strides.
        let mut values = Vec::with_capacity(count);
        for row in 0..rows {
            let base = start + row * layout[0];
            values.extend((0..cols).map(|col| convert(storage[base + col * layout[1]])));
        }
        return values;
    }
    // Decode each outer coordinate once. Head/time permutations, narrow slices
    // and broadcasts commonly retain a whole contiguous or regularly strided row.
    let mut split = shape.len();
    let mut width = 1;
    while split > 0 && (shape[split - 1] == 1 || layout[split - 1] == width) {
        split -= 1;
        width *= shape[split];
    }
    let step = if width == 1 {
        split -= 1; // At least one noncontiguous axis remains.
        width = shape[split];
        layout[split]
    } else {
        1
    };
    let mut values = Vec::with_capacity(count);
    // Time/batch swaps and attention views usually retain contiguous features.
    // Walk the two inner strided axes without decoding an index per row.
    if step == 1 && split >= 2 {
        let outer = split - 2;
        let (rows, cols) = (shape[outer], shape[outer + 1]);
        let (dr, dc) = (layout[outer], layout[outer + 1]);
        for block in 0..count / (width * rows * cols) {
            let base = physical_index(start, &shape[..outer], &layout[..outer], block);
            for i in 0..rows {
                let row = base + i * dr;
                for j in 0..cols {
                    let offset = row + j * dc;
                    values.extend(
                        storage[offset..offset + width]
                            .iter()
                            .copied()
                            .map(&convert),
                    );
                }
            }
        }
        return values;
    }
    for row in 0..count / width {
        let base = physical_index(start, &shape[..split], &layout[..split], row);
        if step == 1 {
            values.extend(storage[base..base + width].iter().copied().map(&convert));
        } else {
            values.extend((0..width).map(|j| convert(storage[base + j * step])));
        }
    }
    values
}

pub(crate) fn softmax_row(input: &[f64], out: &mut [f64], log: bool, masked: bool) {
    let max = input.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if masked && max == f64::NEG_INFINITY {
        out.fill(0.0);
        return;
    }
    if log {
        let z = input.iter().map(|&x| (x - max).exp()).sum::<f64>().ln();
        for (y, &x) in out.iter_mut().zip(input) {
            *y = (x - max) - z;
        }
    } else if input.len() >= 32 && !masked {
        softmax::probabilities_f64(input, out, max);
    } else {
        for (y, &x) in out.iter_mut().zip(input) {
            *y = (x - max).exp();
        }
        let z: f64 = out.iter().sum();
        for y in out {
            *y /= z;
        }
    }
}

fn physical_index(
    mut offset: usize,
    shape: &[usize],
    layout: &[usize],
    mut linear: usize,
) -> usize {
    for (&d, &s) in shape.iter().zip(layout).rev() {
        offset += (linear % d) * s;
        linear /= d;
    }
    offset
}

pub(crate) fn mean_values(values: impl Iterator<Item = f64> + Clone, count: usize) -> f64 {
    let sum: f64 = values.clone().sum();
    if sum.is_finite() {
        sum / count as f64
    } else {
        // Fall back only on overflow, preserving subnormal values in normal cases.
        values.map(|x| x / count as f64).sum()
    }
}

fn erf(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    if x.abs() >= 6.0 {
        return x.signum();
    }
    // Positive-term confluent hypergeometric series avoids cancellation:
    // erf(x) = 2*x*exp(-x*x)/sqrt(pi) * 1F1(1; 3/2; x*x).
    let z = x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..256 {
        term *= z / (n as f64 + 0.5);
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    (2.0 / std::f64::consts::PI.sqrt() * x * (-z).exp() * sum).clamp(-1.0, 1.0)
}

pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for (i, d) in out.iter_mut().enumerate() {
        let x = i.checked_sub(rank - a.len()).map_or(1, |j| a[j]);
        let y = i.checked_sub(rank - b.len()).map_or(1, |j| b[j]);
        if x != y && x != 1 && y != 1 {
            return Err(Error::InvalidShape(format!(
                "cannot broadcast {a:?} with {b:?}"
            )));
        }
        *d = if x == 1 { y } else { x };
    }
    elements(&out)?;
    Ok(out)
}

/// Logical elementwise indices. Equal shapes and trailing broadcast operands
/// can be read directly without allocating an element-sized index vector.
enum BinaryIndices {
    Linear,
    Scalar,
    Tile(usize),
    RepeatRows { span: usize, width: usize },
    General(Vec<usize>),
}
impl BinaryIndices {
    fn new(out: &[usize], input: &[usize], count: usize) -> Self {
        if count == 0 || out == input {
            return Self::Linear;
        }
        let tail = &input[input.iter().take_while(|&&d| d == 1).count()..];
        if tail.is_empty() {
            Self::Scalar
        } else if out.ends_with(tail) {
            let width = logical_len(tail);
            if count == width {
                Self::Linear
            } else {
                Self::Tile(width)
            }
        } else {
            if out.len() == input.len() {
                let start = out.iter().zip(input).position(|(a, b)| a != b).unwrap();
                let end = out.iter().zip(input).rposition(|(a, b)| a != b).unwrap() + 1;
                if input[start..end].iter().all(|d| *d == 1) {
                    return Self::RepeatRows {
                        span: logical_len(&out[start..]),
                        width: logical_len(&out[end..]),
                    };
                }
            }
            Self::General(broadcast_map(out, input))
        }
    }
    #[inline]
    fn at(&self, i: usize) -> usize {
        match self {
            Self::Linear => i,
            Self::Scalar => 0,
            Self::Tile(width) => i % width,
            Self::RepeatRows { span, width } => i / span * width + i % width,
            Self::General(indices) => indices[i],
        }
    }
}

pub(crate) fn broadcast_map(out: &[usize], input: &[usize]) -> Vec<usize> {
    let os = strides(out);
    let ins = strides(input);
    let shift = out.len() - input.len();
    (0..logical_len(out))
        .map(|i| {
            input
                .iter()
                .enumerate()
                .map(|(j, &d)| {
                    if d == 1 {
                        0
                    } else {
                        (i / os[j + shift] % out[j + shift]) * ins[j]
                    }
                })
                .sum()
        })
        .collect()
}

impl Tensor {
    pub fn new(data: Vec<f64>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        Self::new_with_dtype(data, shape, DType::F64)
    }
    pub fn new_with_dtype(
        data: Vec<f64>,
        shape: impl Into<Vec<usize>>,
        dtype: DType,
    ) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape(format!(
                "shape {shape:?} does not match {} values",
                data.len()
            )));
        }
        Self::from_buffer(Buffer::from_values(data, dtype)?, shape)
    }
    fn from_buffer(data: Buffer, shape: Vec<usize>) -> Result<Self> {
        Self::from_owned_buffer(data, shape, false)
    }
    fn from_owned_buffer(data: Buffer, shape: Vec<usize>, recycle: bool) -> Result<Self> {
        let layout = strides(&shape);
        let memory = crate::profiler::track_storage(data.byte_len());
        Ok(Self(Rc::new(Node {
            cache_identity: Cell::new(0),
            storage: Rc::new(Storage {
                data: RefCell::new(data),
                version: Cell::new(0),
                profiler_memory: RefCell::new(memory),
                recycle,
            }),
            shape,
            strides: layout,
            offset: 0,
            grad: RefCell::new(None),
            requires_grad: Cell::new(false),
            parents: vec![],
            saved_output_version: None,
            backward: None,
            graph_backward: None,
            optional_backward: None,
            tensor_vjp: None,
            optional_graph_backward: None,
            retain_gradient: Cell::new(false),
            post_hooks: RefCell::new(Vec::new()),
        })))
    }
    /// Import 32-bit indices losslessly into the native I64 index representation.
    pub fn from_i32(data: Vec<i32>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        Self::from_i64(data.into_iter().map(i64::from).collect(), shape)
    }
    pub fn from_i64(data: Vec<i64>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape("integer shape mismatch".into()));
        }
        Self::from_buffer(Buffer::I64(data), shape)
    }
    pub fn from_bool(data: Vec<bool>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape("boolean shape mismatch".into()));
        }
        Self::from_buffer(Buffer::Bool(data), shape)
    }
    /// Construct F32 storage without changing NaN payloads or signaling bits.
    pub fn from_f32_bits(data: Vec<u32>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape("F32 shape mismatch".into()));
        }
        Self::from_buffer(
            Buffer::F32(data.into_iter().map(f32::from_bits).collect()),
            shape,
        )
    }
    /// Logical-order raw F32 bits, including for noncontiguous views.
    pub fn data_f32_bits(&self) -> Result<Vec<u32>> {
        let buffer = self.0.storage.data.borrow();
        let Buffer::F32(data) = &*buffer else {
            return Err(Error::InvalidArgument("tensor dtype is not F32".into()));
        };
        Ok(self.collect_values(data, f32::to_bits))
    }
    /// Construct exact IEEE binary16 storage, including NaN payloads and signed zero.
    pub fn from_f16_bits(data: Vec<u16>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape("F16 shape mismatch".into()));
        }
        Self::from_buffer(Buffer::F16(data), shape)
    }
    /// Construct exact bfloat16 storage, including NaN payloads and signed zero.
    pub fn from_bf16_bits(data: Vec<u16>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape("BF16 shape mismatch".into()));
        }
        Self::from_buffer(Buffer::BF16(data), shape)
    }
    pub fn data_f16_bits(&self) -> Result<Vec<u16>> {
        self.half_bits(DType::F16)
    }
    pub fn data_bf16_bits(&self) -> Result<Vec<u16>> {
        self.half_bits(DType::BF16)
    }
    fn half_bits(&self, dtype: DType) -> Result<Vec<u16>> {
        let b = self.0.storage.data.borrow();
        let v = match (&*b, dtype) {
            (Buffer::F16(v), DType::F16) | (Buffer::BF16(v), DType::BF16) => v,
            _ => {
                return Err(Error::InvalidArgument(
                    "half bit accessor dtype mismatch".into(),
                ));
            }
        };
        Ok(self.collect_values(v, |x| x))
    }
    /// Replace only a freshly constructed operation's half storage after a pure
    /// move/select. Numeric conversion would quiet signalling NaN payloads.
    fn with_preserved_half_storage(self, bits: Option<Vec<u16>>) -> Self {
        if let Some(bits) = bits {
            debug_assert_eq!(bits.len(), self.numel());
            let storage = match self.dtype() {
                DType::F16 => Buffer::F16(bits),
                DType::BF16 => Buffer::BF16(bits),
                _ => unreachable!("raw half storage needs a half dtype"),
            };
            self.0.storage.data.replace(storage);
        }
        self
    }
    pub(crate) fn value_half_bits(&self, index: usize) -> Result<u16> {
        if index >= self.numel() {
            return Err(Error::InvalidArgument("element index out of bounds".into()));
        }
        let b = self.0.storage.data.borrow();
        match &*b {
            Buffer::F16(v) | Buffer::BF16(v) => Ok(v[self.physical_index(index)]),
            _ => Err(Error::InvalidArgument("tensor is not a half dtype".into())),
        }
    }
    pub fn from_slice(data: &[f64], shape: &[usize]) -> Result<Self> {
        Self::new(data.to_vec(), shape.to_vec())
    }
    pub fn parameter(data: Vec<f64>, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let t = Self::new(data, shape)?;
        t.set_requires_grad(true)?;
        Ok(t)
    }
    pub fn zeros(shape: &[usize]) -> Result<Self> {
        Self::new(vec![0.0; elements(shape)?], shape.to_vec())
    }
    pub fn ones(shape: &[usize]) -> Result<Self> {
        Self::new(vec![1.0; elements(shape)?], shape.to_vec())
    }
    pub fn scalar(value: f64) -> Self {
        Self::new(vec![value], vec![]).expect("scalar shape")
    }
    pub fn shape(&self) -> Vec<usize> {
        self.0.shape.clone()
    }
    /// Borrow this tensor's logical dimensions without allocating. Use
    /// [Self::shape] when the dimensions must outlive the tensor.
    pub fn shape_ref(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }
    pub fn data(&self) -> Vec<f64> {
        let data = self.0.storage.data.borrow();
        match &*data {
            Buffer::F16(v) => self.collect_values(v, |x| half::decode(x, false)),
            Buffer::BF16(v) => self.collect_values(v, |x| half::decode(x, true)),
            Buffer::F32(v) => self.collect_values(v, f64::from),
            Buffer::F64(v) => self.collect_values(v, |x| x),
            Buffer::I64(v) => self.collect_values(v, |x| x as f64),
            Buffer::Bool(v) => self.collect_values(v, f64::from),
        }
    }
    /// Borrow the logical values directly when the backing slice already has
    /// the kernel's element type and layout. Strided views keep logical order.
    pub(crate) fn with_f64_data<U>(&self, read: impl FnOnce(&[f64]) -> U) -> U {
        let storage = self.0.storage.data.borrow();
        if let Buffer::F64(values) = &*storage
            && let Some(range) = self.contiguous_range()
        {
            return read(&values[range]);
        }
        drop(storage);
        read(&self.data())
    }
    /// F32 weights can be widened while packing directly from their storage.
    pub(crate) fn with_contiguous_f32<U>(&self, read: impl FnOnce(&[f32]) -> U) -> Option<U> {
        let storage = self.0.storage.data.borrow();
        if let Buffer::F32(values) = &*storage
            && let Some(range) = self.contiguous_range()
        {
            Some(read(&values[range]))
        } else {
            None
        }
    }
    fn contiguous_range(&self) -> Option<std::ops::Range<usize>> {
        if !contiguous_layout(&self.0.shape, &self.0.strides) {
            return None;
        }
        let count = self.numel();
        let start = if count == 0 { 0 } else { self.0.offset };
        Some(start..start + count)
    }
    /// Read F32 elements in logical order, borrowing standard contiguous layouts.
    pub(crate) fn with_f32_data<U>(&self, read: impl FnOnce(&[f32]) -> U) -> U {
        let storage = self.0.storage.data.borrow();
        let Buffer::F32(values) = &*storage else {
            unreachable!("F32 kernel dispatch")
        };
        if let Some(range) = self.contiguous_range() {
            read(&values[range])
        } else {
            read(&self.collect_values(values, |x| x))
        }
    }
    /// Run a read-only CPU kernel in logical order, borrowing contiguous storage.
    /// The callback must not mutate this tensor or any alias.
    #[doc(hidden)]
    pub fn cpu_read<U>(
        &self,
        f32_kernel: impl FnOnce(&[f32]) -> U,
        f64_kernel: impl FnOnce(&[f64]) -> U,
    ) -> Result<U> {
        match self.dtype() {
            DType::F32 => Ok(self.with_f32_data(f32_kernel)),
            DType::F64 => Ok(self.with_f64_data(f64_kernel)),
            _ => Err(Error::InvalidArgument(
                "CPU kernel requires F32 or F64".into(),
            )),
        }
    }
    /// Run a CPU inference kernel on a private, detached copy in logical order.
    #[doc(hidden)]
    pub fn cpu_map_detached(
        &self,
        f32_kernel: impl FnOnce(&mut [f32]) -> Result<()>,
        f64_kernel: impl FnOnce(&mut [f64]) -> Result<()>,
    ) -> Result<Self> {
        let (cached, recycle) = Buffer::destination(self.dtype(), self.numel());
        macro_rules! run {
            ($kind:ident, $kernel:ident) => {{
                let mut values = {
                    let buffer = self.0.storage.data.borrow();
                    let Buffer::$kind(v) = &*buffer else {
                        unreachable!()
                    };
                    if let Some(range) = self.contiguous_range() {
                        let mut out = match cached {
                            Some(Buffer::$kind(out)) if out.capacity() == range.len() => out,
                            _ => Vec::new(),
                        };
                        out.clear();
                        out.extend_from_slice(&v[range]);
                        out
                    } else {
                        self.collect_values(v, |x| x)
                    }
                };
                $kernel(&mut values)?;
                Buffer::$kind(values)
            }};
        }
        let output = match self.dtype() {
            DType::F32 => run!(F32, f32_kernel),
            DType::F64 => run!(F64, f64_kernel),
            _ => {
                return Err(Error::InvalidArgument(
                    "CPU kernel requires F32 or F64".into(),
                ));
            }
        };
        Self::from_owned_buffer(output, self.shape(), recycle)
    }
    pub(crate) fn collect_gradient(values: impl ExactSizeIterator<Item = f64>) -> Vec<f64> {
        let count = values.len();
        let mut out = match Buffer::destination(DType::F64, count).0 {
            Some(Buffer::F64(v)) => v,
            _ => Vec::with_capacity(count),
        };
        out.clear();
        out.extend(values);
        out
    }

    // First-order backward supplies F64 gradients. Share the existing bounded
    // destination slot for their temporary F32 conversion, without retaining
    // a second large allocation per thread or exposing stale values.
    pub(crate) fn with_f32_seed<R>(seed: &[f64], run: impl FnOnce(&[f32]) -> R) -> R {
        let (mut data, recycle) = Buffer::empty_f32(seed.len());
        data.reserve_exact(seed.len());
        data.extend(seed.iter().map(|&v| v as f32));
        let result = run(&data);
        if recycle {
            Buffer::F32(data).recycle();
        }
        result
    }
    // The kernel writes every element of a detached output, including borders.
    pub(crate) fn cpu_f32_destination(
        shape: Vec<usize>,
        write: impl FnOnce(&mut [f32]),
    ) -> Result<Self> {
        let count = elements(&shape)?;
        let (cached, recycle) = Buffer::destination(DType::F32, count);
        let mut values = match cached {
            Some(Buffer::F32(v)) if v.len() == count => v,
            _ => vec![0.; count],
        };
        write(&mut values);
        Self::from_owned_buffer(Buffer::F32(values), shape, recycle)
    }
    /// Fill an empty, preallocated F32 vector for a detached CPU result.
    #[doc(hidden)]
    pub fn cpu_collect_f32(shape: Vec<usize>, fill: impl FnOnce(&mut Vec<f32>)) -> Result<Self> {
        let count = elements(&shape)?;
        let (mut values, recycle) = Buffer::empty_f32(count);
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::InvalidShape("F32 output too large".into()))?;
        fill(&mut values);
        if values.len() != count {
            return Err(Error::InvalidShape("F32 output length mismatch".into()));
        }
        Self::from_owned_buffer(Buffer::F32(values), shape, recycle)
    }
    /// Copy a borrowed F32 slice into an independent, contiguous CPU tensor.
    /// For an already owned vector, [Self::from_f32_values] avoids the copy.
    pub fn from_f32_slice(data: &[f32], shape: &[usize]) -> Result<Self> {
        if elements(shape)? != data.len() {
            return Err(Error::InvalidShape("F32 shape mismatch".into()));
        }
        let (mut values, recycle) = Buffer::empty_f32(data.len());
        values.extend_from_slice(data);
        Self::from_owned_buffer(Buffer::F32(values), shape.to_vec(), recycle)
    }

    /// Construct a contiguous F32 tensor without converting through F64.
    pub fn from_f32_values(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        if elements(&shape)? != data.len() {
            return Err(Error::InvalidShape("F32 shape mismatch".into()));
        }
        Self::from_buffer(Buffer::F32(data), shape)
    }
    fn collect_values<T: Copy, U>(&self, storage: &[T], convert: impl Fn(T) -> U) -> Vec<U> {
        collect_values(
            storage,
            &self.0.shape,
            &self.0.strides,
            self.0.offset,
            convert,
        )
    }
    pub fn numel(&self) -> usize {
        logical_len(&self.0.shape)
    }
    fn physical_index(&self, linear: usize) -> usize {
        physical_index(self.0.offset, &self.0.shape, &self.0.strides, linear)
    }
    pub(crate) fn storage_position(&self, linear: usize) -> usize {
        self.physical_index(linear)
    }
    pub fn dtype(&self) -> DType {
        self.0.storage.data.borrow().dtype()
    }
    pub fn value_f64(&self, index: usize) -> Result<f64> {
        if index >= self.numel() {
            return Err(Error::InvalidArgument("element index out of bounds".into()));
        }
        Ok(self
            .0
            .storage
            .data
            .borrow()
            .value(self.physical_index(index)))
    }
    pub fn value_i64(&self, index: usize) -> Result<i64> {
        if index >= self.numel() {
            return Err(Error::InvalidArgument("element index out of bounds".into()));
        }
        let b = self.0.storage.data.borrow();
        let Buffer::I64(v) = &*b else {
            return Err(Error::InvalidArgument("tensor is not I64".into()));
        };
        Ok(v[self.physical_index(index)])
    }
    pub fn strides(&self) -> Vec<usize> {
        self.0.strides.clone()
    }
    pub fn storage_offset(&self) -> usize {
        self.0.offset
    }
    pub fn storage_id(&self) -> usize {
        Rc::as_ptr(&self.0.storage) as usize
    }
    pub fn version(&self) -> u64 {
        self.0.storage.version.get()
    }
    /// Snapshot each storage referenced by a saved parent edge. Checking the
    /// edge now also catches mutations during the primal evaluation.
    pub(crate) fn saved_storage_versions(outputs: &[Self]) -> Result<Vec<(Self, u64)>> {
        let mut seen = HashSet::new();
        let mut storages = HashMap::new();
        let mut pending = outputs.to_vec();
        while let Some(node) = pending.pop() {
            if !seen.insert(node.id()) {
                continue;
            }
            node.check_output_version()?;
            if let Some(version) = node.0.saved_output_version {
                storages
                    .entry(node.storage_id())
                    .or_insert_with(|| (node.clone(), version));
            }
            for (parent, version) in &node.0.parents {
                if parent.version() != *version {
                    return Err(Error::Autograd(
                        "a saved tensor changed during linearization".into(),
                    ));
                }
                storages
                    .entry(parent.storage_id())
                    .or_insert_with(|| (parent.clone(), *version));
                if !parent.is_leaf() {
                    pending.push(parent.clone());
                }
            }
        }
        Ok(storages.into_values().collect())
    }
    /// Number of reachable tensor nodes, including constants saved as parents.
    pub fn graph_node_count(&self) -> usize {
        let mut seen = HashSet::new();
        let mut pending = vec![self.clone()];
        while let Some(t) = pending.pop() {
            if seen.insert(t.id()) {
                pending.extend(t.0.parents.iter().map(|(p, _)| p.clone()));
            }
        }
        seen.len()
    }
    pub fn is_contiguous(&self) -> bool {
        contiguous_layout(&self.0.shape, &self.0.strides)
    }
    pub fn data_i64(&self) -> Result<Vec<i64>> {
        let buffer = self.0.storage.data.borrow();
        let Buffer::I64(data) = &*buffer else {
            return Err(Error::InvalidArgument("tensor dtype is not I64".into()));
        };
        Ok(self.collect_values(data, |x| x))
    }
    pub fn data_bool(&self) -> Result<Vec<bool>> {
        let buffer = self.0.storage.data.borrow();
        let Buffer::Bool(data) = &*buffer else {
            return Err(Error::InvalidArgument("tensor dtype is not Bool".into()));
        };
        Ok(self.collect_values(data, |x| x))
    }
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let out = Self::new_with_dtype(self.data(), self.shape(), dtype)?;
        if self.requires_grad() && dtype.is_floating() {
            let original_dtype = self.dtype();
            let shape = self.shape();
            return Self::operation_with_dtype(
                out.data(),
                out.shape(),
                dtype,
                vec![self.clone()],
                move |g| {
                    Ok(vec![
                        Self::new_with_dtype(g.to_vec(), shape.clone(), original_dtype)?.data(),
                    ])
                },
            )
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.to_dtype(original_dtype)?])));
        }
        Ok(out)
    }
    /// Cast a leaf's shared storage, preserving parameter identity for optimizers.
    pub fn to_dtype_in_place(&self, dtype: DType) -> Result<()> {
        if dtype == self.dtype() {
            return Ok(());
        }
        if !dtype.is_floating() && Rc::strong_count(&self.0.storage) > 1 {
            return Err(Error::Autograd(
                "shared storage cannot be cast in place to a nonfloating dtype; use to_dtype"
                    .into(),
            ));
        }
        if !self.is_leaf() || self.requires_grad() && !dtype.is_floating() {
            return Err(Error::Autograd(
                "dtype migration requires a leaf and trainable tensors must remain floating".into(),
            ));
        }
        let values = {
            let b = self.0.storage.data.borrow();
            let n = match &*b {
                Buffer::F16(v) | Buffer::BF16(v) => v.len(),
                Buffer::F32(v) => v.len(),
                Buffer::F64(v) => v.len(),
                Buffer::I64(v) => v.len(),
                Buffer::Bool(v) => v.len(),
            };
            (0..n).map(|i| b.value(i)).collect()
        };
        let converted = Buffer::from_values(values, dtype)?;
        let bytes = converted.byte_len();
        self.0.storage.data.replace(converted);
        self.0.storage.profiler_memory.borrow_mut().resize(bytes);
        self.0
            .storage
            .version
            .set(self.0.storage.version.get().wrapping_add(1));
        Ok(())
    }
    pub fn assign_tensor(&self, source: &Self) -> Result<()> {
        if self.0.shape != source.0.shape || self.dtype() != source.dtype() {
            return Err(Error::InvalidShape(
                "assignment requires equal shape and dtype".into(),
            ));
        }
        if !self.is_leaf() {
            return Err(Error::Autograd("assignment requires a leaf".into()));
        }
        // Independent contiguous ranges can copy their native representation
        // directly. Shared storage takes the snapshot path below for overlapping views.
        if !Rc::ptr_eq(&self.0.storage, &source.0.storage)
            && let (Some(dst), Some(src)) = (self.contiguous_range(), source.contiguous_range())
        {
            let values = source.0.storage.data.borrow();
            let mut target = self.0.storage.data.borrow_mut();
            match (&mut *target, &*values) {
                (Buffer::F16(a), Buffer::F16(b)) | (Buffer::BF16(a), Buffer::BF16(b)) => {
                    a[dst].copy_from_slice(&b[src])
                }
                (Buffer::F32(a), Buffer::F32(b)) => a[dst].copy_from_slice(&b[src]),
                (Buffer::F64(a), Buffer::F64(b)) => a[dst].copy_from_slice(&b[src]),
                (Buffer::I64(a), Buffer::I64(b)) => a[dst].copy_from_slice(&b[src]),
                (Buffer::Bool(a), Buffer::Bool(b)) => a[dst].copy_from_slice(&b[src]),
                _ => unreachable!("validated dtype"),
            }
            self.0.storage.version.set(self.version().wrapping_add(1));
            return Ok(());
        }
        if self.dtype().is_floating() && !matches!(self.dtype(), DType::F16 | DType::BF16) {
            return self.assign(&source.data());
        }
        if self.numel() != 0
            && self
                .0
                .strides
                .iter()
                .zip(&self.0.shape)
                .any(|(&s, &d)| s == 0 && d > 1)
        {
            return Err(Error::InvalidArgument(
                "cannot write overlapping expanded view".into(),
            ));
        }
        let snapshot = match self.dtype() {
            DType::F16 => Buffer::F16(source.data_f16_bits()?),
            DType::BF16 => Buffer::BF16(source.data_bf16_bits()?),
            DType::I64 => Buffer::I64(source.data_i64()?),
            _ => Buffer::Bool(source.data_bool()?),
        };
        let mut target = self.0.storage.data.borrow_mut();
        for i in 0..self.numel() {
            let p = self.physical_index(i);
            match (&mut *target, &snapshot) {
                (Buffer::F16(a), Buffer::F16(b)) | (Buffer::BF16(a), Buffer::BF16(b)) => {
                    a[p] = b[i]
                }
                (Buffer::I64(a), Buffer::I64(b)) => a[p] = b[i],
                (Buffer::Bool(a), Buffer::Bool(b)) => a[p] = b[i],
                _ => unreachable!("validated dtype"),
            }
        }
        self.0
            .storage
            .version
            .set(self.0.storage.version.get().wrapping_add(1));
        Ok(())
    }
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }
    /// A cache key that survives allocator address reuse without keeping the tensor alive.
    pub(crate) fn cache_identity(&self) -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = self.0.cache_identity.get();
        if id != 0 {
            return id;
        }
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        self.0.cache_identity.set(id);
        id
    }
    pub fn is_leaf(&self) -> bool {
        self.0.backward.is_none()
    }
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad.get()
    }
    pub fn set_requires_grad(&self, value: bool) -> Result<()> {
        if value && !self.dtype().is_floating() {
            return Err(Error::Autograd(
                "only floating tensors can require gradients".into(),
            ));
        }
        if !self.is_leaf() {
            return Err(Error::Autograd(
                "only leaves can change gradient tracking; use detach".into(),
            ));
        }
        if self.0.requires_grad.replace(value) != value {
            self.0
                .storage
                .version
                .set(self.0.storage.version.get().wrapping_add(1));
        }
        Ok(())
    }
    pub fn grad(&self) -> Option<Vec<f64>> {
        self.0.grad.borrow().clone()
    }
    pub(crate) fn grad_slice(&self) -> Option<std::cell::Ref<'_, [f64]>> {
        std::cell::Ref::filter_map(self.0.grad.borrow(), |g| g.as_deref()).ok()
    }
    pub(crate) fn grad_slice_mut(&self) -> Option<std::cell::RefMut<'_, [f64]>> {
        std::cell::RefMut::filter_map(self.0.grad.borrow_mut(), |g| g.as_deref_mut()).ok()
    }
    /// Test logical values without materializing a dense copy of a contiguous tensor.
    pub(crate) fn all_finite(&self) -> bool {
        let count = self.numel();
        let storage = self.0.storage.data.borrow();
        if count == 0 || matches!(*storage, Buffer::I64(_) | Buffer::Bool(_)) {
            return true;
        }
        if self.is_contiguous() {
            let start = self.0.offset;
            let span = start..start + count;
            return match &*storage {
                Buffer::F32(v) => v[span].iter().all(|x| x.is_finite()),
                Buffer::F64(v) => v[span].iter().all(|x| x.is_finite()),
                Buffer::F16(v) => v[span].iter().all(|&x| x & 0x7c00 != 0x7c00),
                Buffer::BF16(v) => v[span].iter().all(|&x| x & 0x7f80 != 0x7f80),
                _ => unreachable!(),
            };
        }
        (0..count).all(|i| storage.value(self.physical_index(i)).is_finite())
    }
    /// Set an externally computed gradient, for gradient transforms and research.
    pub fn set_grad(&self, gradient: Vec<f64>) -> Result<()> {
        if !self.requires_grad() {
            return Err(Error::Autograd("tensor does not require gradients".into()));
        }
        if gradient.len() != self.numel() {
            return Err(Error::InvalidShape("gradient length mismatch".into()));
        }
        self.0.grad.replace(Some(gradient));
        Ok(())
    }
    pub fn zero_grad(&self) {
        if let Some(gradient) = self.0.grad.replace(None) {
            JoinGradients::release(gradient);
        }
    }
    pub fn detach(&self) -> Self {
        self.detached_on(self.0.storage.clone(), false)
    }
    /// A fresh port is a new leaf. Set its initial tracking flag before it
    /// escapes, without invalidating graphs that reference the same storage.
    pub(crate) fn input_leaf(&self) -> Self {
        // The port has its own autograd identity, but the same storage,
        // layout and version. Reuse packing across repeated module VJPs.
        let leaf = self.detached_on(self.0.storage.clone(), self.dtype().is_floating());
        leaf.0.cache_identity.set(self.cache_identity());
        leaf
    }
    /// Project aliased checkpoint targets onto one independent, bit-exact storage.
    pub(crate) fn preview_storage_views(views: &[&Self]) -> Vec<Self> {
        let data = views[0].0.storage.data.borrow().clone();
        let memory = crate::profiler::track_storage(data.byte_len());
        let storage = Rc::new(Storage {
            data: RefCell::new(data),
            version: Cell::new(0),
            profiler_memory: RefCell::new(memory),
            recycle: false,
        });
        views
            .iter()
            .map(|v| v.detached_on(storage.clone(), false))
            .collect()
    }
    fn detached_on(&self, storage: Rc<Storage>, requires_grad: bool) -> Self {
        Self(Rc::new(Node {
            cache_identity: Cell::new(0),
            storage,
            shape: self.shape(),
            strides: self.strides(),
            offset: self.0.offset,
            grad: RefCell::new(None),
            requires_grad: Cell::new(requires_grad),
            parents: vec![],
            saved_output_version: None,
            backward: None,
            graph_backward: None,
            optional_backward: None,
            tensor_vjp: None,
            optional_graph_backward: None,
            retain_gradient: Cell::new(false),
            post_hooks: RefCell::new(Vec::new()),
        }))
    }
    pub fn copy(&self) -> Self {
        let data = self.0.storage.data.borrow();
        let copy = match &*data {
            Buffer::F64(v) => Buffer::F64(self.collect_values(v, |x| x)),
            Buffer::F32(v) => Buffer::F32(self.collect_values(v, |x| x)),
            Buffer::F16(v) => Buffer::F16(self.collect_values(v, |x| x)),
            Buffer::BF16(v) => Buffer::BF16(self.collect_values(v, |x| x)),
            Buffer::I64(v) => Buffer::I64(self.collect_values(v, |x| x)),
            Buffer::Bool(v) => Buffer::Bool(self.collect_values(v, |x| x)),
        };
        let result = Self::from_buffer(copy, self.shape()).expect("existing shape");
        if self.requires_grad() && is_grad_enabled() {
            result
                .with_backward(vec![self.clone()], |g| Ok(vec![g.to_vec()]))
                .with_graph_backward(|g| Ok(vec![g.clone()]))
        } else {
            result
        }
    }
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            self.clone()
        } else {
            self.copy()
        }
    }
    pub fn retain_grad(&self) {
        self.0.retain_gradient.set(true);
    }
    /// Run after successful backward accumulation into this trainable leaf.
    /// All graph gradients are committed and borrows released before callbacks.
    /// Functional derivatives and external set_grad do not fire this hook.
    pub fn register_post_accumulate_grad_hook(
        &self,
        hook: impl Fn() + 'static,
    ) -> Result<GradHookHandle> {
        if !self.is_leaf() || !self.requires_grad() {
            return Err(Error::Autograd(
                "post-accumulation hooks require trainable leaves".into(),
            ));
        }
        let mut hooks = self.0.post_hooks.borrow_mut();
        let index = hooks.len();
        hooks.push(Some(Rc::new(hook)));
        Ok(GradHookHandle {
            node: Rc::downgrade(&self.0),
            index,
        })
    }
    pub(crate) fn with_graph_backward(
        mut self,
        backward: impl Fn(&Tensor) -> Result<Vec<Tensor>> + 'static,
    ) -> Self {
        if self.requires_grad() {
            Rc::get_mut(&mut self.0)
                .expect("fresh operation node")
                .graph_backward = Some(Rc::new(backward));
        }
        self
    }
    pub fn item(&self) -> Result<f64> {
        if self.numel() != 1 {
            return Err(Error::InvalidShape("item requires one element".into()));
        }
        Ok(self.0.storage.data.borrow().value(self.0.offset))
    }
    pub(crate) fn validate_assignment(&self, count: usize) -> Result<()> {
        if !self.is_leaf() {
            return Err(Error::Autograd("only leaf tensors can be assigned".into()));
        }
        if count != self.numel() {
            return Err(Error::InvalidShape("assignment length mismatch".into()));
        }
        if count != 0
            && self
                .0
                .strides
                .iter()
                .zip(&self.0.shape)
                .any(|(&s, &d)| s == 0 && d > 1)
        {
            return Err(Error::InvalidArgument(
                "cannot write overlapping expanded view".into(),
            ));
        }
        Ok(())
    }
    /// Replace a leaf's values. Graphs built before replacement become stale.
    pub fn assign(&self, values: &[f64]) -> Result<()> {
        self.validate_assignment(values.len())?;
        let mut target = self.0.storage.data.borrow_mut();
        // Validate every fallible conversion before touching the shared storage.
        if matches!(*target, Buffer::I64(_))
            && values
                .iter()
                .any(|&x| !x.is_finite() || x < i64::MIN as f64 || x >= -(i64::MIN as f64))
        {
            return Err(Error::InvalidArgument("integer conversion needs finite representable values; use from_i64 for exact integers".into()));
        }
        if !values.is_empty() {
            let contiguous = self.is_contiguous();
            let start = self.0.offset;
            macro_rules! write_values {
                ($dst:expr, $convert:expr) => {{
                    if contiguous {
                        for (to, &from) in $dst[start..start + values.len()].iter_mut().zip(values)
                        {
                            *to = ($convert)(from);
                        }
                    } else {
                        for (i, &v) in values.iter().enumerate() {
                            $dst[self.physical_index(i)] = ($convert)(v);
                        }
                    }
                }};
            }
            match &mut *target {
                Buffer::F64(dst) if contiguous => {
                    dst[start..start + values.len()].copy_from_slice(values)
                }
                Buffer::F64(dst) => write_values!(dst, |v| v),
                Buffer::F32(dst) => write_values!(dst, |v| v as f32),
                Buffer::F16(dst) => write_values!(dst, |v| half::encode(v, false)),
                Buffer::BF16(dst) => write_values!(dst, |v| half::encode(v, true)),
                Buffer::I64(dst) => write_values!(dst, |v| v as i64),
                Buffer::Bool(dst) => write_values!(dst, |v| v != 0.0),
            }
        }
        self.0
            .storage
            .version
            .set(self.0.storage.version.get().wrapping_add(1));
        Ok(())
    }

    /// Build a custom differentiable kernel. Return one dense gradient per parent.
    /// Parent versions and gradient lengths are checked by the engine.
    pub fn operation(
        data: Vec<f64>,
        shape: Vec<usize>,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>> + 'static,
    ) -> Result<Self> {
        let dtype = parents
            .iter()
            .map(Self::dtype)
            .reduce(DType::promote)
            .unwrap_or(DType::F64);
        Self::operation_with_dtype(data, shape, dtype, parents, backward)
    }
    /// Register numerical and differentiable VJPs for an extensible custom kernel.
    pub fn operation_with_graph(
        data: Vec<f64>,
        shape: Vec<usize>,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>> + 'static,
        graph_backward: impl Fn(&Tensor) -> Result<Vec<Tensor>> + 'static,
    ) -> Result<Self> {
        Self::operation(data, shape, parents, backward)
            .map(|out| out.with_graph_backward(graph_backward))
    }
    /// Attach numerical and differentiable VJPs directly to a native F32 result.
    pub fn operation_f32_with_graph(
        data: Vec<f32>,
        shape: Vec<usize>,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>> + 'static,
        graph_backward: impl Fn(&Tensor) -> Result<Vec<Tensor>> + 'static,
    ) -> Result<Self> {
        Ok(Self::from_f32_values(data, shape)?
            .with_backward(parents, backward)
            .with_graph_backward(graph_backward))
    }
    pub fn operation_with_dtype(
        data: Vec<f64>,
        shape: Vec<usize>,
        dtype: DType,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>> + 'static,
    ) -> Result<Self> {
        let out = Self::new_with_dtype(data, shape, dtype)?;
        Ok(out.with_backward(parents, backward))
    }
    fn with_backward(
        mut self,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>> + 'static,
    ) -> Self {
        if TRACK_GRAD.get() && parents.iter().any(Self::requires_grad) {
            let node = Rc::get_mut(&mut self.0).expect("new unshared tensor");
            node.requires_grad.set(true);
            node.parents = parents
                .into_iter()
                .map(|p| {
                    let v = p.0.storage.version.get();
                    (p, v)
                })
                .collect();
            node.backward = Some(Rc::new(backward));
        }
        self
    }

    /// A typed custom kernel whose VJPs can omit unused parents. `None` preserves
    /// the distinction between an unused parameter and a parameter with zero gradient.
    pub fn operation_with_optional_vjp(
        data: Vec<f64>,
        shape: Vec<usize>,
        dtype: DType,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Option<Vec<f64>>>> + 'static,
        graph_backward: impl Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + 'static,
    ) -> Result<Self> {
        Ok(Self::new_with_dtype(data, shape, dtype)?.with_optional_vjp(
            parents,
            backward,
            graph_backward,
        ))
    }
    pub(crate) fn with_optional_vjp(
        self,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64]) -> Result<Vec<Option<Vec<f64>>>> + 'static,
        graph_backward: impl Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + 'static,
    ) -> Self {
        self.register_optional_vjp(
            parents,
            OptionalBackward::Borrowed(Rc::new(backward)),
            graph_backward,
        )
    }

    /// Let a worker-backed VJP share a consumed intermediate without
    /// copying it. Root seeds and retained gradients remain borrowed.
    pub(crate) fn with_shared_vjp(
        self,
        parents: Vec<Tensor>,
        backward: impl Fn(&[f64], Option<&Arc<Vec<f64>>>) -> Contributions + 'static,
        graph_backward: impl Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + 'static,
    ) -> Self {
        self.register_optional_vjp(
            parents,
            OptionalBackward::Shared(Rc::new(backward)),
            graph_backward,
        )
    }

    fn register_optional_vjp(
        self,
        parents: Vec<Tensor>,
        backward: OptionalBackward,
        graph_backward: impl Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + 'static,
    ) -> Self {
        let mut out = self.with_backward(parents, |_| {
            Err(Error::Autograd("optional VJP dispatch required".into()))
        });
        if out.requires_grad() {
            let node = Rc::get_mut(&mut out.0).expect("new unshared tensor");
            node.optional_backward = Some(backward);
            node.optional_graph_backward = Some(Rc::new(graph_backward));
        }
        out
    }

    /// Register a first-order kernel that can consume a typed tensor seed.
    /// A transient wide cotangent continues through the slice-based rule.
    pub(crate) fn with_tensor_vjp(
        mut self,
        rule: impl Fn(&[(Tensor, u64)], &Tensor) -> Result<Vec<Option<Tensor>>> + 'static,
    ) -> Self {
        Rc::get_mut(&mut self.0)
            .expect("new unshared tensor")
            .tensor_vjp = Some(Rc::new(rule));
        self
    }

    /// Backpropagate a scalar output; leaf gradients accumulate across calls.
    pub fn backward(&self) -> Result<()> {
        if self.numel() != 1 {
            return Err(Error::Autograd(
                "backward requires a scalar; use backward_with_grad for vector outputs".into(),
            ));
        }
        self.backward_with_grad(&[1.0])
    }
    pub fn backward_with_grad(&self, seed: &[f64]) -> Result<()> {
        if crate::amp::is_autocast_enabled() {
            return crate::amp::disabled(|| self.backward_with_grad(seed));
        }
        let _profile = crate::profiler::record_operation("autograd::backward", &[self]);
        if !self.requires_grad() {
            return Err(Error::Autograd("tensor does not require gradients".into()));
        }
        if seed.len() != self.numel() {
            return Err(Error::InvalidShape("backward seed length mismatch".into()));
        }
        let initial = self.0.parents.len() + 1;
        let mut slots = HashMap::with_capacity(initial);
        let mut stack = Vec::with_capacity(initial);
        let mut topo = Vec::with_capacity(initial);
        stack.push((self, None));
        while let Some((t, expanded)) = stack.pop() {
            if let Some(slot) = expanded {
                topo.push((t, slot));
                continue;
            }
            let slot = slots.len();
            let std::collections::hash_map::Entry::Vacant(entry) = slots.entry(t.id()) else {
                continue;
            };
            entry.insert(slot);
            t.check_output_version()?;
            for (p, v) in &t.0.parents {
                if p.0.storage.version.get() != *v {
                    return Err(Error::Autograd(
                        "a tensor was modified after forward; recompute the forward pass".into(),
                    ));
                }
            }
            stack.push((t, Some(slot)));
            for (p, _) in t.0.parents.iter().rev() {
                if p.requires_grad() {
                    stack.push((p, None));
                }
            }
        }
        // Borrow the seed and keep only pending or retained gradients until all VJPs succeed.
        let mut grads: Vec<Option<Vec<f64>>> = vec![None; topo.len()];
        for &(t, slot) in topo.iter().rev() {
            if let Some(back) = &t.0.backward {
                let g = if slot == 0 {
                    seed
                } else if let Some(g) = grads[slot].as_deref() {
                    g
                } else {
                    continue;
                };
                let contributions = if let Some(OptionalBackward::Shared(rule)) =
                    &t.0.optional_backward
                    && slot != 0
                    && !t.0.retain_gradient.get()
                    && g.len() >= 16_384
                {
                    let shared = Arc::new(grads[slot].take().expect("intermediate gradient"));
                    let result = rule(&shared, Some(&shared))?;
                    if let Some(used) = Arc::into_inner(shared) {
                        Buffer::F64(used).recycle();
                    }
                    result
                } else if let Some(rule) = &t.0.optional_backward {
                    rule.apply(g)?
                } else {
                    back(g)?.into_iter().map(Some).collect()
                };
                if !t.0.retain_gradient.get()
                    && let Some(used) = grads[slot].take()
                {
                    Buffer::F64(used).recycle();
                }
                if contributions.len() != t.0.parents.len() {
                    return Err(Error::Autograd(
                        "custom kernel returned wrong gradient count".into(),
                    ));
                }
                for ((p, _), pg) in t.0.parents.iter().zip(contributions) {
                    let Some(pg) = pg else { continue };
                    if pg.len() != p.numel() {
                        return Err(Error::Autograd(
                            "custom kernel returned wrong gradient shape".into(),
                        ));
                    }
                    if p.requires_grad() {
                        let &index = slots.get(&p.id()).ok_or_else(|| {
                            Error::Autograd("gradient tracking changed during backward".into())
                        })?;
                        if let Some(acc) = &mut grads[index] {
                            for (a, b) in acc.iter_mut().zip(pg) {
                                *a += b;
                            }
                        } else {
                            grads[index] = Some(first_gradient(pg));
                        }
                    }
                }
            }
        }
        let mut hooks = Vec::<PostHook>::new();
        if self.is_leaf() || self.0.retain_gradient.get() {
            grads[0] = Some(seed.to_vec());
        }
        for (t, slot) in topo {
            if let Some(g) = grads[slot].take() {
                let mut target = t.0.grad.borrow_mut();
                if t.is_leaf() {
                    if let Some(acc) = target.as_mut() {
                        for (a, b) in acc.iter_mut().zip(g) {
                            *a += b;
                        }
                    } else {
                        // Parent contributions have already accumulated from
                        // +0. A seed on a leaf is the only direct insertion.
                        *target = Some(if slot == 0 { first_gradient(g) } else { g });
                    }
                    hooks.extend(t.0.post_hooks.borrow().iter().flatten().cloned());
                } else if t.0.retain_gradient.get() {
                    *target = Some(g);
                }
            }
        }
        for hook in hooks {
            hook();
        }
        Ok(())
    }

    fn binary(&self, other: &Self, kind: u8) -> Result<Self> {
        let name = match kind {
            0 => "tensor::add",
            1 => "tensor::sub",
            2 => "tensor::mul",
            _ => "tensor::div",
        };
        let _profile = crate::profiler::record_operation(name, &[self, other]);
        let ga_input = self.clone();
        let gb_input = other.clone();
        let shape = broadcast_shape(&self.0.shape, &other.0.shape)?;
        let count = elements(&shape)?;
        let am = BinaryIndices::new(&shape, &self.0.shape, count);
        let bm = BinaryIndices::new(&shape, &other.0.shape, count);
        let dtype = self.dtype().promote(other.dtype());
        if dtype == DType::I64 && kind != 3 {
            let a = if self.dtype() == DType::I64 {
                self.data_i64()?
            } else {
                self.data_bool()?.into_iter().map(i64::from).collect()
            };
            let b = if other.dtype() == DType::I64 {
                other.data_i64()?
            } else {
                other.data_bool()?.into_iter().map(i64::from).collect()
            };
            return Self::from_i64(
                (0..count)
                    .map(|p| match kind {
                        0 => a[am.at(p)].wrapping_add(b[bm.at(p)]),
                        1 => a[am.at(p)].wrapping_sub(b[bm.at(p)]),
                        _ => a[am.at(p)].wrapping_mul(b[bm.at(p)]),
                    })
                    .collect(),
                shape,
            );
        }
        if dtype == DType::Bool && kind == 1 {
            return Err(Error::InvalidArgument(
                "boolean subtraction is unsupported".into(),
            ));
        }
        let result = if count >= 32
            && self.dtype() == other.dtype()
            && matches!(dtype, DType::F32 | DType::F64)
            && matches!(am, BinaryIndices::Linear)
            && matches!(
                bm,
                BinaryIndices::Linear
                    | BinaryIndices::Tile(_)
                    | BinaryIndices::Scalar
                    | BinaryIndices::RepeatRows { width: 1, .. }
            ) {
            let repeat = match bm {
                BinaryIndices::RepeatRows { span, .. } => Some(span),
                _ => None,
            };
            self.dense_binary(other, shape, kind, repeat)
        } else {
            let a = self.data();
            let b = other.data();
            let apply = |x, y| match kind {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                _ => x / y,
            };
            let data = if matches!((&am, &bm), (BinaryIndices::Linear, BinaryIndices::Linear)) {
                a.iter()
                    .zip(&b)
                    .take(count)
                    .map(|(&x, &y)| apply(x, y))
                    .collect()
            } else {
                (0..count)
                    .map(|p| apply(a[am.at(p)], b[bm.at(p)]))
                    .collect()
            };
            let output_dtype = if kind == 3 && !dtype.is_floating() {
                DType::F64
            } else {
                dtype
            };
            Self::operation_with_dtype(
                data,
                shape,
                output_dtype,
                vec![self.clone(), other.clone()],
                move |g| {
                    let mut ga = vec![0.0; a.len()];
                    let mut gb = vec![0.0; b.len()];
                    for (p, &v) in g.iter().enumerate() {
                        let (i, j) = (am.at(p), bm.at(p));
                        let (da, db) = match kind {
                            0 => (1.0, 1.0),
                            1 => (1.0, -1.0),
                            2 => (b[j], a[i]),
                            _ => (1.0 / b[j], -a[i] / (b[j] * b[j])),
                        };
                        ga[i] += v * da;
                        gb[j] += v * db;
                    }
                    Ok(vec![ga, gb])
                },
            )
        };
        result.map(|out| {
            out.with_graph_backward(move |g| {
                let (da, db) = match kind {
                    0 => (g.clone(), g.clone()),
                    1 => (g.clone(), g.neg()?),
                    2 => (g.mul(&gb_input)?, g.mul(&ga_input)?),
                    _ => (
                        g.div(&gb_input)?,
                        g.mul(&ga_input)?.div(&gb_input.square()?)?.neg()?,
                    ),
                };
                Ok(vec![
                    da.unbroadcast(&ga_input.shape())?,
                    db.unbroadcast(&gb_input.shape())?,
                ])
            })
        })
    }
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.binary(other, 0)
    }
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary(other, 1)
    }
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.binary(other, 2)
    }
    pub fn div(&self, other: &Self) -> Result<Self> {
        self.binary(other, 3)
    }
    // Evaluate in F64 as before, writing the rounded result straight to the
    // output buffer. collect_values handles offsets, broadcasts and strides.
    fn unary_values(&self, f: impl Fn(f64) -> f64) -> Result<Self> {
        let storage = self.0.storage.data.borrow();
        let out = match &*storage {
            Buffer::F64(v) => Buffer::F64(self.collect_values(v, f)),
            Buffer::F32(v) => Buffer::F32(self.collect_values(v, |x| f(f64::from(x)) as f32)),
            Buffer::F16(v) | Buffer::BF16(v) => {
                let bf = matches!(*storage, Buffer::BF16(_));
                let values = self.collect_values(v, |x| half::encode(f(half::decode(x, bf)), bf));
                if bf {
                    Buffer::BF16(values)
                } else {
                    Buffer::F16(values)
                }
            }
            Buffer::I64(v) => Buffer::F64(self.collect_values(v, |x| f(x as f64))),
            Buffer::Bool(v) => Buffer::F64(self.collect_values(v, |x| f(f64::from(x)))),
        };
        Self::from_buffer(out, self.shape())
    }

    fn unary(
        &self,
        name: &'static str,
        f: impl Fn(f64) -> f64,
        df: impl Fn(f64, f64) -> f64 + 'static,
    ) -> Result<Self> {
        let _profile = crate::profiler::record_operation(name, &[self]);
        if !TRACK_GRAD.get() || !self.requires_grad() {
            return self.unary_values(f);
        }
        let x = self.data();
        let y: Vec<f64> = x.iter().copied().map(f).collect();
        let dtype = if self.dtype().is_floating() {
            self.dtype()
        } else {
            DType::F64
        };
        let saved = y.clone();
        Self::operation_with_dtype(y, self.shape(), dtype, vec![self.clone()], move |g| {
            Ok(vec![
                x.iter()
                    .zip(&saved)
                    .zip(g)
                    .map(|((&x, &y), &g)| g * df(x, y))
                    .collect(),
            ])
        })
    }
    fn affine_unary(&self, name: &'static str, f: impl Fn(f64) -> f64, slope: f64) -> Result<Self> {
        let _profile = crate::profiler::record_operation(name, &[self]);
        let out = self.unary_values(f)?;
        if !TRACK_GRAD.get() || !self.requires_grad() {
            return Ok(out);
        }
        // A constant derivative needs neither the input nor a copy of the
        // activation for the numeric VJP. Keep the parent for version checks.
        Ok(out.with_backward(vec![self.clone()], move |g| {
            Ok(vec![g.iter().map(|&v| v * slope).collect()])
        }))
    }
    pub fn scale(&self, c: f64) -> Result<Self> {
        self.affine_unary("tensor::scale", |x| x * c, c)
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.scale(c)?])))
    }
    pub fn add_scalar(&self, c: f64) -> Result<Self> {
        self.affine_unary("tensor::add_scalar", |x| x + c, 1.)
            .map(|out| out.with_graph_backward(|g| Ok(vec![g.clone()])))
    }
    pub fn neg(&self) -> Result<Self> {
        self.scale(-1.0)
    }
    pub fn powf(&self, p: f64) -> Result<Self> {
        let x = self.clone();
        self.unary(
            "tensor::powf",
            |x| x.powf(p),
            move |x, _| if p == 0.0 { 0.0 } else { p * x.powf(p - 1.0) },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![if p == 0.0 {
                    g.scale(0.0)?
                } else {
                    g.mul(&x.powf(p - 1.0)?)?.scale(p)?
                }])
            })
        })
    }
    pub fn exp(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::exp", f64::exp, |_, y| y)
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&x.exp()?)?])))
    }
    pub fn log(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::log", f64::ln, |x, _| 1.0 / x)
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.div(&x)?])))
    }
    pub fn sqrt(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::sqrt", f64::sqrt, |_, y| 0.5 / y)
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.div(&x.sqrt()?)?.scale(0.5)?])))
    }
    pub fn tanh(&self) -> Result<Self> {
        let x = self.clone();
        self.gate::<false>().map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![g.mul(&x.tanh()?.square()?.neg()?.add_scalar(1.0)?)?])
            })
        })
    }
    pub fn sigmoid(&self) -> Result<Self> {
        let x = self.clone();
        self.gate::<true>().map(|out| {
            out.with_graph_backward(move |g| {
                let y = x.sigmoid()?;
                Ok(vec![g.mul(&y)?.mul(&y.neg()?.add_scalar(1.0)?)?])
            })
        })
    }
    pub fn abs(&self) -> Result<Self> {
        if self.dtype() == DType::I64 {
            return Self::from_i64(
                self.data_i64()?
                    .into_iter()
                    .map(i64::wrapping_abs)
                    .collect(),
                self.shape(),
            );
        }
        if self.dtype() == DType::Bool {
            return Err(Error::InvalidArgument(
                "abs requires a numeric dtype".into(),
            ));
        }
        let sign = Self::new_with_dtype(
            self.data()
                .iter()
                .map(|&x| {
                    if x > 0. {
                        1.
                    } else if x < 0. {
                        -1.
                    } else {
                        0.
                    }
                })
                .collect(),
            self.shape(),
            self.dtype(),
        )?;
        self.unary("tensor::abs", f64::abs, |x, _| {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        })
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&sign)?])))
    }
    /// GELU with the standard tanh approximation.
    pub fn gelu_tanh(&self) -> Result<Self> {
        const C: f64 = 0.7978845608028654;
        let x = self.clone();
        self.gelu_values::<true>().map(|out| {
            out.with_graph_backward(move |g| {
                let t = x.add(&x.powf(3.0)?.scale(0.044715)?)?.scale(C)?.tanh()?;
                let derivative = t.add_scalar(1.0)?.scale(0.5)?.add(
                    &x.mul(&t.square()?.neg()?.add_scalar(1.0)?)?
                        .mul(&x.square()?.scale(3.0 * 0.044715)?.add_scalar(1.0)?)?
                        .scale(0.5 * C)?,
                )?;
                Ok(vec![g.mul(&derivative)?])
            })
        })
    }
    pub fn silu(&self) -> Result<Self> {
        self.mul(&self.sigmoid()?)
    }
    /// GELU using the standard normal cumulative distribution function.
    pub fn gelu(&self) -> Result<Self> {
        let x = self.clone();
        self.gelu_values::<false>().map(|out| {
            out.with_graph_backward(move |g| {
                let derivative = x
                    .scale(1.0 / std::f64::consts::SQRT_2)?
                    .erf()?
                    .add_scalar(1.0)?
                    .scale(0.5)?
                    .add(
                        &x.mul(&x.square()?.scale(-0.5)?.exp()?)?
                            .scale(1.0 / std::f64::consts::TAU.sqrt())?,
                    )?;
                Ok(vec![g.mul(&derivative)?])
            })
        })
    }

    fn reshape_layout(&self, shape: &[usize]) -> Option<Vec<usize>> {
        if shape == self.0.shape {
            return Some(self.strides());
        }
        if self.is_contiguous() {
            return Some(strides(shape));
        }
        // Each contiguous run in the source must occupy whole output axes.
        let old = &self.0.shape;
        let stride = &self.0.strides;
        let mut layout = vec![0; shape.len()];
        let mut next = shape.len();
        let mut base = *stride.last()?;
        let mut run = 1;
        for dim in (0..old.len()).rev() {
            run *= old[dim];
            if dim != 0 && (old[dim - 1] == 1 || base.checked_mul(run) == Some(stride[dim - 1])) {
                continue;
            }
            let mut matched = 1usize;
            while next > 0 && (matched < run || shape[next - 1] == 1) {
                next -= 1;
                layout[next] = matched.checked_mul(base)?;
                matched *= shape[next];
            }
            if matched != run {
                return None;
            }
            if dim != 0 {
                base = stride[dim - 1];
                run = 1;
            }
        }
        (next == 0).then_some(layout)
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        if elements(shape)? != self.numel() {
            return Err(Error::InvalidShape("reshape changes element count".into()));
        }
        if let Some(layout) = self.reshape_layout(shape) {
            self.reshape_alias(shape, layout)
        } else {
            self.copy().view(shape)
        }
    }
    pub fn view(&self, shape: &[usize]) -> Result<Self> {
        if elements(shape)? != self.numel() {
            return Err(Error::InvalidShape("view changes element count".into()));
        }
        let layout = self.reshape_layout(shape).ok_or_else(|| {
            Error::InvalidShape(
                "view crosses incompatible strides; use reshape or contiguous".into(),
            )
        })?;
        self.reshape_alias(shape, layout)
    }
    fn reshape_alias(&self, shape: &[usize], layout: Vec<usize>) -> Result<Self> {
        let old = self.shape();
        self.alias_operation(shape.to_vec(), layout, self.0.offset, |g| {
            Ok(vec![g.to_vec()])
        })
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.reshape(&old)?])))
    }
    fn alias_operation(
        &self,
        shape: Vec<usize>,
        layout: Vec<usize>,
        offset: usize,
        backward: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>> + 'static,
    ) -> Result<Self> {
        if shape.len() > 32 {
            return Err(Error::InvalidShape("rank must be <= 32".into()));
        }
        let tracking = TRACK_GRAD.get() && self.requires_grad();
        Ok(Self(Rc::new(Node {
            cache_identity: Cell::new(0),
            storage: self.0.storage.clone(),
            shape,
            strides: layout,
            offset,
            grad: RefCell::new(None),
            requires_grad: Cell::new(tracking),
            saved_output_version: None,
            parents: if tracking {
                vec![(self.clone(), self.0.storage.version.get())]
            } else {
                vec![]
            },
            backward: if tracking {
                Some(Rc::new(backward))
            } else {
                None
            },
            graph_backward: None,
            optional_backward: None,
            tensor_vjp: None,
            optional_graph_backward: None,
            retain_gradient: Cell::new(false),
            post_hooks: RefCell::new(Vec::new()),
        })))
    }
    pub fn flatten(&self) -> Result<Self> {
        self.reshape(&[self.numel()])
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        if axes.len() != self.ndim() {
            return Err(Error::InvalidShape(
                "axes must be a permutation of all dimensions".into(),
            ));
        }
        let mut inverse = vec![usize::MAX; axes.len()];
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= inverse.len() || inverse[axis] != usize::MAX {
                return Err(Error::InvalidShape(
                    "axes must be a permutation of all dimensions".into(),
                ));
            }
            inverse[axis] = i;
        }
        let shape: Vec<_> = axes.iter().map(|&i| self.0.shape[i]).collect();
        // Keep the permutation as rank-sized metadata, including during training.
        // The first-order VJP can gather in the inverse order on demand.
        let grad_shape = self.shape();
        let packed = strides(&shape);
        let grad_layout: Vec<_> = inverse.iter().map(|&axis| packed[axis]).collect();
        self.alias_operation(
            shape,
            axes.iter().map(|&i| self.0.strides[i]).collect(),
            self.0.offset,
            move |g| Ok(vec![collect_values(g, &grad_shape, &grad_layout, 0, |x| x)]),
        )
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.permute(&inverse)?])))
    }
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        if a >= self.ndim() || b >= self.ndim() {
            return Err(Error::InvalidShape("transpose axis out of range".into()));
        }
        let mut axes: Vec<_> = (0..self.ndim()).collect();
        axes.swap(a, b);
        self.permute(&axes)
    }
    pub fn sum(&self) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::sum", &[self]);
        if !self.dtype().is_floating() {
            let values = if self.dtype() == DType::I64 {
                self.data_i64()?
            } else {
                self.data_bool()?.into_iter().map(i64::from).collect()
            };
            return Self::from_i64(
                vec![values.iter().fold(0i64, |a, &b| a.wrapping_add(b))],
                vec![],
            );
        }
        let n = self.numel();
        let shape = self.shape();
        let value = if self.dtype() == DType::F32 {
            self.with_f32_data(|data| data.iter().copied().map(f64::from).sum())
        } else {
            self.with_f64_data(|data| data.iter().sum())
        };
        Self::operation(vec![value], vec![], vec![self.clone()], move |g| {
            Ok(vec![vec![g[0]; n]])
        })
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.expand(&shape)?])))
    }
    pub fn mean(&self) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::mean", &[self]);
        if !self.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "mean requires floating dtype".into(),
            ));
        }
        let n = self.numel();
        let scale = 1.0 / n as f64;
        let value = if self.dtype() == DType::F32 {
            self.with_f32_data(|data| mean_values(data.iter().copied().map(f64::from), n))
        } else {
            self.with_f64_data(|data| mean_values(data.iter().copied(), n))
        };
        let shape = self.shape();
        Self::operation(vec![value], vec![], vec![self.clone()], move |g| {
            Ok(vec![vec![g[0] * scale; n]])
        })
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.expand(&shape)?.scale(scale)?])))
    }
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce_axis(axis, keepdim, false)
    }
    fn reduce_axis(&self, axis: usize, keepdim: bool, mean: bool) -> Result<Self> {
        if mean && !self.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "mean requires floating dtype".into(),
            ));
        }
        let input = self.shape();
        if axis >= input.len() {
            return Err(Error::InvalidShape("reduction axis out of range".into()));
        }
        let mut shape = input.clone();
        if keepdim {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        let out_len = elements(&shape)?;
        let outer = if out_len == 0 {
            0
        } else {
            logical_len(&input[..axis])
        };
        let inner = if out_len == 0 {
            0
        } else {
            logical_len(&input[axis + 1..])
        };
        let dim = input[axis];
        let original = input.clone();
        let scale = if mean { 1.0 / dim as f64 } else { 1.0 };
        if !self.dtype().is_floating() {
            let data = if self.dtype() == DType::I64 {
                self.data_i64()?
            } else {
                self.data_bool()?.into_iter().map(i64::from).collect()
            };
            let mut output = vec![0i64; outer * inner];
            for o in 0..outer {
                for d in 0..dim {
                    for j in 0..inner {
                        let at = o * inner + j;
                        output[at] = output[at].wrapping_add(data[(o * dim + d) * inner + j]);
                    }
                }
            }
            return Self::from_i64(output, shape);
        }
        let mut out = vec![if mean { -0.0 } else { 0.0 }; out_len];
        if dim == 0 && mean {
            out.fill(f64::NAN);
        } else if out_len != 0 && dim != 0 {
            fn accumulate<T: Copy + Into<f64>>(
                data: &[T],
                out: &mut [f64],
                dim: usize,
                inner: usize,
                mean: bool,
            ) {
                let blocks = data.chunks_exact(dim * inner);
                if inner == 1 {
                    for (block, result) in blocks.zip(out) {
                        let values = block.iter().copied().map(Into::into);
                        *result = if mean {
                            mean_values(values, dim)
                        } else {
                            values.fold(0.0, |sum, x| sum + x)
                        };
                    }
                    return;
                }
                for (block, result) in blocks.zip(out.chunks_exact_mut(inner)) {
                    for row in block.chunks_exact(inner) {
                        for (sum, &x) in result.iter_mut().zip(row) {
                            *sum += x.into();
                        }
                    }
                    if mean {
                        for (j, sum) in result.iter_mut().enumerate() {
                            *sum = if sum.is_finite() {
                                *sum / dim as f64
                            } else {
                                block[j..]
                                    .iter()
                                    .step_by(inner)
                                    .map(|&x| x.into() / dim as f64)
                                    .sum()
                            };
                        }
                    }
                }
            }
            if self.dtype() == DType::F32 {
                self.with_f32_data(|data| accumulate(data, &mut out, dim, inner, mean));
            } else {
                self.with_f64_data(|data| accumulate(data, &mut out, dim, inner, mean));
            }
        }
        Self::operation(out, shape, vec![self.clone()], move |g| {
            if g.is_empty() || dim == 0 {
                return Ok(vec![vec![]]);
            }
            let mut dx = vec![0.0; outer * dim * inner];
            if inner == 1 {
                for (row, &seed) in dx.chunks_exact_mut(dim).zip(g) {
                    row.fill(seed * scale);
                }
            } else {
                for (block, seed) in dx.chunks_exact_mut(dim * inner).zip(g.chunks_exact(inner)) {
                    let (first, rest) = block.split_at_mut(inner);
                    for (x, &seed) in first.iter_mut().zip(seed) {
                        *x = seed * scale;
                    }
                    for row in rest.chunks_exact_mut(inner) {
                        row.copy_from_slice(first);
                    }
                }
            }
            Ok(vec![dx])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                let g = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(axis as isize)?
                };
                Ok(vec![g.expand(&original)?.scale(scale)?])
            })
        })
    }
    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Result<Self> {
        self.reduce_axis(axis, keepdim, true)
    }
    /// Matrix multiplication of the last two dimensions with broadcast batch axes.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if let Some(dtype) = crate::amp::lower_precision(&[self, other]) {
            return crate::amp::disabled(|| self.to_dtype(dtype)?.matmul(&other.to_dtype(dtype)?));
        }
        let a_shape = self.shape();
        let b_shape = other.shape();
        if self.dtype() != other.dtype() {
            return Err(Error::InvalidArgument(
                "matmul operands must have the same dtype".into(),
            ));
        }
        if a_shape.is_empty() || b_shape.is_empty() {
            return Err(Error::InvalidShape("matmul needs rank >= 1".into()));
        }
        if a_shape.len() == 1 {
            let out = self.reshape(&[1, a_shape[0]])?.matmul(other)?;
            let mut shape = out.shape();
            if b_shape.len() == 1 {
                shape.pop();
            } else {
                shape.remove(shape.len() - 2);
            }
            return out.reshape(&shape);
        }
        if b_shape.len() == 1 {
            let out = self.matmul(&other.reshape(&[b_shape[0], 1])?)?;
            let mut shape = out.shape();
            shape.pop();
            return out.reshape(&shape);
        }
        let _profile = crate::profiler::record_operation("tensor::matmul", &[self, other]);
        let (m, k) = (a_shape[a_shape.len() - 2], a_shape[a_shape.len() - 1]);
        let (k2, n) = (b_shape[b_shape.len() - 2], b_shape[b_shape.len() - 1]);
        if k != k2 {
            return Err(Error::InvalidShape("matmul inner dimensions differ".into()));
        }
        let batch = broadcast_shape(&a_shape[..a_shape.len() - 2], &b_shape[..b_shape.len() - 2])?;
        let mut shape = batch;
        shape.extend([m, n]);
        let count = elements(&shape)?;
        let (m, am, bm) = if count == 0 || k == 0 {
            (m, Vec::new(), Vec::new())
        } else if b_shape[..b_shape.len() - 2].iter().all(|&d| d == 1) {
            // One shared RHS lets all batch rows use one GEMM. The weight
            // gradient still accumulates in the original batch/row order.
            (count / n, vec![0], vec![0])
        } else {
            let batches = &shape[..shape.len() - 2];
            (
                m,
                broadcast_map(batches, &a_shape[..a_shape.len() - 2]),
                broadcast_map(batches, &b_shape[..b_shape.len() - 2]),
            )
        };
        if self.dtype() == DType::I64 {
            let a = self.data_i64()?;
            let b = other.data_i64()?;
            let mut out = vec![0i64; count];
            for (batch, (&ai, &bi)) in am.iter().zip(&bm).enumerate() {
                for i in 0..m {
                    for p in 0..k {
                        for j in 0..n {
                            let at = batch * m * n + i * n + j;
                            out[at] = out[at].wrapping_add(
                                a[ai * m * k + i * k + p].wrapping_mul(b[bi * k * n + p * n + j]),
                            );
                        }
                    }
                }
            }
            return Self::from_i64(out, shape);
        }
        if self.dtype() == DType::Bool {
            return Err(Error::InvalidArgument(
                "boolean matmul is unsupported".into(),
            ));
        }
        let kernel = crate::cpu::Matmul {
            batches_a: am,
            batches_b: bm,
            m,
            k,
            n,
        };
        let f32_panels = self.dtype() == DType::F32 && count != 0 && kernel.packed_f32();
        let result = if f32_panels {
            Self::cpu_f32_destination(shape, |out| {
                out.fill(0.);
                self.with_f32_data(|a| kernel.run_f32(self, a, other, out));
            })?
        } else {
            let mut out = vec![0.; count];
            self.with_f64_data(|a| other.with_f64_data(|b| kernel.run(a, b, &mut out)));
            Self::new_with_dtype(out, shape, self.dtype())?
        };
        if !is_grad_enabled() || !(self.requires_grad() || other.requires_grad()) {
            return Ok(result);
        }
        let ga_input = self.clone();
        let gb_input = other.clone();
        let lengths = [self.numel(), other.numel()];
        let (a, b) = (self.clone(), other.clone());
        let (needs_a, needs_b) = (other.requires_grad(), self.requires_grad());
        let single_vjp = f32_panels && kernel.use_single_vjp();
        // Parent storage versions are checked by autograd before dispatch.
        let result = result.with_optional_vjp(
            vec![self.clone(), other.clone()],
            move |g| {
                let dx = if f32_panels {
                    a.with_f32_data(|x| {
                        b.with_f32_data(|y| {
                            let (lhs, rhs) = (needs_a.then_some(x), needs_b.then_some(y));
                            if single_vjp {
                                return crate::cpu::linear::matmul_vjp(
                                    lhs,
                                    rhs.map(|v| (&b, v)),
                                    g,
                                    [m, k, n],
                                );
                            }
                            kernel.backward(lhs, rhs, g, lengths)
                        })
                    })
                } else {
                    a.with_f64_data(|x| {
                        b.with_f64_data(|y| {
                            kernel.backward(needs_a.then_some(x), needs_b.then_some(y), g, lengths)
                        })
                    })
                };
                Ok(dx)
            },
            move |g| {
                let da = if ga_input.requires_grad() {
                    Some(
                        g.matmul(&gb_input.transpose_dim(-2, -1)?)?
                            .unbroadcast(ga_input.shape_ref())?,
                    )
                } else {
                    None
                };
                let db = if gb_input.requires_grad() {
                    Some(
                        ga_input
                            .transpose_dim(-2, -1)?
                            .matmul(g)?
                            .unbroadcast(gb_input.shape_ref())?,
                    )
                } else {
                    None
                };
                Ok(vec![da, db])
            },
        );
        Ok(if single_vjp {
            result.with_tensor_vjp(crate::cpu::linear::tensor_vjp::<true>)
        } else {
            result
        })
    }
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        let mut shape = self.shape();
        let Some(&dim) = shape.get(axis) else {
            return Err(Error::InvalidShape("narrow axis out of range".into()));
        };
        if start.checked_add(len).is_none_or(|v| v > dim) {
            return Err(Error::InvalidShape("invalid narrow range".into()));
        }
        shape[axis] = len;
        let empty = elements(&shape)? == 0;
        let inner: usize = if empty {
            0
        } else {
            shape[axis + 1..].iter().product()
        };
        let size = self.numel();
        let width = len * inner;
        let original = self.shape();
        let offset = if empty {
            self.0.offset
        } else {
            start
                .checked_mul(self.0.strides[axis])
                .and_then(|d| self.0.offset.checked_add(d))
                .ok_or_else(|| Error::InvalidShape("narrow offset overflow".into()))?
        };
        self.alias_operation(shape, self.strides(), offset, move |g| {
            let mut dx = vec![0.0; size];
            if width != 0 {
                for (row, chunk) in g.chunks_exact(width).enumerate() {
                    let base = (row * dim + start) * inner;
                    dx[base..base + width].copy_from_slice(chunk);
                }
            }
            Ok(vec![dx])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                if len == dim {
                    return Ok(vec![g.clone()]);
                }
                let mut parts = Vec::with_capacity(3);
                let zeros = |count| {
                    let mut shape = original.clone();
                    shape[axis] = count;
                    Self::full(&shape, 0.0, g.dtype())
                };
                if start > 0 {
                    parts.push(zeros(start)?);
                }
                parts.push(g.clone());
                if dim - start > len {
                    parts.push(zeros(dim - start - len)?);
                }
                Ok(vec![Self::concat(&parts, axis)?])
            })
        })
    }
    /// Select rows, accumulating gradients for repeated indices.
    pub fn gather_rows(&self, indices: &[usize]) -> Result<Self> {
        let mut shape = self.shape();
        if shape.is_empty() || indices.iter().any(|&i| i >= shape[0]) {
            return Err(Error::InvalidShape("invalid row indices".into()));
        }
        shape[0] = indices.len();
        let width: usize = if elements(&shape)? == 0 {
            0
        } else {
            shape[1..].iter().product()
        };
        if (!is_grad_enabled() || !self.requires_grad())
            && let Some(range) = self.contiguous_range()
        {
            fn rows<T: Copy>(values: &[T], indices: &[usize], width: usize) -> Vec<T> {
                if let Some(&first) = indices.first()
                    && indices.windows(2).all(|pair| pair[1] == pair[0] + 1)
                {
                    let start = first * width;
                    return values[start..start + indices.len() * width].to_vec();
                }
                let mut result = Vec::with_capacity(indices.len() * width);
                for &row in indices {
                    result.extend_from_slice(&values[row * width..row * width + width]);
                }
                result
            }
            let data = self.0.storage.data.borrow();
            let result = match &*data {
                Buffer::F64(v) => Buffer::F64(rows(&v[range], indices, width)),
                Buffer::F32(v) => Buffer::F32(rows(&v[range], indices, width)),
                Buffer::F16(v) => Buffer::F16(rows(&v[range], indices, width)),
                Buffer::BF16(v) => Buffer::BF16(rows(&v[range], indices, width)),
                Buffer::I64(v) => Buffer::I64(rows(&v[range], indices, width)),
                Buffer::Bool(v) => Buffer::Bool(rows(&v[range], indices, width)),
            };
            return Self::from_buffer(result, shape);
        }
        let map = indices
            .iter()
            .flat_map(|&i| (0..width).map(move |j| i * width + j))
            .collect();
        self.take_map(map, shape)
    }
    pub fn concat(tensors: &[Tensor], axis: usize) -> Result<Self> {
        Self::join(tensors, axis, false)
    }
    pub fn stack(tensors: &[Tensor], axis: usize) -> Result<Self> {
        Self::join(tensors, axis, true)
    }
    fn join(tensors: &[Tensor], axis: usize, stack: bool) -> Result<Self> {
        let Some(first) = tensors.first() else {
            return Err(Error::InvalidArgument(
                if stack {
                    "stack needs tensors"
                } else {
                    "concat needs tensors"
                }
                .into(),
            ));
        };
        let mut shape = first.shape();
        if stack {
            if axis > shape.len() || tensors.iter().any(|t| t.0.shape != shape) {
                return Err(Error::InvalidShape("stack shape or axis mismatch".into()));
            }
            shape.insert(axis, tensors.len());
        } else {
            if axis >= shape.len() {
                return Err(Error::InvalidShape("concat axis out of range".into()));
            }
            let mut total = 0usize;
            for t in tensors {
                let s = &t.0.shape;
                if s.len() != shape.len()
                    || s[..axis] != shape[..axis]
                    || s[axis + 1..] != shape[axis + 1..]
                {
                    return Err(Error::InvalidShape("concat shape mismatch".into()));
                }
                total = total
                    .checked_add(s[axis])
                    .ok_or_else(|| Error::InvalidShape("concat size overflow".into()))?;
            }
            shape[axis] = total;
        }
        let count = elements(&shape)?;
        let (inner, outer) = if count == 0 {
            (0, 0)
        } else {
            (
                shape[axis + 1..].iter().product::<usize>(),
                shape[..axis].iter().product::<usize>(),
            )
        };
        let length = |t: &Tensor| if stack { 1 } else { t.0.shape[axis] };
        let widths: Vec<_> = tensors.iter().map(|t| length(t) * inner).collect();
        let dtype = tensors
            .iter()
            .map(Self::dtype)
            .reduce(DType::promote)
            .expect("nonempty");

        fn gather<T: Copy + Default>(
            tensors: &[Tensor],
            widths: &[usize],
            dtype: DType,
            count: usize,
            outer: usize,
            mut out: Vec<T>,
            storage: impl Fn(&Buffer) -> &[T],
        ) -> Result<Vec<T>> {
            if count == 0 {
                return Ok(Vec::new());
            }
            out.clear();
            out.reserve_exact(count);
            let stride = count / outer;
            // Copy whole runs in destination order when rows span multiple cache lines.
            if outer > 1
                && count >= 8192
                && widths.iter().all(|&w| w >= 8)
                && tensors
                    .iter()
                    .all(|t| t.dtype() == dtype && t.is_contiguous())
            {
                let mut rows = Vec::with_capacity(tensors.len());
                for (t, &width) in tensors.iter().zip(widths) {
                    let range = t.0.offset..t.0.offset + outer * width;
                    let values =
                        std::cell::Ref::map(t.0.storage.data.borrow(), |b| &storage(b)[range]);
                    rows.push((values, width));
                }
                for i in 0..outer {
                    for (values, width) in &rows {
                        out.extend_from_slice(&values[i * width..(i + 1) * width]);
                    }
                }
                return Ok(out);
            }
            if outer != 1 {
                out.resize(count, T::default());
            }
            let mut offset = 0;
            for (t, &width) in tensors.iter().zip(widths) {
                if width == 0 {
                    continue;
                }
                let promoted;
                let t = if t.dtype() == dtype {
                    t
                } else {
                    promoted = no_grad(|| t.to_dtype(dtype))?;
                    &promoted
                };
                let buffer = t.0.storage.data.borrow();
                let src = storage(&buffer);
                let packed;
                let values = if t.is_contiguous() {
                    &src[t.0.offset..t.0.offset + outer * width]
                } else {
                    packed = t.collect_values(src, |x| x);
                    &packed
                };
                if outer == 1 {
                    out.extend_from_slice(values);
                } else if width == 1 {
                    for (dst, &value) in out[offset..].iter_mut().step_by(stride).zip(values) {
                        *dst = value;
                    }
                } else {
                    for (row, dst) in values.chunks_exact(width).zip(out.chunks_exact_mut(stride)) {
                        dst[offset..offset + width].copy_from_slice(row);
                    }
                }
                offset += width;
            }
            Ok(out)
        }
        let (cached, recycle) = Buffer::destination(dtype, count);
        macro_rules! copy_native {
            ($kind:ident) => {
                Buffer::$kind(gather(
                    tensors,
                    &widths,
                    dtype,
                    count,
                    outer,
                    match cached {
                        Some(Buffer::$kind(v)) if v.capacity() == count => v,
                        _ => Vec::new(),
                    },
                    |buffer| match buffer {
                        Buffer::$kind(v) => v,
                        _ => unreachable!("join dtype was promoted before copying"),
                    },
                )?)
            };
        }
        let data = match dtype {
            DType::F16 => copy_native!(F16),
            DType::BF16 => copy_native!(BF16),
            DType::F32 => copy_native!(F32),
            DType::F64 => copy_native!(F64),
            DType::I64 => copy_native!(I64),
            DType::Bool => copy_native!(Bool),
        };
        let out = Self::from_owned_buffer(data, shape, recycle)?;
        if !TRACK_GRAD.get() || !tensors.iter().any(Self::requires_grad) {
            return Ok(out);
        }
        let sections: Vec<_> = tensors.iter().map(length).collect();
        let block = widths[0] * outer;
        let reuse = (JoinGradients::MIN..=JoinGradients::MAX).contains(&block)
            && widths.iter().all(|&width| width == widths[0]);
        Ok(out
            .with_backward(tensors.to_vec(), move |g| {
                if outer == 1 && !reuse {
                    let mut remaining = g;
                    return Ok(widths
                        .iter()
                        .map(|&w| {
                            let (part, tail) = remaining.split_at(w);
                            remaining = tail;
                            part.to_vec()
                        })
                        .collect());
                }
                let mut result: Vec<Vec<f64>> = if reuse {
                    JoinGradients::acquire(block, widths.len())
                } else {
                    widths
                        .iter()
                        .map(|w| Vec::with_capacity(outer * w))
                        .collect()
                };
                let mut offset = 0;
                for _ in 0..outer {
                    for (dx, &w) in result.iter_mut().zip(&widths) {
                        dx.extend_from_slice(&g[offset..offset + w]);
                        offset += w;
                    }
                }
                Ok(result)
            })
            .with_graph_backward(move |g| {
                let mut offset = 0;
                sections
                    .iter()
                    .map(|&length| {
                        let part = g.narrow(axis, offset, length)?;
                        offset += length;
                        if stack {
                            part.squeeze(Some(axis as isize))
                        } else {
                            Ok(part)
                        }
                    })
                    .collect()
            }))
    }
    pub fn softmax(&self, axis: usize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::softmax", &[self]);
        self.softmax_impl(axis, false)
    }
    pub fn log_softmax(&self, axis: usize) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::log_softmax", &[self]);
        self.softmax_impl(axis, true)
    }
    /// Indices of the maximum value along an axis, with first-index tie breaking.
    pub fn argmax(&self, axis: usize) -> Result<Vec<usize>> {
        self.extreme_indices::<true>(axis)
    }
}
