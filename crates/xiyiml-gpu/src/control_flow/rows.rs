//! A fixed-capacity leading axis with an exact device-side live row count.
use super::*;
use crate::GraphGradients;
use xiyiml::{DType, Tensor};

/// Contiguous, stable selection along the first dimension of an F32 or F64
/// tensor. The live prefix is followed by zero padding. Its length can change
/// at execution time without changing bindings or reading a scalar on the host.
///
/// Use [Self::more_than] for device control flow. [Self::row_count] and
/// [Self::materialize] synchronize only for dynamic counts. [Self::to_cpu]
/// downloads the live payload.
#[derive(Clone, Debug)]
pub struct GpuRows<T = GpuTensor> {
    values: T,
    // A raw u32 stored in the first word. Fresh zeroed storage means all rows
    // are live. Keeping this slot private prevents accidental arithmetic on it.
    removed: T,
    // True only when construction guarantees zero removed rows on every
    // execution. Never cache a count observed from a dynamic replay.
    known_full: bool,
}

pub(super) fn live_count(capacity: usize, removed: &[u8]) -> Result<usize> {
    capacity
        .checked_sub(bytemuck::pod_read_unaligned::<u32>(removed) as usize)
        .ok_or_else(|| invalid("invalid active row count"))
}

// Read all independent counters at one completion point. Exact segment
// layouts keep using their counter, so reset it after copying: all rows
// in their resized payload are live. Filter maps still need the original.
pub(super) fn size_plans<R, P>(
    gpu: &Gpu,
    requests: &[R],
    max_rows: Option<usize>,
    build: impl FnMut(&R) -> Result<P>,
    counter: impl Fn(&P) -> (usize, &Buffer),
    reset: bool,
) -> Result<(Vec<P>, Vec<usize>)> {
    let (encoder, plans) =
        gpu.capture(|| requests.iter().map(build).collect::<Result<Vec<_>>>())?;
    let counts = plan_counts(gpu, encoder, &plans, max_rows, counter, reset)?;
    Ok((plans, counts))
}

fn plan_counts<P>(
    gpu: &Gpu,
    encoder: CommandEncoder,
    plans: &[P],
    max_rows: Option<usize>,
    counter: impl Fn(&P) -> (usize, &Buffer),
    reset: bool,
) -> Result<Vec<usize>> {
    gpu.finish_readback(
        encoder,
        gpu.bytes(&[plans.len()])?,
        |enc, dst| {
            for (i, (_, counter)) in plans.iter().map(&counter).enumerate() {
                enc.copy_buffer_to_buffer(counter, 0, dst, 4 * i as u64, 4);
                if reset {
                    enc.clear_buffer(counter);
                }
            }
        },
        |bytes| {
            let mut total = 0usize;
            let counts = plans
                .iter()
                .map(&counter)
                .zip(bytes.as_chunks::<4>().0)
                .map(|((capacity, _), word)| {
                    let n = live_count(capacity, word)?;
                    total = total
                        .checked_add(n)
                        .ok_or_else(|| invalid("row count overflow"))?;
                    Ok(n)
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(limit) = max_rows.filter(|&limit| total > limit) {
                return Err(invalid(format!(
                    "selection requires {total} rows, exceeding the limit of {limit}"
                )));
            }
            Ok(counts)
        },
    )
}

// For small dynamic tensors, transfer padding rather than waiting twice.
pub(super) fn readback_together(gpu: &Gpu, bytes: u64) -> bool {
    bytes <= gpu.0.limit.min(64 * 1024)
}

/// Gradients through a row-wise step graph and its stable selections.
/// The predicates and the discrete selection itself are not differentiated.
#[derive(Debug)]
pub struct GpuRowGradients<T = GpuTensor> {
    pub output: GpuRows<T>,
    pub input: Option<T>,
    /// In the runner's parameter order, accumulated across executed steps.
    pub parameters: Vec<Option<T>>,
}

impl Gpu {
    fn row_kernels(&self) -> Result<&[ComputePipeline; 4]> {
        self.cached_program(
            &self.0.compact_rows,
            ["rank_rows", "rank_blocks", "move_rows", "more_rows"],
            &[],
            include_str!("rows.wgsl"),
        )
    }
}

// Linear work, stable within each block and across blocks. Reverse mode
// reuses the map without sorting, atomics or a new scan of the scores.
struct Selection<T> {
    ranks: GpuTensor,
    bases: Option<GpuTensor>,
    removed: T,
}

enum RowMove {
    Padded,
    Exact(usize),
    Inverse,
}

impl<T: CableTensor> Selection<T> {
    fn build(rows: &GpuRows<T>, scores: &T) -> Result<Self> {
        let gpu = rows.values.gpu();
        scores.check(gpu)?;
        let n = rows.capacity();
        if scores.token_info().is_some()
            || scores.numel() != n
            || scores.shape().first() != Some(&n)
        {
            return Err(invalid("expected one floating score per capacity row"));
        }
        let blocks = n.div_ceil(128);
        let ranks = gpu.allocate(&[n])?;
        // A single workgroup knows the final count and has a zero base.
        let bases = (blocks > 1).then(|| gpu.allocate(&[blocks])).transpose()?;
        let removed = T::allocate(gpu, &[1])?;
        let kernels = gpu.row_kernels()?;
        let config = [n as u32, 1 + u32::from(T::DOUBLE), blocks as u32, 0];
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[0],
                &config,
                &[
                    scores.buffer(),
                    rows.removed.buffer(),
                    &ranks.buffer,
                    bases.as_ref().map_or(removed.buffer(), |b| &b.buffer),
                ],
                grid_128(n),
            )?;
            if let Some(bases) = &bases {
                gpu.dispatch(
                    enc,
                    &kernels[1],
                    &config,
                    &[&bases.buffer, removed.buffer()],
                    [1, 1],
                )?;
            }
            Ok(())
        })?;
        Ok(Self {
            ranks,
            bases,
            removed,
        })
    }

    fn apply(&self, values: &T, mode: RowMove) -> Result<T> {
        let gpu = self.removed.gpu();
        values.check(gpu)?;
        let n = self.ranks.numel();
        if values.token_info().is_some() || values.shape().first() != Some(&n) {
            return Err(invalid("row filtering must preserve the leading capacity"));
        }
        let words = usize::try_from(values.buffer().size() / 4)
            .ok()
            .filter(|&w| w <= u32::MAX as usize)
            .ok_or_else(|| invalid("row tensor exceeds device word indexing"))?;
        let out = match mode {
            RowMove::Exact(count) => {
                let mut shape = values.shape().to_vec();
                shape[0] = count;
                T::allocate(gpu, &shape)?
            }
            _ => T::allocate(gpu, values.shape())?,
        };
        let inverse = matches!(mode, RowMove::Inverse);
        let kernels = gpu.row_kernels()?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[2],
                &[
                    n as u32,
                    (words / n) as u32,
                    out.shape()[0] as u32,
                    u32::from(inverse),
                ],
                &[
                    values.buffer(),
                    &self.ranks.buffer,
                    out.buffer(),
                    self.bases
                        .as_ref()
                        .map_or(self.removed.buffer(), |b| &b.buffer),
                    self.removed.buffer(),
                ],
                grid_128(words),
            )
        })?;
        Ok(out)
    }
}

impl<T: CableTensor> GpuRows<T> {
    /// Initially all rows are live. The data buffer is shared.
    pub fn new(values: &T) -> Result<Self> {
        let gpu = values.gpu();
        values.check(gpu)?;
        if values.shape().is_empty() || values.token_info().is_some() {
            return Err(invalid(
                "expected a floating tensor with a leading row axis",
            ));
        }
        Ok(Self::full(values.clone(), T::allocate(gpu, &[1])?))
    }

    pub(super) fn full(values: T, removed: T) -> Self {
        Self {
            values,
            removed,
            known_full: true,
        }
    }

    pub(super) fn packed(values: T, removed: T) -> Self {
        Self {
            values,
            removed,
            known_full: false,
        }
    }

    pub(super) fn dynamic_counter(&self) -> Option<&Buffer> {
        (!self.known_full).then(|| self.removed.readback_buffer())
    }

    fn state(state: &[T]) -> Self {
        Self::packed(state[0].clone(), state[1].clone())
    }

    /// Full capacity tensor. Rows after the live prefix are zero.
    pub fn padded(&self) -> &T {
        &self.values
    }

    /// Number of physical rows. This does not synchronize.
    pub fn capacity(&self) -> usize {
        self.values.shape()[0]
    }

    /// Return a device predicate testing whether more than `n` rows remain.
    pub fn more_than(&self, n: usize) -> Result<T> {
        let gpu = self.values.gpu();
        let out = T::allocate(gpu, &[])?;
        let kernels = gpu.row_kernels()?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernels[3],
                &[
                    self.capacity() as u32,
                    1 + u32::from(T::DOUBLE),
                    n.min(self.capacity()) as u32,
                    0,
                ],
                &[self.removed.buffer(), out.buffer()],
                [1, 1],
            )
        })?;
        Ok(out)
    }

    fn select(&self, values: &T, scores: &T) -> Result<(Self, Selection<T>)> {
        self.values.gpu().segment(|| {
            let selection = Selection::build(self, scores)?;
            let values = selection.apply(values, RowMove::Padded)?;
            Ok((Self::packed(values, selection.removed.clone()), selection))
        })
    }

    /// Retain live rows with a strictly positive score, in order. NaN and
    /// both signed zeros are excluded. Padded rows cannot become live again.
    /// Scores must be shaped `[capacity]` or `[capacity, 1, ...]`.
    pub fn filter(&self, scores: &T) -> Result<Self> {
        self.select(&self.values, scores).map(|(rows, _)| rows)
    }

    /// Like `filter(scores)?.materialize()?`, but allocate only the live
    /// payload. The rank map and a four-byte count read share a submission.
    /// Call outside command capture. Returns `None` for an empty selection.
    /// If the live count exceeds `max_rows`, fail before allocating output.
    /// For replay or device-only execution, use [Self::filter] instead.
    pub fn filter_exact(&self, scores: &T, max_rows: Option<usize>) -> Result<Option<T>> {
        Ok(Self::filter_exact_many(&[(self, scores)], max_rows)?
            .pop()
            .flatten())
    }

    /// Apply independent selections with one host wait for all row counts.
    /// Each pair contains rows and their scores. Inputs may have different
    /// capacities and trailing shapes, but must share the device and dtype.
    /// Downloads four bytes per pair. The combined row budget is checked
    /// before allocating any payload. Empty results retain their positions
    /// as `None`; an empty request slice does no work.
    pub fn filter_exact_many(
        requests: &[(&Self, &T)],
        max_total_rows: Option<usize>,
    ) -> Result<Vec<Option<T>>> {
        let Some(&(first, _)) = requests.first() else {
            return Ok(Vec::new());
        };
        let gpu = first.values.gpu();
        let (plans, counts) = size_plans(
            gpu,
            requests,
            max_total_rows,
            |&(rows, scores)| {
                rows.values.check(gpu)?;
                Selection::build(rows, scores)
            },
            |plan| (plan.ranks.numel(), plan.removed.buffer()),
            false,
        )?;
        gpu.segment(|| {
            requests
                .iter()
                .copied()
                .zip(plans)
                .zip(counts)
                .map(|(((rows, _), plan), count)| {
                    (count != 0)
                        .then(|| plan.apply(&rows.values, RowMove::Exact(count)))
                        .transpose()
                })
                .collect()
        })
    }

    /// Scatter a padded output cotangent back to its original live rows.
    /// Call on the unfiltered input with the same scores as [Self::filter].
    pub fn filter_vjp(&self, scores: &T, dy: &T) -> Result<T> {
        if self.values.shape() != dy.shape() {
            return Err(invalid("row cotangent must match the padded tensor shape"));
        }
        self.values
            .gpu()
            .segment(|| Selection::build(self, scores)?.apply(dy, RowMove::Inverse))
    }

    /// Read the current logical row count. [Self::new] and exact segment
    /// layouts know this value already. Dynamic counts transfer four bytes.
    pub fn row_count(&self) -> Result<usize> {
        if self.known_full {
            return Ok(self.capacity());
        }
        self.values.gpu().readback(
            4,
            |enc, dst| enc.copy_buffer_to_buffer(self.removed.buffer(), 0, dst, 0, 4),
            |bytes| live_count(self.capacity(), bytes),
        )
    }

    /// Return the dense GPU prefix, reading just the count. A selection with
    /// no rows is represented by `None` since dense GPU storage is nonempty.
    pub fn materialize(&self) -> Result<Option<T>> {
        self.dense(self.row_count()?)
    }

    /// Materialize several live prefixes in input order. Only dynamic counts
    /// need a host wait, shared across inputs at four bytes per count. Rows
    /// with a known full layout share their input buffer. Empty results are
    /// `None`. The optional budget includes both shared and copied rows.
    pub fn materialize_many(
        inputs: &[&Self],
        max_total_rows: Option<usize>,
    ) -> Result<Vec<Option<T>>> {
        let Some(first) = inputs.first() else {
            return Ok(Vec::new());
        };
        let gpu = first.values.gpu();
        let mut remaining = max_total_rows;
        let mut dynamic = Vec::new();
        for &rows in inputs {
            rows.values.check(gpu)?;
            if !rows.known_full {
                dynamic.push(rows);
            } else if let Some(limit) = &mut remaining {
                *limit = limit
                    .checked_sub(rows.capacity())
                    .ok_or_else(|| invalid("full inputs exceed the row budget"))?;
            }
        }
        if dynamic.is_empty() {
            return Ok(inputs
                .iter()
                .map(|rows| Some(rows.values.clone()))
                .collect());
        }
        let mut counts = Self::dynamic_counts(gpu, &dynamic, remaining)?.into_iter();
        gpu.segment(|| {
            inputs
                .iter()
                .map(|rows| {
                    let count = if rows.known_full {
                        rows.capacity()
                    } else {
                        counts.next().expect("one count per dynamic input")
                    };
                    rows.dense(count)
                })
                .collect()
        })
    }

    fn dynamic_counts(gpu: &Gpu, dynamic: &[&Self], budget: Option<usize>) -> Result<Vec<usize>> {
        plan_counts(
            gpu,
            CommandEncoder::new(gpu),
            dynamic,
            budget,
            |rows| (rows.capacity(), rows.removed.buffer()),
            false,
        )
    }

    fn dense(&self, count: usize) -> Result<Option<T>> {
        if count == 0 {
            return Ok(None);
        }
        if count == self.capacity() {
            return Ok(Some(self.values.clone()));
        }
        let gpu = self.values.gpu();
        let mut shape = self.values.shape().to_vec();
        shape[0] = count;
        let result = T::allocate(gpu, &shape)?;
        gpu.record(|enc| {
            enc.copy_buffer_to_buffer(
                self.values.buffer(),
                0,
                result.buffer(),
                0,
                result.buffer().size(),
            );
            Ok(())
        })?;
        Ok(Some(result))
    }

    /// Download the dense live prefix without materializing another GPU
    /// tensor. Up to 64 KiB, read dynamic counts and padded data in a single
    /// wait. For larger buffers, read only the live payload after the count.
    /// Empty results retain their trailing axes.
    pub fn to_cpu(&self) -> Result<Tensor> {
        if self.known_full {
            return Ok(T::download(self.values.gpu(), &[&self.values])?.remove(0));
        }
        Ok(Self::to_cpu_many(&[self])?.remove(0))
    }

    /// Download live prefixes in order without materializing GPU tensors.
    /// All inputs must share a device and dtype. Up to 64 KiB including
    /// dynamic counts, a single wait covers the entire batch. Larger batches
    /// read all dynamic counts together, then only the live payload in
    /// staging-sized groups. Empty prefixes retain their trailing dimensions.
    pub fn to_cpu_many(inputs: &[&Self]) -> Result<Vec<Tensor>> {
        let Some(first) = inputs.first() else {
            return Ok(Vec::new());
        };
        let gpu = first.values.gpu();
        let mut dynamic = Vec::new();
        let mut capacity = 0u64;
        for &rows in inputs {
            rows.values.check(gpu)?;
            capacity = capacity.saturating_add(rows.values.readback_buffer().size());
            if !rows.known_full {
                dynamic.push(rows);
            }
        }
        if dynamic.is_empty() {
            return T::download(gpu, &inputs.iter().map(|r| &r.values).collect::<Vec<_>>());
        }
        let header = 4 * dynamic.len() as u64;
        let combined = readback_together(gpu, capacity.saturating_add(header));
        let counts = if combined {
            Vec::new()
        } else {
            Self::dynamic_counts(gpu, &dynamic, None)?
        };
        let mut counts = counts.into_iter();
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut ranges = Vec::with_capacity(inputs.len());
        let mut size = 0;
        for &rows in inputs {
            let count = if combined || rows.known_full {
                rows.capacity()
            } else {
                counts.next().expect("one count per dynamic input")
            };
            let stride = rows.values.readback_buffer().size() / rows.capacity() as u64;
            let bytes = stride * count as u64;
            if bytes > gpu.0.limit - size {
                Self::download_group(gpu, &ranges, size, &[], &mut outputs)?;
                ranges.clear();
                size = 0;
            }
            ranges.push((rows, count, size, bytes));
            size += bytes;
        }
        let counters = if combined { dynamic.as_slice() } else { &[] };
        Self::download_group(gpu, &ranges, size, counters, &mut outputs)?;
        Ok(outputs)
    }

    fn download_group(
        gpu: &Gpu,
        ranges: &[(&Self, usize, u64, u64)],
        payload: u64,
        counters: &[&Self],
        outputs: &mut Vec<Tensor>,
    ) -> Result<()> {
        if payload == 0 {
            for &(rows, ..) in ranges {
                let mut shape = rows.values.shape().to_vec();
                shape[0] = 0;
                outputs.push(Tensor::new_with_dtype(
                    Vec::new(),
                    shape,
                    if T::DOUBLE { DType::F64 } else { DType::F32 },
                )?);
            }
            return Ok(());
        }
        gpu.readback(
            payload + 4 * counters.len() as u64,
            |enc, dst| {
                // Place every payload before the u32 counts to keep F64 aligned.
                for &(rows, _, offset, bytes) in ranges {
                    if bytes != 0 {
                        enc.copy_buffer_to_buffer(
                            rows.values.readback_buffer(),
                            0,
                            dst,
                            offset,
                            bytes,
                        );
                    }
                }
                for (i, rows) in counters.iter().enumerate() {
                    enc.copy_buffer_to_buffer(
                        rows.removed.buffer(),
                        0,
                        dst,
                        payload + 4 * i as u64,
                        4,
                    );
                }
            },
            |bytes| {
                let mut words = bytes[payload as usize..].as_chunks::<4>().0.iter();
                for &(rows, count, offset, _) in ranges {
                    let mut shape = rows.values.shape().to_vec();
                    let live = if !counters.is_empty() && !rows.known_full {
                        live_count(count, words.next().expect("one count per dynamic input"))?
                    } else {
                        count
                    };
                    shape[0] = live;
                    let len =
                        rows.values.readback_buffer().size() / rows.capacity() as u64 * live as u64;
                    let data = &bytes[offset as usize..(offset + len) as usize];
                    outputs.push(crate::readback::decode_tensor(data, &shape, T::DOUBLE)?);
                }
                Ok(())
            },
        )
    }

    /// Filter a fixed physical shape until the device predicate is false.
    /// A single recorded block of 32 guarded steps is reused. The step and
    /// predicate are traced only once and must not depend on a host index.
    /// Use [Self::device_until_with] for a hard limit or custom block size.
    pub fn device_until(
        &self,
        condition: impl FnOnce(&Self) -> Result<T>,
        step: impl FnOnce(&T) -> Result<(T, T)>,
    ) -> Result<(Self, usize)> {
        self.device_until_with(DeviceLoop::chunked(REPLAY_STEPS), condition, step)
    }

    /// Like [Self::device_until] with a [DeviceLoop] scheduling policy.
    /// The row count stays on the device. Each block reads one 8-byte
    /// status, including when the final block is shortened by a hard limit.
    pub fn device_until_with(
        &self,
        schedule: impl Into<DeviceLoop>,
        condition: impl FnOnce(&Self) -> Result<T>,
        step: impl FnOnce(&T) -> Result<(T, T)>,
    ) -> Result<(Self, usize)> {
        let (state, n) = self.values.gpu().device_until_with(
            &[&self.values, &self.removed],
            schedule,
            |state| condition(&Self::state(state)),
            |state| {
                let (values, scores) = step(&state[0])?;
                Self::state(state).next(values, &scores)
            },
        )?;
        Ok((Self::state(&state), n))
    }

    fn next(&self, values: T, scores: &T) -> Result<Vec<T>> {
        let (next, _) = self.select(&values, scores)?;
        Ok(vec![next.values, next.removed])
    }

    /// At each step produce the next padded tensor and a score per row. The
    /// device compacts live rows after applying the step. Use row-independent
    /// operations so padding cannot influence valid rows. See [DeviceLoop].
    pub fn device_while(
        &self,
        schedule: impl Into<DeviceLoop>,
        mut condition: impl FnMut(usize, &Self) -> Result<T>,
        mut step: impl FnMut(usize, &T) -> Result<(T, T)>,
    ) -> Result<(Self, usize)> {
        let (state, n) = self.values.gpu().device_dynamic_while(
            &[&self.values, &self.removed],
            schedule,
            |i, state| condition(i, &Self::state(state)),
            |i, state| {
                let (values, scores) = step(i, &state[0])?;
                Self::state(state).next(values, &scores)
            },
        )?;
        Ok((Self::state(&state), n))
    }
}

pub(crate) struct RowDriver<C, M, S>(pub DeviceLoop, pub C, pub M, pub S);

impl<T: LoopTensor, C, M, S> LoopDriver<T> for RowDriver<C, M, S>
where
    C: FnMut(usize, &GpuRows<T>) -> Result<T>,
    M: FnMut(&T) -> Result<T>,
    S: FnMut(&GpuRows<T>) -> Result<T>,
{
    fn run<Frame>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        mut forward: impl FnMut(&[T]) -> Result<(Vec<T>, Frame)>,
        mut backward: impl FnMut(Frame, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<(GraphGradients<T>, usize)> {
        let Self(schedule, mut condition, mut scores, mut seeds) = self;
        let start = GpuRows::new(initial[0])?;
        // The hidden length is a second loop port. Its derivative is zero.
        // The existing guarded driver handles the schedule and the full tape.
        let driver = Guarded(
            schedule,
            |i, state: &[T]| condition(i, &GpuRows::state(state)),
            |state: &[T]| {
                Ok(vec![
                    seeds(&GpuRows::state(state))?,
                    T::allocate(gpu, &[1])?,
                ])
            },
        );
        driver.run(
            gpu,
            &[&start.values, &start.removed],
            parameters,
            |state| {
                let (values, frame) = forward(&state[..1])?;
                let [values] = values.as_slice() else {
                    return Err(invalid("expected a single output for row selection"));
                };
                let (next, map) = GpuRows::state(state).select(values, &scores(values)?)?;
                Ok((vec![next.values, next.removed], (frame, map)))
            },
            |(frame, map), dy| {
                let mut grads = backward(frame, &[map.apply(&dy[0], RowMove::Inverse)?])?;
                grads.inputs.push(None);
                Ok(grads)
            },
        )
    }
}

impl<T: CableTensor> GpuRowGradients<T> {
    pub(crate) fn from_graph((g, n): (GraphGradients<T>, usize)) -> (Self, usize) {
        let output = GpuRows::state(&g.outputs);
        (
            Self {
                output,
                input: g.inputs.into_iter().next().flatten(),
                parameters: g.parameters,
            },
            n,
        )
    }
}
