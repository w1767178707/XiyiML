//! Device-resident ranges for a batch of variable-length sequences.
use super::*;

/// Stable row allocation for time windows from a batch-major tensor.
///
/// Build once from GPU lengths, then reuse the same ranges for activations,
/// labels, other floating tensors and their gradients. Trailing feature
/// dimensions may differ. [Self::new] and [Self::prefix] are recordable,
/// with no host reads. During replay the reservation is recomputed if it
/// was recorded too. [Self::exact] instead sizes storage with one host wait.
///
/// Capacity is physical storage in rows. The live row count, each sample's
/// offset, and clipping decisions remain on the device. Empty samples take
/// no space. The integer choices are independent of the payload gradient.
#[derive(Clone, Debug)]
pub struct GpuSegments<T = GpuTensor> {
    batch: usize,
    steps: usize,
    capacity: usize,
    exact: bool,
    ranges: GpuTensor,
    removed: T,
    truncated: T,
}

impl<T: CableTensor> GpuSegments<T> {
    /// Pack prefixes of at most `steps` rows from each sample without truncation.
    pub fn prefix(lengths: &T, steps: usize) -> Result<Self> {
        Self::new(lengths, steps, None, None)
    }

    /// Reserve rows for one window per sample, in batch order.
    ///
    /// `lengths` and optional `starts` are vectors of shape `[batch]` in
    /// the payload dtype. Starts default to zero. Clipping and truncation
    /// towards zero follow [GpuWindow::new]. Capacity defaults to
    /// `batch * steps`. A smaller budget keeps only the first rows that
    /// fit. Check [Self::truncated] to detect the loss of any live row.
    pub fn new(
        lengths: &T,
        steps: usize,
        starts: Option<&T>,
        capacity: Option<usize>,
    ) -> Result<Self> {
        let gpu = lengths.gpu();
        lengths.check(gpu)?;
        let &[batch] = lengths.shape() else {
            return Err(invalid(
                "expected a length vector with one entry per sample",
            ));
        };
        if let Some(s) = starts {
            s.check(gpu)?;
            if s.shape() != lengths.shape() || s.token_info().is_some() {
                return Err(invalid("expected one floating start per sample"));
            }
        }
        let rows = batch
            .checked_mul(steps)
            .filter(|n| (1..=u32::MAX as usize).contains(n))
            .ok_or_else(|| invalid("invalid batch and time dimensions for segmented rows"))?;
        let capacity = capacity.unwrap_or(rows);
        if lengths.token_info().is_some() || !(1..=rows).contains(&capacity) {
            return Err(invalid(
                "expected floating lengths and capacity in 1..=batch*steps",
            ));
        }

        // Three u32 words per sample: start in the source, retained length,
        // and exclusive prefix sum in the destination.
        let ranges = gpu.allocate(&[batch, 3])?;
        let removed = T::allocate(gpu, &[1])?;
        let truncated = T::allocate(gpu, &[])?;
        let mut params = [0; 64];
        params[..5].copy_from_slice(&[
            batch as u32,
            steps as u32,
            1 + u32::from(T::DOUBLE),
            u32::from(starts.is_none()),
            capacity as u32,
        ]);
        gpu.record(|encoder| {
            gpu.dispatch(
                encoder,
                &gpu.window_kernels()?[6],
                &params,
                &[
                    starts.unwrap_or(lengths).buffer(),
                    lengths.buffer(),
                    &ranges.buffer,
                    removed.buffer(),
                    truncated.buffer(),
                ],
                [1, 1],
            )
        })?;
        Ok(Self {
            batch,
            steps,
            capacity,
            exact: false,
            ranges,
            removed,
            truncated,
        })
    }

    /// Snapshot clipped ranges and size all subsequent payloads to the live
    /// row count, with no padded intermediate. A single wait reads 4 bytes
    /// regardless of batch size or dtype. Call outside command capture.
    ///
    /// Returns `None` if no rows are live. A `max_rows` budget is strict:
    /// excess rows cause an error before any payload allocation. Use
    /// [Self::new] instead to truncate to a fixed, replayable capacity.
    pub fn exact(
        lengths: &T,
        steps: usize,
        starts: Option<&T>,
        max_rows: Option<usize>,
    ) -> Result<Option<Self>> {
        Ok(Self::exact_many(&[(lengths, steps, starts)], max_rows)?
            .pop()
            .flatten())
    }

    /// Size several independent layouts in one submission and one host wait.
    /// Each entry is `(lengths, steps, starts)`. Batch sizes and step counts
    /// may differ, but all tensors must share a GPU context and dtype.
    ///
    /// Reads four bytes per layout, preserving order and returning `None` for
    /// empty layouts. An empty request list does no work. `max_total_rows`
    /// limits the sum of all clipped lengths, before any payload allocation.
    /// Like [Self::exact], this takes a snapshot outside command capture.
    pub fn exact_many(
        requests: &[(&T, usize, Option<&T>)],
        max_total_rows: Option<usize>,
    ) -> Result<Vec<Option<Self>>> {
        let Some(&(lengths, ..)) = requests.first() else {
            return Ok(Vec::new());
        };
        let gpu = lengths.gpu();
        // Reserve metadata at full logical capacity so every range and
        // offset is already correct. No payload has been allocated yet.
        let (plans, counts) = rows::size_plans(
            gpu,
            requests,
            max_total_rows,
            |&(lengths, steps, starts)| {
                lengths.check(gpu)?;
                Self::new(lengths, steps, starts, None)
            },
            |plan| (plan.capacity, plan.removed.buffer()),
            true,
        )?;
        Ok(plans
            .into_iter()
            .zip(counts)
            .map(|(mut plan, count)| {
                plan.capacity = count;
                plan.exact = true;
                (count != 0).then_some(plan)
            })
            .collect())
    }

    /// Leading dimension of a packed tensor. For an [Self::exact] plan this
    /// is also the live row count, available without an additional wait.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// GPU scalar with value one on budget overflow and zero otherwise.
    /// Out-of-bounds input windows are clipped before the budget is applied.
    pub fn truncated(&self) -> &T {
        &self.truncated
    }

    /// Gather `[batch, steps, ..features]` into `[capacity, ..features]`.
    /// The tail of the returned [GpuRows] is zero even when replay shrinks it.
    pub fn pack(&self, values: &T) -> Result<GpuRows<T>> {
        let data = self.transfer(values, false)?;
        Ok(if self.exact {
            GpuRows::full(data, self.removed.clone())
        } else {
            GpuRows::packed(data, self.removed.clone())
        })
    }

    /// Scatter `[capacity, ..features]` back to the source layout. This is the
    /// VJP of [Self::pack]. Padding in the seed is ignored, including NaNs.
    /// Reuse the ranges from the corresponding forward execution.
    pub fn unpack(&self, packed: &T) -> Result<T> {
        self.transfer(packed, true)
    }

    fn transfer(&self, source: &T, reverse: bool) -> Result<T> {
        let gpu = self.ranges.gpu();
        source.check(gpu)?;
        let dense = [self.batch, self.steps];
        let flat = [self.capacity];
        let (from, to) = if reverse {
            (flat.as_slice(), dense.as_slice())
        } else {
            (dense.as_slice(), flat.as_slice())
        };
        if source.token_info().is_some() || !source.shape().starts_with(from) {
            return Err(invalid(
                "floating tensor shape does not match the segmented layout",
            ));
        }
        let features = &source.shape()[from.len()..];
        let shape = [to, features].concat();
        let out = T::allocate(gpu, &shape)?;
        let words = features.iter().product::<usize>() * (1 + usize::from(T::DOUBLE));
        // Distribute work for the average budget. Each group can stride
        // through additional tiles if one sequence consumes most of it.
        let per_sample = (self.capacity * words).div_ceil(128 * self.batch);
        let groups = (per_sample * self.batch) as u32;
        gpu.record(|encoder| {
            if reverse || !self.exact {
                encoder.clear_buffer(out.buffer());
            }
            gpu.dispatch(
                encoder,
                &gpu.window_kernels()?[7],
                &[
                    words as u32,
                    self.steps as u32,
                    per_sample as u32,
                    u32::from(reverse),
                ],
                &[source.buffer(), &self.ranges.buffer, out.buffer()],
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })?;
        Ok(out)
    }
}
