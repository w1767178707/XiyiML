use super::*;

// wgpu command buffers are single-use. Retain the immutable bindings instead.
#[derive(Debug)]
enum Command {
    Compute(Vec<Dispatch>),
    Indirect(Arc<[Dispatch]>, Buffer),
    Clear(Buffer),
    Copy(Buffer, u64, Buffer, u64, u64),
}

#[derive(Default, Debug)]
pub(super) struct Program {
    commands: Vec<Command>,
    // Only short, repeatedly synchronized operator-cache entries use this.
    // Their single-use command expires with the bindings in the cache.
    cached: std::sync::OnceLock<Mutex<ReplayAhead>>,
}

impl Program {
    pub(super) fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    // Keep each request's original shape, even for reductions over axis zero.
    // A copy per result also covers programs returning a view of their input.
    pub(super) fn encode_batches<T: cable::CableTensor>(
        &self,
        enc: &mut CommandEncoder,
        stack: &Buffer,
        input: &T,
        output: &T,
        dst: &Buffer,
    ) {
        let n = input.buffer().size();
        let m = output.buffer().size();
        for i in 0..stack.size() / n {
            enc.copy_buffer_to_buffer(stack, i * n, input.buffer(), 0, n);
            self.encode(enc);
            enc.copy_buffer_to_buffer(output.buffer(), 0, dst, i * m, m);
        }
    }

    // A nested branch already has its own indirect grids. Return each such
    // branch with its preceding commands and leave the suffix in self.
    pub(super) fn split_branches(&mut self) -> Vec<(Self, Arc<[Dispatch]>, Buffer)> {
        let mut parts = Vec::new();
        if self
            .commands
            .iter()
            .any(|op| matches!(op, Command::Indirect(..)))
        {
            self.cached.take();
            for op in std::mem::take(&mut self.commands) {
                match op {
                    Command::Indirect(ops, args) => {
                        parts.push((std::mem::take(self), ops, args));
                    }
                    op => self.commands.push(op),
                }
            }
        }
        parts
    }

    /// Guard storage copies and clears in the same indirect stream as their
    /// producer. This matters for narrow/concat, saved masks and scatter VJPs.
    pub(super) fn guarded(self, gpu: &Gpu) -> Result<Vec<Dispatch>> {
        let mut ops = Vec::new();
        let words = |bytes: u64| -> Result<u32> {
            if !bytes.is_multiple_of(4) {
                return Err(invalid("expected word-aligned storage"));
            }
            (bytes / 4)
                .try_into()
                .map_err(|_| invalid("guarded operation too large"))
        };
        for cmd in self.commands {
            match cmd {
                Command::Compute(mut items) => ops.append(&mut items),
                Command::Copy(src, a, dst, b, n)
                    if src.usage().contains(Usage::STORAGE)
                        && dst.usage().contains(Usage::STORAGE)
                        && src != dst
                        && a.checked_add(n).is_some_and(|end| end <= src.size())
                        && b.checked_add(n).is_some_and(|end| end <= dst.size()) =>
                {
                    if n > 0 {
                        let n = words(n)?;
                        ops.push(gpu.prepare(
                            &gpu.control_pipelines()?[1],
                            &[n, words(a)?, words(b)?, 0],
                            &[&src, &dst],
                            grid_128(n as usize),
                        )?);
                    }
                }
                Command::Clear(dst) if dst.usage().contains(Usage::STORAGE) => {
                    let n = words(dst.size())?;
                    ops.push(gpu.prepare(
                        &gpu.control_pipelines()?[3],
                        &[n, 0, 0, 0],
                        &[&dst],
                        grid_128(n as usize),
                    )?);
                }
                _ => {
                    return Err(invalid(
                        "guarded loop requires compute and storage commands without nested branches",
                    ));
                }
            }
        }
        Ok(ops)
    }
    // wgpu buffers are consumed on submission. Preparing a new buffer only
    // records bindings. No dispatch runs and no input value is copied here.
    fn record_steps(&self, gpu: &Gpu, steps: usize) -> Option<wgpu::CommandBuffer> {
        // A compute-only replay needs neither a heap-allocated live encoder
        // nor an owned device handle. Keep all steps in one scoped pass.
        if let [Command::Compute(ops)] = self.commands.as_slice() {
            if ops.is_empty() {
                return None;
            }
            let mut encoder = gpu.0.device.create_command_encoder(&Default::default());
            Dispatch::sequence(
                &mut encoder.begin_compute_pass(&Default::default()),
                ops,
                steps,
            );
            return Some(encoder.finish());
        }
        let mut encoder = CommandEncoder::new(gpu);
        self.encode_steps(&mut encoder, steps);
        encoder.finish()
    }

    // Transfers and indirect dispatches also refer to live device buffers.
    // Bound speculative work by encoded operations, including mixed passes.
    pub(super) fn fits_replay_budget(&self, mut remaining: usize) -> bool {
        !self.is_empty()
            && self.commands.iter().all(|cmd| {
                let cost = match cmd {
                    Command::Compute(ops) => ops.len(),
                    Command::Indirect(ops, _) => ops.len(),
                    Command::Copy(..) | Command::Clear(_) => 1,
                };
                let Some(left) = remaining.checked_sub(cost.max(1)) else {
                    return false;
                };
                remaining = left;
                true
            })
    }

    pub(super) fn replay_ahead(&self, gpu: &Gpu) -> Option<ReplayAhead> {
        // Prime only tiny bindings. Longer programs can overlap encoding
        // with execution after the caller starts waiting between replays.
        self.fits_replay_budget(64).then(|| ReplayAhead {
            ready: if self.fits_replay_budget(4) {
                self.record_steps(gpu, 1)
            } else {
                None
            },
            seen: gpu.0.counters.completed.load(Ordering::Acquire),
        })
    }

    // A compute-only replay can issue all iterations in one pass. Keep
    // every dispatch (including in-place writes), avoiding repeated bindings.
    fn encode_steps(&self, enc: &mut CommandEncoder, steps: usize) {
        if let [Command::Compute(ops)] = self.commands.as_slice() {
            if ops.is_empty() {
                return;
            }
            if let CommandEncoder::Live(live) = enc {
                Dispatch::sequence(live.start().pass(), ops, steps);
            } else if steps == 1 {
                enc.compute(ops);
            } else {
                enc.compute((0..steps).flat_map(|_| ops.iter()));
            }
        } else {
            for _ in 0..steps {
                self.encode(enc);
            }
        }
    }
    pub(super) fn encode(&self, enc: &mut CommandEncoder) {
        for cmd in &self.commands {
            match cmd {
                Command::Compute(ops) => enc.compute(ops),
                Command::Indirect(ops, args) => enc.indirect(ops, args),
                Command::Clear(dst) => enc.clear_buffer(dst),
                Command::Copy(src, a, dst, b, n) => enc.copy_buffer_to_buffer(src, *a, dst, *b, *n),
            }
        }
    }
}

// Own only wgpu handles here. A GpuTensor would retain the parent context.
pub(super) struct SubmissionBatch {
    limit: usize,
    count: usize,
    encoder: Option<CommandEncoder>,
    adaptive: Option<Burst>,
    bound: Option<Dispatch>,
    last_index: Option<wgpu::SubmissionIndex>,
}

// Hold pipeline handles only. No user storage or bind groups are retained
// between submissions merely to recognize the next burst.
#[derive(Default)]
struct Burst {
    last: Option<(ComputePipeline, [u32; 2], usize)>,
    repeats: u8,
}

impl Burst {
    const GROUP: usize = 16;

    fn group_size(&mut self, program: &Program, steps: usize) -> usize {
        let [Command::Compute(ops)] = program.commands.as_slice() else {
            *self = Self::default();
            return 1;
        };
        // Keep large dispatches, long replays and mixed transfer programs
        // eager. Each repeat still encodes every dispatch, including writes.
        if !(1..=32).contains(&steps)
            || (steps != 1 && ops.len() != 1)
            || ops.is_empty()
            || ops.len() > 4
            || ops
                .iter()
                .any(|op| op.grid[0].saturating_mul(op.grid[1]) > 128)
        {
            *self = Self::default();
            return 1;
        }
        let first = &ops[0];
        if self
            .last
            .as_ref()
            .is_none_or(|(p, grid, n)| p != &first.pipeline || *grid != first.grid || *n != steps)
        {
            self.last = Some((first.pipeline.clone(), first.grid, steps));
            self.repeats = 1;
            return 1;
        }
        self.repeats = self.repeats.saturating_add(1);
        if self.repeats <= 2 {
            return 1;
        }
        // After two full groups, amortize submissions over a longer run.
        // Bound the total number of dispatches even for multi-step calls.
        let calls = if usize::from(self.repeats) > 2 + 2 * Self::GROUP {
            64
        } else {
            Self::GROUP
        };
        if steps == 1 {
            calls
        } else {
            calls.min(256 / steps)
        }
    }
}

impl std::fmt::Debug for SubmissionBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubmissionBatch")
            .field("limit", &self.limit)
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl SubmissionBatch {
    pub(super) fn automatic() -> Self {
        Self {
            limit: Burst::GROUP,
            count: 0,
            encoder: None,
            adaptive: Some(Burst::default()),
            bound: None,
            last_index: None,
        }
    }

    fn reset_burst(&mut self) {
        if let Some(state) = &mut self.adaptive {
            // Start counting from scratch without releasing and cloning the
            // same pipeline handle on every run() + synchronize() pair.
            // The signature holds no bind group or user buffer.
            state.repeats = 0;
        }
    }

    // Only a single-dispatch program can leave a known binding in a queued
    // pass. Any other program may change the bindings or close the pass.
    fn encode(&mut self, gpu: &Gpu, program: &Program, steps: usize) {
        let encoder = self.encoder.get_or_insert_with(|| CommandEncoder::new(gpu));
        if let [Command::Compute(ops)] = program.commands.as_slice()
            && let [op] = ops.as_slice()
            && let CommandEncoder::Live(live) = encoder
        {
            if op.dispatch(live.start().pass(), self.bound.as_ref(), steps) {
                self.bound = Some(op.clone());
            }
        } else {
            self.bound = None;
            program.encode_steps(encoder, steps);
        }
    }

    fn take_commands(&mut self) -> Option<wgpu::CommandBuffer> {
        let encoder = self.encoder.take()?;
        self.count = 0;
        self.bound = None;
        encoder.finish()
    }

    fn submit<const N: usize>(&mut self, gpu: &Gpu, commands: [wgpu::CommandBuffer; N]) -> u64 {
        self.last_index = gpu.0.queue.submit(commands);
        // The batch mutex serializes every submit on this context. Only the
        // immediate policy (no batch) needs an atomic read-modify-write.
        let count = &gpu.0.counters.submit;
        let through = count.load(Ordering::Relaxed) + 1;
        count.store(through, Ordering::Release);
        through
    }

    fn flush(&mut self, gpu: &Gpu) {
        if let Some(commands) = self.take_commands() {
            self.submit(gpu, [commands]);
        }
    }
}

impl Gpu {
    /// Group up to `size` resident calls into one queue submission. Configure a
    /// fresh device before cloning it or creating tensors. The default detects
    /// bursts of small resident operations automatically. One forces immediate
    /// submission. Larger values set a fixed batch size for all resident calls.
    /// Downloads, synchronization, host overwrites and explicit batches flush prior
    /// work. Call [Gpu::flush] to start a partial group without waiting.
    pub fn with_submission_batch_size(mut self, size: usize) -> Result<Self> {
        if size == 0 {
            return Err(invalid("submission batch size must be positive"));
        }
        self.flush();
        let ctx = Arc::get_mut(&mut self.0)
            .ok_or_else(|| invalid("set submission batch size before sharing the GPU"))?;
        ctx.pending = (size > 1).then(|| {
            Mutex::new(SubmissionBatch {
                limit: size,
                adaptive: None,
                bound: None,
                last_index: None,
                count: 0,
                encoder: None,
            })
        });
        Ok(self)
    }

    /// Submit all completed resident calls on this context without waiting.
    /// Does not close a batch or recording in progress.
    pub fn flush(&self) {
        self.flush_point();
    }

    // Capture both parts while holding the submission lock. An immediate
    // queue has no serialization lock, so it uses a conservative queue wait.
    pub(super) fn flush_point(&self) -> (Option<wgpu::SubmissionIndex>, u64) {
        let count = &self.0.counters.submit;
        if let Some(batch) = &self.0.pending {
            let mut batch = batch.lock().unwrap();
            batch.reset_burst();
            batch.flush(self);
            (batch.last_index.clone(), count.load(Ordering::Relaxed))
        } else {
            (None, count.load(Ordering::Acquire))
        }
    }

    pub(super) fn submit(&self, encoder: CommandEncoder) {
        if let CommandEncoder::Queued(program) = encoder {
            self.append(&program, 1, None);
        } else {
            self.submit_barrier(encoder);
        }
    }

    // A live segment (including decode and readback) must follow all queued
    // producers. Send both command buffers in order in a single submission.
    pub(super) fn submit_barrier(
        &self,
        encoder: CommandEncoder,
    ) -> (Option<wgpu::SubmissionIndex>, u64) {
        self.submit_finished(encoder.finish())
    }

    pub(super) fn submit_finished(
        &self,
        commands: Option<wgpu::CommandBuffer>,
    ) -> (Option<wgpu::SubmissionIndex>, u64) {
        let Some(commands) = commands else {
            return self.flush_point();
        };
        if let Some(batch) = &self.0.pending {
            let mut batch = batch.lock().unwrap();
            batch.reset_burst();
            let through = match batch.take_commands() {
                Some(previous) => batch.submit(self, [previous, commands]),
                None => batch.submit(self, [commands]),
            };
            return (batch.last_index.clone(), through);
        }
        let count = &self.0.counters.submit;
        let before = count.load(Ordering::Acquire);
        let index = self.0.queue.submit([commands]);
        let previous_count = count.fetch_add(1, Ordering::Release);
        if previous_count != before {
            // Another immediate submit raced this one. Do not credit that
            // work to our fence unless the whole queue completes.
            return (None, previous_count + 1);
        }
        (index, previous_count + 1)
    }

    fn append(&self, program: &Program, steps: usize, ahead: Option<&mut ReplayAhead>) {
        if program.is_empty() {
            return;
        }
        let mut batch = self.0.pending.as_ref().unwrap().lock().unwrap();
        let limit = match &mut batch.adaptive {
            Some(burst) => burst.group_size(program, steps),
            None => batch.limit,
        };
        if limit == 1 {
            // A pipeline change ends an adaptive burst. Submit its tail and
            // this consumer together instead of paying two queue round trips.
            if batch.count != 0 {
                batch.encode(self, program, steps);
                batch.flush(self);
                return;
            }
            if let Some(ahead) = ahead {
                let completed = self.0.counters.completed.load(Ordering::Acquire);
                if let Some(cmd) = ahead.take_or_record(self, program) {
                    batch.submit(self, [cmd]);
                    drop(batch);
                    // Only predict a synchronous caller after observing a
                    // completion boundary. Never hold the queue lock while
                    // preparing the following invocation.
                    ahead.prepare_next(self, program, completed, false);
                }
                return;
            }
            if let Some(cmd) = program.record_steps(self, steps) {
                batch.submit(self, [cmd]);
            }
            return;
        }
        batch.encode(self, program, steps);
        batch.count += 1;
        if batch.count >= limit {
            batch.flush(self);
        }
    }

    pub(super) fn play(&self, program: &Program, steps: usize) -> Result<()> {
        if SEGMENT.with_borrow(Option::is_some) {
            return self.play_in_segment(program, steps);
        }
        // A repeated eager call on a drained queue can overlap the next
        // recording with this dispatch. Skip busy streams and never wait
        // for another caller's cache entry. The normal path always works.
        let counters = &self.0.counters;
        let completed = counters.completed.load(Ordering::Acquire);
        if steps == 1
            && completed == counters.submit.load(Ordering::Acquire)
            && program.fits_replay_budget(4)
        {
            let slot = program.cached.get_or_init(|| {
                Mutex::new(ReplayAhead {
                    ready: None,
                    seen: completed,
                })
            });
            if let Ok(mut ahead) = slot.try_lock() {
                return self.play_outside(program, steps, Some(&mut ahead));
            }
        }
        self.play_outside(program, steps, None)
    }

    pub(super) fn play_inner(
        &self,
        program: &Program,
        steps: usize,
        ahead: Option<&mut ReplayAhead>,
    ) -> Result<()> {
        if SEGMENT.with_borrow(Option::is_some) {
            return self.play_in_segment(program, steps);
        }
        self.play_outside(program, steps, ahead)
    }

    fn play_in_segment(&self, program: &Program, steps: usize) -> Result<()> {
        self.record(|enc| {
            if matches!(enc, CommandEncoder::Plan(_)) {
                return Err(invalid("cannot nest replay templates"));
            }
            program.encode_steps(enc, steps);
            Ok(())
        })
    }

    fn play_outside(
        &self,
        program: &Program,
        steps: usize,
        ahead: Option<&mut ReplayAhead>,
    ) -> Result<()> {
        self.ensure_device()?;
        if self.0.pending.is_some() {
            self.append(program, steps, ahead);
        } else if let Some(ahead) = ahead {
            ahead.submit(self, program, false);
        } else {
            self.submit_finished(program.record_steps(self, steps));
        }
        Ok(())
    }
}

// The pass must end before its encoder on both normal and error exits.
pub(super) struct LiveEncoder {
    pass: Option<wgpu::ComputePass<'static>>,
    encoder: wgpu::CommandEncoder,
}

pub(super) enum CommandEncoder {
    Live(Pending),
    Plan(Program),
    Queued(Program),
}

// Identity, flatten and other metadata-only paths can complete an entire
// segment without touching the queue. Allocate a real encoder on first use.
pub(super) struct Pending {
    device: wgpu::Device,
    active: Option<Box<LiveEncoder>>,
    pub(super) batch: bool,
    // Hold reusable outputs until this batch has reached the queue, even
    // if the callback drops all its handles before returning.
    pub(super) batch_leases: storage::BatchLeases,
    // A stream can reuse bindings across chunks. Keep them local so an
    // unsubmitted output cannot be recycled by another thread on this GPU.
    pub(super) points: Option<Arc<storage::OpCache>>,
}

impl Pending {
    #[inline]
    fn start(&mut self) -> &mut LiveEncoder {
        self.active.get_or_insert_with(|| {
            Box::new(LiveEncoder {
                pass: None,
                encoder: self.device.create_command_encoder(&Default::default()),
            })
        })
    }
}

impl LiveEncoder {
    fn pass(&mut self) -> &mut wgpu::ComputePass<'static> {
        self.pass.get_or_insert_with(|| {
            self.encoder
                .begin_compute_pass(&Default::default())
                .forget_lifetime()
        })
    }
}

impl Dispatch {
    fn sequence(pass: &mut wgpu::ComputePass<'_>, ops: &[Self], steps: usize) {
        if let [op] = ops {
            op.dispatch(pass, None, steps);
        } else if steps == 1 {
            Self::dispatch_all(pass, ops.iter());
        } else {
            Self::dispatch_all(pass, (0..steps).flat_map(|_| ops));
        }
    }

    fn dispatch_all<'a>(pass: &mut wgpu::ComputePass<'_>, ops: impl Iterator<Item = &'a Self>) {
        let mut previous = None;
        for op in ops {
            op.dispatch(pass, previous, 1);
            previous = Some(op);
        }
    }

    // Return whether the pass's cached binding changed. A different grid
    // only changes the dispatch dimensions, never the bound resources.
    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        previous: Option<&Self>,
        steps: usize,
    ) -> bool {
        let pipeline_changed = previous.is_none_or(|op| op.pipeline != self.pipeline);
        if pipeline_changed {
            pass.set_pipeline(&self.pipeline);
        }
        let changed = pipeline_changed || previous.is_none_or(|op| op.group != self.group);
        if changed {
            pass.set_bind_group(0, &self.group, &[]);
        }
        for _ in 0..steps {
            pass.dispatch_workgroups(self.grid[0], self.grid[1], 1);
        }
        changed
    }
}

impl CommandEncoder {
    // Timestamps require a live encoder outside a compute pass. Profiling
    // creates a separate capture and never changes recorded replay plans.
    pub(super) fn profiling_encoder(&mut self) -> Result<&mut wgpu::CommandEncoder> {
        let Self::Live(pending) = self else {
            return Err(invalid("profiling requires a live GPU capture"));
        };
        let live = pending.start();
        live.pass = None;
        Ok(&mut live.encoder)
    }
    pub(super) fn standalone(gpu: &Gpu) -> Self {
        if gpu.0.pending.is_some() {
            Self::Queued(Program::default())
        } else {
            Self::new(gpu)
        }
    }
    pub(super) fn new(gpu: &Gpu) -> Self {
        Self::Live(Pending {
            device: gpu.0.device.clone(),
            active: None,
            batch: false,
            batch_leases: Vec::new(),
            points: None,
        })
    }
    pub(super) fn finish(self) -> Option<wgpu::CommandBuffer> {
        let Self::Live(pending) = self else {
            unreachable!("cannot submit a template")
        };
        let encoder = pending.active?;
        drop(encoder.pass);
        Some(encoder.encoder.finish())
    }
    pub(super) fn compute<'a>(&mut self, ops: impl IntoIterator<Item = &'a Dispatch>) {
        match self {
            Self::Live(live) => {
                let mut ops = ops.into_iter().peekable();
                if ops.peek().is_none() {
                    return;
                }
                Dispatch::dispatch_all(live.start().pass(), ops);
            }
            Self::Plan(program) | Self::Queued(program) => {
                if !matches!(program.commands.last(), Some(Command::Compute(_))) {
                    program.commands.push(Command::Compute(Vec::new()));
                }
                let Some(Command::Compute(batch)) = program.commands.last_mut() else {
                    unreachable!()
                };
                batch.extend(ops.into_iter().cloned());
            }
        }
    }
    pub(super) fn indirect(&mut self, ops: &Arc<[Dispatch]>, args: &Buffer) {
        match self {
            Self::Plan(plan) | Self::Queued(plan) => plan
                .commands
                .push(Command::Indirect(Arc::clone(ops), args.clone())),
            Self::Live(live) => {
                // End the writer pass before using its storage output as an
                // indirect argument. The next gate may overwrite that buffer.
                let live = live.start();
                live.pass = None;
                let mut pass = live.encoder.begin_compute_pass(&Default::default());
                for (i, op) in ops.iter().enumerate() {
                    pass.set_pipeline(&op.pipeline);
                    pass.set_bind_group(0, &op.group, &[]);
                    pass.dispatch_workgroups_indirect(args, i as u64 * 12);
                }
            }
        }
    }
    // Scatter targets must also be reset when replaying a recorded computation.
    pub(super) fn clear_buffer(&mut self, dst: &Buffer) {
        match self {
            Self::Live(live) => {
                let live = live.start();
                live.pass = None;
                live.encoder.clear_buffer(dst, 0, None);
            }
            Self::Plan(program) | Self::Queued(program) => {
                program.commands.push(Command::Clear(dst.clone()))
            }
        }
    }
    pub(super) fn copy_buffer_to_buffer(
        &mut self,
        src: &Buffer,
        a: u64,
        dst: &Buffer,
        b: u64,
        n: u64,
    ) {
        match self {
            Self::Live(live) => {
                let live = live.start();
                live.pass = None;
                live.encoder.copy_buffer_to_buffer(src, a, dst, b, n);
            }
            Self::Plan(program) | Self::Queued(program) => {
                program
                    .commands
                    .push(Command::Copy(src.clone(), a, dst.clone(), b, n))
            }
        }
    }
}

impl Gpu {
    /// Submit a device-only expression as one command buffer. The result stays
    /// on this GPU. Keep host reads and stateful side effects outside the closure.
    pub fn compute(&self, run: impl FnOnce() -> Result<GpuTensor>) -> Result<GpuTensor> {
        let (encoder, result) = self.capture_tensor(run)?;
        self.submit(encoder);
        Ok(result)
    }

    pub(super) fn capture_tensor(
        &self,
        run: impl FnOnce() -> Result<GpuTensor>,
    ) -> Result<(CommandEncoder, GpuTensor)> {
        let (encoder, output) = self.capture(run)?;
        self.check(&output)?;
        Ok((encoder, output))
    }

    pub(super) fn trace<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<(Program, T)> {
        struct Restore(Option<(Gpu, CommandEncoder)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SEGMENT.set(self.0.take());
            }
        }
        let plan = CommandEncoder::Plan(Program::default());
        let _restore = Restore(SEGMENT.replace(Some((self.clone(), plan))));
        let value = run()?;
        let Some((_, CommandEncoder::Plan(program))) = SEGMENT.take() else {
            unreachable!()
        };
        Ok((program, value))
    }
}

impl GpuTensor {
    pub(super) fn write_slot(&self, input: &Tensor) -> Result<()> {
        readback::write_slot(self, input)
    }
}

/// A fixed GPU program with reusable intermediate storage. Use snapshot to
/// preserve individual results, or consume the binding to take all outputs.
#[derive(Debug)]
pub struct BoundCompute {
    slots: Vec<GpuTensor>,
    replay: GpuReplay<Vec<GpuTensor>>,
    ready: bool,
}

impl Gpu {
    /// Record tensor operations and explicit VJPs once, using resident inputs.
    /// Rust control flow runs once during recording. Use device operations for
    /// data-dependent choices. Host reads and nested captures are unsupported.
    pub fn bind_compute(
        &self,
        build: impl FnOnce() -> Result<Vec<GpuTensor>>,
    ) -> Result<BoundCompute> {
        let replay = self.bind_replay(build)?;
        if replay.outputs.is_empty() {
            return Err(invalid("compute binding needs device commands and outputs"));
        }
        for out in &replay.outputs {
            self.check(out)?;
        }
        Ok(BoundCompute {
            slots: vec![],
            replay,
            ready: false,
        })
    }

    /// Upload initial F32 inputs once. Later write_input calls replace selected
    /// inputs without rebuilding the program or re-uploading fixed parameters.
    pub fn bind_compute_host(
        &self,
        inputs: &[&Tensor],
        build: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<BoundCompute> {
        let slots = inputs
            .iter()
            .map(|v| self.upload(v))
            .collect::<Result<Vec<_>>>()?;
        let mut binding = self.bind_compute(|| build(&slots))?;
        binding.slots = slots;
        Ok(binding)
    }
}

impl BoundCompute {
    pub fn write_input(&mut self, index: usize, value: &Tensor) -> Result<()> {
        self.slots
            .get(index)
            .ok_or_else(|| invalid("unknown host input slot"))?
            .write_slot(value)?;
        self.ready = false;
        Ok(())
    }

    pub fn output_shape(&self, index: usize) -> Result<&[usize]> {
        self.replay
            .outputs
            .get(index)
            .map(GpuTensor::shape)
            .ok_or_else(|| invalid("unknown compute output"))
    }

    pub fn replay(&mut self) -> Result<()> {
        self.replay_steps(1, &[])
    }

    /// Stage a command buffer for the next [Self::replay_and_wait] or
    /// [Self::replay_fenced]. Inputs may still be changed with [Self::write_input].
    pub fn prepare_next(&mut self) -> Result<()> {
        self.replay.prepare_next()
    }

    /// Submit prior pending work and this call together, then wait once.
    /// The outputs stay resident. Use [Self::snapshot] to retain one.
    pub fn replay_and_wait(&mut self) -> Result<()> {
        self.replay.run_and_wait()?;
        self.ready = true;
        Ok(())
    }

    /// Submit one replay and return its completion point without blocking.
    /// The fence tracks execution, while subsequent replays reuse the outputs.
    pub fn replay_fenced(&mut self) -> Result<GpuFence> {
        let (_, fence) = self.replay.run_fenced()?;
        self.ready = true;
        Ok(fence)
    }

    /// Submit a fixed number of steps together. Each (output, input slot) pair
    /// carries a state to the next step, including the next call. This performs
    /// no implicit differentiation across steps.
    pub fn replay_steps(&mut self, steps: usize, feedback: &[(usize, usize)]) -> Result<()> {
        if steps == 0 {
            return Err(invalid("expected at least one step"));
        }
        for (pos, &(output, input)) in feedback.iter().enumerate() {
            let dst = self
                .slots
                .get(input)
                .ok_or_else(|| invalid("unknown feedback input slot"))?;
            let src = self
                .replay
                .outputs
                .get(output)
                .ok_or_else(|| invalid("unknown feedback output"))?;
            if src.shape() != dst.shape() || src.tokens.is_some() {
                return Err(Error::InvalidShape(
                    "feedback requires a matching F32 input slot".into(),
                ));
            }
            if feedback[..pos].iter().any(|&(_, i)| i == input)
                || self.replay.outputs.iter().any(|v| v.buffer == dst.buffer)
            {
                return Err(invalid(
                    "feedback targets must be distinct and not alias outputs",
                ));
            }
        }

        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot replay a compute binding during recording"));
        }
        if feedback.is_empty() {
            self.replay.run_steps(steps)?;
        } else {
            self.replay.gpu.record(|enc| {
                for _ in 0..steps {
                    self.replay.program.encode(enc);
                    for &(output, input) in feedback {
                        self.slots[input].copy_from(enc, &self.replay.outputs[output].buffer);
                    }
                }
                Ok(())
            })?;
        }
        self.ready = true;
        Ok(())
    }

    fn check_ready(&self) -> Result<()> {
        if !self.ready {
            return Err(invalid(
                "replay the program after binding or replacing inputs",
            ));
        }
        Ok(())
    }

    pub fn snapshot(&self, index: usize) -> Result<GpuTensor> {
        self.check_ready()?;
        let shape = self.output_shape(index)?;
        let mut copy = self.replay.gpu.allocate(shape)?;
        let src = &self.replay.outputs[index];
        copy.tokens = src.tokens;
        self.replay.gpu.record(|enc| {
            copy.copy_from(enc, &src.buffer);
            Ok(copy)
        })
    }

    pub fn into_outputs(self) -> Result<Vec<GpuTensor>> {
        self.check_ready()?;
        Ok(self.replay.outputs)
    }
}

/// A typed command stream with reusable storage and fixed buffer bindings.
/// Outputs refer to the same storage on each call. Copy any values you need
/// to retain, and rebind if an operation replaces a parameter buffer.
#[derive(Debug)]
pub struct GpuReplay<T> {
    gpu: Gpu,
    program: Program,
    outputs: T,
    ahead: Option<ReplayAhead>,
    group: RepeatedSteps,
    prepared: Option<wgpu::CommandBuffer>,
}

// Keep at most one additional command for a recurring synchronous group.
// An alternating step count should not trigger speculative encoding.
#[derive(Debug, Default)]
struct RepeatedSteps {
    steps: usize,
    ready: Option<wgpu::CommandBuffer>,
}

impl RepeatedSteps {
    fn take_single(&mut self) -> Option<wgpu::CommandBuffer> {
        if self.steps == 1 {
            self.ready.take()
        } else {
            None
        }
    }
}

#[derive(Debug)]
pub(super) struct ReplayAhead {
    ready: Option<wgpu::CommandBuffer>,
    seen: u64,
}

impl ReplayAhead {
    // If earlier calls are still in an open pass, append this step to that
    // pass and keep the prepared command for the next call. A shared write
    // must be encoded exactly once, even when the caller requests a fence.
    fn submit(
        &mut self,
        gpu: &Gpu,
        program: &Program,
        waiting: bool,
    ) -> (Option<wgpu::SubmissionIndex>, u64) {
        let counters = &gpu.0.counters;
        let completed = counters.completed.load(Ordering::Acquire);
        let point = if let Some(pending) = &gpu.0.pending
            && let Some(cmd) = self.ready.take()
        {
            let mut batch = pending.lock().unwrap();
            batch.reset_burst();
            if batch.count != 0 {
                self.ready = Some(cmd);
                batch.encode(gpu, program, 1);
                batch.flush(gpu);
                return (
                    batch.last_index.clone(),
                    counters.submit.load(Ordering::Relaxed),
                );
            }
            let through = batch.submit(gpu, [cmd]);
            (batch.last_index.clone(), through)
        } else {
            gpu.submit_finished(self.take_or_record(gpu, program))
        };
        self.prepare_next(gpu, program, completed, waiting);
        point
    }

    fn prepare_next(&mut self, gpu: &Gpu, program: &Program, completed: u64, waiting: bool) {
        if waiting || completed != self.seen {
            self.ready = program.record_steps(gpu, 1);
            self.seen = completed;
        }
    }

    fn take_or_record(&mut self, gpu: &Gpu, program: &Program) -> Option<wgpu::CommandBuffer> {
        self.ready.take().or_else(|| program.record_steps(gpu, 1))
    }
}

impl Gpu {
    // A reusable template or an abortable batch cannot commit a host-side
    // Adam step counter. A one-shot capture for train_batch remains valid.
    pub(super) fn check_adam_recording() -> Result<()> {
        if SEGMENT.with_borrow(|slot| {
            matches!(
                slot,
                Some((
                    _,
                    CommandEncoder::Plan(_) | CommandEncoder::Live(Pending { batch: true, .. })
                ))
            )
        }) {
            return Err(invalid(
                "Adam updates require a separate call outside batch, stream and replay",
            ));
        }
        Ok(())
    }

    /// Batch resident work into one submission. The closure runs once.
    /// Host readbacks and optimizer updates with their own capture are not
    /// allowed. An error discards pending commands.
    pub fn batch<T>(&self, build: impl FnOnce() -> Result<T>) -> Result<T> {
        if SEGMENT.with_borrow(Option::is_some) {
            return self.segment(build);
        }
        let (encoder, value, _leases) = self.capture_batch(build)?;
        self.submit(encoder);
        Ok(value)
    }

    /// Run a one-off batch and wait for its submission without reading back
    /// the results. Previously queued operations run first. Unlike [Self::batch],
    /// this completion boundary cannot be nested in a recording or another batch.
    /// For repeated work with fixed bindings, prefer [GpuReplay::run_and_wait].
    pub fn batch_and_wait<T>(&self, build: impl FnOnce() -> Result<T>) -> Result<T> {
        let (encoder, value, leases) = self.capture_batch(build)?;
        let (index, through) = self.submit_barrier(encoder);
        drop(leases);
        self.wait_submitted(index, through)?;
        Ok(value)
    }

    /// Submit a one-off batch and return its outputs and completion point.
    /// Unlike a separate call to [Gpu::fence], this captures the point during
    /// submission. Other work can be queued before [GpuFence::wait]. Under
    /// concurrent immediate submissions, a wait can include later queue work.
    /// Outputs still refer to live GPU storage. Cannot be nested.
    pub fn batch_fenced<T>(&self, build: impl FnOnce() -> Result<T>) -> Result<(T, GpuFence)> {
        let (encoder, value, _leases) = self.capture_batch(build)?;
        let (index, through) = self.submit_barrier(encoder);
        Ok((
            value,
            GpuFence {
                gpu: self.clone(),
                index,
                through,
            },
        ))
    }

    fn capture_batch<T>(
        &self,
        build: impl FnOnce() -> Result<T>,
    ) -> Result<(CommandEncoder, T, storage::BatchLeases)> {
        let mut encoder = CommandEncoder::new(self);
        if let CommandEncoder::Live(pending) = &mut encoder {
            pending.batch = true;
        }
        let (mut encoder, value) = self.capture_with(encoder, build)?;
        let CommandEncoder::Live(pending) = &mut encoder else {
            unreachable!()
        };
        let leases = std::mem::take(&mut pending.batch_leases);
        Ok((encoder, value, leases))
    }

    /// Execute a Rust loop over resident operations, submitting up to
    /// `per_submit` iterations together. Each iteration can choose different
    /// operations, shapes or replays. No recording or warm-up run is required.
    ///
    /// As in [Gpu::batch], read results outside the callback. On failure the
    /// current chunk is discarded. Earlier chunks have already been submitted.
    /// This does not undo changes to host variables made by the callback.
    pub fn stream(
        &self,
        steps: usize,
        per_submit: usize,
        mut step: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if per_submit == 0 || SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid(
                "stream requires a positive chunk size outside recording",
            ));
        }
        let points = Arc::new(storage::OpCache::default());
        for start in (0..steps).step_by(per_submit) {
            self.batch(|| {
                self.record(|encoder| {
                    let CommandEncoder::Live(pending) = encoder else {
                        unreachable!()
                    };
                    pending.points = Some(points.clone());
                    Ok(())
                })?;
                for i in start..start.saturating_add(per_submit).min(steps) {
                    step(i)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Bind a resident computation once, including a typed F32 or F64 VJP.
    /// The closure builds commands, it is not called during replay. Use
    /// copy_ to change input values without replacing their buffers.
    pub fn bind_replay<T>(&self, build: impl FnOnce() -> Result<T>) -> Result<GpuReplay<T>> {
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot nest replay bindings"));
        }
        let (program, outputs) = self.trace(build)?;
        if program.is_empty() {
            return Err(invalid("replay requires device work"));
        }
        Ok(GpuReplay {
            gpu: self.clone(),
            ahead: program.replay_ahead(self),
            group: RepeatedSteps::default(),
            prepared: None,
            program,
            outputs,
        })
    }
}
impl<T> GpuReplay<T> {
    /// Stage one command buffer for the next single-step [Self::run_and_wait]
    /// or [Self::run_fenced]. Calling this twice is a no-op. No work is
    /// submitted and the command reads live buffer contents at execution.
    ///
    /// Use host idle time before latency-sensitive submissions. Staging does
    /// not speculate on a following invocation. Enqueues and multi-step calls
    /// do not consume the staged command.
    pub fn prepare_next(&mut self) -> Result<()> {
        self.gpu.ensure_device()?;
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot prepare replay inside a batch or recording"));
        }
        if self.prepared.is_none() {
            self.prepared = self
                .ahead
                .as_mut()
                .and_then(|a| a.ready.take())
                .or_else(|| self.group.take_single())
                .or_else(|| self.program.record_steps(&self.gpu, 1));
        }
        Ok(())
    }

    /// Execute once and borrow the resident outputs.
    pub fn run(&mut self) -> Result<&T> {
        self.run_steps(1)
    }
    /// Run once and wait for completion without downloading any output.
    /// Pending work and this run share a single queue submission. For a
    /// sequence of independent operations prefer [Self::run] and one final
    /// [Gpu::synchronize] instead of waiting between calls.
    pub fn run_and_wait(&mut self) -> Result<&T> {
        self.run_steps_and_wait(1)
    }

    /// Dispatch all `steps` in order and wait once, without a readback.
    /// Each step sees any writes to shared buffers from previous steps.
    /// The step count must be positive. Only the last outputs are retained.
    pub fn run_steps_and_wait(&mut self, steps: usize) -> Result<&T> {
        let (index, through) = self.submit_steps(steps, true)?;
        self.gpu.wait_submitted(index, through)?;
        Ok(&self.outputs)
    }

    /// Submit this replay and prior pending work without waiting. The fence
    /// tracks this submission, even if the device receives more work. The
    /// outputs still share storage with subsequent replays.
    pub fn run_fenced(&mut self) -> Result<(&T, GpuFence)> {
        self.run_steps_fenced(1)
    }

    /// Submit a positive number of replays and return one completion point.
    /// As with [Self::run_fenced], this does not snapshot the output buffers.
    pub fn run_steps_fenced(&mut self, steps: usize) -> Result<(&T, GpuFence)> {
        let (index, through) = self.submit_steps(steps, false)?;
        Ok((
            &self.outputs,
            GpuFence {
                gpu: self.gpu.clone(),
                index,
                through,
            },
        ))
    }

    fn submit_steps(
        &mut self,
        steps: usize,
        synchronous: bool,
    ) -> Result<(Option<wgpu::SubmissionIndex>, u64)> {
        self.gpu.ensure_device()?;
        if steps == 0 {
            return Err(invalid("expected a positive replay count"));
        }
        if SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot submit replay inside a batch or recording"));
        }
        if steps == 1 {
            if let Some(prepared) = self.prepared.take() {
                return Ok(self.gpu.submit_finished(Some(prepared)));
            }
            if let Some(ahead) = self.ahead.as_mut() {
                return Ok(ahead.submit(&self.gpu, &self.program, synchronous));
            }
        }
        // Single-step plans above the eager budget and repeated groups
        // overlap encoding only after observing the same count twice.
        // Bound the extra buffer and never speculate on async submissions.
        let record = || self.program.record_steps(&self.gpu, steps);
        if !synchronous || !self.program.fits_replay_budget(128 / steps) {
            return Ok(self.gpu.submit_finished(record()));
        }
        if self.group.steps != steps {
            self.group = RepeatedSteps { steps, ready: None };
            return Ok(self.gpu.submit_finished(record()));
        }
        let cmd = self.group.ready.take().or_else(record);
        let point = self.gpu.submit_finished(cmd);
        self.group.ready = record();
        Ok(point)
    }

    /// Execute the recorded commands repeatedly in one submission or append them
    /// to an enclosing batch or stream. Ordinary outputs are overwritten.
    /// No implicit feedback or gradient accumulation.
    pub fn run_steps(&mut self, n: usize) -> Result<&T> {
        self.enqueue(n)
    }

    /// Append this replay to an enclosing [Gpu::batch], or use the device
    /// submission policy outside a batch. Commands are ordered, including shared writes.
    /// Returned handles alias the recorded outputs. Read them after the batch.
    pub fn enqueue(&mut self, n: usize) -> Result<&T> {
        if n == 0 {
            return Err(invalid("expected a positive replay count"));
        }
        let ahead = if n == 1 { self.ahead.as_mut() } else { None };
        self.gpu.play_inner(&self.program, n, ahead)?;
        Ok(&self.outputs)
    }
}

impl<T: cable::CableTensor> GpuReplay<T> {
    /// Replay and request an owned CPU snapshot in one submission. The next
    /// run can reuse the device output before the CPU consumes this snapshot.
    pub fn run_to_cpu_async(&mut self) -> Result<GpuReadback> {
        self.gpu.clone().compute_host_async(|| self.run().cloned())
    }

    /// Replay and read the result with a single queue submission and wait.
    pub fn run_to_cpu(&mut self) -> Result<Tensor> {
        self.run_to_cpu_async()?.wait()
    }
}
