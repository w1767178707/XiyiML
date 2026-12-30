use super::{GpuTensor, GpuTensor64, invalid};
use std::sync::Arc;
use xiyiml::{
    Result,
    nn::control_flow::{LoopState, Predicate},
};

macro_rules! impl_control_flow {
    ($ty:ty) => {
        impl LoopTensor for $ty {
            fn sum_with(&self, rhs: &Self) -> Result<Self> {
                self.add(rhs)
            }
            fn edit_pad(&self, widths: &[isize], grad: Option<&Self>) -> Result<Self> {
                let mode = xiyiml::nn::PaddingMode::Constant(0.);
                match grad {
                    None => self.pad(widths, mode),
                    Some(t) => self.pad_vjp(widths, mode, t),
                }
            }
        }
        impl Predicate for $ty {
            fn resolve(&self) -> Result<bool> {
                if self.numel() != 1 || self.tokens.is_some() {
                    return Err(invalid(
                        "a device predicate requires a single floating point value",
                    ));
                }
                self.to_cpu()?.resolve()
            }
        }

        impl LoopState for $ty {
            fn compatible(&self, next: &Self) -> bool {
                Arc::ptr_eq(&self.gpu.0, &next.gpu.0)
                    && self.shape() == next.shape()
                    && self.tokens.is_none()
                    && next.tokens.is_none()
            }
        }
    };
}
impl_control_flow!(GpuTensor);
impl_control_flow!(GpuTensor64);

use super::{Buffer, CommandEncoder, ComputePipeline, Dispatch, Gpu, InplaceMode, Usage, grid_128};
use crate::cable::CableTensor;

/// A pending device-side branch or loop. The status is separate from the
/// tensor results so consumers on the device need no intermediate readback.
#[derive(Debug)]
pub struct DeviceRun<T> {
    outputs: Vec<T>,
    status: GpuTensor,
}

impl<T> DeviceRun<T> {
    /// Intermediate values for further device work. Check the status before
    /// accepting these results or committing changes based on them.
    pub fn pending_outputs(&self) -> &[T] {
        &self.outputs
    }

    pub(crate) fn status_buffer(&self) -> &Buffer {
        &self.status.buffer
    }

    pub(crate) fn read_status(
        &self,
        encode: impl FnOnce(&mut CommandEncoder),
    ) -> Result<(usize, bool)> {
        self.status.gpu.readback(
            8,
            |enc, dst| {
                encode(enc);
                enc.copy_buffer_to_buffer(self.status_buffer(), 0, dst, 0, 8)
            },
            |bytes| {
                let words = bytemuck::try_cast_slice::<u8, u32>(bytes).map_err(super::backend)?;
                match words {
                    [steps, 0 | 1] => Ok((*steps as usize, false)),
                    [_, 2] => Err(invalid("device predicate must equal zero or one")),
                    [steps, 3] => Ok((*steps as usize, true)),
                    _ => Err(invalid("invalid device control flow status")),
                }
            },
        )
    }

    /// Synchronize once for the two status words. A conditional counts as one
    /// step. An exhausted loop is an error even though partial values exist.
    pub fn steps(&self) -> Result<usize> {
        let (count, active) = self.read_status(|_| {})?;
        if active {
            return Err(invalid("device loop exceeded the step limit"));
        }
        Ok(count)
    }

    /// Validate the final condition, returning resident tensors and step count.
    pub fn finish(self) -> Result<(Vec<T>, usize)> {
        let n = self.steps()?;
        Ok((self.outputs, n))
    }
}

struct Branch {
    ops: Arc<[Dispatch]>,
    args: Buffer,
    gate: Dispatch,
    limit: Option<Dispatch>,
}

impl Branch {
    fn encode(&self, enc: &mut CommandEncoder) {
        self.gate.encode(enc);
        if !self.ops.is_empty() {
            enc.indirect(&self.ops, &self.args);
        }
    }
}

/// An interruptible, device-resident inference loop. Only the two status
/// words are read back per block. Drop between blocks to stop without
/// evaluating further steps. No partial output is exposed as a final result.
pub struct DeviceLoopSession<T> {
    commands: LoopCommands<T>,
    initial: Vec<T>,
    schedule: DeviceLoop,
    steps: usize,
    status: LoopStatus,
}

#[derive(Debug)]
enum LoopStatus {
    Ready(usize),
    Finished,
    Failed,
}

impl<T> std::fmt::Debug for DeviceLoopSession<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceLoopSession")
            .field("steps", &self.steps)
            .field("status", &self.status)
            .field("schedule", &self.schedule)
            .finish_non_exhaustive()
    }
}

impl<T: CableTensor> DeviceLoopSession<T> {
    /// Iterations completed in validated blocks. No GPU access.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Execute up to one block. Returns true once the predicate is false.
    /// Calling this again after completion performs no work. An execution
    /// error invalidates the session rather than retrying a partial block.
    pub fn advance(&mut self) -> Result<bool> {
        let bound = match self.status {
            LoopStatus::Finished => return Ok(true),
            LoopStatus::Failed => return Err(invalid("device loop session previously failed")),
            LoopStatus::Ready(n) => n,
        };
        if crate::SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot advance a device loop during GPU capture"));
        }
        self.status = LoopStatus::Failed;
        // This copy is submitted before the handles are released, so it
        // cannot outlive an operation-cache lease, even on a failed block.
        let initial = std::mem::take(&mut self.initial);
        let first = (!initial.is_empty()).then(|| initial.iter().map(T::readback_buffer));
        let (count, active) = self.commands.run.read_status(|enc| {
            self.commands.encode(enc, first, bound);
        })?;
        self.steps = self
            .steps
            .checked_add(count)
            .ok_or_else(|| invalid("loop iteration count overflow"))?;
        if active {
            let next = self.schedule.block_size(self.steps)?;
            if next == 0 {
                return Err(invalid("device loop exceeded the step limit"));
            }
            self.status = LoopStatus::Ready(next);
        } else {
            self.status = LoopStatus::Finished;
        }
        Ok(!active)
    }

    /// Run the remaining blocks and return final states and total iterations.
    /// Without a schedule limit the caller must ensure termination.
    pub fn finish(mut self) -> Result<(Vec<T>, usize)> {
        while !self.advance()? {}
        Ok((self.commands.run.outputs, self.steps))
    }
}

const REPLAY_STEPS: usize = 32;

// Hold one iteration's commands and storage regardless of the block size.
struct LoopCommands<T> {
    run: DeviceRun<T>,
    test: Branch,
    body: Branch,
    nested: Vec<(Branch, Arc<[Dispatch]>, Buffer)>,
    resets: Vec<Dispatch>,
}

impl<T: CableTensor> LoopCommands<T> {
    fn encode<'a>(
        &self,
        enc: &mut CommandEncoder,
        initial: Option<impl Iterator<Item = &'a Buffer>>,
        steps: usize,
    ) {
        enc.clear_buffer(self.run.status_buffer());
        if let Some(initial) = initial {
            for (src, dst) in initial.zip(&self.run.outputs) {
                enc.copy_buffer_to_buffer(src, 0, dst.buffer(), 0, src.size());
            }
            self.test.encode(enc);
        }
        // On continuation the previous limit check left both the predicate
        // and any per-lane mask live. No state copies or retest are needed.
        for _ in 0..steps {
            enc.compute(&self.resets);
            for (gate, ops, args) in &self.nested {
                gate.encode(enc);
                enc.indirect(ops, args);
            }
            self.body.encode(enc);
            self.test.encode(enc);
        }
        let first = self.nested.first().map_or(&self.body, |part| &part.0);
        first.limit.as_ref().expect("loop limit check").encode(enc);
    }
}

impl Gpu {
    pub(super) fn control_pipelines(&self) -> Result<&[ComputePipeline; 7]> {
        self.cached_program(
            &self.0.branches,
            [
                "gate",
                "copy_values",
                "less",
                "clear_values",
                "route_select",
                "route_split",
                "active_lanes",
            ],
            &[],
            include_str!("control_flow.wgsl"),
        )
    }

    fn branch<T: CableTensor>(
        &self,
        mut ops: Vec<Dispatch>,
        predicate: &T,
        status: &GpuTensor,
        copies: &[(&T, &T)],
        (mode, step): (u32, u32),
    ) -> Result<Branch> {
        predicate.check(self)?;
        if predicate.numel() != 1 || predicate.token_info().is_some() {
            return Err(invalid("expected one floating device predicate"));
        }
        let kernels = self.control_pipelines()?;
        for &(src, dst) in copies {
            src.check(self)?;
            if src.token_info().is_some() || src.shape() != dst.shape() {
                return Err(invalid("device branch output shape or dtype changed"));
            }
            let n = src.buffer().size() as usize / 4;
            ops.push(self.prepare(
                &kernels[1],
                &[n as u32, 0, 0, 0],
                &[src.buffer(), dst.buffer()],
                grid_128(n),
            )?);
        }
        let grids = ops.iter().flat_map(|d| d.grid).collect::<Vec<_>>();
        let metadata = self.init(
            if grids.is_empty() { &[1, 1] } else { &grids },
            Usage::STORAGE,
        );
        let args = self.0.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("control flow dispatch dimensions"),
            size: self.bytes(&[ops.len().max(1), 3])?,
            usage: Usage::STORAGE | Usage::INDIRECT,
            mapped_at_creation: false,
        });
        let gate = |action| {
            self.prepare(
                &kernels[0],
                &[ops.len() as u32, action, 1 + u32::from(T::DOUBLE), step],
                &[predicate.buffer(), &status.buffer, &metadata, &args],
                [1, 1],
            )
        };
        let prepared = gate(mode)?;
        let limit = (mode == 3).then(|| gate(4)).transpose()?;
        Ok(Branch {
            ops: ops.into(),
            args,
            gate: prepared,
            limit,
        })
    }

    /// Trace two compute expressions once. At execution only the chosen
    /// expression receives workgroups. Both branches must return the same shape.
    pub fn device_cond<T: CableTensor>(
        &self,
        predicate: &T,
        when_true: impl FnOnce() -> Result<T>,
        when_false: impl FnOnce() -> Result<T>,
    ) -> Result<DeviceRun<T>> {
        let (yes, y) = self.trace(when_true)?;
        let (no, n) = self.trace(when_false)?;
        let status = self.allocate(&[2])?;
        let output = T::allocate(self, y.shape())?;
        let yes = self.branch(
            yes.guarded(self)?,
            predicate,
            &status,
            &[(&y, &output)],
            (1, 0),
        )?;
        let no = self.branch(
            no.guarded(self)?,
            predicate,
            &status,
            &[(&n, &output)],
            (2, 0),
        )?;
        self.record(|enc| {
            enc.clear_buffer(&status.buffer);
            yes.encode(enc);
            no.encode(enc);
            Ok(())
        })?;
        Ok(DeviceRun {
            outputs: vec![output],
            status,
        })
    }

    /// Run a fixed-shape loop until its device predicate is false. The same
    /// block of 32 guarded iterations is replayed as needed. There is no
    /// global step limit, so ensure the condition eventually becomes false.
    /// Use [Self::device_until_with] to change the block size or set a limit.
    pub fn device_until<T: CableTensor>(
        &self,
        initial: &[&T],
        condition: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        self.device_until_with(initial, DeviceLoop::chunked(REPLAY_STEPS), condition, body)
    }

    /// Like [Self::device_until] with a [DeviceLoop] scheduling policy. Each
    /// block reads 8 bytes once. Larger blocks reduce waits at the cost of
    /// encoding more commands, including guarded steps after termination.
    /// Both pure device callbacks are traced just once. State and predicates
    /// stay on the device across blocks, including a shorter final block.
    pub fn device_until_with<T: CableTensor>(
        &self,
        initial: &[&T],
        schedule: impl Into<DeviceLoop>,
        condition: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        self.bind_device_loop(initial, schedule, condition, body)?
            .finish()
    }

    /// Record a fixed-shape device loop once. Advance one guarded block
    /// at a time, pause between blocks or drop the session to cancel it.
    /// The initial buffers are read on the first advance. Use pure,
    /// compute-only closures as in [Self::device_until_with]. Keep captured
    /// parameters stable between blocks. The next predicate is already known.
    pub fn bind_device_loop<T: CableTensor>(
        &self,
        initial: &[&T],
        schedule: impl Into<DeviceLoop>,
        condition: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<DeviceLoopSession<T>> {
        let schedule = schedule.into();
        let first = schedule.block_size(0)?;
        Ok(DeviceLoopSession {
            commands: self.prepare_while(initial, condition, body)?,
            initial: initial.iter().copied().cloned().collect(),
            schedule,
            steps: 0,
            status: LoopStatus::Ready(first),
        })
    }

    /// Eager loop for shape-changing state, with optional iteration limit.
    /// A host boolean needs no transfer. Device predicates synchronize here.
    pub fn dynamic_while<T: CableTensor, P: Predicate>(
        &self,
        initial: &[&T],
        limit: Option<usize>,
        mut condition: impl FnMut(usize, &[T]) -> Result<P>,
        mut body: impl FnMut(usize, &[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        let mut state = initial.iter().copied().cloned().collect::<Vec<_>>();
        let mut steps = 0usize;
        loop {
            validate_state(self, initial.len(), &state)?;
            if !condition(steps, &state)?.resolve()? {
                return Ok((state, steps));
            }
            if limit == Some(steps) {
                return Err(invalid("dynamic loop exceeded the step limit"));
            }
            state = self.segment(|| body(steps, &state))?;
            steps = steps
                .checked_add(1)
                .ok_or_else(|| invalid("loop iteration count overflow"))?;
        }
    }

    /// Record the predicate and body once, then use indirect dispatches to
    /// disable both after the first false condition. No per-step host reads.
    /// The host records O(max_steps) commands. Use pure, compute-only closures.
    /// State shapes are invariant and the initial buffers remain untouched.
    pub fn device_while<T: CableTensor>(
        &self,
        initial: &[&T],
        max_steps: usize,
        condition: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<DeviceRun<T>> {
        if max_steps > u32::MAX as usize {
            return Err(invalid("expected a representable step count"));
        }
        let commands = self.prepare_while(initial, condition, body)?;
        self.record(|enc| {
            // A captured command can outlive its source tensor.
            commands.encode(enc, Some(initial.iter().map(|x| x.buffer())), max_steps);
            Ok(())
        })?;
        Ok(commands.run)
    }

    fn prepare_while<T: CableTensor>(
        &self,
        initial: &[&T],
        condition: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<LoopCommands<T>> {
        if initial.is_empty() {
            return Err(invalid("expected nonempty loop state"));
        }
        let isolated = self.with_inplace_mode(InplaceMode::Isolated);
        let state = initial
            .iter()
            .map(|x| {
                x.check(self)?;
                if x.token_info().is_some() {
                    return Err(invalid("expected floating loop state"));
                }
                T::allocate(&isolated, x.shape())
            })
            .collect::<Result<Vec<_>>>()?;
        let status = self.allocate(&[2])?;
        let (test, pred) = self.trace(|| condition(&state))?;
        let (mut body, next) = self.trace(|| body(&state))?;
        if next.len() != state.len() {
            return Err(invalid("loop state count changed"));
        }
        let test = self.branch(test.guarded(self)?, &pred, &status, &[], (0, 0))?;
        // A body can return a view of any old slot, including a swap.
        // Stage only such references before publishing any next-state value.
        let mut pending = Vec::new();
        let mut staged = Vec::new();
        for src in &next {
            if state.iter().any(|x| x.buffer() == src.buffer()) {
                let snapshot = T::allocate(self, src.shape())?;
                pending.push((src, snapshot));
                staged.push(pending.last().unwrap().1.clone());
            } else {
                staged.push(src.clone());
            }
        }
        let copies = pending
            .iter()
            .map(|(a, b)| (*a, b))
            .chain(staged.iter().zip(&state))
            .collect::<Vec<_>>();
        // A nested gate computes its grids as part of the guarded parent
        // commands. Clear each grid before the parent step so skipped gates
        // cannot leave behind nonzero work from the preceding iteration.
        // Only the first segment tests and increments the parent counter.
        let mut nested = Vec::new();
        // wgpu hashes a buffer by its stable handle identity. No contents or
        // mapping state participate in equality, even while the device writes.
        #[allow(clippy::mutable_key_type)]
        let mut resets = std::collections::HashMap::new();
        let mut mode = (3, 0);
        for (prefix, ops, args) in body.split_branches() {
            if let std::collections::hash_map::Entry::Vacant(entry) = resets.entry(args.clone()) {
                let n = args.size() as usize / 4;
                entry.insert(self.prepare(
                    &self.control_pipelines()?[3],
                    &[n as u32, 0, 0, 0],
                    &[&args],
                    grid_128(n),
                )?);
            }
            nested.push((
                self.branch(prefix.guarded(self)?, &pred, &status, &[], mode)?,
                ops,
                args,
            ));
            mode = (0, 0);
        }
        let body = self.branch(body.guarded(self)?, &pred, &status, &copies, mode)?;
        Ok(LoopCommands {
            run: DeviceRun {
                outputs: state,
                status,
            },
            test,
            body,
            nested,
            resets: resets.into_values().collect(),
        })
    }
}

macro_rules! scalar_compare {
    ($ty:ty,$num:ty) => {
        impl $ty {
            /// Device-side scalar comparison yielding a zero or one tensor.
            pub fn lt_scalar(&self, threshold: $num) -> Result<Self> {
                if self.numel() != 1 || self.tokens.is_some() || threshold.is_nan() {
                    return Err(invalid("expected a floating scalar and non-NaN threshold"));
                }
                let gpu = &self.gpu;
                let value = u64::from(threshold.to_bits());
                let (hi, lo, words) = if <Self as CableTensor>::DOUBLE {
                    ((value >> 32) as u32, value as u32, 2)
                } else {
                    (value as u32, 0, 1)
                };
                let out = <Self as CableTensor>::allocate(gpu, self.shape())?;
                let kernel = &gpu.control_pipelines()?[2];
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        kernel,
                        &[hi, lo, words, 0],
                        &[self.buffer(), out.buffer()],
                        [1, 1],
                    )
                })?;
                Ok(out)
            }
        }
    };
}
scalar_compare!(GpuTensor, f32);
scalar_compare!(GpuTensor64, f64);

fn validate_state<T: CableTensor>(gpu: &Gpu, count: usize, state: &[T]) -> Result<()> {
    if count == 0 || count != state.len() {
        return Err(invalid("expected a nonempty, fixed number of loop states"));
    }
    for x in state {
        x.check(gpu)?;
        if x.token_info().is_some() {
            return Err(invalid("expected floating loop state"));
        }
    }
    Ok(())
}

// The final seeds are constructed once, so their shapes may depend on how
// many iterations ran. A frame holds its own saved activations and masks.
pub(crate) trait LoopTensor: CableTensor {
    fn sum_with(&self, rhs: &Self) -> Result<Self>;
    fn edit_pad(&self, widths: &[isize], grad: Option<&Self>) -> Result<Self>;
}

pub(crate) trait LoopDriver<T: LoopTensor> {
    fn routed(&self) -> bool {
        false
    }

    fn run<Frame>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        forward: impl FnMut(&[T]) -> Result<(Vec<T>, Frame)>,
        backward: impl FnMut(Frame, &[T]) -> Result<crate::GraphGradients<T>>,
    ) -> Result<(crate::GraphGradients<T>, usize)>;
}

pub(crate) struct Eager<C, S>(pub Option<usize>, pub C, pub S);
pub(crate) struct Guarded<C, S>(pub DeviceLoop, pub C, pub S);

impl<T: LoopTensor, P: Predicate, C, S> LoopDriver<T> for Eager<C, S>
where
    C: FnMut(usize, &[T]) -> Result<P>,
    S: FnOnce(&[T]) -> Result<Vec<T>>,
{
    fn run<Frame>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameter_count: usize,
        mut forward: impl FnMut(&[T]) -> Result<(Vec<T>, Frame)>,
        backward: impl FnMut(Frame, &[T]) -> Result<crate::GraphGradients<T>>,
    ) -> Result<(crate::GraphGradients<T>, usize)> {
        let Self(limit, condition, seeds) = self;
        let mut history = Vec::new();
        let (outputs, steps) = gpu.dynamic_while(initial, limit, condition, |_, state| {
            let (next, frame) = forward(state)?;
            history.push((
                state.iter().map(|v| v.shape().to_vec()).collect::<Vec<_>>(),
                frame,
            ));
            Ok(next)
        })?;
        debug_assert_eq!(steps, history.len());
        let upstream = seeds(&outputs)?;
        reverse(gpu, outputs, parameter_count, history, upstream, backward)
    }
}

// A frame is needed only for a step whose body actually ran. Shapes let us
// supply correctly sized zero cotangents at disconnected state inputs.
type History<Frame> = Vec<(Vec<Vec<usize>>, Frame)>;

fn cotangent<T: CableTensor>(gpu: &Gpu, grad: Option<T>, shape: &[usize]) -> Result<T> {
    if let Some(value) = grad {
        return Ok(value);
    }
    let zero = T::allocate(gpu, shape)?;
    gpu.record(|enc| {
        enc.clear_buffer(zero.buffer());
        Ok(())
    })?;
    Ok(zero)
}

fn reverse<T: LoopTensor, Frame>(
    gpu: &Gpu,
    outputs: Vec<T>,
    parameter_count: usize,
    mut history: History<Frame>,
    seeds: Vec<T>,
    mut backward: impl FnMut(Frame, &[T]) -> Result<crate::GraphGradients<T>>,
) -> Result<(crate::GraphGradients<T>, usize)> {
    let steps = history.len();
    let mut upstream = seeds;
    validate_state(gpu, outputs.len(), &upstream)?;
    if upstream
        .iter()
        .zip(&outputs)
        .any(|(s, y)| s.shape() != y.shape())
    {
        return Err(invalid("loop gradient seed shape mismatch"));
    }
    let mut result = crate::GraphGradients {
        outputs,
        inputs: Vec::new(),
        parameters: vec![None; parameter_count],
    };
    if history.is_empty() {
        result.inputs = upstream.into_iter().map(Some).collect();
        return Ok((result, 0));
    }
    gpu.segment(|| {
        while let Some((shapes, frame)) = history.pop() {
            let g = backward(frame, &upstream)?;
            if g.parameters.len() != parameter_count || g.inputs.len() != shapes.len() {
                return Err(invalid("loop gradient count changed"));
            }
            for (slot, grad) in result.parameters.iter_mut().zip(g.parameters) {
                if let Some(delta) = grad {
                    *slot = Some(match slot.take() {
                        Some(old) => old.sum_with(&delta)?,
                        None => delta,
                    });
                }
            }
            if history.is_empty() {
                result.inputs = g.inputs;
                break;
            }
            upstream.clear();
            for (grad, shape) in g.inputs.into_iter().zip(shapes) {
                upstream.push(cotangent(gpu, grad, &shape)?);
            }
        }
        Ok((result, steps))
    })
}
mod dynamic;
mod eager;
pub use dynamic::DeviceLoop;
pub(crate) use eager::Edited;
pub use eager::LoopEdit;
mod route;
pub(crate) use route::{DeviceMasked, DeviceRouted, Routed};
pub use route::{LoopRoute, LoopSlot};
mod rows;
mod segments;
mod window;
pub(crate) use rows::RowDriver;
pub use rows::{GpuRowGradients, GpuRows};
pub use segments::GpuSegments;
pub use window::GpuWindow;
