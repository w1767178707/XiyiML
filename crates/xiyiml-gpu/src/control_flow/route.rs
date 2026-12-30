//! A step graph has fixed ports. This adapter maps a variable-length state
//! onto those ports, including explicit skip paths and device selections.
use super::eager::Undo;
use super::*;
use crate::GraphGradients;
use std::cell::RefCell;

/// A tensor available after a routed graph step. Indices are zero-based.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopSlot {
    /// A state before this step's input edits.
    State(usize),
    /// An output of this step's bound graph.
    Output(usize),
}

impl LoopSlot {
    fn get<'a, T>(self, state: &'a [T], outputs: &'a [T]) -> Result<&'a T> {
        match self {
            Self::State(i) => state.get(i),
            Self::Output(i) => outputs.get(i),
        }
        .ok_or_else(|| invalid("loop route references a missing slot"))
    }

    fn index(self, states: usize) -> usize {
        match self {
            Self::State(i) => i,
            Self::Output(i) => states + i,
        }
    }
}

#[derive(Clone, Debug)]
enum Source<T> {
    Slot(LoopSlot),
    Select(T, LoopSlot, LoopSlot),
}

#[derive(Clone, Debug)]
enum Edit<T> {
    Fixed(LoopEdit),
    Window { starts: T, lengths: T, exact: bool },
    Resolved { meta: GpuTensor, shape: Vec<usize> },
}

/// Map loop states to the fixed input ports of a graph, then compose a
/// variable-length next state. By default use all graph outputs in order.
/// The first call to [Self::state], [Self::output] or [Self::select] starts
/// an explicit list instead. Slots can be omitted, reordered or repeated.
/// Repeated uses accumulate their gradients.
#[derive(Clone, Debug)]
pub struct LoopRoute<T = GpuTensor> {
    inputs: Vec<(usize, Edit<T>)>,
    next: Vec<Source<T>>,
}

impl<T> LoopRoute<T> {
    /// One previous-state index per graph input.
    pub fn new(inputs: impl IntoIterator<Item = usize>) -> Self {
        Self {
            inputs: inputs
                .into_iter()
                .map(|i| (i, Edit::Fixed(LoopEdit::Keep)))
                .collect(),
            next: vec![],
        }
    }

    /// Choose the shape edit on one graph input before the step runs.
    pub fn edit(self, port: usize, edit: LoopEdit) -> Result<Self> {
        self.set_edit(port, Edit::Fixed(edit))
    }

    /// Set a device-computed multi-axis [GpuWindow] on an input port. The
    /// step sees the padded tensor. Its VJP scatters to the pre-window state.
    /// As with [Self::edit], this replaces any previous edit on that port.
    pub fn window(self, port: usize, starts: T, lengths: T) -> Result<Self> {
        self.set_edit(
            port,
            Edit::Window {
                starts,
                lengths,
                exact: false,
            },
        )
    }

    /// Pass a crop with its exact physical shape to a host-routed graph.
    /// The bounds follow [GpuWindow::new]. The host reads four bytes per
    /// axis for all exact windows together and allocates the graph inputs.
    /// The device copies only retained values and scatters their gradients.
    ///
    /// Empty crops are an error. Stop the loop in the decision callback if
    /// an empty state is possible. In a captured device loop use [Self::window].
    pub fn window_exact(self, port: usize, starts: T, lengths: T) -> Result<Self> {
        self.set_edit(
            port,
            Edit::Window {
                starts,
                lengths,
                exact: true,
            },
        )
    }

    fn set_edit(mut self, port: usize, edit: Edit<T>) -> Result<Self> {
        self.inputs
            .get_mut(port)
            .ok_or_else(|| invalid("missing loop input port"))?
            .1 = edit;
        Ok(self)
    }

    /// Append an unchanged previous-state tensor.
    pub fn state(mut self, index: usize) -> Self {
        self.next.push(Source::Slot(LoopSlot::State(index)));
        self
    }

    /// Append a graph output.
    pub fn output(mut self, index: usize) -> Self {
        self.next.push(Source::Slot(LoopSlot::Output(index)));
        self
    }

    /// Append a device-selected tensor. Positive entries choose `yes`;
    /// zero, negative and NaN entries choose `no`. Both options must have
    /// the same shape. A scalar mask selects a whole slot. A prefix-shaped
    /// mask selects blocks, e.g. `[batch]` for a `[batch, features]` state.
    /// No host read or mask derivative is needed.
    pub fn select(mut self, mask: T, yes: LoopSlot, no: LoopSlot) -> Self {
        self.next.push(Source::Select(mask, yes, no));
        self
    }
}

struct RouteFrame<T, F> {
    state_count: usize,
    edits: Vec<(usize, Undo<T>)>,
    next: Vec<Source<T>>,
    shapes: Vec<Vec<usize>>,
    frame: F,
}

fn select<T: CableTensor>(gpu: &Gpu, mask: &T, yes: &T, no: &T) -> Result<T> {
    mask.check(gpu)?;
    if mask.token_info().is_some()
        || yes.shape() != no.shape()
        || (mask.numel() != 1 && !yes.shape().starts_with(mask.shape()))
    {
        return Err(invalid(
            "route selection needs equal shapes and a scalar or prefix mask",
        ));
    }
    let dst = T::allocate(gpu, yes.shape())?;
    choose(gpu, mask, &dst, yes, no, false)?;
    Ok(dst)
}

fn choose<T: CableTensor>(
    gpu: &Gpu,
    mask: &T,
    dst: &T,
    src: &T,
    other: &T,
    reverse: bool,
) -> Result<()> {
    let kernel = &gpu.control_pipelines()?[if reverse { 5 } else { 4 }];
    let n = src.buffer().size() / 4;
    let span = n / mask.numel() as u64;
    gpu.record(|enc| {
        gpu.dispatch(
            enc,
            kernel,
            &[n as u32, span as u32, if T::DOUBLE { 2 } else { 1 }, 0],
            &[mask.buffer(), dst.buffer(), src.buffer(), other.buffer()],
            grid_128(n as usize),
        )
    })
}

impl<T> LoopRoute<T> {
    // Resolve all value-dependent physical shapes before recording the graph.
    fn resolve_windows(&mut self, gpu: &Gpu, state: &[T]) -> Result<()>
    where
        T: CableTensor,
    {
        if !self
            .inputs
            .iter()
            .any(|(_, edit)| matches!(edit, Edit::Window { exact: true, .. }))
        {
            return Ok(());
        }
        let (encoder, headers) = gpu.capture(|| {
            let mut headers = Vec::new();
            for (port, (index, edit)) in self.inputs.iter().enumerate() {
                if let Edit::Window {
                    starts,
                    lengths,
                    exact: true,
                } = edit
                {
                    let x = state
                        .get(*index)
                        .ok_or_else(|| invalid("missing input state in loop route"))?;
                    let meta = GpuWindow::bounds(x, Some(starts), lengths)?;
                    headers.push((port, meta, x.shape()));
                }
            }
            Ok(headers)
        })?;
        let shapes = gpu.read_window_shapes(
            encoder,
            headers.iter().map(|(_, meta, shape)| (meta, *shape)),
        )?;
        for ((port, meta, _), shape) in headers.into_iter().zip(shapes) {
            if shape.contains(&0) {
                return Err(invalid("empty exact window in loop route"));
            }
            self.inputs[port].1 = Edit::Resolved { meta, shape };
        }
        Ok(())
    }

    fn forward<F>(
        mut self,
        gpu: &Gpu,
        state: &[T],
        forward: &mut impl FnMut(&[T]) -> Result<(Vec<T>, F)>,
    ) -> Result<(Vec<T>, RouteFrame<T, F>)>
    where
        T: LoopTensor,
    {
        let mut inputs = Vec::with_capacity(self.inputs.len());
        let mut edits = Vec::with_capacity(self.inputs.len());
        for (index, edit) in self.inputs {
            let x = state
                .get(index)
                .ok_or_else(|| invalid("missing input state in loop route"))?;
            let (value, undo) = match edit {
                Edit::Fixed(edit) => edit.apply(x)?,
                Edit::Window { exact: true, .. } => {
                    return Err(invalid(
                        "window_exact requires a host-routed loop, use window for device capture",
                    ));
                }
                Edit::Window {
                    starts,
                    lengths,
                    exact: false,
                } => {
                    let meta = GpuWindow::bounds(x, Some(&starts), &lengths)?;
                    apply_window(x, meta, None)?
                }
                Edit::Resolved { meta, shape } => apply_window(x, meta, Some(shape))?,
            };
            inputs.push(value);
            edits.push((index, undo));
        }
        let (outputs, frame) = forward(&inputs)?;
        validate_state(gpu, outputs.len(), &outputs)?;
        if self.next.is_empty() {
            self.next = (0..outputs.len())
                .map(|i| Source::Slot(LoopSlot::Output(i)))
                .collect();
        }
        let next = self
            .next
            .iter()
            .map(|src| match src {
                Source::Slot(slot) => slot.get(state, &outputs).cloned(),
                Source::Select(mask, a, b) => {
                    select(gpu, mask, a.get(state, &outputs)?, b.get(state, &outputs)?)
                }
            })
            .collect::<Result<_>>()?;
        Ok((
            next,
            RouteFrame {
                state_count: state.len(),
                edits,
                next: self.next,
                shapes: outputs.iter().map(|x| x.shape().to_vec()).collect(),
                frame,
            },
        ))
    }
}

fn apply_window<T: CableTensor>(
    input: &T,
    meta: GpuTensor,
    shape: Option<Vec<usize>>,
) -> Result<(T, Undo<T>)> {
    let exact = shape.is_some();
    let output = GpuWindow::copy_to_shape(
        input,
        &meta,
        shape.as_deref().unwrap_or(input.shape()),
        if exact { 3 } else { 0 },
    )?;
    let undo = Undo::Window {
        meta,
        shape: input.shape().to_vec(),
        exact,
    };
    Ok((output, undo))
}

fn add<T: LoopTensor>(slot: &mut Option<T>, value: T) -> Result<()> {
    *slot = Some(match slot.take() {
        Some(previous) => previous.sum_with(&value)?,
        None => value,
    });
    Ok(())
}

impl<T: LoopTensor, F> RouteFrame<T, F> {
    fn backward(
        self,
        gpu: &Gpu,
        dy: &[T],
        backward: &mut impl FnMut(F, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<GraphGradients<T>> {
        if self.next.len() != dy.len() {
            return Err(invalid("loop route gradient count changed"));
        }
        let n = self.state_count;
        let mut slots = vec![None; n + self.shapes.len()];
        for (src, grad) in self.next.into_iter().zip(dy) {
            match src {
                Source::Slot(slot) => add(&mut slots[slot.index(n)], grad.clone())?,
                Source::Select(mask, a, b) => {
                    let left = T::allocate(gpu, grad.shape())?;
                    let right = T::allocate(gpu, grad.shape())?;
                    choose(gpu, &mask, &left, grad, &right, true)?;
                    add(&mut slots[a.index(n)], left)?;
                    add(&mut slots[b.index(n)], right)?;
                }
            }
        }
        let seeds = slots
            .drain(n..)
            .zip(self.shapes)
            .map(|(grad, shape)| cotangent(gpu, grad, &shape))
            .collect::<Result<Vec<_>>>()?;
        let mut g = backward(self.frame, &seeds)?;
        if g.inputs.len() != self.edits.len() {
            return Err(invalid("missing loop input gradient"));
        }
        for (grad, (index, edit)) in g.inputs.into_iter().zip(self.edits) {
            if let Some(t) = grad {
                let value = match edit {
                    Undo::Keep => t,
                    Undo::Window { meta, shape, exact } => {
                        GpuWindow::copy_to_shape(&t, &meta, &shape, if exact { 2 } else { 1 })?
                    }
                    Undo::Reshape(shape) => t.view(&shape)?,
                    Undo::Pad(state, widths) => state.edit_pad(&widths, Some(&t))?,
                };
                add(&mut slots[index], value)?;
            }
        }
        g.inputs = slots;
        Ok(g)
    }
}

pub(crate) struct Routed<D, S>(pub Option<usize>, pub D, pub S);

impl<T: LoopTensor, D, S> LoopDriver<T> for Routed<D, S>
where
    D: FnMut(usize, &[T]) -> Result<Option<LoopRoute<T>>>,
    S: FnOnce(&[T]) -> Result<Vec<T>>,
{
    fn routed(&self) -> bool {
        true
    }

    fn run<F>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        mut forward: impl FnMut(&[T]) -> Result<(Vec<T>, F)>,
        mut backward: impl FnMut(F, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<(GraphGradients<T>, usize)> {
        let Self(limit, decide, seeds) = self;
        let mut history = Vec::new();
        let (out, _) = gpu.eager_while(initial, limit, decide, |_, state, mut route| {
            route.resolve_windows(gpu, state)?;
            let (next, frame) = gpu.segment(|| route.forward(gpu, state, &mut forward))?;
            history.push((state.iter().map(|x| x.shape().to_vec()).collect(), frame));
            Ok(next)
        })?;
        let dy = seeds(&out)?;
        reverse(gpu, out, parameters, history, dy, |frame, grad| {
            frame.backward(gpu, grad, &mut backward)
        })
    }
}

pub(crate) struct DeviceRouted<C, R, S>(pub DeviceLoop, pub C, pub R, pub S);

impl<T: LoopTensor, C, R, S> LoopDriver<T> for DeviceRouted<C, R, S>
where
    C: FnMut(usize, &[T]) -> Result<T>,
    R: FnMut(usize, &[T]) -> Result<LoopRoute<T>>,
    S: FnMut(&[T]) -> Result<Vec<T>>,
{
    fn routed(&self) -> bool {
        true
    }

    fn run<F>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        mut forward: impl FnMut(&[T]) -> Result<(Vec<T>, F)>,
        mut backward: impl FnMut(F, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<(GraphGradients<T>, usize)> {
        let Self(schedule, condition, mut route, seeds) = self;
        let mut i = 0usize;
        Guarded(schedule, condition, seeds).run(
            gpu,
            initial,
            parameters,
            |state| {
                let next = route(i, state)?.forward(gpu, state, &mut forward)?;
                i += 1;
                Ok(next)
            },
            |frame, grad| frame.backward(gpu, grad, &mut backward),
        )
    }
}

// A chunk may end after a test and before its corresponding body. Keep
// the most recent device mask alongside the carried scalar predicate.
struct Lanes<T>(RefCell<Option<T>>);

impl<T: CableTensor> Lanes<T> {
    fn test(&self, gpu: &Gpu, state: &[T], scores: T, replay: bool) -> Result<T> {
        scores.check(gpu)?;
        let mut previous = self.0.borrow_mut();
        if scores.token_info().is_some()
            || previous
                .as_ref()
                .is_some_and(|p| p.shape() != scores.shape())
            || (scores.numel() != 1 && state.iter().any(|s| !s.shape().starts_with(scores.shape())))
        {
            return Err(invalid(
                "expected a fixed floating mask matching every loop state prefix",
            ));
        }
        let mask = T::allocate(gpu, scores.shape())?;
        let gate = T::allocate(gpu, &[])?;
        let words = 1 + u32::from(T::DOUBLE);
        gpu.record(|enc| {
            enc.clear_buffer(gate.buffer());
            gpu.dispatch(
                enc,
                &gpu.control_pipelines()?[6],
                &[
                    scores.numel() as u32,
                    1,
                    words,
                    if replay {
                        2
                    } else {
                        u32::from(previous.is_some())
                    },
                ],
                &[
                    scores.buffer(),
                    mask.buffer(),
                    previous.as_ref().unwrap_or(&scores).buffer(),
                    gate.buffer(),
                ],
                grid_128(scores.numel()),
            )
        })?;
        *previous = Some(mask);
        Ok(gate)
    }

    fn mask(&self) -> T {
        self.0
            .borrow()
            .as_ref()
            .expect("body follows a lane test")
            .clone()
    }

    fn advance(&self, gpu: &Gpu, state: &[T], next: Vec<T>) -> Result<Vec<T>> {
        validate_state(gpu, state.len(), &next)?;
        let mask = self.mask();
        next.iter()
            .zip(state)
            .map(|(new, old)| select(gpu, &mask, new, old))
            .collect()
    }
}

impl Gpu {
    /// Replay a fixed-shape inference loop with independently stopping lanes.
    /// Like [Self::device_masked_while], nonpositive scores and NaNs stop a
    /// lane permanently. The whole batch is evaluated while any lane is live.
    ///
    /// The two closures are each recorded exactly once. They must be pure,
    /// device-only, independent of any host index, and guarantee termination.
    /// [Self::device_until] reuses the same buffers and dispatches across
    /// 32-step blocks, checking only the 8-byte status at each block boundary.
    /// Use [Self::device_masked_until_with] for a hard limit or custom block
    /// size, and [Self::device_masked_while] for host-indexed logic.
    pub fn device_masked_until<T: CableTensor>(
        &self,
        initial: &[&T],
        scores: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        self.device_masked_until_with(initial, DeviceLoop::chunked(REPLAY_STEPS), scores, body)
    }

    /// Replay [Self::device_masked_until] using a [DeviceLoop] schedule.
    /// A hard limit applies to the longest-running lane. All lanes are
    /// checked at the limit, including when the last block is shorter.
    pub fn device_masked_until_with<T: CableTensor>(
        &self,
        initial: &[&T],
        schedule: impl Into<DeviceLoop>,
        scores: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        self.bind_masked_loop(initial, schedule, scores, body)?
            .finish()
    }

    /// Pause or cancel a lane-wise [Self::device_masked_until_with] between
    /// blocks. The device retains the stop mask across calls to advance.
    pub fn bind_masked_loop<T: CableTensor>(
        &self,
        initial: &[&T],
        schedule: impl Into<DeviceLoop>,
        scores: impl FnOnce(&[T]) -> Result<T>,
        body: impl FnOnce(&[T]) -> Result<Vec<T>>,
    ) -> Result<DeviceLoopSession<T>> {
        let lanes = Lanes(RefCell::new(None));
        self.bind_device_loop(
            initial,
            schedule,
            |state| lanes.test(self, state, scores(state)?, true),
            |state| lanes.advance(self, state, body(state)?),
        )
    }

    /// Run a device loop whose lanes can finish independently. A positive
    /// score keeps a lane active. Zero, negative values and NaN stop that
    /// lane permanently. The score tensor has a fixed shape matching a
    /// prefix of every state shape, e.g. `[batch]` for `[batch, features]`.
    /// Each step returns one tensor per state with unchanged shapes.
    ///
    /// The body still computes the full batch. Finished lanes keep their
    /// previous values. The step count is the maximum over all lanes. Pass
    /// `None` for no global limit only if all lanes eventually stop. As in
    /// [Self::device_dynamic_while], speculation requires pure callbacks.
    /// For pure steps without a host index, [Self::device_masked_until]
    /// avoids recording each candidate step separately.
    pub fn device_masked_while<T: CableTensor>(
        &self,
        initial: &[&T],
        schedule: impl Into<DeviceLoop>,
        mut scores: impl FnMut(usize, &[T]) -> Result<T>,
        mut body: impl FnMut(usize, &[T]) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        let lanes = Lanes(RefCell::new(None));
        self.device_dynamic_while(
            initial,
            schedule,
            |i, state| lanes.test(self, state, scores(i, state)?, false),
            |i, state| lanes.advance(self, state, body(i, state)?),
        )
    }
}

pub(crate) struct DeviceMasked<C, S>(pub DeviceLoop, pub C, pub S);

impl<T: LoopTensor, C, S> LoopDriver<T> for DeviceMasked<C, S>
where
    C: FnMut(usize, &[T]) -> Result<T>,
    S: FnMut(&[T]) -> Result<Vec<T>>,
{
    fn run<F>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        forward: impl FnMut(&[T]) -> Result<(Vec<T>, F)>,
        backward: impl FnMut(F, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<(GraphGradients<T>, usize)> {
        let Self(schedule, mut scores, seeds) = self;
        let lanes = Lanes(RefCell::new(None));
        let condition = |i, state: &[T]| lanes.test(gpu, state, scores(i, state)?, false);
        let route = |_, state: &[T]| {
            let mask = lanes.mask();
            let mut route = LoopRoute::new(0..state.len());
            for i in 0..state.len() {
                route = route.select(mask.clone(), LoopSlot::Output(i), LoopSlot::State(i));
            }
            Ok(route)
        };
        DeviceRouted(schedule, condition, route, seeds)
            .run(gpu, initial, parameters, forward, backward)
    }
}
