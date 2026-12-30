//! Host decisions are intentionally outside command capture. A decision may be
//! obtained from several device scalars or from arbitrary host-side logic.
use super::*;
use crate::GraphGradients;

/// An edit on a loop input before evaluating the next graph step.
/// Discrete choices are detached. The data path is differentiated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopEdit {
    /// Pass this state to the graph unchanged.
    Keep,
    /// Change rank or dimensions without changing the element count.
    Reshape(Vec<usize>),
    /// Keep a prefix, or extend the axis with zeros.
    Resize { axis: usize, len: usize },
    /// Keep a nonempty range along the given axis.
    Narrow {
        axis: usize,
        start: usize,
        len: usize,
    },
    /// Signed widths in last-axis-first order, as in [GpuTensor::pad].
    /// Positive widths add zeros and negative widths crop.
    Pad(Vec<isize>),
}

impl Gpu {
    /// Run a host-directed loop with no speculative steps or enclosing command
    /// capture. Return `None` to finish, or pass a decision to the body.
    /// Both closures may synchronize or invoke other loops. For a compute-only
    /// block inside a step use [Gpu::batch]. For several scalar decisions use
    /// [Gpu::compute_scalars]. State may change rank, shape and number of slots,
    /// but must stay nonempty, floating, and on this device.
    ///
    /// A limit counts executed bodies. The decision at the limit still runs,
    /// so exact termination succeeds. Only omit it if termination is guaranteed.
    pub fn eager_while<T: CableTensor, D>(
        &self,
        initial: &[&T],
        limit: Option<usize>,
        mut decide: impl FnMut(usize, &[T]) -> Result<Option<D>>,
        mut body: impl FnMut(usize, &[T], D) -> Result<Vec<T>>,
    ) -> Result<(Vec<T>, usize)> {
        if crate::SEGMENT.with_borrow(Option::is_some) {
            return Err(invalid("cannot run an eager loop during GPU capture"));
        }
        let mut state = initial.iter().copied().cloned().collect::<Vec<_>>();
        let mut steps = 0usize;
        loop {
            validate_state(self, state.len(), &state)?;
            let Some(decision) = decide(steps, &state)? else {
                return Ok((state, steps));
            };
            if limit == Some(steps) {
                return Err(invalid("eager loop exceeded the step limit"));
            }
            state = body(steps, &state, decision)?;
            steps = steps
                .checked_add(1)
                .ok_or_else(|| invalid("loop iteration count overflow"))?;
        }
    }

    /// Submit a device expression and read several floating scalars with
    /// one wait. Each tensor must have exactly one element. F32 widens to
    /// f64 on the host. No state tensor is downloaded implicitly.
    pub fn compute_scalars<T: CableTensor>(
        &self,
        run: impl FnOnce() -> Result<Vec<T>>,
    ) -> Result<Vec<f64>> {
        let (encoder, values) = self.capture(run)?;
        let width = if T::DOUBLE { 8 } else { 4 };
        let bytes = (values.len() as u64)
            .checked_mul(width)
            .filter(|&n| n > 0 && n <= self.0.limit)
            .ok_or_else(|| invalid("expected a nonempty group fitting one staging buffer"))?;
        for value in &values {
            value.check(self)?;
            if value.numel() != 1 || value.token_info().is_some() {
                return Err(invalid("expected a floating scalar"));
            }
        }
        self.finish_readback(
            encoder,
            bytes,
            |enc, staging| {
                for (i, t) in values.iter().enumerate() {
                    enc.copy_buffer_to_buffer(t.buffer(), 0, staging, i as u64 * width, width);
                }
            },
            |data| {
                Ok(data
                    .chunks_exact(width as usize)
                    .map(|bytes| {
                        if T::DOUBLE {
                            bytemuck::pod_read_unaligned::<f64>(bytes)
                        } else {
                            f64::from(bytemuck::pod_read_unaligned::<f32>(bytes))
                        }
                    })
                    .collect())
            },
        )
    }
}

// The inverse of a reshape needs only the old shape. Padding uses the
// operator's own adjoint so that simultaneous left/right crops work too.
pub(super) enum Undo<T> {
    Keep,
    Reshape(Vec<usize>),
    Pad(T, Vec<isize>),
    Window {
        meta: GpuTensor,
        shape: Vec<usize>,
        exact: bool,
    },
}

impl LoopEdit {
    pub(super) fn apply<T: LoopTensor>(self, state: &T) -> Result<(T, Undo<T>)> {
        let shape = state.shape();
        let axis_widths = |axis: usize, start: usize, len: usize| -> Result<Vec<isize>> {
            let &old = shape
                .get(axis)
                .ok_or_else(|| invalid("loop axis out of range"))?;
            if len == 0 || len > i32::MAX as usize || start >= old {
                return Err(invalid("expected a nonempty representable loop extent"));
            }
            let mut widths = vec![0; 2 * (shape.len() - axis)];
            let i = widths.len() - 2;
            widths[i] = -(start as isize);
            widths[i + 1] = len as isize - (old - start) as isize;
            Ok(widths)
        };
        let widths = match self {
            Self::Keep => return Ok((state.clone(), Undo::Keep)),
            Self::Reshape(next) => return Ok((state.view(&next)?, Undo::Reshape(shape.to_vec()))),
            Self::Resize { axis, len } => axis_widths(axis, 0, len)?,
            Self::Narrow { axis, start, len } => {
                let widths = axis_widths(axis, start, len)?;
                if len > shape[axis] - start {
                    return Err(invalid("loop slice out of range"));
                }
                widths
            }
            Self::Pad(widths) => widths,
        };
        if widths.len().is_multiple_of(2)
            && widths.len() / 2 <= shape.len()
            && widths.iter().all(|&w| w == 0)
        {
            return Ok((state.clone(), Undo::Keep));
        }
        Ok((
            state.edit_pad(&widths, None)?,
            Undo::Pad(state.clone(), widths),
        ))
    }
}

pub(crate) struct Edited<D, S>(pub Option<usize>, pub D, pub S);

impl<T: LoopTensor, D, S> LoopDriver<T> for Edited<D, S>
where
    D: FnMut(usize, &[T]) -> Result<Option<Vec<LoopEdit>>>,
    S: FnOnce(&[T]) -> Result<Vec<T>>,
{
    fn run<Frame>(
        self,
        gpu: &Gpu,
        initial: &[&T],
        parameters: usize,
        forward: impl FnMut(&[T]) -> Result<(Vec<T>, Frame)>,
        backward: impl FnMut(Frame, &[T]) -> Result<GraphGradients<T>>,
    ) -> Result<(GraphGradients<T>, usize)> {
        let Self(limit, mut decide, seeds) = self;
        let route = |i, state: &[T]| {
            let Some(edits) = decide(i, state)? else {
                return Ok(None);
            };
            if edits.len() != state.len() {
                return Err(invalid("expected one edit per loop state"));
            }
            let mut route = LoopRoute::new(0..state.len());
            for (index, edit) in edits.into_iter().enumerate() {
                route = route.edit(index, edit)?;
            }
            Ok(Some(route))
        };
        Routed(limit, route, seeds).run(gpu, initial, parameters, forward, backward)
    }
}
