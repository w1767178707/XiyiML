use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Sequence,
    Folded,
    Mean,
}

// Check the dependency structure, not only shapes. An operation such as time
// softmax would pass a one-frame shape probe but invalidate chunked training.
fn output_layout(
    route: &Routing,
    layers: &[Kernel<'_>],
    values: &[GpuTensor],
    axis: usize,
) -> Result<Layout> {
    use Layout::*;
    let mut layouts = vec![Sequence];
    for (index, step) in route.steps.iter().enumerate() {
        let input = &values[step.a];
        let layout = layouts[step.a];
        let rank = input.shape().len();
        let leading = if layout == Sequence { 2 } else { 1 };
        let error = || {
            invalid(format!(
                "node {} cannot be partitioned into independent frames",
                index + 1
            ))
        };
        let feature = |d: isize| {
            let d = if d < 0 { rank as isize + d } else { d };
            d >= leading as isize && d < rank as isize
        };
        let result = match &step.op {
            Op::Alias | Op::Detach => layout,
            Op::Function(F::RestoreFrames)
                if layout == Folded && step.b.is_some_and(|b| layouts[b] == Sequence) =>
            {
                Sequence
            }
            Op::Function(F::FlattenRange(0, 1)) if layout == Sequence => Folded,
            Op::Function(F::Mean(d, false))
                if layout == Sequence
                    && (*d == axis as isize || *d == axis as isize - rank as isize) =>
            {
                Mean
            }
            Op::Layer(i) => match &layers[*i] {
                Kernel::Spikes(_, _, rate) if layout == Sequence => {
                    if *rate {
                        Mean
                    } else {
                        Sequence
                    }
                }
                Kernel::Registered(r)
                    if layout == Sequence
                        && let Some(cell) = r.recurrence() =>
                {
                    if cell.rate {
                        Mean
                    } else {
                        Sequence
                    }
                }
                Kernel::Registered(r)
                    if r.frame_local()
                        && layout != Mean
                        && values[index + 1].shape().get(..leading)
                            == input.shape().get(..leading) =>
                {
                    layout
                }
                Kernel::Linear(_, _, relu) if rank > leading && (layout != Mean || !*relu) => {
                    layout
                }
                Kernel::Flatten(start) if *start >= leading => layout,
                Kernel::Identity => layout,
                Kernel::Coding(c) if matches!(c.as_ref(), coding::Coding::Slots(layer, _) if layer.operation().is_none()) => {
                    layout
                }
                _ if layout == Mean => return Err(error()),
                Kernel::Act(_) | Kernel::PRelu(_) => layout,
                Kernel::Norm(dims, ..) if dims.len() + leading <= rank => layout,
                Kernel::Softmax(dim, _) | Kernel::Softmin(dim) | Kernel::Glu(dim)
                    if feature(*dim) =>
                {
                    layout
                }
                Kernel::Conv(..)
                | Kernel::Pool(..)
                | Kernel::PoolNd(_)
                | Kernel::Adaptive(..)
                | Kernel::Resample(_)
                | Kernel::ChannelNorm(_)
                    if layout == Folded =>
                {
                    layout
                }
                Kernel::BatchNorm(bn) if bn.framewise && axis == 1 && layout == Sequence => layout,
                Kernel::BatchNorm(bn) if !bn.framewise && layout == Folded && bn.mode == 2 => {
                    layout
                }
                _ => return Err(error()),
            },
            _ if layout == Mean => return Err(error()),
            Op::Function(F::FlattenRange(a, _)) if feature(*a) => layout,
            Op::Function(F::ExpectRank(_) | F::ExpectDim(..)) => layout,
            Op::Function(F::Sequence(r, _)) if rank == *r + 1 => layout,
            Op::Function(F::Softmax(d) | F::LogSoftmax(d)) if *d >= leading => layout,
            Op::Function(F::Mean(d, _) | F::Sum(d, _) | F::Glu(d) | F::Softmin(d))
                if feature(*d) =>
            {
                layout
            }
            Op::Pointwise(_) => layout,
            Op::Function(F::Concat(d)) if *d < leading => return Err(error()),
            Op::Function(
                F::Add | F::Mul | F::Sub | F::Div | F::Concat(_) | F::Maximum | F::Minimum,
            )
            | Op::Gated(..)
            | Op::Select(_) => {
                for other in [step.b, step.op.third()].into_iter().flatten() {
                    if layouts[other] != layout || values[other].shape().len() != rank {
                        return Err(error());
                    }
                }
                layout
            }
            _ if step.scalar(layers).is_some() => layout,
            _ => return Err(error()),
        };
        layouts.push(result);
    }
    let result = layouts[route.outputs[0]];
    if result == Folded {
        return Err(invalid(
            "restore the batch and time axes before the graph output",
        ));
    }
    Ok(result)
}

impl Profile {
    pub(super) fn probe(net: &Accelerated<'_>, sample: &GpuTensor) -> Result<Self> {
        net.gpu.check(sample)?;
        if sample.tokens.is_some() || sample.shape().len() < 2 {
            return Err(invalid(
                "expected a floating spike sequence with batch and time axes",
            ));
        }
        net.with_routing(|route, layers, params| {
            route.require_single()?;
            if !route.trainable(params) || training::first_trainable(layers, params)?.is_none() {
                return Err(invalid(
                    "spike trainer requires trainable ancestors of the output",
                ));
            }
            let mut axis = None;
            for layer in layers {
                let mode = match layer {
                    Kernel::Spikes(_, mode, _) => Some(*mode),
                    Kernel::Registered(r) => r.recurrence().map(|cell| cell.mode),
                    _ => None,
                };
                if let Some(mode) = mode {
                    let time = match mode {
                        StepMode::TimeMajor => 0,
                        StepMode::BatchFirst => 1,
                        _ => {
                            return Err(invalid(
                                "spike trainer requires time-major or batch-first sequences",
                            ));
                        }
                    };
                    if axis.replace(time).is_some_and(|old| old != time) {
                        return Err(invalid("spike layers must use a common time axis"));
                    }
                    continue;
                }
                match layer {
                    Kernel::PoolNd(pool) if pool.is_fractional() => {
                        return Err(invalid(
                            "cannot replay stochastic fractional pooling in a spike chunk",
                        ));
                    }
                    Kernel::Coding(c) if c.stochastic() => {
                        return Err(invalid(
                            "cannot replay a stochastic Poisson encoder in a spike chunk",
                        ));
                    }
                    Kernel::Registered(r) if r.frame_local() => {}
                    Kernel::Dropout(_)
                    | Kernel::RRelu(_)
                    | Kernel::Registered(_)
                    | Kernel::TemporalNorm(_) => {
                        return Err(invalid(
                            "spike recomputation needs deterministic frame-local layers",
                        ));
                    }
                    Kernel::BatchNorm(bn) if !bn.framewise && bn.mode != 2 => {
                        return Err(invalid(
                            "batch normalization must use frozen statistics for chunked training",
                        ));
                    }
                    _ => {}
                }
            }
            let axis = axis.ok_or_else(|| invalid("expected a GPU spiking layer"))?;
            // Record one frame only. The encoder is discarded, so neither the
            // sample nor the model is changed and no GPU readback is needed.
            let (_, profile) = net.gpu.capture(|| {
                let mut tape = net.spike_tape()?;
                let frame = sample.narrow(axis, 0, 1)?;
                let output = tape.forward_private(&frame)?;
                let values = tape.last_values();
                let layout = output_layout(route, layers, values, axis)?;
                // Views and tied activations may refer to the same device allocation.
                let mut buffers: Vec<_> = values
                    .iter()
                    .map(|value| value.buffer.readback_buffer())
                    .collect();
                buffers.sort_unstable();
                buffers.dedup();
                let activations = buffers.iter().map(|buffer| buffer.size()).sum();
                let mut fixed = layers
                    .iter()
                    .filter_map(|l| match l {
                        Kernel::BatchNorm(bn) if bn.framewise && bn.mode == 1 => {
                            Some(bn.running.iter().map(|(_, v)| v.buffer.size()).sum::<u64>())
                        }
                        _ => None,
                    })
                    .sum::<u64>();
                let mut live = vec![false; values.len()];
                live[route.outputs[0]] = true;
                let mut gradients = output.buffer.size();
                // The device retains bound intermediates until the chunk finishes.
                // Count reverse edges, including additions where residuals meet.
                for (i, step) in route.steps.iter().enumerate().rev() {
                    if !live[i + 1] || matches!(step.op, Op::Detach) {
                        continue;
                    }
                    for slot in [Some(step.a), step.b, step.op.third()]
                        .into_iter()
                        .flatten()
                    {
                        gradients += values[slot].buffer.size() * if live[slot] { 2 } else { 1 };
                        live[slot] = true;
                    }
                    if let Op::Layer(j) = step.op
                        && let Kernel::Spikes(cell, ..) = &layers[j]
                    {
                        // The reverse kernel replays the spike raster and writes
                        // voltage and dV, with two scratch lanes per learned cell.
                        gradients += values[step.a].buffer.size();
                        fixed +=
                            values[step.a].buffer.size() * if cell.w().is_some() { 4 } else { 2 };
                    }
                    if let Op::Layer(j) = step.op
                        && let Kernel::Registered(r) = &layers[j]
                        && let Some(cell) = r.recurrence()
                    {
                        let bytes = cell.frame_bytes(&values[step.a]);
                        gradients += bytes * cell.states as u64;
                        fixed += bytes * r.params.len() as u64;
                    }
                    if let Op::Layer(j) = step.op
                        && let Kernel::BatchNorm(bn) = &layers[j]
                        && bn.framewise
                    {
                        // Ordered forward statistics or paired affine partials.
                        gradients += 8 * bn.channels as u64;
                    }
                }
                let state = tape.voltages().iter().map(|v| v.buffer.size()).sum();
                let parameters = layers
                    .iter()
                    .flat_map(Kernel::parameters)
                    .map(|t| t.buffer.size())
                    .sum();
                Ok(Self {
                    axis,
                    input: frame.shape().to_vec(),
                    output: output.shape().to_vec(),
                    mean: layout == Layout::Mean,
                    nodes: route.steps.len(),
                    activations,
                    gradients,
                    fixed,
                    state,
                    parameters,
                })
            })?;
            Ok(profile)
        })
    }
}
