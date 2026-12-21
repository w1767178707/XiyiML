//! Runtime-length scans. Only the routing metadata depends on time.
//! Kernel state and random streams are shared by all uses of a cell.
use super::*;

#[derive(Debug, Clone, Copy)]
pub(super) struct Scan {
    states: usize,
    truncate: Option<usize>,
}

impl<'a> Model64<'a> {
    pub(crate) fn bind_scan(
        gpu: &Gpu,
        step: &'a ForwardGraph<'_>,
        states: usize,
        truncate: Option<usize>,
        registry: Option<&GpuRegistry>,
    ) -> Result<Self> {
        if step.sequence_layout().is_some()
            || states >= step.input_count()
            || states > step.output_indices().len()
            || truncate == Some(0)
        {
            return Err(invalid(
                "expected a step graph with a stream, matching state ports and positive truncation",
            ));
        }
        let mut m = Self::bind_with(gpu, step, None, registry)?;
        m.scan = Some(Scan { states, truncate });
        Ok(m)
    }

    // Verify every port before constructing any time-dependent metadata.
    // A zero-width tensor can otherwise have an arbitrarily large first axis.
    pub(super) fn expand_host(&self, scan: Scan, x: &[&Tensor]) -> Result<Self> {
        if x.len() != self.inputs {
            return Err(invalid("F64 scan input count mismatch"));
        }
        let shapes = x
            .iter()
            .map(|t| {
                if t.dtype() != DType::F64 {
                    return Err(invalid("expected F64 sequence inputs"));
                }
                let shape = t.shape();
                self.gpu.check_cable_shape(&shape)?;
                Ok(shape)
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(scan, shapes.iter().map(Vec::as_slice))
    }

    pub(super) fn expand<'s>(
        &self,
        scan: Scan,
        shapes: impl ExactSizeIterator<Item = &'s [usize]>,
    ) -> Result<Self> {
        if shapes.len() != self.inputs {
            return Err(invalid("F64 scan input count mismatch"));
        }
        let mut streams = shapes.take(self.inputs - scan.states);
        let len = streams
            .next()
            .and_then(|x| x.first())
            .copied()
            .filter(|&n| n > 0 && n <= isize::MAX as usize)
            .ok_or_else(|| invalid("expected a nonempty time-major stream"))?;
        if streams.any(|s| s.first() != Some(&len)) {
            return Err(invalid("F64 scan stream lengths must agree"));
        }
        let mut plan = self.clone();
        plan.scan = None;
        plan.streams = self.inputs - scan.states;
        plan.steps.clear();
        plan.lengths.clear();
        plan.state_shapes.clear();
        plan.outputs.clear();
        let too_large = || invalid("F64 sequence plan too large");
        let count = (self.steps.len() + self.inputs)
            .checked_mul(len)
            .ok_or_else(too_large)?;
        plan.steps.try_reserve(count).map_err(|_| too_large())?;
        plan.lengths.extend((0..plan.streams).map(|i| (i, len)));
        let mut current = (plan.streams..self.inputs).collect::<Vec<_>>();
        let readouts = self.outputs.len() - scan.states;
        let mut series = vec![Vec::new(); readouts];
        let mut slots = Vec::with_capacity(self.steps.len() + self.inputs);
        for t in 0..len {
            slots.clear();
            for i in 0..plan.streams {
                slots.push(plan.push(i, None, Op::Select(0, t as isize), vec![])?);
            }
            for &i in &current {
                slots.push(
                    if t > 0 && scan.truncate.is_some_and(|k| t.is_multiple_of(k)) {
                        plan.push(i, None, Op::Detach, vec![])?
                    } else {
                        i
                    },
                );
            }
            for s in &self.steps {
                let x = slots[s.x];
                let y = s.y.map(|i| slots[i]);
                // Predicate graphs have a third slot stored in the operator.
                let out = if let Op::Choose(no) = self.kernels[s.kernel].op {
                    plan.push(x, y, Op::Choose(slots[no]), vec![])?
                } else {
                    plan.steps.push(Step {
                        x,
                        y,
                        kernel: s.kernel,
                    });
                    self.inputs + plan.steps.len() - 1
                };
                slots.push(out);
            }
            for (dst, &i) in series.iter_mut().zip(&self.outputs) {
                dst.push(slots[i]);
            }
            for (i, &s) in self.outputs[readouts..].iter().enumerate() {
                current[i] = slots[s];
                plan.state_shapes.push((plan.streams + i, slots[s]));
            }
            plan.lengths
                .extend(self.lengths.iter().map(|&(i, n)| (slots[i], n)));
            plan.state_shapes
                .extend(self.state_shapes.iter().map(|&(i, j)| (slots[i], slots[j])));
        }
        for frames in series {
            let output = plan.push(frames[0], None, Op::Stack(frames), vec![])?;
            plan.outputs.push(output);
        }
        plan.outputs.extend(current);
        Ok(plan)
    }
}

pub(super) fn stack(values: &[V], frames: &[usize]) -> Result<V> {
    let first = &values[frames[0]];
    let mut shape = first.shape().to_vec();
    shape.insert(0, frames.len());
    if frames.len() == 1 {
        return first.reshape(&shape);
    }
    let out = V::allocate(first.gpu(), &shape)?;
    for (t, &i) in frames.iter().enumerate() {
        if values[i].shape() != first.shape() {
            return Err(invalid("scan readout shape changed"));
        }
        values[i].transfer64(&out, 0, t, true)?;
    }
    Ok(out)
}
