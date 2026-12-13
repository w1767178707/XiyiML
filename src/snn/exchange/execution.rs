use super::*;

impl NirGraph {
    pub fn forward_named(&self, inputs: &NirPorts) -> Result<NirPorts> {
        self.forward_named_chunk(inputs, None).map(|(out, _)| out)
    }

    /// Named batch-first sequences. All ports share batch, time and dtype.
    pub fn forward_named_chunk(
        &self,
        inputs: &NirPorts,
        initial: Option<&NirState>,
    ) -> Result<(NirPorts, NirState)> {
        if inputs.len() != self.inputs.len() {
            return Err(invalid());
        }
        let data = self
            .inputs()
            .map(|(name, _)| inputs.get(name).cloned().ok_or_else(invalid))
            .collect::<Result<Vec<_>>>()?;
        let mut result = NirPorts::new();
        let state = self.execute(&data, initial, None, |i, y| {
            result.insert(self.steps[i].name.clone(), y);
        })?;
        Ok((result, state))
    }

    pub(super) fn execute(
        &self,
        inputs: &[Tensor],
        initial: Option<&NirState>,
        parameters: Option<&FunctionalState<'_>>,
        mut output: impl FnMut(usize, Tensor),
    ) -> Result<NirState> {
        let first = inputs.first().ok_or_else(invalid)?;
        let dims = first.shape();
        if dims.len() < 3 || dims.contains(&0) || !first.dtype().is_floating() {
            return Err(invalid());
        }
        for ((_, shape), x) in self.inputs().zip(inputs) {
            let d = x.shape();
            if d.get(..2) != Some(&dims[..2]) || d[2..] != *shape || x.dtype() != first.dtype() {
                return Err(invalid());
            }
        }
        let mut seen = 0;
        let mut runtime = Runtime::load(self, initial, "", &mut seen)?;
        if initial.is_some_and(|state| state.len() != seen) {
            return Err(invalid());
        }
        self.evaluate(inputs, parameters, &mut runtime, &mut output)?;
        let mut saved = NirState::new();
        runtime.save(self, "", &mut saved);
        Ok(saved)
    }

    fn evaluate(
        &self,
        inputs: &[Tensor],
        parameters: Option<&FunctionalState<'_>>,
        runtime: &mut Runtime,
        output: &mut dyn FnMut(usize, Tensor),
    ) -> Result<()> {
        let time = inputs[0].shape()[1];
        if !self.recurrent || time == 1 {
            return self.pass(inputs, parameters, runtime, output);
        }
        let mut rows = vec![Vec::new(); self.steps.len()];
        let mut pending = vec![(inputs.to_vec(), time)];
        let split = crate::is_grad_enabled() && inputs.iter().any(Tensor::requires_grad);
        let mut frame = Vec::with_capacity(inputs.len());
        while let Some((window, steps)) = pending.pop() {
            let slice = |start, count| -> Result<Vec<Tensor>> {
                window.iter().map(|v| v.narrow(1, start, count)).collect()
            };
            if split && steps > 12 {
                let n = steps / 2;
                pending.push((slice(n, steps - n)?, steps - n));
                pending.push((slice(0, n)?, n));
                continue;
            }
            for t in 0..steps {
                frame.clear();
                for x in &window {
                    frame.push(x.narrow(1, t, 1)?);
                }
                self.pass(&frame, parameters, runtime, &mut |i, y| rows[i].push(y))?;
            }
        }
        for &i in &self.outputs {
            output(i, Tensor::concat(&rows[i], 1)?);
        }
        Ok(())
    }

    fn pass(
        &self,
        inputs: &[Tensor],
        parameters: Option<&FunctionalState<'_>>,
        runtime: &mut Runtime,
        output: &mut dyn FnMut(usize, Tensor),
    ) -> Result<()> {
        let Runtime { values, slots } = runtime;
        for (dst, src) in values.iter_mut().zip(inputs) {
            *dst = Some(src.clone());
        }
        for (i, s) in self.steps.iter().enumerate().skip(inputs.len()) {
            let mut input = None;
            for &j in &s.from {
                let x = if self.steps[j].last == i {
                    values[j].take()
                } else {
                    values[j].clone()
                }
                .ok_or_else(invalid)?;
                input = Some(match input {
                    Some(v) => x.add(&v)?,
                    None => x,
                });
            }
            let mut x = input.ok_or_else(invalid)?;
            for &j in &s.delayed {
                if let Some(old) = &slots[j].feedback {
                    if old.shape() != x.shape() || old.dtype() != x.dtype() {
                        return Err(invalid());
                    }
                    x = x.add(old)?;
                }
            }
            if matches!(s.node, NirNode::Output(_)) {
                output(i, x);
                continue;
            }
            let slot = &mut slots[i];
            let y = if let NirNode::Graph(child) = &s.node {
                let params = parameters.map(|p| p.child(&s.name));
                let mut out = None;
                child.evaluate(
                    std::slice::from_ref(&x),
                    params.as_ref(),
                    slot.child.as_mut().ok_or_else(invalid)?,
                    &mut |_, y| out = Some(y),
                )?;
                out.ok_or_else(invalid)?
            } else {
                let (y, state) = s.apply(
                    x,
                    (!slot.state.is_empty()).then_some(slot.state.as_slice()),
                    parameters,
                )?;
                slot.state = state;
                y
            };
            // A feedback edge points to an ancestor, which always ran before
            // (or at) this step and has already consumed the previous frame.
            if s.remember {
                slot.feedback = Some(y.clone());
            }
            if s.last > i {
                values[i] = Some(y);
            }
        }
        Ok(())
    }
}

// Resolve hierarchical state names once per chunk. Frames use indexed slots,
// and a recurrent subgraph can scan without serializing its feed-forward siblings.
struct Runtime {
    values: Vec<Option<Tensor>>,
    slots: Vec<Slot>,
}
struct Slot {
    state: Vec<Tensor>,
    feedback: Option<Tensor>,
    child: Option<Runtime>,
}
impl Runtime {
    fn load(
        net: &NirGraph,
        initial: Option<&NirState>,
        prefix: &str,
        seen: &mut usize,
    ) -> Result<Self> {
        let mut slots = Vec::with_capacity(net.steps.len());
        for step in &net.steps {
            let child = match &step.node {
                NirNode::Graph(g) => Some(Self::load(
                    g,
                    initial,
                    &format!("{prefix}{}.", step.name),
                    seen,
                )?),
                _ => None,
            };
            let mut state = Vec::new();
            let mut feedback = None;
            if let Some(old) = initial.and_then(|m| {
                if prefix.is_empty() {
                    m.get(&step.name)
                } else {
                    m.get(&format!("{prefix}{}", step.name))
                }
            }) {
                *seen += 1;
                let count = match &step.node {
                    NirNode::If(_) | NirNode::Lif { .. } => 1,
                    NirNode::CubaLif { .. } => 2,
                    NirNode::Delay { steps, .. } if steps.iter().any(|&v| v > 0) => 1,
                    _ => 0,
                };
                if old.is_empty() || old.len() != count + usize::from(step.remember) {
                    return Err(invalid());
                }
                state.extend_from_slice(&old[..count]);
                if step.remember {
                    feedback = Some(old[count].clone());
                }
            }
            slots.push(Slot {
                state,
                feedback,
                child,
            });
        }
        Ok(Self {
            values: vec![None; net.steps.len()],
            slots,
        })
    }

    fn save(self, net: &NirGraph, prefix: &str, result: &mut NirState) {
        for (step, mut slot) in net.steps.iter().zip(self.slots) {
            if let (NirNode::Graph(g), Some(child)) = (&step.node, slot.child) {
                child.save(g, &format!("{prefix}{}.", step.name), result);
            }
            if let Some(y) = slot.feedback {
                slot.state.push(y);
            }
            if !slot.state.is_empty() {
                result.insert(format!("{prefix}{}", step.name), slot.state);
            }
        }
    }
}

fn delay(x: Tensor, steps: &[usize], prior: Option<&[Tensor]>) -> Result<(Tensor, Vec<Tensor>)> {
    let dims = x.shape();
    let (batch, t, features) = (dims[0], dims[1], steps.len());
    let d = steps.iter().copied().max().ok_or_else(invalid)?;
    if d == 0 {
        return Ok((x, vec![]));
    }
    let mut state_shape = dims.clone();
    state_shape[1] = d;
    if batch
        .checked_mul(d)
        .and_then(|n| n.checked_mul(features))
        .is_none_or(|n| n > hdf5::MAX_BYTES / 8)
    {
        return Err(invalid());
    }
    let memory = match prior {
        Some([v]) if v.shape() == state_shape && v.dtype() == x.dtype() => v.clone(),
        None => Tensor::full(&state_shape, 0., x.dtype())?,
        _ => return Err(invalid()),
    };
    let history = Tensor::concat(&[memory, x], 1)?;
    let next = history.narrow(1, t, d)?.copy();
    let y = if steps.iter().all(|&v| v == d) {
        history.narrow(1, 0, t)?
    } else {
        let mut indices = Vec::with_capacity(batch * t * features);
        for b in 0..batch {
            for time in 0..t {
                let base = b * (d + t) + time + d;
                indices.extend(
                    steps
                        .iter()
                        .enumerate()
                        .map(|(i, &delay)| (base - delay) * features + i),
                );
            }
        }
        history
            .reshape(&[history.numel()])?
            .index_select(0, &indices)?
            .reshape(&dims)?
    };
    Ok((y, vec![next]))
}

impl Step {
    fn apply(
        &self,
        x: Tensor,
        prev: Option<&[Tensor]>,
        parameters: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        if let Some(cell) = self.node.cell()? {
            let v = match prev {
                None => None,
                Some([v]) => Some(v),
                _ => return Err(invalid()),
            };
            let (y, v) = cell.multi_step_with_state(&x.transpose(0, 1)?, v)?;
            return Ok((y.transpose(0, 1)?, vec![v]));
        }
        if let Some(cell) = self.node.cuba()? {
            let prior = prev
                .map(|v| v.try_into().map_err(|_| invalid()))
                .transpose()?;
            let (y, v) = cell.multi_step_with_state(&x.transpose(0, 1)?, prior)?;
            return Ok((y.transpose(0, 1)?, v.into()));
        }
        if let NirNode::Delay { steps, .. } = &self.node {
            return delay(x, steps, prev);
        }
        if prev.is_some_and(|v| !v.is_empty()) {
            return Err(invalid());
        }
        let dims = x.shape();
        let mut target = dims[..2].to_vec();
        target.extend(&self.shape);
        if matches!(self.node, NirNode::Flatten { .. }) {
            return Ok((x.reshape(&target)?, vec![]));
        }
        let mut flat = vec![dims[0] * dims[1]];
        flat.extend(&dims[2..]);
        let frame = x.reshape(&flat)?;
        let y = match &self.node {
            NirNode::Scale(scale) => {
                let value = match parameters {
                    None => scale.clone(),
                    Some(p) => p.child(&self.name).get("scale")?.clone(),
                };
                frame.mul(&value)?
            }
            NirNode::AvgPool2d {
                kernel,
                stride,
                padding,
            }
            | NirNode::SumPool2d {
                kernel,
                stride,
                padding,
            } => {
                let mut y = nn::AvgPool2d::new(*kernel, *stride, *padding)?.forward(&frame)?;
                if matches!(self.node, NirNode::SumPool2d { .. }) {
                    y = y.scale(elements(kernel)? as f64)?;
                }
                y
            }
            _ => {
                let m = self.node.module().ok_or_else(invalid)?;
                match parameters {
                    Some(p) => m.forward_with_state(&frame, &p.child(&self.name))?,
                    None => m.forward(&frame)?,
                }
            }
        };
        Ok((y.reshape(&target)?, vec![]))
    }
}
