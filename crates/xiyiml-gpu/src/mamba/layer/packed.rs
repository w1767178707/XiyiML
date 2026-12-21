use super::*;
use std::collections::BTreeMap;

/// Compact rows retain the input layout. States use the original stream order.
#[derive(Debug)]
pub struct GpuMamba3PackedVjp {
    pub output: GpuTensor,
    pub state: Vec<GpuMamba3State>,
    pub grad_input: GpuTensor,
    pub grad_initial: Vec<GpuMamba3State>,
    /// Summed over streams, in Mamba3::named_parameters order.
    pub grad_parameters: Vec<GpuTensor>,
}

struct Group {
    indices: Vec<usize>,
    starts: Vec<usize>,
    time: usize,
    time_major: bool,
}

impl Group {
    fn offsets(x: &GpuTensor, offsets: &[usize]) -> Result<Vec<Self>> {
        if offsets.len() < 2
            || offsets[0] != 0
            || offsets.last() != x.shape().first()
            || offsets.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(invalid("invalid Mamba3 packed offsets"));
        }
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for (i, w) in offsets.windows(2).enumerate() {
            groups.entry(w[1] - w[0]).or_default().push(i);
        }
        Ok(groups
            .into_iter()
            .map(|(time, indices)| Self {
                starts: indices.iter().map(|&i| offsets[i]).collect(),
                indices,
                time,
                time_major: false,
            })
            .collect())
    }

    fn packed(x: &GpuPackedSequence) -> Vec<Self> {
        let sizes = x.batch_sizes();
        let mut first = 0;
        let starts: Vec<_> = sizes
            .iter()
            .map(|n| {
                let offset = first;
                first += n;
                offset
            })
            .collect();
        let mut low = 0;
        let mut groups = Vec::new();
        while low < sizes[0] {
            let time = sizes.partition_point(|&n| n > low);
            let high = sizes[time - 1];
            groups.push(Self {
                indices: (low..high)
                    .map(|i| x.sorted_indices().map_or(i, |p| p[i]))
                    .collect(),
                starts: starts[..time].iter().map(|i| i + low).collect(),
                time,
                time_major: true,
            });
            low = high;
        }
        groups
    }

    fn copy(&self, full: &GpuTensor, compact: &GpuTensor, gather: bool) -> Result<()> {
        let stride = (full.shape()[1] * 4) as u64;
        let bytes = (compact.numel() * 4 / self.starts.len()) as u64;
        full.gpu.record(|enc| {
            for (j, &row) in self.starts.iter().enumerate() {
                let (a, b) = (row as u64 * stride, j as u64 * bytes);
                if gather {
                    enc.copy_buffer_to_buffer(&full.buffer, a, &compact.buffer, b, bytes);
                } else {
                    enc.copy_buffer_to_buffer(&compact.buffer, b, &full.buffer, a, bytes);
                }
            }
            Ok(())
        })
    }

    fn gather(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let (b, t, d) = (self.indices.len(), self.time, x.shape()[1]);
        let data = if b * t == x.shape()[0] {
            x.clone()
        } else {
            let part = x.gpu.allocate(&[b * t, d])?;
            self.copy(x, &part, true)?;
            part
        };
        if self.time_major && b > 1 && t > 1 {
            data.reshape(&[t, b, d])?.transpose(0, 1)
        } else {
            data.reshape(&[b, t, d])
        }
    }

    fn scatter(&self, dst: &mut Option<GpuTensor>, part: GpuTensor, shape: &[usize]) -> Result<()> {
        let data = if self.time_major && self.indices.len() > 1 && self.time > 1 {
            part.transpose(0, 1)?
        } else {
            part
        };
        if self.indices.len() * self.time == shape[0] {
            *dst = Some(data.reshape(shape)?);
        } else {
            if dst.is_none() {
                *dst = Some(data.gpu.allocate(shape)?);
            }
            self.copy(dst.as_ref().unwrap(), &data, false)?;
        }
        Ok(())
    }

    fn stack(&self, states: &[GpuMamba3State]) -> Result<GpuMamba3State> {
        let join = |get: fn(&GpuMamba3State) -> &GpuTensor| -> Result<GpuTensor> {
            let src = get(&states[self.indices[0]]);
            if self.indices.len() == 1 {
                return Ok(src.clone());
            }
            let mut shape = src.shape().to_vec();
            shape[0] = self.indices.len();
            let out = src.gpu.allocate(&shape)?;
            let bytes = (src.numel() * 4) as u64;
            src.gpu.record(|enc| {
                for (j, &i) in self.indices.iter().enumerate() {
                    enc.copy_buffer_to_buffer(
                        &get(&states[i]).buffer,
                        0,
                        &out.buffer,
                        j as u64 * bytes,
                        bytes,
                    );
                }
                Ok(())
            })?;
            Ok(out)
        };
        Ok(GpuMamba3State {
            angle: join(|s| &s.angle)?,
            ssm: join(|s| &s.ssm)?,
            key: join(|s| &s.key)?,
            value: join(|s| &s.value)?,
        })
    }

    fn split(&self, src: GpuMamba3State, out: &mut [Option<GpuMamba3State>]) -> Result<()> {
        if self.indices.len() == 1 {
            out[self.indices[0]] = Some(src);
            return Ok(());
        }
        for (j, &i) in self.indices.iter().enumerate() {
            let row = |x: &GpuTensor| -> Result<GpuTensor> {
                let mut shape = x.shape().to_vec();
                shape[0] = 1;
                let part = x.gpu.allocate(&shape)?;
                let bytes = (part.numel() * 4) as u64;
                x.gpu.record(|enc| {
                    enc.copy_buffer_to_buffer(&x.buffer, j as u64 * bytes, &part.buffer, 0, bytes);
                    Ok(())
                })?;
                Ok(part)
            };
            out[i] = Some(GpuMamba3State {
                angle: row(&src.angle)?,
                ssm: row(&src.ssm)?,
                key: row(&src.key)?,
                value: row(&src.value)?,
            });
        }
        Ok(())
    }
}

impl GpuMamba3 {
    pub fn forward_packed(
        &self,
        x: &GpuTensor,
        offsets: &[usize],
    ) -> Result<(GpuTensor, Vec<GpuMamba3State>)> {
        self.forward_packed_with_state(x, offsets, None)
    }

    /// Each offset interval is one stream, with its own optional [1,...] initial state.
    pub fn forward_packed_with_state(
        &self,
        x: &GpuTensor,
        offsets: &[usize],
        initial: Option<&[GpuMamba3State]>,
    ) -> Result<(GpuTensor, Vec<GpuMamba3State>)> {
        self.packed_forward(x, Group::offsets(x, offsets)?, initial)
    }

    pub fn forward_packed_sequence(
        &self,
        x: &GpuPackedSequence,
    ) -> Result<(GpuPackedSequence, Vec<GpuMamba3State>)> {
        self.forward_packed_sequence_with_state(x, None)
    }

    /// States use original batch order even when the input was sorted during packing.
    pub fn forward_packed_sequence_with_state(
        &self,
        x: &GpuPackedSequence,
        initial: Option<&[GpuMamba3State]>,
    ) -> Result<(GpuPackedSequence, Vec<GpuMamba3State>)> {
        let (out, states) = self.packed_forward(x.data(), Group::packed(x), initial)?;
        Ok((x.with_data(out)?, states))
    }

    fn validate_packed(
        &self,
        x: &GpuTensor,
        groups: &[Group],
        initial: Option<&[GpuMamba3State]>,
        terminal: Option<&[GpuMamba3State]>,
    ) -> Result<usize> {
        self.gpu.check(x)?;
        if x.shape().len() != 2 || x.shape()[1] != self.config.d_model || x.tokens.is_some() {
            return Err(invalid("expected packed Mamba3 input [tokens,d_model]"));
        }
        let count = groups.iter().map(|g| g.indices.len()).sum();
        for states in [initial, terminal].into_iter().flatten() {
            if states.len() != count {
                return Err(invalid("expected one Mamba3 state per packed stream"));
            }
            for state in states {
                self.check(state, 1)?;
            }
        }
        Ok(count)
    }

    fn packed_forward(
        &self,
        x: &GpuTensor,
        groups: Vec<Group>,
        initial: Option<&[GpuMamba3State]>,
    ) -> Result<(GpuTensor, Vec<GpuMamba3State>)> {
        let count = self.validate_packed(x, &groups, initial, None)?;
        self.gpu.segment(|| {
            let mut output = None;
            let mut states = vec![None; count];
            for group in groups {
                let prior = initial.map(|s| group.stack(s)).transpose()?;
                let (y, state, _) = self.pass(&group.gather(x)?, prior.as_ref(), false)?;
                group.scatter(&mut output, y, x.shape())?;
                group.split(state, &mut states)?;
            }
            Ok((
                output.unwrap(),
                states.into_iter().map(Option::unwrap).collect(),
            ))
        })
    }

    /// Gradients use the same `[tokens,D]` offset intervals as the input.
    pub fn vjp_packed(
        &self,
        x: &GpuTensor,
        offsets: &[usize],
        initial: Option<&[GpuMamba3State]>,
        grad: &GpuTensor,
        grad_final: Option<&[GpuMamba3State]>,
    ) -> Result<GpuMamba3PackedVjp> {
        self.packed_backward(x, Group::offsets(x, offsets)?, initial, grad, grad_final)
    }

    /// The output seed and returned input gradient use compact timestep-major rows.
    pub fn vjp_packed_sequence(
        &self,
        x: &GpuPackedSequence,
        initial: Option<&[GpuMamba3State]>,
        grad: &GpuTensor,
        grad_final: Option<&[GpuMamba3State]>,
    ) -> Result<GpuMamba3PackedVjp> {
        self.packed_backward(x.data(), Group::packed(x), initial, grad, grad_final)
    }

    fn packed_backward(
        &self,
        x: &GpuTensor,
        groups: Vec<Group>,
        initial: Option<&[GpuMamba3State]>,
        grad: &GpuTensor,
        terminal: Option<&[GpuMamba3State]>,
    ) -> Result<GpuMamba3PackedVjp> {
        let count = self.validate_packed(x, &groups, initial, terminal)?;
        self.gpu.check(grad)?;
        if grad.shape() != x.shape() || grad.tokens.is_some() {
            return Err(invalid("packed Mamba3 gradient must match its input"));
        }
        self.gpu.segment(|| {
            let mut output = None;
            let mut dx = None;
            let mut states = vec![None; count];
            let mut ds = vec![None; count];
            let mut dw: Vec<GpuTensor> = Vec::new();
            for group in groups {
                let prior = initial.map(|s| group.stack(s)).transpose()?;
                let end = terminal.map(|s| group.stack(s)).transpose()?;
                let (y, state, tape) = self.pass(&group.gather(x)?, prior.as_ref(), true)?;
                let (gx, gs, gw) = self.reverse(tape, &group.gather(grad)?, end.as_ref())?;
                group.scatter(&mut output, y, x.shape())?;
                group.scatter(&mut dx, gx, x.shape())?;
                group.split(state, &mut states)?;
                group.split(gs, &mut ds)?;
                if dw.is_empty() {
                    dw = gw;
                } else {
                    for (a, b) in dw.iter_mut().zip(gw) {
                        *a = a.add(&b)?;
                    }
                }
            }
            Ok(GpuMamba3PackedVjp {
                output: output.unwrap(),
                state: states.into_iter().map(Option::unwrap).collect(),
                grad_input: dx.unwrap(),
                grad_initial: ds.into_iter().map(Option::unwrap).collect(),
                grad_parameters: dw,
            })
        })
    }
}
