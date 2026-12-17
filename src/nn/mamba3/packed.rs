use super::*;
use crate::nn::{PackedSequence, invert_permutation};
use std::collections::BTreeMap;

impl Mamba3State {
    fn join(states: &[Self], order: &[usize]) -> Result<Self> {
        if order.len() == 1 {
            return Ok(states[order[0]].clone());
        }
        let join = |get: fn(&Self) -> &Tensor| {
            Tensor::concat(
                &order
                    .iter()
                    .map(|&i| get(&states[i]).clone())
                    .collect::<Vec<_>>(),
                0,
            )
        };
        Ok(Self {
            angle: join(|s| &s.angle)?,
            ssm: join(|s| &s.ssm)?,
            key: join(|s| &s.key)?,
            value: join(|s| &s.value)?,
        })
    }

    fn row(&self, i: usize) -> Result<Self> {
        if self.angle.shape()[0] == 1 {
            return Ok(self.clone());
        }
        Ok(Self {
            angle: self.angle.narrow(0, i, 1)?,
            ssm: self.ssm.narrow(0, i, 1)?,
            key: self.key.narrow(0, i, 1)?,
            value: self.value.narrow(0, i, 1)?,
        })
    }
}

impl Mamba3 {
    pub(super) fn validate_state(&self, s: &Mamba3State, b: usize, dtype: DType) -> Result<()> {
        let Layout { h, f, p, n, r, .. } = self.layout;
        if s.angle.shape() != [b, h, f]
            || s.ssm.shape() != [b, h, p, n]
            || s.key.shape() != [b, h, r, n]
            || s.value.shape() != [b, h, p]
            || [&s.angle, &s.ssm, &s.key, &s.value]
                .iter()
                .any(|x| x.dtype() != dtype)
        {
            return Err(invalid("cache shape or dtype mismatch"));
        }
        Ok(())
    }

    /// Each pair of successive offsets delimits an independent sequence in `[tokens, D]`.
    pub fn forward_packed(
        &self,
        x: &Tensor,
        offsets: &[usize],
    ) -> Result<(Tensor, Vec<Mamba3State>)> {
        self.forward_packed_with_state(x, offsets, None)
    }

    /// The state of each stream has a singleton batch axis and remains differentiable.
    pub fn forward_packed_with_state(
        &self,
        x: &Tensor,
        offsets: &[usize],
        initial: Option<&[Mamba3State]>,
    ) -> Result<(Tensor, Vec<Mamba3State>)> {
        if x.ndim() != 2
            || offsets.len() < 2
            || offsets[0] != 0
            || offsets.last() != x.shape().first()
            || offsets.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid(
                "packed offsets must strictly increase from zero to token count",
            ));
        }
        let lengths = offsets.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
        self.run_packed(x, &lengths, initial, |i, t| offsets[i] + t)
    }

    pub fn forward_packed_sequence(
        &self,
        x: &PackedSequence,
    ) -> Result<(PackedSequence, Vec<Mamba3State>)> {
        self.forward_packed_sequence_with_state(x, None)
    }

    /// Consume compact timestep-major rows. Both state lists use original batch order.
    pub fn forward_packed_sequence_with_state(
        &self,
        x: &PackedSequence,
        initial: Option<&[Mamba3State]>,
    ) -> Result<(PackedSequence, Vec<Mamba3State>)> {
        let lengths = x.lengths()?;
        let mut first = 0;
        let starts = x
            .batch_sizes
            .iter()
            .map(|size| {
                let offset = first;
                first += size;
                offset
            })
            .collect::<Vec<_>>();
        let (y, states) = self.run_packed(&x.data, &lengths, initial, |i, t| {
            starts[t] + x.unsorted_indices.as_ref().map_or(i, |p| p[i])
        })?;
        Ok((x.with_data(y)?, states))
    }

    fn run_packed(
        &self,
        x: &Tensor,
        lengths: &[usize],
        initial: Option<&[Mamba3State]>,
        row: impl Fn(usize, usize) -> usize,
    ) -> Result<(Tensor, Vec<Mamba3State>)> {
        if x.ndim() != 2 || x.shape()[1] != self.config.d_model {
            return Err(invalid("expected packed input [tokens,d_model]"));
        }
        if let Some(states) = initial {
            if states.len() != lengths.len() {
                return Err(invalid("expected one state per packed stream"));
            }
            for s in states {
                self.validate_state(s, 1, x.dtype())?;
            }
        }
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &len) in lengths.iter().enumerate() {
            groups.entry(len).or_default().push(i);
        }
        let mut rows = Vec::with_capacity(x.shape()[0]);
        for (&time, order) in &groups {
            for &i in order {
                rows.extend((0..time).map(|t| row(i, t)));
            }
        }
        let permuted = rows.iter().enumerate().any(|(i, &r)| i != r);
        let data = if permuted {
            x.gather_rows(&rows)?
        } else {
            x.clone()
        };
        let mut ys = Vec::with_capacity(groups.len());
        let mut states = vec![None; lengths.len()];
        let mut start = 0;
        let d = self.config.d_model;
        for (time, order) in groups {
            let b = order.len();
            let prior = initial.map(|s| Mamba3State::join(s, &order)).transpose()?;
            let input = if b == lengths.len() {
                data.clone()
            } else {
                data.narrow(0, start, b * time)?
            };
            let (y, state) =
                self.forward_sequence(&input.reshape(&[b, time, d])?, prior.as_ref())?;
            ys.push(y.reshape(&[b * time, d])?);
            for (j, i) in order.into_iter().enumerate() {
                states[i] = Some(state.row(j)?);
            }
            start += b * time;
        }
        let y = if ys.len() == 1 {
            ys.remove(0)
        } else {
            Tensor::concat(&ys, 0)?
        };
        let out = if permuted {
            y.gather_rows(&invert_permutation(&rows)?)?
        } else {
            y
        };
        Ok((out, states.into_iter().map(Option::unwrap).collect()))
    }
}
