//! Layout adapters for multi-site F64 streaming. The one-site API uses
//! the same graph recorder and reverse sweep as a branched model.
use super::*;
use crate::{SpikeGraphDirection64, SpikeGraphGradients64, SpikeGraphTape64};

/// Device directions. An empty slice denotes zero for every entry.
#[derive(Debug, Default, Clone, Copy)]
pub struct SpikeDirection64<'a> {
    pub inputs: &'a [Option<&'a V>],
    pub parameters: &'a [Option<&'a V>],
    pub initial: Option<&'a V>,
}

/// VJP or Hessian products of the unnormalized sum of the seeded outputs.
#[derive(Debug)]
pub struct SpikeTapeGradients64 {
    pub inputs: Vec<V>,
    pub parameters: Vec<Option<V>>,
    pub initial: V,
    pub voltage: V,
}

fn check(gpu: &Gpu, v: &V, shape: &[usize]) -> Result<()> {
    v.check(gpu)?;
    if v.tokens.is_some() || v.shape() != shape {
        return Err(invalid("F64 spike tensor shape or dtype mismatch"));
    }
    Ok(())
}

fn pair(v: &V, d: Option<&V>, axis: usize) -> Result<V> {
    if axis >= v.shape().len() {
        return Err(invalid("missing F64 spike state axis"));
    }
    if let Some(d) = d {
        check(v.gpu(), d, v.shape())?;
        v.concat(d, axis)
    } else {
        v.concat(&V::allocate(v.gpu(), v.shape())?, axis)
    }
}

pub(crate) struct Dual64(pub(super) directional::Directional<V>);
impl Dual64 {
    pub(crate) fn forward(&self, x: &V, dx: &V, initial: Option<&V>) -> Result<(V, Option<V>)> {
        let p = self.0.apply([x, dx], initial, None, None, Capture::Final)?;
        let [_, out] = p.value;
        Ok((out, p.state))
    }

    pub(crate) fn reverse(
        &self,
        x: [&V; 2],
        dy: [&V; 2],
        initial: Option<&V>,
        seed: Option<&V>,
        capture: Capture,
    ) -> Result<([V; 2], Vec<V>, Option<V>)> {
        let p = self.0.apply(x, initial, Some(dy), seed, capture)?;
        Ok((p.value, p.products, p.state))
    }
}

impl Flex64 {
    fn internal(&self, v: &V, axis: usize) -> Result<V> {
        if self.standard {
            v.unsqueeze(axis as isize)
        } else {
            Ok(v.clone())
        }
    }
    fn external(&self, v: V, axis: usize) -> Result<V> {
        if self.standard {
            let mut shape = v.shape().to_vec();
            shape.remove(axis);
            v.reshape(&shape)
        } else {
            Ok(v)
        }
    }

    pub(crate) fn stateful(&self) -> bool {
        self.cell.states != 0
    }

    pub(crate) fn record(
        &self,
        x: &V,
        start: Option<&V>,
        trace: bool,
    ) -> Result<(V, V, Option<V>)> {
        let initial = start.map(|v| self.internal(v, 0)).transpose()?;
        let p = self.cell.run(
            x,
            &self.params,
            None,
            initial.as_ref(),
            None,
            if trace {
                Capture::Trace
            } else {
                Capture::Final
            },
        )?;
        let v = p.state.ok_or_else(|| invalid("missing F64 state"))?;
        let (end, history) = if trace {
            // A full-range narrow is a view. A returned one-step history
            // must not alias the next call's boundary.
            let last = v.shape()[0] - 1;
            let end = if last == 0 {
                v.spike_snapshot()?
            } else {
                v.narrow(0, last, 1)?
            };
            let end = end.reshape(&v.shape()[1..])?;
            (end, Some(self.external(v, 1)?))
        } else {
            (v, None)
        };
        Ok((p.value, self.external(end, 0)?, history))
    }

    pub(crate) fn paired(&self, v: &V, d: Option<&V>) -> Result<V> {
        let d = d.map(|t| self.internal(t, 0)).transpose()?;
        pair(&self.internal(v, 0)?, d.as_ref(), 0)
    }

    pub(crate) fn seed(&self, t: &V, state: &V, trace: bool, dual: bool) -> Result<V> {
        let axis = usize::from(trace);
        if trace && t.shape().first().is_none_or(|&n| n == 0) {
            return Err(invalid("expected [time, ..state] F64 trajectory gradient"));
        }
        check(state.gpu(), t, t.shape())?;
        if &t.shape()[axis..] != state.shape() {
            return Err(invalid("F64 spike boundary seed shape mismatch"));
        }
        let v = self.internal(t, axis)?;
        if dual { pair(&v, None, axis) } else { Ok(v) }
    }

    pub(crate) fn reverse(
        &self,
        x: &V,
        dy: &V,
        start: Option<&V>,
        seed: Option<&V>,
        capture: Capture,
    ) -> Result<(V, Vec<V>, Option<V>)> {
        let initial = start.map(|v| self.internal(v, 0)).transpose()?;
        let p = self
            .cell
            .run(x, &self.params, Some(dy), initial.as_ref(), seed, capture)?;
        Ok((p.value, p.gradients, p.state))
    }

    pub(crate) fn boundary_gradient(&self, mut v: V, dual: bool) -> Result<V> {
        if dual {
            v = v.narrow(0, self.cell.states, self.cell.states)?;
        }
        self.external(v, 0)
    }
}

/// F64 history for a single stateful site in a single-input, single-output
/// model. Standard state is one frame, custom state is [states, ..frame].
#[derive(Debug)]
pub struct SpikeTape64<'a>(pub(crate) SpikeGraphTape64<'a>);

impl SpikeTape64<'_> {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn voltage(&self) -> Option<&V> {
        self.0.voltages().first()
    }
    pub fn detach(&mut self) {
        self.0.detach()
    }
    pub fn reset(&mut self) {
        self.0.reset()
    }
    pub fn set_voltage(&mut self, v: &V) -> Result<()> {
        self.0.set_voltages(std::slice::from_ref(v))
    }
    pub fn forward(&mut self, x: &V) -> Result<V> {
        self.0.forward(x)
    }
    pub fn forward_traced(&mut self, x: &V) -> Result<(V, V)> {
        let (y, mut trace) = self.0.forward_traced(x)?;
        Ok((y, trace.remove(0)))
    }
    pub fn backward(&mut self, seeds: &[&V], terminal: Option<&V>) -> Result<SpikeTapeGradients64> {
        self.backward_traced(seeds, &[], terminal)
    }
    /// A failed seed validation leaves the tape intact. Success retains only the final state.
    pub fn backward_traced(
        &mut self,
        seeds: &[&V],
        traces: &[Option<V>],
        terminal: Option<&V>,
    ) -> Result<SpikeTapeGradients64> {
        SpikeTapeGradients64::from_single(self.0.backward_traced(seeds, traces, &[terminal])?)
    }
    /// H v for fixed output, history and terminal coefficients. Retains the tape.
    pub fn hessian_vector_product(
        &self,
        seeds: &[&V],
        traces: &[Option<V>],
        terminal: Option<&V>,
        direction: &SpikeDirection64<'_>,
    ) -> Result<SpikeTapeGradients64> {
        SpikeTapeGradients64::from_single(self.0.hessian_vector_product(
            seeds,
            traces,
            &[terminal],
            &SpikeGraphDirection64 {
                inputs: direction.inputs,
                parameters: direction.parameters,
                initial: &[direction.initial],
            },
        )?)
    }
}
impl SpikeTapeGradients64 {
    fn from_single(graph: SpikeGraphGradients64) -> Result<Self> {
        let ([initial], [voltage]) = (graph.initial.as_slice(), graph.voltages.as_slice()) else {
            return Err(invalid("expected one F64 spike site"));
        };
        Ok(Self {
            inputs: graph.inputs,
            parameters: graph.parameters,
            initial: initial.clone(),
            voltage: voltage.clone(),
        })
    }
}
