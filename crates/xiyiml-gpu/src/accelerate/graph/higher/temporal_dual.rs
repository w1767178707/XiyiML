//! Forward-over-reverse for temporal cells. The windows themselves are linear,
//! so the original device scans can also carry tangent and adjoint histories.
use super::*;
use crate::spikes::Capture;
use crate::temporal::Op as Kind;
use registry::flex::{
    Recurrence,
    directional::{Directional, Product},
};
use xiyiml::snn::flex::{FlexExpression::*, FlexProgram};

pub(super) enum Operation {
    Cell(Directional),
    Projection(Box<Projection>),
}

impl Operation {
    pub(super) fn from_layer(
        layer: &Kernel<'_>,
        dw: &[GpuTensor],
        gpu: &Gpu,
    ) -> Result<Option<Self>> {
        let Kernel::Temporal(op) = layer else {
            return Ok(Directional::from_layer(layer, dw, gpu)?.map(Self::Cell));
        };
        if let Kind::Filter(rate) = op.op {
            // v' = v - (1-x) v sigmoid(w) + x. Same order as temporal.wgsl.
            let cell = op.derivatives.compiled(|| {
                let first = 2 + usize::from(rate.is_none());
                let mut ops = vec![Scale(0, -1.), Offset(first, 1.), Mul(first + 1, 1)];
                if let Some(rate) = rate {
                    ops.push(Scale(first + 2, rate));
                } else {
                    ops.extend([Sigmoid(2), Mul(first + 2, first + 3)]);
                }
                let loss = first + ops.len() - 1;
                ops.extend([Sub(1, loss), Add(loss + 1, 0)]);
                let program = FlexProgram {
                    inputs: 1,
                    initial: vec![0.],
                    ops,
                    outputs: vec![loss + 2],
                    next: vec![loss + 2],
                    trainable: vec![true; dw.len()],
                };
                Recurrence::compile(
                    gpu,
                    std::sync::Arc::new(program),
                    vec![vec![]; 2 * dw.len()],
                    vec![None; 2 * dw.len()],
                    op.mode,
                    false,
                    true,
                )
            })?;
            return Ok(Some(Self::Cell(Directional {
                cell,
                params: [op.parameters(), dw].concat(),
            })));
        }
        let mut map = (**op).clone();
        let spike = if let Kind::Project(_, s) = op.op {
            let rate = map.separate_readout();
            let cell = op.derivatives.compiled(|| {
                let program = FlexProgram {
                    inputs: 1,
                    initial: vec![],
                    ops: vec![Spike(0, s)],
                    outputs: vec![1],
                    next: vec![],
                    trainable: vec![],
                };
                Recurrence::compile(
                    gpu,
                    std::sync::Arc::new(program),
                    vec![],
                    vec![],
                    op.mode,
                    rate,
                    true,
                )
            })?;
            Some(Directional {
                cell,
                params: Vec::new(),
            })
        } else {
            None
        };
        let direction = if dw.is_empty() {
            None
        } else {
            let mut dir = map.clone();
            dir.params = dw.to_vec();
            if matches!(op.op, Kind::Norm(..)) {
                dir.weight_only();
            }
            Some(dir)
        };
        Ok(Some(Self::Projection(Box::new(Projection {
            map,
            direction,
            spike,
        }))))
    }

    pub(super) fn apply(
        &self,
        x: [&GpuTensor; 2],
        initial: Option<&GpuTensor>,
        dy: Option<[&GpuTensor; 2]>,
        terminal: Option<&GpuTensor>,
        capture: Capture,
    ) -> Result<Product> {
        match self {
            Self::Cell(op) => op.apply(x, initial, dy, terminal, capture),
            Self::Projection(op) => op.apply(x, initial, dy, terminal, capture),
        }
    }
}

/// A delay, vote, NeuNorm or PSN projection. NeuNorm's state update is linear
/// in the input and the boundary. Only the readout multiplies that state by
/// the weight. PSN has an affine projection followed by a surrogate spike.
pub(super) struct Projection {
    map: GpuTemporal,
    direction: Option<GpuTemporal>,
    spike: Option<Directional>,
}

fn components(pair: Option<&GpuTensor>, axis: usize) -> Result<[Option<GpuTensor>; 2]> {
    let Some(x) = pair else {
        return Ok([None, None]);
    };
    if x.shape().get(axis) != Some(&2) {
        return Err(invalid("expected a temporal state with a paired direction"));
    }
    let mut shape = x.shape().to_vec();
    shape.remove(axis);
    let part = |i| x.narrow(axis, i, 1)?.reshape(&shape).map(Some);
    Ok([part(0)?, part(1)?])
}

struct Pass {
    value: GpuTensor,
    state: Option<GpuTensor>,
    weights: Vec<GpuTensor>,
}

impl Pass {
    fn run(
        op: &GpuTemporal,
        x: &GpuTensor,
        initial: Option<&GpuTensor>,
        dy: Option<&GpuTensor>,
        terminal: Option<&GpuTensor>,
        capture: Capture,
    ) -> Result<Self> {
        if capture != Capture::None {
            let g = op.stream(x, initial, dy, terminal, capture)?;
            Ok(Self {
                value: g.value,
                state: Some(g.state),
                weights: g.weights,
            })
        } else if let Some(g) = dy {
            let r = op.vjp(x, g)?;
            Ok(Self {
                value: r.grad_input,
                state: None,
                weights: r.grad_parameters,
            })
        } else {
            Ok(Self {
                value: op.forward(x)?,
                state: None,
                weights: Vec::new(),
            })
        }
    }
    fn finish(self, tangent: Self) -> Result<Product> {
        let state = match (self.state, tangent.state) {
            (Some(a), Some(b)) => Some(a.unsqueeze(0)?.concat(&b.unsqueeze(0)?, 0)?),
            (None, None) => None,
            _ => return Err(invalid("inconsistent temporal derivative state")),
        };
        Ok(Product {
            value: [self.value, tangent.value],
            state,
            products: tangent.weights,
        })
    }
}

impl Projection {
    fn apply(
        &self,
        [x, dx]: [&GpuTensor; 2],
        initial: Option<&GpuTensor>,
        dy: Option<[&GpuTensor; 2]>,
        terminal: Option<&GpuTensor>,
        capture: Capture,
    ) -> Result<Product> {
        let [start, dstart] = components(initial, 0)?;
        let [v, dv] = [start.as_ref(), dstart.as_ref()];
        // Only the two boundary pullbacks consume trajectory seeds.
        // Reconstructing projected inputs never needs a T-by-window trace.
        let forward_capture = if capture == Capture::Trace {
            Capture::Final
        } else {
            capture
        };
        let forward = |map: &GpuTemporal, input: &GpuTensor, boundary: Option<&GpuTensor>| {
            Pass::run(map, input, boundary, None, None, forward_capture)
        };

        // d(Wx+b) = W dx + dW x + db.
        let mut incoming = dy.map(|[a, b]| [a.clone(), b.clone()]);
        if dy.is_none() || self.spike.is_some() {
            let primal = forward(&self.map, x, v)?;
            let mut linear = self.map.clone();
            if self.spike.is_some() {
                linear.weight_only();
            }
            let mut tangent = forward(&linear, dx, dv)?;
            if let Some(dir) = &self.direction {
                let cross = forward(dir, x, v)?;
                tangent.value = tangent.value.add(&cross.value)?;
            }
            if let Some(spike) = &self.spike {
                let g = spike.apply(
                    [&primal.value, &tangent.value],
                    None,
                    dy,
                    None,
                    Capture::None,
                )?;
                if dy.is_none() {
                    return Ok(Product {
                        value: g.value,
                        ..primal.finish(tangent)?
                    });
                }
                incoming = Some(g.value);
            } else {
                return primal.finish(tangent);
            }
        }

        let [g, dg] = incoming.ok_or_else(|| invalid("missing temporal adjoint"))?;
        let [end, dend] = components(terminal, usize::from(capture == Capture::Trace))?;
        let reverse = |map: &GpuTemporal,
                       input: &GpuTensor,
                       init: Option<&GpuTensor>,
                       seed: &GpuTensor,
                       boundary: Option<&GpuTensor>| {
            Pass::run(map, input, init, Some(seed), boundary, capture)
        };
        let primal = reverse(&self.map, x, v, &g, end.as_ref())?;
        let mut tangent = reverse(&self.map, x, v, &dg, dend.as_ref())?;
        if let Some(dir) = &self.direction {
            // One extra VJP computes both mixed products. The queue
            // adjoint is linear, and the bias derivative only depends on dg.
            let mixed = Pass::run(dir, dx, dv, Some(&g), None, forward_capture)?;
            tangent.value = tangent.value.add(&mixed.value)?;
            if let (Some(state), Some(extra)) = (&mut tangent.state, mixed.state) {
                *state = state.add(&extra)?;
            }
            tangent.weights[0] = tangent.weights[0].add(&mixed.weights[0])?;
        }
        primal.finish(tangent)
    }
}
