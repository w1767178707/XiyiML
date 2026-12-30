//! Analytic forward-over-reverse for a retained spike tape.
//! Use the routing plan's ordinary dual rules on stateless edges and carry a
//! second component for every state and every boundary adjoint.
use super::temporal_dual::Operation;
use super::*;
use crate::spikes::Capture;

// Stochastic and statistics-updating layers must not be sampled again
// during a product on an already recorded tape.
fn check_layers(layers: &[Kernel<'_>]) -> Result<()> {
    for layer in layers {
        match layer {
            Kernel::Spikes(..)
            | Kernel::Temporal(_)
            | Kernel::Linear(..)
            | Kernel::Conv(..)
            | Kernel::Act(_)
            | Kernel::Identity
            | Kernel::Flatten(_)
            | Kernel::Softmax(..)
            | Kernel::Softmin(_)
            | Kernel::Glu(_)
            | Kernel::Parameter { .. }
            | Kernel::Dropout(_)
            | Kernel::RRelu(_)
            | Kernel::Pool(..)
            | Kernel::Adaptive(..)
            | Kernel::PoolNd(_)
            | Kernel::BatchNorm(_)
            | Kernel::ChannelNorm(_)
            | Kernel::Norm(..)
            | Kernel::PRelu(_)
            | Kernel::LocalNorm(_)
            | Kernel::Bilinear(..)
            | Kernel::Rearrange(_)
            | Kernel::Resample(_)
            | Kernel::Softmax2d => {}
            Kernel::Registered(r) if r.recurrence().is_some() => {}
            _ => {
                return Err(invalid("unsupported layer on this retained spike tape HVP"));
            }
        }
    }
    Ok(())
}

struct Site {
    op: Operation,
    standard: bool,
    layer: usize,
    slot: usize,
}

impl Site {
    fn pair(&self, x: &GpuTensor, t: Option<&GpuTensor>, axis: usize) -> Result<GpuTensor> {
        if x.tokens.is_some() || x.shape().len() < axis + usize::from(!self.standard) {
            return Err(invalid(
                "spike state and trajectory directions require floating state tensors",
            ));
        }
        let t = tangent(x, t)?;
        if self.standard {
            x.unsqueeze(axis as isize)?
                .concat(&t.unsqueeze(axis as isize)?, axis)
        } else {
            x.concat(&t, axis)
        }
    }

    fn product(&self, state: &GpuTensor) -> Result<GpuTensor> {
        let n = state.shape()[0] / 2;
        let result = state.narrow(0, n, n)?;
        if self.standard {
            result.reshape(&state.shape()[1..])
        } else {
            Ok(result)
        }
    }
}

struct Sweep<'a> {
    values: Vec<Dual>,
    rules: Vec<Rule<'a>>,
    initial: Vec<Option<GpuTensor>>,
}

// Advance both components of every boundary state. Slots are in graph order.
fn record<'a>(
    route: &Routing,
    chunk: &'a stream::Chunk<'_>,
    weights: &'a [Vec<GpuTensor>],
    sites: &[Site],
    state: &mut [Option<GpuTensor>],
    dx: Option<&GpuTensor>,
) -> Result<Sweep<'a>> {
    let input = &chunk.values[0];
    let mut values = vec![Dual(input.clone(), tangent(input, dx)?)];
    let mut rules = Vec::with_capacity(route.steps.len());
    let initial = state.to_vec();
    let mut k = 0;
    for (j, s) in route.steps.iter().enumerate() {
        if let Some(site) = sites.get(k).filter(|site| site.slot == j + 1) {
            let x = &values[s.a];
            let pass =
                site.op
                    .apply([&x.0, &x.1], state[k].as_ref(), None, None, Capture::Final)?;
            let [y, t] = pass.value;
            values.push(Dual(y, t));
            state[k] = pass.state;
            rules.push(Rule::Stop);
            k += 1;
        } else if let Op::Layer(layer) = s.op
            && let Some((y, rule)) = Layer::replay(
                &chunk.layers[layer],
                &values[s.a],
                &chunk.values[j + 1],
                &weights[layer],
            )?
        {
            values.push(y);
            rules.push(Rule::Layer(layer, rule));
        } else {
            let (v, r) = s.pushforward(&values, &values[..1], &chunk.layers, weights)?;
            values.push(v);
            rules.push(r);
        }
    }
    Ok(Sweep {
        values,
        rules,
        initial,
    })
}

impl SpikeTape<'_, '_> {
    /// Hessian-vector product of a sum of dot products with fixed spike,
    /// trajectory and terminal seeds. Does not consume the tape. Directions
    /// are in chronological input order, parameter_ids order and state-slot
    /// order respectively. An empty slice means zero. Nonzero initial
    /// directions require explicit starting states via set_voltages.
    pub fn hessian_vector_product(
        &self,
        seeds: &[&GpuTensor],
        traces: &[&[Option<GpuTensor>]],
        terminal: &[Option<GpuTensor>],
        direction: &GraphDirection<'_>,
        initial_direction: &[Option<&GpuTensor>],
    ) -> Result<SpikeTapeGradients> {
        self.validate_seeds(seeds, traces, terminal)?;
        let slots = self.state_slots();
        if (!direction.inputs.is_empty() && direction.inputs.len() != self.len())
            || (!initial_direction.is_empty() && initial_direction.len() != slots.len())
        {
            return Err(invalid(
                "spike HVP directions must match recorded calls and states",
            ));
        }
        let net = self.stream.net;
        let gpu = &net.gpu;
        net.with_routing(|route, layers, params| {
            gpu.segment(|| {
                check_layers(layers)?;
                let weights = parameter_directions(layers, params, direction)?;
                let mut sites = Vec::new();
                let mut state = Vec::new();
                let mut carry = Vec::new();
                for (k, &slot) in slots.iter().enumerate() {
                    let Op::Layer(layer) = route.steps[slot - 1].op else {
                        return Err(invalid("invalid spike layer slot"));
                    };
                    let op = Operation::from_layer(&layers[layer], &weights[layer], gpu)?
                        .ok_or_else(|| invalid("unsupported spike HVP cell"))?;
                    let site = Site {
                        op,
                        slot,
                        standard: !matches!(layers[layer], Kernel::Registered(_)),
                        layer,
                    };
                    let dir = initial_direction.get(k).copied().flatten();
                    state.push(match self.chunks[0].initial.get(k) {
                        Some(v) => Some(site.pair(v, dir, 0)?),
                        None if dir.is_some() => {
                            return Err(invalid(
                                "set explicit voltages before supplying initial-state directions",
                            ));
                        }
                        None => None,
                    });
                    carry.push(
                        terminal
                            .get(k)
                            .and_then(Option::as_ref)
                            .map(|v| site.pair(v, None, 0))
                            .transpose()?,
                    );
                    sites.push(site);
                }

                let mut recorded = Vec::with_capacity(self.len());
                for (i, chunk) in self.chunks.iter().enumerate() {
                    let dx = direction.inputs.get(i).copied().flatten();
                    let sweep = record(route, chunk, &weights, &sites, &mut state, dx)?;
                    recorded.push(sweep);
                }
                let mut grads: Vec<_> = params
                    .iter()
                    .map(|v| vec![None::<GpuTensor>; v.len()])
                    .collect();
                let mut weight = |l, k, v| add_product(params, &mut grads, l, k, v);
                let mut inputs = Vec::with_capacity(self.len());
                for (
                    i,
                    Sweep {
                        values,
                        rules,
                        initial,
                    },
                ) in recorded.into_iter().enumerate().rev()
                {
                    let mut adj = vec![None; values.len()];
                    let out = route.outputs[0];
                    check(seeds[i], &values[out].0)?;
                    adj[out] = Some(Dual(seeds[i].clone(), gpu.allocate(seeds[i].shape())?));
                    for (j, rule) in rules.into_iter().enumerate().rev() {
                        let s = &route.steps[j];
                        let upstream = adj[j + 1].take();
                        let mut feed = |idx: usize, g: Dual| {
                            accumulate(&mut adj[idx], g.map(|v| v.fold_to(values[idx].0.shape()))?)
                        };
                        if let Ok(k) = slots.binary_search(&(j + 1)) {
                            let site = &sites[k];
                            let g = match upstream {
                                Some(g) => g,
                                None => {
                                    let zero = gpu.allocate(values[j + 1].0.shape())?;
                                    Dual(zero.clone(), zero)
                                }
                            };
                            let trace = traces
                                .get(i)
                                .and_then(|t| t.get(k))
                                .and_then(Option::as_ref)
                                .map(|v| site.pair(v, None, 1))
                                .transpose()?;
                            let (seed, capture) =
                                crate::spikes::state_seed(gpu, trace.as_ref(), carry[k].as_ref())?;
                            let x = &values[s.a];
                            let pass = site.op.apply(
                                [&x.0, &x.1],
                                initial[k].as_ref(),
                                Some([&g.0, &g.1]),
                                seed.as_ref(),
                                capture,
                            )?;
                            carry[k] = pass.state;
                            let [a, b] = pass.value;
                            feed(s.a, Dual(a, b))?;
                            for (p, v) in pass.products.into_iter().enumerate() {
                                weight(site.layer, p, v)?;
                            }
                        } else if let Some(g) = upstream {
                            rule.pullback(s, &values, &values[j + 1], g, &mut feed, &mut weight)?;
                        }
                    }
                    inputs.push(adj[0].take().map(|v| v.1));
                }
                inputs.reverse();
                let initial = sites
                    .iter()
                    .zip(carry)
                    .map(|(s, v)| v.map(|v| s.product(&v)).transpose())
                    .collect::<Result<_>>()?;
                Ok(SpikeTapeGradients {
                    inputs,
                    initial,
                    parameters: grads.into_iter().flatten().collect(),
                    voltages: self.voltages().to_vec(),
                })
            })
        })
    }
}
