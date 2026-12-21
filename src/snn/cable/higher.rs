//! Opt-in, differentiable replay of the CPU trajectory. The ordinary scan owns
//! convergence, validation, and the primal values even at F32 frame boundaries.
use super::{HhReadout, HhSolver, Spec, Surrogate, cpu};
use crate::{
    DType, Error, Result, Tensor, is_grad_enabled, linalg,
    snn::{
        Scalar,
        dynamics::{Arena, Symbol},
        ionic::hh_rates,
    },
};

fn unpack<'a>(arena: &'a Arena, x: &Tensor) -> Result<Vec<Symbol<'a>>> {
    let flat = x.flatten()?.to_dtype(DType::F64)?;
    let values = (0..flat.numel())
        .map(|i| arena.insert(flat.select(0, i as isize)))
        .collect();
    arena.check()?;
    Ok(values)
}

fn pack(x: &[Symbol<'_>]) -> Result<Tensor> {
    Tensor::stack(&x.iter().map(|s| s.tensor()).collect::<Vec<_>>(), 0)
}

struct Node<'a> {
    area: Symbol<'a>,
    axial: Symbol<'a>,
    g: [Symbol<'a>; 3],
    e: [Symbol<'a>; 3],
    c_dt: Symbol<'a>,
    rate_dt: [Symbol<'a>; 3],
}

struct Replay<'a> {
    spec: &'a Spec,
    arena: &'a Arena,
    nodes: Vec<Node<'a>>,
    // Maximum conductance and fraction of relaxation per substep.
    edges: Vec<(Symbol<'a>, Symbol<'a>)>,
    coupled: bool,
}

impl<'a> Replay<'a> {
    fn new(
        spec: &'a Spec,
        arena: &'a Arena,
        channels: &Tensor,
        gains: Option<&Tensor>,
        geometry: Option<&Tensor>,
    ) -> Result<Self> {
        let params = unpack(arena, channels)?;
        let gains = gains
            .map(|x| unpack(arena, x))
            .transpose()?
            .unwrap_or_default();
        let geometry = geometry
            .map(|x| unpack(arena, x))
            .transpose()?
            .unwrap_or_default();
        let scale = |i| geometry.get(i).copied().unwrap_or(Symbol::constant(0.));
        let dt = spec.base.dt / spec.substeps as f64;
        let base = spec.base.conductances();
        let tree = spec.morphology.nodes();
        let half = |i: usize| {
            let r = tree[i].half_resistance_ohm();
            if r == 0. {
                Symbol::constant(0.)
            } else {
                (scale(3 * i + 1) - scale(3 * i) * 2.).exp() * r
            }
        };
        let mut nodes = Vec::with_capacity(tree.len());
        for (i, node) in tree.iter().enumerate() {
            let p = &params[10 * i..];
            let d = scale(3 * i);
            let cylinder = node.half_resistance_ohm() > 0.;
            let area = (d + if cylinder { scale(3 * i + 1) } else { d }).exp() * node.area_cm2;
            let axial = if let Some(parent) = node.parent {
                let g = if cylinder {
                    Symbol::constant(1000.) / (half(parent) + half(i))
                } else {
                    Symbol::constant(node.axial_ms)
                };
                g * scale(3 * i + 2).exp()
            } else {
                Symbol::constant(0.)
            };
            nodes.push(Node {
                area: area * 1e5,
                axial: axial * 1e5,
                g: std::array::from_fn(|j| p[j].exp() * base[j]),
                e: [p[3], p[4], p[5]],
                c_dt: p[6].exp() * spec.base.capacitance / dt,
                rate_dt: std::array::from_fn(|j| p[7 + j].exp() * (dt * spec.base.rate_scale)),
            });
        }
        let edges = spec
            .synapses
            .iter()
            .enumerate()
            .map(|(i, edge)| {
                let tau = scale(3 * tree.len() + i).exp() * edge.tau;
                let z = Symbol::constant(dt) / tau;
                let mix = if spec.solver == HhSolver::Implicit {
                    Symbol::constant(dt) / (tau + dt)
                } else if !z.value().is_finite() {
                    Symbol::constant(1.)
                } else {
                    -(-z).exp_m1()
                };
                (gains[i].exp() * edge.g_max, mix)
            })
            .collect();
        arena.check()?;
        Ok(Self {
            spec,
            arena,
            nodes,
            edges,
            coupled: tree.iter().any(|node| node.parent.is_some()),
        })
    }

    fn gates(&self, old: &[Symbol<'a>], v: &[Symbol<'a>]) -> Vec<Symbol<'a>> {
        let mut next = old.to_vec();
        for (i, node) in self.nodes.iter().enumerate() {
            for (j, r) in hh_rates(v[i]).into_iter().enumerate() {
                let k = 4 * i + 1 + j;
                let total = r.open + r.close;
                let z = node.rate_dt[j] * total;
                let mix = match self.spec.solver {
                    HhSolver::RushLarsen => -(-z).exp_m1(),
                    _ => z / (z + 1.),
                };
                next[k] = old[k] + mix * (r.open / total - old[k]);
            }
        }
        let one = Symbol::constant(1.);
        for (i, edge) in self.spec.synapses.iter().enumerate() {
            let k = 4 * self.nodes.len() + i;
            let x = (v[edge.pre] - edge.v_half) / edge.slope;
            let open = if x.value() < 0. {
                let ex = x.exp();
                ex / (ex + 1.)
            } else {
                one / ((-x).exp() + 1.)
            };
            next[k] = old[k] + self.edges[i].1 * (open - old[k]);
        }
        next
    }

    // Rows for the change in voltage. Axial terms enter the tree solve or
    // the fully implicit residual below.
    fn rows(
        &self,
        old: &[Symbol<'a>],
        next: &[Symbol<'a>],
        input: &[Symbol<'a>],
    ) -> (Vec<Symbol<'a>>, Vec<Symbol<'a>>) {
        let mut d = Vec::with_capacity(self.nodes.len());
        let mut b = input.to_vec();
        for (i, node) in self.nodes.iter().enumerate() {
            let (m, h, n) = (next[4 * i + 1], next[4 * i + 2], next[4 * i + 3]);
            let currents = [
                node.g[0] * m * m * m * h,
                node.g[1] * n * n * n * n,
                node.g[2],
            ];
            d.push(node.c_dt);
            for (g, e) in currents.into_iter().zip(node.e) {
                d[i] = d[i] + g;
                b[i] = b[i] + g * (e - old[4 * i]);
            }
        }
        for (i, edge) in self.spec.synapses.iter().enumerate() {
            let g = self.edges[i].0 * next[4 * self.nodes.len() + i];
            let p = edge.post;
            d[p] = d[p] + g;
            b[p] = b[p] + g * (Symbol::constant(edge.e_rev) - old[4 * p]);
        }
        for (i, node) in self.nodes.iter().enumerate() {
            d[i] = d[i] * node.area;
            b[i] = b[i] * node.area;
        }
        (d, b)
    }

    fn split(&self, old: &[Symbol<'a>], input: &[Symbol<'a>]) -> Vec<Symbol<'a>> {
        let v: Vec<_> = old
            .iter()
            .step_by(4)
            .take(self.nodes.len())
            .copied()
            .collect();
        let mut next = self.gates(old, &v);
        let (mut d, mut b) = self.rows(old, &next, input);
        let tree = self.spec.morphology.nodes();
        for (i, node) in tree.iter().enumerate().rev() {
            let axial = self.nodes[i].axial;
            let pivot = d[i] + axial;
            if let Some(p) = node.parent {
                let ratio = axial / pivot;
                d[p] = d[p] + ratio * d[i];
                b[p] = b[p] + (ratio * b[i] + ratio * d[i] * (v[i] - v[p]));
                d[i] = ratio;
            }
            b[i] = b[i] / pivot;
        }
        for (i, node) in tree.iter().enumerate() {
            if let Some(p) = node.parent {
                b[i] = b[i] + d[i] * (b[p] + (v[p] - v[i]));
            }
            next[4 * i] = v[i] + b[i];
        }
        next
    }

    fn residual(
        &self,
        old: &[Symbol<'a>],
        input: &[Symbol<'a>],
        candidate: &Tensor,
    ) -> Result<Tensor> {
        let v = unpack(self.arena, candidate)?;
        let next = self.gates(old, &v);
        let (d, mut b) = self.rows(old, &next, input);
        for (i, node) in self.spec.morphology.nodes().iter().enumerate() {
            b[i] = b[i] - d[i] * (v[i] - old[4 * i]);
            if let Some(p) = node.parent {
                let flow = self.nodes[i].axial * (v[p] - v[i]);
                b[i] = b[i] + flow;
                b[p] = b[p] - flow;
            }
        }
        self.arena.check()?;
        pack(&b)
    }

    // At a converged root, the map v -> v - J^-1 F(v,p) has zero derivative
    // w.r.t. v when J = F_v. One correction gives the exact implicit tangent,
    // a second gives its derivative, including mixed terms. Subtracting the
    // detached residual keeps the primal and linearization point unchanged.
    // This differentiates the equation even if Picard stopped after one step.
    fn implicit(
        &self,
        old: &[Symbol<'a>],
        input: &[Symbol<'a>],
        solved: &[f64],
    ) -> Result<Vec<Symbol<'a>>> {
        let n = self.nodes.len();
        let probe = Tensor::parameter(solved.iter().step_by(4).take(n).copied().collect(), [n])?;
        // F_v holds the previous state and current fixed. Keep earlier
        // substeps outside the local Jacobian traversal.
        let fixed = |x: &[Symbol<'a>]| {
            x.iter()
                .map(|s| Symbol::constant(s.value()))
                .collect::<Vec<_>>()
        };
        let f = self.residual(&fixed(old), &fixed(input), &probe)?;
        let diagonal = !self.coupled && self.edges.is_empty();
        let jac = if diagonal {
            let j = f
                .sum()?
                .gradients(std::slice::from_ref(&probe), None, false)?
                .remove(0);
            if j.data().iter().any(|x| !x.is_finite() || *x == 0.) {
                return Err(Error::Autograd(
                    "singular implicit HH voltage Jacobian".into(),
                ));
            }
            j
        } else {
            f.jacobian(&probe, false)?
        };
        let mut v = probe.detach();
        for _ in 0..2 {
            let r = self.residual(old, input, &v)?;
            let delta = r.sub(&r.detach())?;
            let correction = if diagonal {
                delta.div(&jac)?
            } else {
                linalg::solve(&jac, &delta)?
            };
            v = v.sub(&correction)?;
        }
        let v = unpack(self.arena, &v)?;
        let mut next = self.gates(old, &v);
        for (i, &value) in v.iter().enumerate() {
            next[4 * i] = value;
        }
        Ok(next)
    }
}

pub(super) fn run(
    spec: &Spec,
    input: &Tensor,
    initial: Option<&Tensor>,
    channels: &Tensor,
    gains: Option<&Tensor>,
    geometry: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let shape = input.shape();
    let n = spec.morphology.len();
    let width = 4 * n + spec.synapses.len();
    let batch = input.numel() / shape[0] / n;
    let mut end_shape = shape[1..shape.len() - 1].to_vec();
    end_shape.push(width);
    let dtype = input.dtype();
    let record = is_grad_enabled()
        && [input, channels]
            .into_iter()
            .chain(gains)
            .chain(geometry)
            .chain(initial)
            .any(Tensor::requires_grad);
    let (values, tape) = cpu::forward(
        spec,
        (
            &channels.data(),
            &gains.map(Tensor::data).unwrap_or_default(),
            &geometry.map(Tensor::data).unwrap_or_default(),
        ),
        &input.data(),
        batch,
        initial.map(Tensor::data).as_deref(),
        dtype,
        record,
    )?;
    let Some(tape) = tape else {
        let (y, end) = values.split_at(input.numel());
        return Ok((
            Tensor::new_with_dtype(y.to_vec(), shape, dtype)?,
            Tensor::new_with_dtype(end.to_vec(), end_shape, dtype)?,
        ));
    };
    drop(values);
    let arena = Arena::default();
    let replay = Replay::new(spec, &arena, channels, gains, geometry)?;
    let drive = unpack(&arena, input)?;
    let init = initial.map(|x| unpack(&arena, x)).transpose()?;
    let mut out = vec![Symbol::constant(0.); input.numel()];
    let mut terminal = Vec::with_capacity(width * batch);
    let surrogate = Surrogate::ATan { alpha: spec.alpha };
    for (b, history) in tape
        .history
        .chunks_exact(tape.history.len() / batch)
        .enumerate()
    {
        let mut state = match &init {
            Some(x) => x[b * width..(b + 1) * width].to_vec(),
            None => history[..width]
                .iter()
                .copied()
                .map(Symbol::constant)
                .collect(),
        };
        for t in 0..shape[0] {
            let offset = (t * batch + b) * n;
            let x = &drive[offset..offset + n];
            for sub in 0..spec.substeps {
                let start = (t * spec.substeps + sub + 1) * width;
                let solved = &history[start..start + width];
                let mut next = if spec.solver == HhSolver::Implicit {
                    replay.implicit(&state, x, solved)?
                } else {
                    replay.split(&state, x)
                };
                arena.check()?;
                for (s, &value) in next.iter_mut().zip(solved) {
                    if !s.value().is_finite() {
                        return Err(Error::Autograd("nonfinite HH cable replay".into()));
                    }
                    if s.value() != value {
                        *s = (*s - s.value()) + value;
                    }
                }
                if spec.readout == HhReadout::Spikes {
                    for i in 0..n {
                        let before = (state[4 * i] - spec.base.threshold).spike(surrogate);
                        let after = (next[4 * i] - spec.base.threshold).spike(surrogate);
                        out[offset + i] = out[offset + i] + (Symbol::constant(1.) - before) * after;
                    }
                }
                state = next;
            }
            if dtype != DType::F64 {
                for s in &mut state {
                    *s = arena.insert(s.tensor().to_dtype(dtype)?.to_dtype(DType::F64));
                }
            }
            if spec.readout == HhReadout::Voltage {
                for i in 0..n {
                    out[offset + i] = state[4 * i];
                }
            }
        }
        terminal.extend(state);
    }
    arena.check()?;
    Ok((
        pack(&out)?.to_dtype(dtype)?.reshape(&shape)?,
        pack(&terminal)?.to_dtype(dtype)?.reshape(&end_shape)?,
    ))
}
