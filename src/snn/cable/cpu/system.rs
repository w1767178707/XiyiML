//! Per-substep conductance update and symmetric Hines solve.
mod adjoint;
mod implicit;
mod krylov;
pub(super) mod refinement;
use super::{HhReadout, Spec, invalid};
use crate::{
    Error, Result,
    snn::{
        Surrogate,
        cable::HhSolver,
        ionic::{Rates, hh_rates},
    },
};

// Three scales suffice for the six HH rates. Share exponentials in the
// hot loop and keep the original expm1/series near the removable poles.
#[inline]
fn cable_rates(v: f64) -> [Rates<f64>; 3] {
    let xm = -(v + 40.) / 10.;
    let xn = -(v + 55.) / 10.;
    if xm.abs() < 0.05 || xn.abs() < 0.05 || xm > 700. {
        return hh_rates(v);
    }
    let em = xm.exp();
    let a = (-(v + 65.) / 80.).exp();
    let aa = a * a;
    [
        Rates {
            open: xm / (em - 1.),
            close: 4. * (-(v + 65.) / 18.).exp(),
        },
        Rates {
            open: 0.07 * aa * aa,
            close: 1. / (1. + em * 1.648_721_270_700_128_2),
        },
        Rates {
            open: xn / (em * 0.223_130_160_148_429_82 - 1.) * 0.1,
            close: 0.125 * a,
        },
    ]
}

struct Node {
    parent: Option<usize>,
    axial: f64,
    area: f64,
    cylinder: bool,
    parent_share: f64,
    g: [f64; 3],
    e: [f64; 3],
    c_dt: f64,
    rate_dt: [f64; 3],
}

impl Node {
    #[inline]
    fn conductances(&self, x: &[f64]) -> [f64; 3] {
        let (m, h, n) = (x[1], x[2], x[3]);
        [
            self.g[0] * m * m * m * h,
            self.g[1] * n * n * n * n,
            self.g[2],
        ]
    }
}

struct Edge {
    pre: usize,
    post: usize,
    g: f64,
    reversal: f64,
    half: f64,
    slope: f64,
    mix: f64,
    tau_slope: f64,
}

impl Edge {
    #[inline]
    fn open(&self, v: f64) -> f64 {
        1. / (1. + ((self.half - v) / self.slope).exp())
    }
}

pub(super) struct System {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    pub(super) has_axial: bool,
    has_cross: bool,
    solver: HhSolver,
    iterations: usize,
    tolerance: f64,
    threshold: f64,
    surrogate: Surrogate,
    readout: HhReadout,
}

// A partition is either the entire coupled network, or a contiguous block
// of independent cells. All parameter data remains shared and immutable.
pub(super) struct Partition<'a> {
    system: &'a System,
    nodes: &'a [Node],
}

#[derive(Default, Clone, Copy)]
pub(super) struct Row {
    d: f64,
    rhs: f64,
}

impl System {
    pub(super) fn new(
        spec: &Spec,
        channels: &[f64],
        gains: &[f64],
        geometry: &[f64],
    ) -> Result<Self> {
        let dt = spec.base.dt / spec.substeps as f64;
        if !channels.iter().chain(gains).all(|x| x.is_finite()) {
            return Err(invalid());
        }
        let effective = spec.morphology.effective(geometry)?;
        let mut nodes = Vec::with_capacity(effective.len());
        let base = spec.base.conductances();
        for (node, p) in effective.into_iter().zip(channels.as_chunks::<10>().0) {
            let n = Node {
                parent: node.parent,
                cylinder: node.cylinder,
                parent_share: node.parent_share,
                axial: node.axial_ms * 1e5,
                area: node.area_cm2 * 1e5,
                g: std::array::from_fn(|j| base[j] * p[j].exp()),
                e: [p[3], p[4], p[5]],
                c_dt: spec.base.capacitance * p[6].exp() / dt,
                rate_dt: std::array::from_fn(|j| dt * spec.base.rate_scale * p[j + 7].exp()),
            };
            if !n.g.iter().all(|x| x.is_finite())
                || !n.axial.is_finite()
                || n.rate_dt
                    .iter()
                    .chain([&n.c_dt, &n.area])
                    .any(|x| !x.is_finite() || *x <= 0.)
            {
                return Err(invalid());
            }
            nodes.push(n);
        }
        let mut edges = Vec::with_capacity(gains.len());
        for (i, (edge, gain)) in spec.synapses.iter().zip(gains).enumerate() {
            let g = edge.g_max * gain.exp();
            let tau = if geometry.is_empty() {
                edge.tau
            } else {
                edge.tau * geometry[3 * nodes.len() + i].exp()
            };
            if !g.is_finite() || !tau.is_finite() || tau <= 0. {
                return Err(invalid());
            }
            let z = dt / tau;
            let (mix, tau_slope) = if !z.is_finite() {
                (1., 0.)
            } else if spec.solver == HhSolver::Implicit {
                let q = z / (1. + z);
                (q, -q / (1. + z))
            } else {
                (-(-z).exp_m1(), -z * (-z).exp())
            };
            edges.push(Edge {
                pre: edge.pre,
                post: edge.post,
                g,
                reversal: edge.e_rev,
                half: edge.v_half,
                slope: edge.slope,
                mix,
                tau_slope,
            });
        }
        Ok(Self {
            has_axial: nodes.iter().any(|n| n.parent.is_some()),
            has_cross: edges.iter().any(|e| e.pre != e.post),
            nodes,
            edges,
            solver: spec.solver,
            iterations: spec.iterations,
            tolerance: spec.tolerance,
            threshold: spec.base.threshold,
            surrogate: Surrogate::ATan { alpha: spec.alpha },
            readout: spec.readout,
        })
    }

    pub(super) fn partition(&self, first: usize, count: usize) -> Partition<'_> {
        Partition {
            system: self,
            nodes: &self.nodes[first..first + count],
        }
    }
}

impl Partition<'_> {
    // Hines elimination with parent-before-child numbering. The incoming edge
    // is added only at elimination. This avoids subtracting large, nearly equal
    // conductances when a thin membrane is strongly coupled to its parent.
    // The primal solves for delta V, the adjoint for the multiplier directly.
    fn solve(&self, rows: &mut [Row], old: Option<&[f64]>) -> Result<()> {
        // Graded chemical synapses modify membrane conductances, but only
        // an axial edge makes this fixed-gate system non-diagonal.
        if !self.system.has_axial {
            for row in rows {
                if !(row.d > 0. && row.d.is_finite()) {
                    return Err(invalid());
                }
                row.rhs /= row.d;
            }
            return Ok(());
        }
        for (i, node) in self.nodes.iter().enumerate().rev() {
            let row = rows[i];
            let pivot = row.d + node.axial;
            if !(pivot > 0. && pivot.is_finite()) {
                return Err(invalid());
            }
            let ratio = node.axial / pivot;
            if let Some(p) = node.parent {
                let diff = old.map_or(0., |v| v[4 * i] - v[4 * p]);
                rows[p].d += ratio * row.d;
                rows[p].rhs += ratio * row.rhs + ratio * row.d * diff;
            }
            rows[i] = Row {
                d: ratio,
                rhs: row.rhs / pivot,
            };
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(p) = node.parent {
                let diff = old.map_or(0., |v| v[4 * p] - v[4 * i]);
                rows[i].rhs += rows[i].d * (rows[p].rhs + diff);
            }
        }
        Ok(())
    }

    fn assemble(
        &self,
        old: &[f64],
        new: &mut [f64],
        input: &[f64],
        iterate: bool,
        rows: &mut [Row],
    ) -> Result<()> {
        for (i, node) in self.nodes.iter().enumerate() {
            let v = old[i * 4];
            let next = &mut new[i * 4..][..4];
            let candidate = if iterate { next[0] } else { v };
            for (j, r) in cable_rates(candidate).iter().enumerate() {
                let gate = old[4 * i + j + 1];
                let total = r.open + r.close;
                let z = node.rate_dt[j] * total;
                if !z.is_finite() {
                    return Err(invalid());
                }
                next[j + 1] = match self.system.solver {
                    HhSolver::RushLarsen => gate - (-z).exp_m1() * (r.open / total - gate),
                    // Direct backward Euler needs just one division. The
                    // numerator is nonnegative and bounded by 1 + z.
                    HhSolver::BackwardEuler | HhSolver::Implicit => {
                        (gate + node.rate_dt[j] * r.open) / (1. + z)
                    }
                };
            }
            let g = node.conductances(next);
            let mut row = Row {
                d: node.c_dt,
                rhs: input[i],
            };
            for (g, e) in g.into_iter().zip(node.e) {
                row.d += g;
                row.rhs += g * (e - v);
            }
            rows[i] = row;
        }
        for (k, edge) in self.system.edges.iter().enumerate() {
            let s = 4 * self.nodes.len() + k;
            let pre = if iterate {
                new[4 * edge.pre]
            } else {
                old[4 * edge.pre]
            };
            new[s] = old[s] + edge.mix * (edge.open(pre) - old[s]);
            let g = edge.g * new[s];
            rows[edge.post].d += g;
            rows[edge.post].rhs += g * (edge.reversal - old[4 * edge.post]);
        }
        // Without axial currents the area cancels within each row.
        if self.system.has_axial {
            for (node, row) in self.nodes.iter().zip(rows.iter_mut()) {
                row.d *= node.area;
                row.rhs *= node.area;
            }
        }
        self.solve(rows, Some(old))
    }

    pub(super) fn step(
        &self,
        old: &[f64],
        new: &mut [f64],
        input: &[f64],
        output: &mut [f64],
        rows: &mut [Row],
    ) -> Result<()> {
        self.assemble(old, new, input, false, rows)?;
        if self.system.solver == HhSolver::Implicit {
            self.implicit(old, new, input, rows)?;
        }
        for (i, row) in rows.iter().enumerate() {
            let v = old[4 * i] + row.rhs;
            new[4 * i] = v;
            match self.system.readout {
                HhReadout::Voltage => output[i] = v,
                HhReadout::Spikes => {
                    output[i] +=
                        f64::from(old[4 * i] < self.system.threshold && v >= self.system.threshold)
                }
            }
        }
        Ok(())
    }
}
