//! First-order pullback through a substep. Scratch space is reused across time.
use super::implicit::Feedback;
use super::{HhReadout, HhSolver, Node, Partition, Result, Row, System, cable_rates, hh_rates};
use crate::snn::{dynamics::Dual, ionic::Rates};

pub(in super::super) struct Adjoint {
    rows: Vec<Row>,
    feedback: Option<Feedback>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Gate {
    pub(super) voltage: f64,
    rate: f64,
    previous: f64,
}

impl System {
    pub(in super::super) fn adjoint(&self, n: usize) -> Adjoint {
        Adjoint {
            rows: vec![Row::default(); n],
            feedback: (self.solver == HhSolver::Implicit)
                .then(|| Feedback::new(n, self.edges.len())),
        }
    }
}

impl Node {
    #[inline]
    pub(super) fn current_slopes(&self, x: &[f64]) -> [f64; 3] {
        let (v, m, h, n) = (x[0], x[1], x[2], x[3]);
        let na = self.g[0] * m * m * (self.e[0] - v);
        [
            3. * na * h,
            na * m,
            4. * self.g[1] * n * n * n * (self.e[1] - v),
        ]
    }

    // d log(area) and the weighted contribution from d log(axial).
    // For a cylinder A ∝ d·l, inverse half resistance ∝ d²/l.
    fn shape_gradient(&self, g: &mut [f64], area: f64, axial: f64) {
        if self.cylinder {
            g[0] += area + 2. * axial;
            g[1] += area - axial;
        } else {
            g[0] += 2. * area;
        }
    }
}

impl Partition<'_> {
    fn geometry_gradient(&self, new: &[f64], rows: &[Row], geometry: &mut [f64]) {
        // At the solution, each membrane's net current equals its outgoing
        // axial current. This avoids storing the entire input on the tape.
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(p) = node.parent {
                let current = node.axial * (new[4 * i] - new[4 * p]);
                let axial = current * (rows[p].rhs - rows[i].rhs);
                geometry[3 * i + 2] += axial;
                node.shape_gradient(
                    &mut geometry[3 * i..],
                    current * rows[i].rhs,
                    (1. - node.parent_share) * axial,
                );
                self.nodes[p].shape_gradient(
                    &mut geometry[3 * p..],
                    -current * rows[p].rhs,
                    node.parent_share * axial,
                );
            }
        }
    }

    // The two activation rates use x/expm1(x). Their derivatives can be
    // recovered from the rates themselves, without two more exponentials.
    // Near their removable singularities use the original series via Dual.
    #[inline]
    pub(super) fn slopes(&self, node: &Node, v: f64, old: &[f64]) -> [Gate; 3] {
        let rates = if (v + 40.).abs() < 0.5 || (v + 55.).abs() < 0.5 {
            hh_rates(Dual::<1>::variable(v, 0))
        } else {
            let rates = cable_rates(v);
            let activation = |rate: f64, offset: f64, scale: f64| {
                rate * (0.1 + (1. - rate / scale) / (v + offset))
            };
            let open = [
                activation(rates[0].open, 40., 1.),
                -rates[1].open / 20.,
                activation(rates[2].open, 55., 0.1),
            ];
            let close = [
                -rates[0].close / 18.,
                rates[1].close * (1. - rates[1].close) / 10.,
                -rates[2].close / 80.,
            ];
            std::array::from_fn(|i| Rates {
                open: Dual {
                    value: rates[i].open,
                    partials: [open[i]],
                },
                close: Dual {
                    value: rates[i].close,
                    partials: [close[i]],
                },
            })
        };
        std::array::from_fn(|j| {
            let r = rates[j];
            let total = r.open + r.close;
            let t = node.rate_dt[j];
            let z = t * total.value;
            let x = old[j + 1];
            if self.system.solver != HhSolver::RushLarsen {
                // Differentiate (1 + t total) y = x + t open directly.
                // Keep the rate derivative accurate even when y rounds to x.
                let previous = 1. / (1. + z);
                let scale = t * previous;
                let y = (x + t * r.open.value) * previous;
                return Gate {
                    voltage: scale * (r.open.partials[0] - y * total.partials[0]),
                    rate: scale * (r.open.value - x * total.value) * previous,
                    previous,
                };
            }
            let steady = r.open / total;
            // Compute the smaller term directly. Subtracting q from one
            // loses the derivative of a rapidly relaxing gate.
            let (q, previous) = if z < 1e-3 {
                let q = -(-z).exp_m1();
                (q, 1. - q)
            } else {
                let decay = (-z).exp();
                (1. - decay, decay)
            };
            let dz = previous * (steady.value - x);
            Gate {
                voltage: q * steady.partials[0] + dz * t * total.partials[0],
                rate: dz * z,
                previous,
            }
        })
    }

    pub(super) fn diagonal(node: &Node, x: &[f64]) -> f64 {
        let g = node.conductances(x);
        node.c_dt + g[0] + g[1] + g[2]
    }

    pub(super) fn add_synapses(&self, new: &[f64], rows: &mut [Row]) {
        for (k, edge) in self.system.edges.iter().enumerate() {
            rows[edge.post].d += edge.g * new[4 * self.nodes.len() + k];
        }
        for (node, row) in self.nodes.iter().zip(rows.iter_mut()) {
            row.d *= node.area;
        }
    }

    // For M v = b, solve M λ = dL/dv (M is symmetric after multiplying
    // densities by area). Each parameter contributes λᵀ(db − dM v).
    pub(in super::super) fn reverse(
        &self,
        old: &[f64],
        new: &[f64],
        seed: &[f64],
        carry: &mut [f64],
        gradients: (&mut [f64], &mut [f64]),
        adjoint: &mut Adjoint,
    ) -> Result<()> {
        let (dx, dp) = gradients;
        let (dp, geometry) = dp.split_at_mut(10 * self.nodes.len() + self.system.edges.len());
        let Adjoint { rows, feedback } = adjoint;
        let rows = &mut rows[..self.nodes.len()];
        let spikes = self.system.readout == HhReadout::Spikes;
        for (i, node) in self.nodes.iter().enumerate() {
            let v = 4 * i;
            let mut q = carry[v];
            if spikes && old[v] < self.system.threshold {
                q += seed[i] * self.system.surrogate.slope(new[v] - self.system.threshold);
            }
            rows[i] = Row {
                d: Self::diagonal(node, &new[v..]),
                rhs: q,
            };
        }
        self.add_synapses(new, rows);
        if let Some(feedback) = feedback {
            self.implicit_adjoint(old, new, carry, rows, feedback)?;
        } else {
            self.solve(rows, None)?;
        }
        if !geometry.is_empty() && self.system.has_axial {
            self.geometry_gradient(new, rows, geometry);
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let v = 4 * i;
            let p = &mut dp[i * 10..][..10];
            let a = rows[i].rhs * node.area;
            dx[i] += a;
            let g = node.conductances(&new[v..]);
            for j in 0..3 {
                p[j] += a * g[j] * (node.e[j] - new[v]);
                p[j + 3] += a * g[j];
            }
            p[6] += a * node.c_dt * (old[v] - new[v]);
            let mut dv = a * node.c_dt;
            if spikes && new[v] >= self.system.threshold {
                dv -= seed[i] * self.system.surrogate.slope(old[v] - self.system.threshold);
            }
            let slopes = match feedback {
                Some(f) => f.gates(i),
                None => self.slopes(node, old[v], &old[v..]),
            };
            let currents = node.current_slopes(&new[v..]);
            for (j, gate) in slopes.iter().enumerate() {
                let d = carry[v + j + 1] + a * currents[j];
                p[7 + j] += d * gate.rate;
                if feedback.is_none() {
                    dv += d * gate.voltage;
                }
                carry[v + j + 1] = d * gate.previous;
            }
            carry[v] = dv;
        }
        // These contributions go to the previous voltage. Apply them after
        // replacing all voltage adjoints so recurrent and self edges are safe.
        for (k, edge) in self.system.edges.iter().enumerate() {
            let s = 4 * self.nodes.len() + k;
            let post = edge.post;
            let d =
                rows[post].rhs * self.nodes[post].area * edge.g * (edge.reversal - new[4 * post]);
            dp[10 * self.nodes.len() + k] += d * new[s];
            let ds = carry[s] + d;
            if feedback.is_some() && geometry.is_empty() {
                // The implicit voltage contribution was already included
                // when forming the Jacobian. No second sigmoid is needed.
                carry[s] = ds * (1. - edge.mix);
                continue;
            }
            let pre = if feedback.is_some() { new } else { old };
            let open = edge.open(pre[4 * edge.pre]);
            if feedback.is_none() {
                carry[4 * edge.pre] += ds * edge.mix * open * (1. - open) / edge.slope;
            }
            if !geometry.is_empty() {
                geometry[3 * self.nodes.len() + k] += ds * edge.tau_slope * (open - old[s]);
            }
            carry[s] = ds * (1. - edge.mix);
        }
        Ok(())
    }
}
