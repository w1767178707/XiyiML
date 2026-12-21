//! Nonlinear backward Euler. Picard handles contractive trajectories. When
//! feedback is strong, Newton and the adjoint share a matrix-free Jacobian.
mod rank;
use super::{Error, Partition, Result, Row, adjoint::Gate, krylov};

#[derive(Default, Clone)]
struct Local {
    gates: [Gate; 3],
    gain: f64,
    base: Row,
    rhs: f64,
}

pub(super) struct Feedback {
    local: Vec<Local>,
    cross: Vec<f64>,
}

impl Feedback {
    pub(super) fn new(n: usize, edges: usize) -> Self {
        Self {
            local: vec![Local::default(); n],
            cross: vec![0.; edges],
        }
    }
    pub(super) fn gates(&self, i: usize) -> [Gate; 3] {
        self.local[i].gates
    }
}

// U(v) solves the tree with all gates evaluated at v. Evaluate U(v)-v
// using the voltage increments so a rounded addition cannot erase a defect.
fn defect(old: &[f64], candidate: &[f64], rows: &[Row]) -> f64 {
    let mut norm = 0_f64;
    for (i, row) in rows.iter().enumerate() {
        let r = row.rhs - (candidate[4 * i] - old[4 * i]);
        if !r.is_finite() {
            return f64::INFINITY;
        }
        norm = norm.max(r.abs());
    }
    norm
}

impl Partition<'_> {
    pub(super) fn implicit(
        &self,
        old: &[f64],
        new: &mut [f64],
        input: &[f64],
        rows: &mut [Row],
    ) -> Result<()> {
        for i in 0..rows.len() {
            new[4 * i] = old[4 * i];
        }
        let mut previous = f64::INFINITY;
        let mut feedback = None;
        let mut bounds = Vec::new();
        for iteration in 1..=self.system.iterations {
            let norm = defect(old, new, rows);
            if norm <= self.system.tolerance {
                return Ok(());
            }
            if iteration == self.system.iterations || !norm.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "implicit HH voltage failed to converge after {iteration} iterations (residual {norm} mV), reduce dt or increase substeps"
                )));
            }
            // Preserve the usual Picard basin. Only restart a stalled
            // directed solve if a saturated sigmoid may have erased the
            // Jacobian. Re-linearize at the preceding substep voltage.
            let restart = iteration > 4
                && iteration == self.system.iterations / 2
                && norm > 0.001
                && self.system.has_cross
                && self.system.edges.iter().any(|e| {
                    (old[4 * e.pre] - e.half).abs() < 4. * e.slope
                        && e.g * e.mix * (e.reversal - old[4 * e.post]).abs()
                            > 2. * e.slope * self.nodes[e.post].c_dt
                });
            if restart || norm >= 0.4 * previous || feedback.is_some() || iteration >= 7 {
                let f = feedback
                    .get_or_insert_with(|| Feedback::new(rows.len(), self.system.edges.len()));
                if !self.system.has_axial && !self.system.has_cross {
                    if bounds.is_empty() {
                        // The voltage solve is a convex combination of the
                        // free membrane voltage and all reversal potentials.
                        for (i, node) in self.nodes.iter().enumerate() {
                            let v = old[4 * i] + input[i] / node.c_dt;
                            bounds.push((
                                node.e.into_iter().fold(v, f64::min),
                                node.e.into_iter().fold(v, f64::max),
                            ));
                        }
                        for edge in &self.system.edges {
                            let (lo, hi) = &mut bounds[edge.post];
                            *lo = lo.min(edge.reversal);
                            *hi = hi.max(edge.reversal);
                        }
                    }
                    self.bracketed_step(old, new, rows, f, &mut bounds);
                    self.assemble(old, new, input, true, rows)?;
                } else {
                    if restart {
                        new.copy_from_slice(old);
                        self.assemble(old, new, input, false, rows)?;
                    }
                    let current = if restart {
                        defect(old, new, rows)
                    } else {
                        norm
                    };
                    self.newton(old, new, input, rows, current, f)?;
                }
            } else {
                for (i, row) in rows.iter().enumerate() {
                    new[4 * i] = old[4 * i] + row.rhs;
                }
                self.assemble(old, new, input, true, rows)?;
            }
            previous = norm;
        }
        unreachable!("iteration limit is positive")
    }

    // For uncoupled cells, a sign bracket safeguards each Newton step even
    // when the derivative vanishes. No Krylov vectors or line searches.
    fn bracketed_step(
        &self,
        old: &[f64],
        new: &mut [f64],
        rows: &mut [Row],
        f: &mut Feedback,
        bounds: &mut [(f64, f64)],
    ) {
        for (i, row) in rows.iter_mut().enumerate() {
            row.d = Self::diagonal(&self.nodes[i], &new[4 * i..]);
        }
        self.add_synapses(new, rows);
        self.linearize(old, new, None, rows, f);
        for (i, (lo, hi)) in bounds.iter_mut().enumerate() {
            let v = new[4 * i];
            let a = &f.local[i];
            let r = a.base.rhs - (v - old[4 * i]);
            if r.abs() <= self.system.tolerance {
                continue;
            }
            if r > 0. {
                *lo = v;
            } else {
                *hi = v;
            }
            let trial = v + r / (1. - a.gain / a.base.d);
            new[4 * i] = if *lo < trial && trial < *hi {
                trial
            } else {
                lo.midpoint(*hi)
            };
        }
    }

    fn tree_jacobian(&self, f: &Feedback, n: usize) -> bool {
        !self.system.has_cross
            && f.local[..n]
                .iter()
                .all(|a| a.base.d - a.gain > 32. * f64::EPSILON * a.base.d)
    }

    fn newton(
        &self,
        old: &[f64],
        new: &mut [f64],
        input: &[f64],
        rows: &mut [Row],
        norm: f64,
        f: &mut Feedback,
    ) -> Result<()> {
        let mut voltage = Vec::with_capacity(rows.len());
        let mut residual = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter_mut().enumerate() {
            let v = new[4 * i];
            voltage.push(v);
            residual.push(row.rhs - (v - old[4 * i]));
            row.d = Self::diagonal(&self.nodes[i], &new[4 * i..]);
        }
        self.add_synapses(new, rows);
        self.linearize(old, new, None, rows, f);
        // The residual in membrane-current units is M(U(v)-v). Left
        // preconditioning by M gives the Newton system (I-M⁻¹D) δ=U(v)-v.
        let tol = self.system.tolerance.clamp(1e-12, 1e-6);
        let direction = if self.tree_jacobian(f, rows.len()) {
            // (M-D)δ=M r gives δ=r+(M-D)⁻¹D r. This form avoids
            // multiplying nearly equal voltages by large axial conductances.
            for ((row, a), &r) in rows.iter_mut().zip(&f.local).zip(&residual) {
                row.d = a.base.d - a.gain;
                row.rhs = a.gain * r;
            }
            self.solve(rows, None)?;
            Some(
                rows.iter()
                    .zip(&residual)
                    .map(|(row, r)| row.rhs + r)
                    .collect(),
            )
        } else {
            krylov::solve(&residual, self.system.iterations.min(32), tol, |x, y| {
                self.product(f, rows, x, y, false)
            })?
        };
        if let Some(direction) = direction {
            let mut damping = 1.;
            for _ in 0..10 {
                for i in 0..rows.len() {
                    new[4 * i] = voltage[i] + damping * direction[i];
                }
                if self.assemble(old, new, input, true, rows).is_ok()
                    && defect(old, new, rows) < norm * (1. - 1e-4 * damping)
                {
                    return Ok(());
                }
                damping *= 0.5;
            }
        }
        // A singular local model or a rejected Newton direction can occur
        // near a fold. Also try damped fixed-point steps, without changing
        // the equations or the residual used to certify convergence.
        let mut damping = 1.;
        for _ in 0..10 {
            for i in 0..rows.len() {
                new[4 * i] = voltage[i] + damping * residual[i];
            }
            if self.assemble(old, new, input, true, rows).is_ok() && defect(old, new, rows) < norm {
                return Ok(());
            }
            damping *= 0.5;
        }
        for i in 0..rows.len() {
            new[4 * i] = voltage[i] + residual[i];
        }
        self.assemble(old, new, input, true, rows)
    }

    // D contains one diagonal term per compartment and one directed term
    // per synapse. The adjoint also receives the gates' direct loss seeds.
    fn linearize(
        &self,
        old: &[f64],
        new: &[f64],
        carry: Option<&[f64]>,
        rows: &mut [Row],
        feedback: &mut Feedback,
    ) {
        let Feedback { local, cross } = feedback;
        for (i, node) in self.nodes.iter().enumerate() {
            let v = 4 * i;
            let gates = self.slopes(node, new[v], &old[v..]);
            let currents = node.current_slopes(&new[v..]);
            let mut gain = 0.;
            for (j, gate) in gates.iter().enumerate() {
                if let Some(seed) = carry {
                    rows[i].rhs += seed[v + j + 1] * gate.voltage;
                }
                gain += currents[j] * gate.voltage;
            }
            local[i].gates = gates;
            local[i].gain = gain * node.area;
        }
        for (k, edge) in self.system.edges.iter().enumerate() {
            let open = edge.open(new[4 * edge.pre]);
            let slope = edge.mix * open * (1. - open) / edge.slope;
            if let Some(seed) = carry {
                rows[edge.pre].rhs += seed[4 * self.nodes.len() + k] * slope;
            }
            cross[k] =
                slope * self.nodes[edge.post].area * edge.g * (edge.reversal - new[4 * edge.post]);
            if edge.pre == edge.post {
                local[edge.pre].gain += cross[k];
                cross[k] = 0.;
            }
        }
        for (a, row) in local.iter_mut().zip(rows.iter()) {
            a.base = *row;
            a.rhs = row.rhs;
        }
    }

    // Strict row dominance of the reduced current Jacobian. Axial
    // conductances add equal diagonal and off-diagonal weights. The
    // triangle inequality also covers parallel or cancelling edges.
    pub(super) fn margin(
        &self,
        old: &[f64],
        new: &[f64],
        rows: &mut [Row],
        feedback: &mut Feedback,
    ) -> Result<f64> {
        for (i, row) in rows.iter_mut().enumerate() {
            row.d = Self::diagonal(&self.nodes[i], &new[4 * i..]);
        }
        self.add_synapses(new, rows);
        self.linearize(old, new, None, rows, feedback);
        for (a, row) in feedback.local.iter().zip(rows.iter_mut()) {
            row.rhs = row.d - a.gain;
        }
        for (e, gain) in self.system.edges.iter().zip(&feedback.cross) {
            rows[e.post].rhs -= gain.abs();
        }
        let mut margin = f64::INFINITY;
        for row in rows {
            let ratio = row.rhs / row.d;
            if !ratio.is_finite() || row.d <= 0. {
                return Err(super::invalid());
            }
            margin = margin.min(ratio);
        }
        Ok(margin)
    }

    pub(super) fn check_jacobian(
        &self,
        old: &[f64],
        new: &[f64],
        rows: &mut [Row],
        feedback: &mut Feedback,
    ) -> Result<()> {
        if self.margin(old, new, rows, feedback)? <= 32. * f64::EPSILON {
            self.pivoted_adjoint(feedback, rows, true)?;
        }
        Ok(())
    }

    // Apply I-M⁻¹D or its transpose using the same symmetric Hines solve.
    fn product(
        &self,
        f: &Feedback,
        rows: &mut [Row],
        x: &[f64],
        y: &mut [f64],
        transpose: bool,
    ) -> Result<()> {
        for ((row, a), &v) in rows.iter_mut().zip(&f.local).zip(x) {
            row.d = a.base.d;
            row.rhs = if transpose { v } else { a.gain * v };
        }
        if !transpose {
            for (e, gain) in self.system.edges.iter().zip(&f.cross) {
                rows[e.post].rhs += gain * x[e.pre];
            }
        }
        self.solve(rows, None)?;
        for (i, row) in rows.iter().enumerate() {
            y[i] = x[i]
                - if transpose {
                    f.local[i].gain * row.rhs
                } else {
                    row.rhs
                };
        }
        if transpose {
            for (e, gain) in self.system.edges.iter().zip(&f.cross) {
                y[e.pre] -= gain * rows[e.post].rhs;
            }
        }
        Ok(())
    }

    pub(super) fn implicit_adjoint(
        &self,
        old: &[f64],
        new: &[f64],
        carry: &[f64],
        rows: &mut [Row],
        f: &mut Feedback,
    ) -> Result<()> {
        self.linearize(old, new, Some(carry), rows, f);
        // Independent cells have scalar Jacobians. A negative derivative
        // is invertible too. Reject an unresolved pivot even for zero seeds,
        // where a residual test alone would accept a singular system.
        if !self.system.has_axial && !self.system.has_cross {
            for (a, row) in f.local.iter().zip(rows.iter_mut()) {
                let pivot = a.base.d - a.gain;
                if !pivot.is_finite() || pivot.abs() <= 32. * f64::EPSILON * a.base.d {
                    return Err(Error::Autograd(
                        "singular implicit HH voltage Jacobian, reduce dt or increase substeps"
                            .into(),
                    ));
                }
                if self.system.iterations > 1 {
                    row.rhs /= pivot;
                }
            }
            if self.system.iterations > 1 {
                return Ok(());
            }
        }
        // Local gate and self-synapse feedback changes only the diagonal.
        // A positive reduced membrane diagonal allows one exact tree solve.
        // Near a fold keep the checked iterative path below.
        if self.system.iterations > 1 && self.tree_jacobian(f, rows.len()) {
            for (a, row) in f.local.iter().zip(rows.iter_mut()) {
                row.d = a.base.d - a.gain;
            }
            return self.solve(rows, None);
        }
        if self.system.has_axial || self.system.has_cross {
            if !self.dominant(f, rows) && self.pivoted_adjoint(f, rows, false)? {
                return Ok(());
            }
            // Absorb stable local terms into the fixed symmetric operator.
            // Only directed edges and near-fold diagonals then need iteration.
            if self.system.iterations > 1 {
                for (a, row) in f.local.iter_mut().zip(rows.iter_mut()) {
                    let reduced = a.base.d - a.gain;
                    if reduced > 0.0001 * a.base.d {
                        a.base.d = reduced;
                        a.gain = 0.;
                        row.d = reduced;
                    }
                }
            }
        }
        let mut previous = f64::INFINITY;
        let scale = rows.iter().map(|r| r.rhs.abs()).fold(0., f64::max);
        let mut remaining = self.system.iterations;
        // Retain a complete Krylov cycle in the iteration budget when
        // possible. Otherwise a 31-edge feedback loop can run out of
        // directions after spending the first few attempts in Picard.
        let reserve = if remaining > 1 && rows.len() < remaining && rows.len() <= krylov::RESTART {
            rows.len()
        } else {
            0
        };
        while remaining > reserve {
            remaining -= 1;
            self.solve(rows, None)?;
            for (a, row) in f.local.iter().zip(rows.iter_mut()) {
                row.d = a.base.rhs + a.gain * row.rhs;
            }
            for (e, gain) in self.system.edges.iter().zip(&f.cross) {
                rows[e.pre].d += gain * rows[e.post].rhs;
            }
            let mut delta = 0_f64;
            for (a, row) in f.local.iter_mut().zip(rows.iter_mut()) {
                if !row.d.is_finite() {
                    delta = f64::INFINITY;
                    break;
                }
                delta = delta.max((row.d - a.rhs).abs());
                a.rhs = row.d;
            }
            if delta.is_finite() && delta <= self.system.tolerance * scale {
                return Ok(());
            }
            if delta >= 0.4 * previous || self.system.iterations - remaining >= 7 {
                break;
            }
            for (a, row) in f.local.iter().zip(rows.iter_mut()) {
                row.d = a.base.d;
                row.rhs = a.rhs;
            }
            previous = delta;
        }
        if remaining > 0 {
            let rhs: Vec<_> = f.local[..rows.len()].iter().map(|a| a.base.rhs).collect();
            // Solve (I-DᵀM⁻¹)y=b, then λ=M⁻¹y. Check the true residual
            // relative to b, so a divergent iterate cannot inflate tolerance.
            if let Some(y) = krylov::solve(&rhs, remaining, self.system.tolerance, |x, y| {
                self.product(f, rows, x, y, true)
            })? {
                for ((a, row), v) in f.local.iter().zip(rows.iter_mut()).zip(y) {
                    row.d = a.base.d;
                    row.rhs = v;
                }
                return self.solve(rows, None);
            }
        }
        Err(Error::Autograd(
            "implicit HH adjoint failed to converge, reduce dt or increase substeps".into(),
        ))
    }
}
