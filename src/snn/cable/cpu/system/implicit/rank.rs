//! For uncertain feedback, rank-test the physical Jacobian independently of
//! the loss seed. A small adjoint residual alone cannot certify invertibility.
use super::{Error, Feedback, Partition, Result, Row};
use std::collections::{BTreeMap, BTreeSet};

const FLOOR: f64 = 32. * f64::EPSILON;
type SparseRow = BTreeMap<usize, f64>;

impl Partition<'_> {
    /// Axial conductances contribute equally to the diagonal and the
    /// off-diagonal bound, so do not form the potentially ill-scaled sum.
    pub(super) fn dominant(&self, f: &Feedback, rows: &mut [Row]) -> bool {
        for (row, a) in rows.iter_mut().zip(&f.local) {
            row.d = a.base.d - a.gain;
        }
        for (edge, gain) in self.system.edges.iter().zip(&f.cross) {
            rows[edge.post].d -= gain.abs();
        }
        let mut dominant = true;
        for (a, row) in f.local.iter().zip(rows) {
            dominant &= row.d > FLOOR * a.base.d;
            row.d = a.base.d;
        }
        dominant
    }

    /// Factor J^T once and use the same factors for the adjoint. Sparse
    /// descending elimination strips dendritic leaves before their parents.
    /// Scaled partial pivoting permits negative and zero diagonal entries.
    pub(super) fn pivoted_adjoint(
        &self,
        f: &Feedback,
        rows: &mut [Row],
        rank_only: bool,
    ) -> Result<bool> {
        let n = rows.len();
        let mut matrix = vec![SparseRow::new(); n];
        let mut rhs = Vec::with_capacity(n);
        for (i, (node, a)) in self.nodes.iter().zip(&f.local).enumerate() {
            rhs.push(a.base.rhs);
            matrix[i].insert(i, a.base.d - a.gain);
            if let Some(parent) = node.parent {
                *matrix[i].entry(i).or_default() += node.axial;
                *matrix[parent].entry(parent).or_default() += node.axial;
                matrix[parent].insert(i, -node.axial);
                matrix[i].insert(parent, -node.axial);
            }
        }
        for (edge, &gain) in self.system.edges.iter().zip(&f.cross) {
            if gain != 0. {
                *matrix[edge.pre].entry(edge.post).or_default() -= gain;
            }
        }
        let mut support = vec![BTreeSet::new(); n];
        for (i, row) in matrix.iter_mut().enumerate() {
            row.retain(|_, x| *x != 0.);
            let scale = row
                .values()
                .map(|x| x.abs())
                .fold(f.local[i].base.d, f64::max);
            if !(scale > 0. && scale.is_finite()) {
                return Err(super::super::invalid());
            }
            rhs[i] /= scale;
            for (&k, x) in row {
                *x /= scale;
                if *x != 0. {
                    support[k].insert(i);
                }
            }
        }
        let mut pivots = vec![0; n];
        for k in (0..n).rev() {
            let active = std::mem::take(&mut support[k]);
            let pivot = active
                .iter()
                .copied()
                .max_by(|&i, &j| matrix[i][&k].abs().total_cmp(&matrix[j][&k].abs()));
            let Some(i) =
                pivot.filter(|&i| matrix[i][&k].abs() > FLOOR && matrix[i][&k].is_finite())
            else {
                return Err(Error::Autograd(format!(
                    "singular implicit HH voltage Jacobian at compartment {k} after pivoting, reduce dt or increase substeps"
                )));
            };
            pivots[k] = i;
            let diagonal = matrix[i].remove(&k).unwrap();
            let mut tail = std::mem::take(&mut matrix[i]);
            rhs[i] /= diagonal;
            for (&c, x) in &mut tail {
                *x /= diagonal;
                support[c].remove(&i);
            }
            for r in active {
                if r == i {
                    continue;
                }
                let factor = matrix[r].remove(&k).unwrap();
                rhs[r] -= factor * rhs[i];
                for (&c, &v) in &tail {
                    let entry = matrix[r].entry(c).or_default();
                    *entry -= factor * v;
                    if *entry == 0. {
                        matrix[r].remove(&c);
                        support[c].remove(&r);
                    } else {
                        support[c].insert(r);
                    }
                }
            }
            matrix[i] = tail;
        }
        if rank_only || self.system.iterations == 1 {
            return Ok(false);
        }
        for (k, i) in pivots.into_iter().enumerate() {
            rows[k].rhs = rhs[i] - matrix[i].iter().map(|(&c, v)| v * rows[c].rhs).sum::<f64>();
        }
        // Check the unscaled physical equation. Restore the original
        // system for iterative refinement if the direct solve is inaccurate.
        let mut scale = 0_f64;
        for (a, row) in f.local.iter().zip(rows.iter_mut()) {
            scale = scale.max(a.base.rhs.abs());
            row.d = (a.base.d - a.gain) * row.rhs - a.base.rhs;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(parent) = node.parent {
                let flux = node.axial * (rows[i].rhs - rows[parent].rhs);
                rows[i].d += flux;
                rows[parent].d -= flux;
            }
        }
        for (edge, &gain) in self.system.edges.iter().zip(&f.cross) {
            rows[edge.pre].d -= gain * rows[edge.post].rhs;
        }
        if rows
            .iter()
            .all(|row| row.rhs.is_finite() && row.d.abs() <= self.system.tolerance * scale)
        {
            return Ok(true);
        }
        for (row, a) in rows.iter_mut().zip(&f.local) {
            *row = a.base;
        }
        Ok(false)
    }
}
