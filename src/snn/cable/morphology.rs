use crate::{Error, Result};
use std::{f64::consts::PI, ops::Range};

const UM_TO_CM: f64 = 1e-4;

/// One membrane compartment in an HH cable forest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhCompartment {
    /// A smaller compartment index, or `None` at the root of each cell.
    pub parent: Option<usize>,
    /// Membrane area in cm².
    pub area_cm2: f64,
    /// Absolute axial conductance to the parent in mS. Zero at a root.
    pub axial_ms: f64,
    // Resistance from the center to the distal end, used to attach children.
    half_ohm: f64,
}

impl HhCompartment {
    /// Axial resistance from this cylinder's midpoint to its end. Isopotential
    /// somata and compartments with an explicitly supplied coupling return zero.
    pub fn half_resistance_ohm(&self) -> f64 {
        self.half_ohm
    }
}

#[derive(Clone, Copy)]
pub(super) struct Effective {
    pub parent: Option<usize>,
    pub area_cm2: f64,
    pub axial_ms: f64,
    pub parent_share: f64,
    pub cylinder: bool,
}

/// A forest of HH cells with stable, parent-before-child compartment indices.
/// Each call to [Self::soma] starts a separate cell. Reuse a parent index to
/// grow several dendrites from it. Indices also give the current input order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HhMorphology {
    nodes: Vec<HhCompartment>,
}

fn positive(value: f64, name: &str) -> Result<()> {
    if value.is_finite() && value > 0. {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "HH {name} must be finite and positive"
        )))
    }
}

impl HhMorphology {
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn reserve(&mut self, count: usize) -> Result<()> {
        self.nodes
            .try_reserve(count)
            .map_err(|_| Error::InvalidShape("HH morphology exceeds available storage".into()))
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn nodes(&self) -> &[HhCompartment] {
        &self.nodes
    }

    // The parent-before-child ordering lets a single pass identify all
    // descendants, even when their compartment IDs are interleaved.
    pub(super) fn prune(&mut self, root: usize, descendants: bool) -> Result<Vec<Option<usize>>> {
        self.node(root)?;
        if !descendants && self.nodes.iter().any(|n| n.parent == Some(root)) {
            return Err(Error::InvalidArgument(
                "reparent the children first or use remove_subtree".into(),
            ));
        }
        let mut mapping = vec![None; self.len()];
        let mut next = 0;
        let mut i = 0;
        self.nodes.retain_mut(|node| {
            let index = i;
            i += 1;
            if index == root {
                return false;
            }
            if let Some(p) = node.parent {
                let Some(parent) = mapping[p] else {
                    return false;
                };
                node.parent = Some(parent);
            }
            mapping[index] = Some(next);
            next += 1;
            true
        });
        Ok(mapping)
    }

    /// Move a cylindrical subtree without renumbering any compartment. A new
    /// parent must precede the branch. `None` isolates it as a separate tree.
    /// The incoming conductance is recomputed from both half resistances.
    pub fn reparent(&mut self, branch: usize, parent: Option<usize>) -> Result<()> {
        let node = self.node(branch)?;
        if node.half_ohm == 0. || parent.is_some_and(|j| j >= branch) {
            return Err(Error::InvalidArgument(
                "rewiring requires a cylindrical HH branch and an earlier parent or None".into(),
            ));
        }
        let axial_ms = if let Some(j) = parent {
            let g = 1e3 / (self.nodes[j].half_ohm + node.half_ohm);
            positive(g, "branch coupling")?;
            g
        } else {
            0.
        };
        self.nodes[branch].parent = parent;
        self.nodes[branch].axial_ms = axial_ms;
        Ok(())
    }

    // A gated connection can also be an explicitly specified axial edge,
    // which has no cylinder resistance for reparenting.
    pub(super) fn cut_edge(&mut self, i: usize) {
        self.nodes[i].parent = None;
        self.nodes[i].axial_ms = 0.;
    }

    /// Recompute the areas and center-to-center conductances. Only a
    /// cylinder includes its parent's half resistance in the incoming edge.
    pub(super) fn effective(&self, gains: &[f64]) -> Result<Vec<Effective>> {
        if !gains.is_empty()
            && (gains.len() < 3 * self.len() || !gains.iter().all(|v| v.is_finite()))
        {
            return Err(Error::InvalidArgument("invalid HH geometry gains".into()));
        }
        let half = |i: usize| {
            let r = self.nodes[i].half_ohm;
            if r == 0. || gains.is_empty() {
                r
            } else {
                r * (gains[3 * i + 1] - 2. * gains[3 * i]).exp()
            }
        };
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let cylinder = node.half_ohm > 0.;
                let (mut area_cm2, mut axial_ms) = (node.area_cm2, node.axial_ms);
                let mut parent_share = 0.;
                if !gains.is_empty() {
                    let d = gains[3 * i];
                    area_cm2 *= (d + if cylinder { gains[3 * i + 1] } else { d }).exp();
                    positive(area_cm2, "effective membrane area")?;
                    if let Some(parent) = node.parent {
                        if cylinder {
                            let r = half(i);
                            positive(r, "effective half resistance")?;
                            let rp = half(parent);
                            parent_share = rp / (rp + r);
                            axial_ms = 1000. / (rp + r);
                        }
                        axial_ms *= gains[3 * i + 2].exp();
                        positive(axial_ms, "effective axial conductance")?;
                    }
                } else if cylinder && let Some(parent) = node.parent {
                    parent_share = half(parent) * axial_ms / 1000.;
                }
                Ok(Effective {
                    parent: node.parent,
                    area_cm2,
                    axial_ms,
                    parent_share,
                    cylinder,
                })
            })
            .collect()
    }

    fn node(&self, index: usize) -> Result<&HhCompartment> {
        self.nodes
            .get(index)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown HH parent compartment {index}")))
    }

    /// Append a lumped compartment with an explicit center-to-center coupling.
    /// A root needs zero coupling. A child needs a positive coupling in mS.
    /// Subsequent geometric dendrites attach directly to this compartment's
    /// isopotential center.
    pub fn add_compartment(
        &mut self,
        parent: Option<usize>,
        area_cm2: f64,
        axial_ms: f64,
    ) -> Result<usize> {
        positive(area_cm2, "membrane area")?;
        if let Some(index) = parent {
            self.node(index)?;
            positive(axial_ms, "axial conductance")?;
        } else if axial_ms != 0. {
            return Err(Error::InvalidArgument(
                "an HH root must have zero axial conductance".into(),
            ));
        }
        let index = self.len();
        self.nodes.push(HhCompartment {
            parent,
            area_cm2,
            axial_ms,
            half_ohm: 0.,
        });
        Ok(index)
    }

    /// Append an isopotential spherical soma of diameter `diameter_um` in µm.
    pub fn soma(&mut self, diameter_um: f64) -> Result<usize> {
        positive(diameter_um, "soma diameter")?;
        let diameter = diameter_um * UM_TO_CM;
        self.add_compartment(None, PI * diameter * diameter, 0.)
    }

    /// Append one cylindrical dendritic compartment and return its index.
    pub fn dendrite(
        &mut self,
        parent: usize,
        length_um: f64,
        diameter_um: f64,
        resistivity_ohm_cm: f64,
    ) -> Result<usize> {
        Ok(self
            .branch(parent, length_um, diameter_um, resistivity_ohm_cm, 1)?
            .start)
    }

    /// Divide a cylinder of total length `length_um` into equal segments.
    /// Returns the range of new indices, with the distal tip at `range.end - 1`.
    ///
    /// Membrane area excludes the end caps. As in
    /// [NEURON's stylized geometry](https://www.neuronsimulator.org/en/latest/progref/modelspec/programmatic/topology/geometry.html),
    /// the axial resistance between centers sums the adjacent half-segment
    /// resistances. A soma contributes zero series resistance. All segments
    /// are validated before the morphology changes.
    pub fn branch(
        &mut self,
        parent: usize,
        length_um: f64,
        diameter_um: f64,
        resistivity_ohm_cm: f64,
        segments: usize,
    ) -> Result<Range<usize>> {
        let parent_half = self.node(parent)?.half_ohm;
        positive(length_um, "branch length")?;
        positive(diameter_um, "branch diameter")?;
        positive(resistivity_ohm_cm, "axial resistivity")?;
        if segments == 0 {
            return Err(Error::InvalidArgument(
                "an HH branch needs at least one segment".into(),
            ));
        }
        let length = length_um * UM_TO_CM / segments as f64;
        let diameter = diameter_um * UM_TO_CM;
        let area_cm2 = PI * diameter * length;
        let cross_section = PI * (0.5 * diameter).powi(2);
        let half_ohm = resistivity_ohm_cm * (0.5 * length) / cross_section;
        positive(area_cm2, "segment area")?;
        positive(half_ohm, "half-segment resistance")?;
        let first_ms = 1e3 / (parent_half + half_ohm);
        let inner_ms = 1e3 / (half_ohm + half_ohm);
        positive(first_ms, "branch coupling")?;
        if segments > 1 {
            positive(inner_ms, "segment coupling")?;
        }
        self.reserve(segments)?;
        let start = self.len();
        for offset in 0..segments {
            self.nodes.push(HhCompartment {
                parent: Some(if offset == 0 {
                    parent
                } else {
                    start + offset - 1
                }),
                area_cm2,
                axial_ms: if offset == 0 { first_ms } else { inner_ms },
                half_ohm,
            });
        }
        Ok(start..self.len())
    }
}
