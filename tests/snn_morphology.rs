use std::f64::consts::PI;
use xiyiml::{Result, snn::HhMorphology};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual / expected - 1.).abs() < 1e-12,
        "{actual} != {expected}"
    );
}

#[test]
fn spheres_cylinders_and_branches_have_physical_units() -> Result<()> {
    let mut tree = HhMorphology::new();
    assert!(tree.is_empty());
    let soma = tree.soma(18.)?;
    let trunk = tree.branch(soma, 90., 2., 120., 3)?;
    assert_eq!(trunk, 1..4);
    let fork = trunk.end - 1;
    let a = tree.dendrite(fork, 20., 1., 100.)?;
    let b = tree.dendrite(fork, 30., 2., 120.)?;
    let other = tree.soma(10.)?;
    let nodes = tree.nodes();
    assert_eq!(nodes.len(), 7);
    for root in [soma, other] {
        assert_eq!(nodes[root].parent, None);
        assert_eq!(nodes[root].axial_ms, 0.);
    }
    close(nodes[soma].area_cm2, PI * 18_f64.powi(2) * 1e-8);
    close(nodes[other].area_cm2, PI * 1e-6);
    for i in trunk {
        assert_eq!(nodes[i].parent, Some(i - 1));
        close(nodes[i].area_cm2, PI * 2. * 30. * 1e-8);
    }
    // Half-segment resistances in MΩ are 18/π for the trunk and 40/π
    // for the narrower daughter. An isopotential soma adds no resistance.
    close(nodes[1].axial_ms, PI / 18_000.);
    close(nodes[2].axial_ms, PI / 36_000.);
    close(nodes[a].axial_ms, PI / 58_000.);
    close(nodes[b].axial_ms, PI / 36_000.);
    assert_eq!(nodes[a].parent, Some(fork));
    assert_eq!(nodes[b].parent, Some(fork));
    Ok(())
}

#[test]
fn explicit_couplings_and_geometry_can_be_mixed() -> Result<()> {
    let mut tree = HhMorphology::default();
    let root = tree.add_compartment(None, 0.001, 0.)?;
    let lump = tree.add_compartment(Some(root), 0.002, 0.003)?;
    let branch = tree.branch(lump, 120., 2., 100., 4)?;
    let nodes = tree.nodes();
    assert_eq!(nodes[lump].axial_ms, 0.003);
    assert_eq!(nodes[branch.start].parent, Some(lump));
    let cable = &nodes[branch];
    close(cable.iter().map(|c| c.area_cm2).sum(), PI * 240. * 1e-8);
    // Include the remaining distal half to recover the whole cable resistance.
    let center_ohms: f64 = cable.iter().map(|c| 1e3 / c.axial_ms).sum();
    close(center_ohms + 1e3 / cable[0].axial_ms, 120e6 / PI);
    Ok(())
}

#[test]
fn invalid_parent_or_geometry_leaves_forest_unchanged() -> Result<()> {
    let mut tree = HhMorphology::new();
    let root = tree.soma(10.)?;
    let before = tree.clone();
    for bad in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(tree.soma(bad).is_err());
        assert!(tree.dendrite(root, bad, 2., 100.).is_err());
        assert!(tree.branch(root, 20., bad, 100., 2).is_err());
        assert!(tree.branch(root, 20., 2., bad, 2).is_err());
        assert!(tree.add_compartment(None, bad, 0.).is_err());
        assert!(tree.add_compartment(Some(root), 1., bad).is_err());
    }
    assert!(tree.add_compartment(None, 1., 1.).is_err());
    assert!(tree.add_compartment(Some(1), 1., 1.).is_err());
    assert!(tree.dendrite(1, 20., 2., 100.).is_err());
    assert!(tree.soma(f64::MAX).is_err());
    assert!(tree.branch(root, 20., f64::MIN_POSITIVE, 100., 2).is_err());
    assert!(tree.branch(root, 20., 2., 100., 0).is_err());
    assert!(tree.branch(root, 20., 2., 100., usize::MAX).is_err());
    assert_eq!(tree, before);
    Ok(())
}
