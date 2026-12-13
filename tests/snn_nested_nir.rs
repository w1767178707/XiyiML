use xiyiml::{
    Result, Tensor,
    func::functional_call,
    nn::Module,
    snn::exchange::{NirGraph, NirNode, NirPorts, NirState},
};

const DT: f64 = 1e-4;

fn row(key: &str) -> &'static str {
    let prefix = format!("{key}\t");
    include_str!("fixtures/snn_nested_nir.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap()
}

fn values(key: &str) -> Vec<f64> {
    row(key).split(',').map(|v| v.parse().unwrap()).collect()
}

fn near(key: &str, actual: &[f64]) {
    let expected = values(key);
    assert_eq!(actual.len(), expected.len());
    for (&a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-11 * (1. + b.abs()), "{key} {a} != {b}");
    }
}

fn read(name: &str) -> Result<NirGraph> {
    let data: Vec<_> = row(&format!("{name}.bytes"))
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| u8::from_str_radix(std::str::from_utf8(v).unwrap(), 16).unwrap())
        .collect();
    let g = NirGraph::decode(&data, DT)?;
    let restored = NirGraph::decode(&g.encode()?, DT)?;
    assert_eq!(
        g.paths().map(|(n, _)| n).collect::<Vec<_>>(),
        restored.paths().map(|(n, _)| n).collect::<Vec<_>>()
    );
    Ok(restored)
}

#[test]
fn embedded_feedback_matches_spikingjelly_through_trainable_nested_paths() -> Result<()> {
    let net = read("nested")?;
    assert!(net.is_recurrent());
    assert_eq!(net.depth(), 2);
    assert!(
        net.paths()
            .any(|(n, v)| n == "block.cell.drive" && matches!(v, NirNode::Input(_)))
    );
    let x = Tensor::parameter(values("input"), [2, 19, 2])?;
    let direct = net.forward(&x)?;
    near("output", &direct.data());
    let mut carry = None;
    let mut rows = vec![];
    for (start, len) in [(0, 1), (1, 4), (5, 14)] {
        let (y, h) = net.forward_chunk(&x.narrow(1, start, len)?, carry.as_ref())?;
        rows.push(y);
        carry = Some(h);
    }
    let all = Tensor::concat(&rows, 1)?;
    near("output", &all.data());
    let state = carry.unwrap();
    assert_eq!(state.len(), 1);
    let last = &state["block.cell.r"][0];
    near("carry", &last.data());
    all.square()?.sum()?.add(&last.sum()?)?.backward()?;
    near("dx", &x.grad().unwrap());
    assert_eq!(net.named_parameters().len(), 3);
    for (name, p) in net.named_parameters() {
        near(&name, &p.grad().unwrap());
    }
    let mut overrides = net.state_dict();
    overrides.insert("block.cell.a.weight".into(), Tensor::zeros(&[2, 2])?);
    assert_eq!(
        functional_call(&net, &overrides, &x, true)?.data(),
        vec![0.; x.numel()]
    );
    near("output", &net.forward(&x)?.data());
    for (path, bad) in [
        ("cell.r", vec![last.clone()]),
        ("block.cell", vec![]),
        ("block.cell.r", vec![last.clone(), last.clone()]),
        ("block.cell.r", vec![Tensor::zeros(&[1, 1, 2])?]),
        ("block.cell.a", vec![last.clone()]),
    ] {
        assert!(
            net.forward_chunk(&x, Some(&NirState::from([(path.into(), bad)])))
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn multiport_parent_keeps_skip_and_independent_input_gradients() -> Result<()> {
    let g = read("ports")?;
    assert_eq!(
        g.inputs().map(|p| p.0).collect::<Vec<_>>(),
        ["left", "right"]
    );
    assert_eq!(
        g.outputs().map(|p| p.0).collect::<Vec<_>>(),
        ["head", "skip"]
    );
    let x = Tensor::parameter(values("input"), [2, 19, 2])?;
    let b = Tensor::parameter(vec![0.; x.numel()], x.shape())?;
    let inputs = NirPorts::from([("left".into(), x.clone()), ("right".into(), b.clone())]);
    let (out, state) = g.forward_named_chunk(&inputs, None)?;
    near("output", &out["head"].data());
    assert_eq!(x.data(), out["skip"].data());
    out["head"]
        .square()?
        .sum()?
        .add(&out["skip"].sum()?)?
        .add(&state["branch.cell.r"][0].sum()?)?
        .backward()?;
    near("dx", &b.grad().unwrap());
    near(
        "dx",
        &x.grad()
            .unwrap()
            .into_iter()
            .map(|v| v - 1.)
            .collect::<Vec<_>>(),
    );
    Ok(())
}

fn wrapper(inner: NirNode, dt: f64, channels: usize, cycle: bool) -> Result<NirGraph> {
    let nodes = vec![
        ("i".into(), NirNode::Input(vec![channels])),
        ("part".into(), inner),
        ("o".into(), NirNode::Output(vec![channels])),
    ];
    let mut edges = vec![("i".into(), "part".into()), ("part".into(), "o".into())];
    if cycle {
        edges.push(("part".into(), "part".into()));
    }
    NirGraph::new_recurrent(nodes, edges, dt)
}

#[test]
fn simultaneous_parent_feedback_and_child_delay_have_disjoint_carries() -> Result<()> {
    let delay = NirNode::Delay {
        shape: vec![2],
        steps: vec![0, 1],
    };
    let child = wrapper(delay, DT, 2, false)?;
    let g = wrapper(child.into(), DT, 2, true)?;
    let net = NirGraph::decode(&g.encode()?, DT)?;
    assert_eq!(net.feedback_edges().collect::<Vec<_>>(), [("part", "part")]);
    let x = Tensor::parameter((1..=10).map(f64::from).collect(), [1, 5, 2])?;
    let (a, s) = net.forward_chunk(&x.narrow(1, 0, 2)?, None)?;
    let (b, s) = net.forward_chunk(&x.narrow(1, 2, 3)?, Some(&s))?;
    let y = Tensor::concat(&[a, b], 1)?;
    assert_eq!(y.data(), [1., 0., 4., 2., 9., 4., 16., 8., 25., 12.]);
    assert_eq!(s["part"][0].data(), [25., 12.]);
    assert_eq!(s["part.part"][0].data(), [25., 18.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [5., 2., 4., 2., 3., 1., 2., 1., 1., 0.]);
    Ok(())
}

#[test]
fn enforce_clock_shapes_names_nesting_and_port_compatibility() -> Result<()> {
    let identity = || {
        wrapper(
            NirNode::Scale(Tensor::parameter(vec![1., 1.], [2])?),
            DT,
            2,
            false,
        )
    };
    assert!(wrapper(identity()?.into(), DT * 2., 2, false).is_err());
    assert!(wrapper(identity()?.into(), DT, 1, false).is_err());
    assert!(wrapper(read("ports")?.into(), DT, 2, false).is_err());
    assert!(
        NirGraph::new(
            vec![
                ("i".into(), NirNode::Input(vec![2])),
                ("part".into(), identity()?.into()),
                ("part.part".into(), NirNode::Output(vec![2])),
            ],
            vec![
                ("i".into(), "part".into()),
                ("part".into(), "part.part".into())
            ],
            DT
        )
        .is_err()
    );
    let mut g = identity()?;
    for _ in 0..8 {
        g = wrapper(g.into(), DT, 2, false)?;
    }
    let net = NirGraph::decode(&g.encode()?, DT)?;
    assert_eq!(net.depth(), 8);
    let x = Tensor::parameter(vec![1., 2.], [1, 1, 2])?;
    assert_eq!(net.forward(&x)?.data(), x.data());
    assert!(wrapper(net.into(), DT, 2, false).is_err());
    Ok(())
}
