use xiyiml::{
    DType, Result, Tensor,
    func::functional_call,
    nn::Module,
    snn::exchange::{NirGraph, NirNode, NirPorts, NirState},
};

fn row(key: &str) -> &'static str {
    include_str!("fixtures/snn_graph.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{key}\t")))
        .unwrap()
}
fn values(key: &str) -> Vec<f64> {
    row(key).split(',').map(|v| v.parse().unwrap()).collect()
}
fn check(key: &str, data: Vec<f64>) {
    let reference = values(key);
    assert_eq!(reference.len(), data.len());
    for (a, b) in data.iter().zip(reference) {
        assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{key}: {a} vs {b}");
    }
}
fn bytes(name: &str) -> Vec<u8> {
    row(&format!("{name}.bytes"))
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}
fn imported(name: &str) -> Result<NirGraph> {
    let g = NirGraph::decode(&bytes(name), 1e-4)?;
    let reloaded = NirGraph::decode(&g.encode()?, 1e-4)?;
    assert_eq!(
        g.edges().collect::<Vec<_>>(),
        reloaded.edges().collect::<Vec<_>>()
    );
    Ok(reloaded)
}
#[test]
fn spikingjelly_feedback_forward_backward_and_streaming() -> Result<()> {
    let graph = imported("rec")?;
    assert!(graph.is_recurrent());
    assert_eq!(graph.feedback_edges().collect::<Vec<_>>(), [("r", "a")]);
    let x = Tensor::parameter(values("rec.input"), [2, 7, 2])?;
    let expected = graph.forward(&x)?;
    check("rec.output", expected.data());
    let (first, carry) = graph.forward_chunk(&x.narrow(1, 0, 3)?, None)?;
    let (last, carry) = graph.forward_chunk(&x.narrow(1, 3, 4)?, Some(&carry))?;
    let y = Tensor::concat(&[first, last], 1)?;
    assert_eq!(y.data(), expected.data());
    check("rec.carry", carry["r"][0].data());
    y.square()?.sum()?.add(&carry["r"][0].sum()?)?.backward()?;
    check("rec.dx", x.grad().unwrap());
    for (key, p) in graph.named_parameters() {
        check(
            match key.as_str() {
                "a.weight" => "rec.da",
                "r.weight" => "rec.dr",
                _ => panic!("unexpected parameter"),
            },
            p.grad().unwrap(),
        );
    }
    let p = graph.state_dict();
    assert_eq!(
        functional_call(&graph, &p, &x, true)?.data(),
        expected.data()
    );
    let bad = NirState::from([("r".into(), vec![Tensor::zeros(&[2, 2])?])]);
    assert!(graph.forward_chunk(&x, Some(&bad)).is_err());
    Ok(())
}
#[test]
fn multi_port_skip_merge_and_independent_gradients() -> Result<()> {
    let graph = imported("multi")?;
    assert!(!graph.is_recurrent());
    assert_eq!(
        graph.inputs().map(|t| t.0).collect::<Vec<_>>(),
        ["left", "right"]
    );
    assert_eq!(
        graph.outputs().map(|t| t.0).collect::<Vec<_>>(),
        ["out", "skip"]
    );
    let x = Tensor::parameter(values("multi.input"), [2, 7, 2])?;
    let r = Tensor::parameter(values("multi.right"), [2, 7, 2])?;
    let mut ports = NirPorts::from([("left".into(), x.clone()), ("right".into(), r.clone())]);
    let out = graph.forward_named(&ports)?;
    assert_eq!(out["skip"].data(), x.data());
    check("multi.output", out["out"].data());
    out["out"]
        .square()?
        .sum()?
        .add(&out["skip"].sum()?)?
        .backward()?;
    check("multi.dx", x.grad().unwrap());
    check("multi.dr", r.grad().unwrap());
    check("multi.da", graph.parameters()[0].grad().unwrap());
    assert!(graph.forward(&x).is_err());
    ports.insert("left".into(), x.transpose(0, 1)?);
    assert!(graph.forward_named(&ports).is_err());
    ports.insert("left".into(), x.to_dtype(DType::F32)?);
    assert!(graph.forward_named(&ports).is_err());
    ports.remove("left");
    assert!(graph.forward_named(&ports).is_err());
    Ok(())
}
#[test]
fn exact_per_feature_delay_across_short_and_long_chunks_and_scale() -> Result<()> {
    let graph = imported("delay")?;
    let x = Tensor::parameter(values("delay.input"), [2, 7, 2])?;
    let y = graph.forward(&x)?;
    check("delay.output", y.data());
    let (a, state) = graph.forward_chunk(&x.narrow(1, 0, 1)?, None)?;
    let (b, state) = graph.forward_chunk(&x.narrow(1, 1, 4)?, Some(&state))?;
    let (c, state) = graph.forward_chunk(&x.narrow(1, 5, 2)?, Some(&state))?;
    let out = Tensor::concat(&[a, b, c], 1)?;
    assert_eq!(out.data(), y.data());
    assert_eq!(state["delay"][0].data(), x.narrow(1, 4, 3)?.data());
    out.square()?
        .sum()?
        .add(&state["delay"][0].sum()?)?
        .backward()?;
    check("delay.dx", x.grad().unwrap());
    check("delay.ds", graph.parameters()[0].grad().unwrap());
    let mut p = graph.state_dict();
    p.insert("scale.scale".into(), Tensor::zeros(&[2])?);
    assert_eq!(functional_call(&graph, &p, &x, true)?.data(), vec![0.; 28]);
    assert!(NirGraph::decode(&bytes("delay"), 2e-4).is_err());
    Ok(())
}

#[test]
fn recursive_neuron_keeps_voltage_and_feedback_and_rejects_invalid_graphs() -> Result<()> {
    let nodes = || {
        vec![
            ("in".into(), NirNode::Input(vec![1])),
            ("if".into(), NirNode::If(Default::default())),
            ("out".into(), NirNode::Output(vec![1])),
        ]
    };
    let edges = || {
        vec![
            ("in".into(), "if".into()),
            ("if".into(), "if".into()),
            ("if".into(), "out".into()),
        ]
    };
    assert!(NirGraph::new(nodes(), edges(), 1e-3).is_err());
    let net = NirGraph::new_recurrent(nodes(), edges(), 1e-3)?;
    let x = Tensor::parameter([vec![0.6, 0.6], vec![0.; 28]].concat(), [1, 30, 1])?;
    let (y, state) = net.forward_chunk(&x, None)?;
    assert_eq!(y.data(), [vec![0.], vec![1.; 29]].concat());
    assert_eq!(state["if"].len(), 2);
    y.sum()?.backward()?;
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
    let mut bad_nodes = nodes();
    let mut bad_edges = edges();
    bad_nodes.push(("bad".into(), NirNode::If(Default::default())));
    bad_edges.push(("bad".into(), "bad".into()));
    assert!(NirGraph::new_recurrent(bad_nodes, bad_edges, 1e-3).is_err());
    let mut bad_nodes = nodes();
    bad_nodes[1].1 = NirNode::Delay {
        shape: vec![1],
        steps: vec![usize::MAX],
    };
    assert!(NirGraph::new_recurrent(bad_nodes, edges(), 1e-3).is_err());
    Ok(())
}
#[test]
fn sum_pool_includes_zero_padding_and_preserves_input_gradients() -> Result<()> {
    let graph = NirGraph::new(
        vec![
            ("in".into(), NirNode::Input(vec![1, 2, 2])),
            (
                "sum".into(),
                NirNode::SumPool2d {
                    kernel: [2; 2],
                    stride: [1; 2],
                    padding: [1; 2],
                },
            ),
            ("out".into(), NirNode::Output(vec![1, 3, 3])),
        ],
        vec![("in".into(), "sum".into()), ("sum".into(), "out".into())],
        1e-4,
    )?;
    let net = NirGraph::decode(&graph.encode()?, 1e-4)?;
    let x = Tensor::parameter(vec![1., 2., 3., 4.], [1, 1, 1, 2, 2])?;
    let y = net.forward(&x)?;
    assert_eq!(y.data(), [1., 3., 2., 4., 10., 6., 3., 7., 4.]);
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), vec![4.; 4]);
    Ok(())
}
