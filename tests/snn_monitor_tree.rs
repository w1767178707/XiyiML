use xiyiml::{
    Error, Result, Tensor,
    nn::{self, ForwardGraph, Module},
    snn::{flex::FlexSn, monitor::Monitor},
};

#[test]
fn borrowed_branch_observes_nested_paths_and_reverse_edges() -> Result<()> {
    let seq = nn::Sequential::new()
        .add_named("relu", nn::Relu)?
        .add_named(
            "neuron",
            FlexSn::portable([0.], [], |x, [v], []| {
                let u = x + v * 0.5;
                (u, [u])
            })?,
        )?;
    let graph = ForwardGraph::build_multi(2, |g, ins| {
        let a = g.apply_named(ins[0], "encoder", &seq)?;
        let sum = g.add(a, ins[1])?;
        Ok(vec![a, sum])
    })?;
    let log = Monitor::new(3)?;
    assert!(log.attach_graph(&graph, &["encoder.missing"]).is_err());
    let session = log.attach_graph(&graph, &[])?;
    assert_eq!(session.paths(), ["encoder.relu", "encoder.neuron"]);
    let x = Tensor::parameter(vec![1., -1., 2.], [1, 3])?;
    let y = Tensor::parameter(vec![0.5, 1., 2.], [1, 3])?;
    let outputs = session.forward_multi(&[&x, &y])?;
    assert_eq!(outputs[0].data(), [1., 0.5, 2.25]);
    assert_eq!(outputs[1].data(), [1.5, 1.5, 4.25]);
    outputs[0].add(&outputs[1])?.sum()?.backward()?;
    let rec = log.named("encoder.neuron").pop().unwrap();
    assert_eq!(rec.grad_output.unwrap().data(), [2.; 3]);
    assert_eq!(rec.grad_input.unwrap().data(), [3.5, 3., 2.]);
    assert_eq!(x.grad().unwrap(), [3.5, 0., 2.]);
    session.forward_multi(&[&x, &y])?;
    assert_eq!(log.len(), 3);
    assert!(
        session
            .forward_multi(&[&x, &Tensor::new(vec![0.; 2], vec![2])?])
            .is_err()
    );
    assert_eq!(log.named("encoder.relu").len(), 1);
    log.disable();
    session.forward_multi(&[&x, &y])?;
    assert_eq!(log.len(), 3);
    Ok(())
}

#[derive(Debug)]
struct Eager(Tensor);
impl Module for Eager {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.0.clone(), self.0.clone()]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.0)
    }
}

#[test]
fn persistent_parameter_hooks_deduplicate_and_detach_on_drop() -> Result<()> {
    let model = Eager(Tensor::parameter(vec![2.], [])?);
    let x = Tensor::new(vec![3., 4.], vec![2])?;
    let log = Monitor::new(3)?;
    assert!(matches!(
        log.watch_parameters(&model, &["absent"]),
        Err(Error::InvalidArgument(_))
    ));
    let hooks = log.watch_parameters(&model, &[])?;
    for _ in 0..2 {
        model.forward(&x)?.sum()?.backward()?;
    }
    assert_eq!(log.len(), 2);
    assert_eq!(log.get(1).unwrap().grad_output.unwrap().data(), [14.]);
    drop(hooks);
    model.forward(&x)?.sum()?.backward()?;
    assert_eq!(log.len(), 2);
    log.clear();
    let session = log.attach(&model, &[])?;
    assert_eq!(session.forward(&x)?.data(), [6., 8.]);
    assert_eq!(log.get(0).unwrap().name, "<root>");
    Ok(())
}
