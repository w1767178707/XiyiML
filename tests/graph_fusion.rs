use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, Module, StepMode},
    no_grad,
    random::Rng,
    snn::{Neuron, SpikingLayer},
};

fn data(dtype: DType) -> Result<Tensor> {
    let x = Tensor::new_with_dtype(
        (0..96).map(|i| ((i * 37) % 29) as f64 / 4. - 3.5).collect(),
        vec![4, 6, 4],
        dtype,
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    let eps = if a.dtype() == DType::F64 { 1e-12 } else { 3e-6 };
    for (u, v) in a.data().iter().zip(b.data()) {
        assert!((u - v).abs() < eps * (1. + v.abs()), "{u} vs {v}");
    }
}

fn gradients(x: &Tensor, a: &Tensor, b: &Tensor) -> Result<()> {
    close(a, b);
    for create in [false, true] {
        let grad = |y: &Tensor| -> Result<_> {
            Ok(y.square()?
                .sum()?
                .gradients(std::slice::from_ref(x), None, create)?
                .remove(0))
        };
        let lhs = grad(a)?;
        let rhs = grad(b)?;
        close(&lhs, &rhs);
        if create {
            close(&grad(&lhs)?, &grad(&rhs)?);
        }
    }
    Ok(())
}

#[test]
fn gate_backward_and_higher_derivatives() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for skip in [false, true] {
            for sigmoid in [true, false] {
                // Exercise both a non-contiguous input and a partial gate block.
                let source = if skip {
                    let t = Tensor::new_with_dtype(
                        (0..45).map(|i| (i as f64 - 22.) / 12.).collect(),
                        vec![3, 5, 3],
                        dtype,
                    )?;
                    t.set_requires_grad(true)?;
                    t
                } else {
                    data(dtype)?
                };
                let input = source.transpose(0, 2)?;
                let mut graph = ForwardGraph::new();
                let x = graph.input();
                let v = graph.square(x)?;
                let s = if sigmoid {
                    graph.apply(x, &nn::Sigmoid)?
                } else {
                    graph.apply(x, &nn::Tanh)?
                };
                let p = graph.mul(v, s)?;
                if skip {
                    graph.add(x, p)?;
                }
                let gate = if sigmoid {
                    input.sigmoid()?
                } else {
                    input.tanh()?
                };
                let value = input.square()?.mul(&gate)?;
                let expected = if skip { input.add(&value)? } else { value };
                assert_eq!(no_grad(|| graph.forward(&input))?.data(), expected.data());
                gradients(&source, &graph.forward(&input)?, &expected)?;
            }
        }
    }
    Ok(())
}

#[test]
fn shared_intermediates_and_broadcast_preserve_eager_behavior() -> Result<()> {
    let x = data(DType::F64)?;
    let mut g = ForwardGraph::new();
    let v = g.input();
    let row = g.narrow(v, 1, 1, 1)?;
    let s = g.apply(row, &nn::Tanh)?;
    let p = g.mul(s, v)?;
    g.add(p, s)?;
    let y = x.narrow(1, 1, 1)?.tanh()?;
    gradients(&x, &g.forward(&x)?, &y.mul(&x)?.add(&y)?)?;
    let layer = nn::Linear::new(4, 4, true, &mut Rng::new(3))?;
    let mut g = ForwardGraph::new();
    let h = g.apply(g.input(), &layer)?;
    let r = g.apply(h, &nn::Relu)?;
    g.sub(r, h)?;
    let z = layer.forward(&x)?;
    close(&no_grad(|| g.forward(&x))?, &z.relu()?.sub(&z)?);
    Ok(())
}

#[test]
fn spike_mean_fusion_matches_explicit_sequence_and_gradients() -> Result<()> {
    for (mode, axis) in [
        (StepMode::BatchFirst, 1),
        (StepMode::TimeMajor, 0),
        (StepMode::TimeLast, -1),
    ] {
        let x = data(DType::F32)?;
        let mut cell = SpikingLayer::sequence(Neuron::lif(2., true, Default::default())?);
        cell.set_step_mode(mode);
        let mut graph = ForwardGraph::new();
        let y = graph.apply(graph.input(), &cell)?;
        graph.mean_dim(y, axis, false)?;
        let direct = cell.forward(&x)?.mean_dim(axis, false)?;
        let result = graph.forward(&x)?;
        close(&result, &direct);
        let grad = |v: &Tensor| {
            v.square()?
                .sum()?
                .gradients(std::slice::from_ref(&x), None, false)
        };
        close(&grad(&result)?[0], &grad(&direct)?[0]);
        close(&no_grad(|| graph.forward(&x))?, &direct);
    }
    Ok(())
}
