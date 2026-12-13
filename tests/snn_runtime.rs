use xiyiml::{
    Result, Tensor,
    func::{self, FunctionalState},
    nn::{self, Module, Sequential, StepMode},
    snn::{
        Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate, SurrogateFunction,
        SurrogateFunctionBase,
        base::{BaseNode, Integrate},
        encoding::{Latency, Period, StatefulEncoder, StatelessEncoder, WeightedPhase},
        functional::{
            collect_reset_modules, detach_net, reset_net, set_step_mode, set_threshold_margin,
        },
        layer::StepModeContainer,
    },
};
fn check(key: &str, t: &Tensor) {
    let expected: Vec<f64> = include_str!("fixtures/snn_runtime.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&format!("{key}\t")))
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(expected.len(), t.numel());
    for (u, v) in t.data().iter().zip(expected) {
        assert!((u - v).abs() < 2e-13, "{key}: {u} {v}");
    }
}

fn test_period<E: Period>(name: &str, generator: E, n: usize) -> Result<()> {
    let input = Tensor::new(vec![0., 0.25, 0.875, 0.125, 0.5, 0.625], [2, 3])?;
    let mut enc = StatefulEncoder::new(generator, n)?;
    assert!(enc.single_step(None).is_err());
    let head = enc.multi_step(Some(&input), 2)?;
    assert!(enc.multi_step(None, 0).is_err());
    let tail = enc.multi_step(Some(&input.zeros_like()?), 7)?;
    check(name, &Tensor::concat(&[head, tail], 0)?);
    assert_eq!(enc.state().unwrap().position, 9 % n);
    reset_net(&enc);
    check(
        &format!("{name}.reset"),
        &enc.single_step(Some(&input.zeros_like()?))?,
    );
    for (mode, axis) in [
        (StepMode::TimeMajor, 0),
        (StepMode::BatchFirst, 1),
        (StepMode::TimeLast, 2),
    ] {
        set_step_mode(&mut enc, mode);
        reset_net(&enc);
        let s = input
            .unsqueeze(0)?
            .expand(&[9, 2, 3])?
            .movedim(&[0], &[axis])?;
        let y = enc.forward(&s)?;
        check(name, &y.movedim(&[axis], &[0])?);
        let prior = enc.state().unwrap().position;
        let y = func::functional_call(&enc, &Default::default(), &s, true)?;
        check(name, &y.movedim(&[axis], &[0])?);
        assert_eq!(enc.state().unwrap().position, prior);
    }
    Ok(())
}

#[test]
fn stateful_encoding_matches_spikingjelly_cache_reset_and_layouts() -> Result<()> {
    test_period("lat", Latency::Linear, 4)?;
    test_period("log", Latency::Logarithmic, 4)?;
    test_period("phase", WeightedPhase, 3)?;
    let mut pass = StatelessEncoder::new(nn::Relu);
    set_step_mode(&mut pass, StepMode::TimeMajor);
    assert_eq!(pass.step_mode(), Some(StepMode::TimeMajor));
    assert_eq!(
        pass.forward(&Tensor::new(vec![-1., 1.], [2, 1])?)?.data(),
        [0., 1.]
    );
    Ok(())
}

#[derive(Debug)]
struct Duplicate;
impl Period for Duplicate {
    fn encode_period(&self, x: &Tensor, steps: usize) -> Result<Tensor> {
        Tensor::stack(&vec![x.clone(); steps], 0)
    }
}

#[test]
fn period_gradient_and_truncation_are_independent_of_future_samples() -> Result<()> {
    let x = Tensor::parameter(vec![1., 2.], [2])?;
    let enc = StatefulEncoder::new(Duplicate, 3)?;
    let y = enc.multi_step(Some(&x), 8)?;
    detach_net(&enc)?;
    assert!(!enc.single_step(None)?.requires_grad());
    y.sum()?.backward()?;
    assert_eq!(x.grad().unwrap(), [8., 8.]);
    reset_net(&enc);
    assert!(enc.state().is_none());
    Ok(())
}

#[derive(Debug)]
struct Trainable(Tensor);
impl SurrogateFunction for Trainable {
    fn primitive_function(
        &self,
        x: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        x.mul(match state {
            Some(s) => s.get("slope")?,
            None => &self.0,
        })?
        .sigmoid()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("slope".into(), self.0.clone())]
    }
}

#[test]
fn primitive_and_hard_mode_match_sj_and_train_replaced_parameters() -> Result<()> {
    let x = Tensor::parameter(vec![-1.2, 0., 0.5, 0.2, -0.1, 0.7], [2, 3])?;
    let mut exact = SurrogateFunctionBase::new(Surrogate::Sigmoid { alpha: 2. });
    let mut trainable = SurrogateFunctionBase::new(Trainable(Tensor::parameter(vec![1.], [])?));
    for m in [true, false] {
        exact.set_spiking_mode(m);
        trainable.set_spiking_mode(m);
        let value = exact.forward(&x)?;
        check(&format!("sigmoid{}", u8::from(m)), &value);
        let slope = Tensor::parameter(vec![2.], [])?;
        let custom = func::functional_call(
            &trainable,
            &[("slope".into(), slope.clone())].into(),
            &x,
            true,
        )?;
        assert_eq!(value.data(), custom.data());
        for y in [value, custom] {
            let dx = y.sum()?.gradients(std::slice::from_ref(&x), None, false)?;
            check(&format!("grad{}", u8::from(m)), &dx[0]);
        }
        let result = func::functional_call(
            &trainable,
            &[("slope".into(), slope.clone())].into(),
            &x,
            true,
        )?;
        result.sum()?.backward()?;
        assert!(slope.grad().unwrap()[0].abs() > 1e-4);
        assert!(trainable.parameters()[0].grad().is_none());
    }
    Ok(())
}
#[test]
fn training_margin_and_scalar_evaluation_match_sj() -> Result<()> {
    let mut cell = BaseNode::new(
        Integrate,
        NeuronConfig {
            reset: Reset::Soft,
            ..Default::default()
        },
    )?;
    let labels = Tensor::new(vec![0., 1., 1., 0., 0., 1.], [2, 3])?;
    for training in [true, false] {
        reset_net(&cell);
        cell.set_training(training);
        set_threshold_margin(&mut cell, &labels, 1., 0.9, 1.1)?;
        let s = cell.single_step(&labels.ones_like()?)?;
        check(&format!("margin{}", u8::from(training)), &s);
        check(
            &format!("voltage{}", u8::from(training)),
            &cell.state().unwrap().voltage,
        );
    }
    Ok(())
}

#[derive(Debug)]
struct Shared(Sequential);
impl Module for Shared {
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![("a".into(), &self.0), ("b".into(), &self.0)]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.0.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.parameters()
    }
}
#[test]
fn nested_dynamic_modes_preserve_time_and_stream_reset() -> Result<()> {
    let mut model = Sequential::new().add(Sequential::new().add(SpikingLayer::sequence(
        Neuron::integrate_and_fire(NeuronConfig::default())?,
    )));
    let x = Tensor::parameter(vec![0.6; 12], [3, 2, 2])?;
    let expected = vec![0., 0., 0., 0., 1., 1., 1., 1., 0., 0., 0., 0.];
    for (mode, axis) in [
        (StepMode::TimeMajor, 0),
        (StepMode::BatchFirst, 1),
        (StepMode::TimeLast, 2),
    ] {
        set_step_mode(&mut model, mode);
        let y = model
            .forward(&x.movedim(&[0], &[axis])?)?
            .movedim(&[axis], &[0])?;
        assert_eq!(y.data(), expected);
    }
    set_step_mode(&mut model, StepMode::Single);
    let graph = Shared(model);
    assert_eq!(collect_reset_modules(&graph).len(), 1);
    let frame = x.select(0, 0)?;
    assert_eq!(graph.forward(&frame)?.data(), [0.; 4]);
    detach_net(&graph)?;
    assert_eq!(graph.forward(&frame)?.data(), [1.; 4]);
    let _ = graph.forward(&frame)?;
    reset_net(&graph);
    assert_eq!(graph.forward(&frame)?.data(), [0.; 4]);
    let mut wrapper = StepModeContainer::new(
        StepModeContainer::new(nn::Relu, true, StepMode::Single),
        false,
        StepMode::BatchFirst,
    );
    set_step_mode(&mut wrapper, StepMode::TimeLast);
    assert_eq!(wrapper.module.step_mode, StepMode::Single);
    Ok(())
}

#[test]
fn streaming_layers_agree_on_all_layouts_and_reset() -> Result<()> {
    use xiyiml::{
        random::Rng,
        snn::layer::{Delay, DropConnectLinear, Dropout, NeuNorm, Recurrent, SynapseFilter},
    };
    let signal = Tensor::parameter((0..24).map(|v| v as f64 / 16.).collect(), [4, 2, 3])?;
    let mut drop = Dropout::new(0.5, 44)?;
    drop.eval();
    let mut layers: Vec<Box<dyn Module>> = vec![
        Box::new(Delay::new(2)),
        Box::new(SynapseFilter::new(2.)?),
        Box::new(Recurrent::element_wise(nn::Relu, Tensor::add)),
        Box::new(BaseNode::new(Integrate, NeuronConfig::default())?),
        Box::new(drop),
        Box::new(DropConnectLinear::new(3, 2, true, 0., true, 4)?),
        Box::new(NeuNorm::new(3, 1, 1, 0.5, true, &mut Rng::new(2))?),
    ];
    for (i, layer) in layers.iter_mut().enumerate() {
        let x = if i == 6 {
            signal.reshape(&[4, 2, 3, 1, 1])?
        } else {
            signal.clone()
        };
        let expected = layer.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
        for (mode, axis) in [(StepMode::TimeLast, -1), (StepMode::TimeMajor, 0)] {
            set_step_mode(&mut **layer, mode);
            let actual = layer
                .forward(&x.movedim(&[0], &[axis])?)?
                .movedim(&[axis], &[0])?;
            assert_eq!(actual.data(), expected.data(), "{i}");
        }
        set_step_mode(&mut **layer, StepMode::Single);
        for _ in 0..2 {
            reset_net(&**layer);
            let actual = xiyiml::snn::functional::multi_step_forward(&x, |v| layer.forward(v))?;
            assert_eq!(actual.data(), expected.data(), "stream {i}");
        }
    }
    let cell = xiyiml::snn::temporal::Psn::sliding(2, Surrogate::Sigmoid { alpha: 2. })?;
    let _ = cell.single_step(&signal.select(0, 0)?)?;
    assert!(cell.state().is_some());
    reset_net(&cell);
    assert!(cell.state().is_none());
    Ok(())
}

#[test]
fn chunk_boundaries_preserve_order_ragged_tail_and_gradient_cut() -> Result<()> {
    use xiyiml::snn::functional::chunk_forward;
    let x = Tensor::parameter((1..=109).map(f64::from).collect(), [109, 1])?;
    for width in [1, 4, 9, usize::MAX] {
        for truncate in [true, false] {
            let mut cuts = 0;
            let (out, total) = chunk_forward(
                &x,
                width,
                Some(Tensor::scalar(0.)),
                |part, prev| Ok((part.clone(), prev.unwrap().add(&part.sum()?)?)),
                |s| {
                    cuts += 1;
                    if truncate { s.detach() } else { s }
                },
            )?;
            assert_eq!(out.data(), x.data());
            assert_eq!(total.data(), [5995.]);
            assert_eq!(cuts, 108 / width);
            let start = if truncate { cuts * width } else { 0 };
            let dx = total.gradients(std::slice::from_ref(&x), None, false)?;
            assert_eq!(
                dx[0].data(),
                (0..109).map(|i| f64::from(i >= start)).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn wrapped_delay_preserves_the_time_axis_and_functional_calls_are_isolated() -> Result<()> {
    use xiyiml::snn::layer::{Delay, MultiStep};
    let x = Tensor::parameter(vec![1., 2., 3., 4., 5., 6.], [3, 1, 2])?;
    let expected = [0., 0., 1., 2., 3., 4.];
    let model = StepModeContainer::new(
        Sequential::new().add(Delay::new(1)),
        true,
        StepMode::TimeMajor,
    );
    let mapped = MultiStep::new(Delay::new(1));
    for y in [
        model.forward(&x)?,
        func::functional_call(&model, &Default::default(), &x, true)?,
        mapped.multi_step(&x)?,
    ] {
        assert_eq!(y.data(), expected);
        let dx = y.sum()?.gradients(std::slice::from_ref(&x), None, false)?;
        assert_eq!(dx[0].data(), [1., 1., 1., 1., 0., 0.]);
    }
    assert_eq!(model.forward(&x.narrow(0, 0, 1)?)?.data(), [5., 6.]);
    reset_net(&model);
    assert_eq!(model.forward(&x.narrow(0, 0, 1)?)?.data(), [0., 0.]);
    Ok(())
}
