use xiyiml::{
    DType, Result, Tensor,
    func::{FunctionalState, functional_call},
    nn::{Module, Sequential, StepMode},
    random::Rng,
    snn::{
        Neuron, NeuronConfig, Reset, SpikingLayer, SurrogateFunction,
        functional::{detach_net, reset_net},
        models::{
            Benchmark, Connection, ResNetConfig, ResNetDepth, SpikformerConfig, VotingNetConfig,
        },
    },
};

fn integrate() -> Result<Neuron> {
    Neuron::integrate_and_fire(NeuronConfig {
        reset: Reset::Soft,
        detach_reset: true,
        ..Default::default()
    })
}

#[test]
fn opt_in_chunks_match_whole_sequence_and_keep_bptt() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for mode in [
            StepMode::BatchFirst,
            StepMode::TimeMajor,
            StepMode::TimeLast,
        ] {
            let axis = match mode {
                StepMode::TimeMajor => 0,
                StepMode::BatchFirst => 1,
                _ => 2,
            };
            let input =
                Tensor::new_with_dtype(vec![0.6; 2], [1, 2], dtype)?.unsqueeze(axis as isize)?;
            input.set_requires_grad(true)?;
            let mut layer = SpikingLayer::sequence(integrate()?);
            layer.set_step_mode(mode);
            assert_eq!(layer.forward(&input)?.data(), vec![0.; 2]);
            assert_eq!(layer.forward(&input)?.data(), vec![0.; 2]);
            let full = layer.forward(&Tensor::concat(&[input.clone(), input.clone()], axis)?)?;
            let expected = full.narrow(axis, 1, 1)?.sum()?.gradients(
                std::slice::from_ref(&input),
                None,
                false,
            )?;
            let net = Sequential::new().add(layer.streaming()?);
            net.forward(&input)?;
            let last = net.forward(&input)?;
            assert_eq!(last.data(), vec![1.; 2]);
            let actual = last
                .sum()?
                .gradients(std::slice::from_ref(&input), None, false)?;
            assert_eq!(actual[0].data(), expected[0].data());
            reset_net(&net);
            let first = Tensor::new_with_dtype(vec![0.6; 2], input.shape(), dtype)?;
            first.set_requires_grad(true)?;
            assert_eq!(net.forward(&first)?.data(), vec![0.; 2]);
            detach_net(&net)?;
            let last = net.forward(&input)?;
            assert_eq!(last.data(), vec![1.; 2]);
            last.sum()?.backward()?;
            assert!(first.grad().is_none());
        }
    }
    Ok(())
}

#[test]
fn streaming_rate_survives_shape_errors_and_functional_calls() -> Result<()> {
    let layer = SpikingLayer::rate(integrate()?).streaming()?;
    let x = Tensor::new(vec![0.6], [1, 1])?;
    assert_eq!(layer.forward(&x)?.data(), [0.]);
    assert!(layer.forward(&Tensor::new(vec![0.6; 2], [2, 1])?).is_err());
    assert_eq!(
        functional_call(&layer, &Default::default(), &x, true)?.data(),
        [0.]
    );
    assert_eq!(layer.forward(&x)?.data(), [1.]);
    Ok(())
}

#[derive(Debug)]
struct Slope(Tensor);

impl SurrogateFunction for Slope {
    fn primitive_function(
        &self,
        x: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        x.mul(match state {
            Some(s) => s.get("slope")?,
            None => &self.0,
        })
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("slope".into(), self.0.clone())]
    }
}

#[test]
fn learnable_surrogate_on_if_lif_and_plif_honors_overrides() -> Result<()> {
    for (neuron, gain) in [
        (integrate()?, 1.),
        (Neuron::lif(2., true, Default::default())?, 0.5),
        (
            Neuron::parametric_lif(2., true, Default::default(), DType::F64)?,
            0.5,
        ),
    ] {
        let slope = Tensor::parameter(vec![2.], [])?;
        let cell = neuron.with_surrogate(Slope(slope.clone()));
        let x = Tensor::parameter(vec![0.5, 3.], [1, 1, 2])?;
        let layer = SpikingLayer::sequence(cell);
        let out = layer.forward(&x)?;
        assert_eq!(out.data(), [0., 1.]);
        out.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), [2. * gain; 2]);
        assert_eq!(slope.grad().unwrap(), [3.5 * gain - 2.]);
        if let Some(w) = layer.cell().w() {
            assert_eq!(w.grad().unwrap(), [1.75]);
        }
        let other = Tensor::parameter(vec![3.], [])?;
        let out = functional_call(
            &layer,
            &[("surrogate.slope".into(), other.clone())].into(),
            &x,
            false,
        )?;
        let grad = out.sum()?.gradients(&[x, other], None, false)?;
        assert_eq!(grad[0].data(), [3. * gain; 2]);
        assert_eq!(grad[1].data(), [3.5 * gain - 2.]);
    }
    Ok(())
}

#[test]
fn preset_factory_visits_nested_sites_and_registers_user_parameters() -> Result<()> {
    let mut rng = Rng::new(4);
    let mut vote = VotingNetConfig::new(Benchmark::Mnist, 2);
    vote.hidden = 4;
    let mut net =
        vote.build_with_neurons(&mut rng, |_, _| Ok(SpikingLayer::sequence(integrate()?)))?;
    net.eval();
    let x = Tensor::full(&[1, 2, 1, 28, 28], 0.5, DType::F64)?;
    assert_eq!(net.forward(&x)?.shape(), [1, 10]);
    let mut resnet = ResNetConfig::new(ResNetDepth::R18, Connection::PostActivation, 2);
    resnet.width = 2;
    resnet.small_stem = true;
    let mut paths = vec![];
    let net = resnet.build_with_neurons(&mut rng, |path, n| {
        paths.push(path.to_string());
        Ok(SpikingLayer::sequence(
            n.with_surrogate(Slope(Tensor::parameter(vec![2.], [])?)),
        ))
    })?;
    assert_eq!(paths.len(), 17);
    assert!(paths.iter().any(|p| p.contains(".branch.")));
    let params = net.named_parameters();
    for path in paths {
        assert!(
            params
                .iter()
                .any(|(name, _)| *name == format!("{path}.surrogate.slope"))
        );
    }
    let mut thresholds = vec![];
    let config = SpikformerConfig {
        dim: 8,
        depth: 1,
        heads: 1,
        ..Default::default()
    };
    config.build_with_neurons(&mut rng, |path, n| {
        thresholds.push((path.to_owned(), n.config().threshold));
        SpikingLayer::sequence(n).streaming()
    })?;
    assert!(
        thresholds
            .iter()
            .any(|(path, t)| path.starts_with("attention0.") && *t == config.attention_threshold)
    );
    Ok(())
}
