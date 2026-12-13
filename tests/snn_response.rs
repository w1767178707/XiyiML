use xiyiml::{
    DType, Result, Tensor, func,
    nn::Module,
    no_grad,
    optim::{Optimizer, Sgd},
    snn::{Neuron, NeuronConfig, PifConfig, SpikingLayer, SrmConfig},
};

fn check(key: &str, i: usize, value: &Tensor) {
    let prefix = format!("{key}.{i}\t");
    let expected: Vec<f64> = include_str!("fixtures/snn_response.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&prefix))
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(expected.len(), value.numel());
    for (a, b) in value.data().iter().zip(expected) {
        assert!(
            (a - b).abs() < 2e-11 * (1. + b.abs()),
            "{prefix} {a} != {b}"
        );
    }
}

fn response(detach_reset: bool) -> SrmConfig {
    SrmConfig {
        epsilon: vec![
            vec![0.25, 0.1, 0.05],
            vec![0.625, 0.25, 0.125],
            vec![0.875, 0.5, 0.25],
        ],
        eta: vec![-0.7, -0.35, -0.125, -0.05],
        threshold_kernel: vec![0.5, 0.125],
        resting: 0.1,
        threshold: 0.85,
        detach_reset,
        ..Default::default()
    }
}

#[test]
fn sampled_response_matches_independent_causal_convolutions_and_hvp() -> Result<()> {
    for detach in [false, true] {
        let cell = Neuron::srm(response(detach), DType::F64)?;
        let x = Tensor::parameter(
            vec![
                1., 0.2, 1.75, 0.4, 0., 1.3, 1., -0.5, 0.5, 1., 0.6, 0.75, 2., 0.25,
            ],
            [7, 2],
        )?;
        let (y, s) = cell.multi_step_with_state(&x, None)?;
        let key = if detach { "srm1" } else { "srm0" };
        check(key, 0, &y);
        check(key, 1, &s.voltage);
        let (inference, state) = no_grad(|| cell.multi_step_with_state(&x, None))?;
        assert_eq!(inference.data(), y.data());
        assert_eq!(state.voltage.data(), s.voltage.data());
        let mut leaves = vec![x.clone()];
        leaves.extend(cell.parameters());
        let seed = Tensor::new((1..=14).map(|i| i as f64 / 17.).collect(), [7, 2])?;
        let objective = y.mul(&seed)?.sum()?.add(&s.voltage.sum()?.scale(0.375)?)?;
        let gradients = objective.gradients(&leaves, None, true)?;
        let numeric = objective.gradients(&leaves, None, false)?;
        for (j, g) in numeric.iter().enumerate() {
            check(key, 2 + j, g);
        }
        let mut direction = Tensor::scalar(0.);
        for (j, g) in gradients.iter().enumerate() {
            check(key, 2 + j, g);
            direction = direction.add(&g.sum()?.scale((j + 1) as f64)?)?;
        }
        for (j, h) in direction
            .gradients(&leaves, None, false)?
            .iter()
            .enumerate()
        {
            check(key, 6 + j, h);
        }
        let split = cell.multi_step(&x.narrow(0, 0, 3)?)?;
        let tail = cell.multi_step(&x.narrow(0, 3, 4)?)?;
        let segmented = Tensor::concat(&[split, tail], 0)?;
        assert_eq!(segmented.data(), y.data());
        let loss = segmented
            .mul(&seed)?
            .sum()?
            .add(&cell.voltage().unwrap().sum()?.scale(0.375)?)?;
        for graph in [false, true] {
            for (j, g) in loss.gradients(&leaves, None, graph)?.iter().enumerate() {
                check(key, 2 + j, g);
            }
        }
        assert_eq!(cell.voltage().unwrap().data(), s.voltage.data());
        cell.detach_state();
        let detached = cell.state().unwrap();
        assert!(!detached.inputs.requires_grad() && !detached.spikes.requires_grad());
        cell.reset();
        assert!(cell.state().is_none());
        let mut optimizer = Sgd::new(cell.parameters(), 0.02)?;
        let before = cell.parameters()[0].data();
        objective.backward()?;
        optimizer.step()?;
        assert_ne!(before, cell.parameters()[0].data());
    }
    Ok(())
}

#[test]
fn one_frame_chunks_keep_gradients_across_unequal_kernel_lengths() -> Result<()> {
    for detach in [true, false] {
        let cell = Neuron::srm(
            SrmConfig {
                eta: vec![0.1],
                threshold_kernel: vec![-0.2, 0.3, 0.05, 0.1],
                detach_reset: detach,
                ..Default::default()
            },
            DType::F64,
        )?;
        let input = Tensor::parameter(vec![0.4, 1., 0.7, 0.65, 1.25, 0.35], [6])?;
        let mut leaves = cell.parameters();
        leaves.push(input.clone());
        let (all, state) = cell.multi_step_with_state(&input, None)?;
        let loss = all.sum()?.add(&state.voltage)?;
        let mut steps = Vec::new();
        for i in 0..6 {
            steps.push(cell.single_step(&input.select(0, i)?)?);
        }
        let streamed = Tensor::stack(&steps, 0)?;
        assert_eq!(streamed.data(), all.data());
        let chunked = streamed.sum()?.add(&cell.voltage().unwrap())?;
        let expected = loss.gradients(&leaves, None, true)?;
        for graph in [false, true] {
            for (a, b) in chunked
                .gradients(&leaves, None, graph)?
                .iter()
                .zip(&expected)
            {
                for (actual, reference) in a.data().iter().zip(b.data()) {
                    assert!((actual - reference).abs() < 2e-12);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn response_layer_replaces_trained_kernels_and_preserves_state_on_failure() -> Result<()> {
    let cell = Neuron::srm(
        SrmConfig {
            epsilon: vec![vec![1.]],
            eta: vec![0.],
            threshold_kernel: vec![0.],
            ..Default::default()
        },
        DType::F32,
    )?;
    let x = Tensor::full(&[2, 4, 3], 1., DType::F32)?;
    cell.single_step(&x.select(1, 0)?)?;
    let before = cell.state().unwrap();
    let mut invalid = before.clone();
    invalid.spikes = Tensor::full(&invalid.spikes.shape(), 0.25, DType::F32)?;
    assert!(
        cell.single_step_with_state(&x.select(1, 0)?, Some(&invalid))
            .is_err()
    );
    assert!(
        cell.single_step(&Tensor::full(&[2, 3], f64::NAN, DType::F32)?)
            .is_err()
    );
    assert_eq!(
        before.age.data_i64()?,
        cell.state().unwrap().age.data_i64()?
    );
    let layer = SpikingLayer::rate(cell);
    assert_eq!(layer.forward(&x)?.data(), vec![0.5; 6]);
    let mut parameters: std::collections::BTreeMap<_, _> =
        layer.named_parameters().into_iter().collect();
    let kernel = Tensor::full(&[1, 1], 0.5, DType::F32)?;
    kernel.set_requires_grad(true)?;
    parameters.insert("epsilon".into(), kernel.clone());
    let result = func::functional_call(&layer, &parameters, &x, true)?;
    assert_eq!(result.data(), vec![0.; 6]);
    result.sum()?.backward()?;
    assert!(kernel.grad().unwrap()[0] > 0.);
    assert_eq!(layer.forward(&x)?.data(), vec![0.5; 6]);
    assert!(
        Neuron::srm(
            SrmConfig {
                epsilon: vec![vec![0.], vec![]],
                ..Default::default()
            },
            DType::F32
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn perfect_if_integrates_only_active_time_and_propagates_refractory_gradients() -> Result<()> {
    let pif = Neuron::pif(PifConfig {
        dt: 0.75,
        capacitance: 2.,
        bias: 0.25,
        threshold: 0.5,
        reset_voltage: -0.25,
        refractory: 1.125,
        soft_reset: false,
    })?;
    let x = Tensor::parameter(vec![2., 8., 4., -2., 3., 1., 1.], [7])?;
    let v = Tensor::parameter(vec![-0.25], [])?;
    let (spikes, [voltage, left]) =
        pif.multi_step_trace(&x, Some(&[v.clone(), Tensor::scalar(0.)]))?;
    for (i, value) in [&spikes, &voltage, &left].iter().enumerate() {
        check("pif", i, value);
    }
    let loss = spikes
        .sum()?
        .add(&voltage.select(0, 6)?.scale(0.25)?)?
        .add(&left.select(0, 6)?.scale(0.5)?)?;
    for (i, g) in loss.gradients(&[x, v], None, false)?.iter().enumerate() {
        check("pif", i + 3, g);
    }
    let pif = Neuron::pif(PifConfig {
        soft_reset: true,
        refractory: 1.,
        ..Default::default()
    })?;
    assert_eq!(
        pif.multi_step(&Tensor::new(vec![3., 0., 0.], [3])?)?.data(),
        [1., 0., 1.]
    );
    Ok(())
}

#[test]
fn hard_reset_and_intermediate_voltage_overflow_are_stable_across_chunks() -> Result<()> {
    let pif = Neuron::pif(PifConfig {
        reset_voltage: -65.,
        ..Default::default()
    })?;
    pif.single_step(&Tensor::scalar(1e20))?;
    assert_eq!(pif.voltage().unwrap().item()?, -65.);
    let srm = Neuron::srm(
        SrmConfig {
            epsilon: vec![vec![2.]],
            eta: vec![0.],
            threshold_kernel: vec![0.],
            ..Default::default()
        },
        DType::F16,
    )?;
    let events = Tensor::new_with_dtype(vec![60000., 0.], [2], DType::F16)?;
    srm.single_step(&Tensor::full(&[], 0.25, DType::F16)?)?;
    for input in [&events, &events.narrow(0, 0, 1)?] {
        assert!(srm.multi_step(input).is_err());
        assert!(no_grad(|| srm.multi_step(input)).is_err());
        assert_eq!(srm.voltage().unwrap().item()?, 0.5);
    }
    Ok(())
}

#[test]
fn refractory_clock_handles_decimal_boundaries_and_half_precision() -> Result<()> {
    for (delay, steps) in [(0.3, 3), (0.4, 4)] {
        let cell = Neuron::pif(PifConfig {
            dt: 0.1,
            refractory: delay,
            ..Default::default()
        })?;
        let output = cell
            .multi_step(&Tensor::full(&[steps + 2], 10., DType::F64)?)?
            .data();
        assert_eq!(output[0], 1.);
        assert!(output[1..=steps].iter().all(|&x| x == 0.));
        assert_eq!(output[steps + 1], 1.);
    }
    let cell = Neuron::pif(PifConfig {
        dt: 0.01,
        refractory: 64.,
        ..Default::default()
    })?;
    let events = Tensor::full(&[6402], 128., DType::F16)?;
    let output = cell.multi_step(&events)?;
    assert_eq!(output.dtype(), DType::F16);
    assert_eq!(output.data().iter().sum::<f64>(), 2.);
    assert_eq!(cell.state().unwrap()[1].dtype(), DType::F64);
    let cell = Neuron::pif(Default::default())?.with_solver(xiyiml::snn::Solver::Euler, 257)?;
    assert!(
        cell.single_step(&Tensor::full(&[], 512., DType::BF16)?)
            .is_err()
    );
    Ok(())
}

#[test]
fn mixed_precision_refractory_clock_supports_differentiable_backward() -> Result<()> {
    let pif = Neuron::pif(PifConfig {
        refractory: 0.25,
        ..Default::default()
    })?;
    let x = Tensor::new_with_dtype(vec![1.25, 0.75, 1.], [3], DType::F32)?;
    x.set_requires_grad(true)?;
    let (spikes, [v, left]) = pif.multi_step_trace(&x, None)?;
    assert_eq!(v.dtype(), DType::F32);
    assert_eq!(left.dtype(), DType::F64);
    let loss = spikes.sum()?.add(&v.sum()?)?.add(&left.sum()?)?;
    let args = [x];
    let g = loss.gradients(&args, None, true)?;
    let expected = loss.gradients(&args, None, false)?;
    for (a, b) in g[0].data().iter().zip(expected[0].data()) {
        assert!((a - b).abs() < 2e-6);
    }
    let h = g[0].sum()?.gradients(&args, None, false)?;
    assert!(h[0].data().iter().all(|v| v.is_finite()));
    assert!(h[0].data().iter().any(|v| v.abs() > 1e-5));
    Ok(())
}

#[test]
fn learnable_nonleaky_gain_matches_explicit_scaled_if() -> Result<()> {
    let x = Tensor::parameter(vec![0.25, 0.75, -0.25, 0.5], [4, 1])?;
    let cell = Neuron::parametric_if(1.5, NeuronConfig::default(), DType::F64)?;
    let w = cell.w().unwrap().clone();
    let expected =
        Neuron::integrate_and_fire(NeuronConfig::default())?.multi_step(&x.mul(&w.exp()?)?)?;
    let layer = SpikingLayer::sequence(cell);
    let actual = layer.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
    assert_eq!(actual.data(), expected.data());
    let args = [x, w];
    for (a, b) in actual
        .sum()?
        .gradients(&args, None, false)?
        .iter()
        .zip(expected.sum()?.gradients(&args, None, false)?)
    {
        assert_eq!(a.data(), b.data());
    }
    Ok(())
}
