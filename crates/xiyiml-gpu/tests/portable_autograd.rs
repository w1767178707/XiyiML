use xiyiml::{
    DType, Result, Tensor,
    nn::{BatchNorm1d, Dropout, ForwardGraph, Linear, Module, RegressionLoss, Sequential},
    no_grad,
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Device, Gpu};

fn value(x: f64) -> Result<Tensor> {
    Tensor::full(&[1, 1], x, DType::F32)
}

fn weight() -> Result<Linear> {
    let layer = Linear::new(1, 1, true, &mut Rng::new(42))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[2.])?;
    let bias = layer.bias.as_ref().unwrap();
    bias.assign(&[0.])?;
    bias.set_requires_grad(false)?;
    Ok(layer)
}

fn exercise_ports(device: Device<'_>) -> Result<f64> {
    let layer = weight()?;
    let graph = ForwardGraph::build_multi(3, |g, x| {
        let a = g.apply(x[0], &layer)?;
        let b = g.apply(x[1], &layer)?;
        let p = g.mul(a, b)?;
        let stop = g.detach(p)?;
        Ok(vec![a, p, a, stop])
    })?;
    let mut runner = device.bind_graph(&graph)?;
    let (x, y, z, one, two) = (value(3.)?, value(4.)?, value(5.)?, value(1.)?, value(2.)?);
    let inputs = [&x, &y, &z];
    let seeds = [&one, &two, &one, &one];
    x.set_requires_grad(true)?;
    x.set_grad(vec![19.])?;
    layer.weight.set_grad(vec![17.])?;
    let outputs = runner.forward_multi(&inputs)?;
    let v = no_grad(|| runner.vjp(&inputs, &seeds))?;
    assert_eq!(outputs.len(), 4);
    for ((a, b), expected) in outputs.iter().zip(&v.outputs).zip([6., 48., 6., 48.]) {
        assert_eq!(a.item()?, expected);
        assert_eq!(b.item()?, expected);
        assert!(!a.requires_grad() && !b.requires_grad());
    }
    assert_eq!(v.inputs[0].as_ref().unwrap().item()?, 36.);
    assert_eq!(v.inputs[1].as_ref().unwrap().item()?, 24.);
    assert!(v.inputs[2].is_none());
    assert_eq!(v.parameters.len(), 2);
    assert_eq!(
        v.parameters[&layer.weight.id()].as_ref().unwrap().item()?,
        102.
    );
    assert!(v.parameters[&layer.bias.as_ref().unwrap().id()].is_none());
    assert_eq!(layer.weight.grad().unwrap(), [17.]);
    assert!(!y.requires_grad());
    assert!(runner.step_objective(&inputs, 0.01).is_err());
    assert!(runner.step_gradients(&inputs, &[&one], 0.01).is_err());
    no_grad(|| runner.step_gradients(&inputs, &seeds, 0.01))?;
    runner.sync_to_cpu()?;
    assert!((layer.weight.item()? - 0.98).abs() < 1e-5);
    {
        let mut adam = runner.adam(AdamConfig {
            learning_rate: 0.01,
            ..Default::default()
        })?;
        assert!(adam.step_gradients(&inputs, &[&one]).is_err());
        assert_eq!(adam.steps(), 0);
        adam.step_gradients(&inputs, &seeds)?;
        assert_eq!(adam.steps(), 1);
    }
    runner.sync_to_cpu()?;
    assert_eq!(x.grad().unwrap(), [19.]);
    assert_eq!(layer.bias.as_ref().unwrap().item()?, 0.);
    layer.weight.item()
}

fn exercise_loss(device: Device<'_>) -> Result<Vec<f64>> {
    let layer = weight()?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let y = g.apply(x[0], &layer)?;
        Ok(vec![g.regression_loss(
            y,
            x[1],
            RegressionLoss::Huber(0.75),
        )?])
    })?;
    let mut runner = device.bind_graph(&graph)?;
    let (x, t) = (value(2.)?, value(3.)?);
    let batch = [&x, &t];
    let mut history = vec![runner.step_objective(&batch, 0.125)?];
    let mut adam = runner.adam(AdamConfig {
        learning_rate: 0.05,
        ..Default::default()
    })?;
    for _ in 0..3 {
        history.push(adam.step_objective(&batch)?);
    }
    assert_eq!(adam.steps(), 3);
    drop(adam);
    runner.sync_to_cpu()?;
    history.push(layer.weight.item()?);
    Ok(history)
}

#[test]
fn cpu_portable_training() -> Result<()> {
    assert!((exercise_ports(Device::Cpu)? - 0.97).abs() < 1e-5);
    assert_eq!(exercise_loss(Device::Cpu)?[0], 0.46875);
    Ok(())
}

#[test]
fn rejected_cpu_updates_do_not_advance_batch_norm_or_dropout() -> Result<()> {
    let model = Sequential::new()
        .add(BatchNorm1d::new(2, 1e-5, 0.1)?)
        .add(Dropout::new(0.25, 42)?);
    model.to_dtype(DType::F32)?;
    let mut runner = Device::Cpu.bind(&model)?;
    let bn = model.get_as::<BatchNorm1d>(0).unwrap();
    let rng = model.rng_states();
    let check = || -> Result<()> {
        assert_eq!(bn.num_batches_tracked.data_i64()?, [0]);
        assert_eq!(bn.running_mean.data(), [0., 0.]);
        assert_eq!(bn.running_var.data(), [1., 1.]);
        assert_eq!(model.rng_states(), rng);
        Ok(())
    };
    let x = Tensor::from_f32_values(vec![1., 2., 3., 4.], vec![2, 2])?;
    let wrong = Tensor::full(&[4], 1., DType::F32)?;
    let version = bn.num_batches_tracked.version();
    assert!(runner.step_gradients(&[&x], &[], 0.1).is_err());
    assert_eq!(bn.num_batches_tracked.version(), version);
    assert!(runner.step_gradients(&[&x], &[&wrong], 0.1).is_err());
    assert!(runner.step_objective(&[&x], 0.1).is_err());
    check()?;
    let mut adam = runner.adam(AdamConfig::default())?;
    assert!(adam.step_gradients(&[&x], &[&wrong]).is_err());
    assert!(adam.step_objective(&[&x]).is_err());
    assert_eq!(adam.steps(), 0);
    check()?;
    adam.step_gradients(&[&x], &[&x])?;
    assert_eq!(adam.steps(), 1);
    assert_eq!(bn.num_batches_tracked.data_i64()?, [1]);
    assert_ne!(model.rng_states(), rng);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn portable_model_gradients_and_updates_agree() -> Result<()> {
    let gpu = Gpu::new()?;
    let dev = Device::Gpu(&gpu);
    assert!((exercise_ports(dev)? - exercise_ports(Device::Cpu)?).abs() < 1e-5);
    for (a, b) in exercise_loss(dev)?
        .into_iter()
        .zip(exercise_loss(Device::Cpu)?)
    {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn mixed_discrete_and_continuous_inputs_match() -> Result<()> {
    let gpu = Gpu::new()?;
    let table = xiyiml::nn::Embedding::new(5, 3, &mut Rng::new(7))?;
    table.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let e = g.apply(x[0], &table)?;
        Ok(vec![g.add(e, x[1])?])
    })?;
    let ids = Tensor::from_i64(vec![4, 1, 4], vec![3])?;
    let x = Tensor::full(&[3, 3], 0.25, DType::F32)?;
    let inputs = [&ids, &x];
    let run = |device: Device<'_>| device.bind_graph(&graph)?.vjp(&inputs, &[&x]);
    let cpu = run(Device::Cpu)?;
    let device = run(Device::Gpu(&gpu))?;
    assert!(cpu.inputs[0].is_none() && device.inputs[0].is_none());
    assert_eq!(cpu.outputs[0].data(), device.outputs[0].data());
    assert_eq!(
        cpu.inputs[1].as_ref().unwrap().data(),
        device.inputs[1].as_ref().unwrap().data()
    );
    let key = table.weight.id();
    assert_eq!(
        cpu.parameters[&key].as_ref().unwrap().data(),
        device.parameters[&key].as_ref().unwrap().data()
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn scalar_seed_is_independent_of_an_overflowing_forward_value() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = weight()?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let y = g.apply(x[0], &layer)?;
        Ok(vec![g.add(y, x[1])?])
    })?;
    let mut runner = Device::Gpu(&gpu).bind_graph(&graph)?;
    let loss = runner.step_objective(&[&value(1.)?, &value(f64::INFINITY)?], 0.25)?;
    assert!(loss.is_infinite());
    runner.sync_to_cpu()?;
    assert_eq!(layer.weight.item()?, 1.75);
    Ok(())
}
