use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module},
    optim::AdamConfig,
    random::Rng,
};
use xiyiml_gpu::{Gpu, GpuTensor};

fn t(x: &[f32], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(x.to_vec(), shape.to_vec())
}

#[test]
#[ignore = "requires Vulkan"]
fn scalar_graph_loss_has_automatic_seed_for_sgd_and_adam() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(1, 1, false, &mut Rng::new(3))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[2.])?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let y = g.apply(x[0], &layer)?;
        let residual = g.sub(y, x[1])?;
        let squared = g.square(residual)?;
        let sum = g.sum_dim(squared, 1, false)?;
        Ok(vec![g.mean_dim(sum, 0, false)?])
    })?;
    let mut model = gpu.accelerate_graph(&graph)?;
    let x = gpu.upload(&t(&[2., 3.], &[2, 1])?)?;
    let target = gpu.upload(&t(&[1., 2.], &[2, 1])?)?;
    let before = gpu.transfer_stats();
    let loss = model.step_objective(&[&x, &target], 0.01)?;
    let transfers = gpu.transfer_stats().since(before);
    assert_eq!((transfers.submissions, transfers.downloaded_bytes), (1, 0));
    close(&loss, &[12.5])?;
    model.sync_to_cpu()?;
    assert!((layer.weight.data()[0] - 1.82).abs() < 1e-6);
    let mut adam = model.adam(AdamConfig {
        learning_rate: 0.01,
        ..Default::default()
    })?;
    adam.step_objective(&[&x, &target])?;
    adam.model().sync_to_cpu()?;
    assert!((layer.weight.data()[0] - 1.81).abs() < 1e-6);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn validate_time_on_fused_paths_and_discrete_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = ForwardGraph::build(|g, x| {
        let rhs = g.transpose(x, 0, 1)?;
        g.matmul(x, rhs)
    })?
    .unrolled(2, 0, None)?;
    let model = gpu.accelerate_graph(&graph)?;
    let longer = gpu.upload(&t(&[1.; 12], &[3, 2, 2])?)?;
    assert!(model.forward(&longer).is_err());
    assert!(model.forward_multi(&[&longer]).is_err());
    let valid = longer.narrow(0, 0, 2)?;
    close(&model.forward(&valid)?, &[2.; 8])?;
    let tokens = gpu.tokens(&Tensor::from_i64(vec![1], vec![1])?)?;
    let identity = ForwardGraph::new();
    let seed = gpu.upload(&t(&[1.], &[1])?)?;
    assert!(
        gpu.accelerate_graph(&identity)?
            .vjp(&[&tokens], &[&seed])
            .is_err()
    );
    let state = ForwardGraph::build_multi(2, |_, x| Ok(vec![x[0]]))?.unrolled(1, 1, None)?;
    let frame = seed.reshape(&[1, 1])?;
    assert!(
        gpu.accelerate_graph(&state)?
            .forward_multi(&[&frame, &tokens])
            .is_err()
    );
    Ok(())
}
fn close(g: &GpuTensor, y: &[f64]) -> Result<()> {
    let a = g.to_cpu()?.data();
    assert_eq!(a.len(), y.len());
    for (u, v) in a.iter().zip(y) {
        assert!((u - v).abs() < 2e-5 * (1. + v.abs()), "{a:?} vs {y:?}");
    }
    Ok(())
}
#[test]
#[ignore = "requires Vulkan"]
fn repeated_outputs_and_external_seeds() -> Result<()> {
    let gpu = Gpu::new()?;
    let w = Linear::new(1, 1, false, &mut Rng::new(3))?;
    w.to_dtype(DType::F32)?;
    w.weight.assign(&[2.])?;
    let g = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply(x[0], &w)?;
        let b = g.mul(a, x[1])?;
        let c = g.apply(b, &w)?;
        Ok(vec![b, c, a, b, x[1]])
    })?;
    let mut model = gpu.accelerate_graph(&g)?;
    let x = gpu.upload(&t(&[3.], &[1, 1])?)?;
    let z = gpu.upload(&t(&[4.], &[1, 1])?)?;
    let one = gpu.upload(&t(&[1.], &[1, 1])?)?;
    let inputs = [&x, &z];
    assert!(model.forward(&x).is_err());
    assert!(model.forward_multi(&[&x]).is_err());
    let start = gpu.transfer_stats();
    let result = model.vjp(&inputs, &[&one; 5])?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(stats.downloaded_bytes, 0);
    assert_eq!(stats.submissions, 1);
    for (y, v) in result.outputs.iter().zip([24., 48., 6., 24., 4.]) {
        close(y, &[v])?;
    }
    close(result.inputs[0].as_ref().unwrap(), &[34.])?;
    close(result.inputs[1].as_ref().unwrap(), &[25.])?;
    assert_eq!(model.parameter_ids(), vec![w.weight.id()]);
    close(result.parameters[0].as_ref().unwrap(), &[75.])?;
    assert!(model.step_gradients(&inputs, &[&one], 0.01).is_err());
    let wrong = one.reshape(&[1])?;
    assert!(model.step_gradients(&inputs, &[&wrong; 5], 0.01).is_err());
    model.step_gradients(&inputs, &[&one; 5], 0.01)?;
    model.sync_to_cpu()?;
    assert!((w.weight.data()[0] - 1.25).abs() < 1e-5);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn custom_objective_updates_mlp_and_adam() -> Result<()> {
    let gpu = Gpu::new()?;
    let w = Linear::new(1, 1, false, &mut Rng::new(4))?;
    w.to_dtype(DType::F32)?;
    w.weight.assign(&[2.])?;
    let mut model = gpu.accelerate(&w)?;
    let x = gpu.upload(&t(&[2., 3.], &[1, 2, 1])?)?;
    let objective = |y: &[GpuTensor]| Ok((y[0].square()?.mean()?, vec![y[0].clone()]));
    close(&model.step_with_loss(&[&x], 0.01, objective)?, &[26.])?;
    close(&model.forward(&x)?, &[3.48, 5.22])?;
    let mut adam = model.adam(AdamConfig {
        learning_rate: 0.01,
        ..Default::default()
    })?;
    assert!(
        adam.step_with_loss(&[&x], |y| Ok((y[0].clone(), vec![y[0].clone()])))
            .is_err()
    );
    assert_eq!(adam.steps(), 0);
    adam.step_with_loss(&[&x], objective)?;
    assert_eq!(adam.steps(), 1);
    close(&adam.model().forward(&x)?, &[3.46, 5.19])?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn unrolled_shared_weights_match_cpu_and_truncation() -> Result<()> {
    let gpu = Gpu::new()?;
    for trunc in [None, Some(2)] {
        let w = Linear::new(1, 1, false, &mut Rng::new(8))?;
        w.to_dtype(DType::F32)?;
        w.weight.assign(&[0.5])?;
        let cell = ForwardGraph::build_multi(2, |g, v| {
            let s = g.add(v[0], v[1])?;
            let h = g.apply(s, &w)?;
            Ok(vec![h, h])
        })?;
        let seq = cell.unrolled(3, 1, trunc)?;
        let x = t(&[1., 2., 3.], &[3, 1, 1])?;
        let h = t(&[4.], &[1, 1])?;
        x.set_requires_grad(true)?;
        h.set_requires_grad(true)?;
        let (ys, end) = cell.unroll(&[&x], &[&h], trunc)?;
        ys[0].sum()?.add(&end[0].sum()?)?.backward()?;
        let model = gpu.accelerate_graph(&seq)?;
        let gx = gpu.upload(&x)?;
        let gh = gpu.upload(&h)?;
        let seeds = gpu.upload(&t(&[1.; 3], &[3, 1, 1])?)?;
        let one = gpu.upload(&t(&[1.], &[1, 1])?)?;
        assert!(model.forward_multi(&[&gx.narrow(0, 0, 2)?, &gh]).is_err());
        let g = model.vjp(&[&gx, &gh], &[&seeds, &one])?;
        close(&g.outputs[0], &ys[0].data())?;
        close(&g.outputs[1], &end[0].data())?;
        close(g.inputs[0].as_ref().unwrap(), &x.grad().unwrap())?;
        close(g.inputs[1].as_ref().unwrap(), &h.grad().unwrap())?;
        close(g.parameters[0].as_ref().unwrap(), &w.weight.grad().unwrap())?;
    }
    Ok(())
}
