use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, StepMode},
    random::Rng,
    snn::{HhCable, HhConfig, HhMorphology, HhReadout, HhSynapse, SpikingLayer},
};
use xiyiml_gpu::{Gpu, GpuTensor, GraphDirection};

#[path = "graph_higher/extended.rs"]
mod extended;
#[path = "graph_higher/spatial.rs"]
mod spatial;

fn signal(x: &Tensor, offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..x.numel())
            .map(|i| 0.3 * ((5 * i + offset) as f32).sin())
            .collect(),
        x.shape(),
    )
}

#[track_caller]
fn close(got: &GpuTensor, expected: &Tensor, tol: f64) -> Result<()> {
    assert_eq!(got.shape(), expected.shape());
    for (i, (a, b)) in got
        .to_cpu()?
        .data()
        .into_iter()
        .zip(expected.data())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "index {i}: {a} vs {b}"
        );
    }
    Ok(())
}

// A second CPU reverse pass differentiates the directional derivative of the loss.
fn compare(
    gpu: &Gpu,
    graph: &ForwardGraph<'_>,
    inputs: &[Tensor],
    params: &[Tensor],
    mse: bool,
    tol: f64,
) -> Result<()> {
    let model = gpu.accelerate_graph(graph)?;
    assert_eq!(
        model.parameter_ids(),
        params.iter().map(Tensor::id).collect::<Vec<_>>()
    );
    for x in inputs {
        x.set_requires_grad(true)?;
    }
    let parents = [inputs, params].concat();
    let ys = xiyiml::nn::with_sdpa_backend(xiyiml::nn::SdpaBackend::Math, || {
        graph.forward_multi(&inputs.iter().collect::<Vec<_>>())
    })?;
    let seeds = ys
        .iter()
        .enumerate()
        .map(|(i, y)| signal(y, i + 8))
        .collect::<Result<Vec<_>>>()?;
    let loss = if mse {
        assert_eq!(ys.len(), 1);
        ys[0].sub(&seeds[0])?.square()?.mean()?
    } else {
        let mut loss = Tensor::full(&[], 0., DType::F32)?;
        for (y, seed) in ys.iter().zip(&seeds) {
            loss = loss.add(&y.mul(seed)?.sum()?)?;
        }
        loss
    };
    let grads = loss.gradients(&parents, None, true)?;
    let mut dot = Tensor::full(&[], 0., DType::F32)?;
    let mut vectors = Vec::new();
    for (i, grad) in grads.iter().enumerate() {
        let v = signal(grad, i + 1)?;
        dot = dot.add(&grad.mul(&v)?.sum()?)?;
        vectors.push(gpu.upload(&v)?);
    }
    let expected = dot.gradients(&parents, None, false)?;
    let v = vectors.iter().map(Some).collect::<Vec<_>>();
    let (dx, dp) = v.split_at(inputs.len());
    let direction = GraphDirection {
        inputs: dx,
        parameters: dp,
    };
    let upload = |t: &Tensor| gpu.upload(t);
    let xs = inputs.iter().map(upload).collect::<Result<Vec<_>>>()?;
    let args = xs.iter().collect::<Vec<_>>();
    let seeds = seeds.iter().map(upload).collect::<Result<Vec<_>>>()?;
    let before = gpu.transfer_stats();
    let actual = if mse {
        model.mse_hessian_vector_product(&args, &direction, &seeds[0])?
    } else {
        model.hessian_vector_product(&args, &direction, &seeds.iter().collect::<Vec<_>>())?
    };
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    assert_eq!(actual.outputs.len(), ys.len());
    assert_eq!(actual.inputs.len(), inputs.len());
    assert_eq!(actual.parameters.len(), params.len());
    for (got, y) in actual.outputs.iter().zip(&ys) {
        close(got, y, tol)?;
    }
    for (got, want) in actual.inputs.iter().chain(&actual.parameters).zip(expected) {
        close(got.as_ref().unwrap(), &want, tol)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn joint_hvp_with_shared_weights_broadcast_and_repeated_outputs() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(3, 3, true, &mut Rng::new(37))?;
    layer.to_dtype(DType::F32)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply(x[0], &layer)?;
        let b = g.relu(a)?;
        let c = g.apply(b, &layer)?;
        let d = g.sigmoid(c)?;
        let den = g.add(x[1], d)?;
        let num = g.sub(a, x[1])?;
        let ratio = g.div(num, den)?;
        let h = g.silu(ratio)?;
        let p = g.mul(h, c)?;
        let q = g.tanh(p)?;
        let k = g.transpose(a, 0, 1)?;
        let scores = g.matmul(q, k)?;
        let probs = g.softmax(scores, 1)?;
        Ok(vec![probs, p, probs])
    })?;
    let x = Tensor::from_f32_values(vec![1., -0.5, 2., -1., 0.5, -2.], vec![2, 3])?;
    let y = Tensor::from_f32_values(vec![0.6, 0.7, 1.2], vec![1, 3])?;
    compare(&gpu, &graph, &[x, y], &layer.parameters(), false, 2e-5)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fused_branches_include_the_cross_term_of_a_product() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = ForwardGraph::build(|g, x| {
        let left = g.gelu_tanh(x)?;
        let left = g.sin(left)?;
        let right = g.square(x)?;
        let product = g.mul(left, right)?;
        g.sigmoid(product)
    })?;
    assert!(
        gpu.accelerate_graph(&graph)?
            .fusion_report()
            .pointwise_eliminated
            > 0
    );
    let x = Tensor::from_f32_values(vec![-1.2, -0.7, 0., 0.1, 0.8, 1.3], vec![2, 3])?;
    compare(&gpu, &graph, &[x], &[], false, 2e-5)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fused_mse_after_layout_and_log_softmax_with_broadcast_target() -> Result<()> {
    let gpu = Gpu::new()?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let a = g.transpose(x[0], 0, 1)?;
        let b = g.narrow(a, 1, 1, 1)?;
        let joined = g.concat(b, a, 1)?;
        let scores = g.log_softmax(joined, 0)?;
        let residual = g.sub(scores, x[1])?;
        let squared = g.square(residual)?;
        let flat = g.reshape(squared, &[-1])?;
        Ok(vec![g.mean_dim(flat, 0, false)?])
    })?;
    assert_eq!(
        gpu.accelerate_graph(&graph)?.fusion_report().mse_candidates,
        1
    );
    let x = Tensor::from_f32_values(vec![0.1, -1.2, -0.3, 0.6, -0.4, 0.7], vec![2, 3])?;
    let target = Tensor::from_f32_values(vec![1., -0.5, 0.2], vec![3])?;
    compare(&gpu, &graph, &[x, target], &[], false, 2e-5)
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn unrolled_state_and_shared_parameters_respect_truncation() -> Result<()> {
    let gpu = Gpu::new()?;
    let recurrent = Linear::new(1, 1, false, &mut Rng::new(7))?;
    recurrent.to_dtype(DType::F32)?;
    recurrent.weight.assign(&[0.7])?;
    let cell = ForwardGraph::build_multi(2, |g, x| {
        let prev = g.apply(x[1], &recurrent)?;
        let sum = g.add(x[0], prev)?;
        let next = g.tanh(sum)?;
        Ok(vec![next, next])
    })?;
    for truncate in [None, Some(2)] {
        let graph = cell.unrolled(3, 1, truncate)?;
        let x = Tensor::from_f32_values(vec![-0.2, 0.3, 0.1], vec![3, 1, 1])?;
        let state = Tensor::full(&[1, 1], 0.6, DType::F32)?;
        compare(
            &gpu,
            &graph,
            &[x, state],
            &recurrent.parameters(),
            false,
            2e-5,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn spike_readout_and_linear_mse_include_mixed_derivatives() -> Result<()> {
    let gpu = Gpu::new()?;
    let config = HhConfig {
        threshold: -64.8,
        ..Default::default()
    };
    let mut tree = HhMorphology::new();
    let soma = tree.soma(19.)?;
    let tip = tree.dendrite(soma, 55., 1.4, 110.)?;
    let coupled = HhCable::new(tree, config, DType::F32)?
        .with_synapses(vec![HhSynapse {
            v_half: -64.,
            tau: 0.3,
            ..HhSynapse::excitatory(tip, soma, 0.6)
        }])?
        .with_trainable_geometry()?;
    let spike = |cell: HhCable| cell.with_readout(HhReadout::Spikes).with_higher_order(true);
    let independent = HhCable::population(2, config, DType::F32)?;
    let sequence = SpikingLayer::sequence(spike(independent));
    let mut rate = SpikingLayer::rate(spike(coupled));
    rate.set_step_mode(StepMode::TimeLast);
    let x = Tensor::from_f32_values(
        vec![2., 12., 4., 2., 10., 6., 1., 11., 5., 1., -3., 2.],
        vec![2, 3, 2],
    )?;
    let readout = Linear::new(2, 1, true, &mut Rng::new(19))?;
    readout.to_dtype(DType::F32)?;
    readout.weight.assign(&[0.75, -0.5])?;
    for (layer, x) in [(sequence, x.clone()), (rate, x.transpose(1, 2)?)] {
        let graph = ForwardGraph::build(|g, x| {
            let s = g.apply(x, &layer)?;
            g.apply(s, &readout)
        })?;
        compare(&gpu, &graph, &[x], &graph.parameters(), true, 2e-6)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn partial_direction_frozen_bias_and_invalid_slots() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = Linear::new(1, 1, true, &mut Rng::new(1))?;
    layer.to_dtype(DType::F32)?;
    layer.weight.assign(&[3.])?;
    let bias = layer.bias.as_ref().unwrap();
    bias.assign(&[1.])?;
    bias.set_requires_grad(false)?;
    let model = gpu.accelerate(&layer)?;
    let scalar = |v| Tensor::full(&[1, 1], v, DType::F32);
    let x = gpu.upload(&scalar(2.)?)?;
    let target = gpu.upload(&scalar(5.)?)?;
    let one = gpu.upload(&scalar(1.)?)?;
    let direction = GraphDirection {
        inputs: &[Some(&one)],
        ..Default::default()
    };
    // L = (wx + b - t)^2, so Hxx = 2w^2 and Hwx = 2(2wx + b - t).
    let hv = model.mse_hessian_vector_product(&[&x], &direction, &target)?;
    close(&hv.outputs[0], &scalar(7.)?, 0.)?;
    close(hv.inputs[0].as_ref().unwrap(), &scalar(18.)?, 0.)?;
    close(hv.parameters[0].as_ref().unwrap(), &scalar(16.)?, 0.)?;
    assert!(hv.parameters[1].is_none());
    let vector = one.reshape(&[1])?;
    let mse = |d: &GraphDirection<'_>| model.mse_hessian_vector_product(&[&x], d, &target);
    let zero = mse(&GraphDirection::default())?;
    close(zero.inputs[0].as_ref().unwrap(), &scalar(0.)?, 0.)?;
    close(zero.parameters[0].as_ref().unwrap(), &scalar(0.)?, 0.)?;
    let invalid =
        |inputs: &[_], parameters: &[_]| mse(&GraphDirection { inputs, parameters }).is_err();
    assert!(invalid(&[], &[None, Some(&vector)])); // frozen bias
    assert!(invalid(&[Some(&vector)], &[])); // input shape
    assert!(invalid(&[], &[Some(&one)])); // missing bias slot
    let hvp = |seeds: &[_]| model.hessian_vector_product(&[&x], &direction, seeds);
    assert!(hvp(&[]).is_err());
    assert!(hvp(&[&vector]).is_err());
    assert!(
        model
            .mse_hessian_vector_product(&[&x], &direction, &vector)
            .is_err()
    );
    Ok(())
}
