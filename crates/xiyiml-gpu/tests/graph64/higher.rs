#[path = "sequence.rs"]
mod sequence;
use super::*;
use xiyiml_gpu::{ModelDirection, ModelGradients};

fn compare(a: &ModelGradients, b: &ModelGradients, eps: f64) {
    for (x, y) in a.outputs.iter().zip(&b.outputs) {
        close(x, y, eps);
    }
    for (x, y) in a
        .inputs
        .iter()
        .zip(&b.inputs)
        .chain(a.parameters.iter().map(|(k, v)| (v, &b.parameters[k])))
    {
        match (x, y) {
            (Some(l), Some(r)) => close(l, r, eps),
            (None, None) => (),
            _ => panic!("connectivity mismatch"),
        }
    }
}

fn verify(gpu: &Gpu, g: &ForwardGraph<'_>, x: &[&Tensor], target: &Tensor, eps: f64) -> Result<()> {
    let cpu = Device::Cpu.bind_graph_f64(g)?;
    let dev = Device::Gpu(gpu).bind_graph_f64(g)?;
    let dx = x
        .iter()
        .enumerate()
        .map(|(i, v)| input(&v.shape(), 8 + i))
        .collect::<Result<Vec<_>>>()?;
    let params = g.parameters();
    let ids = dev.parameter_ids();
    assert_eq!(cpu.parameter_ids(), ids);
    let weights = ids
        .iter()
        .map(|id| params.iter().find(|v| v.id() == *id).unwrap())
        .collect::<Vec<_>>();
    let dw = weights
        .iter()
        .enumerate()
        .map(|(i, w)| input(&w.shape(), 6 + i))
        .collect::<Result<Vec<_>>>()?;
    let d = ModelDirection {
        inputs: &dx.iter().map(Some).collect::<Vec<_>>(),
        parameters: &dw
            .iter()
            .zip(weights)
            .map(|(t, w)| w.requires_grad().then_some(t))
            .collect::<Vec<_>>(),
    };
    let input_only = ModelDirection {
        inputs: d.inputs,
        parameters: &[],
    };
    compare(
        &cpu.mse_hessian_vector_product(x, &input_only, target)?,
        &dev.mse_hessian_vector_product(x, &input_only, target)?,
        eps,
    );
    let j = dev.jvp(x, &d)?;
    let a = cpu.jvp(x, &d)?;
    for (u, v) in a.iter().zip(&j) {
        close(u, v, eps);
    }
    let h = cpu.mse_hessian_vector_product(x, &d, target)?;
    let before = gpu.transfer_stats();
    let k = dev.mse_hessian_vector_product(x, &d, target)?;
    assert_eq!(gpu.transfer_stats().since(before).waits, 1);
    compare(&h, &k, eps);
    compare(
        &cpu.hessian_vector_product(x, &d, &[target])?,
        &dev.hessian_vector_product(x, &d, &[target])?,
        eps,
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn joint_dense_broadcast_division_and_reuse() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let l = Linear::new(3, 3, true, &mut Rng::new(31))?;
    l.to_dtype(DType::F64)?;
    l.bias.as_ref().unwrap().set_requires_grad(false)?;
    let g = ForwardGraph::build_multi(2, |g, x| {
        let z = g.apply(x[0], &l)?;
        let a = g.tanh(z)?;
        let b = g.apply(a, &l)?;
        let c = g.sigmoid(b)?;
        let e = g.mul(c, a)?;
        let f = g.div(e, x[1])?;
        let t = g.transpose(f, 0, 1)?;
        let prod = g.matmul(f, t)?;
        Ok(vec![g.mean_dim(prod, -1, false)?])
    })?;
    let x = input(&[4, 3], 1)?;
    let y = Tensor::new(vec![0.4, 1.2, -0.9], [3])?;
    verify(&gpu, &g, &[&x, &y], &input(&[4], 9)?, 1e-9)
}
#[test]
#[ignore = "requires Vulkan compute"]
fn double_hh_and_conv_curvature() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut rng = Rng::new(123);
    let hh = SpikingLayer::rate(
        HhCable::population(2, HhConfig::default(), DType::F64)?.with_higher_order(true),
    );
    let g = ForwardGraph::build(|g, x| g.apply(x, &hh))?;
    verify(
        &gpu,
        &g,
        &[&input(&[2, 3, 2], 3)?],
        &input(&[2, 2], 9)?,
        1e-7,
    )?;
    for transpose in [false, true] {
        let mut cfg = nn::ConvNdConfig::new(4, 6, [2, 2]);
        cfg.groups = 2;
        cfg.transposed = transpose;
        let conv = nn::ConvNd::new(cfg, &mut rng)?;
        conv.to_dtype(DType::F64)?;
        let g = ForwardGraph::build(|g, x| {
            let y = g.apply(x, &conv)?;
            g.apply(y, &nn::Silu)
        })?;
        let x = input(&[2, 4, 4, 3], 1)?;
        verify(&gpu, &g, &[&x], &input(&g.forward(&x)?.shape(), 4)?, 1e-9)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_higher_replays_dropout_and_rejects_invalid_tangents() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let l = nn::Dropout::new(0.3, 91)?;
    let g = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &l)?;
        g.tanh(y)
    })?;
    let x = input(&[4, 3], 3)?;
    let dev = Device::Gpu(&gpu).bind_graph_f64(&g)?;
    let bad = input(&[4], 1)?;
    let d = ModelDirection {
        inputs: &[Some(&bad)],
        ..Default::default()
    };
    assert!(dev.jvp(&[&x], &d).is_err());
    assert!(
        dev.hessian_vector_product(&[&x], &ModelDirection::default(), &[&bad])
            .is_err()
    );
    verify(&gpu, &g, &[&x], &x, 1e-9)
}

#[test]
#[ignore = "requires Vulkan compute"]
fn portable_f32_higher_without_parameters() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(&[3, 4], 2)?.to_dtype(DType::F32)?;
    let g = ForwardGraph::build(|g, x| g.tanh(x))?;
    let d = ModelDirection {
        inputs: &[Some(&x)],
        ..Default::default()
    };
    let dev = Device::Gpu(&gpu).bind_graph(&g)?;
    let cpu = Device::Cpu.bind_graph(&g)?;
    let a = dev.jvp(&[&x], &d)?;
    let b = cpu.jvp(&[&x], &d)?;
    let h = dev.mse_hessian_vector_product(&[&x], &d, &x)?;
    let k = cpu.mse_hessian_vector_product(&[&x], &d, &x)?;
    for (l, r) in [
        (&a[0], &b[0]),
        (h.inputs[0].as_ref().unwrap(), k.inputs[0].as_ref().unwrap()),
    ] {
        for (u, v) in l.data().iter().zip(r.data()) {
            assert!((u - v).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn one_step_definition_runs_variable_length_sequences_with_shared_adam() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let l = Linear::new(2, 2, true, &mut Rng::new(116))?;
    l.to_dtype(DType::F64)?;
    let step = ForwardGraph::build_multi(3, |g, v| {
        let p = g.apply(v[0], &l)?;
        let q = g.add(p, v[2])?;
        let z = g.tanh(q)?;
        let next = g.where_positive(v[1], z, v[2])?;
        Ok(vec![next, next])
    })?;
    let mut scan = gpu.bind_sequence_f64(&step, 1, Some(2))?;
    let state = input(&[3, 2], 9)?;
    for len in [1, 4, 7] {
        let seq = input(&[len, 3, 2], 1)?;
        let mask = input(&[len, 3, 1], 7)?;
        let xs = [&seq, &mask, &state];
        let static_graph = step.unrolled(len, 1, Some(2))?;
        let cpu = Device::Cpu.bind_graph(&static_graph)?;
        let seeds = [&seq, &state];
        compare(&cpu.vjp(&xs, &seeds)?, &scan.vjp(&xs, &seeds)?, 1e-9);
        let d = ModelDirection {
            inputs: &[Some(&seq), None, Some(&state)],
            ..Default::default()
        };
        compare(
            &cpu.hessian_vector_product(&xs, &d, &seeds)?,
            &scan.hessian_vector_product(&xs, &d, &seeds)?,
            1e-9,
        );
    }
    let short = input(&[2, 3, 1], 4)?;
    let huge_empty = Tensor::new(vec![], [10_000_000, 0])?;
    let bad = [&huge_empty, &short, &state];
    let before = gpu.transfer_stats();
    assert!(scan.forward_multi(&bad).is_err());
    assert!(scan.jvp(&bad, &ModelDirection::default()).is_err());
    assert!(scan.vjp(&bad, &[&short, &state]).is_err());
    assert!(
        scan.hessian_vector_product(&bad, &ModelDirection::default(), &[&short, &state])
            .is_err()
    );
    assert!(scan.forward_multi(&[&state]).is_err());
    assert!(scan.forward_multi(&[&short, &state, &state]).is_err());
    assert_eq!(gpu.transfer_stats().since(before).waits, 0);
    {
        let mut adam = scan.adam(Default::default())?;
        for len in [1, 3, 5, 2] {
            let seq = input(&[len, 3, 2], 1)?;
            let mask = input(&[len, 3, 1], 7)?;
            if len == 3 {
                assert!(
                    adam.step_gradients(&[&seq, &short, &state], &[&seq, &state])
                        .is_err()
                );
                assert_eq!(adam.steps(), 1);
            }
            adam.step_gradients(&[&seq, &mask, &state], &[&seq, &state])?;
        }
        assert_eq!(adam.steps(), 4);
    }
    let seq = input(&[2, 3, 2], 3)?;
    let before = scan.forward_multi(&[&seq, &short, &state])?;
    scan.sync_to_cpu()?;
    let after = step.unroll(&[&seq, &short], &[&state], Some(2))?;
    close(&before[0], &after.0[0], 1e-10);
    close(&before[1], &after.1[0], 1e-10);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_scalar_curvature_matches_central_difference() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let g = ForwardGraph::build(|g, x| {
        let a = g.square(x)?;
        let b = g.affine(a, 0.2, 1.)?;
        let c = g.sqrt(b)?;
        let f = g.exp(c)?;
        g.mean_dim(f, 0, false)
    })?;
    let x = input(&[6], 3)?;
    let t = input(&[6], 1)?;
    let dz = Tensor::full(&[], 1., DType::F64)?;
    let m = Device::Gpu(&gpu).bind_graph_f64(&g)?;
    let d = ModelDirection {
        inputs: &[Some(&t)],
        ..Default::default()
    };
    let h = m.hessian_vector_product(&[&x], &d, &[&dz])?;
    let grad = |eps| -> Result<Tensor> {
        let a = x.add(&t.scale(eps)?)?;
        Ok(m.vjp(&[&a], &[&dz])?.inputs[0].clone().unwrap())
    };
    let expected = grad(1e-5)?.sub(&grad(-1e-5)?)?.scale(0.5e5)?;
    close(h.inputs[0].as_ref().unwrap(), &expected, 2e-9);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn registered_weighted_graph_runs_in_double_with_curvature() -> Result<()> {
    use xiyiml_gpu::GpuRegistry;
    #[derive(Debug)]
    struct Gain(Tensor);
    impl Module for Gain {
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            x.mul(&self.0)
        }
        fn parameters(&self) -> Vec<Tensor> {
            vec![self.0.clone()]
        }
    }
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let gain = Gain(input(&[3], 1)?);
    gain.0.set_requires_grad(true)?;
    let mut registry = GpuRegistry::default();
    registry.register_graph::<Gain>(|_, g, x, p| g.mul(x, p[0]))?;
    let g = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &gain)?;
        g.apply(y, &gain)
    })?;
    let x = input(&[2, 3], 2)?;
    let y = input(&[2, 3], 3)?;
    let dw = input(&[3], 4)?;
    let d = ModelDirection {
        inputs: &[Some(&y)],
        parameters: &[Some(&dw)],
    };
    let dev = Device::Gpu(&gpu);
    let module = dev.bind_with(&gain, &registry)?;
    close(&module.predict(&x)?, &gain.forward(&x)?, 1e-13);
    let mut net = dev.bind_graph_with(&g, &registry)?;
    let cpu = Device::Cpu.bind_graph(&g)?;
    assert_eq!(net.parameter_ids(), [gain.0.id()]);
    compare(
        &cpu.mse_hessian_vector_product(&[&x], &d, &y)?,
        &net.mse_hessian_vector_product(&[&x], &d, &y)?,
        1e-12,
    );
    let mut adam = net.adam(AdamConfig::default())?;
    adam.train_mse_batch(&x, &y)?;
    let scan = gpu.bind_sequence_f64_with(&g, 0, None, &registry)?;
    close(&scan.predict(&x)?, &cpu.predict(&x)?, 1e-12);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn shape_constraints_and_frame_transforms_support_curvature() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let g = ForwardGraph::build(|g, x| {
        let t = g.expect_rank(x, 3)?;
        let t = g.expect_dim(t, 1, 3, Some(3))?;
        let u = g.flatten_range(t, 0, 1)?;
        let u = g.restore_frames(u, t)?;
        let v = g.permute(u, &[2, 0, 1])?;
        let v = g.expand(v, &[4, 2, 3])?;
        let v = g.square(v)?;
        let v = g.mean_dim(v, 0, false)?;
        g.reshape_as(v, x)
    })?;
    verify(
        &gpu,
        &g,
        &[&input(&[2, 3, 1], 5)?],
        &input(&[2, 3, 1], 7)?,
        1e-12,
    )?;
    let net = Device::Gpu(&gpu).bind_graph_f64(&g)?;
    assert!(net.predict(&input(&[2, 2, 1], 6)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_rejects_dropped_hidden_and_aliased_weights() -> Result<()> {
    use xiyiml_gpu::GpuRegistry;
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let device = Device::Gpu(&gpu);
    #[derive(Debug)]
    struct Hidden {
        layer: Linear,
        declare: bool,
    }
    impl Module for Hidden {
        fn parameters(&self) -> Vec<Tensor> {
            if self.declare {
                self.layer.parameters()
            } else {
                vec![]
            }
        }
        fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
            ForwardGraph::build(|g, x| {
                if self.declare {
                    Ok(x)
                } else {
                    g.apply(x, &self.layer)
                }
            })
            .map(Some)
        }
    }
    for declare in [false, true] {
        let layer = Linear::new(2, 2, true, &mut Rng::new(7))?;
        layer.to_dtype(DType::F64)?;
        assert!(device.bind_f64(&Hidden { layer, declare }).is_err());
    }
    #[derive(Debug)]
    struct Product(Tensor, Tensor);
    impl Module for Product {
        fn parameters(&self) -> Vec<Tensor> {
            vec![self.0.clone(), self.1.clone()]
        }
        fn forward(&self, x: &Tensor) -> Result<Tensor> {
            x.mul(&self.0)?.mul(&self.1)
        }
    }
    let mut registry = GpuRegistry::default();
    registry.register_graph::<Product>(|_, g, x, p| {
        let y = g.mul(x, p[0])?;
        g.mul(y, p[1])
    })?;
    let p = input(&[2], 16)?;
    p.set_requires_grad(true)?;
    let alias = p.detach();
    alias.set_requires_grad(true)?;
    assert!(
        device
            .bind_with(&Product(p.clone(), alias), &registry)
            .is_err()
    );
    assert!(
        device
            .bind_with(&Product(p.clone(), p.square()?), &registry)
            .is_err()
    );
    let shared = Product(p.clone(), p.clone());
    assert_eq!(
        device.bind_with(&shared, &registry)?.parameter_ids(),
        vec![p.id()]
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn batched_products_broadcast_heads_and_vectors_in_both_reverse_sweeps() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let g = ForwardGraph::build_multi(2, |g, x| Ok(vec![g.matmul(x[0], x[1])?]))?;
    for (a, b) in [
        (&[2, 1, 5, 7][..], &[1, 3, 7, 4][..]),
        (&[3, 17, 4], &[3, 4, 19]),
        (&[7], &[2, 3, 7, 4]),
        (&[2, 3, 4, 7], &[7]),
        (&[7], &[7]),
    ] {
        let (x, y) = (input(a, 1)?, input(b, 4)?);
        let target = input(&x.matmul(&y)?.shape(), 2)?;
        verify(&gpu, &g, &[&x, &y], &target, 1e-10)?;
    }
    let g = ForwardGraph::build_multi(2, |g, x| {
        let h = g.split_heads(x[0], 3)?;
        let z = g.matmul(h, x[1])?;
        Ok(vec![g.merge_heads(z)?])
    })?;
    let x = input(&[2, 4, 15], 3)?;
    let y = input(&[3, 5, 2], 1)?;
    verify(&gpu, &g, &[&x, &y], &input(&[2, 4, 6], 7)?, 1e-10)?;
    let runner = Device::Gpu(&gpu).bind_graph_f64(&g)?;
    assert!(
        runner
            .forward_multi(&[&input(&[2, 4, 14], 8)?, &y])
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn flex64_graph_preserves_sub_f32_signal_and_joint_derivatives() -> Result<()> {
    use xiyiml::snn::flex::FlexSn;
    let gpu = Gpu::new()?;
    assert!(gpu.supports_cable_f64());
    let gain = Tensor::new(vec![1. + 2e-11, 0.75], [2])?;
    gain.set_requires_grad(true)?;
    let base = Tensor::full(&[], 0.25 + 1e-11, DType::F64)?;
    let cell = FlexSn::portable(
        [0.5 + 3e-11],
        [("base", base), ("gain", gain)],
        |x, [v], [b, g]| {
            let u = (x * g + v * b).tanh();
            (u.square() + u.sigmoid(), [u])
        },
    )?;
    let net = ForwardGraph::build(|g, x| {
        let a = g.apply(x, &cell)?;
        let b = g.apply(a, &cell)?;
        g.add(a, b)
    })?;
    let x = input(&[2, 4, 2], 1)?;
    let target = input(&[2, 4, 2], 5)?;
    verify(&gpu, &net, &[&x], &target, 2e-11)?;
    let model = Device::Gpu(&gpu).bind_f64(&cell)?;
    let a = Tensor::new(vec![0.3, 0.3, 0.3 + 2e-10, 0.3], [2, 1, 2])?;
    let y = model
        .forward_resident_f64(&[&gpu.upload_f64(&a)?])?
        .remove(0)
        .to_cpu()?;
    close(&y, &cell.forward(&a)?, 3e-14);
    assert!((y.data()[0] - y.data()[2]).abs() > 1e-11);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn flex64_hard_spike_rate_and_standard_plif() -> Result<()> {
    use xiyiml::nn::StepMode;
    use xiyiml::snn::{Neuron, SpikingLayer, Surrogate, flex::FlexSn};
    let gpu = Gpu::new()?;
    let gain = Tensor::full(&[], 0.75 + 4e-11, DType::F64)?;
    gain.set_requires_grad(true)?;
    let cell = FlexSn::portable([0.125], [("gain", gain)], |x, [v], [w]| {
        let h = v * 0.5 + x * w;
        let y = (h - 0.37).spike(Surrogate::ATan { alpha: 1.4 + 1e-10 });
        (y, [h - y * 0.37])
    })?;
    let mut layer = SpikingLayer::rate(cell);
    layer.set_step_mode(StepMode::TimeLast);
    let x = input(&[2, 3, 5], 4)?;
    let target = input(&[2, 3], 9)?;
    verify(
        &gpu,
        &ForwardGraph::build(|g, x| g.apply(x, &layer))?,
        &[&x],
        &target,
        2e-11,
    )?;
    let mut plif = SpikingLayer::rate(Neuron::parametric_lif(
        2.35,
        false,
        Default::default(),
        DType::F64,
    )?);
    plif.set_step_mode(StepMode::TimeLast);
    verify(
        &gpu,
        &ForwardGraph::build(|g, x| g.apply(x, &plif))?,
        &[&x],
        &target,
        2e-11,
    )
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn flex64_callback_branches_loop_and_linear_projection() -> Result<()> {
    use xiyiml::snn::flex::{FlexSn, flex_if, flex_repeat};
    let gpu = Gpu::new()?;
    let gain = Tensor::new(vec![0.25, 0.5, 0.75 + 1e-10], [3])?;
    gain.set_requires_grad(true)?;
    let cell = FlexSn::callback_core([0.125], [("gain", gain)], |[x, n], [v], [w]| {
        let start = flex_if(&x.gt(v)?, [v.add(x)?], [v.sub(x)?])?;
        let [u] = flex_repeat(start, n, 3, |_, [a]| Ok([a.mul(w)?.add(x)?.tanh()?]))?;
        Ok(([u.clone()], [u]))
    })?;
    let l = Linear::new(3, 2, true, &mut Rng::new(72))?;
    l.to_dtype(DType::F64)?;
    let net = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &cell)?;
        g.apply(y, &l)
    })?;
    let x = Tensor::new(
        (0..24)
            .flat_map(|i| [(i as f64 * 0.2).sin(), (i % 4) as f64])
            .collect(),
        [2, 4, 3, 2],
    )?;
    verify(&gpu, &net, &[&x], &input(&[2, 4, 2], 4)?, 4e-11)
}

#[test]
#[ignore = "requires Vulkan shaderFloat64"]
fn flex64_checkpoint_checks_equation_constants_and_recovers_adam() -> Result<()> {
    use xiyiml::snn::flex::FlexSn;
    let gpu = Gpu::new()?;
    let make = |decay: f64, gain: f64| {
        let w = Tensor::full(&[], gain, DType::F64)?;
        w.set_requires_grad(true)?;
        let d = Tensor::full(&[], decay, DType::F64)?;
        FlexSn::portable([0.0], [("gain", w), ("decay", d)], |x, [v], [w, d]| {
            let h = (x * w + v * d).sin();
            (h.atan(), [h])
        })
    };
    let cell = make(0.5, 0.4)?;
    let x = input(&[2, 4, 3], 4)?;
    let target = input(&x.shape(), 7)?;
    let mut net = Device::Gpu(&gpu).bind_f64(&cell)?;
    close(&net.predict(&x)?, &cell.forward(&x)?, 5e-13);
    let mut opt = net.adam(Default::default())?;
    opt.train_mse_batch(&x, &target)?;
    let path = std::env::temp_dir().join(format!("xiyi-flex64-{}.safetensors", std::process::id()));
    opt.save_checkpoint(&path, &Default::default())?;
    let bad = make(0.5 + 1e-11, 0.1)?;
    let mut wrong = Device::Gpu(&gpu).bind_f64(&bad)?;
    assert!(
        wrong
            .adam(Default::default())?
            .load_checkpoint(&path)
            .is_err()
    );
    let replacement = make(0.5, -0.2)?;
    let mut rebound = Device::Gpu(&gpu).bind_f64(&replacement)?;
    let mut restored = rebound.adam(Default::default())?;
    let _state = restored.load_checkpoint(&path)?;
    std::fs::remove_file(path)?;
    assert_eq!(opt.steps(), restored.steps());
    opt.train_mse_batch(&x, &target)?;
    restored.train_mse_batch(&x, &target)?;
    close(&opt.predict(&x)?, &restored.predict(&x)?, 0.);
    Ok(())
}
