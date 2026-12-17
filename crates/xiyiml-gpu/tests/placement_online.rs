use xiyiml::{
    DType, Result, Tensor, checkpoint, loss,
    nn::{ForwardGraph, Linear, Module},
    optim::Sgd,
    random::Rng,
    snn::online::{Fptt, Pass},
};
use xiyiml_gpu::{Accelerate, Device, Gpu, GpuFptt, Target};
fn linear() -> Result<Linear> {
    let l = Linear::new(2, 2, true, &mut Rng::new(29))?;
    l.to_dtype(DType::F32)?;
    Ok(l)
}
fn check(a: &Tensor, b: &[f64]) {
    assert_eq!(a.numel(), b.len());
    for (x, y) in a.data().iter().zip(b) {
        assert!((x - y).abs() < 2e-5 * (1. + y.abs()), "{x} vs {y}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn prepared_batches_and_request_streams() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = linear()?;
    let b = linear()?;
    let mut ga = ForwardGraph::new();
    let mut gb = ForwardGraph::new();
    for (g, l) in [(&mut ga, &a), (&mut gb, &b)] {
        let h = g.apply(g.input(), l)?;
        g.apply(h, l)?;
    }
    let mut c = Device::Cpu.bind_graph(&ga)?;
    let mut d = Device::Gpu(&gpu).bind_graph(&gb)?;
    let x = Tensor::from_f32_values(vec![1., 0., 0., 1., 0.2, 0.4], vec![3, 2])?;
    let y = Tensor::from_f32_values(vec![0., 1., 1., 0., -0.6, 0.7], vec![3, 2])?;
    let labels = [0, 1, 1];
    let cx = c.prepare_classes(&x, &labels)?;
    let dx = d.prepare_classes(&x, &labels)?;
    let cy = c.prepare_mse(&x, &y)?;
    let dy = d.prepare_mse(&x, &y)?;
    assert!(c.train_prepared(&dx, 0.1, 1).is_err());
    assert!(d.train_prepared(&cx, 0.1, 1).is_err());
    assert!(d.train_prepared(&dx, 0.1, 0).is_err());
    for (ca, da, n) in [(&cx, &dx, 5), (&cy, &dy, 4), (&cx, &dx, 17)] {
        let reference = c.train_prepared(ca, 0.04, n)?;
        let start = gpu.transfer_stats();
        let losses = d.train_prepared(da, 0.04, n)?;
        let stats = gpu.transfer_stats().since(start);
        assert_eq!(stats.downloaded_bytes, 4 * n as u64);
        assert_eq!(stats.submissions, n.div_ceil(16) as u64);
        assert_eq!(stats.uploaded_bytes, 0);
        assert_eq!(losses.len(), n);
        for (l, r) in reference.iter().zip(losses) {
            assert!((l - r).abs() < 2e-5);
        }
    }
    assert!((c.train_mse_batch(&y, &x, 0.01)? - d.train_mse_batch(&y, &x, 0.01)?).abs() < 2e-5);
    let mut cpu = c.bind_inference(&x)?;
    let mut dev = d.bind_inference(&x)?;
    let requests = [x.clone(), y.clone(), x.clone(), x.clone(), y.clone()];
    let expected = cpu.predict_many(&requests)?;
    let start = gpu.transfer_stats();
    let result = dev.predict_many(&requests)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.submissions
        ),
        (120, 120, 1)
    );
    assert_eq!(result.shape(), [5, 3, 2]);
    check(&result, &expected.data());
    assert_eq!(dev.predict_classes()?, c.predict_classes(&y)?);
    assert!(dev.predict_many(&[]).is_err());
    assert!(dev.write_input(&x.unsqueeze(0)?).is_err());
    dev.write_input(&x)?;
    check(&dev.predict()?, &c.predict(&x)?.data());
    drop(dev);
    let model = d.accelerated().unwrap();
    let stack = gpu.upload(&Tensor::stack(&requests, 0)?)?;
    let mut plan = model.bind_host(&x)?;
    let start = gpu.transfer_stats();
    let out = plan.forward_batches(&stack)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.submissions
        ),
        (0, 0, 1)
    );
    check(&plan.snapshot()?.to_cpu()?, &c.predict(&y)?.data());
    plan.write_input(&x)?;
    plan.replay()?;
    check(&out.to_cpu()?, &expected.data());
    let input = gpu.upload(&x)?;
    assert!(plan.forward_batches(&input).is_err());
    assert!(
        model
            .bind_inference(&input)?
            .forward_batches(&stack)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn same_runner() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = linear()?;
    let b = linear()?;
    let mut c = a.on(Device::Cpu)?;
    let mut d = b.on(Device::Gpu(&gpu))?;
    assert!(c.accelerated().is_none() && d.accelerated().is_some());
    let x = Tensor::from_f32_values(vec![1., 0., 0., 1., 0.2, 0.4], vec![3, 2])?;
    for lr in [0.1, 0.05, 0.12] {
        let y = [1, 0, 0];
        assert!((c.train_batch(&x, &y, lr)? - d.train_batch(&x, &y, lr)?).abs() < 1e-5);
        check(&c.predict(&x)?, &d.predict(&x)?.data());
    }
    assert_eq!(c.predict_classes(&x)?, d.predict_classes(&x)?);
    for runner in [&c, &d] {
        let path =
            std::env::temp_dir().join(format!("xiyiml-runner-{}.safetensors", std::process::id()));
        runner.save_weights(&path)?;
        let copy = linear()?;
        checkpoint::load_model(&path, &copy)?;
        std::fs::remove_file(path).unwrap();
        check(&copy.forward(&x)?, &c.predict(&x)?.data());
    }
    let mut graph = ForwardGraph::new();
    graph.apply(graph.input(), &a)?;
    check(
        &Device::Cpu.bind_graph(&graph)?.predict(&x)?,
        &Device::Gpu(&gpu).bind_graph(&graph)?.predict(&x)?.data(),
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn graph_fptt_matches_cpu_with_shared_weights() -> Result<()> {
    let gpu = Gpu::new()?;
    let l = linear()?;
    let mut graph = ForwardGraph::new();
    let h = graph.apply(graph.input(), &l)?;
    graph.apply(h, &l)?;
    let mut model = gpu.accelerate_graph(&graph)?;
    let mut sgd = Sgd::new(graph.parameters(), 0.05)?;
    let mut cpu = Fptt::new(&sgd, 0.4)?;
    let x = Tensor::from_f32_values(
        (0..12).map(|i| i as f32 * 0.13 - 0.6).collect(),
        vec![3, 2, 2],
    )?;
    let y = x.scale(0.5)?;
    let pairs = (0..3)
        .map(|i| Ok((gpu.upload(&x.select(0, i)?)?, gpu.upload(&y.select(0, i)?)?)))
        .collect::<Result<Vec<_>>>()?;
    let batches = pairs
        .iter()
        .map(|(a, b)| (a, Target::Mse(b)))
        .collect::<Vec<_>>();
    {
        let mut online = model.fptt(0.4, 0.05)?;
        for _ in 0..2 {
            let expected = cpu.train(&mut sgd, &x, &y, &mut None, |u, v, _, _| {
                Ok((loss::mse(&graph.forward(u)?, v)?, ()))
            })?;
            let before = gpu.transfer_stats();
            let actual = online.train(&batches)?;
            assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 4);
            check(&actual.to_cpu()?, &expected);
            for (g, c) in online.running_average().iter().zip(cpu.running_average()) {
                check(&g.to_cpu()?, &c.data());
            }
        }
    }
    let u = x.select(0, 0)?;
    check(&model.predict(&u)?, &graph.forward(&u)?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fptt_probe_state_and_rollback() -> Result<()> {
    let gpu = Gpu::new()?;
    let p = gpu.upload(&Tensor::from_f32_values(vec![2.], vec![1])?)?;
    let mut opt = GpuFptt::new(std::slice::from_ref(&p), 0.5, 0.1)?;
    assert!(GpuFptt::new(&[p.clone(), p.clone()], 0.5, 0.1).is_err());
    let g = p.scale(0.5)?;
    let mut state = Some(7);
    let mut calls = vec![];
    opt.train(3, &mut state, |t, carry, pass| {
        calls.push((t, pass));
        let v = *carry.unwrap();
        assert_eq!(v, 7 + t + usize::from(pass == Pass::Probe));
        Ok((g.clone(), v + 1, vec![Some(g.clone())]))
    })?;
    assert_eq!(
        calls,
        [
            (0, Pass::Train),
            (0, Pass::Probe),
            (1, Pass::Train),
            (1, Pass::Probe),
            (2, Pass::Train)
        ]
    );
    assert_eq!(state, Some(10));
    let old = p.to_cpu()?.data();
    let avg = opt.running_average()[0].to_cpu()?.data();
    let bad = gpu
        .upload(&Tensor::from_f32_values(vec![f32::MAX], vec![1])?)?
        .scale(2.)?;
    assert!(
        opt.train(2, &mut state, |t, _, _| Ok((
            g.clone(),
            0,
            vec![Some(if t == 0 { g.clone() } else { bad.clone() })]
        )))
        .is_err()
    );
    assert_eq!(state, Some(10));
    assert_eq!(p.to_cpu()?.data(), old);
    assert_eq!(opt.running_average()[0].to_cpu()?.data(), avg);
    assert!(
        opt.train(1, &mut state, |_, _, _| Ok((g.clone(), 0, vec![None])))
            .is_err()
    );
    assert!(
        opt.train(1, &mut state, |_, _, _| {
            g.to_cpu()?;
            Ok((g.clone(), 0, vec![Some(g.clone())]))
        })
        .is_err()
    );
    Ok(())
}
