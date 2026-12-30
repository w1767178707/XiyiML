use xiyiml::{
    DType, Result, Tensor,
    nn::{self, ForwardGraph, Linear, Module, RegressionLoss, Sequential},
    optim::AdamConfig,
    random::Rng,
    snn::{HhCable, HhConfig, SpikingLayer},
};
use xiyiml_gpu::{Device, Gpu};

fn input(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::new(
        (0..shape.iter().product())
            .map(|i| ((i + seed) as f64).cos() * 0.8 + 0.1234567890123)
            .collect(),
        shape.to_vec(),
    )
}
#[track_caller]
fn close(a: &Tensor, b: &Tensor, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.dtype(), DType::F64);
    assert_eq!(b.dtype(), DType::F64);
    for (i, (x, y)) in a.data().into_iter().zip(b.data()).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1. + x.abs()),
            "index {i} {x} != {y}"
        );
    }
}

fn dense(hh: bool) -> Result<Sequential> {
    let mut rng = Rng::new(21);
    let mut net = Sequential::new()
        .add(Linear::new(3, 17, true, &mut rng)?)
        .add(nn::Silu);
    if hh {
        let cell = HhCable::population(17, HhConfig::default(), DType::F64)?;
        net.push(SpikingLayer::rate(cell));
    }
    let readout = Linear::new(17, 4, false, &mut rng)?;
    net.push(readout);
    net.to_dtype(DType::F64)?;
    Ok(net)
}

#[path = "graph64/higher.rs"]
mod higher;
#[test]
#[ignore = "requires Vulkan compute"]
fn double_sequential_and_hh_head_match_cpu_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    for hh in [false, true] {
        let (a, b) = (dense(hh)?, dense(hh)?);
        let x = if hh {
            input(&[5, 4, 3], 1)?
        } else {
            input(&[19, 3], 3)?
        };
        let target = input(&[x.shape()[0], 4], 7)?;
        let mut cpu = Device::Cpu.bind(&a)?;
        let mut dev = Device::Gpu(&gpu).bind(&b)?;
        assert!(dev.is_gpu_f64() && dev.hh_f64().is_none());
        close(&cpu.predict(&x)?, &dev.predict(&x)?, 2e-11);
        let dy = input(&target.shape(), 23)?;
        let cg = cpu.vjp(&[&x], &[&dy])?;
        let before = gpu.transfer_stats();
        let dg = dev.vjp(&[&x], &[&dy])?;
        assert_eq!(gpu.transfer_stats().waits - before.waits, 1);
        close(
            cg.inputs[0].as_ref().unwrap(),
            dg.inputs[0].as_ref().unwrap(),
            1e-9,
        );
        for (k, v) in a.parameters().iter().zip(b.parameters()) {
            close(
                cg.parameters[&k.id()].as_ref().unwrap(),
                dg.parameters[&v.id()].as_ref().unwrap(),
                2e-9,
            );
        }
        let labels: Vec<_> = (0..x.shape()[0]).map(|i| i % 4).collect();
        let cb = cpu.prepare_classes(&x, &labels)?;
        let gb = dev.prepare_classes(&x, &labels)?;
        let ca = cpu.prepare_mse(&x, &target)?;
        let ga = dev.prepare_mse(&x, &target)?;
        let config = AdamConfig {
            amsgrad: true,
            decoupled_weight_decay: true,
            weight_decay: 1e-4,
            ..Default::default()
        };
        {
            let mut c = cpu.adam(config.clone())?;
            let mut d = dev.adam(config)?;
            for (ct, gt) in [(&ca, &ga), (&cb, &gb)] {
                let a = c.train_prepared(ct, 2)?;
                let before = gpu.transfer_stats();
                let b = d.train_prepared(gt, 2)?;
                let after = gpu.transfer_stats();
                assert_eq!(after.waits - before.waits, 2);
                assert_eq!(after.downloaded_bytes - before.downloaded_bytes, 24);
                for (l, r) in a.into_iter().zip(b) {
                    assert!((l - r).abs() < 1e-7 * (1. + l.abs()), "{l} vs {r}");
                }
            }
            assert_eq!(d.steps(), 4);
            assert!(d.train_batch(&x, &[usize::MAX]).is_err());
            assert_eq!(d.steps(), 4);
        }
        dev.sync_to_cpu()?;
        for (p, q) in a.parameters().iter().zip(b.parameters()) {
            close(p, &q, 1e-7);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn shared_f64_ports_broadcast_and_scalar_objective() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let layer = Linear::new(3, 3, true, &mut Rng::new(1))?;
    layer.to_dtype(DType::F64)?;
    layer.bias.as_ref().unwrap().set_requires_grad(false)?;
    let graph = ForwardGraph::build_multi(2, |g, x| {
        let y = g.apply(x[0], &layer)?;
        let a = g.sigmoid(y)?;
        let b = g.add(a, x[1])?;
        let c = g.tanh(b)?;
        let d = g.apply(c, &layer)?;
        let e = g.mul(d, c)?;
        let t = g.transpose(e, 0, 1)?;
        let z = g.matmul(e, t)?;
        let h = g.mean_dim(z, -1, false)?;
        Ok(vec![h, e, h])
    })?;
    let x = input(&[21, 3], 7)?;
    let b = input(&[3], 3)?;
    let s = input(&[21], 4)?;
    let input = [&x, &b];
    let seeds = [&s, &x, &s];
    let cpu = Device::Cpu.bind_graph(&graph)?;
    let dev = Device::Gpu(&gpu).bind_graph(&graph)?;
    let c = cpu.vjp(&input, &seeds)?;
    let d = dev.vjp(&input, &seeds)?;
    for (x, y) in c.outputs.iter().zip(&d.outputs) {
        close(x, y, 1e-11);
    }
    for (x, y) in c.inputs.iter().zip(&d.inputs) {
        close(x.as_ref().unwrap(), y.as_ref().unwrap(), 1e-10);
    }
    let w = layer.weight.id();
    close(
        c.parameters[&w].as_ref().unwrap(),
        d.parameters[&w].as_ref().unwrap(),
        1e-10,
    );
    assert!(d.parameters[&layer.bias.as_ref().unwrap().id()].is_none());
    let objective = ForwardGraph::build_multi(2, |g, x| {
        let z = g.apply(x[0], &layer)?;
        Ok(vec![g.regression_loss(z, x[1], RegressionLoss::Mse)?])
    })?;
    let mut model = Device::Gpu(&gpu).bind_graph(&objective)?;
    let expected = objective.forward_multi(&[&x, &x])?[0].item()?;
    let loss = model.step_objective(&[&x, &x], 0.001)?;
    assert!((loss - expected).abs() < 1e-10);
    assert!(model.step_objective(&[&x, &b], 0.001).is_err());
    let next = model.forward_multi(&[&x, &x])?[0].item()?;
    assert!(next < loss);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn parameterless_graph_broadcasts_and_reduces_multiple_axes() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let g = ForwardGraph::build_multi(2, |g, x| {
        let t = g.affine(x[1], 0.2, 1.1)?;
        let f = g.div(x[0], t)?;
        let e = g.square(f)?;
        let y = g.transpose(e, 0, 2)?;
        let v = g.sum_dim(y, 1, true)?;
        Ok(vec![g.mean_dim(v, 0, false)?])
    })?;
    let a = input(&[2, 1, 4], 11)?;
    let b = input(&[1, 3, 1], 12)?;
    let seed = input(&[1, 2], 2)?;
    let dev = Device::Gpu(&gpu).bind_graph_f64(&g)?;
    let cpu = Device::Cpu.bind_graph_f64(&g)?;
    let c = cpu.vjp(&[&a, &b], &[&seed])?;
    let d = dev.vjp(&[&a, &b], &[&seed])?;
    close(&c.outputs[0], &d.outputs[0], 1e-12);
    for (x, y) in c.inputs.iter().zip(&d.inputs) {
        close(x.as_ref().unwrap(), y.as_ref().unwrap(), 1e-11);
    }
    assert!(dev.vjp(&[&a, &input(&[2, 5, 3], 6)?], &[&seed]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_unrolled_reuses_weights_and_checks_each_state() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let layer = Linear::new(6, 3, true, &mut Rng::new(51))?;
    layer.to_dtype(DType::F64)?;
    let step = ForwardGraph::build_multi(2, |g, x| {
        let a = g.concat(x[0], x[1], 1)?;
        let b = g.apply(a, &layer)?;
        let h = g.tanh(b)?;
        let c = g.narrow(h, 1, 0, 2)?;
        let y = g.select(c, -1, -1)?;
        Ok(vec![y, h])
    })?;
    let x = input(&[5, 4, 3], 2)?;
    let h = input(&[4, 3], 1)?;
    let dy = input(&[5, 4], 3)?;
    let dh = input(&[4, 3], 4)?;
    for trunc in [None, Some(2)] {
        let seq = step.unrolled(5, 1, trunc)?;
        let cpu = Device::Cpu.bind_graph(&seq)?;
        let dev = Device::Gpu(&gpu).bind_graph(&seq)?;
        let a = cpu.vjp(&[&x, &h], &[&dy, &dh])?;
        let b = dev.vjp(&[&x, &h], &[&dy, &dh])?;
        for (u, v) in a.outputs.iter().zip(&b.outputs) {
            close(u, v, 2e-11);
        }
        for (u, v) in a.inputs.iter().zip(&b.inputs) {
            close(u.as_ref().unwrap(), v.as_ref().unwrap(), 2e-10);
        }
        for (k, u) in a.parameters {
            close(
                u.as_ref().unwrap(),
                b.parameters[&k].as_ref().unwrap(),
                2e-10,
            );
        }
        assert!(dev.forward_multi(&[&input(&[6, 4, 3], 2)?, &h]).is_err());
    }
    Ok(())
}

fn check_draws<M: Module + 'static>(gpu: &Gpu, layer: M) -> Result<()> {
    let x = input(&[3, 5, 41], 1)?;
    let dy = input(&x.shape(), 7)?;
    let graph = ForwardGraph::build_multi(1, |g, x| {
        let a = g.apply(x[0], &layer)?;
        let b = g.apply(a, &layer)?;
        Ok(vec![b])
    })?;
    let cpu = Device::Cpu.bind_graph_f64(&graph)?;
    let dev = Device::Gpu(gpu).bind_graph_f64(&graph)?;
    for _ in 0..2 {
        let a = cpu.vjp(&[&x], &[&dy])?;
        let b = dev.vjp(&[&x], &[&dy])?;
        close(&a.outputs[0], &b.outputs[0], 2e-13);
        close(
            a.inputs[0].as_ref().unwrap(),
            b.inputs[0].as_ref().unwrap(),
            2e-13,
        );
    }
    let rng = layer.rng_states();
    dev.sync_to_cpu()?;
    assert_eq!(rng, layer.rng_states());
    Ok(())
}
#[test]
#[ignore = "requires Vulkan compute with shader_float64"]
fn replayable_random_layers_draw_once_per_request_across_all_inference_routes() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let layer = Sequential::new()
        .add(nn::Dropout::new(0.25, 411)?)
        .add(nn::ChannelDropout::new(0.125, 312)?)
        .add(nn::RRelu::new(0.1, 0.31, 78)?);
    let cpu = Device::Cpu.bind_f64(&layer)?;
    let dev = Device::Gpu(&gpu).bind_f64(&layer)?;
    let x = input(&[3, 8, 23], 4)?;
    let y = x.scale(-1.)?;
    let gx = gpu.upload_f64(&x)?;
    // Retain a view while the other output is recycled by the resident cache.
    let old = dev.forward_resident_f64(&[&gx])?.remove(0);
    let expected = cpu.predict(&x)?;
    for _ in 0..4 {
        let out = dev.forward_resident_f64(&[&gx])?.remove(0);
        close(&cpu.predict(&x)?, &out.to_cpu()?, 3e-13);
    }
    close(&expected, &old.to_cpu()?, 3e-13);
    for t in [&x, &y, &x] {
        close(&cpu.predict(t)?, &dev.predict(t)?, 3e-13);
    }
    let mut stream = dev.bind_inference(&x)?;
    assert!(stream.predict_many(&[x.clone(), y.unsqueeze(0)?]).is_err());
    close(&cpu.predict(&x)?, &stream.predict()?, 3e-13);
    for group in [[x.clone(), y.clone()], [y.clone(), x.clone()]] {
        let start = gpu.transfer_stats();
        let output = stream.predict_many(&group)?;
        let delta = gpu.transfer_stats().since(start);
        assert_eq!((delta.submissions, delta.waits), (1, 1));
        close(&cpu.predict_many(&group)?, &output, 3e-13);
        close(&cpu.predict(&group[1])?, &stream.predict()?, 3e-13);
    }
    // A following VJP must sample a fresh mask, and sync must include
    // precisely the draws used in every command stream above.
    let a = cpu.vjp(&[&x], &[&y])?;
    let b = dev.vjp(&[&x], &[&y])?;
    close(&a.outputs[0], &b.outputs[0], 3e-13);
    close(
        a.inputs[0].as_ref().unwrap(),
        b.inputs[0].as_ref().unwrap(),
        3e-13,
    );
    let state = layer.rng_states();
    dev.sync_to_cpu()?;
    assert_eq!(state, layer.rng_states());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_random_layers_replay_derivatives_and_sync_streams() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    check_draws(&gpu, nn::Dropout::new(0.37, 555)?)?;
    check_draws(&gpu, nn::ChannelDropout::new(0.4, 80)?)?;
    check_draws(&gpu, nn::AlphaDropout::new(0.7, 87)?)?;
    check_draws(&gpu, nn::FeatureAlphaDropout::new(0.75, 89)?)?;
    check_draws(&gpu, nn::RRelu::new(0.123456789, 0.34567891, 91)?)?;
    Ok(())
}

fn check_conv<M: Module + 'static>(gpu: &Gpu, l: M, shape: &[usize]) -> Result<()> {
    l.to_dtype(DType::F64)?;
    let cpu = Device::Cpu.bind(&l)?;
    let dev = Device::Gpu(gpu).bind(&l)?;
    let x = input(shape, 1)?;
    let y = cpu.predict(&x)?;
    let dy = input(&y.shape(), 7)?;
    let a = cpu.vjp(&[&x], &[&dy])?;
    let b = dev.vjp(&[&x], &[&dy])?;
    close(&a.outputs[0], &b.outputs[0], 1e-11);
    close(
        a.inputs[0].as_ref().unwrap(),
        b.inputs[0].as_ref().unwrap(),
        1e-10,
    );
    for (k, u) in a.parameters {
        close(
            u.as_ref().unwrap(),
            b.parameters[&k].as_ref().unwrap(),
            1e-10,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_convolutions_and_border_adjoints() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let mut r = Rng::new(71);
    for rank in 1..=3 {
        for tr in [true, false] {
            let mut cfg = nn::ConvNdConfig::new(4, 6, vec![2; rank]);
            cfg.groups = 2;
            cfg.padding[0] = 1;
            cfg.stride[0] = 2;
            cfg.dilation[rank - 1] = 2;
            cfg.bias = rank != 1;
            cfg.transposed = tr;
            cfg.output_padding[0] = usize::from(tr);
            check_conv(
                &gpu,
                nn::ConvNd::new(cfg, &mut r)?,
                &[2, 4, 4, 6, 4][..rank + 2],
            )?;
        }
    }
    use nn::ConvPaddingMode::*;
    for mode in [Reflect, Replicate, Circular, Zeros] {
        let l = nn::ConfiguredConv::new(
            2,
            4,
            [3, 2],
            nn::ConfiguredConvOptions {
                padding_mode: mode,
                padding: nn::ConvPadding::Explicit([[1, 0], [0, 2]]),
                ..Default::default()
            },
            true,
            &mut r,
        )?;
        check_conv(&gpu, l, &[2, 5, 6])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn double_adam_with_dropout_rejects_update_without_consuming_draws() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let make = || -> Result<Sequential> {
        let mut r = Rng::new(128);
        let net = Sequential::new()
            .add(nn::ConvNd::new(nn::ConvNdConfig::new(3, 4, [3]), &mut r)?)
            .add(nn::Dropout::new(0.25, 78)?)
            .add(nn::RRelu::new(0.11, 0.37, 81)?)
            .add(Linear::new(6, 2, true, &mut r)?);
        net.to_dtype(DType::F64)?;
        Ok(net)
    };
    let (a, b) = (make()?, make()?);
    let mut cpu = Device::Cpu.bind(&a)?;
    let mut dev = Device::Gpu(&gpu).bind(&b)?;
    let x = input(&[4, 3, 8], 1)?;
    let t = input(&[4, 4, 2], 9)?;
    let bad = Tensor::full(&[4, 4, 2], f64::NAN, DType::F64)?;
    let batch = dev.prepare_mse(&x, &t)?;
    {
        let mut c = cpu.adam(AdamConfig::default())?;
        let mut d = dev.adam(AdamConfig::default())?;
        assert!(d.train_mse_batch(&x, &bad).is_err());
        assert_eq!(d.steps(), 0);
        for _ in 0..3 {
            let loss = c.train_mse_batch(&x, &t)?;
            let before = gpu.transfer_stats();
            let value = d.train_prepared(&batch, 1)?[0];
            let delta = gpu.transfer_stats().since(before);
            assert_eq!(
                (delta.waits, delta.downloaded_bytes, delta.uploaded_bytes),
                (1, 12, 0)
            );
            assert!((loss - value).abs() < 1e-9, "{loss} vs {value}");
        }
    }
    dev.sync_to_cpu()?;
    assert_eq!(a.rng_states(), b.rng_states());
    for (u, v) in a.parameters().iter().zip(b.parameters()) {
        close(u, &v, 2e-9);
    }
    let d = nn::Dropout::new(0., 123)?;
    close(&x, &Device::Gpu(&gpu).bind_f64(&d)?.predict(&x)?, 0.);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn masked_scan_preserves_old_state_and_accumulates_branch_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let step = ForwardGraph::build_multi(3, |g, v| {
        let h = g.add(v[0], v[2])?;
        let next = g.where_positive(v[1], h, v[2])?;
        Ok(vec![next, next])
    })?;
    let scan = step.unrolled(7, 1, None)?;
    let x = input(&[7, 3, 4], 1)?;
    let mask = input(&[7, 3, 1], 3)?;
    let h = input(&[3, 4], 5)?;
    let xs = [&x, &mask, &h];
    let seeds = [&x, &h];
    let a = Device::Cpu.bind_graph_f64(&scan)?.vjp(&xs, &seeds)?;
    let b = Device::Gpu(&gpu).bind_graph_f64(&scan)?.vjp(&xs, &seeds)?;
    for (u, v) in a.outputs.iter().zip(&b.outputs) {
        close(u, v, 1e-12);
    }
    assert!(b.inputs[1].is_none());
    for i in [0, 2] {
        close(
            a.inputs[i].as_ref().unwrap(),
            b.inputs[i].as_ref().unwrap(),
            1e-12,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn drop_all_does_not_hide_invalid_values() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.supports_cable_f64() {
        return Ok(());
    }
    let x = Tensor::new(vec![f64::NAN, f64::INFINITY, 1.], [3])?;
    let l = nn::Dropout::new(1., 22)?;
    let y = Device::Gpu(&gpu).bind_f64(&l)?.predict(&x)?.data();
    assert!(y[0].is_nan() && y[1].is_nan() && y[2] == 0.);
    Ok(())
}
