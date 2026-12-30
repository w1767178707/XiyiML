use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, StepMode},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Gpu, TransferStats};

fn data(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 17 + seed) % 73) as f32 / 16. - 1.25)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.data().iter().zip(expected.data()) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn custom_graph_stream_updates_without_overwriting_results() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Linear::new(9, 9, true, &mut Rng::new(12))?;
    let mut graph = nn::ForwardGraph::new();
    let x = graph.input();
    let h = graph.apply(x, &layer)?;
    let v = graph.apply(h, &nn::Silu)?;
    graph.add(v, x)?;
    graph.to_dtype(DType::F32)?;
    let fast = gpu.accelerate_graph(&graph)?;
    let a = data(&[5, 9], 0)?;
    let b = data(&[9, 5], 19)?.transpose(0, 1)?;
    let ya = graph.forward(&a)?;
    let yb = graph.forward(&b)?;
    let start = gpu.transfer_stats();
    let mut session = fast.bind_host(&a)?;
    assert_eq!(session.input_shape(), a.shape());
    assert_eq!(session.output_shape(), ya.shape());
    assert!(session.snapshot().is_err());
    session.replay()?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 180,
            submissions: 1,
            ..Default::default()
        }
    );
    let old = session.snapshot()?;
    let start = gpu.transfer_stats();
    session.write_input(&b)?;
    assert!(session.snapshot().is_err());
    close(&session.predict()?, &yb);
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 180,
            downloaded_bytes: 180,
            submissions: 1,
            waits: 1
        }
    );
    session.write_input(&a)?;
    let pending = session.predict_async()?;
    for (batch, expected) in [(&b, &yb), (&a, &ya), (&b, &yb)] {
        session.write_input(batch)?;
        let start = gpu.transfer_stats();
        close(&session.predict()?, expected);
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                downloaded_bytes: 180,
                submissions: 1,
                waits: 1,
                ..Default::default()
            }
        );
    }
    close(&pending.wait()?, &ya);
    let start = gpu.transfer_stats();
    for _ in 0..2 {
        assert_eq!(session.classify()?, yb.argmax(1)?);
    }
    let out = session.into_output()?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            downloaded_bytes: 40,
            submissions: 2,
            waits: 2,
            ..Default::default()
        }
    );
    close(&old.to_cpu()?, &ya);
    close(&out.to_cpu()?, &yb);
    let keep = fast.forward(&gpu.upload(&a)?)?;
    let gb = gpu.upload(&b)?;
    let start = gpu.transfer_stats();
    close(&fast.predict(&b)?, &yb);
    assert_eq!(fast.classify(&gb)?, yb.argmax(1)?);
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 180,
            downloaded_bytes: 200,
            submissions: 2,
            waits: 2,
        }
    );
    close(&keep.to_cpu()?, &ya);
    assert!(fast.predict_many(&[]).is_err());
    assert!(fast.predict_many(&[a.clone(), data(&[2, 9], 9)?]).is_err());
    let start = gpu.transfer_stats();
    let actual = fast.predict_many(&[b.clone(), a.clone(), b.clone()])?;
    close(&actual, &Tensor::stack(&[yb.clone(), ya.clone(), yb], 0)?);
    let cost = gpu.transfer_stats().since(start);
    assert_eq!((cost.submissions, cost.waits), (1, 1));
    close(&fast.predict(&a)?, &ya);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_mlp_and_spike_chain_reuse() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(700);
    let mlp = nn::Sequential::new()
        .add(nn::Linear::new(9, 16, true, &mut rng)?)
        .add(nn::Relu)
        .add(nn::Linear::new(16, 3, false, &mut rng)?);
    let mut lif = SpikingLayer::rate(Neuron::lif(2., true, Default::default())?);
    lif.set_step_mode(StepMode::BatchFirst);
    let spiking = nn::Sequential::new().add(lif).add(nn::Tanh);
    let a = data(&[4, 7, 9], 12)?;
    let b = data(&[4, 7, 9], 35)?;
    let gx = gpu.upload(&a)?;
    for net in [mlp, spiking] {
        net.to_dtype(DType::F32)?;
        let fast = net.accelerate(&gpu)?;
        let start = gpu.transfer_stats();
        let mut resident = fast.bind_inference(&gx)?;
        assert!(resident.write_input(&b).is_err());
        for _ in 0..3 {
            resident.replay()?;
        }
        let owned = resident.into_output()?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 3,
                ..Default::default()
            }
        );
        let mut stream = fast.bind_host(&a)?;
        close(&stream.predict()?, &net.forward(&a)?);
        stream.write_input(&b)?;
        close(&stream.predict()?, &net.forward(&b)?);
        close(&fast.predict(&b)?, &net.forward(&b)?);
        close(&owned.to_cpu()?, &net.forward(&a)?);
    }
    close(&gx.to_cpu()?, &a);
    Ok(())
}

#[derive(Debug)]
struct CpuOnly;
impl Module for CpuOnly {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn input_views_reject_invalid_updates_and_mixed_routes() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = data(&[2, 3, 4], 0)?;
    let b = data(&[2, 3, 4], 17)?;
    let fast = nn::Identity.accelerate(&gpu)?;
    let view = a.transpose(0, 1)?;
    let start = gpu.transfer_stats();
    for x in [&a, &view, &b] {
        let out = fast.predict(x)?;
        close(&out, x);
        assert_ne!(out.storage_id(), x.storage_id());
    }
    assert_eq!(gpu.transfer_stats().since(start), TransferStats::default());
    let mut slot = fast.bind_host(&a)?;
    assert!(slot.classify().is_err());
    assert!(fast.bind_host(&a.to_dtype(DType::F64)?).is_err());
    assert!(fast.bind_host(&b)?.into_output().is_err());
    slot.replay()?;
    assert!(slot.write_input(&a.to_dtype(DType::F64)?).is_err());
    assert!(slot.write_input(&data(&[6, 4], 0)?).is_err());
    close(&slot.predict()?, &a);
    let old = gpu.compute(|| {
        assert!(slot.predict().is_err());
        slot.snapshot()
    })?;
    slot.write_input(&b)?;
    close(&slot.predict()?, &b);
    close(&old.to_cpu()?, &a);
    close(&slot.into_output()?.to_cpu()?, &b);
    assert!(fast.bind_inference(&Gpu::new()?.upload(&b)?).is_err());
    let mixed = nn::Sequential::new().add(nn::Relu).add(CpuOnly);
    let fallback = gpu.hybrid(&mixed)?;
    assert!(fallback.bind_host(&a).is_err());
    assert!(fallback.bind_inference(&gpu.upload(&a)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_token_checks_survive_recording() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Embedding::new(7, 5, &mut Rng::new(2))?;
    layer.to_dtype(DType::F32)?;
    let fast = layer.accelerate(&gpu)?;
    let ids = Tensor::from_i64(vec![0, 4, 3, 6], vec![2, 2])?;
    let mut session = fast.bind_inference(&gpu.tokens(&ids)?)?;
    assert!(session.write_input(&data(&[2, 2], 1)?).is_err());
    assert!(
        fast.bind_inference(&gpu.tokens(&Tensor::from_i64(vec![7], vec![1])?)?)
            .is_err()
    );
    close(&session.predict()?, &layer.forward(&ids)?);
    let small = Tensor::from_i64(vec![1, 0, 2, 1], vec![2, 2])?;
    let invalid = Tensor::from_i64(vec![1, 2, 3, 7], vec![2, 2])?;
    let before = gpu.transfer_stats();
    assert!(fast.predict_many(&[ids.clone(), invalid]).is_err());
    assert!(
        fast.predict_many(&[ids.clone(), small.to_dtype(DType::F32)?])
            .is_err()
    );
    assert!(
        fast.predict_many(&[ids.clone(), small.reshape(&[4])?])
            .is_err()
    );
    let delta = gpu.transfer_stats().since(before);
    assert_eq!((delta.submissions, delta.waits), (0, 0));
    let ys = [layer.forward(&small)?, layer.forward(&ids)?];
    let before = gpu.transfer_stats();
    let group = fast.predict_many(&[small.clone(), ids.clone()])?;
    let delta = gpu.transfer_stats().since(before);
    assert_eq!((delta.submissions, delta.waits), (1, 1));
    close(&group, &Tensor::stack(&ys, 0)?);
    close(&fast.predict(&small)?, &ys[0]);
    close(&session.predict()?, &ys[1]);
    let floating = [ids.to_dtype(DType::F32)?, small.to_dtype(DType::F32)?];
    close(
        &fast.predict_many(&floating)?,
        &Tensor::stack(&[ys[1].clone(), ys[0].clone()], 0)?,
    );

    // A later invalid request must not commit an earlier max_norm write.
    let bag = nn::EmbeddingBag::new(7, 3, nn::EmbeddingBagMode::Sum, &mut Rng::new(6))?
        .max_norm(0.5, 2.)?;
    bag.to_dtype(DType::F32)?;
    bag.weight.assign(&[2.; 21])?;
    let bags = bag.accelerate(&gpu)?;
    assert!(bags.predict_many(&floating).is_err());
    let bad = Tensor::from_i64(vec![7, 0, 0, 0], vec![2, 2])?;
    assert!(bags.predict_many(&[small.clone(), bad]).is_err());
    bags.sync_to_cpu()?;
    assert_eq!(bag.weight.data(), [2.; 21]);
    let group = bags.predict_many(&[small.clone(), ids.clone()])?;
    close(
        &group,
        &Tensor::stack(&[bag.forward(&small)?, bag.forward(&ids)?], 0)?,
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn host_classification_and_async_predictions_share_no_results() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut net = nn::Relu.accelerate(&gpu)?;
    let a = data(&[3, 5], 6)?.transpose(0, 1)?;
    let b = data(&[5, 3], 47)?;
    let c = data(&[2, 8], 15)?;
    let before = gpu.transfer_stats();
    let first = net.predict_async(&a)?;
    let second = net.predict_async(&b)?;
    let delta = gpu.transfer_stats().since(before);
    assert_eq!((delta.submissions, delta.waits), (2, 0));
    assert_eq!(delta.downloaded_bytes, 120);
    assert!(net.predict_classes(&data(&[5], 9)?).is_err());
    let tie = Tensor::from_f32_values(vec![2., 2., 1., -2., -3., -4.], vec![2, 3])?;
    for x in [&a, &b, &c, &tie, &b, &a] {
        let y = nn::Relu.forward(x)?;
        let start = gpu.transfer_stats();
        assert_eq!(net.predict_classes(x)?, y.argmax(1)?);
        let delta = gpu.transfer_stats().since(start);
        assert_eq!((delta.submissions, delta.waits), (1, 1));
        assert_eq!(delta.downloaded_bytes, 4 * y.shape()[0] as u64);
        close(&net.predict(x)?, &y);
    }
    net.clear_cache();
    close(&second.wait()?, &nn::Relu.forward(&b)?);
    close(&first.wait()?, &nn::Relu.forward(&a)?);
    assert!(net.predict_async(&a.to_dtype(DType::F64)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn grouped_readback_keeps_bound_slot_and_independent_snapshots() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = nn::Relu.accelerate(&gpu)?;
    let a = data(&[5, 3], 1)?;
    let b = data(&[3, 5], 37)?.transpose(0, 1)?;
    let mut stream = net.bind_host(&a)?;
    let pending = stream.predict_many_async(&[a.clone(), b.clone()])?;
    // The second equal-sized request switches to reusable staging.
    let inputs = [b.clone(), a.clone()];
    let expected = nn::Relu.forward(&Tensor::stack(&inputs, 0)?)?;
    for _ in 0..2 {
        close(&stream.predict_many(&inputs)?, &expected);
    }
    assert!(stream.predict_many(&[a.clone(), data(&[1], 3)?]).is_err());
    close(&stream.snapshot()?.to_cpu()?, &nn::Relu.forward(&a)?);
    close(
        &pending.wait()?,
        &nn::Relu.forward(&Tensor::stack(&[a, b], 0)?)?,
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn replacing_mlp_invalidates_predict_and_class_buffers() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(15);
    let layer = nn::Linear::new(2, 2, false, &mut rng)?;
    let replacement = nn::Linear::new(2, 2, false, &mut rng)?;
    layer.to_dtype(DType::F32)?;
    replacement.to_dtype(DType::F32)?;
    layer.weight.assign(&[1., 0., 0., 1.])?;
    replacement.weight.assign(&[0., 1., 1., 0.])?;
    let x = Tensor::from_f32_values(vec![1., 2., 3., 1.], vec![2, 2])?;
    let mut net = layer.accelerate(&gpu)?;
    close(&net.predict(&x)?, &x);
    assert_eq!(net.predict_classes(&x)?, [1, 0]);
    let old = net.predict_async(&x)?;
    *net.mlp_mut()? = xiyiml_gpu::GpuMlp::from_cpu(&gpu, &[&replacement])?;
    assert_eq!(net.predict_classes(&x)?, [0, 1]);
    close(&net.predict(&x)?, &replacement.forward(&x)?);
    close(&old.wait()?, &x);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wide_class_reduction_matches_first_index_for_ties_and_nan() -> Result<()> {
    let gpu = Gpu::new()?;
    for width in [127, 128, 129, 255, 512, 1025] {
        let mut values = vec![0.; width * 5];
        // The earlier column belongs to a later lane than its duplicate.
        for (row, value) in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 17.0]
            .into_iter()
            .enumerate()
        {
            values[row * width + 63] = value;
            values[row * width + 64] = value;
        }
        values[4 * width] = -0.;
        let x = Tensor::from_f32_values(values, vec![5, width])?;
        let y = gpu.upload(&x)?;
        let maxima = [63, 0, 63, 63, 0];
        assert_eq!(y.argmax(1)?, maxima);
        assert_eq!(y.argmin(1)?, [0, 63, 63, 0, 0]);
        assert_eq!(nn::Identity.accelerate(&gpu)?.predict_classes(&x)?, maxima);
        assert_eq!(y.argmax(0)?, x.argmax(0)?);
    }
    Ok(())
}

#[test]
fn cpu_prediction_ticket_detaches_identity_and_handles_logical_views() -> Result<()> {
    let net = xiyiml_gpu::Device::Cpu.bind(&nn::Identity)?;
    let x = Tensor::from_f32_slice(&[1., 2., 3., 4.], &[2, 2])?.transpose(0, 1)?;
    let mut pending = net.predict_async(&x)?;
    assert!(pending.is_ready()?);
    x.assign(&[0.; 4])?;
    let y = pending.wait()?;
    assert_eq!(y.shape_ref(), &[2, 2]);
    assert_eq!(y.data(), [1., 3., 2., 4.]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn alternating_requests_have_independent_tickets_and_recover_after_errors() -> Result<()> {
    let gpu = Gpu::new()?;
    let device = xiyiml_gpu::Device::Gpu(&gpu);
    for dtype in [DType::F32, DType::F64] {
        let net = match dtype {
            DType::F32 => device.bind(&nn::Relu)?,
            _ if gpu.supports_cable_f64() => device.bind_f64(&nn::Relu)?,
            _ => continue,
        };
        let x = data(&[4, 2], 3)?.to_dtype(dtype)?;
        let y = data(&[4, 3], 21)?.transpose(0, 1)?.to_dtype(dtype)?;
        let expected = nn::Relu.forward(&x)?;
        let other = nn::Relu.forward(&y)?;
        close(&net.predict(&x)?, &expected);
        close(&net.predict(&y)?, &other);
        let before = gpu.transfer_stats();
        let first = net.predict_async(&x)?;
        let second = net.predict_async(&y)?;
        let delta = gpu.transfer_stats().since(before);
        assert_eq!((delta.waits, delta.submissions), (0, 2));
        x.assign(&[9.; 8])?;
        let bad = data(&[4, 2], 11)?.to_dtype(if dtype == DType::F32 {
            DType::F64
        } else {
            DType::F32
        })?;
        assert!(net.predict_async(&bad).is_err());
        for v in [&x, &y, &x, &y] {
            close(&net.predict(v)?, &nn::Relu.forward(v)?);
        }
        let batch = net.predict_many(&[x.clone(), x.clone()])?;
        assert_eq!(batch.data(), [9.; 16]);
        let z = data(&[2, 7], 33)?.to_dtype(dtype)?;
        close(&net.predict(&z)?, &nn::Relu.forward(&z)?);
        close(&second.wait()?, &other);
        close(&first.wait()?, &expected);
        assert_eq!(net.predict(&x)?.data(), [9.; 8]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn pipelined_variable_shapes_keep_order_and_recover_after_rejections() -> Result<()> {
    use xiyiml_gpu::Device;
    let gpu = Gpu::new()?;
    for device in [Device::Cpu, Device::Gpu(&gpu)] {
        for dtype in [DType::F32, DType::F64] {
            let runner = match dtype {
                DType::F32 => device.bind(&nn::Relu)?,
                _ if gpu.supports_cable_f64() => device.bind_f64(&nn::Relu)?,
                _ => continue,
            };
            let batches = [3, 5, 3, 1, 6]
                .into_iter()
                .enumerate()
                .map(|(i, n)| data(&[7, n], i * 3)?.transpose(0, 1)?.to_dtype(dtype))
                .collect::<Result<Vec<_>>>()?;
            assert!(runner.predict_pipelined(&batches, 0).is_err());
            assert!(runner.predict_pipelined(&[], 1)?.is_empty());
            let mut read = 0;
            let stream = batches.iter().cloned().inspect(|_| read += 1);
            assert!(
                runner
                    .try_for_each_prediction(stream, 0, |_| Ok(()))
                    .is_err()
            );
            assert_eq!(read, 0);
            let stream = batches.iter().cloned().inspect(|_| read += 1);
            let mut seen = 0;
            let stopped = runner.try_for_each_prediction(stream, 2, |out| {
                close(&out, &nn::Relu.forward(&batches[seen])?);
                seen += 1;
                if seen == 2 {
                    return Err(xiyiml::Error::InvalidShape("stop streaming".into()));
                }
                Ok(())
            });
            assert!(
                matches!(stopped, Err(xiyiml::Error::InvalidShape(msg)) if msg=="stop streaming")
            );
            assert_eq!((seen, read), (2, 3));
            for depth in [1, 2, usize::MAX] {
                let results = runner.predict_pipelined(&batches, depth)?;
                assert_eq!(results.len(), batches.len());
                for (actual, x) in results.iter().zip(&batches) {
                    close(actual, &nn::Relu.forward(x)?);
                }
            }
            if matches!(device, Device::Gpu(_)) {
                let bad = batches[1].to_dtype(if dtype == DType::F32 {
                    DType::F64
                } else {
                    DType::F32
                })?;
                assert!(
                    runner
                        .predict_pipelined(&[batches[0].clone(), bad], 2)
                        .is_err()
                );
                close(
                    &runner.predict(&batches[0])?,
                    &nn::Relu.forward(&batches[0])?,
                );
            }
        }
    }
    Ok(())
}
