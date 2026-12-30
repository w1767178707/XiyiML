use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
    random::Rng,
    snn::{
        layer::FrameBatchNorm2d,
        models::{OtttVggConfig, OtttVggLayout, SnasCellConfig, SnasNetConfig, SpikeDhsConfig},
    },
};
use xiyiml_gpu::{Accelerated, Gpu};

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn ottt_accumulated_training_and_mid_sequence_resume() -> Result<()> {
    use xiyiml::checkpoint::{load_named_tensors, save_named_tensors};
    use xiyiml_gpu::GpuTrainingState;
    let gpu = Gpu::new()?;
    let mut config = OtttVggConfig::new(OtttVggLayout::Small, 3);
    config.width = 2;
    config.dropout = 0.23;
    config.neuron.threshold = 0.21;
    let make = |seed| {
        let net = config.build(&mut Rng::new(seed))?;
        net.to_dtype(DType::F32)?;
        Ok::<_, xiyiml::Error>(net)
    };
    let net = make(31)?;
    let cpu = make(31)?;
    let another = make(95)?;
    let mut model = gpu.accelerate_ottt(&net)?;
    let mut resumed = gpu.accelerate_ottt(&another)?;
    let mut carry = None;
    let mut expected = Vec::new();
    let mut frames = Vec::new();
    let mut seeds = Vec::new();
    let mut loss = 0.;
    for i in 0..3 {
        let frame = values(&[2, 3, 8, 8], i * 19 + 31)?;
        let seed = values(&[2, 3], i * 23 + 18)?.scale(0.017)?;
        let (out, next) = cpu.single_step_with_state(&frame, carry.as_ref())?;
        let value = out.output.mul(&seed)?.sum()?;
        loss += value.item()?;
        value.backward()?;
        expected.push(out.output.detach());
        frames.push(gpu.upload(&frame)?);
        seeds.push(gpu.upload(&seed)?);
        carry = Some(next);
    }
    let inputs = frames.iter().collect::<Vec<_>>();
    let before = gpu.transfer_stats();
    // Aborting at frame two must not advance the locked dropout stream.
    assert!(
        model
            .step_accumulated(&inputs, 0.01, |i, y| Ok((
                y.sum()?,
                if i == 1 { y.sum()? } else { seeds[i].clone() }
            )))
            .is_err()
    );
    let (total, outputs) = model.step_accumulated(&inputs, 0.01, |i, y| {
        Ok((y.mul(&seeds[i])?.sum()?, seeds[i].clone()))
    })?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.waits,
            stats.submissions
        ),
        (0, 0, 0, 1)
    );
    assert!((total.to_cpu()?.item()? - loss).abs() < 1e-4);
    for (cpu, gpu) in expected.iter().zip(outputs) {
        close("OTTT accumulated output", cpu, &gpu.to_cpu()?);
    }
    model.sync_to_cpu()?;
    for (p, w) in cpu.parameters().iter().zip(net.parameters()) {
        let g = Tensor::new_with_dtype(p.grad().unwrap(), p.shape(), DType::F32)?;
        close("OTTT accumulated update", &p.sub(&g.scale(0.01)?)?, &w);
    }
    let name = std::env::temp_dir().join(format!("xiyi_ottt_{}.nfg", std::process::id()));
    let state = GpuTrainingState {
        batch: 3,
        ..Default::default()
    };
    model.save_checkpoint(&name, &state)?;
    assert_eq!(resumed.load_checkpoint(&name)?.batch, 3);
    config.neuron.threshold = 0.47;
    let different = config.build(&mut Rng::new(95))?;
    different.to_dtype(DType::F32)?;
    assert!(
        gpu.accelerate_ottt(&different)?
            .load_checkpoint(&name)
            .is_err()
    );
    let mut broken = load_named_tensors(&name)?;
    let carry = broken
        .iter_mut()
        .find(|(k, _)| k.contains("ottt/state/0"))
        .unwrap();
    carry.1 = Tensor::full(&[1], 1., DType::F32)?;
    save_named_tensors(&name, &broken)?;
    assert!(resumed.load_checkpoint(&name).is_err());
    for reset in [false, true] {
        if reset {
            model.reset();
            resumed.reset();
        }
        let loss = |y: &xiyiml_gpu::GpuTensor| Ok((y.mul(&seeds[0])?.sum()?, seeds[0].clone()));
        let (_, a) = model.step_with_loss(&frames[0], 0.01, loss)?;
        let (_, b) = resumed.step_with_loss(&frames[0], 0.01, loss)?;
        assert_eq!(a.to_cpu()?.data(), b.to_cpu()?.data());
        model.sync_to_cpu()?;
        resumed.sync_to_cpu()?;
        for (x, y) in net.parameters().iter().zip(another.parameters()) {
            assert_eq!(x.data(), y.data());
        }
    }
    model.reset();
    model.save_checkpoint(&name, &state)?;
    let _state = resumed.load_checkpoint(&name)?;
    let _ = std::fs::remove_file(name);
    Ok(())
}

fn values(dims: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..dims.iter().product())
            .map(|i| ((i * 73 + offset) % 313) as f32 / 91. - 1.)
            .collect(),
        dims.to_vec(),
    )
}

fn close(label: &str, cpu: &Tensor, gpu: &Tensor) {
    assert_eq!(cpu.shape(), gpu.shape(), "{label}");
    for (i, (a, b)) in cpu.data().into_iter().zip(gpu.data()).enumerate() {
        assert!(
            (a - b).abs() <= 3e-4 * (1. + a.abs()),
            "{label}[{i}] {a} != {b}"
        );
    }
}

fn check_update(
    gpu: &Gpu,
    net: &dyn Module,
    model: &mut Accelerated<'_>,
    x: Tensor,
    forward: impl FnOnce(&Tensor) -> Result<Vec<Tensor>>,
) -> Result<()> {
    assert!(model.cpu_layers().is_empty());
    x.set_requires_grad(true)?;
    let expected = forward(&x)?;
    let buffers = net
        .named_buffers()
        .into_iter()
        .map(|(name, t)| (name, t.copy()))
        .collect::<Vec<_>>();
    let mut inputs = vec![x.clone()];
    let params = net.named_parameters();
    for id in model.parameter_ids() {
        inputs.push(params.iter().find(|(_, p)| p.id() == id).unwrap().1.clone());
    }
    let mut seeds = Vec::new();
    let mut loss = None::<Tensor>;
    for (i, y) in expected.iter().enumerate() {
        let seed = values(&y.shape(), i + 29)?.scale(0.002)?;
        let l = y.mul(&seed)?.sum()?;
        loss = Some(if let Some(prev) = loss {
            prev.add(&l)?
        } else {
            l
        });
        seeds.push(gpu.upload(&seed)?);
    }
    let expected_grads = loss.unwrap().gradients(&inputs, None, false)?;
    let device_input = gpu.upload(&x)?;
    let before = gpu.transfer_stats();
    let actual = model.vjp(&[&device_input], &seeds.iter().collect::<Vec<_>>())?;
    assert_eq!(actual.inputs.len(), 1);
    assert_eq!(actual.parameters.len() + 1, expected_grads.len());
    model.apply_gradients(&actual.parameters, 0.01)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
        (0, 0, 0)
    );
    assert_eq!(expected.len(), actual.outputs.len());
    for (reference, result) in expected.iter().zip(&actual.outputs) {
        close("output", reference, &result.to_cpu()?);
    }
    let mut updates = Vec::new();
    for (i, (reference, grad)) in expected_grads
        .iter()
        .zip(actual.inputs.iter().chain(&actual.parameters))
        .enumerate()
    {
        let name = params
            .iter()
            .find(|(_, p)| p.id() == inputs[i].id())
            .map_or("input", |(n, _)| n);
        close(name, reference, &grad.as_ref().expect(name).to_cpu()?);
        if i > 0 {
            updates.push(inputs[i].sub(&reference.scale(0.01)?)?);
        }
    }
    model.sync_to_cpu()?;
    for (a, b) in updates.iter().zip(&inputs[1..]) {
        close("updated", a, b);
    }
    for ((name, a), (n, b)) in buffers.iter().zip(net.named_buffers()) {
        assert_eq!(name, &n);
        close(name, a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn ottt_vgg_per_frame_sgd_matches_locked_dropout_and_resets() -> Result<()> {
    let gpu = Gpu::new()?;
    for standardize in [true, false] {
        let mut config = OtttVggConfig::new(OtttVggLayout::Small, 3);
        config.weight_standardization = standardize;
        config.width = 2;
        config.neuron.threshold = 0.21;
        config.dropout = 0.18;
        let net = config.build(&mut Rng::new(109))?;
        net.to_dtype(DType::F32)?;
        let cpu = config.build(&mut Rng::new(109))?;
        cpu.to_dtype(DType::F32)?;
        let mut model = gpu.accelerate_ottt(&net)?;
        for batch in [2, 1] {
            model.reset();
            let mut state = None;
            for t in 0..3 {
                let x = values(&[batch, 3, 8, 8], 17 + t * 109)?;
                let seed = values(&[batch, 3], 8 + t * 31)?.scale(0.019)?;
                let (out, next) = cpu.single_step_with_state(&x, state.as_ref())?;
                let loss = out.output.mul(&seed)?.sum()?;
                let params = cpu.parameters();
                let grads = loss.gradients(&params, None, false)?;
                let expected = params
                    .iter()
                    .zip(&grads)
                    .map(|(p, g)| p.sub(&g.scale(0.01)?))
                    .collect::<Result<Vec<_>>>()?;
                let (x, seed) = (gpu.upload(&x)?, gpu.upload(&seed)?);
                if t == 0 {
                    // A rejected first step must not consume the sequence's mask.
                    assert!(
                        model
                            .step_with_loss(&x, 0.01, |y| Ok((y.sum()?, y.sum()?)))
                            .is_err()
                    );
                }
                let before = gpu.transfer_stats();
                let (actual, y) = model
                    .step_with_loss(&x, 0.01, |pred| Ok((pred.mul(&seed)?.sum()?, seed.clone())))?;
                let stats = gpu.transfer_stats().since(before);
                assert_eq!(
                    (stats.uploaded_bytes, stats.downloaded_bytes, stats.waits),
                    (0, 0, 0)
                );
                close("loss", &loss, &actual.to_cpu()?);
                close("output", &out.output, &y.to_cpu()?);
                let rng_states = cpu.rng_states();
                model.sync_to_cpu()?;
                assert_eq!(net.rng_states(), rng_states);
                for ((name, got), reference) in net.named_parameters().iter().zip(&expected) {
                    close(name, reference, got);
                }
                for (p, value) in params.iter().zip(&expected) {
                    p.assign_tensor(value)?;
                }
                state = Some(next);
            }
            let changed = gpu.upload(&values(&[batch + 1, 3, 8, 8], 17)?)?;
            assert!(
                model
                    .step_with_loss(&changed, 0.01, |_| unreachable!())
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn search_stage_updates_dgs_logits_and_the_auxiliary_head() -> Result<()> {
    let gpu = Gpu::new()?;
    let net = SpikeDhsConfig {
        in_channels: 2,
        steps: 2,
        width: 1,
        classes: 3,
        auxiliary: [3, 5],
    }
    .build(&mut Rng::new(2))?;
    net.to_dtype(DType::F32)?;
    assert!(net.search_classifier().is_err());
    net.dgs_init_stage()?;
    // Move one branch away from the initial tie so mixture gradients are observable.
    for (name, p) in net.named_parameters() {
        if name.contains("_s0.") && p.ndim() == 4 {
            p.assign_tensor(&p.neg()?)?;
        }
    }
    let before = net
        .dgs_logits()
        .into_iter()
        .map(|x| x.data())
        .collect::<Vec<_>>();
    let search = net.search_classifier()?;
    let graph = search.graph_with_aux()?;
    let mut model = gpu.accelerate_graph(&graph)?;
    assert_eq!(model.parameter_ids().len(), net.parameters().len());
    check_update(&gpu, &net, &mut model, values(&[2, 2, 32, 32], 17)?, |x| {
        let (main, aux) = net.forward_with_aux(x)?;
        Ok(vec![main, aux.unwrap()])
    })?;
    assert!(
        net.dgs_logits()
            .iter()
            .zip(before)
            .any(|(p, old)| p.data() != old)
    );
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn ordered_bn_and_snas_update_running_state_once_per_frame() -> Result<()> {
    let gpu = Gpu::new()?;
    let bn = FrameBatchNorm2d::new(nn::BatchNorm2d::new(2, 1e-5, 0.1)?, 3)?;
    bn.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&bn)?;
    check_update(&gpu, &bn, &mut model, values(&[2, 3, 2, 3, 5], 9)?, |x| {
        Ok(vec![bn.forward(x)?])
    })?;
    assert_eq!(bn.module.num_batches_tracked.data_i64()?, vec![3]);
    for feedback in [true, false] {
        let mut cell = SnasCellConfig::new(
            [[0, 2, 1, 0], [3, 0, 4, 2], [1, 0, 0, 1], [0, 1, 2, 0]],
            feedback,
        );
        cell.threshold = 0.36;
        let net = cell.build_unrolled(2, 3, &mut Rng::new(61))?;
        net.to_dtype(DType::F32)?;
        let mut model = gpu.accelerate(&net)?;
        check_update(
            &gpu,
            &net,
            &mut model,
            values(&[2, 3, 2, 4, 5], 118)?,
            |x| Ok(vec![net.forward(x)?]),
        )?;
        for (name, buffer) in net.named_buffers() {
            if name.ends_with("num_batches_tracked") {
                assert_eq!(buffer.data_i64()?, vec![3]);
            }
        }
        let mut cfg = SnasNetConfig::cifar10(cell);
        cfg.width = 2;
        cfg.input_size = 8;
        cfg.hidden = 6;
        cfg.classes = 3;
        cfg.votes = 2;
        cfg.steps = 3;
        cfg.dropout = 0.;
        let full = cfg.build(&mut Rng::new(71))?;
        full.to_dtype(DType::F32)?;
        let mut model = gpu.accelerate(&full)?;
        check_update(&gpu, &full, &mut model, values(&[2, 3, 8, 8], 75)?, |x| {
            Ok(vec![full.forward(x)?])
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn dynamic_time_preserves_optimizer_weights_and_running_stats() -> Result<()> {
    use xiyiml::{optim::RmspropConfig, snn::layer::SequenceSteps};
    let gpu = Gpu::new()?;
    let steps = SequenceSteps::default();
    let bn = FrameBatchNorm2d::dynamic(nn::BatchNorm2d::new(2, 1e-5, 0.1)?, &steps);
    bn.to_dtype(DType::F32)?;
    let mut net = gpu.dynamic_sequence(&bn, &steps)?;
    let mut opt = net.model().optimizer(RmspropConfig::default())?;
    assert!(net.for_steps(0).is_err());
    let mut count = 0;
    for t in [1, 3, 3, 2] {
        let input = values(&[2, t, 2, 2, 3], 3)?;
        let x = gpu.upload(&input)?;
        let seed = gpu.upload(&values(&input.shape(), 11)?)?;
        let start = gpu.transfer_stats();
        let model = net.with_optimizer(t, &mut opt)?;
        assert_eq!(gpu.transfer_stats().since(start).downloaded_bytes, 0);
        model.optimize_with_loss(&mut opt, &[&x], |y| {
            Ok((y[0].mul(&seed)?.sum()?, vec![seed]))
        })?;
        count += t;
    }
    assert_eq!(opt.steps(), 4);
    assert_eq!(bn.module.num_batches_tracked.data_i64()?, vec![0]);
    net.model().sync_to_cpu()?;
    assert_eq!(
        bn.module.num_batches_tracked.data_i64()?,
        vec![count as i64]
    );
    assert!(
        bn.parameters()
            .iter()
            .any(|p| p.data().iter().any(|v| *v != 0. && *v != 1.))
    );
    let cell = SnasCellConfig::new(
        [[0, 2, 1, 0], [3, 0, 4, 2], [1, 0, 0, 1], [0, 1, 2, 0]],
        true,
    );
    let block = cell.build_dynamic(2, &steps, &mut Rng::new(61))?;
    block.to_dtype(DType::F32)?;
    let mut graph = gpu.dynamic_sequence(&block, &steps)?;
    graph.set_cache_capacity(1);
    for t in [3, 2, 3] {
        let x = values(&[2, t, 2, 3, 5], 9)?;
        let start = gpu.transfer_stats();
        let model = graph.for_input(&gpu.upload(&x)?)?;
        if t == 2 {
            // The initial specialization was T=2, retained across the switch to T=3.
            assert_eq!(
                gpu.transfer_stats().since(start).uploaded_bytes,
                x.numel() as u64 * 4
            );
        }
        check_update(&gpu, &block, model, x, |x| Ok(vec![block.forward(x)?]))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn independent_streams_keep_shared_graph_sites_separate_and_reset() -> Result<()> {
    use xiyiml::snn::{Neuron, SpikingLayer};
    let gpu = Gpu::new()?;
    let shared = SpikingLayer::sequence(Neuron::parametric_lif(
        2.,
        false,
        Default::default(),
        DType::F32,
    )?);
    let mut graph = nn::ForwardGraph::new();
    let first = graph.apply(graph.input(), &shared)?;
    let amplified = graph.affine(first, 0.75, 0.15)?;
    graph.apply(amplified, &shared)?;
    let net = gpu.accelerate_graph(&graph)?;
    let mut stream = net.spike_stream()?;
    let mut other = net.spike_stream()?;
    let x = Tensor::from_f32_values(
        (0..2 * 7 * 3)
            .map(|i| [0.75, 0.95, 1.25, 0.875, 0.5][i % 5])
            .collect(),
        vec![2, 7, 3],
    )?;
    let cpu = graph.forward(&x)?;
    let first = gpu.upload(&x.narrow(1, 0, 3)?)?;
    let second = gpu.upload(&x.narrow(1, 3, 4)?)?;
    let invalid = gpu.upload(&x.narrow(0, 0, 1)?)?;
    let start = gpu.transfer_stats();
    let head = stream.forward(&first)?;
    assert_eq!(stream.voltages().len(), 2);
    assert!(stream.forward(&invalid).is_err());
    let tail = stream.forward(&second)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (stats.downloaded_bytes, stats.waits, stats.submissions),
        (0, 0, 2)
    );
    close("first", &head.to_cpu()?, &cpu.narrow(1, 0, 3)?);
    close("resumed", &tail.to_cpu()?, &cpu.narrow(1, 3, 4)?);
    close("other", &other.forward(&first)?.to_cpu()?, &head.to_cpu()?);
    stream.reset();
    assert!(stream.voltages().is_empty());
    close("reset", &stream.forward(&first)?.to_cpu()?, &head.to_cpu()?);
    Ok(())
}
