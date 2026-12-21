use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Module, StepMode},
    optim::{Adam, AdamConfig, Optimizer},
    snn::{
        HhCable, HhConfig, HhGatedTree, HhMorphology, HhReadout, HhSynapse, HhTopology,
        SpikingLayer,
    },
};
use xiyiml_gpu::{Accelerate, AcceleratedAdam, Gpu, GpuTensor, Target};

fn moments(opt: &AcceleratedAdam<'_, '_>) -> Result<std::collections::BTreeMap<String, Tensor>> {
    let file =
        std::env::temp_dir().join(format!("xiyi-hh-edit-{}.safetensors", std::process::id()));
    opt.save_checkpoint(&file, &Default::default())?;
    let records = xiyiml::checkpoint::load_named_tensors(&file);
    std::fs::remove_file(file)?;
    Ok(records?.into_iter().collect())
}

fn topology(readout: HhReadout) -> Result<HhTopology> {
    let mut tree = HhMorphology::new();
    let root = tree.soma(20.)?;
    let trunk = tree.dendrite(root, 60., 1.7, 100.)?;
    let tip = tree.dendrite(trunk, 47., 1.1, 110.)?;
    let other = tree.soma(19.)?;
    let cell = HhCable::new(
        tree,
        HhConfig {
            threshold: -63.5,
            ..Default::default()
        },
        DType::F32,
    )?
    .with_readout(readout)
    .with_synapses(vec![
        HhSynapse {
            v_half: -64.,
            tau: 0.25,
            ..HhSynapse::excitatory(tip, other, 0.6)
        },
        HhSynapse {
            v_half: -63.,
            tau: 0.35,
            ..HhSynapse::inhibitory(other, root, 0.2)
        },
    ])?
    .with_trainable_geometry()?;
    cell.set_compartment_scale(trunk, 1.1, 0.9, 1.25)?;
    cell.set_synapse_tau(1, 0.42)?;
    let topology = HhTopology::from_parents(cell, tip, &[Some(root), Some(trunk), None])?
        .with_temperature(0.63)?;
    topology.logits().assign(&[-0.2, 0.5, 0.13])?;
    Ok(topology)
}

fn currents() -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..3 * 12 * 4)
            .map(|i| [3., -4., 26., 9.][i % 4] + (i % 7) as f32 * 0.25)
            .collect(),
        vec![3, 12, 4],
    )
}

fn close(name: &str, gpu: &GpuTensor, expected: &[f64]) -> Result<()> {
    let values = gpu.to_cpu()?.data();
    assert_eq!(values.len(), expected.len());
    for (i, (&v, &w)) in values.iter().zip(expected).enumerate() {
        assert!(
            (v - w).abs() < 3e-4 * (1. + w.abs()),
            "{name}[{i}] {v} vs {w}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn topology_mixes_only_readouts_and_accumulates_every_weight_once() -> Result<()> {
    let gpu = Gpu::new()?;
    for (rate, mode, readout) in [
        (false, StepMode::BatchFirst, HhReadout::Voltage),
        (true, StepMode::TimeMajor, HhReadout::Voltage),
        (false, StepMode::TimeLast, HhReadout::Spikes),
    ] {
        let cell = topology(readout)?;
        let mut layer = if rate {
            SpikingLayer::rate(cell)
        } else {
            SpikingLayer::sequence(cell)
        };
        layer.set_step_mode(mode);
        let x = currents()?;
        let x = match mode {
            StepMode::TimeMajor => x.transpose(0, 1)?.contiguous(),
            StepMode::TimeLast => x.transpose(1, 2)?.contiguous(),
            _ => x,
        };
        x.set_requires_grad(true)?;
        let y = layer.forward(&x)?;
        let seed = Tensor::from_f32_values(
            (0..y.numel())
                .map(|i| ((i * 7 % 13) as f32 - 5.) * 0.02)
                .collect(),
            y.shape(),
        )?;
        y.backward_with_grad(&seed.data())?;
        let model = layer.accelerate(&gpu)?;
        assert!(model.supports_training() && model.cpu_layers().is_empty());
        let (gx, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
        let before = gpu.transfer_stats();
        let prediction = model.forward(&gx)?;
        let grads = model.vjp(&[&gx], &[&dy])?;
        assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
        assert_eq!(prediction.shape(), y.shape());
        close("prediction", &prediction, &y.data())?;
        close("training", &grads.outputs[0], &y.data())?;
        close(
            "drive",
            grads.inputs[0].as_ref().unwrap(),
            &x.grad().unwrap(),
        )?;
        assert_eq!(grads.parameters.len(), 4);
        for (p, g) in layer.parameters().iter().zip(grads.parameters) {
            close("shared parameter", g.as_ref().unwrap(), &p.grad().unwrap())?;
        }
        if readout == HhReadout::Voltage {
            assert!(
                layer
                    .cell()
                    .logits()
                    .grad()
                    .unwrap()
                    .iter()
                    .any(|v| v.abs() > 1e-4)
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn topology_adam_keeps_candidate_parameters_tied_across_steps() -> Result<()> {
    let gpu = Gpu::new()?;
    for rate in [false, true] {
        let cell = topology(HhReadout::Voltage)?;
        let layer = if rate {
            SpikingLayer::rate(cell)
        } else {
            SpikingLayer::sequence(cell)
        };
        let x = currents()?;
        let target = Tensor::full(&layer.forward(&x)?.shape(), -62., DType::F32)?;
        let (input, labels) = (gpu.upload(&x)?, gpu.upload(&target)?);
        let mut model = layer.accelerate(&gpu)?;
        let cfg = AdamConfig {
            learning_rate: 0.002,
            epsilon: 1e-5,
            ..Default::default()
        };
        let mut adam = model.adam(cfg.clone())?;
        let mut cpu = Adam::with_config(layer.parameters(), cfg)?;
        let before: Vec<_> = layer.parameters().iter().map(Tensor::data).collect();
        let mut losses = Vec::new();
        for _ in 0..4 {
            cpu.zero_grad();
            let l = loss::mse(&layer.forward(&x)?, &target)?;
            losses.push(l.item()?);
            l.backward()?;
            cpu.step()?;
        }
        let expected: Vec<_> = layer.parameters().iter().map(Tensor::data).collect();
        let transfers = gpu.transfer_stats();
        let observed = adam.step_many(&input, Target::Mse(&labels), 4)?;
        assert_eq!(gpu.transfer_stats().since(transfers).downloaded_bytes, 0);
        close("Adam loss", &observed, &losses)?;
        adam.model().sync_to_cpu()?;
        for (i, (p, reference)) in layer.parameters().iter().zip(expected).enumerate() {
            let actual = p.data();
            assert_ne!(actual, before[i], "unchanged parameter {i}");
            for (v, w) in actual.iter().zip(reference) {
                assert!((v - w).abs() < 4e-5, "Adam group {i} {v} vs {w}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn snapshot_moves_amsgrad_history_without_reading_moments_back() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut layer = SpikingLayer::sequence(topology(HhReadout::Voltage)?.into_hard()?);
    layer
        .cell()
        .synapse_log_gains()
        .unwrap()
        .set_requires_grad(false)?;
    let x = currents()?;
    let target = Tensor::full(&x.shape(), -62., DType::F32)?;
    let mut model = layer.accelerate(&gpu)?;
    let mut adam = model.adam(AdamConfig {
        learning_rate: 0.0007,
        amsgrad: true,
        decoupled_weight_decay: true,
        ..Default::default()
    })?;
    adam.step_many(&gpu.upload(&x)?, Target::Mse(&gpu.upload(&target)?), 3)?;
    let before = moments(&adam)?;
    let stats = gpu.transfer_stats();
    let snapshot = adam.snapshot_hh_adam()?;
    let weight_bytes = layer
        .parameters()
        .iter()
        .map(|p| p.numel() as u64 * 4)
        .sum::<u64>();
    assert_eq!(
        gpu.transfer_stats().since(stats).downloaded_bytes,
        weight_bytes
    );
    drop(model);
    let map = layer.cell_mut().edit_topology(|draft| {
        draft.remove_subtree(2)?;
        draft.dendrite(0, 40., 1.5, 120.)?;
        draft.soma(19.)?;
        Ok(())
    })?;
    let unrelated = SpikingLayer::sequence(topology(HhReadout::Voltage)?.into_hard()?);
    assert!(
        unrelated
            .accelerate(&gpu)?
            .resume_hh_adam(&map, &snapshot)
            .is_err()
    );
    let mut resized = layer.accelerate(&gpu)?;
    let stats = gpu.transfer_stats();
    let mut opt = resized.resume_hh_adam(&map, &snapshot)?;
    let transfer = gpu.transfer_stats().since(stats);
    assert_eq!((transfer.uploaded_bytes, transfer.downloaded_bytes), (0, 0));
    assert_eq!(opt.steps(), 3);
    assert_eq!(opt.config().learning_rate, 0.0007);
    let after = moments(&opt)?;
    let mut verified = 0;
    for ((_, indices), (name, t)) in map
        .parameter_indices()
        .into_iter()
        .zip(layer.named_parameters())
    {
        if !t.requires_grad() {
            continue;
        }
        for moment in ["first", "second", "max"] {
            let key = format!("adam/{moment}/parameter/{name}");
            let old = before[&key].data();
            let expected: Vec<_> = indices.iter().map(|i| i.map_or(0., |i| old[i])).collect();
            assert!(expected.iter().any(|v| *v != 0.));
            assert_eq!(after[&key].data(), expected);
            verified += 1;
        }
    }
    assert_eq!(verified, 6);
    let x = gpu.upload(&map.remap_input(&x)?)?;
    let target = gpu.upload(&map.remap_input(&target)?)?;
    assert!(
        opt.step(&x, Target::Mse(&target))?
            .to_cpu()?
            .item()?
            .is_finite()
    );
    assert_eq!(opt.steps(), 4);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn independent_edge_logits_match_cpu_with_and_without_geometry() -> Result<()> {
    let gpu = Gpu::new()?;
    for geometry in [false, true] {
        let mut tree = HhMorphology::new();
        tree.soma(20.)?;
        tree.branch(0, 90., 1.5, 100., 3)?;
        let mut cell = HhCable::new(tree, HhConfig::default(), DType::F32)?;
        if geometry {
            cell = cell
                .with_trainable_geometry()?
                .with_synapses(vec![HhSynapse::excitatory(2, 0, 0.05)])?;
            cell.set_compartment_scale(2, 1.2, 0.8, 0.9)?;
        }
        let gated = HhGatedTree::new(cell, 0.5)?;
        gated.logits().assign(&[0.1, 1.3, -1., 0.4])?;
        let layer = if geometry {
            SpikingLayer::sequence(gated)
        } else {
            SpikingLayer::rate(gated)
        };
        assert_eq!(layer.parameters().len(), if geometry { 4 } else { 2 });
        let x = currents()?;
        x.set_requires_grad(true)?;
        let truth = layer.forward(&x)?;
        let seed = Tensor::from_f32_values(
            (0..truth.numel()).map(|i| 0.1 * (i as f32).cos()).collect(),
            truth.shape(),
        )?;
        truth.backward_with_grad(&seed.data())?;
        let mut model = layer.accelerate(&gpu)?;
        let (xg, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
        let stats = gpu.transfer_stats();
        let dev = model.vjp(&[&xg], &[&dy])?;
        assert_eq!(gpu.transfer_stats().since(stats).downloaded_bytes, 0);
        close("gated outputs", &dev.outputs[0], &truth.data())?;
        close(
            "gated input",
            dev.inputs[0].as_ref().unwrap(),
            &x.grad().unwrap(),
        )?;
        assert_eq!(dev.parameters.len(), layer.parameters().len());
        for (p, grad) in layer.parameters().iter().zip(dev.parameters) {
            close("edge parameter", grad.as_ref().unwrap(), &p.grad().unwrap())?;
        }
        let logits = layer.cell().logits();
        let orig = logits.data();
        let mut opt = model.adam(AdamConfig::default())?;
        opt.step_gradients(&[&xg], &[&dy])?;
        opt.model().sync_to_cpu()?;
        assert_eq!(logits.data()[0], orig[0]);
        assert_ne!(logits.data(), orig);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn reused_topology_preserves_both_tapes_and_frozen_logits() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = SpikingLayer::sequence(topology(HhReadout::Voltage)?);
    layer.cell().logits().set_requires_grad(false)?;
    let graph = ForwardGraph::build(|g, x| {
        let y = g.apply(x, &layer)?;
        let z = g.add(x, x)?;
        let w = g.apply(z, &layer)?;
        g.add(y, w)
    })?;
    let x = currents()?;
    x.set_requires_grad(true)?;
    let y = graph.forward(&x)?;
    let seed = Tensor::full(&y.shape(), 0.01, DType::F32)?;
    y.backward_with_grad(&seed.data())?;
    let model = gpu.accelerate_graph(&graph)?;
    let grads = model.vjp(&[&gpu.upload(&x)?], &[&gpu.upload(&seed)?])?;
    close(
        "reused input",
        grads.inputs[0].as_ref().unwrap(),
        &x.grad().unwrap(),
    )?;
    assert_eq!(grads.parameters.len(), 4);
    assert!(grads.parameters[3].is_none());
    for (p, d) in layer.parameters().iter().zip(grads.parameters).take(3) {
        close("reused weight", d.as_ref().unwrap(), &p.grad().unwrap())?;
    }
    Ok(())
}
