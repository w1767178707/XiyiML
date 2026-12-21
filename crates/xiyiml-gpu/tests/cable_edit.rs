use xiyiml::{
    DType, Result, Tensor,
    nn::{Module, StepMode},
    optim::AdamConfig,
    snn::{HhCable, HhCableEditor, HhConfig, HhMorphology, HhSynapse, SpikingLayer},
};
use xiyiml_gpu::{Device, Gpu};

fn layer(dtype: DType, mixed: bool, rate: bool) -> Result<SpikingLayer<HhCable>> {
    let mut m = HhMorphology::new();
    m.soma(18.)?;
    m.dendrite(0, 22., 1.3, 110.)?;
    m.dendrite(0, 14., 2.1, 100.)?;
    let cell = HhCable::new(m, HhConfig::default(), dtype)?
        .with_gpu_f64(mixed)
        .with_trainable_geometry()?
        .with_synapses(vec![HhSynapse {
            v_half: -63.,
            tau: 0.5,
            ..HhSynapse::excitatory(2, 0, 0.1)
        }])?;
    cell.synapse_log_gains().unwrap().set_requires_grad(false)?;
    let mut layer = if rate {
        SpikingLayer::rate(cell)
    } else {
        SpikingLayer::sequence(cell)
    };
    layer.set_step_mode(if rate {
        StepMode::TimeLast
    } else {
        StepMode::TimeMajor
    });
    Ok(layer)
}

fn reshape(tree: &mut HhCableEditor, phase: usize) -> Result<()> {
    match phase {
        0 => {
            tree.remove_compartment(1)?;
            tree.branch(0, 25., 1.5, 100., 2)?;
            tree.add_synapse(HhSynapse::excitatory(0, 2, 0.2))?;
        }
        1 => {
            tree.remove_synapse(0)?;
            tree.remove_synapse(0)?;
        }
        2 => {
            tree.remove_subtree(2)?;
            tree.add_synapse(HhSynapse::excitatory(1, 0, 0.3))?;
        }
        _ => tree.reparent(1, None)?,
    }
    Ok(())
}

fn equal(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    assert_eq!(x.dtype(), y.dtype());
    assert_eq!(x.data(), y.data());
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn edits_match_manual_rebind_without_readback() -> Result<()> {
    let gpu = Gpu::new()?;
    for (dtype, mixed) in [(DType::F32, false), (DType::F64, false), (DType::F32, true)] {
        if !gpu.supports_cable_f64() && (dtype == DType::F64 || mixed) {
            continue;
        }
        let (mut a, mut b) = (layer(dtype, mixed, false)?, layer(dtype, mixed, false)?);
        let config = AdamConfig {
            amsgrad: true,
            learning_rate: 0.0002,
            decoupled_weight_decay: true,
            weight_decay: 0.001,
            ..Default::default()
        };
        let mut x = Tensor::new_with_dtype(
            (0..24).map(|i| 2.123456789 + (i % 11) as f64).collect(),
            [4, 2, 3],
            dtype,
        )?;
        let mut live = gpu.editable_hh(&mut a, config.clone())?;
        assert_eq!(live.is_gpu_f64(), dtype == DType::F64);
        let mut snapshot = {
            let mut run = Device::Gpu(&gpu).bind(&b)?;
            let mut manual = run.adam(config)?;
            assert!(live.train_mse_steps(&x, &x, 0).is_err());
            let before = gpu.transfer_stats();
            let losses = live.train_mse_steps(&x, &x, 3)?;
            let transfers = gpu.transfer_stats().since(before);
            assert_eq!(losses.len(), 3);
            if dtype == DType::F32 {
                assert_eq!((transfers.waits, transfers.downloaded_bytes), (1, 12));
            }
            println!("{dtype:?} mixed={mixed} 3_steps={transfers:?}");
            for actual in losses {
                assert_eq!(actual, manual.train_mse_batch(&x, &x)?);
            }
            for _ in 0..2 {
                assert_eq!(
                    live.train_mse_batch(&x, &x)?,
                    manual.train_mse_batch(&x, &x)?
                );
            }
            manual.set_learning_rate(0.0001)?;
            live.set_learning_rate(0.0001)?;
            manual.snapshot_hh_adam()?
        };
        let (_, mut state) = live.multi_step_with_state(&x, None)?;
        for phase in 0..4 {
            let before = gpu.transfer_stats();
            let (map, input, initial) =
                live.edit_window(&x, Some(&state), |draft| reshape(draft, phase))?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.downloaded_bytes, stats.waits), (0, 0));
            assert_eq!(stats.submissions, u64::from(!map.preserves_layout()));
            assert_eq!(live.config().learning_rate, 0.0001);
            let reference = b.cell_mut().edit_topology(|draft| reshape(draft, phase))?;
            assert_eq!(map.compartments(), reference.compartments());
            assert_eq!(map.synapses(), reference.synapses());
            assert_eq!(live.compartments(), b.cell().morphology().len());
            assert_eq!(live.state_width(), b.cell().state_width());
            equal(&input, &reference.remap_input(&x)?);
            equal(initial.as_ref().unwrap(), &reference.remap_state(&state)?);
            x = input;
            let before = gpu.transfer_stats();
            let mut run = Device::Gpu(&gpu).bind(&b)?;
            let rebind = gpu.transfer_stats().since(before);
            assert!(stats.uploaded_bytes < rebind.uploaded_bytes);
            println!("{dtype:?} mixed={mixed} phase={phase} edit={stats:?} rebind={rebind:?}");
            let mut manual = run.resume_hh_adam(&reference, &snapshot)?;
            equal(&live.predict(&x)?, &manual.predict(&x)?);
            assert_eq!(
                live.train_mse_batch(&x, &x)?,
                manual.train_mse_batch(&x, &x)?
            );
            live.step_gradients(&x, &x)?;
            manual.step_gradients(&[&x], &[&x])?;
            assert_eq!(live.steps(), manual.steps());
            snapshot = manual.snapshot_hh_adam()?;
            state = live.multi_step_with_state(&x, initial.as_ref())?.1;
        }
        live.sync_to_cpu()?;
        drop(live);
        for (p, q) in a.parameters().iter().zip(b.parameters()) {
            equal(p, &q);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn invalid_edits_leave_rate_session_usable() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F32, DType::F64] {
        if dtype == DType::F64 && !gpu.supports_cable_f64() {
            continue;
        }
        let mut model = layer(dtype, false, true)?;
        let x = Tensor::full(&[2, 3, 6], 2., dtype)?;
        let target = Tensor::full(&[2, 3], -64., dtype)?;
        let mut live = gpu.editable_hh(&mut model, AdamConfig::default())?;
        live.train_mse_batch(&x, &target)?;
        let before = live.predict(&x)?;
        assert!(live.edit_topology(|t| t.remove_subtree(0)).is_err());
        assert!(live.edit_window(&x, None, |t| reshape(t, 0)).is_err());
        assert!(
            live.edit_window(&x.movedim(&[-1], &[0])?, Some(&target), |t| reshape(t, 0))
                .is_err()
        );
        assert_eq!(
            (live.steps(), live.compartments(), live.state_width()),
            (1, 3, 13)
        );
        equal(&live.predict(&x)?, &before);
        assert!(live.edit_batch(&x, &x, |t| reshape(t, 0)).is_err());
        let (map, x, target) = live.edit_batch(&x, &target, |t| reshape(t, 0))?;
        assert_eq!(map.compartments(), [Some(0), Some(2), None, None]);
        assert_eq!(x.shape(), [2, 4, 6]);
        assert_eq!(target.shape(), [2, 4]);
        assert!(live.train_mse_batch(&x, &target)?.is_finite());
        assert_eq!(live.steps(), 2);
        live.sync_to_cpu()?;
        drop(live);
        model.set_step_mode(StepMode::Single);
        assert!(gpu.editable_hh(&mut model, AdamConfig::default()).is_err());
    }
    Ok(())
}
