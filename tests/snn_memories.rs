use std::cell::Cell;
use xiyiml::{
    Error, Result, Tensor,
    nn::{self, Module, Sequential, StepMode, TemporalMemory},
    random::{Rng, RngState},
    snn::{
        Neuron, NeuronConfig, Reset, SpikingLayer, Surrogate,
        base::MemoryModule,
        functional::{
            detach_net, extract_memories, load_memories, memories, named_memories, reset_net,
            to_functional_forward, try_set_step_mode, with_memories,
        },
        layer::{Delay, Dropout},
        monitor::Monitor,
        rnn::{RnnConfig, RnnKind, SpikingRnn},
        temporal::{GateConfig, GatedLif, Psn},
    },
};

fn row(key: &str) -> Vec<f64> {
    let line = include_str!("fixtures/snn_memories.tsv")
        .lines()
        .find_map(|s| s.strip_prefix(&format!("{key}\t")))
        .unwrap();
    line.split(',').map(|v| v.parse().unwrap()).collect()
}
fn check(x: &Tensor, key: &str) {
    let expected = row(key);
    assert_eq!(expected.len(), x.numel());
    for (a, b) in x.data().iter().zip(expected) {
        assert!((a - b).abs() < 1e-12, "{key} {a} vs {b}");
    }
}

#[test]
fn interleaved_streams_reproduce_spikingjelly_states_and_bptt() -> Result<()> {
    let cfg = NeuronConfig {
        reset: Reset::Soft,
        surrogate: Surrogate::Sigmoid { alpha: 3. },
        ..Default::default()
    };
    let mut net = Sequential::new()
        .add(SpikingLayer::sequence(Neuron::integrate_and_fire(cfg)?))
        .add(Sequential::new().add(SpikingLayer::sequence(Neuron::lif(
            2.,
            true,
            NeuronConfig {
                threshold: 0.7,
                ..cfg
            },
        )?)));
    try_set_step_mode(&mut net, StepMode::Single)?;
    let x = Tensor::parameter(row("input"), [8, 1, 2])?;
    let initial = extract_memories(&net)?;
    let names: Vec<_> = named_memories(&net)?.into_iter().map(|(k, _)| k).collect();
    assert_eq!(names, ["0.v", "1.0.v"]);
    let forward = to_functional_forward(&net);
    let mut states = [initial.clone(), initial];
    let mut y = Vec::new();
    for (i, frame) in x.unbind(0)?.iter().enumerate() {
        let (spikes, next) = forward(frame, &states[i % 2])?;
        y.push(spikes);
        states[i % 2] = next;
    }
    assert!(
        memories(&net)?
            .iter()
            .all(|m| m.get::<Option<Tensor>>().unwrap().is_none())
    );
    let y = Tensor::concat(&y, 0)?;
    let voltages: Vec<_> = states
        .iter()
        .flat_map(|s| s.values())
        .map(|m| m.get::<Option<Tensor>>().unwrap().clone().unwrap())
        .collect();
    let v = Tensor::concat(&voltages, 0)?;
    check(&y, "output");
    check(&v, "final");
    y.sum()?.add(&v.square()?.sum()?)?.backward()?;
    check(&Tensor::new(x.grad().unwrap(), x.shape())?, "grad");
    load_memories(&net, &states[1])?;
    detach_net(&net)?;
    let v = extract_memories(&net)?;
    assert!(
        !v.get::<Option<Tensor>>("0.v")
            .unwrap()
            .as_ref()
            .unwrap()
            .requires_grad()
    );
    assert!(
        states[1]
            .get::<Option<Tensor>>("0.v")
            .unwrap()
            .as_ref()
            .unwrap()
            .requires_grad()
    );
    Ok(())
}

#[derive(Debug)]
struct Accumulator(MemoryModule);
impl Module for Accumulator {
    fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
        Some(&self.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.add(&self.0.get("sum")?.unwrap())?;
        self.0.set("sum", Some(y.clone()))?;
        Ok(y)
    }
}

#[test]
fn named_registration_schema_and_unwind_restore_the_live_stream() -> Result<()> {
    let mut bank = MemoryModule::new();
    bank.register_memory("sum", Some(Tensor::scalar(0.)))?;
    assert!(bank.register_memory("sum", None).is_err());
    assert!(bank.register_memory("a.b", None).is_err());
    assert!(bank.set("other", None).is_err());
    let mut net = Accumulator(bank);
    let state = extract_memories(&net)?;
    net.forward(&Tensor::scalar(3.))?;
    let fail = with_memories(&net, &state, || -> Result<()> {
        net.forward(&Tensor::scalar(25.))?;
        Err(Error::InvalidArgument("abort".into()))
    });
    assert!(fail.is_err());
    let abort = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = with_memories(&net, &state, || -> Result<()> {
            net.forward(&Tensor::scalar(9.))?;
            panic!("unwind");
        });
    }));
    assert!(abort.is_err());
    assert_eq!(net.0.get("sum")?.unwrap().item()?, 3.);
    assert!(load_memories(&net, &extract_memories(&Delay::new(1))?).is_err());
    assert!(load_memories(&net, &extract_memories(&nn::Relu)?).is_err());
    assert_eq!(net.0.get("sum")?.unwrap().item()?, 3.);
    net.0.set_reset_value("sum", Some(Tensor::scalar(8.)))?;
    reset_net(&net);
    assert_eq!(net.0.get("sum")?.unwrap().item()?, 8.);
    Ok(())
}

#[test]
fn restore_keeps_both_errors_and_restores_temporal_slots_once() -> Result<()> {
    #[derive(Debug)]
    struct FailingRng {
        memory: MemoryModule,
        calls: Cell<usize>,
        fail_install: bool,
    }
    impl Module for FailingRng {
        fn temporal_memory(&self) -> Option<&dyn TemporalMemory> {
            Some(&self.memory)
        }
        fn parameters(&self) -> Vec<Tensor> {
            vec![]
        }
        fn rng_states(&self) -> Vec<(String, RngState)> {
            vec![("generator".into(), Rng::new(7).snapshot())]
        }
        fn load_rng_states(&self, _: &[(String, RngState)]) -> Result<()> {
            self.calls.set(self.calls.get() + 1);
            self.memory.set("sum", Some(Tensor::scalar(-1.)))?;
            if self.calls.get() > 1 {
                Err(Error::InvalidArgument("rollback failed".into()))
            } else if self.fail_install {
                Err(Error::InvalidArgument("install failed".into()))
            } else {
                Ok(())
            }
        }
    }

    for fail_install in [true, false] {
        let mut memory = MemoryModule::new();
        memory.register_memory("sum", Some(Tensor::scalar(2.)))?;
        let net = FailingRng {
            memory,
            calls: Cell::new(0),
            fail_install,
        };
        let state = extract_memories(&net)?;
        net.memory.set("sum", Some(Tensor::scalar(3.)))?;
        let error = if fail_install {
            load_memories(&net, &state).unwrap_err()
        } else {
            with_memories(&net, &state, || -> Result<()> {
                assert_eq!(net.memory.get("sum")?.unwrap().item()?, 2.);
                Err(Error::Autograd("callback failed".into()))
            })
            .unwrap_err()
        };
        let message = error.to_string();
        assert!(message.contains(if fail_install {
            "install failed"
        } else {
            "callback failed"
        }));
        assert!(message.contains("rollback failed"));
        assert_eq!(net.calls.get(), 2);
        assert_eq!(net.memory.get("sum")?.unwrap().item()?, 3.);
    }
    Ok(())
}

#[test]
fn dropout_restores_cached_mask_and_generator_for_each_stream() -> Result<()> {
    let mut model = Dropout::new(0.5, 42)?;
    try_set_step_mode(&mut model, StepMode::Single)?;
    let seed = model.rng_states();
    let original = extract_memories(&model)?;
    let x = Tensor::ones(&[3, 32])?;
    let (first, after) = to_functional_forward(&model)(&x, &original)?;
    assert_eq!(seed, model.rng_states());
    assert!(model.mask().is_none());
    let live = model.forward(&x)?;
    let advanced = model.rng_states();
    assert_ne!(advanced, seed);
    assert_eq!(first.data(), live.data());
    let (again, _) = to_functional_forward(&model)(&x, &after)?;
    assert_eq!(again.data(), first.data());
    assert_eq!(advanced, model.rng_states());
    assert_eq!(model.mask().unwrap().data(), first.data());
    Ok(())
}

#[test]
fn recurrent_and_gated_streams_resume_through_monitor_and_residual() -> Result<()> {
    let x = Tensor::parameter((0..24).map(|v| v as f64 / 21.).collect(), [4, 2, 3])?;
    let mut rng = Rng::new(19);
    let monitor = Monitor::new(8)?;
    let mut layers: Vec<Box<dyn Module>> = vec![
        Box::new(GatedLif::new(4, GateConfig::default(), &mut rng)?),
        Box::new(SpikingRnn::new(
            RnnKind::Lstm,
            3,
            3,
            Default::default(),
            &mut rng,
        )?),
        Box::new(nn::Residual {
            branch: monitor.wrap("delayed", Delay::new(1)),
        }),
        Box::new(SpikingLayer::sequence(SpikingRnn::new(
            RnnKind::Gru,
            3,
            3,
            Default::default(),
            &mut rng,
        )?)),
    ];
    for net in &mut layers {
        let expected = net.forward(&x.transpose(0, 1)?)?.transpose(0, 1)?;
        try_set_step_mode(&mut **net, StepMode::Single)?;
        let first = net.forward(&x.select(0, 0)?)?;
        let state = extract_memories(&**net)?;
        assert_eq!(state.len(), 1);
        reset_net(&**net);
        load_memories(&**net, &state)?;
        let mut frames = vec![first];
        for i in 1..4 {
            frames.push(net.forward(&x.select(0, i)?)?);
        }
        let y = Tensor::stack(&frames, 0)?;
        assert_eq!(y.data(), expected.data());
        let dx = |a: &Tensor| a.sum()?.gradients(std::slice::from_ref(&x), None, false);
        for (a, b) in dx(&y)?[0].data().iter().zip(dx(&expected)?[0].data()) {
            assert!((a - b).abs() < 1e-10);
        }
    }
    assert!(!monitor.is_empty());
    Ok(())
}

#[test]
fn checked_layout_switch_rejects_noncausal_subtrees_without_side_effects() -> Result<()> {
    let mut rng = Rng::new(2);
    let mut net = Sequential::new().add(Delay::new(1)).add(SpikingRnn::new(
        RnnKind::Gru,
        2,
        2,
        RnnConfig {
            bidirectional: true,
            ..Default::default()
        },
        &mut rng,
    )?);
    assert!(try_set_step_mode(&mut net, StepMode::Single).is_err());
    assert_eq!(
        net.get_as::<Delay>(0).unwrap().step_mode(),
        Some(StepMode::BatchFirst)
    );
    let mut psn = Psn::new(4, Surrogate::Sigmoid { alpha: 4. }, &mut rng)?;
    assert!(try_set_step_mode(&mut psn, StepMode::Single).is_err());
    try_set_step_mode(&mut psn, StepMode::TimeLast)?;
    assert_eq!(psn.forward(&Tensor::ones(&[2, 3, 4])?)?.shape(), [2, 3, 4]);
    Ok(())
}
