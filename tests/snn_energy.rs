use xiyiml::{
    Result, Tensor,
    nn::{Conv2d, Conv2dConfig},
    random::Rng,
    snn::stats::{Signal, neuromc::*, spikesim::*},
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * (1. + b.abs()), "{a} != {b}");
}
fn layer() -> Conv2dConfig {
    Conv2dConfig {
        in_channels: 7,
        out_channels: 9,
        kernel_size: [3, 2],
        stride: [2, 1],
        padding: [1, 2],
        dilation: [1, 2],
        ..Default::default()
    }
}
fn input(kind: &str) -> Result<Tensor> {
    let mut x = (0..2 * 7 * 7 * 6)
        .map(|i| f64::from((i * 29 + 17) % 89 < 4))
        .collect::<Vec<_>>();
    match kind {
        "silent" => x.fill(0.),
        "analog" => x[0] = 0.1,
        "spikes" => {}
        _ => panic!(),
    }
    Tensor::new(x, [2, 7, 7, 6])
}
#[test]
fn spikesim_dense_sparse_and_analog_fallback_match_spikingjelly() -> Result<()> {
    let mut count = 0;
    for row in include_str!("fixtures/snn_energy.tsv").lines().take(6) {
        let mut parts = row.split('\t');
        let c = SpikeSimEnergyConfig {
            xbar_size: 3,
            activity: match parts.next().unwrap() {
                "event" => Activity::Event,
                "dense" => Activity::Dense,
                _ => panic!(),
            },
            device: match parts.next().unwrap() {
                "rram" => Device::Rram,
                "sram" => Device::Sram,
                _ => panic!(),
            },
            ..Default::default()
        };
        let kind = parts.next().unwrap();
        let x = input(kind)?;
        let stage = c.conv2d(&x, layer())?;
        assert_eq!(stage.output_shape, [2, 9, 4, 8]);
        assert_eq!(
            stage.event_calls,
            u64::from(c.activity == Activity::Event && kind != "analog")
        );
        assert_eq!(stage.input_tile_channels, [3, 3, 1]);
        let mut values = vec![stage.dense_pe_cycles];
        for v in [&stage.active, &stage.dense] {
            values.extend([v.patch_tiles, v.rows]);
            values.extend_from_slice(&v.rows_by_tile);
            values.push(v.output_tile_sites);
        }
        for v in values {
            assert_eq!(v, parts.next().unwrap().parse::<u64>().unwrap());
        }
        let e = &stage.energy;
        for v in [
            e.pe_cycle_pj,
            e.patch_control_pj,
            e.xbar_pj,
            e.neuron_pj,
            e.total_pj(),
        ] {
            close(v, parts.next().unwrap().parse().unwrap());
        }
        assert_eq!(parts.next(), None);
        count += 1;
    }
    assert_eq!(count, 6);
    Ok(())
}

#[test]
fn spikesim_aggregation_shape_rejection_and_reset() -> Result<()> {
    let config = SpikeSimEnergyConfig {
        xbar_size: 3,
        activity: Activity::Event,
        ..Default::default()
    };
    let mut profiler = SpikeSimEnergyProfiler::new(config)?;
    let conv = Conv2d::new(layer(), &mut Rng::new(12))?;
    let x = input("spikes")?;
    profiler.record("stem", &x, &conv)?;
    let total = profiler.totals().total_pj();
    profiler.record("stem", &x.reshape(&[1, 2, 7, 7, 6])?, &conv)?;
    assert_eq!(profiler.stages()["stem"].event_calls, 2);
    assert_eq!(profiler.stages()["stem"].active.rows, 148);
    assert!(profiler.record("stem", &x.narrow(0, 0, 1)?, &conv).is_err());
    close(profiler.totals().total_pj(), 2. * total);
    profiler.reset();
    assert!(profiler.stages().is_empty());
    close(profiler.totals().total_pj(), 0.);
    assert!(
        config
            .conv2d(
                &x,
                Conv2dConfig {
                    groups: 7,
                    ..layer()
                }
            )
            .is_err()
    );
    assert!(
        config
            .conv2d(
                &x,
                Conv2dConfig {
                    dilation: [usize::MAX; 2],
                    ..layer()
                }
            )
            .is_err()
    );
    assert!(
        SpikeSimEnergyConfig {
            xbar_size: 0,
            ..config
        }
        .validate()
        .is_err()
    );
    assert!(
        SpikeSimEnergyConfig {
            neuron_pj: f64::NAN,
            ..config
        }
        .validate()
        .is_err()
    );
    Ok(())
}

#[test]
fn neuromc_spikingjelly_memory_mapping_compute_and_optimizer() -> Result<()> {
    let g = Geometry {
        batch: 2,
        steps: 3,
        in_channels: 19,
        out_channels: 23,
        input: [6, 8],
        output: [4, 7],
        kernel: [3, 2],
    };
    let mut total = Estimate::default();
    let mut count = 0;
    for row in include_str!("fixtures/snn_energy.tsv").lines().skip(6) {
        let mut p = row.split('\t');
        let key = p.next().unwrap();
        let signal = if key.starts_with("ann") {
            Signal::Analog
        } else {
            Signal::Spikes
        };
        let phase = if key.ends_with("forward") {
            Phase::Forward
        } else {
            Phase::Backward
        };
        let estimate = match key {
            "with_sgforward" | "with_sgbackward" => Geometry {
                input: g.output,
                ..g
            }
            .soma(phase)?,
            "with_bnforward" | "with_bnbackward" => Geometry {
                input: g.output,
                ..g
            }
            .batch_norm(phase)?,
            "adam000" => Estimate::optimizer(Update::Adam, 17, 71)?,
            "adamw000" => Estimate::optimizer(Update::AdamW, 17, 71)?,
            name if name.starts_with("sgd") => {
                let flags = name.as_bytes();
                Estimate::optimizer(
                    Update::Sgd {
                        momentum: flags[3] == b'1',
                        weight_decay: flags[4] == b'1',
                        momentum_buffer: flags[5] == b'1',
                    },
                    17,
                    71,
                )?
            }
            name => {
                let pass = match &name[..name.len() - 1] {
                    "fp_soma" | "ann_fe" => SynapsePass::Forward {
                        reuse_weights: name.ends_with('1'),
                    },
                    "ann_be" | "bp_grad" => SynapsePass::InputGradient,
                    "wg" | "ann_we" => SynapsePass::WeightGradient,
                    _ => panic!("unknown fixture {name}"),
                };
                g.synapse(pass, signal)?
            }
        };
        for v in [
            estimate.mac,
            estimate.mux,
            estimate.add,
            estimate.mul,
            estimate.compare,
            estimate.sqrt,
        ] {
            assert_eq!(v, p.next().unwrap().parse::<u64>().unwrap(), "{key}");
        }
        close(estimate.mac_pj, p.next().unwrap().parse().unwrap());
        close(estimate.primitive_pj(), p.next().unwrap().parse().unwrap());
        for level in [estimate.registers, estimate.sram] {
            for access in [
                level.read_high_to_low,
                level.write_high_to_low,
                level.read_low_to_high,
                level.write_low_to_high,
            ] {
                assert_eq!(
                    access.bits,
                    p.next().unwrap().parse::<u64>().unwrap(),
                    "{key}"
                );
                close(access.energy_pj, p.next().unwrap().parse().unwrap());
            }
        }
        assert_eq!(p.next(), None);
        let next = total.total_pj() + estimate.total_pj();
        total.accumulate(estimate)?;
        close(total.total_pj(), next);
        count += 1;
    }
    assert_eq!(count, 21);
    Ok(())
}

#[test]
fn neuromc_overflow_and_sram_reuse_capacity() -> Result<()> {
    let g = Geometry::linear(1, 1, 1024, 1024);
    let cost = |g: Geometry, reuse_weights| {
        g.synapse(SynapsePass::Forward { reuse_weights }, Signal::Spikes)
    };
    assert_eq!(cost(g, true)?, cost(g, false)?);
    let tiny = Geometry::linear(2, 3, 2, 3);
    assert!(cost(tiny, true)?.total_pj() < cost(tiny, false)?.total_pj());
    assert!(cost(Geometry::linear(2, u64::MAX, 3, 4), true).is_err());
    assert!(cost(Geometry::linear(2, 0, 3, 4), false).is_err());
    assert!(Estimate::optimizer(Update::AdamW, 0, u64::MAX).is_err());
    assert!(
        Estimate::optimizer(
            Update::Sgd {
                momentum: false,
                weight_decay: true,
                momentum_buffer: true
            },
            0,
            100
        )
        .is_err()
    );
    let mut total = Estimate {
        add: u64::MAX,
        ..Default::default()
    };
    let before = total;
    assert!(total.accumulate(tiny.soma(Phase::Backward)?).is_err());
    assert_eq!(total, before);
    Ok(())
}
