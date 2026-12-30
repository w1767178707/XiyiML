use xiyiml::{
    Result, Tensor,
    nn::{ConfiguredConvOptions, ConvNdConfig, ConvPadding, ConvPaddingMode},
    snn::plasticity::{LearningRule, Stdp, StdpConfig},
};
use xiyiml_gpu::{Gpu, GpuConvNd, GpuStdp, GpuStdpConfig, GpuTensor, TransferStats};

fn close(g: &GpuTensor, x: &Tensor) -> Result<()> {
    let val = g.to_cpu()?;
    assert_eq!(val.shape(), x.shape());
    for (a, b) in val.data().iter().zip(x.data()) {
        assert!((*a - b).abs() < 2e-5 * (1. + b.abs()), "{a} != {b}");
    }
    Ok(())
}

fn conv_case<const D: usize>(
    gpu: &Gpu,
    kernel: [usize; D],
    input: [usize; D],
    output: [usize; D],
    options: ConfiguredConvOptions<D>,
) -> Result<()> {
    let spikes = |shape: Vec<usize>, seed: usize| {
        Tensor::from_f32_values(
            (0..shape.iter().product::<usize>())
                .map(|i| f32::from((i * seed + i / 11) % 23 < 5))
                .collect(),
            shape,
        )
    };
    let x = spikes([&[4, 2, 4][..], &input].concat(), 13)?;
    let y = spikes([&[4, 2, 4][..], &output].concat(), 17)?;
    let w_shape = [&[4, 2][..], &kernel].concat();
    let reward = Tensor::from_f32_values(vec![1., -0.25, 0., 1., 0.5, 1., -0.5, 0.], vec![4, 2])?;
    let gx = gpu.upload(&x)?;
    let gy = gpu.upload(&y)?;
    let gr = gpu.upload(&reward)?;
    for rule in [
        LearningRule::Stdp,
        LearningRule::Mstdp,
        LearningRule::Mstdpet { tau_trace: 3. },
    ] {
        let w = Tensor::from_f32_values(vec![0.25; w_shape.iter().product()], w_shape.clone())?;
        let mut cpu = Stdp::conv(
            &w,
            options,
            StdpConfig {
                rule,
                f_pre: |w| w * 0.25,
                f_post: |w| 1. - w,
                ..Default::default()
            },
        )?;
        let mut dev = GpuStdp::conv(
            &gpu.upload(&w)?,
            options,
            GpuStdpConfig {
                rule,
                f_pre: [0.25, 0.],
                f_post: [-1., 1.],
                ..Default::default()
            },
        )?;
        let modulated = rule != LearningRule::Stdp;
        for _ in 0..2 {
            let expected = cpu.train_sequence(&x, &y, modulated.then_some(&reward), 0.0005)?;
            let start = gpu.transfer_stats();
            let delta = dev.train_sequence(&gx, &gy, modulated.then_some(&gr), 0.0005)?;
            assert_eq!(
                gpu.transfer_stats().since(start),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&delta, &expected)?;
            close(dev.weight(), cpu.weight())?;
            let a = cpu.state().unwrap();
            let b = dev.state().unwrap();
            close(&b.trace_pre, &a.trace_pre)?;
            close(&b.trace_post, &a.trace_post)?;
            if modulated {
                close(
                    b.eligibility.as_ref().unwrap(),
                    a.eligibility.as_ref().unwrap(),
                )?;
            }
            if let Some(t) = &a.trace_e {
                close(b.trace_e.as_ref().unwrap(), t)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn convolution_learning_matches_cpu_across_axes_and_padding_modes() -> Result<()> {
    let gpu = Gpu::new()?;
    conv_case(
        &gpu,
        [4],
        [12],
        [3],
        ConfiguredConvOptions {
            stride: [2],
            dilation: [2],
            groups: 2,
            ..Default::default()
        },
    )?;
    for padding_mode in [
        ConvPaddingMode::Zeros,
        ConvPaddingMode::Reflect,
        ConvPaddingMode::Replicate,
        ConvPaddingMode::Circular,
    ] {
        conv_case(
            &gpu,
            [2, 3],
            [7, 9],
            [4, 8],
            ConfiguredConvOptions {
                stride: [2, 1],
                dilation: [1, 2],
                groups: 2,
                padding: ConvPadding::Explicit([[1, 0], [1, 2]]),
                padding_mode,
            },
        )?;
    }
    conv_case(
        &gpu,
        [2, 2, 3],
        [4, 6, 7],
        [4, 6, 7],
        ConfiguredConvOptions {
            groups: 2,
            padding: ConvPadding::Same,
            ..Default::default()
        },
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn dense_learning_matches_cpu_across_sequences() -> Result<()> {
    let gpu = Gpu::new()?;
    let tensor = Tensor::from_f32_values;
    let x = tensor(
        vec![
            1., 0., 0., 0., 1., 0., 1., 0., 1., 1., 0., 0., 0., 0., 1., 1., 1., 1., 0., 1., 0., 0.,
            0., 0.,
        ],
        vec![4, 2, 3],
    )?;
    let y = tensor(
        vec![
            0., 1., 0., 0., 1., 0., 1., 1., 0., 0., 1., 0., 0., 1., 0., 1.,
        ],
        vec![4, 2, 2],
    )?;
    let reward = tensor(vec![1., 0., -0.5, 1., 0.5, 0., 1., -1.], vec![4, 2])?;
    let gx = gpu.upload(&x)?;
    let gy = gpu.upload(&y)?;
    for rule in [
        LearningRule::Stdp,
        LearningRule::Mstdp,
        LearningRule::Mstdpet { tau_trace: 3. },
    ] {
        let w = tensor(vec![0.1, -0.4, 0.2, 0.3, 0.6, 0.9], vec![2, 3])?;
        let mut cpu = Stdp::linear(
            &w,
            StdpConfig {
                rule,
                tau_pre: 2.5,
                tau_post: 3.,
                f_pre: |w| w * 0.25,
                f_post: |w| 1. - w,
            },
        )?;
        let mut dev = GpuStdp::linear(
            &gpu.upload(&w)?,
            GpuStdpConfig {
                rule,
                tau_pre: 2.5,
                tau_post: 3.,
                f_pre: [0.25, 0.],
                f_post: [-1., 1.],
            },
        )?;
        let r = (rule != LearningRule::Stdp).then_some(&reward);
        let gr = r.map(|v| gpu.upload(v)).transpose()?;
        for _ in 0..3 {
            let expected = cpu.train_sequence(&x, &y, r, 0.02)?;
            let start = gpu.transfer_stats();
            let delta = dev.train_sequence(&gx, &gy, gr.as_ref(), 0.02)?;
            assert_eq!(
                gpu.transfer_stats().since(start),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&delta, &expected)?;
            close(dev.weight(), cpu.weight())?;
            let a = cpu.state().unwrap();
            let b = dev.state().unwrap();
            close(&b.trace_pre, &a.trace_pre)?;
            close(&b.trace_post, &a.trace_post)?;
            for (u, v) in [(&b.eligibility, &a.eligibility), (&b.trace_e, &a.trace_e)] {
                assert_eq!(u.is_some(), v.is_some());
                if let (Some(u), Some(v)) = (u, v) {
                    close(u, v)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn online_credit_reward_broadcast_and_validation() -> Result<()> {
    let gpu = Gpu::new()?;
    let w = Tensor::from_f32_values(vec![0.5; 4], vec![2, 2])?;
    let x = Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?;
    let y = Tensor::from_f32_values(vec![0., 1., 1., 0.], vec![2, 2])?;
    let gx = gpu.upload(&x)?;
    let gy = gpu.upload(&y)?;
    let rule = LearningRule::Mstdp;
    let mut cpu = Stdp::linear(
        &w,
        StdpConfig {
            rule,
            ..Default::default()
        },
    )?;
    let mut dev = GpuStdp::linear(
        &gpu.upload(&w)?,
        GpuStdpConfig {
            rule,
            ..Default::default()
        },
    )?;
    assert!(dev.train_step(&gx, &gy, None, 1.).is_err());
    assert!(dev.train_step(&gx, &gy, Some(&gx), 1.).is_err());
    assert!(dev.state().is_none());
    for (i, shape) in [vec![], vec![1], vec![2], vec![1, 1], vec![1, 2]]
        .into_iter()
        .enumerate()
    {
        let r = Tensor::from_f32_values(vec![0.25; shape.iter().product()], shape)?;
        let gr = gpu.upload(&r)?;
        let (a, b, c, d) = if i % 2 == 0 {
            (&x, &gy, &gx, &y)
        } else {
            (&y, &gx, &gy, &x)
        };
        let expected = cpu.train_step(a, d, Some(&r), 0.01)?;
        close(&dev.train_step(c, b, Some(&gr), 0.01)?, &expected)?;
        close(dev.weight(), cpu.weight())?;
    }
    dev.reset();
    assert!(dev.state().is_none());
    close(dev.weight(), cpu.weight())?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn convolution_online_steps_and_layer_validation() -> Result<()> {
    let gpu = Gpu::new()?;
    let w = Tensor::from_f32_values(vec![0.25; 6], vec![2, 1, 3])?;
    let x = Tensor::from_f32_values(vec![1., 0., 0., 1., 0., 1., 1., 0.], vec![1, 2, 4])?;
    let y = Tensor::from_f32_values(vec![0., 1., 0., 1., 1., 0., 0., 1.], vec![1, 2, 4])?;
    let (gw, gx, gy) = (gpu.upload(&w)?, gpu.upload(&x)?, gpu.upload(&y)?);
    let mut cfg = ConvNdConfig::new(2, 2, [3]);
    cfg.bias = false;
    cfg.groups = 2;
    cfg.padding = vec![1];
    let layer = GpuConvNd::from_tensors(&cfg, gw.clone(), None)?;
    let start = gpu.transfer_stats();
    let mut dev = GpuStdp::from_conv(&layer, Default::default())?;
    let opts = ConfiguredConvOptions {
        padding: ConvPadding::Symmetric([1]),
        groups: 2,
        ..Default::default()
    };
    let mut cpu = Stdp::conv(&w, opts, Default::default())?;
    assert!(
        GpuStdp::conv(
            &gw,
            ConfiguredConvOptions { groups: 3, ..opts },
            Default::default()
        )
        .is_err()
    );
    assert!(
        dev.single_step(&gx, &gy.reshape(&[1, 2, 2, 2])?, None)
            .is_err()
    );
    assert!(
        dev.single_step(&gx, &gy.reshape(&[2, 2, 2])?, None)
            .is_err()
    );
    assert!(dev.state().is_none());
    assert_eq!(gpu.transfer_stats().since(start), TransferStats::default());
    let (_, s) = dev.single_step_with_state(&gx, &gy, None, None)?;
    assert!(dev.state().is_none());
    close(
        &dev.single_step(&gx, &gy, None)?,
        &cpu.single_step(&x, &y, None)?,
    )?;
    let expected = cpu.train_step(&y, &x, None, 0.125)?;
    close(
        &dev.single_step_with_state(&gy, &gx, None, Some(&s))?.0,
        &expected,
    )?;
    close(&dev.train_step(&gy, &gx, None, 0.125)?, &expected)?;
    close(dev.weight(), cpu.weight())?;
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn nonlinear_modulation_stays_resident_for_dense_and_shared_synapses() -> Result<()> {
    let gpu = Gpu::new()?;
    for is_conv in [false, true] {
        for rule in [
            LearningRule::Stdp,
            LearningRule::Mstdp,
            LearningRule::Mstdpet { tau_trace: 3. },
        ] {
            let mut shape = vec![3, 1, 2];
            let mut weights = vec![2, 2];
            if is_conv {
                shape.push(1);
                weights.push(1);
            }
            let x = Tensor::from_f32_values(vec![1., 0., 0., 1., 1., 1.], shape.clone())?;
            let y = Tensor::from_f32_values(vec![0., 1., 1., 0., 0., 1.], shape)?;
            let w = Tensor::from_f32_values(vec![0.25, 0.5, 0.75, 1.], weights)?;
            let r = Tensor::from_f32_values(vec![1., -0.5, 0.25], vec![3, 1])?;
            let (gx, gy, gw, gr) = (
                gpu.upload(&x)?,
                gpu.upload(&y)?,
                gpu.upload(&w)?,
                gpu.upload(&r)?,
            );
            let cfg = StdpConfig {
                rule,
                ..Default::default()
            };
            let device = GpuStdpConfig {
                rule,
                ..Default::default()
            };
            let opts = ConfiguredConvOptions::<1>::default();
            let mut cpu = if is_conv {
                Stdp::conv(&w, opts, cfg)?
            } else {
                Stdp::linear(&w, cfg)?
            }
            .with_modulation(|w| Ok((w.square()?, w.mean_dim(1, true)?)));
            let mut dev = if is_conv {
                GpuStdp::conv(&gw, opts, device)?
            } else {
                GpuStdp::linear(&gw, device)?
            }
            .with_modulation(|w| Ok((w.square()?, w.mean_dim(1, true)?)));
            for _ in 0..2 {
                let rewards = rule != LearningRule::Stdp;
                let expected = cpu.train_sequence(&x, &y, rewards.then_some(&r), 0.03125)?;
                let before = gpu.transfer_stats();
                let actual = dev.train_sequence(&gx, &gy, rewards.then_some(&gr), 0.03125)?;
                assert_eq!(
                    gpu.transfer_stats().since(before),
                    TransferStats {
                        submissions: 1,
                        ..Default::default()
                    }
                );
                close(&actual, &expected)?;
                close(dev.weight(), cpu.weight())?;
            }
        }
    }
    Ok(())
}
