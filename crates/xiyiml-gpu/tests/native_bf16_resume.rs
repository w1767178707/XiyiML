//! Real CUDA worker tests. All expected values for the small integer cases
//! are exactly representable in BF16, including intermediate adjoints.
use std::{env, path::PathBuf};
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module},
    random::Rng,
};
use xiyiml_gpu::{
    NativeBf16Layer as Layer, NativeBf16Model as Model, NativeBf16Optimizer as Optim,
};

fn worker() -> PathBuf {
    env::var_os("XIYIML_BF16_WORKER")
        .expect("set XIYIML_BF16_WORKER")
        .into()
}
fn full(shape: &[usize], v: f64) -> Result<Tensor> {
    Tensor::full(shape, v, DType::F32)
}
fn grouped(channels: usize, groups: usize, k: usize) -> Result<nn::Conv2d> {
    let layer = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: channels,
            out_channels: 4,
            groups,
            kernel_size: [k, k],
            ..Default::default()
        },
        &mut Rng::new(7),
    )?;
    layer.to_dtype(DType::F32)?;
    layer
        .weight
        .assign(&vec![1.; 4 * channels / groups * k * k])?;
    layer.bias.as_ref().unwrap().assign(&[0.; 4])?;
    Ok(layer)
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn grouped_convolution_keeps_gradients_within_channels() -> Result<()> {
    let conv = grouped(6, 2, 1)?;
    let mut m = Model::new(worker(), &conv)?;
    let x = Tensor::from_f32_values(vec![1., 2., 3., 4., 5., 6.], vec![1, 6, 1, 1])?;
    m.bind(&x, &full(&[1, 4, 1, 1], 0.)?)?;
    let p = m.gradients()?;
    assert_eq!(p.output.data(), [6., 6., 15., 15.]);
    assert_eq!(p.input_gradient.data(), [6., 6., 6., 15., 15., 15.]);
    let grad = &p.parameter_gradients[0];
    assert_eq!(grad.weight.shape(), [4, 3, 1, 1]);
    assert_eq!(
        grad.weight.data(),
        [3., 6., 9., 3., 6., 9., 30., 37.5, 45., 30., 37.5, 45.]
    );
    assert_eq!(grad.bias.as_ref().unwrap().data(), [3., 3., 7.5, 7.5]);
    m.step(0.015625)?;
    assert_eq!(m.snapshot()?[0].weight.data()[0], 1. - 3. / 64.);
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn shared_depthwise_multiplier_accumulates_once_per_parameter() -> Result<()> {
    let conv = grouped(2, 2, 2)?;
    let graph = nn::ForwardGraph::build(|g, x| {
        let a = g.apply(x, &conv)?;
        let b = g.apply(x, &conv)?;
        g.add(a, b)
    })?;
    let mut m = Model::from_graph(worker(), &graph)?;
    let x = Tensor::from_f32_values(vec![1., 1., 1., 1., 2., 2., 2., 2.], vec![1, 2, 2, 2])?;
    m.bind(&x, &full(&[1, 4, 1, 1], 0.)?)?;
    for _ in 0..2 {
        let p = m.gradients()?;
        assert_eq!(p.output.data(), [8., 8., 16., 16.]);
        assert_eq!(
            p.input_gradient.data(),
            [16., 16., 16., 16., 32., 32., 32., 32.]
        );
        let grad = &p.parameter_gradients;
        assert_eq!(grad[0].weight.id(), grad[1].weight.id());
        assert_eq!(grad[0].weight.data(), [[8.; 8], [32.; 8]].concat());
        assert_eq!(grad[1].bias.as_ref().unwrap().data(), [8., 8., 16., 16.]);
    }
    let snapshot = m.snapshot()?;
    m.step(1. / 64.)?;
    let updated = m.snapshot()?;
    assert_eq!(updated[1].weight.data(), [[0.875; 8], [0.5; 8]].concat());
    assert_eq!(
        updated[0].bias.as_ref().unwrap().data(),
        [-0.125, -0.125, -0.25, -0.25]
    );
    m.load_parameters(&snapshot)?;
    assert_eq!(m.steps(), 0);
    m.set_optimizer(Optim::adam())?;
    let before = m.checkpoint()?;
    m.train_steps(9, 0.003)?;
    let expected = m.checkpoint()?;
    m.restore_checkpoint(&before)?;
    m.train_steps(9, 0.003)?;
    assert_eq!(expected, m.checkpoint()?);
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn tied_dense_uses_old_weight_for_dx_and_checks_partial_sharing() -> Result<()> {
    let first = Layer::new(full(&[1, 1], 2.)?, Some(full(&[1], 1.)?));
    let second = Layer::new(first.weight.clone(), Some(full(&[1], 0.)?));
    let mut m = Model::from_layers(worker(), &[first, second])?;
    m.bind(&full(&[1, 1], 1.)?, &full(&[1, 1], 0.)?)?;
    let p = m.gradients()?;
    assert_eq!(p.input_gradient.data(), [48.]);
    assert_eq!(p.parameter_gradients[0].weight.data(), [60.]);
    assert_eq!(
        p.parameter_gradients[0].bias.as_ref().unwrap().data(),
        [24.]
    );
    assert_eq!(
        p.parameter_gradients[1].bias.as_ref().unwrap().data(),
        [12.]
    );
    m.step(1. / 64.)?;
    let mut after = m.snapshot()?;
    assert_eq!(after[0].weight.data(), [2. - 60. / 64.]);
    assert_eq!(after[0].weight.id(), after[1].weight.id());
    assert_eq!(after[0].bias.as_ref().unwrap().data(), [1. - 24. / 64.]);
    after[1].weight = full(&[1, 1], 3.)?;
    assert!(m.load_parameters(&after).is_err());
    assert_eq!(m.steps(), 1);
    assert_eq!(m.snapshot()?[0].weight.data(), [2. - 60. / 64.]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn checkpoint_resumes_across_workers_with_shared_bias_and_frozen_weight() -> Result<()> {
    let mut a = Layer::new(full(&[3, 3], 0.125)?, Some(full(&[3], 0.0625)?));
    a.train_weight = false;
    let b = Layer::new(full(&[3, 3], 0.25)?, a.bias.clone());
    let mut model = Model::from_layers(worker(), &[a.clone(), b.clone()])?;
    let mut resumed = Model::from_layers(worker(), &[a.clone(), b.clone()])?;
    let untied = Layer::new(b.weight.clone(), Some(full(&[3], 0.0625)?));
    let mut other = Model::from_layers(worker(), &[a, untied])?;
    let x = full(&[5, 3], 1.)?;
    let target = full(&[5, 3], 0.)?;
    model.bind(&x, &target)?;
    let path = env::temp_dir().join(format!(
        "xiyi-native-{}-resume.safetensors",
        std::process::id()
    ));
    for opt in [
        Optim::Sgd,
        Optim::Momentum { momentum: 0.71 },
        Optim::adam(),
        Optim::AdamW {
            beta1: 0.81,
            beta2: 0.95,
            epsilon: 1e-6,
            weight_decay: 0.07,
        },
    ] {
        model.set_optimizer(opt)?;
        model.train_steps(9, 0.003)?;
        model.save_checkpoint(&path)?;
        let saved = model.checkpoint()?;
        assert!(other.restore_checkpoint(&saved).is_err());
        resumed.load_checkpoint(&path)?;
        assert_eq!(resumed.steps(), 9);
        assert_eq!(resumed.optimizer(), opt);
        assert_eq!(saved, resumed.checkpoint()?);
        resumed.bind(&x, &target)?;
        let mut corrupt = saved.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(resumed.restore_checkpoint(&corrupt).is_err());
        assert!(
            resumed
                .restore_checkpoint(&saved[..saved.len() - 1])
                .is_err()
        );
        assert_eq!(saved, resumed.checkpoint()?);
        let huge = full(&[5, 3], 1e30)?;
        resumed.bind(&x, &huge)?;
        assert!(resumed.train_steps(8, 0.003).is_err());
        assert_eq!(saved, resumed.checkpoint()?);
        resumed.bind(&x, &target)?;
        for (count, rate) in [(8, 0.003), (2, 0.001)] {
            assert_eq!(
                model.train_steps(count, rate)?,
                resumed.train_steps(count, rate)?
            );
            assert_eq!(model.checkpoint()?, resumed.checkpoint()?);
        }
        assert_eq!(resumed.snapshot()?[0].weight.data(), [0.125; 9]);
    }
    std::fs::remove_file(path).unwrap();
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn failed_mixed_group_backward_clears_shared_gradient_padding() -> Result<()> {
    // Both kernels have shape [4,2,1,1]. In reverse order, the direct
    // kernel writes logical lanes and the WMMA kernel adds whole tiles.
    let first = grouped(2, 1, 1)?;
    let mut second = grouped(4, 2, 1)?;
    second.weight = first.weight.clone();
    let graph = nn::ForwardGraph::build(|g, x| {
        let hidden = g.apply(x, &first)?;
        g.apply(hidden, &second)
    })?;
    let mut m = Model::from_graph(worker(), &graph)?;
    let target = full(&[1, 4, 1, 1], 0.)?;
    let shape = [1, 2, 1, 1];
    m.set_optimizer(Optim::adam())?;
    let before = m.checkpoint()?;
    m.bind(&full(&shape, 2e38)?, &target)?;
    assert!(m.train_steps(8, 0.01).is_err());
    assert_eq!(before, m.checkpoint()?);
    m.bind(&full(&shape, 1.)?, &target)?;
    let p = m.gradients()?;
    assert_eq!(p.output.data(), [4.; 4]);
    assert_eq!(p.input_gradient.data(), [16.; 2]);
    assert_eq!(p.parameter_gradients[0].weight.data(), [8.; 8]);
    m.train_steps(8, 0.01)?;
    assert!(m.gradients()?.loss < 16.);
    Ok(())
}

// Manufacture cancellation at a BF16 rounding midpoint. The cuDNN NCHW
// convolution rounds before bias; the depthwise path uses a fused bias.
#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn grouped_bias_uses_the_convolution_precision_boundary() -> Result<()> {
    use xiyiml_gpu::NativeBf16Kernel::{DirectConv2d, TensorCore};
    for (channels, groups, expected, kernel) in [
        (2, 1, 0., TensorCore),
        (4, 2, 0., DirectConv2d),
        (2, 2, 1. / 16384., DirectConv2d),
    ] {
        let conv = grouped(channels, groups, 1)?;
        let mut weight = vec![0.; 4 * channels / groups];
        for row in weight.chunks_exact_mut(channels / groups) {
            row[0] = 1.0078125;
        }
        conv.weight.assign(&weight)?;
        conv.bias.as_ref().unwrap().assign(&[-1.015625; 4])?;
        let mut m = Model::new(worker(), &conv)?;
        assert!(m.layer_kernels().is_err());
        m.bind(
            &full(&[1, channels, 1, 1], 1.0078125)?,
            &full(&[1, 4, 1, 1], 0.)?,
        )?;
        assert_eq!(m.layer_kernels()?, [kernel]);
        assert_eq!(m.forward()?.data(), [expected; 4]);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn tensor_core_groups_preserve_tile_offsets_gradients_and_replay() -> Result<()> {
    use xiyiml_gpu::NativeBf16Kernel::TensorCore;
    // Test direct 1x1 tile loads and 3x3 unfolding with 27 real lanes
    // followed by five unused lanes *inside* each group.
    for (width, oc, k, side, weight) in [(16, 32, 1, 1, 0.0625), (3, 16, 3, 4, 1.)] {
        let channels = 2 * width;
        let conv = nn::Conv2d::new(
            nn::Conv2dConfig {
                in_channels: channels,
                out_channels: 2 * oc,
                groups: 2,
                kernel_size: [k, k],
                ..Default::default()
            },
            &mut Rng::new(5),
        )?;
        conv.to_dtype(DType::F32)?;
        conv.weight.assign(&vec![weight; 2 * oc * width * k * k])?;
        conv.bias.as_ref().unwrap().assign(&vec![0.; 2 * oc])?;
        let mut m = Model::new(worker(), &conv)?;
        let half = side * side * width;
        let x = Tensor::from_f32_values(
            [vec![1.; half], vec![2.; half]].concat(),
            vec![1, channels, side, side],
        )?;
        let out = m.output_shape(&x.shape())?;
        m.bind(&x, &full(&out, 0.)?)?;
        assert_eq!(m.layer_kernels()?, [TensorCore]);
        let p = m.gradients()?;
        let g = &p.parameter_gradients[0];
        let area = (side - k + 1).pow(2);
        for group in 0..2 {
            let scale = (group + 1) as f64;
            let y = scale * weight * (width * k * k) as f64;
            let db = y / oc as f64;
            let dx = weight * y / area as f64;
            let chunk = oc * width * k * k;
            assert_eq!(
                p.output.data()[group * area * oc..(group + 1) * area * oc],
                vec![y; area * oc]
            );
            assert_eq!(
                g.weight.data()[group * chunk..(group + 1) * chunk],
                vec![db * scale; chunk]
            );
            assert_eq!(
                g.bias.as_ref().unwrap().data()[group * oc..(group + 1) * oc],
                vec![db; oc]
            );
            for (i, actual) in p.input_gradient.data()[group * half..(group + 1) * half]
                .iter()
                .enumerate()
            {
                let hits = |i: usize| if i == 0 || i + 1 == side { 1. } else { 2. };
                assert_eq!(*actual, dx * hits(i % side) * hits(i / side % side));
            }
        }
        let initial = m.checkpoint()?;
        m.train_steps(8, 0.001)?;
        assert!(m.gradients()?.loss < p.loss);
        let captured = m.checkpoint()?;
        m.restore_checkpoint(&initial)?;
        for _ in 0..8 {
            m.step(0.001)?;
        }
        assert_eq!(captured, m.checkpoint()?);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA BF16 and XIYIML_BF16_WORKER"]
fn grouped_tensor_core_fold_preserves_cancellation_and_channel_order() -> Result<()> {
    let conv = nn::Conv2d::new(
        nn::Conv2dConfig {
            in_channels: 4,
            out_channels: 32,
            groups: 2,
            kernel_size: [3, 3],
            ..Default::default()
        },
        &mut Rng::new(12),
    )?;
    conv.to_dtype(DType::F32)?;
    let kernel = |out: usize, c: usize, y: usize, x: usize| ((out * 2 + c) * 3 + y) * 3 + x;
    let mut w = vec![0.; 32 * 18];
    w[kernel(0, 0, 0, 0)] = -1.;
    w[kernel(0, 0, 0, 1)] = 1.;
    w[kernel(1, 0, 0, 1)] = 1. / 256.;
    w[kernel(15, 1, 2, 2)] = 1.;
    w[kernel(16, 0, 1, 2)] = -2.;
    w[kernel(31, 1, 2, 0)] = 4.;
    conv.weight.assign(&w)?;
    conv.bias.as_ref().unwrap().assign(&[0.; 32])?;
    let mut m = Model::new(worker(), &conv)?;
    let target = |data| Tensor::new_with_dtype(data, [1, 32, 2, 2], DType::F32);

    // MSE over 128 outputs turns each residual of 64 into a unit seed.
    // At input column 1 two overlapping windows give (1 + 1/256) - 1.
    // Rounding the first patch to BF16 before folding would erase the residue.
    let mut t = vec![0.; 128];
    for i in [0, 1, 4] {
        t[i] = -64.;
    }
    m.bind(&full(&[1, 4, 4, 4], 0.)?, &target(t)?)?;
    assert_eq!(
        m.layer_kernels()?,
        [xiyiml_gpu::NativeBf16Kernel::TensorCore]
    );
    let mut dx = vec![0.; 64];
    dx[..3].copy_from_slice(&[-1., 1. / 256., 1.]);
    assert_eq!(m.gradients()?.input_gradient.data(), dx);

    // Every NCHW location is unique. Probe the last and first channels
    // across a group boundary and both input channels of the second group.
    let x = Tensor::new_with_dtype((1..=64).map(f64::from).collect(), [1, 4, 4, 4], DType::F32)?;
    let mut y = vec![0.; 128];
    y[..4].fill(1.);
    y[4..8].copy_from_slice(&[2. / 256., 3. / 256., 6. / 256., 7. / 256.]);
    y[60..64].copy_from_slice(&[27., 28., 31., 32.]);
    y[64..68].copy_from_slice(&[-78., -80., -86., -88.]);
    y[124..].copy_from_slice(&[228., 232., 244., 248.]);
    let mut t = y.clone();
    let mut dw = vec![0.; w.len()];
    let mut db = vec![0.; 32];
    for (out, pos, first) in [(15, 1, 2), (16, 2, 37), (31, 3, 38)] {
        t[out * 4 + pos] -= 64.;
        db[out] = 1.;
        for c in 0..2 {
            for row in 0..3 {
                for col in 0..3 {
                    dw[kernel(out, c, row, col)] = (first + c * 16 + row * 4 + col) as f64;
                }
            }
        }
    }
    dx.fill(0.);
    dx[27] = 1.;
    dx[42] = -2.;
    dx[61] = 4.;
    m.bind(&x, &target(t)?)?;
    let p = m.gradients()?;
    assert_eq!(p.output.data(), y);
    assert_eq!(p.input_gradient.data(), dx);
    assert_eq!(p.parameter_gradients[0].weight.data(), dw);
    assert_eq!(p.parameter_gradients[0].bias.as_ref().unwrap().data(), db);
    Ok(())
}
