use xiyiml::{
    DType, Result, Tensor,
    nn::{BatchNorm2d, Module},
    snn::layer::{FrameBatchNorm2d, SequenceSteps},
};
use xiyiml_gpu::Gpu;

fn data(dims: &[usize], offset: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..dims.iter().product())
            .map(|i| ((i * 17 + offset) % 67) as f32 / 16. - 2.)
            .collect(),
        dims.to_vec(),
    )
}

fn close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    if a.dtype() == DType::I64 {
        assert_eq!(a.data_i64()?, b.data_i64()?);
    } else {
        for (x, y) in a.data().iter().zip(b.data()) {
            assert!((x - y).abs() < 1e-4 * (1. + y.abs()), "{x} vs {y}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compact_frame_layer_keeps_history_and_train_eval_semantics() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F16, DType::BF16] {
        let bn =
            FrameBatchNorm2d::dynamic(BatchNorm2d::new(3, 1e-5, 0.1)?, &SequenceSteps::default());
        bn.to_dtype(DType::F32)?;
        let mut net = gpu.accelerate16(&bn, dtype)?;
        for (train, t) in [(true, 5), (false, 3), (true, 2)] {
            let x = gpu.upload16(&data(&[2, t, 3, 2, 3], 7)?.to_dtype(dtype)?)?;
            net.set_training(train);
            let result = net.vjp(&[&x], &[&x])?;
            assert_eq!(result.outputs[0].shape(), x.shape());
            assert!(result.parameters.iter().all(Option::is_some));
            assert_eq!(result.inputs[0].as_ref().unwrap().shape(), x.shape());
        }
        net.sync_to_cpu()?;
        assert_eq!(bn.module.num_batches_tracked.data_i64()?, [7]);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn recomputation_updates_ordered_statistics_only_on_the_original_forward() -> Result<()> {
    use xiyiml::{
        nn::Sequential,
        snn::{Neuron, SpikingLayer},
    };
    let gpu = Gpu::new()?;
    let norm = FrameBatchNorm2d::dynamic(
        BatchNorm2d::with_momentum(3, 1e-5, None)?,
        &SequenceSteps::default(),
    );
    let net = Sequential::new()
        .add(norm)
        .add(SpikingLayer::rate(Neuron::lif(
            2.,
            false,
            Default::default(),
        )?));
    net.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate(&net)?;
    let input = gpu.upload(&data(&[2, 29, 3, 2, 3], 2)?)?;
    let target = gpu.upload(&data(&[2, 3, 2, 3], 5)?)?;
    let mut trainer = model.spike_trainer(&input)?;
    assert!(trainer.plan(&input, None)?.chunks > 1);
    trainer.calibrate(&input, u64::MAX)?;
    // A bad seed after advancing every chunk must not change the counter.
    for budget in [None, Some(u64::MAX)] {
        assert!(
            trainer
                .gradients_with_loss(&input, budget, |output| {
                    Ok((
                        output.reshape(&[output.numel()])?.mean_dim(0, false)?,
                        input.clone(),
                    ))
                })
                .is_err()
        );
    }
    trainer.step_mse(&input, &target, 0.01, None)?;
    model.sync_to_cpu()?;
    let counter = &net
        .get_as::<FrameBatchNorm2d>(0)
        .unwrap()
        .module
        .num_batches_tracked;
    assert_eq!(counter.data_i64()?, [29]);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn one_device_layer_handles_changing_lengths_forward_gradients_and_ordered_buffers() -> Result<()> {
    let gpu = Gpu::new()?;
    for (train, track, affine, momentum) in [
        (true, true, true, Some(0.1)),
        (true, true, true, None),
        (false, true, true, Some(0.1)),
        (true, false, false, None),
    ] {
        let build = |steps: &SequenceSteps| -> Result<FrameBatchNorm2d> {
            let mut bn = BatchNorm2d::with_momentum(3, 1e-5, momentum)?
                .affine(affine)
                .track_running_stats(track);
            bn.set_training(train);
            if affine {
                bn.weight.assign(&[0.5, -1., 2.])?;
                bn.bias.assign(&[-0.3, 0.1, 0.5])?;
            }
            let layer = FrameBatchNorm2d::dynamic(bn, steps);
            layer.to_dtype(DType::F32)?;
            Ok(layer)
        };
        let steps = SequenceSteps::default();
        let reference = build(&steps)?;
        let device_steps = SequenceSteps::default();
        let device = build(&device_steps)?;
        let model = gpu.accelerate(&device)?;
        for t in [1, 7, 3, 13] {
            steps.set(t)?;
            let shape = [2, t, 3, 3, 5];
            let x = data(&shape, 3)?;
            x.set_requires_grad(true)?;
            let seed = data(&shape, 13)?;
            let expected = reference.forward(&x)?;
            let mut inputs = vec![x.clone()];
            inputs.extend(reference.parameters());
            let grads = expected.gradients(&inputs, Some(&seed), false)?;
            let (input, dy) = (gpu.upload(&x)?, gpu.upload(&seed)?);
            let before = gpu.transfer_stats();
            let result = model.vjp(&[&input], &[&dy])?;
            let stats = gpu.transfer_stats().since(before);
            assert_eq!((stats.submissions, stats.downloaded_bytes), (1, 0));
            close(&result.outputs[0].to_cpu()?, &expected)?;
            close(&result.inputs[0].as_ref().unwrap().to_cpu()?, &grads[0])?;
            assert_eq!(result.parameters.len() + 1, grads.len());
            for (d, g) in result.parameters.iter().zip(&grads[1..]) {
                close(&d.as_ref().unwrap().to_cpu()?, g)?;
            }
        }
        assert_eq!(device_steps.get(), 1);
        model.sync_to_cpu()?;
        for ((key, a), (other, b)) in reference.named_buffers().iter().zip(device.named_buffers()) {
            assert_eq!(key, &other);
            close(a, &b)?;
        }
        assert!(
            model
                .forward(&gpu.upload(&data(&[2, 3, 4, 2, 2], 0)?)?)
                .is_err()
        );
    }
    Ok(())
}
