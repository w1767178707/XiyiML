use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
    snn::spike_ops::{PackedSpikes, SpikeLinear},
};
use xiyiml_gpu::{Gpu, GpuNeuron, GpuTensor, TransferStats};

fn close(device: &GpuTensor, expected: &[f64]) -> Result<()> {
    let actual = device.to_cpu()?.data();
    assert_eq!(actual.len(), expected.len());
    for (x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 2e-5 * (1. + y.abs()), "{x} != {y}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn packed_gradients_include_silent_neurons_and_respect_frame_padding() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(12);
    let neuron = GpuNeuron::lif(&gpu, 2., true, Default::default())?;
    for width in [1, 7, 17, 31, 32, 33, 67] {
        let layer = SpikeLinear(Linear::new(width, 5, true, &mut rng)?);
        layer.to_dtype(DType::F32)?;
        let x = gpu.upload(&Tensor::from_f32_values(
            (0..15 * width)
                .map(|i| if i % 5 == 3 { 2.2 } else { 0. })
                .collect(),
            vec![5, 3, width],
        )?)?;
        let (bits, _) = neuron.packed_forward(&x, None)?;
        let dense = bits.unpack()?.to_cpu()?;
        dense.set_requires_grad(true)?;
        let flat = gpu.upload_spikes(&PackedSpikes::pack(&dense)?)?;
        let seed = Tensor::from_f32_values(
            (0..75).map(|i| ((i * 7) % 19) as f32 * 0.1 - 1.).collect(),
            vec![5, 3, 5],
        )?;
        let dy = gpu.upload(&seed)?;
        layer.0.forward(&dense)?.mul(&seed)?.sum()?.backward()?;
        let mut model = gpu.spike_linear(&layer)?;
        let weight = layer.0.weight.data();
        let dw = layer.0.weight.grad().unwrap();
        for packed in [&bits, &flat] {
            let start = gpu.transfer_stats();
            let g = model.vjp(packed, &dy)?;
            assert_eq!(
                gpu.transfer_stats().since(start),
                TransferStats {
                    submissions: 1,
                    ..Default::default()
                }
            );
            close(&g.grad_input, &dense.grad().unwrap())?;
            close(&g.grad_weight, &dw)?;
            close(
                g.grad_bias.as_ref().unwrap(),
                &layer.0.bias.as_ref().unwrap().grad().unwrap(),
            )?;
        }
        assert!(
            model
                .step_gradients(&bits, &dy.reshape(&[15, 5])?, 0.01)
                .is_err()
        );
        let dx = model.step_gradients(&bits, &dy, 0.01)?;
        close(&dx, &dense.grad().unwrap())?;
        model.copy_to(&layer)?;
        for ((p, g), actual) in weight.iter().zip(dw).zip(layer.0.weight.data()) {
            assert!((p - 0.01 * g - actual).abs() < 2e-6);
        }
    }
    Ok(())
}
