use xiyiml::{
    Result, Tensor,
    nn::{ForwardGraph, Module},
    snn::layer::{SpikeCountToBinary, TemporalBinSum},
};
use xiyiml_gpu::Gpu;

fn check<M: Module + 'static>(gpu: &Gpu, mut layer: M, values: &[f32]) -> Result<()> {
    let x = Tensor::from_f32_values(values.to_vec(), vec![values.len(), 1, 1])?;
    x.set_requires_grad(true)?;
    for train in [true, false, true] {
        layer.set_training(train);
        x.zero_grad();
        let y = layer.forward(&x)?;
        let dy: Vec<_> = (1..=y.numel()).map(|i| i as f64).collect();
        y.backward_with_grad(&dy)?;
        let mut g = ForwardGraph::new();
        g.apply(g.input(), &layer)?;
        let device = gpu.accelerate_graph(&g)?;
        let gx = gpu.upload(&x)?;
        let seed = gpu.upload(&Tensor::from_f32_values(
            dy.iter().map(|&v| v as f32).collect(),
            y.shape(),
        )?)?;
        let actual = device.forward(&gx)?.to_cpu()?;
        assert_eq!(actual.shape(), y.shape());
        assert_eq!(actual.data(), y.data());
        let r = device.vjp(&[&gx], &[&seed])?;
        let grad = r.inputs[0].as_ref().unwrap().to_cpu()?;
        for (v, w) in grad.data().iter().zip(x.grad().unwrap()) {
            assert!((v - w).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mode_switch_preserves_slots_output_and_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    for always in [false, true] {
        check(
            &gpu,
            SpikeCountToBinary::new(3)?.always_convert(always),
            &[1., 2.],
        )?;
        check(
            &gpu,
            TemporalBinSum::new(3)?.always_convert(always),
            &[1., 0., 0., 1., 1., 0.],
        )?;
    }
    Ok(())
}
