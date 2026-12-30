use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Module},
    snn::flex::FlexSn,
};
use xiyiml_gpu::Gpu;

#[test]
#[ignore = "requires Vulkan"]
fn device_monitor_tracks_shared_output_adjoints_with_no_implicit_transfer() -> Result<()> {
    let gpu = Gpu::new()?;
    let cell = FlexSn::portable([0.], [], |x, [h], []| {
        let u = x + h * 0.5;
        (u, [u])
    })?;
    let graph = ForwardGraph::build_multi(2, |g, inputs| {
        let y = g.apply_named(inputs[0], "cell", &cell)?;
        let sum = g.add(y, inputs[1])?;
        Ok(vec![y, sum])
    })?;
    let model = gpu.accelerate_graph(&graph)?;
    assert!(model.monitor(0, &[]).is_err());
    assert!(model.monitor(3, &[usize::MAX]).is_err());
    let mut monitor = model.monitor(3, &[])?;
    assert_eq!(monitor.slots().len(), 2);
    let x = Tensor::full(&[1, 4], 1., DType::F32)?;
    let gx = gpu.upload(&x)?;
    let before = gpu.transfer_stats();
    let adj = monitor.vjp(&[&gx, &gx], &[&gx, &gx])?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 0);
    assert_eq!(monitor.records().len(), 2);
    let neuron = &monitor.records()[0];
    assert_eq!(neuron.output.to_cpu()?.data(), cell.forward(&x)?.data());
    assert_eq!(
        neuron.grad_output.as_ref().unwrap().to_cpu()?.data(),
        [2.; 4]
    );
    assert_eq!(
        adj.inputs[0].as_ref().unwrap().to_cpu()?.data(),
        [3.75, 3.5, 3., 2.]
    );
    assert!(monitor.vjp(&[&gx, &gx], &[&gx]).is_err());
    assert_eq!(monitor.records().len(), 2);
    monitor.forward_multi(&[&gx, &gx])?;
    assert_eq!(monitor.records().len(), 3);
    monitor.clear();
    monitor.set_enabled(false);
    monitor.forward_multi(&[&gx, &gx])?;
    assert!(monitor.records().is_empty());
    let (result, samples) = model.profile_layers(&[&gx, &gx], Some(&[&gx, &gx]))?;
    assert_eq!(
        result.inputs[0].as_ref().unwrap().to_cpu()?.data(),
        [3.75, 3.5, 3., 2.]
    );
    assert_eq!(samples.iter().filter(|s| s.backward).count(), 2);
    assert_eq!(samples.iter().filter(|s| !s.backward).count(), 2);
    if gpu.memory_snapshot().is_some() {
        assert!(
            samples
                .iter()
                .all(|s| s.before.is_some() && s.after.is_some())
        );
    }
    eprintln!("GPU profile {samples:?}");
    let (_, inference) = model.profile_layers(&[&gx, &gx], None)?;
    assert_eq!(inference.len(), 2);
    Ok(())
}
