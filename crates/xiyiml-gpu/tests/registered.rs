use xiyiml::{
    Result, Tensor,
    nn::{ForwardGraph, Module},
};
use xiyiml_gpu::{Gpu, GpuOperator, GpuRegistry, GpuTensor};
#[derive(Debug)]
struct Gain(Tensor);

impl Module for Gain {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.0)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.0.clone()]
    }
}

#[derive(Debug)]
struct DeviceGain;

#[derive(Debug)]
struct ReadWeight;

impl GpuOperator for ReadWeight {
    fn forward(&self, _: &GpuTensor, p: &[GpuTensor]) -> Result<GpuTensor> {
        Ok(p[0].clone())
    }
    fn backward(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        dy: &GpuTensor,
        _: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Ok((x.scale(0.)?, vec![dy.clone()]))
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn operator_weight_views_survive_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut registry = GpuRegistry::default();
    registry.register(|_: &Gain| Ok(ReadWeight))?;
    let layer = Gain(Tensor::from_f32_values(vec![2.], vec![1])?);
    layer.0.set_requires_grad(true)?;
    let mut net = gpu.accelerate_with(&layer, &registry)?;
    let x = gpu.upload(&Tensor::from_f32_values(vec![1.], vec![1])?)?;
    let before = net.forward_multi(&[&x])?;
    let loss = net.step_objective(&[&x], 0.5)?;
    assert_eq!(loss.to_cpu()?.item()?, 2.);
    assert_eq!(before[0].to_cpu()?.item()?, 2.);
    assert_eq!(net.forward(&x)?.to_cpu()?.item()?, 1.5);
    Ok(())
}

impl GpuOperator for DeviceGain {
    fn forward(&self, x: &GpuTensor, p: &[GpuTensor]) -> Result<GpuTensor> {
        x.mul(&p[0])
    }
    fn backward(
        &self,
        x: &GpuTensor,
        _: &GpuTensor,
        dy: &GpuTensor,
        p: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Ok((dy.mul(&p[0])?, vec![x.mul(dy)?.sum()?.reshape(&[1])?]))
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn scoped_operators_support_sharing_and_training() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut registry = GpuRegistry::default();
    let layer = Gain(Tensor::from_f32_values(vec![2.], vec![1])?);
    layer.0.set_requires_grad(true)?;
    registry.register(|_: &Gain| Ok(DeviceGain))?;
    assert!(registry.register(|_: &Gain| Ok(DeviceGain)).is_err());
    assert!(gpu.accelerate(&layer).is_err());
    let x = gpu.upload(&Tensor::from_f32_values(vec![1., 2.], vec![2])?)?;
    let gx = gpu.accelerate_with(&layer, &registry)?;
    assert_eq!(gx.forward(&x)?.to_cpu()?.data(), vec![2., 4.]);
    let graph = ForwardGraph::build(|g, input| {
        let a = g.apply(input, &layer)?;
        g.apply(a, &layer)
    })?;
    let mut net = gpu.accelerate_graph_with(&graph, &registry)?;
    drop(registry);
    assert!(gpu.accelerate_graph(&graph).is_err());
    let g = net.vjp(&[&x], &[&x])?;
    assert_eq!(g.inputs[0].as_ref().unwrap().to_cpu()?.data(), vec![4., 8.]);
    assert_eq!(
        g.parameters[0].as_ref().unwrap().to_cpu()?.data(),
        vec![20.]
    );
    net.apply_gradients(&g.parameters, 0.05)?;
    net.sync_to_cpu()?;
    assert!((layer.0.data()[0] - 1.).abs() < 1e-6);
    Ok(())
}
