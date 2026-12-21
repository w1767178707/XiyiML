use xiyiml::{
    Result, Tensor,
    nn::{ForwardGraph, Module},
};
use xiyiml_gpu::{Gpu, GpuOperator, GpuRegistry, GpuTensor, GraphDirection};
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
    for direct in [false, true] {
        let mut registry = GpuRegistry::default();
        if direct {
            registry.register_graph::<Gain>(|_, _, _, p| Ok(p[0]))?;
        } else {
            registry.register(|_: &Gain| Ok(ReadWeight))?;
        }
        let layer = Gain(Tensor::from_f32_values(vec![2.], vec![1])?);
        layer.0.set_requires_grad(true)?;
        let mut net = gpu.accelerate_with(&layer, &registry)?;
        let x = gpu.upload(&Tensor::from_f32_values(vec![1.], vec![1])?)?;
        let before = net.forward_multi(&[&x])?;
        let loss = net.step_objective(&[&x], 0.5)?;
        assert_eq!(loss.to_cpu()?.item()?, 2.);
        assert_eq!(before[0].to_cpu()?.item()?, 2.);
        assert_eq!(net.forward(&x)?.to_cpu()?.item()?, 1.5);
    }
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

fn vector(values: &[f32]) -> Result<Tensor> {
    Tensor::from_f32_values(values.to_vec(), vec![values.len()])
}

#[test]
#[ignore = "requires Vulkan"]
fn graph_factory_differentiates_a_shared_broadcast_parameter() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut reg = GpuRegistry::default();
    let gain = Gain(vector(&[2.])?);
    gain.0.set_requires_grad(true)?;
    reg.register_graph::<Gain>(|_, g, x, p| g.mul(x, p[0]))?;
    assert!(reg.register(|_: &Gain| Ok(DeviceGain)).is_err());
    let graph = ForwardGraph::build(|g, x| {
        let a = g.apply(x, &gain)?;
        g.apply(a, &gain)
    })?;
    let mut model = gpu.accelerate_graph_with(&graph, &reg)?;
    drop(reg);
    assert_eq!(model.parameter_ids(), vec![gain.0.id()]);
    let x = gpu.upload(&vector(&[1., 2.])?)?;
    let dx = gpu.upload(&vector(&[3., 4.])?)?;
    let dw = gpu.upload(&vector(&[0.5])?)?;
    let direction = GraphDirection {
        inputs: &[Some(&dx)],
        parameters: &[Some(&dw)],
    };
    let before = gpu.transfer_stats();
    let (out, dy) = model.forward_jvp(&[&x], &direction)?;
    let hv = model.mse_hessian_vector_product(&[&x], &direction, &x)?;
    let grad = model.vjp(&[&x], &[&x])?;
    let delta = gpu.transfer_stats().since(before);
    assert_eq!(
        (delta.waits, delta.uploaded_bytes, delta.downloaded_bytes),
        (0, 0, 0)
    );
    assert_eq!(out[0].to_cpu()?.data(), [4., 8.]);
    assert_eq!(dy[0].to_cpu()?.data(), [14., 20.]);
    assert_eq!(hv.inputs[0].as_ref().unwrap().to_cpu()?.data(), [62., 92.]);
    assert_eq!(hv.parameters[0].as_ref().unwrap().to_cpu()?.item()?, 363.);
    assert_eq!(grad.parameters[0].as_ref().unwrap().to_cpu()?.item()?, 20.);
    model.step_gradients(&[&x], &[&x], 0.05)?;
    model.sync_to_cpu()?;
    assert!((gain.0.item()? - 1.).abs() < 1e-6);
    Ok(())
}

#[derive(Debug)]
struct Branch {
    layer: Gain,
    skip: Tensor,
}
impl Module for Branch {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.layer.forward(x)?.add(&self.skip)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.layer.0.clone(), self.skip.clone()]
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn nested_expressions_reuse_children_and_validate_frozen_slots() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut reg = GpuRegistry::default();
    let net = Branch {
        layer: Gain(vector(&[2.])?),
        skip: vector(&[0.5])?,
    };
    net.layer.0.set_requires_grad(true)?;
    reg.register_graph::<Branch>(|m, g, x, p| {
        let a = g.apply(x, &m.layer)?;
        g.add(a, p[1])
    })?;
    reg.register_graph::<Gain>(|_, g, x, p| g.mul(x, p[0]))?;
    let model = gpu.accelerate_with(&net, &reg)?;
    let x = gpu.upload(&vector(&[1., 2.])?)?;
    let g = model.vjp(&[&x], &[&x])?;
    assert_eq!(g.outputs[0].to_cpu()?.data(), [2.5, 4.5]);
    let ids = model.parameter_ids();
    assert_eq!(ids.len(), 2);
    for (slot, &id) in g.parameters.iter().zip(&ids) {
        if id == net.skip.id() {
            assert!(slot.is_none());
        } else {
            assert_eq!(slot.as_ref().unwrap().to_cpu()?.item()?, 5.);
        }
    }
    let v = gpu.upload(&vector(&[1.])?)?;
    let params = ids
        .iter()
        .map(|&i| (i == net.skip.id()).then_some(&v))
        .collect::<Vec<_>>();
    assert!(
        model
            .jvp(
                &[&x],
                &GraphDirection {
                    inputs: &[],
                    parameters: &params
                }
            )
            .is_err()
    );
    let mut incomplete = GpuRegistry::default();
    incomplete.register_graph::<Gain>(|_, _, x, _| Ok(x))?;
    assert!(
        gpu.accelerate_with(&net.layer, &incomplete)
            .unwrap_err()
            .to_string()
            .contains("parameters")
    );
    let mut recursive = GpuRegistry::default();
    recursive.register_graph::<Gain>(|m, g, x, _| g.apply(x, m))?;
    assert!(
        gpu.accelerate_with(&net.layer, &recursive)
            .unwrap_err()
            .to_string()
            .contains("recursive")
    );
    Ok(())
}

#[derive(Debug)]
struct Square;
impl Module for Square {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.square()
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn weightless_expression_jvp_and_multi_output_hvp() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut reg = GpuRegistry::default();
    reg.register_graph::<Square>(|_, g, x, _| g.square(x))?;
    let child = ForwardGraph::build_multi(2, |g, x| {
        let a = g.apply(x[0], &Square)?;
        let b = g.mul(a, x[1])?;
        Ok(vec![a, b, a])
    })?;
    let graph = ForwardGraph::build_multi(2, |g, x| g.call_graph(&child, x))?;
    let model = gpu.accelerate_graph_with(&graph, &reg)?;
    let x = gpu.upload(&vector(&[1., 2.])?)?;
    let y = gpu.upload(&vector(&[3., 4.])?)?;
    let dir = GraphDirection {
        inputs: &[Some(&x), None],
        parameters: &[],
    };
    let dy = model.jvp(&[&x, &y], &dir)?;
    assert_eq!(dy[0].to_cpu()?.data(), [2., 8.]);
    assert_eq!(dy[1].to_cpu()?.data(), [6., 32.]);
    assert_eq!(dy[2].to_cpu()?.data(), [2., 8.]);
    let hv = model.hessian_vector_product(&[&x, &y], &dir, &[&x, &x, &x])?;
    assert_eq!(hv.inputs[0].as_ref().unwrap().to_cpu()?.data(), [10., 48.]);
    assert_eq!(hv.inputs[1].as_ref().unwrap().to_cpu()?.data(), [2., 16.]);
    assert!(hv.parameters.is_empty());
    Ok(())
}

#[derive(Debug)]
struct Borrowed<'a>(&'a Gain);
impl Module for Borrowed<'_> {
    fn parameters(&self) -> Vec<Tensor> {
        self.0.parameters()
    }
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        ForwardGraph::build(|g, x| g.apply(x, self.0)).map(Some)
    }
}

#[derive(Debug)]
struct Deep(Option<Box<Deep>>);
impl Module for Deep {
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        ForwardGraph::build(|g, x| {
            let y = if let Some(next) = self.0.as_deref() {
                g.apply(x, next)?
            } else {
                x
            };
            g.affine(y, 1., 1.)
        })
        .map(Some)
    }
}

#[test]
#[ignore = "requires Vulkan"]
fn borrowed_graph_model_and_deep_nested_blocks() -> Result<()> {
    let gpu = Gpu::new()?;
    let gain = Gain(vector(&[2.])?);
    let borrowed = Borrowed(&gain);
    let mut reg = GpuRegistry::default();
    reg.register_graph::<Gain>(|_, g, x, p| g.mul(x, p[0]))?;
    let x = gpu.upload(&vector(&[1., 2.])?)?;
    let model = gpu.accelerate_module_with(&borrowed, &reg)?;
    assert_eq!(model.forward(&x)?.to_cpu()?.data(), [2., 4.]);
    let mut deep = Deep(None);
    for _ in 0..255 {
        deep = Deep(Some(Box::new(deep)));
    }
    let model = gpu.accelerate_module(&deep)?;
    assert_eq!(model.forward(&x)?.to_cpu()?.data(), [257., 258.]);
    let dy = model.jvp(
        &[&x],
        &GraphDirection {
            inputs: &[Some(&x)],
            parameters: &[],
        },
    )?;
    assert_eq!(dy[0].to_cpu()?.data(), [1., 2.]);
    if gpu.supports_cable_f64() {
        let input = Tensor::new(vec![1., 2.], [2])?;
        let device = xiyiml_gpu::Device::Gpu(&gpu);
        let net = device.bind_f64(&deep)?;
        reg.register_graph::<Square>(|_, g, x, _| g.square(x))?;
        let square = device.bind_f64_with(&Square, &reg)?;
        assert_eq!(square.predict(&input)?.data(), [1., 4.]);
        assert_eq!(net.predict(&input)?.data(), [257., 258.]);
    }
    Ok(())
}
