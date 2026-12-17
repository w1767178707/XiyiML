use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{self, ForwardGraph, Linear, Module, StepMode},
    optim::{Optimizer, Sgd},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Activation, Gpu, Target, TransferStats};

fn input(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 173 + 11) % 131) as f32 / 37. - 1.4)
            .collect(),
        shape.to_vec(),
    )
}
fn close(x: &Tensor, y: &Tensor) {
    assert_eq!(x.shape(), y.shape());
    for (i, (a, b)) in x.data().into_iter().zip(y.data()).enumerate() {
        assert!((a - b).abs() < 5e-5 * (1. + b.abs()), "{i} {a} vs {b}");
    }
}
fn train(gpu: &Gpu, g: &ForwardGraph<'_>, inputs: &[Tensor]) -> Result<()> {
    g.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(g)?;
    let mut opt = Sgd::new(g.parameters(), 0.025)?;
    for x in inputs {
        opt.zero_grad();
        let y = g.forward(x)?;
        let labels = (0..y.shape()[0])
            .map(|i| i % y.shape()[1])
            .collect::<Vec<_>>();
        let objective = loss::cross_entropy(&y, &labels)?;
        objective.backward()?;
        opt.step()?;
        let gx = gpu.upload(x)?;
        let target = gpu.class_labels(&labels)?;
        let start = gpu.transfer_stats();
        let actual = model.forward(&gx)?;
        let val = model.step(&gx, Target::Resident(&target), 0.025)?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 2,
                ..Default::default()
            }
        );
        close(&actual.to_cpu()?, &y);
        close(&val.to_cpu()?, &objective);
    }
    let params = g.parameters().iter().map(Tensor::copy).collect::<Vec<_>>();
    model.sync_to_cpu()?;
    for (a, b) in params.iter().zip(g.parameters()) {
        close(a, &b);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn fused_gates_and_shared_residuals_train() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(55);
    for (width, residual) in [(7, true), (7, false), (1, true)] {
        let h = Linear::new(7, 7, true, &mut rng)?;
        let p = Linear::new(7, width, true, &mut rng)?;
        let mut g = ForwardGraph::new();
        let x = g.input();
        let y = g.apply(x, &h)?;
        let y = g.apply(y, &nn::Relu)?;
        let raw = g.apply(y, &p)?;
        let gate = g.apply(raw, &nn::Sigmoid)?;
        let product = g.mul(y, gate)?;
        if residual {
            g.add(product, y)?;
        }
        g.to_dtype(DType::F32)?;
        let report = gpu.accelerate_graph(&g)?.fusion_report();
        assert_eq!(report.gated_products, usize::from(!residual));
        assert_eq!(report.gated_residuals, usize::from(residual));
        assert_eq!(report.affine_relu, 1);
        train(
            &gpu,
            &g,
            &[input(&[11, 7])?, input(&[1, 7])?, input(&[11, 7])?],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn gate_and_projection_with_other_consumers_are_left_intact() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(5);
    let p = Linear::new(5, 5, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &p)?;
    let r = g.apply(a, &nn::Relu)?;
    let b = g.apply(r, &p)?;
    let s = g.apply(b, &nn::Tanh)?;
    let product = g.mul(s, r)?;
    let skip = g.add(product, s)?;
    g.add(skip, a)?;
    g.to_dtype(DType::F32)?;
    assert_eq!(
        gpu.accelerate_graph(&g)?.fusion_report(),
        Default::default()
    );
    train(&gpu, &g, &[input(&[4, 5])?, input(&[7, 5])?])
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn mean_over_spikes_preserves_temporal_layout_and_plif_gradients() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(438);
    for (mode, axis) in [
        (StepMode::BatchFirst, 1),
        (StepMode::TimeMajor, 0),
        (StepMode::TimeLast, -1),
    ] {
        let h = Linear::new(4, 6, true, &mut rng)?;
        let mut cell = SpikingLayer::sequence(Neuron::parametric_lif(
            2.,
            true,
            Default::default(),
            DType::F32,
        )?);
        cell.set_step_mode(mode);
        let mut g = ForwardGraph::new();
        let x = g.apply(g.input(), &h)?;
        let x = match mode {
            StepMode::TimeLast => g.transpose(x, 1, 2)?,
            StepMode::TimeMajor => g.transpose(x, 0, 1)?,
            _ => x,
        };
        let y = g.apply(x, &cell)?;
        g.mean_dim(y, axis, false)?;
        g.to_dtype(DType::F32)?;
        assert_eq!(gpu.accelerate_graph(&g)?.fusion_report().spike_means, 1);
        train(
            &gpu,
            &g,
            &[input(&[5, 7, 4])?, input(&[2, 35, 4])?, input(&[5, 7, 4])?],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn shared_spikes_keep_all_time_steps() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut cell = SpikingLayer::sequence(Neuron::lif(2., true, Default::default())?);
    cell.set_step_mode(StepMode::TimeLast);
    let mut g = ForwardGraph::new();
    let x = g.input();
    let spikes = g.apply(x, &cell)?;
    let a = g.mean_dim(spikes, -1, false)?;
    let b = g.sum_dim(spikes, -1, false)?;
    g.add(a, b)?;
    let model = gpu.accelerate_graph(&g)?;
    assert_eq!(model.fusion_report().spike_means, 0);
    for dims in [[2, 7, 15], [3, 11, 35]] {
        let x = input(&dims)?;
        close(&model.predict(&x)?, &g.forward(&x)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn device_gates_match_individual_ops_including_broadcast() -> Result<()> {
    use Activation::*;
    let gpu = Gpu::new()?;
    let x = gpu.upload(&input(&[13, 23])?)?;
    let value = gpu.upload(&input(&[13, 23])?)?;
    let bias = gpu.upload(&input(&[1, 23])?)?;
    let column = gpu.upload(&input(&[13, 1])?)?;
    for op in [
        Relu,
        Sigmoid,
        Tanh,
        Silu,
        Gelu,
        GeluTanh,
        Relu6,
        Selu,
        Mish,
        Hardsigmoid,
        Hardswish,
        LogSigmoid,
        Softsign,
        Hardtanh {
            min: -0.6,
            max: 0.5,
        },
        LeakyRelu(0.15),
        Elu(1.2),
        Celu(0.7),
        Threshold {
            threshold: -0.3,
            value: 0.25,
        },
        Hardshrink(0.4),
        Softshrink(0.4),
        Softplus {
            beta: 1.1,
            threshold: 10.0,
        },
    ] {
        let start = gpu.transfer_stats();
        let result = x.gated_mul(op, &value, Some(&x))?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 1,
                ..Default::default()
            }
        );
        let expected = x.activate(op)?.mul(&value)?.add(&x)?;
        close(&result.to_cpu()?, &expected.to_cpu()?);
    }
    let result = column.gated_mul(Sigmoid, &bias, Some(&x))?;
    close(
        &result.to_cpu()?,
        &column.activate(Sigmoid)?.mul(&bias)?.add(&x)?.to_cpu()?,
    );
    assert!(x.gated_mul(Celu(-1.), &value, None).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn swiglu_and_separated_gates_fuse_in_shared_training_graphs() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(55);
    let block = nn::SwiGlu::new(7, 19, 7, &mut rng)?;
    block.to_dtype(DType::F32)?;
    let x = input(&[11, 7])?;
    let model = gpu.accelerate(&block)?;
    assert_eq!(model.fusion_report().gated_products, 1);
    close(&model.predict(&x)?, &block.forward(&x)?);
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &block)?;
    let b = g.apply(a, &block)?;
    g.add(a, b)?;
    assert_eq!(gpu.accelerate_graph(&g)?.fusion_report().gated_products, 2);
    train(&gpu, &g, &[x, input(&[2, 7])?])?;

    let gate = Linear::new(7, 7, true, &mut rng)?;
    let value = Linear::new(7, 7, true, &mut rng)?;
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &gate)?;
    let sig = g.apply(a, &nn::Sigmoid)?;
    let b = g.apply(g.input(), &value)?;
    let v = g.tanhshrink(b)?;
    let product = g.mul(v, sig)?;
    g.add(product, a)?;
    g.to_dtype(DType::F32)?;
    assert_eq!(gpu.accelerate_graph(&g)?.fusion_report().gated_residuals, 1);
    train(&gpu, &g, &[input(&[9, 7])?, input(&[4, 7])?])
}
