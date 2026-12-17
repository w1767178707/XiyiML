use xiyiml::{
    DType, Result, Tensor,
    nn::{self, Module, StepMode},
    random::Rng,
    snn::{Neuron, SpikingLayer},
};
use xiyiml_gpu::{Accelerate, Gpu, TransferStats};

fn data(shape: &[usize], seed: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..shape.iter().product())
            .map(|i| ((i * 17 + seed) % 73) as f32 / 16. - 1.25)
            .collect(),
        shape.to_vec(),
    )
}

fn close(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.data().iter().zip(expected.data()) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} vs {b}");
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn custom_graph_stream_updates_without_overwriting_results() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Linear::new(9, 9, true, &mut Rng::new(12))?;
    let mut graph = nn::ForwardGraph::new();
    let x = graph.input();
    let h = graph.apply(x, &layer)?;
    let v = graph.apply(h, &nn::Silu)?;
    graph.add(v, x)?;
    graph.to_dtype(DType::F32)?;
    let fast = gpu.accelerate_graph(&graph)?;
    let a = data(&[5, 9], 0)?;
    let b = data(&[9, 5], 19)?.transpose(0, 1)?;
    let ya = graph.forward(&a)?;
    let yb = graph.forward(&b)?;
    let start = gpu.transfer_stats();
    let mut session = fast.bind_host(&a)?;
    assert_eq!(session.input_shape(), a.shape());
    assert_eq!(session.output_shape(), ya.shape());
    assert!(session.snapshot().is_err());
    session.replay()?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 180,
            submissions: 1,
            ..Default::default()
        }
    );
    let old = session.snapshot()?;
    let start = gpu.transfer_stats();
    session.write_input(&b)?;
    assert!(session.snapshot().is_err());
    close(&session.predict()?, &yb);
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 180,
            downloaded_bytes: 180,
            submissions: 1,
            waits: 1
        }
    );
    let start = gpu.transfer_stats();
    for _ in 0..2 {
        assert_eq!(session.classify()?, yb.argmax(1)?);
    }
    let out = session.into_output()?;
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            downloaded_bytes: 40,
            submissions: 2,
            waits: 2,
            ..Default::default()
        }
    );
    close(&old.to_cpu()?, &ya);
    close(&out.to_cpu()?, &yb);
    let keep = fast.forward(&gpu.upload(&a)?)?;
    let gb = gpu.upload(&b)?;
    let start = gpu.transfer_stats();
    close(&fast.predict(&b)?, &yb);
    assert_eq!(fast.classify(&gb)?, yb.argmax(1)?);
    assert_eq!(
        gpu.transfer_stats().since(start),
        TransferStats {
            uploaded_bytes: 180,
            downloaded_bytes: 200,
            submissions: 2,
            waits: 2,
        }
    );
    close(&keep.to_cpu()?, &ya);
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_mlp_and_spike_chain_reuse() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng::new(700);
    let mlp = nn::Sequential::new()
        .add(nn::Linear::new(9, 16, true, &mut rng)?)
        .add(nn::Relu)
        .add(nn::Linear::new(16, 3, false, &mut rng)?);
    let mut lif = SpikingLayer::rate(Neuron::lif(2., true, Default::default())?);
    lif.set_step_mode(StepMode::BatchFirst);
    let spiking = nn::Sequential::new().add(lif).add(nn::Tanh);
    let a = data(&[4, 7, 9], 12)?;
    let b = data(&[4, 7, 9], 35)?;
    let gx = gpu.upload(&a)?;
    for net in [mlp, spiking] {
        net.to_dtype(DType::F32)?;
        let fast = net.accelerate(&gpu)?;
        let start = gpu.transfer_stats();
        let mut resident = fast.bind_inference(&gx)?;
        assert!(resident.write_input(&b).is_err());
        for _ in 0..3 {
            resident.replay()?;
        }
        let owned = resident.into_output()?;
        assert_eq!(
            gpu.transfer_stats().since(start),
            TransferStats {
                submissions: 3,
                ..Default::default()
            }
        );
        let mut stream = fast.bind_host(&a)?;
        close(&stream.predict()?, &net.forward(&a)?);
        stream.write_input(&b)?;
        close(&stream.predict()?, &net.forward(&b)?);
        close(&fast.predict(&b)?, &net.forward(&b)?);
        close(&owned.to_cpu()?, &net.forward(&a)?);
    }
    close(&gx.to_cpu()?, &a);
    Ok(())
}

#[derive(Debug)]
struct CpuOnly;
impl Module for CpuOnly {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.clone())
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn input_views_reject_invalid_updates_and_mixed_routes() -> Result<()> {
    let gpu = Gpu::new()?;
    let a = data(&[2, 3, 4], 0)?;
    let b = data(&[2, 3, 4], 17)?;
    let fast = nn::Identity.accelerate(&gpu)?;
    let mut slot = fast.bind_host(&a)?;
    assert!(slot.classify().is_err());
    assert!(fast.bind_host(&a.to_dtype(DType::F64)?).is_err());
    assert!(fast.bind_host(&b)?.into_output().is_err());
    slot.replay()?;
    assert!(slot.write_input(&a.to_dtype(DType::F64)?).is_err());
    assert!(slot.write_input(&data(&[6, 4], 0)?).is_err());
    let old = slot.snapshot()?;
    slot.write_input(&b)?;
    slot.replay()?;
    close(&old.to_cpu()?, &a);
    close(&slot.into_output()?.to_cpu()?, &b);
    assert!(fast.bind_inference(&Gpu::new()?.upload(&b)?).is_err());
    let mixed = nn::Sequential::new().add(nn::Relu).add(CpuOnly);
    let fallback = gpu.hybrid(&mixed)?;
    assert!(fallback.bind_host(&a).is_err());
    assert!(fallback.bind_inference(&gpu.upload(&a)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn resident_token_checks_survive_recording() -> Result<()> {
    let gpu = Gpu::new()?;
    let layer = nn::Embedding::new(7, 5, &mut Rng::new(2))?;
    layer.to_dtype(DType::F32)?;
    let fast = layer.accelerate(&gpu)?;
    let ids = Tensor::from_i64(vec![0, 4, 3, 6], vec![2, 2])?;
    let mut session = fast.bind_inference(&gpu.tokens(&ids)?)?;
    assert!(session.write_input(&data(&[2, 2], 1)?).is_err());
    assert!(
        fast.bind_inference(&gpu.tokens(&Tensor::from_i64(vec![7], vec![1])?)?)
            .is_err()
    );
    close(&session.predict()?, &layer.forward(&ids)?);
    Ok(())
}
