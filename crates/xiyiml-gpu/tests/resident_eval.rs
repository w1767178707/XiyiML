use xiyiml::{
    DType, Result, Tensor,
    nn::{ForwardGraph, Linear, Module, RRelu},
    random::Rng,
};
use xiyiml_gpu::Gpu;

fn input(rows: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..rows * 5).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect(),
        vec![rows, 5],
    )
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn compact_order_crosses_submission_and_tail_boundaries() -> Result<()> {
    let gpu = Gpu::new()?;
    let rows = 199;
    let x = input(rows)?;
    let labels: Vec<_> = (0..rows).map(|i| i % 3).collect();
    let data = gpu.samples(&x, &labels)?;
    let p = Linear::new(5, 3, true, &mut Rng::new(53))?;
    p.to_dtype(DType::F32)?;
    let mut net = gpu.accelerate(&p)?;
    let mut other = gpu.accelerate(&p)?;
    let start = gpu.transfer_stats();
    let compact = data.sequential_batches(3)?;
    assert_eq!(
        gpu.transfer_stats().since(start).uploaded_bytes,
        4 * compact.steps() as u64
    );
    let pending = gpu.transfer_stats();
    assert!(gpu.batch(|| compact.accuracy(&net)).is_err());
    assert!(
        gpu.batch(|| compact.train_epochs(&mut net, 1, 0.01))
            .is_err()
    );
    let gx = gpu.upload(&x)?;
    let mut ran = false;
    let failed = gpu.batch(|| {
        net.step_many(&gx, xiyiml_gpu::Target::Classes(&labels), 0.01, 17)?;
        ran = true;
        gx.to_cpu()
    });
    assert!(ran && failed.is_err());
    assert_eq!(gpu.transfer_stats().since(pending).submissions, 0);
    let ordinary = data.batches(&(0..rows).collect::<Vec<_>>(), 3)?;
    let baseline = ordinary.predict(&net)?;
    let expected = baseline.argmax(1)?;
    let before = gpu.transfer_stats();
    let logits = compact.predict(&net)?;
    let stats = gpu.transfer_stats().since(before);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.submissions,
            stats.waits
        ),
        (0, 0, 3, 0)
    );
    assert_eq!(logits.to_cpu()?.data(), baseline.to_cpu()?.data());
    assert_eq!(compact.predict_classes(&net)?, expected);
    let start = gpu.transfer_stats();
    let score = compact.accuracy(&net)?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(
        (
            stats.uploaded_bytes,
            stats.downloaded_bytes,
            stats.submissions,
            stats.waits
        ),
        (0, 4, 3, 1)
    );
    let hits = labels.iter().zip(&expected).filter(|(a, b)| a == b).count();
    assert_eq!(score, hits as f64 / rows as f64);
    assert_eq!(
        compact.train_epoch(&mut net, 0.03)?,
        ordinary.train_epoch(&mut other, 0.03)?
    );
    assert_eq!(net.predict(&x)?.data(), other.predict(&x)?.data());
    assert!(data.sequential_batches(0).is_err());
    assert_eq!(data.sequential_batches(usize::MAX)?.steps(), 1);
    let targets = Tensor::full(&[rows, 3], 0.2, DType::F32)?;
    let data = gpu.regression(&x, &targets)?;
    let compact = data.sequential_batches(32)?;
    let ordinary = data.batches(&(0..rows).collect::<Vec<_>>(), 32)?;
    assert_eq!(
        compact.fit(&mut net, 2, 0.01)?,
        ordinary.fit(&mut other, 2, 0.01)?
    );
    assert_eq!(net.predict(&x)?.data(), other.predict(&x)?.data());
    Ok(())
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn wrong_tail_shape_is_rejected_before_adam_or_rng_updates() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = input(7)?;
    let p = Linear::new(5, 4, true, &mut Rng::new(214))?;
    let r = RRelu::new(0.2, 0.4, 55)?;
    let mut g = ForwardGraph::new();
    let a = g.apply(g.input(), &p)?;
    let b = g.apply(a, &r)?;
    g.transpose(b, 0, 1)?;
    g.to_dtype(DType::F32)?;
    let mut model = gpu.accelerate_graph(&g)?;
    let weights = p.weight.data();
    let random = r.rng_states();
    let batches = gpu.samples(&x, &[0; 7])?.sequential_batches(4)?;
    let mut adam = model.adam(Default::default())?;
    let traffic = gpu.transfer_stats();
    assert!(adam.train_epochs(&batches, 2).is_err());
    assert!(batches.predict(adam.model()).is_err());
    assert_eq!(gpu.transfer_stats().since(traffic).submissions, 0);
    assert_eq!(adam.steps(), 0);
    adam.model().sync_to_cpu()?;
    assert_eq!(weights, p.weight.data());
    assert_eq!(random, r.rng_states());
    Ok(())
}
