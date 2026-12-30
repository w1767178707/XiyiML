//! Regenerate the CUDA reference with python -B tools/generate_gpu_sync_batch.py.
use std::{net::TcpListener, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    nn::{CpuProcessGroup, Module, SyncBatchNorm},
};
use xiyiml_gpu::{Device, Gpu};

fn values(key: &str) -> Vec<f64> {
    let data = include_str!("fixtures/sync_batch64.tsv")
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .find(|(name, _)| *name == key)
        .unwrap()
        .1;
    data.split(',').map(|v| v.parse().unwrap()).collect()
}

fn close(got: &Tensor, expected: &[f64]) {
    assert_eq!(got.dtype(), DType::F64);
    assert_eq!(got.numel(), expected.len());
    for (a, b) in got.data().into_iter().zip(expected) {
        assert!((a - b).abs() < 1e-11 * (1. + b.abs()), "{a} != {b}");
    }
}

fn worker(group: CpuProcessGroup) -> Result<()> {
    let gpu = Gpu::new()?;
    let r = group.rank();
    let data = |key: &str| values(&format!("{key}_{r}"));
    let mut cpu = SyncBatchNorm::new(2, 1.234567891e-5, None, group.clone())?;
    let mut model = SyncBatchNorm::new(2, 1.234567891e-5, None, group.clone())?;
    for layer in [&model, &cpu] {
        layer.to_dtype(DType::F64)?;
        layer.local_norm().weight.assign(&values("weight"))?;
        layer.local_norm().bias.assign(&values("bias"))?;
    }
    assert!(Device::Gpu(&gpu).bind_f64(&model).is_err());
    let shape = [r + 1, 2, 3];
    let x = Tensor::new(data("x"), shape)?;
    let dy = Tensor::new(data("dy"), shape)?;
    let input = gpu.upload_f64(&x)?;
    let invalid = if r == 0 {
        input.reshape(&[1, 3, 2])?
    } else {
        input.clone()
    };
    // A bad shard is rejected on both ranks without touching the counter.
    assert!(invalid.sync_batch_norm(&model).is_err());
    assert_eq!(model.local_norm().num_batches_tracked.data_i64()?, [0]);
    x.set_requires_grad(true)?;
    let y = cpu.forward(&x)?;
    let batch = input.sync_batch_norm(&model)?;
    let output = batch.output().to_cpu()?;
    close(&output, &data("y"));
    close(&output, &y.data());
    y.backward_with_grad(&dy.data())?;
    assert!(batch.vjp(&invalid).is_err());
    let grads = batch.vjp(&gpu.upload_f64(&dy)?)?;
    let dx = grads.input.to_cpu()?;
    close(&dx, &x.grad().unwrap());
    close(&dx, &data("dx"));
    let (dw, db) = grads.affine.unwrap();
    for (name, grad, param) in [
        ("dw", dw, &cpu.local_norm().weight),
        ("db", db, &cpu.local_norm().bias),
    ] {
        let host = grad.to_cpu()?;
        close(&host, &data(name));
        close(&host, &param.grad().unwrap());
    }
    close(&model.local_norm().running_mean, &values("mean"));
    close(&model.local_norm().running_var, &values("var"));
    assert_eq!(model.local_norm().num_batches_tracked.data_i64()?, [1]);
    model.eval();
    cpu.eval();
    let eval = input.sync_batch_norm(&model)?.output().to_cpu()?;
    close(&eval, &data("eval"));
    close(&eval, &cpu.forward(&x)?.data());

    let no_affine = SyncBatchNorm::new(2, 1e-5, Some(0.1), group)?
        .affine(false)
        .track_running_stats(false);
    no_affine.to_dtype(DType::F64)?;
    let expected = no_affine.forward(&x)?;
    let norm = input.sync_batch_norm(&no_affine)?;
    close(&norm.output().to_cpu()?, &expected.data());
    assert!(norm.vjp(&gpu.upload_f64(&dy)?)?.affine.is_none());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan F64 and loopback TCP"]
fn sync_batch_norm_f64_matches_cpu_and_cuda_on_unequal_ranks() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let timeout = Duration::from_secs(75);
    let peer = std::thread::spawn(move || worker(CpuProcessGroup::connect(addr, 1, 2, timeout)?));
    let local = worker(CpuProcessGroup::from_listener(listener, 2, timeout)?);
    let remote = peer.join().unwrap();
    local?;
    remote
}
