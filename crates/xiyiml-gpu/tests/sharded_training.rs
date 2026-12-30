use std::{net::TcpListener, process::Command, time::Duration};
use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{CpuProcessGroup, Linear, Module, Relu, Sequential, ShardedOptimizer},
    optim::{Adam, AdamConfig, Optimizer},
    random::Rng,
};
use xiyiml_gpu::{DataParallel, Gpu};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} != {b}");
}

fn compare(a: &impl Module, b: &impl Module) {
    for (x, y) in a.parameters().iter().zip(b.parameters()) {
        assert_eq!(x.shape(), y.shape());
        for (s, t) in x.data().into_iter().zip(y.data()) {
            close(s, t);
        }
    }
}

fn features(n: usize, d: usize) -> Result<Tensor> {
    Tensor::from_f32_values(
        (0..n * d)
            .map(|i| ((i * 17 + 3) % 31) as f32 / 17. - 0.7)
            .collect(),
        vec![n, d],
    )
}

fn train(group: CpuProcessGroup, device: usize) -> Result<()> {
    let rank = group.rank();
    let gpu = Gpu::at_index(device)?;
    eprintln!("rank {rank} runs on {}", gpu.name());
    let model = Linear::new(2, 3, true, &mut Rng::new(13 + rank as u64))?;
    let reference = Linear::new(2, 3, true, &mut Rng::new(13))?;
    for m in [&model, &reference] {
        m.to_dtype(DType::F32)?;
    }
    let config = AdamConfig {
        decoupled_weight_decay: true,
        weight_decay: 0.001,
        learning_rate: 0.02,
        ..AdamConfig::default()
    };
    let mut optimizer = Adam::with_config(reference.parameters(), config.clone())?;
    let local = DataParallel::new(&model, std::slice::from_ref(&gpu))?;
    let shards = ShardedOptimizer::adam(&model, group.clone(), config, 4)?;
    assert_eq!(shards.local_elements(), [5, 4][rank]);
    let mut runner = local.with_sharded_optimizer(shards)?;
    let x = features(14, 2)?;
    let labels: Vec<_> = (0..14).map(|i| i % 3).collect();
    let rows = if rank == 0 { 0..9 } else { 9..14 };
    let batch = x.narrow(0, rows.start, rows.len())?;
    let target = &labels[rows];
    let mut bad = target.to_vec();
    if rank == 1 {
        *bad.last_mut().unwrap() = 3;
    }
    assert!(
        runner
            .train_batch_microbatched(&batch, &bad, 0.02, 3)
            .is_err()
    );
    assert_eq!(runner.sharded_optimizer().unwrap().steps(), 0);
    compare(&model, &reference);
    for step in 1..=3 {
        optimizer.zero_grad();
        let expected = loss::cross_entropy(&reference.forward(&x)?, &labels)?;
        expected.backward()?;
        optimizer.step()?;
        close(
            runner.train_batch_microbatched(&batch, target, 0.02, 3)?,
            expected.item()?,
        );
        runner.sync_to_cpu()?;
        assert_eq!(runner.sharded_optimizer().unwrap().steps(), step);
        compare(&model, &reference);
        let prediction = runner.replicas()[0].predict(&x)?;
        for (a, b) in prediction
            .data()
            .into_iter()
            .zip(reference.forward(&x)?.data())
        {
            close(a, b);
        }
    }
    group.barrier("end-test")
}

#[test]
#[ignore = "requires two Vulkan hardware adapters"]
fn two_process_two_adapters_offloaded_adamw() -> Result<()> {
    const ADDRESS: &str = "XIYIML_TEST_SHARDED_GPU";
    let timeout = Duration::from_secs(90);
    // tools/check_training_hardware.py can launch one rank per process.
    // A local device index does not have to equal the global rank.
    if let Ok(raw) = std::env::var("XIYIML_VERIFY_COORDINATOR") {
        let addr = raw.parse::<std::net::SocketAddr>().unwrap();
        let rank = std::env::var("XIYIML_VERIFY_RANK")
            .unwrap()
            .parse()
            .unwrap();
        let device = std::env::var("XIYIML_VERIFY_DEVICE")
            .unwrap()
            .parse()
            .unwrap();
        assert!(addr.port() > 0);
        let group = if addr.ip().is_loopback() {
            CpuProcessGroup::connect(addr, rank, 2, timeout)?
        } else {
            assert_eq!(std::env::var("XIYIML_VERIFY_TRUSTED").as_deref(), Ok("1"));
            CpuProcessGroup::connect_trusted(addr, rank, 2, timeout)?
        };
        train(group, device)?;
        eprintln!("verified rank={rank} device={device}");
        return Ok(());
    }
    if let Ok(raw) = std::env::var(ADDRESS) {
        let addr = raw.parse::<std::net::SocketAddr>().unwrap();
        assert!(addr.ip().is_loopback());
        return train(CpuProcessGroup::connect(addr, 1, 2, timeout)?, 1);
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "two_process_two_adapters_offloaded_adamw",
            "--ignored",
            "--nocapture",
        ])
        .env(ADDRESS, listener.local_addr()?.to_string())
        .spawn()?;
    let result = CpuProcessGroup::from_listener(listener, 2, timeout).and_then(|g| train(g, 0));
    let child = child.wait()?;
    result?;
    assert!(child.success());
    Ok(())
}

#[test]
#[ignore = "requires two Vulkan hardware adapters"]
fn microbatch_allocator_samples_and_single_global_update() -> Result<()> {
    let devices = [Gpu::at_index(0)?, Gpu::at_index(1)?];
    let build = || -> Result<Sequential> {
        let mut rng = Rng::new(91);
        let model = Sequential::new()
            .add(Linear::new(32, 512, true, &mut rng)?)
            .add(Relu)
            .add(Linear::new(512, 8, true, &mut rng)?);
        model.to_dtype(DType::F32)?;
        Ok(model)
    };
    let x = features(1025, 32)?;
    let labels: Vec<_> = (0..1025).map(|i| i % 8).collect();
    let full = build()?;
    let micro = build()?;
    let mut a = DataParallel::new(&full, &devices)?;
    let mut b = DataParallel::new(&micro, &devices)?;
    assert!(b.train_batch_microbatched(&x, &labels, 0.01, 0).is_err());
    let (full_loss, large) = a.train_batch_profiled(&x, &labels, 0.01, usize::MAX)?;
    a.sync_to_cpu()?;
    for gpu in &devices {
        gpu.synchronize()?;
        assert!(gpu.trim_memory() > 0);
    }
    let (micro_loss, small) = b.train_batch_profiled(&x, &labels, 0.01, 64)?;
    b.sync_to_cpu()?;
    close(full_loss, micro_loss);
    compare(&full, &micro);
    for (rank, gpu) in devices.iter().enumerate() {
        eprintln!(
            "{} sampled live bytes at loss: {:?} vs {:?}",
            gpu.name(),
            large[rank],
            small[rank]
        );
        if let (Some(full), Some(micro)) = (large[rank], small[rank]) {
            assert!(micro < full);
        }
    }
    Ok(())
}
