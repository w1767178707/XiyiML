use std::{net::TcpListener, process::Command, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    nn::{CpuProcessGroup, Linear, Module, ShardedOptimizer},
    optim::{Adam, AdamConfig, Optimizer, SgdConfig},
    random::Rng,
};

const TIMEOUT: Duration = Duration::from_secs(30);

fn run_rank(group: CpuProcessGroup) -> Result<()> {
    let rank = group.rank();
    let r = rank as f64;
    assert_eq!(
        group.broadcast_f64("init", if rank == 0 { &[1., -2.] } else { &[] })?,
        [1., -2.]
    );
    assert_eq!(
        group.all_gather("ids", &[r, r + 1.])?,
        [0., 1., 1., 2., 2., 3.]
    );
    assert!(group.all_gather("empty", &[])?.is_empty());
    let send: Vec<_> = (0..6).map(|i| i as f64 + r).collect();
    assert_eq!(
        group.reduce_scatter_sum("sums", &send)?,
        [6. * r + 3., 6. * r + 6.]
    );
    group.barrier("before-training")?;
    for dtype in [DType::F64, DType::F32] {
        let make = |seed| {
            let layer = Linear::new(7, 2, true, &mut Rng::new(seed))?;
            layer.to_dtype(dtype)?;
            Ok::<_, xiyiml::Error>(layer)
        };
        let model = make(7 + rank as u64)?;
        let reference = make(7)?;
        let cfg = AdamConfig {
            amsgrad: true,
            weight_decay: 0.01,
            decoupled_weight_decay: true,
            ..AdamConfig::default()
        };
        let mut opt = ShardedOptimizer::adam(&model, group.clone(), cfg.clone(), 5)?;
        let mut expected = Adam::with_config(reference.parameters(), cfg)?;
        assert_eq!(opt.bucket_count(), 3);
        assert_eq!(opt.local_elements(), [6, 6, 4][rank]);
        for step in 0..3 {
            opt.zero_grad();
            expected.zero_grad();
            model.weight.set_grad(vec![r + 1.; 14])?;
            reference.weight.set_grad(vec![14. / 6.; 14])?;
            // Bias is unused everywhere on step one. Only rank two uses it otherwise.
            if step != 1 {
                if rank == 2 {
                    model.bias.as_ref().unwrap().set_grad(vec![2., 4.])?;
                }
                reference.bias.as_ref().unwrap().set_grad(vec![1., 2.])?;
            }
            opt.step(rank + 1)?;
            expected.step()?;
            for (p, q) in model.parameters().iter().zip(reference.parameters()) {
                for (a, b) in p.data().into_iter().zip(q.data()) {
                    assert!((a - b).abs() < 1e-7, "{a} != {b}");
                }
            }
        }
        assert_eq!(opt.steps(), 3);
    }
    // Ranks one and two own no elements of this scalar.
    let scalar = Linear::new(1, 1, false, &mut Rng::new(5))?;
    scalar.weight.assign(&[2.])?;
    let mut opt = ShardedOptimizer::sgd(
        &scalar,
        group.clone(),
        SgdConfig {
            learning_rate: 0.1,
            momentum: 0.9,
            ..SgdConfig::default()
        },
        1,
    )?;
    assert_eq!(opt.local_elements(), usize::from(rank == 0));
    opt.step_with_gradients(1, &[Some(Tensor::full(&[1, 1], r, DType::F64)?)])?;
    assert!((scalar.weight.item()? - 1.9).abs() < 1e-12);
    assert!(scalar.weight.grad().is_none());
    scalar
        .weight
        .set_grad(vec![if rank == 1 { f64::NAN } else { 1. }])?;
    assert!(opt.step(1).is_err());
    assert_eq!(opt.steps(), 1);
    assert!((scalar.weight.item()? - 1.9).abs() < 1e-12);
    Ok(())
}

#[test]
fn three_process_collectives_and_sharded_adamw() -> Result<()> {
    const ADDR: &str = "XIYIML_SHARD_TEST_ADDR";
    if let Ok(raw) = std::env::var(ADDR) {
        let addr = raw.parse::<std::net::SocketAddr>().unwrap();
        assert!(addr.ip().is_loopback());
        let rank = std::env::var("XIYIML_SHARD_TEST_RANK")
            .unwrap()
            .parse()
            .unwrap();
        return run_rank(CpuProcessGroup::connect_trusted(addr, rank, 3, TIMEOUT)?);
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let mut children = vec![];
    for i in 1..3 {
        children.push(
            Command::new(std::env::current_exe()?)
                .args(["--exact", "three_process_collectives_and_sharded_adamw"])
                .env(ADDR, listener.local_addr()?.to_string())
                .env("XIYIML_SHARD_TEST_RANK", i.to_string())
                .spawn()?,
        );
    }
    let primary = CpuProcessGroup::from_trusted_listener(listener, 3, TIMEOUT).and_then(run_rank);
    let results = children
        .iter_mut()
        .map(|c| c.wait())
        .collect::<std::io::Result<Vec<_>>>()?;
    primary?;
    assert!(results.iter().all(|s| s.success()));
    Ok(())
}

#[test]
fn explicit_transport_and_schema_guards() -> Result<()> {
    assert!(CpuProcessGroup::connect("192.0.2.1:1".parse().unwrap(), 0, 1, TIMEOUT).is_err());
    assert!(CpuProcessGroup::connect_trusted("0.0.0.0:0".parse().unwrap(), 0, 1, TIMEOUT).is_err());
    for malformed in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let peer = std::thread::spawn(move || -> Result<()> {
            let group = CpuProcessGroup::connect(addr, 1, 2, TIMEOUT)?;
            if malformed {
                assert!(group.reduce_scatter_sum("same", &[1.]).is_err());
            } else {
                assert!(group.all_gather("same", &[1., 2.]).is_err());
            }
            Ok(())
        });
        let group = CpuProcessGroup::from_listener(listener, 2, TIMEOUT)?;
        assert!(group.reduce_scatter_sum("same", &[1., 2.]).is_err());
        assert!(group.barrier("after-error").is_err());
        peer.join().unwrap()?;
    }
    Ok(())
}
