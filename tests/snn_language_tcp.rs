use std::{env, net::TcpListener, path::Path, process::Command, time::Duration};
use xiyiml::{
    Result, Tensor,
    nn::Module,
    optim::Adam,
    random::Rng,
    snn::distributed::{
        DistributedLanguage, LanguageModelConfig, TcpRank, local_ranks, shard_range,
    },
};

const VOCAB: [&str; 6] = ["start", "a", "b", "c", "d", "end"];
const CORPUS: &[&[usize]] = &[&[0, 1, 2, 5], &[2, 4, 2], &[3, 2, 0, 1, 4, 3, 5]];
const CHECKPOINT: &str = "XIYIML_TEST_SNN_LANGUAGE_FILE";
const STEP: &str = "XIYIML_TEST_SNN_LANGUAGE_STEP";

#[test]
#[ignore = "child process of tcp_ranks_restore_and_resume"]
fn rank_worker() -> Result<()> {
    let Some(file) = env::var_os(CHECKPOINT) else {
        return Ok(());
    };
    let path = Path::new(&file);
    let spec = TcpRank::from_env()?;
    let expected = env::var(STEP).unwrap().parse::<u64>().unwrap();
    let group = spec.connect(Duration::from_secs(30))?;
    let config = LanguageModelConfig::new(VOCAB.len(), 6);
    // Only rank zero has a file. The worker receives the optimizer, not just
    // the model weights, from the coordinator when it joins the second run.
    let mut trainer =
        config.distributed_adam(group, &VOCAB, 17 + spec.rank as u64, 0.01, Some(path))?;
    assert_eq!(trainer.steps(), expected);
    let range = shard_range(CORPUS.len(), spec.rank, spec.world_size)?;
    let updates = if expected == 0 { 2 } else { 1 };
    for _ in 0..updates {
        assert_eq!(trainer.train_step(&CORPUS[range.clone()])?.valid_tokens, 11);
    }
    trainer.save(path)?;
    if spec.rank != 0 {
        assert!(!path.exists());
    }
    let mut reference = config.build(&mut Rng::new(17))?;
    let mut adam = Adam::new(reference.parameters(), 0.01)?;
    for _ in 0..expected + updates {
        config.train_step(&mut reference, &mut adam, CORPUS)?;
    }
    for (a, b) in reference
        .parameters()
        .iter()
        .zip(trainer.model().parameters())
    {
        for (x, y) in a.data().into_iter().zip(b.data()) {
            assert!((x - y).abs() < 1e-9, "{x} != {y}");
        }
    }
    Ok(())
}

#[test]
fn tcp_ranks_restore_and_resume() -> Result<()> {
    let path = env::temp_dir().join(format!("xiyi-snn-tcp-{}.safetensors", std::process::id()));
    let worker = path.with_extension("worker.safetensors");
    assert!(!path.exists() && !worker.exists());
    for step in [0, 2] {
        let addr = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
        let mut processes = Vec::new();
        for rank in 0..2 {
            let child = Command::new(env::current_exe()?)
                .args(["--exact", "rank_worker", "--ignored", "--nocapture"])
                .env("MASTER_ADDR", addr.ip().to_string())
                .env("MASTER_PORT", addr.port().to_string())
                .env("WORLD_SIZE", "2")
                .env("RANK", rank.to_string())
                .env(STEP, step.to_string())
                .env(CHECKPOINT, if rank == 0 { &path } else { &worker })
                .spawn()?;
            processes.push(child);
        }
        let statuses = processes
            .into_iter()
            .map(|mut p| p.wait())
            .collect::<std::io::Result<Vec<_>>>()?;
        assert!(
            statuses.iter().all(|s| s.success()),
            "worker status {statuses:?}"
        );
        assert!(path.is_file());
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
fn ranks_reject_different_vocabularies_before_collective_training() -> Result<()> {
    local_ranks(2, Duration::from_secs(10), |group| {
        let mut words = VOCAB;
        if group.rank() == 1 {
            words.swap(1, 2);
        }
        assert!(
            LanguageModelConfig::new(words.len(), 4)
                .distributed_adam(group, &words, 15, 0.01, None)
                .is_err()
        );
        Ok(())
    })?;
    Ok(())
}

#[test]
fn tcp_rank_requires_explicit_trust_for_non_loopback() {
    let rank = TcpRank {
        coordinator: "192.0.2.1:29530".parse().unwrap(),
        rank: 0,
        world_size: 1,
    };
    assert!(
        rank.connect(Duration::from_secs(1))
            .unwrap_err()
            .to_string()
            .contains("loopback")
    );
    for address in ["0.0.0.0:29530", "127.0.0.1:0", "[::]:29530"] {
        let config = TcpRank {
            coordinator: address.parse().unwrap(),
            ..rank
        };
        assert!(config.connect_trusted(Duration::from_secs(1)).is_err());
    }
}

#[test]
fn plif_backend_rejects_invalid_rank_and_retries_with_weighted_gradients() -> Result<()> {
    let snapshots = local_ranks(2, Duration::from_secs(10), |group| {
        let rank = group.rank();
        let mut trainer =
            DistributedLanguage::plif_adam(group, &VOCAB, 5, 13 + rank as u64, 0.01, None)?;
        let before = trainer
            .model()
            .parameters()
            .into_iter()
            .flat_map(|p| p.data())
            .collect::<Vec<_>>();
        {
            let (_, mut update) = trainer.split_for_backend();
            let batch = |params: &[Tensor], value: f64| -> Result<_> {
                let grads = params
                    .iter()
                    .map(|p| Tensor::full(&p.shape(), value, p.dtype()))
                    .collect::<Result<Vec<_>>>()?;
                Ok((1 + 2 * rank, 2. + rank as f64, grads))
            };
            assert!(
                update
                    .step_with(|_, params| {
                        let mut data = batch(params, 1.)?;
                        if rank == 1 {
                            data.2.pop();
                        }
                        Ok(data)
                    })
                    .is_err()
            );
            assert!(
                update
                    .step_with(|_, params| { batch(params, if rank == 1 { f64::NAN } else { 1. }) })
                    .is_err()
            );
            let metrics = update.step_with(|_, params| {
                // The unweighted sum is positive, the token-weighted mean is negative.
                batch(params, if rank == 0 { 2. } else { -1. })
            })?;
            assert_eq!(metrics.valid_tokens, 4);
            assert_eq!(metrics.loss, 2.75);
        }
        assert_eq!(trainer.steps(), 1);
        let after = trainer
            .model()
            .parameters()
            .into_iter()
            .flat_map(|p| p.data())
            .collect::<Vec<_>>();
        for (&a, b) in after.iter().zip(before) {
            assert!((a - b - 0.01).abs() < 1e-6);
        }
        Ok(after)
    })?;
    assert_eq!(snapshots[0], snapshots[1]);
    Ok(())
}
