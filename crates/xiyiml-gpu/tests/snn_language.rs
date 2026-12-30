use std::{env, net::TcpListener, path::Path, process::Command, time::Duration};
use xiyiml::{
    Result, Tensor,
    nn::{CpuProcessGroup, Module},
    snn::distributed::{DistributedLanguage, TcpRank, local_ranks, shard_range},
};
use xiyiml_gpu::{DataParallel, Gpu};

const WORDS: [&str; 6] = ["start", "one", "two", "three", "four", "end"];
const ROWS: &[&[usize]] = &[&[0, 1, 2, 5], &[2, 4, 2], &[3, 2, 0, 1, 4, 3, 5]];
const TIMEOUT: Duration = Duration::from_secs(90);

#[test]
#[ignore = "requires Vulkan, two tensor parallel ranks"]
fn hidden_shard_tape_and_stream_match_full_model() -> Result<()> {
    local_ranks(2, TIMEOUT, |group| {
        let rank = group.rank();
        let device = Gpu::at_index(rank % Gpu::available_devices()?.len().max(1))?;
        eprintln!("column shard {rank} {}", device.name());
        let mut shard = DistributedLanguage::plif_adam(group, &WORDS, 11, 17, 0.01, None)?
            .into_tensor_parallel()?;
        let mut reference =
            DistributedLanguage::plif_adam(standalone()?, &WORDS, 11, 17, 0.01, None)?;
        {
            let (model, mut update) = shard.split_for_backend();
            let mut replica = DataParallel::new(model, std::slice::from_ref(&device))?;
            for _ in 0..2 {
                let metrics = replica.train_language_shard(&mut update, ROWS)?;
                close(metrics.loss, reference.train_step(ROWS)?.loss);
            }
        }
        let model = device.accelerate(shard.local_model())?;
        let mut stream = model.spike_stream()?;
        let logits = reference
            .model()
            .forward(&Tensor::from_i64(vec![0, 1, 2], [1, 3])?)?;
        for i in 0..3 {
            let result = shard.logits_with(i, |id| {
                let x = device.tokens(&Tensor::from_i64(vec![id as i64], [1, 1])?)?;
                stream.forward(&x)?.to_cpu()
            })?;
            for (a, b) in result
                .data()
                .into_iter()
                .zip(logits.narrow(1, i, 1)?.data())
            {
                close(a, b);
            }
        }
        Ok(())
    })?;
    Ok(())
}

fn standalone() -> Result<CpuProcessGroup> {
    CpuProcessGroup::from_listener(TcpListener::bind("127.0.0.1:0")?, 1, TIMEOUT)
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 3e-5 * (1. + expected.abs()),
        "{actual} != {expected}"
    );
}

fn check_step(
    group: CpuProcessGroup,
    devices: &[Gpu],
    file: Option<&Path>,
    completed: u64,
) -> Result<()> {
    let rank = group.rank();
    let range = shard_range(ROWS.len(), rank, group.world_size())?;
    let mut session = DistributedLanguage::plif_adam(
        group,
        &WORDS,
        12,
        17 + rank as u64 + completed,
        0.01,
        file,
    )?;
    assert_eq!(session.steps(), completed);
    let mut reference = DistributedLanguage::plif_adam(standalone()?, &WORDS, 12, 17, 0.01, None)?;
    for _ in 0..completed {
        reference.train_step(ROWS)?;
    }
    let expected = reference.train_step(ROWS)?;
    {
        let (model, mut update) = session.split_for_backend();
        let mut replicas = DataParallel::new(model, devices)?;
        let mut invalid = ROWS[range.clone()].to_vec();
        if rank == 0 {
            invalid[0] = &[0, 99];
        }
        assert!(
            replicas
                .train_language_batch(&mut update, &invalid)
                .is_err()
        );
        let metrics = replicas.train_language_batch(&mut update, &ROWS[range])?;
        assert_eq!(metrics.valid_tokens, 11);
        close(metrics.loss, expected.loss);
        close(metrics.perplexity, expected.perplexity);
        let prompt = Tensor::from_i64(vec![0, 1, 2], [1, 3])?;
        let logits = reference.model().forward(&prompt)?;
        for gpu in replicas.replicas() {
            let mut stream = gpu.spike_stream()?;
            for _ in 0..2 {
                stream.reset();
                for i in 0..3 {
                    let x = gpu.gpu().tokens(&prompt.narrow(1, i, 1)?)?;
                    let token = stream.forward(&x)?.to_cpu()?;
                    let slice = logits.narrow(1, i, 1)?;
                    assert_eq!(token.shape(), slice.shape());
                    for (a, b) in token.data().into_iter().zip(slice.data()) {
                        close(a, b);
                    }
                }
            }
        }
    }
    assert_eq!(session.steps(), completed + 1);
    let params = session.model().parameters();
    assert_eq!(params.len(), 4);
    for (a, b) in params.iter().zip(reference.model().parameters()) {
        assert_eq!(a.shape(), b.shape());
        for (x, y) in a.data().into_iter().zip(b.data()) {
            close(x, y);
        }
    }
    if let Some(path) = file {
        session.save(path)?;
        if rank != 0 {
            assert!(!path.exists());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn local_replicas_match_full_cpu_batch() -> Result<()> {
    let devices = (0..Gpu::available_devices()?.len().min(2))
        .map(Gpu::at_index)
        .collect::<Result<Vec<_>>>()?;
    for gpu in &devices {
        eprintln!("language replica {}", gpu.name());
    }
    check_step(standalone()?, &devices, None, 0)
}

#[test]
#[ignore = "requires Vulkan, starts two independent TCP processes"]
fn tcp_restore_and_resume() -> Result<()> {
    const STEP: &str = "XIYIML_TEST_GPU_LANGUAGE_STEP";
    if let Ok(step) = env::var(STEP) {
        let spec = TcpRank::from_env()?;
        let gpu = Gpu::at_index(usize::from(Gpu::available_devices()?.len() > 1))?;
        eprintln!("worker {}", gpu.name());
        let path = env::temp_dir().join(format!(
            "xiyi-language-unused-{}.safetensors",
            std::process::id()
        ));
        return check_step(
            spec.connect(TIMEOUT)?,
            &[gpu],
            Some(&path),
            step.parse().unwrap(),
        );
    }
    let path = env::temp_dir().join(format!(
        "xiyi-language-gpu-{}.safetensors",
        std::process::id()
    ));
    assert!(!path.exists());
    let gpu = Gpu::at_index(0)?;
    eprintln!("coordinator {}", gpu.name());
    for completed in 0..2 {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let mut worker = Command::new(env::current_exe()?)
            .args([
                "--exact",
                "tcp_restore_and_resume",
                "--ignored",
                "--nocapture",
            ])
            .env("MASTER_ADDR", addr.ip().to_string())
            .env("MASTER_PORT", addr.port().to_string())
            .env("WORLD_SIZE", "2")
            .env("RANK", "1")
            .env(STEP, completed.to_string())
            .spawn()?;
        let result = CpuProcessGroup::from_listener(listener, 2, TIMEOUT).and_then(|group| {
            check_step(group, std::slice::from_ref(&gpu), Some(&path), completed)
        });
        let status = worker.wait()?;
        result?;
        assert!(status.success());
    }
    std::fs::remove_file(path)?;
    Ok(())
}
