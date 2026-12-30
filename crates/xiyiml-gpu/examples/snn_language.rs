//! Train a small PLIF language model on local Vulkan devices, or start
//! independent TCP ranks. See docs/snn-language.md for launch commands.
#[path = "../../../examples/snn_language/common.rs"]
mod common;

use common::{CORPUS, WORDS, tcp_training};
use std::{env, net::TcpListener, path::Path, time::Duration};
use xiyiml::{
    Error, Result, Tensor,
    nn::CpuProcessGroup,
    snn::distributed::{DistributedLanguage, shard_range},
};
use xiyiml_gpu::{Accelerated, DataParallel, Gpu};

fn devices() -> Result<Vec<Gpu>> {
    let Some(indices) = env::var_os("XIYIML_GPUS") else {
        return Ok(vec![Gpu::new()?]);
    };
    let usage = || {
        Error::InvalidArgument("expected distinct local GPU indices, e.g. XIYIML_GPUS=0,1".into())
    };
    let mut selected = Vec::new();
    for index in indices.to_str().ok_or_else(usage)?.split(',') {
        let i = index.trim().parse::<usize>().map_err(|_| usage())?;
        if selected.contains(&i) {
            return Err(usage());
        }
        selected.push(i);
    }
    selected.into_iter().map(Gpu::at_index).collect()
}

fn decode(net: &Accelerated<'_>) -> Result<()> {
    let mut stream = net.spike_stream()?;
    let token = |id: usize| {
        net.gpu()
            .tokens(&Tensor::from_i64(vec![id as i64], [1, 1])?)
    };
    for prompt in [2, 4] {
        stream.reset();
        stream.forward(&token(0)?)?;
        let mut id = prompt;
        let mut text = WORDS[id].to_owned();
        for _ in 0..12 {
            id = stream.forward(&token(id)?)?.argmax(2)?[0];
            if id == WORDS.len() - 1 {
                break;
            }
            text.push_str(WORDS[id]);
        }
        println!("{text}");
    }
    Ok(())
}

fn run(group: CpuProcessGroup, path: Option<&Path>, steps: u64) -> Result<()> {
    group.barrier(&format!("plif-language/steps/{steps}"))?;
    let rank = group.rank();
    let rows = &CORPUS[shard_range(CORPUS.len(), rank, group.world_size())?];
    let mut session = DistributedLanguage::plif_adam(group.clone(), &WORDS, 24, 17, 0.02, path)?;
    let initial = session.steps();
    let inference = {
        let (model, mut update) = session.split_for_backend();
        let local = devices().and_then(|devices| {
            for gpu in &devices {
                eprintln!("rank {rank}  {}", gpu.name());
            }
            DataParallel::new(model, &devices)
        });
        let failures =
            group.all_reduce_sum_tagged("plif-language/devices", &[f64::from(local.is_err())])?;
        let mut net = local?;
        if failures[0] != 0. {
            return Err(Error::InvalidArgument(
                "another rank failed to initialize its GPU".into(),
            ));
        }
        for step in 1..=steps {
            let metrics = net.train_language_batch(&mut update, rows)?;
            if rank == 0 && step == steps {
                println!(
                    "累计 {} 步，每步 {} 个有效目标，末步损失 {:.4}，困惑度 {:.4}",
                    initial + step,
                    metrics.valid_tokens,
                    metrics.loss,
                    metrics.perplexity
                );
            }
        }
        if rank == 0 {
            decode(&net.replicas()[0])
        } else {
            Ok(())
        }
    };
    if let Some(path) = path
        && steps > 0
    {
        session.save(path)?;
    }
    inference
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let first = args.next();
    const USAGE: &str = "expected --devices, [CHECKPOINT [ADDITIONAL_STEPS]] or \
                         --tcp CHECKPOINT ADDITIONAL_STEPS [--trusted]";
    let usage = || Error::InvalidArgument(USAGE.into());
    if let Some(flag) = &first {
        if flag == "--devices" {
            if args.next().is_some() {
                return Err(usage());
            }
            for (index, name) in Gpu::available_devices()?.iter().enumerate() {
                println!("{index}  {name}");
            }
            return Ok(());
        }
        if flag == "--tcp" {
            let (group, path, steps) = tcp_training(args)?;
            return run(group, Some(&path), steps);
        }
        if flag.to_string_lossy().starts_with("--") {
            return Err(usage());
        }
    }
    let path = first.as_deref().map(Path::new);
    let steps = match args.next() {
        Some(s) => s
            .to_str()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(usage)?,
        None if path.map(Path::try_exists).transpose()?.unwrap_or(false) => 0,
        None => 32,
    };
    if args.next().is_some() {
        return Err(usage());
    }
    run(
        CpuProcessGroup::from_listener(
            TcpListener::bind("127.0.0.1:0")?,
            1,
            Duration::from_secs(90),
        )?,
        path,
        steps,
    )
}
