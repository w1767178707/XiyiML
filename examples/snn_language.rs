//! Local training or independent TCP rank processes. An existing file is
//! read-only unless --tcp is supplied to resume training.
use std::{env, path::Path, time::Duration};
use xiyiml::{
    Error, Result, Tensor, checkpoint,
    nn::{CpuProcessGroup, Module},
    no_grad,
    optim::Adam,
    random::Rng,
    snn::{
        distributed::{LanguageModelConfig, local_ranks, shard_range},
        functional::reset_net,
    },
};

#[path = "snn_language/common.rs"]
mod common;
use common::{CORPUS, WORDS, tcp_training};
const STEPS: u64 = 32;

fn train_rank(
    path: &Path,
    config: LanguageModelConfig,
    group: CpuProcessGroup,
    steps: u64,
) -> Result<()> {
    group.barrier(&format!("snn-language/steps/{steps}"))?;
    let rank = group.rank();
    let world = group.world_size();
    if world > CORPUS.len() || steps == 0 {
        return Err(Error::InvalidArgument(
            "expected positive steps and at most five ranks".into(),
        ));
    }
    let range = shard_range(CORPUS.len(), rank, world)?;
    let mut trainer = config.distributed_adam(group, &WORDS, 17, 0.02, Some(path))?;
    let rows = &CORPUS[range];
    let mut metrics = trainer.train_step(rows)?;
    for _ in 1..steps {
        metrics = trainer.train_step(rows)?;
    }
    trainer.save(path)?;
    if rank == 0 {
        println!(
            "{world} 路训练完成，累计 {} 步，每步 {} 个有效目标，末步损失 {:.4}，困惑度 {:.4}",
            trainer.steps(),
            metrics.valid_tokens,
            metrics.loss,
            metrics.perplexity
        );
    }
    Ok(())
}

fn train(path: &Path, config: LanguageModelConfig) -> Result<()> {
    local_ranks(2, Duration::from_secs(30), |group| {
        train_rank(path, config, group, STEPS)
    })?;
    Ok(())
}

fn decode(path: &Path, config: LanguageModelConfig) -> Result<()> {
    let mut model = config.build_streaming(&mut Rng::new(99))?;
    let mut adam = Adam::new(model.parameters(), 0.02)?;
    let state = checkpoint::load_training_checkpoint_with_metadata(path, &model, &mut adam)?;
    if state.extra.get("vocabulary").map(Vec::as_slice) != Some(WORDS.join("\n").as_bytes()) {
        return Err(Error::InvalidArgument(
            "checkpoint vocabulary mismatch".into(),
        ));
    }
    drop(adam);
    println!("已恢复第 {} 步的训练断点", state.training.global_step);
    model.eval();
    for prompt in [2usize, 4] {
        reset_net(&model);
        let text = no_grad(|| -> Result<String> {
            model.forward(&Tensor::from_i64(vec![0], [1, 1])?)?;
            let mut token = prompt;
            let mut text = WORDS[token].to_string();
            for _ in 0..12 {
                let input = Tensor::from_i64(vec![token as i64], [1, 1])?;
                token = model.forward(&input)?.argmax(2)?[0];
                if token == WORDS.len() - 1 {
                    break;
                }
                text.push_str(WORDS[token]);
            }
            Ok(text)
        })?;
        println!("{text}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let config = LanguageModelConfig::new(WORDS.len(), 24);
    let mut args = env::args_os().skip(1);
    if let Some(path) = args.next() {
        if path == "--tcp" {
            let (group, path, steps) = tcp_training(args)?;
            let coordinator = group.rank() == 0;
            train_rank(&path, config, group, steps)?;
            return if coordinator {
                decode(&path, config)
            } else {
                Ok(())
            };
        }
        if path.to_string_lossy().starts_with("--") || args.next().is_some() {
            return Err(Error::InvalidArgument(
                "expected [CHECKPOINT] or --tcp CHECKPOINT ADDITIONAL_STEPS [--trusted]".into(),
            ));
        }
        let path = Path::new(&path);
        if !path.try_exists()? {
            train(path, config)?;
        }
        decode(path, config)
    } else {
        let dir = env::temp_dir().join(format!("xiyiml-snn-language-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let path = dir.join("checkpoint.safetensors");
        let result = train(&path, config).and_then(|()| decode(&path, config));
        if path.try_exists()? {
            std::fs::remove_file(path)?;
        }
        std::fs::remove_dir(dir)?;
        result
    }
}
