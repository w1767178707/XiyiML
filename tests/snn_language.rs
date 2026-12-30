use std::time::Duration;
use xiyiml::{
    Result, Tensor,
    checkpoint::{self, TrainingMetadata},
    nn::{DistributedDataParallel, Module},
    no_grad,
    optim::{Adam, Sgd},
    random::Rng,
    snn::{
        distributed::{LanguageModelConfig, local_ranks, shard_range},
        functional::reset_net,
        rnn::RnnKind,
    },
};

fn weights(net: &dyn Module) -> Vec<f64> {
    net.parameters().iter().flat_map(Tensor::data).collect()
}

#[test]
fn two_rank_uneven_next_token_updates_match_single_global_batch() -> Result<()> {
    let config = LanguageModelConfig::new(6, 8);
    let rows: &[&[usize]] = &[&[0, 1, 2, 5], &[2, 4, 2], &[3, 2, 0, 1, 4, 3, 5]];
    let mut reference = config.build(&mut Rng::new(13))?;
    let before = weights(&reference);
    let mut sgd = Sgd::new(reference.parameters(), 0.2)?;
    let baseline = config.train_step(&mut reference, &mut sgd, rows)?;
    let updated = weights(&reference);
    assert_ne!(before, updated);

    let results = local_ranks(2, Duration::from_secs(15), |group| {
        let rank = group.rank();
        let range = shard_range(rows.len(), rank, group.world_size())?;
        let net = config.build(&mut Rng::new(13 + rank as u64))?;
        let mut model = DistributedDataParallel::new(net, group)?;
        let mut sgd = Sgd::new(model.parameters(), 0.2)?;
        let bad: &[&[usize]] = if rank == 1 {
            &[&[0, 7]]
        } else {
            &rows[range.clone()]
        };
        assert!(config.train_step(&mut model, &mut sgd, bad).is_err());
        let metrics = config.train_step(&mut model, &mut sgd, &rows[range])?;
        Ok((metrics, weights(&model)))
    })?;
    for (metrics, values) in results {
        assert_eq!(metrics.valid_tokens, 11);
        assert!((baseline.loss - metrics.loss).abs() < 1e-12);
        assert!((baseline.perplexity - metrics.perplexity).abs() < 1e-12);
        assert_eq!(values.len(), updated.len());
        for (&a, b) in updated.iter().zip(values) {
            assert!((a - b).abs() < 1e-11, "{a} vs {b}");
        }
    }
    Ok(())
}

#[test]
fn checkpoint_reloads_adam_and_matches_incremental_token_inference() -> Result<()> {
    let data = [[0, 2, 3, 4, 5], [3, 2, 4, 1, 5]];
    for kind in [RnnKind::Vanilla, RnnKind::Gru, RnnKind::Lstm] {
        let config = LanguageModelConfig {
            layers: 2,
            kind,
            ..LanguageModelConfig::new(6, 6)
        };
        let mut net = config.build(&mut Rng::new(17))?;
        let mut adam = Adam::new(net.parameters(), 0.025)?;
        config.train_step(&mut net, &mut adam, &data)?;
        let path = std::env::temp_dir().join(format!(
            "xiyiml-lm-test-{}-{kind:?}.safetensors",
            std::process::id()
        ));
        let mut metadata = TrainingMetadata::default();
        metadata.training.global_step = 1;
        checkpoint::save_training_checkpoint_with_metadata(&path, &net, &adam, &metadata)?;
        let mut stream = config.build_streaming(&mut Rng::new(100))?;
        let mut resumed = Adam::new(stream.parameters(), 0.025)?;
        let result =
            checkpoint::load_training_checkpoint_with_metadata(&path, &stream, &mut resumed);
        std::fs::remove_file(path)?;
        assert_eq!(result?.training.global_step, 1);
        stream.eval();
        net.eval();
        no_grad(|| -> Result<()> {
            let input = Tensor::from_i64(vec![0, 2, 3, 4, 5], [1, 5])?;
            let all = net.forward(&input)?;
            let mut parts = vec![];
            for t in 0..5 {
                parts.push(stream.forward(&input.narrow(1, t, 1)?)?);
            }
            for (a, b) in Tensor::concat(&parts, 1)?.data().iter().zip(all.data()) {
                assert!((a - b).abs() < 1e-12);
            }
            reset_net(&stream);
            assert_eq!(all.data(), stream.forward(&input)?.data());
            Ok(())
        })?;
        config.train_step(&mut net, &mut adam, &data)?;
        config.train_step(&mut stream, &mut resumed, &data)?;
        assert_eq!(weights(&net), weights(&stream));
    }
    Ok(())
}
