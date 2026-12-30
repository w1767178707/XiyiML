use std::{env, fs, time::Duration};
use xiyiml::{
    Result, Tensor,
    nn::Module,
    snn::distributed::{
        DistributedLanguage, LanguageRequest, ParallelLanguage, local_ranks, shard_range,
    },
};

const WORDS: [&str; 6] = ["start", "a", "b", "c", "d", "end"];
const ROWS: &[&[usize]] = &[&[0, 1, 2, 5], &[2, 4, 2], &[3, 2, 0, 1, 4, 3, 5]];

#[test]
fn uneven_columns_match_full_adam_and_resume() -> Result<()> {
    let dir = env::temp_dir().join(format!("xiyi-plif-shards-{}", std::process::id()));
    assert!(!dir.exists());
    local_ranks(2, Duration::from_secs(20), |group| {
        let rank = group.rank();
        let part = shard_range(ROWS.len(), rank, 2)?;
        let mut model = DistributedLanguage::plif_adam(group.clone(), &WORDS, 9, 37, 0.01, None)?;
        let mut reference =
            DistributedLanguage::plif_adam(group.clone(), &WORDS, 9, 37, 0.01, None)?;
        model.train_step(&ROWS[part.clone()])?;
        reference.train_step(&ROWS[part.clone()])?;
        let mut shard = model.into_tensor_parallel()?;
        assert_eq!(shard.hidden_range(), shard_range(9, rank, 2)?);
        assert_eq!(shard.local_model().parameters().len(), 4 - rank);
        for step in 2..=3 {
            let metrics = shard.train_step(ROWS)?;
            let expected = reference.train_step(&ROWS[part.clone()])?;
            assert!((metrics.loss - expected.loss).abs() < 1e-5);
            assert_eq!(shard.steps(), step);
            let logits = reference
                .model()
                .forward(&Tensor::from_i64(vec![0, 1, 2], [1, 3])?)?;
            let mut decoder = shard.decoder()?;
            let mut other = shard.decoder()?;
            for i in 0..3 {
                let out = decoder.step(i)?;
                if i == 0 {
                    assert_eq!(out.data(), other.step(i)?.data());
                }
                for (a, b) in out.data().into_iter().zip(logits.narrow(1, i, 1)?.data()) {
                    assert!((a - b).abs() < 3e-5, "{a} != {b}");
                }
            }
            assert!(decoder.step(WORDS.len()).is_err());
            assert_eq!(
                decoder.generate(&[0, 1], 3, None)?,
                other.generate(&[0, 1], 3, None)?
            );
            if step == 2 {
                shard.save(&dir)?;
                assert!(shard.save(&dir).is_err());
                let mut wrong = WORDS;
                wrong.swap(1, 2);
                assert!(ParallelLanguage::load(group.clone(), &wrong, 9, &dir).is_err());
                shard = ParallelLanguage::load(group.clone(), &WORDS, 9, &dir)?;
            }
        }
        shard.save(dir.join("next"))?;
        let mixed = if rank == 0 {
            dir.clone()
        } else {
            dir.join("next")
        };
        assert!(ParallelLanguage::load(group, &WORDS, 9, mixed).is_err());
        Ok(())
    })?;
    for i in 0..2 {
        fs::remove_file(dir.join(format!("rank-{i}.nfg")))?;
        fs::remove_file(dir.join("next").join(format!("rank-{i}.nfg")))?;
    }
    fs::remove_dir(dir.join("next"))?;
    fs::remove_dir(dir)?;
    Ok(())
}

#[test]
fn direct_shards_reject_disagreeing_batches() -> Result<()> {
    local_ranks(3, Duration::from_secs(10), |group| {
        let rank = group.rank();
        let mut shard = ParallelLanguage::new(group, &WORDS, 7, 11, 0.01)?;
        assert!(
            shard
                .train_step(if rank == 2 { &ROWS[1..] } else { ROWS })
                .is_err()
        );
        assert_eq!(shard.steps(), 0);
        assert_eq!(shard.train_step(ROWS)?.valid_tokens, 11);
        let mut decoder = shard.decoder()?;
        let expected = decoder.generate(&[0, 2], 4, None)?;
        let requests = if rank == 0 {
            vec![
                LanguageRequest {
                    prompt: vec![0, 2],
                    max_new_tokens: 4,
                    eos: None
                };
                2
            ]
        } else {
            vec![]
        };
        let mut count = 0;
        decoder.serve(requests, |output| {
            assert_eq!(rank, 0);
            assert_eq!(output, expected);
            count += 1;
            Ok(())
        })?;
        assert_eq!(count, if rank == 0 { 2 } else { 0 });
        Ok(())
    })?;
    Ok(())
}
