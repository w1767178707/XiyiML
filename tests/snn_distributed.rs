use std::{net::TcpListener, thread, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    nn::{self, CpuProcessGroup, DistributedDataParallel, Module, StepMode},
    optim::Sgd,
    random::Rng,
    snn::{
        base::{BaseNode, Integrate},
        distributed::*,
    },
};
fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (u, v) in a.data().iter().zip(b.data()) {
        assert!((u - v).abs() < 1e-10, "{u} != {v}");
    }
}
fn on_two_ranks(f: fn(CpuProcessGroup) -> Result<()>) -> Result<()> {
    let l = TcpListener::bind("127.0.0.1:0")?;
    let addr = l.local_addr()?;
    let wait = Duration::from_secs(12);
    let peer = thread::spawn(move || f(CpuProcessGroup::connect(addr, 1, 2, wait)?));
    let local = f(CpuProcessGroup::from_listener(l, 2, wait)?);
    let remote = peer.join().unwrap();
    local.and(remote)
}
fn values(shape: &[usize]) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product::<usize>())
            .map(|i| ((i * 11 % 23) as f64 - 12.) / 17.)
            .collect(),
        shape.to_vec(),
    )
}
#[test]
fn token_layout_reduction_and_fresh_functional_windows() -> Result<()> {
    let x = values(&[2, 3, 4, 5])?.transpose(0, 1)?;
    let packed = pack_time_batch(&x)?;
    assert_eq!(packed.shape(), [4, 6, 5]);
    assert!(packed.is_contiguous());
    for i in 0..4 {
        close(&packed.select(0, i)?, &x.select(2, i)?.reshape(&[6, 5])?);
    }
    let unpacked = unpack_time_batch(&packed, 3)?;
    close(&x, &unpacked);
    let folded = packed.transpose(0, 1)?;
    close(
        &reduce_time_batch(&folded, 3, TimeReduction::Mean)?,
        &x.mean_dim(0, false)?,
    );
    close(
        &reduce_time_batch(&folded, 3, TimeReduction::Sum)?,
        &x.sum_dim(0, false)?,
    );
    close(
        &unpacked
            .square()?
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0],
        &x.scale(2.)?,
    );
    assert!(unpack_time_batch(&packed, 4).is_err());
    assert!(unpack_time_batch(&packed, 0).is_err());
    assert!(reduce_time_batch(&folded, 0, TimeReduction::Mean).is_err());
    let node = BaseNode::new(Integrate, Default::default())?;
    let source = Tensor::new(vec![0.6], [1, 1])?;
    node.single_step(&source)?;
    let previous = node.state().unwrap().voltage.data();
    let y = run_functional_sequence(&node, &source.unsqueeze(1)?)?;
    assert_eq!(y.data(), [0.]);
    assert_eq!(previous, node.state().unwrap().voltage.data());
    Ok(())
}

#[test]
fn uneven_temporal_chunks_match_dense_training_and_recover_after_local_error() -> Result<()> {
    on_two_ranks(|g| {
        let x = values(&[7, 3, 2])?;
        let w = values(&[2])?;
        let p = std::slice::from_ref(&w);
        let y = parallel_sequence(&g, &x, p, |local, p| {
            assert_eq!(local.shape()[0], if g.rank() == 0 { 4 } else { 3 });
            local.mul(&p[0])?.tanh()
        })?;
        let z = x.mul(&w)?.tanh()?;
        close(&y, &z);
        let inputs = [x.clone(), w.clone()];
        let a = y.square()?.sum()?.gradients(&inputs, None, false)?;
        let b = z.square()?.sum()?.gradients(&inputs, None, false)?;
        close(&a[0], &b[0]);
        close(&a[1], &b[1]);
        let hessian = |y: &Tensor| -> Result<Vec<Tensor>> {
            let first = y.sum()?.square()?.gradients(&inputs, None, true)?;
            first[1].sum()?.gradients(&inputs, None, false)
        };
        let a = hessian(&y)?;
        let b = hessian(&z)?;
        close(&a[0], &b[0]);
        close(&a[1], &b[1]);
        assert!(
            parallel_sequence(&g, &x, p, |local, _| if g.rank() == 1 {
                local.sum()
            } else {
                Ok(local.clone())
            })
            .is_err()
        );
        assert_eq!(g.all_reduce_sum_tagged("post-error", &[1.])?, [2.]);
        Ok(())
    })
}

#[test]
fn channel_parallel_1d_batch_norm_and_weight_gradients_match_dense() -> Result<()> {
    on_two_ranks(|g| {
        let mut rng = Rng::new(3);
        let a = nn::Conv1d::new(nn::ConvNdConfig::new(2, 4, vec![2]), &mut rng)?;
        let b = nn::Conv1d::new(nn::ConvNdConfig::new(4, 3, vec![2]), &mut rng)?;
        let bn = nn::BatchNorm1d::with_momentum(4, 1e-5, None)?;
        assert_eq!(bn.running_momentum(), None);
        let mut first = ChannelShardConv::from_conv1d(&a, &g, ChannelMode::Colwise)?;
        let mut last = ChannelShardConv::from_conv1d(&b, &g, ChannelMode::Rowwise)?;
        let mut norm = ChannelShardBatchNorm::from_batch_norm1d(&bn, &g)?;
        first.set_step_mode(StepMode::TimeMajor);
        last.set_step_mode(StepMode::TimeMajor);
        norm.set_step_mode(StepMode::TimeMajor);
        let x = values(&[3, 2, 2, 6])?;
        let local = first.forward(&x)?;
        let y = last.forward(&norm.forward(&local)?.tanh()?)?;
        let dense = a.forward(&x.reshape(&[6, 2, 6])?)?;
        let reference = b
            .forward(&bn.forward(&dense)?.tanh()?)?
            .reshape(&[3, 2, 3, 4])?;
        close(&y, &reference);
        let offset = 2 * g.rank();
        close(
            &norm.named_buffers()[0].1,
            &bn.running_mean.narrow(0, offset, 2)?,
        );
        let grad = y.square()?.sum()?.gradients(
            &[
                x.clone(),
                first.weight.clone(),
                last.weight.clone(),
                last.bias.unwrap(),
                norm.parameters()[0].clone(),
            ],
            None,
            false,
        )?;
        let expected = reference.square()?.sum()?.gradients(
            &[x, a.weight, b.weight, b.bias.unwrap(), bn.weight],
            None,
            false,
        )?;
        close(&grad[0], &expected[0]);
        close(&grad[1], &expected[1].narrow(0, offset, 2)?);
        close(&grad[2], &expected[2].narrow(1, offset, 2)?);
        close(&grad[3], &expected[3]);
        close(&grad[4], &expected[4].narrow(0, offset, 2)?);
        Ok(())
    })
}

#[test]
fn channel_parallel_2d_preserves_eval_stats_and_time_last() -> Result<()> {
    on_two_ranks(|g| {
        let mut rng = Rng::new(6);
        let a = nn::Conv2d::new(
            nn::Conv2dConfig {
                in_channels: 2,
                out_channels: 4,
                kernel_size: [2, 2],
                ..Default::default()
            },
            &mut rng,
        )?;
        let b = nn::Conv2d::new(
            nn::Conv2dConfig {
                in_channels: 4,
                out_channels: 3,
                kernel_size: [1, 1],
                bias: false,
                ..Default::default()
            },
            &mut rng,
        )?;
        let mut bn = nn::BatchNorm2d::new(4, 1e-5, 0.2)?;
        bn.running_mean.assign(&[0.1, 0.3, 0.45, -0.2])?;
        bn.eval();
        let mut first = ChannelShardConv::from_conv2d(&a, &g, ChannelMode::Colwise)?;
        let mut last = ChannelShardConv::from_conv2d(&b, &g, ChannelMode::Rowwise)?;
        let mut norm = ChannelShardBatchNorm::from_batch_norm2d(&bn, &g)?;
        first.set_step_mode(StepMode::TimeLast);
        last.set_step_mode(StepMode::TimeLast);
        norm.set_step_mode(StepMode::TimeLast);
        let x = values(&[2, 3, 2, 5, 4])?;
        let local = first.forward(&x.movedim(&[0], &[-1])?)?;
        let y = last.forward(&norm.forward(&local)?)?;
        let reference = b.forward(&bn.forward(&a.forward(&x.reshape(&[6, 2, 5, 4])?)?)?)?;
        close(&y.movedim(&[-1], &[0])?.reshape(&[6, 3, 4, 3])?, &reference);
        assert!(!norm.is_training());
        assert!(ChannelShardConv::from_conv2d(&b, &g, ChannelMode::Colwise).is_err());
        Ok(())
    })
}

#[derive(Debug)]
struct Classifier(nn::Linear);
impl Module for Classifier {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let shape = x.shape();
        let y = self.0.forward(&x.reshape(&[x.numel() / 2, 2])?)?;
        let mut dims = shape[..shape.len() - 3].to_vec();
        dims.push(3);
        y.reshape(&dims)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.0.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.0.named_parameters()
    }
}
fn classifier() -> Result<Classifier> {
    Ok(Classifier(nn::Linear::new(2, 3, true, &mut Rng::new(9))?))
}
#[test]
fn weighted_ddp_update_matches_global_batch_and_masked_tokens() -> Result<()> {
    on_two_ranks(|g| {
        let mut dense = classifier()?;
        let mut model = DistributedDataParallel::new(classifier()?, g.clone())?;
        let x = values(&[5, 1, 1, 2])?;
        let labels = [0, 2, 1, 0, 1];
        let batch = shard_range(5, g.rank(), g.world_size())?;
        let x_local = x.narrow(0, batch.start, batch.len())?;
        let mut opt = Sgd::new(model.parameters(), 0.03)?;
        let mut ref_opt = Sgd::new(dense.parameters(), 0.03)?;
        let cfg = Classification {
            time_steps: 3,
            layout: ImageLayout::Nchw,
            mode: StepMode::TimeMajor,
        };
        let expected = cfg.train_step(&mut dense, &mut ref_opt, &x, &labels)?;
        let actual = cfg.train_step(&mut model, &mut opt, &x_local, &labels[batch.clone()])?;
        assert_eq!(actual.samples, 5);
        assert!((actual.loss - expected.loss).abs() < 1e-12);
        for (a, b) in model.parameters().iter().zip(dense.parameters()) {
            close(a, &b);
        }
        let series = cfg.sequence(&x)?.transpose(0, 1)?;
        let temporal = Classification {
            layout: ImageLayout::Ntchw,
            mode: StepMode::Single,
            ..cfg
        };
        close(
            &temporal.forward(&dense, &series)?,
            &cfg.forward(&dense, &x)?,
        );
        let m = cfg.evaluate(&mut model, &x_local, &labels[batch.clone()])?;
        let y = cfg.predict(&mut model, &x_local)?;
        let token = language_metrics(
            &y,
            &labels[batch.clone()],
            &vec![true; batch.len()],
            Some(&g),
        )?;
        assert!((token.loss - m.loss).abs() < 1e-12);
        assert_eq!(token.valid_tokens, 5);
        assert_eq!(token.perplexity, token.loss.exp());
        let padded = language_metrics(
            &y,
            &vec![if g.rank() == 0 { 0 } else { usize::MAX }; batch.len()],
            &vec![g.rank() == 0; batch.len()],
            Some(&g),
        )?;
        assert_eq!(padded.valid_tokens, 3);
        let mut totals = LossTotals::default();
        totals.update(
            "ce",
            &Tensor::new(vec![m.loss * batch.len() as f64, batch.len() as f64], [2])?,
        )?;
        totals.update("rank", &Tensor::scalar(g.rank() as f64))?;
        let result = totals.reduce(&g)?.means()?;
        assert_eq!(result["rank"], 0.5);
        assert!((result["ce"] - m.loss).abs() < 1e-12);
        Ok(())
    })
}
#[test]
fn spikingjelly_topologies_costs_and_microbatch_schedule() -> Result<()> {
    for line in include_str!("fixtures/snn_distributed.tsv").lines() {
        let f = line.split('\t').collect::<Vec<_>>();
        let n = |i: usize| f[i].parse::<usize>().unwrap();
        let dtype = match f[0] {
            "torch.float32" => DType::F32,
            "torch.float16" => DType::F16,
            "torch.bfloat16" => DType::BF16,
            _ => unreachable!(),
        };
        let shape = TrainingShape {
            model: TransformerShape {
                layers: 12,
                hidden: 768,
                ffn_hidden: n(4),
                heads: 12,
                query_groups: Some(4),
                kv_channels: None,
                vocab: 8192,
                learned_positions: Some(1024),
                gated: true,
                rms_norm: true,
                tied_embeddings: false,
                dtype,
            },
            time_steps: n(5),
            sequence_length: 512,
            global_batch: 64,
            micro_batch: 2,
        };
        let goal = if f[1] == "memory" {
            Objective::Memory
        } else {
            Objective::Throughput
        };
        let plan = plan_training(shape, n(2), n(3), goal, 0.9)?;
        assert_eq!(
            plan.topology,
            Topology {
                tensor: n(6),
                pipeline: n(7),
                context: n(8),
                data: n(9)
            }
        );
        assert_eq!(plan.selective_recompute, n(10) != 0);
        assert_eq!(plan.checkpoint, n(11) != 0);
        assert!((plan.parameter_bytes - f[12].parse::<f64>().unwrap()).abs() < 1e-5);
        assert!((plan.activation_bytes - f[13].parse::<f64>().unwrap()).abs() < 1e-5);
        let last = plan.schedule(n(2) - 1, plan.microbatches - 1)?;
        assert_eq!(last.layers.end, 12);
        assert_eq!(last.heads.end, 12);
        assert_eq!(last.samples.end, 64);
        assert_eq!(
            last.tokens.iter().map(|r| r.len()).sum::<usize>(),
            512 / n(8)
        );
        assert!(plan.schedule(n(2), 0).is_err());
        assert!(plan_training(shape, n(2), 1, goal, 1.).is_err());
    }
    Ok(())
}
