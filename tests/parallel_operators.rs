use std::{net::TcpListener, process::Command, time::Duration};
use xiyiml::{
    DType, Result, Tensor,
    nn::{
        self, BatchNorm1d, CpuProcessGroup, DataParallel, DistributedDataParallel, Linear, Module,
        SyncBatchNorm,
    },
    random::Rng,
};

fn reference(name: &str) -> Vec<f64> {
    include_str!("fixtures/parallel_cpu.txt")
        .lines()
        .chain(include_str!("fixtures/parallel_gloo.txt").lines())
        .find_map(|line| {
            let (key, values) = line.split_once(' ')?;
            (key == name).then(|| {
                values
                    .split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect()
            })
        })
        .unwrap()
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 2e-12, "{a} vs {b}");
    }
}
fn linear() -> Result<Linear> {
    Linear::new(2, 2, true, &mut Rng::new(19))
}

#[test]
fn cpu_replica_gradients_match_pytorch() -> Result<()> {
    let model = linear()?;
    model.weight.assign(&[2., -0.5, -1., 3.])?;
    model.bias.as_ref().unwrap().assign(&[0.25, -0.75])?;
    let model = DataParallel::new(model, 3, linear)?;
    let x = Tensor::parameter(
        vec![1., -2., 0.5, 3., -1., 0.25, 2.5, 1., 4., -1.],
        vec![5, 2],
    )?;
    let y = model.forward(&x)?;
    close(&y.data(), &reference("linear_y"));
    let dy = (1..=10).map(|i| i as f64 / 8.).collect::<Vec<_>>();
    for k in [1., 2.] {
        y.backward_with_grad(&dy)?;
        close(
            &x.grad().unwrap(),
            &reference("linear_dx")
                .iter()
                .map(|v| k * v)
                .collect::<Vec<_>>(),
        );
        close(
            &model.module.weight.grad().unwrap(),
            &reference("linear_dw")
                .iter()
                .map(|v| k * v)
                .collect::<Vec<_>>(),
        );
        close(
            &model.module.bias.as_ref().unwrap().grad().unwrap(),
            &reference("linear_db")
                .iter()
                .map(|v| k * v)
                .collect::<Vec<_>>(),
        );
    }
    let inference =
        xiyiml::no_grad(|| nn::functional::data_parallel(&model.module, &x, 2, linear))?;
    close(&inference.data(), &reference("linear_y"));
    assert!(!inference.requires_grad());
    Ok(())
}

#[test]
fn primary_replica_buffers_and_eval_mode() -> Result<()> {
    let make = || BatchNorm1d::new(1, 1e-5, 1.0);
    let mut model = DataParallel::new(make()?, 2, make)?;
    let x = Tensor::new(vec![1., 3., 10., 14.], vec![4, 1])?;
    model.forward(&x)?;
    close(&model.module.running_mean.data(), &[2.0]);
    close(&model.module.running_var.data(), &[2.0]);
    assert_eq!(model.module.num_batches_tracked.data_i64()?, vec![1]);
    model.eval();
    close(
        &model.forward(&x)?.data(),
        &model.module.forward(&x)?.data(),
    );
    assert_eq!(model.module.num_batches_tracked.data_i64()?, vec![1]);
    Ok(())
}

#[test]
fn replicas_preserve_autocast_and_independent_replayable_rng() -> Result<()> {
    let model = DataParallel::new(linear()?, 2, linear)?;
    model.to_dtype(DType::F32)?;
    let x = Tensor::full(&[4, 2], 2.0, DType::F32)?;
    xiyiml::amp::autocast(Default::default(), || {
        let y = model.forward(&x)?;
        assert_eq!(y.dtype(), DType::BF16);
        assert_eq!(y.data(), model.module.forward(&x)?.data());
        Ok(())
    })?;
    let make = || nn::Dropout::new(0.5, 418);
    let model = DataParallel::new(make()?, 2, make)?;
    let original = model.rng_states();
    let x = Tensor::ones(&[2, 64])?;
    let first = model.forward(&x)?.data();
    assert_ne!(first[..64], first[64..]);
    assert_ne!(first, model.forward(&x)?.data());
    model.load_rng_states(&original)?;
    assert_eq!(first, model.forward(&x)?.data());
    Ok(())
}

#[derive(Debug)]
struct Conditional {
    weight: Tensor,
    never: Tensor,
}
impl Module for Conditional {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.never.clone()]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.data()[0] < 0. {
            Ok(x.clone())
        } else {
            x.mul(&self.weight)
        }
    }
}

fn rank_suite(group: CpuProcessGroup) -> Result<()> {
    let rank = group.rank();
    let sum = group.all_reduce_sum(&[rank as f64 + 1., 4.])?;
    close(&sum, &[3., 8.]);
    let linear = Linear::new(1, 1, false, &mut Rng::new(4))?;
    linear.weight.assign(&[2. + rank as f64])?;
    let ddp = DistributedDataParallel::new(linear, group.clone())?;
    let data = if rank == 0 { vec![3., 5.] } else { vec![-2.] };
    let batch = Tensor::new(data.clone(), vec![data.len(), 1])?;
    ddp.forward(&batch)?.sum()?.backward()?;
    ddp.sync_gradients()?;
    close(&ddp.module.weight.grad().unwrap(), &reference("gloo_dw"));
    {
        use xiyiml::optim::{Optimizer, Sgd};
        Sgd::new(ddp.parameters(), 0.25)?.step()?;
    }
    close(&ddp.module.weight.data(), &reference("gloo_weight"));
    let local = Conditional {
        weight: Tensor::parameter(vec![2. + rank as f64], vec![1])?,
        never: Tensor::parameter(vec![10. + rank as f64], vec![1])?,
    };
    let model = DistributedDataParallel::new(local, group.clone())?;
    close(&model.module.weight.data(), &[2.]);
    close(&model.module.never.data(), &[10.]);
    let x = Tensor::parameter(vec![if rank == 0 { 4. } else { -1. }], vec![1])?;
    model.forward(&x)?.backward()?;
    model.sync_gradients()?;
    close(&model.module.weight.grad().unwrap(), &[2.]);
    assert!(model.module.never.grad().is_none());
    {
        use xiyiml::optim::{Optimizer, Sgd};
        let mut optimizer = Sgd::new(model.parameters(), 0.25)?;
        optimizer.step()?;
        close(&model.module.weight.data(), &[1.5]);
        close(&model.module.never.data(), &[10.]);
    }

    let mut norm = DistributedDataParallel::new(
        SyncBatchNorm::new(2, 1e-5, Some(0.25), group.clone())?,
        group.clone(),
    )?;
    let all = [1., 2., 3., -1., 7., 4.];
    let cotangent = [1., -2., 0.25, 3., -0.75, 1.];
    let range = if rank == 0 { 0..2 } else { 2..6 };
    let input = Tensor::parameter(all[range.clone()].to_vec(), vec![range.len() / 2, 2])?;
    let y = norm.forward(&input)?;
    close(&y.data(), &reference("bn_y")[range.clone()]);
    y.backward_with_grad(&cotangent[range.clone()])?;
    close(&input.grad().unwrap(), &reference("bn_dx")[range.clone()]);
    norm.sync_gradients()?;
    for (name, p) in norm.named_parameters() {
        let key = if name == "weight" { "bn_dw" } else { "bn_db" };
        close(
            &p.grad().unwrap(),
            &reference(key).iter().map(|v| v / 2.).collect::<Vec<_>>(),
        );
    }
    for (name, p) in norm.named_buffers() {
        match name.as_str() {
            "running_mean" => close(&p.data(), &reference("bn_mean")),
            "running_var" => close(&p.data(), &reference("bn_var")),
            "num_batches_tracked" => assert_eq!(p.data_i64()?, vec![1]),
            _ => panic!("unexpected buffer"),
        }
    }
    norm.eval();
    close(&norm.forward(&input)?.data(), &reference("bn_eval")[range]);

    let norm = SyncBatchNorm::new(1, 1e-5, None, group.clone())?.affine(false);
    norm.to_dtype(DType::F32)?;
    let values = if rank == 0 { vec![] } else { vec![1., 3.] };
    let x = Tensor::new_with_dtype(values.clone(), vec![values.len(), 1, 1], DType::F32)?;
    x.set_requires_grad(true)?;
    let y = norm.forward(&x)?;
    y.backward_with_grad(&vec![1.; values.len()])?;
    assert_eq!(x.grad().unwrap(), vec![0.; values.len()]);
    let state = norm.state_dict();
    close(&state["running_mean"].data(), &[2.]);
    close(&state["running_var"].data(), &[2.]);
    // A mismatch invalidates the group and wakes ranks waiting for the other end.
    assert!(group.all_reduce_sum(&vec![1.; rank + 1]).is_err());
    assert!(group.all_reduce_sum(&[]).is_err());
    Ok(())
}

#[test]
fn distributed_worker() -> Result<()> {
    if let Ok(addr) = std::env::var("XIYIML_TEST_RANK_ZERO_ADDR") {
        let group = CpuProcessGroup::connect(addr.parse().unwrap(), 1, 2, Duration::from_secs(12))?;
        rank_suite(group)?;
    }
    Ok(())
}

#[test]
fn two_process_tcp_training_matches_pytorch_full_batch() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let child = Command::new(std::env::current_exe()?)
        .args(["--exact", "distributed_worker", "--nocapture"])
        .env(
            "XIYIML_TEST_RANK_ZERO_ADDR",
            listener.local_addr()?.to_string(),
        )
        .spawn()?;
    let result =
        CpuProcessGroup::from_listener(listener, 2, Duration::from_secs(12)).and_then(rank_suite);
    let finished = child.wait_with_output()?;
    assert!(
        finished.status.success(),
        "CPU rank one failed: {:?}",
        finished.status
    );
    result
}
