use std::{
    io::Read,
    net::TcpListener,
    process::{Command, Stdio},
    time::Duration,
};
use xiyiml::{
    Error, Result, Tensor,
    data::TensorDataset,
    loss,
    nn::{CpuProcessGroup, DistributedDataParallel, Linear, Module},
    optim::{Optimizer, Sgd},
    random::Rng,
    train::{
        self, FitOptions, Task, TrainConfig, TrainingCallback, TrainingControl, TrainingEvent,
        TrainingState,
    },
};

#[derive(Debug)]
struct StopAtUpdate;

impl TrainingCallback for StopAtUpdate {
    fn call(
        &mut self,
        _: &TrainingEvent,
        _: &dyn Module,
        _: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        Ok(TrainingControl::Stop)
    }
}

fn dataset(values: &[f64]) -> Result<TensorDataset> {
    let shape = [values.len(), 1];
    TensorDataset::new(Tensor::from_slice(values, &shape)?, Tensor::zeros(&shape)?)
}

fn rank(group: CpuProcessGroup) -> Result<()> {
    let leader = group.rank() == 0;
    let linear = Linear::new(1, 1, false, &mut Rng::new(1))?;
    linear.weight.assign(&[1.0])?;
    let mut model = DistributedDataParallel::new(linear, group)?;
    let mut optimizer = Sgd::new(model.parameters(), 0.01)?;
    let data = dataset(if leader {
        &[1., 2., 3.]
    } else {
        &[4., 5., 6., 7.]
    })?;
    let config = TrainConfig {
        epochs: 1,
        batch_size: 4,
        shuffle: false,
        restore_best: false,
        ..TrainConfig::default()
    };
    let history = train::fit(
        &mut model,
        &mut optimizer,
        &data,
        Some(&data),
        Task::Regression,
        &config,
    )?;
    // The combined batch has mean(x^2) = 20 and d(loss)/dw = 40 at w = 1.
    assert!((model.module.weight.item()? - 0.6).abs() < 1e-12);
    let metrics = &history.epochs[0];
    assert_eq!(metrics.training.samples, 7);
    assert!((metrics.training.loss - 20.).abs() < 1e-12);
    assert!((metrics.validation.as_ref().unwrap().loss - 7.2).abs() < 1e-12);

    model.module.weight.assign(&[1.])?;
    let mut state = TrainingState::default();
    let mut options = FitOptions::new(&mut state);
    options.gradient_accumulation_steps = 2;
    let mut callback = StopAtUpdate;
    if leader {
        options.callback = Some(&mut callback);
    }
    let config = TrainConfig {
        epochs: 3,
        batch_size: 2,
        ..config
    };
    let history = train::fit_with_options(
        &mut model,
        &mut optimizer,
        &data,
        None,
        &mut loss::mse,
        &config,
        &mut options,
    )?;
    assert!(history.stopped_early);
    assert_eq!(state.global_step, 1);
    assert!((model.module.weight.item()? - 0.6).abs() < 1e-12);

    let uneven = dataset(if leader { &[1.] } else { &[1., 2., 3.] })?;
    assert!(
        train::fit(
            &mut model,
            &mut optimizer,
            &uneven,
            None,
            Task::Regression,
            &config
        )
        .is_err()
    );
    assert!((model.module.weight.item()? - 0.6).abs() < 1e-12);
    Ok(())
}

#[test]
fn distributed_fit_syncs_updates_metrics_and_stop_across_unequal_shards() -> Result<()> {
    run_pair(
        "distributed_fit_syncs_updates_metrics_and_stop_across_unequal_shards",
        rank,
    )
}

fn run_pair(name: &str, check: impl FnOnce(CpuProcessGroup) -> Result<()>) -> Result<()> {
    let timeout = Duration::from_secs(10);
    const ADDRESS: &str = "XIYIML_TEST_TRAINER_RANK_ZERO";
    if let Ok(addr) = std::env::var(ADDRESS) {
        let group = CpuProcessGroup::connect(addr.parse().unwrap(), 1, 2, timeout)?;
        let result = check(group.clone());
        // Keep this process and its group alive until rank zero has left its operation.
        std::io::stdin().read_to_end(&mut Vec::new())?;
        drop(group);
        return result;
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let mut peer = Command::new(std::env::current_exe()?)
        .args(["--exact", name])
        .env(ADDRESS, listener.local_addr()?.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let primary = CpuProcessGroup::from_listener(listener, 2, timeout).and_then(check);
    drop(peer.stdin.take());
    let result = peer.wait_with_output()?;
    assert!(result.status.success(), "rank one failed: {result:?}");
    primary
}

#[derive(Debug)]
struct FailUpdate;
impl TrainingCallback for FailUpdate {
    fn call(
        &mut self,
        _: &TrainingEvent,
        _: &dyn Module,
        _: &dyn Optimizer,
    ) -> Result<TrainingControl> {
        Err(Error::InvalidArgument("callback failure".into()))
    }
}

fn ensure_peer_was_woken(error: Error) {
    if let Error::Io(error) = error {
        assert!(
            !matches!(
                error.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ),
            "{error}"
        );
    }
}

#[test]
fn distributed_validation_is_retryable_and_local_loss_errors_wake_peers() -> Result<()> {
    run_pair(
        "distributed_validation_is_retryable_and_local_loss_errors_wake_peers",
        |group| {
            let follower = group.rank() == 1;
            let linear = Linear::new(1, 1, false, &mut Rng::new(1))?;
            let mut model = DistributedDataParallel::new(linear, group.clone())?;
            let mut optimizer = Sgd::new(model.parameters(), 0.01)?;
            let data = dataset(&[1., 2.])?;
            let config = TrainConfig {
                batch_size: 2,
                epochs: 1,
                ..TrainConfig::default()
            };
            let mut state = TrainingState::default();
            let mut options = FitOptions::new(&mut state);
            options.gradient_accumulation_steps = usize::from(!follower);
            assert!(
                train::fit_with_options(
                    &mut model,
                    &mut optimizer,
                    &data,
                    None,
                    &mut loss::mse,
                    &config,
                    &mut options
                )
                .is_err()
            );
            assert_eq!(group.all_reduce_sum(&[1.])?, vec![2.]);
            options.gradient_accumulation_steps = 1;
            let mut callback = FailUpdate;
            if follower {
                options.callback = Some(&mut callback);
            }
            assert!(
                train::fit_with_options(
                    &mut model,
                    &mut optimizer,
                    &data,
                    None,
                    &mut loss::mse,
                    &config,
                    &mut options
                )
                .is_err()
            );
            assert_eq!(group.all_reduce_sum(&[1.])?, vec![2.]);
            let mut state = TrainingState::default();
            let mut options = FitOptions::new(&mut state);
            let error = train::fit_with_options(
                &mut model,
                &mut optimizer,
                &data,
                None,
                &mut |y, t| {
                    if follower {
                        Err(Error::InvalidArgument("local loss rejected input".into()))
                    } else {
                        loss::mse(y, t)
                    }
                },
                &config,
                &mut options,
            )
            .unwrap_err();
            if follower {
                assert!(error.to_string().contains("local loss rejected input"));
            } else {
                ensure_peer_was_woken(error);
            }
            assert!(group.all_reduce_sum(&[1.]).is_err());
            Ok(())
        },
    )
}

#[test]
fn ddp_forward_error_wakes_peer_in_collective() -> Result<()> {
    run_pair("ddp_forward_error_wakes_peer_in_collective", |group| {
        let make = || Linear::new(1, 1, false, &mut Rng::new(1));
        let model = DistributedDataParallel::new(make()?, group.clone())?;
        if group.rank() == 1 {
            assert!(model.forward(&Tensor::ones(&[1, 2])?).is_err());
        } else {
            ensure_peer_was_woken(group.all_reduce_sum(&[1.]).unwrap_err());
        }
        assert!(group.all_reduce_sum(&[1.]).is_err());
        Ok(())
    })
}

#[test]
fn trainer_rejects_a_distributed_submodule_without_a_model_level_reducer() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let group = CpuProcessGroup::from_listener(listener, 1, Duration::from_secs(1))?;
    let make_ddp = move || {
        let linear = Linear::new(1, 1, false, &mut Rng::new(1))?;
        DistributedDataParallel::new(linear, group.clone())
    };
    let ddp = make_ddp()?;
    let input = Tensor::ones(&[1, 1])?;
    assert!(xiyiml::nn::functional::data_parallel(&ddp, &input, 1, make_ddp.clone()).is_err());
    assert!(xiyiml::nn::DataParallel::new(ddp, 1, make_ddp.clone()).is_err());
    let ddp = make_ddp()?;
    let mut model = xiyiml::nn::Sequential::new().add(ddp);
    let mut optimizer = Sgd::new(model.parameters(), 0.01)?;
    let result = train::fit(
        &mut model,
        &mut optimizer,
        &dataset(&[1.])?,
        None,
        Task::Regression,
        &TrainConfig::default(),
    );
    assert!(result.unwrap_err().to_string().contains("entire model"));
    Ok(())
}
