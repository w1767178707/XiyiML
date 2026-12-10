use xiyiml::{DType, Result, Tensor, nn::*, random::Rng};

fn values(n: usize, offset: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 * 0.13 + offset as f64 * 0.37).sin() * 0.4)
        .collect()
}

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/projection_norm_cpu.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("missing fixture {name}"))
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 3e-10 * (1.0 + b.abs()),
            "index {i}: {a} != {b}"
        );
    }
}

fn fill(model: &dyn Module) -> Result<()> {
    for (i, p) in model.parameters().iter().enumerate() {
        p.assign(&values(p.numel(), i))?;
    }
    Ok(())
}

fn projection_config() -> RecurrentConfig {
    let mut config = RecurrentConfig::new(2, 3);
    config.proj_size = 2;
    config.num_layers = 2;
    config.bidirectional = true;
    config
}

#[test]
fn projected_lstm_multilayer_bidirectional_full_packed_and_time_major_match_pytorch() -> Result<()>
{
    for mode in 0..3 {
        let packed = mode == 1;
        let mut config = projection_config();
        config.batch_first = mode != 2;
        let model = Lstm::new(config, &mut Rng::new(9))?;
        fill(&model)?;
        assert_eq!(model.parameters().len(), 20);
        assert_eq!(
            model.named_parameters()[4].0,
            "layers.0.0.projection.weight"
        );
        let input = Tensor::parameter(values(30, 0), vec![3, 5, 2])?;
        let hidden = Tensor::parameter(values(24, 2), vec![4, 3, 2])?;
        let cell = Tensor::parameter(values(36, 4), vec![4, 3, 3])?;
        let prefix = if packed {
            "projection.packed"
        } else {
            "projection.full"
        };
        let (output, hn, cn) = if packed {
            let source = pack_padded_sequence(&input, &[2, 4, 1], true, false)?;
            let (output, (hn, cn)) = model.forward_packed(&source, Some((&hidden, &cell)))?;
            close(
                &pad_packed_sequence(&output, true, 0.0, Some(5))?.0.data(),
                &fixture(&format!("{prefix}.padded")),
            );
            (output.data, hn, cn)
        } else {
            let source = if mode == 2 {
                input.transpose(0, 1)?
            } else {
                input.clone()
            };
            let (output, (hn, cn)) = model.forward_with_state(&source, Some((&hidden, &cell)))?;
            (
                if mode == 2 {
                    output.transpose(0, 1)?
                } else {
                    output
                },
                hn,
                cn,
            )
        };
        assert_eq!(hn.shape(), [4, 3, 2]);
        assert_eq!(cn.shape(), [4, 3, 3]);
        close(&output.data(), &fixture(&format!("{prefix}.output")));
        close(&hn.data(), &fixture(&format!("{prefix}.hidden")));
        close(&cn.data(), &fixture(&format!("{prefix}.cell")));
        output
            .square()?
            .sum()?
            .add(&hn.square()?.sum()?.scale(0.2)?)?
            .add(&cn.square()?.sum()?.scale(0.3)?)?
            .backward()?;
        close(
            &input.grad().unwrap(),
            &fixture(&format!("{prefix}.input_grad")),
        );
        close(
            &hidden.grad().unwrap(),
            &fixture(&format!("{prefix}.hidden_grad")),
        );
        close(
            &cell.grad().unwrap(),
            &fixture(&format!("{prefix}.cell_grad")),
        );
        for (i, p) in model.parameters().iter().enumerate() {
            close(
                &p.grad().unwrap(),
                &fixture(&format!("{prefix}.parameter_grad.{i}")),
            );
        }
    }
    Ok(())
}

#[test]
fn projected_lstm_cell_f32_zero_state_checkpoint_and_validation() -> Result<()> {
    let model = Lstm::new(projection_config(), &mut Rng::new(3))?;
    fill(&model)?;
    let restored = Lstm::new(projection_config(), &mut Rng::new(7))?;
    restored.load_state_dict(&model.state_dict())?;
    let input = Tensor::new(values(30, 0), vec![3, 5, 2])?;
    close(
        &model.forward(&input)?.data(),
        &restored.forward(&input)?.data(),
    );
    model.to_dtype(DType::F32)?;
    let input = input.to_dtype(DType::F32)?;
    input.set_requires_grad(true)?;
    let (output, (h, c)) = model.forward_with_state(&input, None)?;
    assert_eq!(output.shape(), [3, 5, 4]);
    assert_eq!(h.shape(), [4, 3, 2]);
    assert_eq!(c.shape(), [4, 3, 3]);
    assert_eq!(output.dtype(), DType::F32);
    output.square()?.sum()?.backward()?;
    assert!(model.parameters().iter().all(|p| p.grad().is_some()));
    assert!(input.grad().unwrap().iter().all(|v| v.is_finite()));
    let packed = pack_padded_sequence(&input, &[2, 4, 1], true, false)?;
    assert_eq!(model.forward_packed(&packed, None)?.0.data.shape(), [7, 4]);
    let cell = LstmCell::with_projection(2, 3, 2, &mut Rng::new(4))?;
    assert_eq!((cell.output_size(), cell.hidden_size()), (2, 3));
    assert!(cell.projection.as_ref().unwrap().bias.is_none());
    assert_eq!(cell.forward(&Tensor::ones(&[2, 4, 2])?)?.shape(), [2, 4, 2]);
    assert!(
        cell.step(
            &Tensor::ones(&[2, 2])?,
            &Tensor::zeros(&[2, 3])?,
            &Tensor::zeros(&[2, 3])?
        )
        .is_err()
    );
    assert!(
        cell.step(
            &Tensor::ones(&[2, 2])?,
            &Tensor::zeros(&[2, 2])?,
            &Tensor::zeros(&[2, 2])?
        )
        .is_err()
    );
    assert!(LstmCell::with_projection(2, 3, 3, &mut Rng::new(1)).is_err());
    assert!(LstmCell::with_projection(2, 3, 4, &mut Rng::new(1)).is_err());
    assert!(Gru::new(projection_config(), &mut Rng::new(1)).is_err());
    assert!(Rnn::new(projection_config(), &mut Rng::new(1)).is_err());
    Ok(())
}

fn norm_loss(output: &Tensor) -> Result<Tensor> {
    let coefficients = Tensor::new(values(output.numel(), 3), output.shape())?;
    output
        .square()?
        .sum()?
        .add(&output.mul(&coefficients)?.sum()?.scale(0.2)?)
}

fn check_norm_gradients(model: &dyn Module, input: &Tensor, prefix: &str) -> Result<()> {
    for p in model.parameters() {
        p.zero_grad();
    }
    let output = model.forward(input)?;
    close(&output.data(), &fixture(&format!("{prefix}.output")));
    norm_loss(&output)?.backward()?;
    close(
        &input.grad().unwrap(),
        &fixture(&format!("{prefix}.input_grad")),
    );
    for (name, parameter) in model.named_parameters() {
        close(
            &parameter.grad().unwrap(),
            &fixture(&format!("{prefix}.{name}_grad")),
        );
    }
    Ok(())
}

#[test]
fn cumulative_batch_norm_and_instance_norm_running_stats_match_pytorch() -> Result<()> {
    for dimensions in 0..=3 {
        let (name, spatial, mut model): (&str, Vec<usize>, Box<dyn Module>) = match dimensions {
            0 => (
                "batch",
                vec![3],
                Box::new(BatchNorm1d::with_momentum(2, 1e-5, None)?),
            ),
            1 => (
                "instance1",
                vec![3],
                Box::new(
                    InstanceNorm1d::new(2, 1e-5)?
                        .affine(true)
                        .track_running_stats(true)
                        .momentum(0.25)?,
                ),
            ),
            2 => (
                "instance2",
                vec![2, 3],
                Box::new(
                    InstanceNorm2d::new(2, 1e-5)?
                        .affine(true)
                        .track_running_stats(true)
                        .momentum(0.25)?,
                ),
            ),
            _ => (
                "instance3",
                vec![2, 2, 2],
                Box::new(
                    InstanceNorm3d::new(2, 1e-5)?
                        .affine(true)
                        .track_running_stats(true)
                        .momentum(0.25)?,
                ),
            ),
        };
        let params = model.parameters();
        params[0].assign(&[0.7, 1.3])?;
        params[1].assign(&[-0.2, 0.4])?;
        for (batch, offset) in [(2, 0), (3, 7)] {
            let shape: Vec<_> = [batch, 2]
                .into_iter()
                .chain(spatial.iter().copied())
                .collect();
            let input = Tensor::parameter(values(shape.iter().product(), offset), shape)?;
            let prefix = format!("{name}.train{batch}");
            check_norm_gradients(model.as_ref(), &input, &prefix)?;
            for (buffer, tensor) in model.named_buffers() {
                let field = if buffer == "num_batches_tracked" {
                    "counter"
                } else {
                    &buffer
                };
                close(&tensor.data(), &fixture(&format!("{prefix}.{field}")));
            }
        }
        let state: std::collections::BTreeMap<_, _> = model
            .state_dict()
            .into_iter()
            .map(|(n, t)| (n, t.copy()))
            .collect();
        model.eval();
        assert!(!model.is_training());
        let shape: Vec<_> = [2, 2].into_iter().chain(spatial.iter().copied()).collect();
        let input = Tensor::parameter(values(shape.iter().product(), 3), shape)?;
        check_norm_gradients(model.as_ref(), &input, &format!("{name}.eval"))?;
        if dimensions > 0 {
            close(
                &model.forward(&input.select(0, 0)?)?.data(),
                &fixture(&format!("{name}.unbatched")),
            );
        }
        let current = model.state_dict();
        for (name, saved) in state {
            assert_eq!(current[&name].data(), saved.data());
        }
        model.train();
        assert!(model.is_training());
    }
    Ok(())
}

#[test]
fn cumulative_norm_state_resume_empty_batches_and_validation_are_transactional() -> Result<()> {
    let model = BatchNorm1d::with_momentum(2, 1e-5, None)?;
    let input = Tensor::new(values(12, 0), vec![2, 2, 3])?;
    model.forward(&input)?;
    let resumed = BatchNorm1d::with_momentum(2, 1e-5, None)?;
    resumed.load_state_dict(&model.state_dict())?;
    let next = Tensor::new(values(18, 7), vec![3, 2, 3])?;
    model.forward(&next)?;
    resumed.forward(&next)?;
    assert_eq!(model.running_mean.data(), resumed.running_mean.data());
    assert_eq!(model.running_var.data(), resumed.running_var.data());
    assert_eq!(model.num_batches_tracked.data_i64()?, [2]);
    let mean = model.running_mean.data();
    let var = model.running_var.data();
    assert_eq!(model.forward(&Tensor::zeros(&[0, 2])?)?.shape(), [0, 2]);
    assert_eq!(model.num_batches_tracked.data_i64()?, [3]);
    assert_eq!(model.running_mean.data(), mean);
    assert_eq!(model.running_var.data(), var);
    assert!(model.forward(&Tensor::ones(&[1, 2])?).is_err());
    assert_eq!(model.num_batches_tracked.data_i64()?, [3]);
    model
        .num_batches_tracked
        .assign_tensor(&Tensor::from_i64(vec![i64::MAX], vec![])?)?;
    assert!(model.forward(&input).is_err());
    assert_eq!(model.running_mean.data(), mean);
    assert_eq!(model.running_var.data(), var);
    assert_eq!(model.num_batches_tracked.data_i64()?, [i64::MAX]);
    assert!(BatchNorm1d::with_momentum(2, 1e-5, Some(f64::NAN)).is_err());
    assert!(InstanceNorm1d::new(2, 1e-5)?.momentum(-0.1).is_err());
    let mut malformed = BatchNorm1d::new(2, 1e-5, 0.1)?;
    malformed.weight = Tensor::ones(&[3])?;
    assert!(malformed.forward(&input).is_err());
    assert_eq!(malformed.num_batches_tracked.data_i64()?, [0]);
    assert_eq!(malformed.running_mean.data(), [0.0, 0.0]);
    let untracked = BatchNorm2d::with_momentum(2, 1e-5, None)?
        .track_running_stats(false)
        .affine(false);
    assert!(untracked.named_buffers().is_empty());
    assert_eq!(
        untracked.forward(&Tensor::ones(&[2, 2, 2, 2])?)?.shape(),
        [2, 2, 2, 2]
    );
    Ok(())
}

#[test]
fn instance_norm_modes_f32_buffers_and_eval_graph_snapshots() -> Result<()> {
    let mut instance = InstanceNorm1d::new(2, 1e-5)?
        .affine(true)
        .track_running_stats(true);
    instance.to_dtype(DType::F32)?;
    assert_eq!(instance.num_batches_tracked.dtype(), DType::I64);
    let input = Tensor::new_with_dtype(values(12, 0), vec![2, 2, 3], DType::F32)?;
    assert_eq!(instance.forward(&input)?.dtype(), DType::F32);
    assert_eq!(instance.num_batches_tracked.data_i64()?, [0]);
    instance.eval();
    assert_eq!(
        instance
            .forward(&Tensor::full(&[2, 1], 1.0, DType::F32)?)?
            .shape(),
        [2, 1]
    );
    let detached = input.copy();
    detached.set_requires_grad(true)?;
    let evaluation = instance.forward(&detached)?;
    let variance = instance.running_var.data();
    instance.train();
    instance.forward(&Tensor::full(&[2, 2, 3], 4.0, DType::F32)?)?;
    evaluation.sum()?.backward()?;
    for (i, &grad) in detached.grad().unwrap().iter().enumerate() {
        let expected = 1.0 / (variance[(i / 3) % 2] + 1e-5).sqrt();
        assert!((grad - expected).abs() < 2e-6);
    }
    let mut default = InstanceNorm1d::new(2, 1e-5)?;
    assert!(default.parameters().is_empty());
    assert!(default.named_buffers().is_empty());
    let input = Tensor::new(values(6, 2), vec![2, 3])?;
    let before = default.forward(&input)?;
    default.eval();
    assert_eq!(default.forward(&input)?.data(), before.data());
    assert!(default.forward(&Tensor::ones(&[2, 1])?).is_err());
    Ok(())
}
