use xiyiml::{DType, Result, Tensor, nn::*, random::Rng};

fn values(n: usize, offset: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 * 0.13 + offset as f64 * 0.37).sin() * 0.4)
        .collect()
}
fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/packed_cpu.txt")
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

#[test]
fn packing_padding_and_gradients_match_pytorch() -> Result<()> {
    let input = Tensor::parameter(values(30, 0), vec![3, 5, 2])?;
    let packed = pack_padded_sequence(&input, &[2, 4, 3], true, false)?;
    assert_eq!(packed.batch_sizes, [3, 3, 2, 1]);
    assert_eq!(packed.sorted_indices, Some(vec![1, 2, 0]));
    assert_eq!(packed.unsorted_indices, Some(vec![2, 0, 1]));
    close(&packed.data.data(), &fixture("pack.data"));
    let (padded, lengths) = pad_packed_sequence(&packed, true, -0.7, Some(6))?;
    assert_eq!(lengths, [2, 4, 3]);
    assert_eq!(padded.shape(), [3, 6, 2]);
    close(&padded.data(), &fixture("pack.padded"));
    padded.square()?.sum()?.backward()?;
    close(&input.grad().unwrap(), &fixture("pack.input_grad"));
    let sequences = [2, 4, 3]
        .iter()
        .enumerate()
        .map(|(i, &n)| Tensor::new(values(n * 2, i), vec![n, 2]))
        .collect::<Result<Vec<_>>>()?;
    close(
        &pad_sequence_with_side(&sequences, false, 0.25, PaddingSide::Left)?.data(),
        &fixture("pad.left"),
    );
    Ok(())
}

#[test]
fn multi_layer_bidirectional_recurrent_packed_outputs_and_gradients_match_pytorch() -> Result<()> {
    for name in ["rnn", "gru", "lstm"] {
        let mut config = RecurrentConfig::new(2, 3);
        config.num_layers = 2;
        config.bidirectional = true;
        let mut rng = Rng::new(9);
        let input = Tensor::parameter(values(30, 0), vec![3, 5, 2])?;
        let hidden = Tensor::parameter(values(36, 2), vec![4, 3, 3])?;
        let cell = Tensor::parameter(values(36, 4), vec![4, 3, 3])?;
        let packed = pack_padded_sequence(&input, &[2, 4, 3], true, false)?;
        let (model, output, hn, cn): (Box<dyn Module>, _, _, _) = match name {
            "rnn" => {
                let m = Rnn::new(config, &mut rng)?;
                fill(&m)?;
                let (out, h) = m.packed_sequence(&packed, Some(&hidden))?;
                (Box::new(m), out, h, None)
            }
            "gru" => {
                let m = Gru::new(config, &mut rng)?;
                fill(&m)?;
                let (out, h) = m.packed_sequence(&packed, Some(&hidden))?;
                (Box::new(m), out, h, None)
            }
            _ => {
                let m = Lstm::new(config, &mut rng)?;
                fill(&m)?;
                let (out, (h, c)) =
                    m.packed_sequence(&packed, Some(&(hidden.clone(), cell.clone())))?;
                (Box::new(m), out, h, Some(c))
            }
        };
        close(&output.data.data(), &fixture(&format!("{name}.packed")));
        close(
            &pad_packed_sequence(&output, true, 0.0, Some(5))?.0.data(),
            &fixture(&format!("{name}.padded")),
        );
        close(&hn.data(), &fixture(&format!("{name}.hidden")));
        let mut objective = output
            .data
            .square()?
            .sum()?
            .add(&hn.square()?.sum()?.scale(0.2)?)?;
        if let Some(c) = &cn {
            close(&c.data(), &fixture(&format!("{name}.cell")));
            objective = objective.add(&c.square()?.sum()?.scale(0.3)?)?;
        }
        objective.backward()?;
        close(
            &input.grad().unwrap(),
            &fixture(&format!("{name}.input_grad")),
        );
        close(
            &hidden.grad().unwrap(),
            &fixture(&format!("{name}.hidden_grad")),
        );
        if cn.is_some() {
            close(
                &cell.grad().unwrap(),
                &fixture(&format!("{name}.cell_grad")),
            );
        }
        for (i, parameter) in model.parameters().iter().enumerate() {
            close(
                &parameter.grad().unwrap(),
                &fixture(&format!("{name}.parameter_grad.{i}")),
            );
        }
    }
    Ok(())
}

#[test]
fn typed_pack_roundtrip_and_padding_edge_cases() -> Result<()> {
    let a = Tensor::from_i64(vec![i64::MAX, i64::MIN], vec![2])?;
    let b = Tensor::from_i64(vec![9], vec![1])?;
    let packed = pack_sequence(&[a, b], true)?;
    assert_eq!(packed.data.data_i64()?, [i64::MAX, 9, i64::MIN]);
    let padded = pad_packed_sequence(&packed, false, -1.0, None)?.0;
    assert_eq!(padded.data_i64()?, [i64::MAX, 9, i64::MIN, -1]);
    let empty = Tensor::from_bool(vec![], vec![0, 2])?;
    assert_eq!(
        pad_sequence(&[empty.clone(), empty], true, 0.0)?.shape(),
        [2, 0, 2]
    );
    let malformed = PackedSequence {
        data: Tensor::zeros(&[3, 2])?,
        batch_sizes: vec![1, 2],
        sorted_indices: None,
        unsorted_indices: None,
    };
    assert!(malformed.validate().is_err());
    assert!(
        PackedSequence::new(
            Tensor::zeros(&[3])?,
            vec![2, 1],
            Some(vec![0, 0]),
            Some(vec![0, 1])
        )
        .is_err()
    );
    assert!(pack_padded_sequence(&Tensor::zeros(&[2, 3, 1])?, &[1, 2], true, true).is_err());
    for bad in [vec![0, 2], vec![4, 2], vec![1]] {
        assert!(pack_padded_sequence(&Tensor::zeros(&[2, 3, 1])?, &bad, true, false).is_err());
    }
    assert!(pad_packed_sequence(&packed, true, 0.0, Some(1)).is_err());
    assert!(pad_sequence(&[], true, 0.0).is_err());
    Ok(())
}

#[test]
fn padded_execution_ignores_nan_padding_and_keeps_original_order() -> Result<()> {
    let mut config = RecurrentConfig::new(2, 3);
    config.num_layers = 2;
    config.bidirectional = true;
    config.batch_first = false;
    let model = Gru::new(config, &mut Rng::new(13))?;
    let input = Tensor::parameter(values(30, 0), vec![3, 5, 2])?;
    let hidden = Tensor::parameter(values(36, 2), vec![4, 3, 3])?;
    let (reference, reference_hidden) =
        model.forward_with_lengths(&input.transpose(0, 1)?, &[2, 4, 3], Some(&hidden))?;
    let mut changed = input.data();
    for (batch, &length) in [2, 4, 3].iter().enumerate() {
        for time in length..5 {
            changed[(batch * 5 + time) * 2..(batch * 5 + time + 1) * 2].fill(f64::NAN);
        }
    }
    let changed = Tensor::parameter(changed, vec![3, 5, 2])?;
    let (actual, actual_hidden) =
        model.forward_with_lengths(&changed.transpose(0, 1)?, &[2, 4, 3], Some(&hidden))?;
    close(&actual.data(), &reference.data());
    close(&actual_hidden.data(), &reference_hidden.data());
    actual.square()?.sum()?.backward()?;
    let gradient = changed.grad().unwrap();
    assert!(gradient.iter().all(|x| x.is_finite()));
    for (batch, &length) in [2, 4, 3].iter().enumerate() {
        for time in length..5 {
            assert_eq!(
                &gradient[(batch * 5 + time) * 2..(batch * 5 + time + 1) * 2],
                &[0.0, 0.0]
            );
        }
    }
    assert_eq!(actual.dtype(), DType::F64);
    Ok(())
}

#[test]
fn packed_dropout_rng_replay_f32_and_state_validation() -> Result<()> {
    let mut config = RecurrentConfig::new(2, 3);
    config.num_layers = 3;
    config.bidirectional = true;
    config.dropout = 0.4;
    let mut model = Lstm::new(config, &mut Rng::new(42))?;
    model.to_dtype(DType::F32)?;
    let input = Tensor::new_with_dtype(values(24, 0), vec![3, 4, 2], DType::F32)?;
    let saved = model.rng_states();
    let (first, (h1, c1)) = model.forward_with_lengths(&input, &[1, 4, 2], None)?;
    model.load_rng_states(&saved)?;
    let (second, (h2, c2)) = model.forward_with_lengths(&input, &[1, 4, 2], None)?;
    assert_eq!(first.data(), second.data());
    assert_eq!(h1.data(), h2.data());
    assert_eq!(c1.data(), c2.data());
    assert_eq!(first.dtype(), DType::F32);
    first.square()?.mean()?.backward()?;
    assert!(
        model
            .parameters()
            .iter()
            .all(|p| p.grad().is_some_and(|g| g.iter().all(|v| v.is_finite())))
    );
    model.eval();
    assert_eq!(
        model
            .forward_with_lengths(&input, &[1, 4, 2], None)?
            .0
            .data(),
        model
            .forward_with_lengths(&input, &[1, 4, 2], None)?
            .0
            .data()
    );
    let packed = pack_padded_sequence(&input, &[1, 4, 2], true, false)?;
    assert!(
        model
            .forward_packed(
                &packed,
                Some((&Tensor::zeros(&[6, 3, 3])?, &Tensor::zeros(&[6, 3, 3])?))
            )
            .is_err()
    );
    assert!(pad_packed_sequence(&packed, true, 0.0, Some(usize::MAX)).is_err());
    Ok(())
}

#[test]
fn sorted_packed_initial_and_final_states_remain_in_their_batch_order() -> Result<()> {
    let mut config = RecurrentConfig::new(2, 3);
    config.num_layers = 2;
    config.bidirectional = true;
    let model = Rnn::new(config, &mut Rng::new(16))?;
    let input = Tensor::new(values(30, 0), vec![3, 5, 2])?;
    let hidden = Tensor::new(values(36, 2), vec![4, 3, 3])?;
    let unsorted = pack_padded_sequence(&input, &[2, 4, 3], true, false)?;
    let (expected, expected_hidden) = model.forward_packed(&unsorted, Some(&hidden))?;
    let order = [1, 2, 0];
    let sorted = pack_padded_sequence(&input.index_select(0, &order)?, &[4, 3, 2], true, true)?;
    assert!(sorted.sorted_indices.is_none());
    assert!(sorted.unsorted_indices.is_none());
    let (actual, actual_hidden) =
        model.forward_packed(&sorted, Some(&hidden.index_select(1, &order)?))?;
    close(&actual.data.data(), &expected.data.data());
    close(
        &actual_hidden.data(),
        &expected_hidden.index_select(1, &order)?.data(),
    );
    Ok(())
}
