use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    nn::{Gru, Lstm, Module, RecurrentConfig, Rnn, RnnBase, RnnCell, RnnNonlinearity, RnnOptions},
    random::Rng,
};
fn refs() -> BTreeMap<&'static str, Vec<f64>> {
    include_str!("fixtures/recurrent_options_cpu.txt")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once('|').unwrap();
            (
                name,
                values
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect(),
            )
        })
        .collect()
}
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{i}: {a} != {b}; tol {tol}"
        );
    }
}
fn parameter(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    let tensor = Tensor::new_with_dtype(data, shape.to_vec(), dtype)?;
    tensor.set_requires_grad(true)?;
    Ok(tensor)
}
fn assign(model: &dyn Module, name: &str, dtype: DType) -> Result<Vec<Tensor>> {
    let refs = refs();
    model.to_dtype(dtype)?;
    let parameters = model.parameters();
    for (i, p) in parameters.iter().enumerate() {
        p.assign(&refs[format!("{name}.p{i}").as_str()])?;
    }
    Ok(parameters)
}
fn check(name: &str, outputs: &[Tensor], args: &[Tensor]) -> Result<()> {
    let refs = refs();
    let dtype = outputs[0].dtype();
    let tolerance = if dtype == DType::F64 { 3e-9 } else { 3e-4 };
    let mut objective = Tensor::full(&[], 0.0, dtype)?;
    for (i, out) in outputs.iter().enumerate() {
        close(
            &out.data(),
            &refs[format!("{name}.out{i}").as_str()],
            tolerance,
        );
        objective = objective.add(&out.square()?.sum()?.scale([1.0, 0.3, 0.2][i])?)?;
    }
    let gradients = objective.gradients(args, None, true)?;
    let mut dot = Tensor::full(&[], 0.0, dtype)?;
    for (i, g) in gradients.iter().enumerate() {
        close(&g.data(), &refs[format!("{name}.g{i}").as_str()], tolerance);
        let direction = Tensor::new_with_dtype(
            (0..g.numel()).map(|j| 0.12 + j as f64 * 0.025).collect(),
            g.shape(),
            dtype,
        )?;
        dot = dot.add(&g.mul(&direction)?.sum()?)?;
    }
    for (i, h) in dot.gradients(args, None, false)?.iter().enumerate() {
        close(
            &h.data(),
            &refs[format!("{name}.h{i}").as_str()],
            tolerance * 5.0,
        );
    }
    Ok(())
}
#[test]
fn rnn_cell_relu_bias_free_and_unbatched_match_native_joint_hvp() -> Result<()> {
    let refs = refs();
    for dtype in [DType::F64, DType::F32] {
        for (activation, bias, single) in [
            (RnnNonlinearity::Relu, false, true),
            (RnnNonlinearity::Relu, true, false),
            (RnnNonlinearity::Tanh, false, false),
        ] {
            let name = format!(
                "cell.{}.{}.{}",
                if activation == RnnNonlinearity::Relu {
                    "relu"
                } else {
                    "tanh"
                },
                usize::from(bias),
                if dtype == DType::F64 { "f64" } else { "f32" }
            );
            let model = RnnCell::with_options(
                2,
                3,
                RnnOptions {
                    nonlinearity: activation,
                    bias,
                },
                &mut Rng::new(1),
            )?;
            let parameters = assign(&model, &name, dtype)?;
            let x = parameter(
                refs[format!("{name}.x").as_str()].clone(),
                if single { &[2] } else { &[2, 2] },
                dtype,
            )?;
            let initial = parameter(
                refs[format!("{name}.initial").as_str()].clone(),
                if single { &[3] } else { &[2, 3] },
                dtype,
            )?;
            let output = model.step(&x, &initial)?;
            assert_eq!(model.forward(&x)?.shape(), output.shape());
            let mut args = vec![x, initial];
            args.extend(parameters);
            check(&name, &[output], &args)?;
        }
    }
    Ok(())
}
fn sequence(case: &str) -> Result<()> {
    let refs = refs();
    for dtype in [DType::F64, DType::F32] {
        for batch_first in [false, true] {
            let name = format!(
                "sequence.{case}.{}",
                if dtype == DType::F64 { "f64" } else { "f32" }
            );
            let mut config = RecurrentConfig::new(2, 3);
            config.num_layers = 2;
            config.bidirectional = true;
            config.batch_first = batch_first;
            let mut args = vec![
                parameter(refs[format!("{name}.x").as_str()].clone(), &[4, 2], dtype)?,
                parameter(
                    refs[format!("{name}.initial").as_str()].clone(),
                    &[4, if case == "lstm_projected" { 2 } else { 3 }],
                    dtype,
                )?,
            ];
            let (outputs, parameters) = match case {
                "gru" => {
                    let model = Gru::new(config, &mut Rng::new(2))?;
                    let parameters = assign(&model, &name, dtype)?;
                    let (output, h) = model.sequence(&args[0], Some(&args[1]))?;
                    assert_eq!(model.forward(&args[0])?.shape(), output.shape());
                    (vec![output, h], parameters)
                }
                "lstm_projected" => {
                    config.proj_size = 2;
                    let model = Lstm::new(config, &mut Rng::new(2))?;
                    let parameters = assign(&model, &name, dtype)?;
                    args.push(parameter(
                        refs[format!("{name}.cell").as_str()].clone(),
                        &[4, 3],
                        dtype,
                    )?);
                    let (output, (h, c)) =
                        model.sequence(&args[0], Some(&(args[1].clone(), args[2].clone())))?;
                    assert_eq!(model.forward(&args[0])?.shape(), output.shape());
                    (vec![output, h, c], parameters)
                }
                _ => {
                    let relu = case == "rnn_relu";
                    let model = Rnn::with_options(
                        config,
                        RnnOptions {
                            nonlinearity: if relu {
                                RnnNonlinearity::Relu
                            } else {
                                RnnNonlinearity::Tanh
                            },
                            bias: !relu,
                        },
                        &mut Rng::new(2),
                    )?;
                    let parameters = assign(&model, &name, dtype)?;
                    let (output, h) = model.sequence(&args[0], Some(&args[1]))?;
                    (vec![output, h], parameters)
                }
            };
            args.extend(parameters);
            check(&name, &outputs, &args)?;
        }
    }
    Ok(())
}
#[test]
fn recurrent_base_can_carry_typed_state_between_chunks() -> Result<()> {
    fn verify<M: RnnBase>(model: &M, input: &Tensor) -> Result<()> {
        assert_eq!(model.config().input_size, 2);
        let expected = model.sequence(input, None)?.0;
        let (first, state) = model.sequence(&input.narrow(1, 0, 2)?, None)?;
        let (last, _) = model.sequence(&input.narrow(1, 2, 2)?, Some(&state))?;
        close(
            &Tensor::concat(&[first, last], 1)?.data(),
            &expected.data(),
            1e-12,
        );
        Ok(())
    }
    let mut rng = Rng::new(18);
    let input = Tensor::parameter((0..16).map(|x| x as f64 / 8.0).collect(), vec![2, 4, 2])?;
    let config = RecurrentConfig::new(2, 4);
    verify(&Rnn::new(config.clone(), &mut rng)?, &input)?;
    verify(&Gru::new(config.clone(), &mut rng)?, &input)?;
    verify(&Lstm::new(config, &mut rng)?, &input)
}

#[test]
fn multilayer_bidirectional_relu_rnn_unbatched_matches_native() -> Result<()> {
    sequence("rnn_relu")
}
#[test]
fn multilayer_tanh_rnn_unbatched_matches_native() -> Result<()> {
    sequence("rnn_tanh")
}
#[test]
fn gru_unbatched_state_and_higher_graph_match_native() -> Result<()> {
    sequence("gru")
}
#[test]
fn projected_lstm_unbatched_hidden_cell_and_joint_hvp_match_native() -> Result<()> {
    sequence("lstm_projected")
}

#[test]
fn packed_relu_bias_free_matches_independent_unbatched_sequences() -> Result<()> {
    let mut config = RecurrentConfig::new(2, 3);
    config.num_layers = 2;
    config.bidirectional = true;
    let model = Rnn::with_options(
        config,
        RnnOptions {
            nonlinearity: RnnNonlinearity::Relu,
            bias: false,
        },
        &mut Rng::new(9),
    )?;
    let input = Tensor::parameter(
        (0..16).map(|i| i as f64 * 0.03 - 0.2).collect(),
        vec![2, 4, 2],
    )?;
    let (packed_output, packed_hidden) = model.forward_with_lengths(&input, &[4, 2], None)?;
    for (row, length) in [4, 2].into_iter().enumerate() {
        let x = input
            .narrow(0, row, 1)?
            .squeeze(Some(0))?
            .narrow(0, 0, length)?;
        let (output, hidden) = model.forward_with_state(&x, None)?;
        close(
            &packed_output
                .narrow(0, row, 1)?
                .squeeze(Some(0))?
                .narrow(0, 0, length)?
                .data(),
            &output.data(),
            1e-12,
        );
        close(
            &packed_hidden.narrow(1, row, 1)?.squeeze(Some(1))?.data(),
            &hidden.data(),
            1e-12,
        );
    }
    let loss = packed_output
        .square()?
        .sum()?
        .add(&packed_hidden.square()?.sum()?)?;
    assert!(
        loss.hvp(&input, &input.ones_like()?, false)?
            .data()
            .iter()
            .all(|v| v.is_finite())
    );
    let before = model.parameters()[0].data();
    assert!(
        model
            .forward_with_state(&Tensor::zeros(&[0, 2])?, None)
            .is_err()
    );
    assert!(
        model
            .forward_with_state(&Tensor::zeros(&[4, 2])?, Some(&Tensor::zeros(&[4, 1, 3])?))
            .is_err()
    );
    assert_eq!(model.parameters()[0].data(), before);
    Ok(())
}
