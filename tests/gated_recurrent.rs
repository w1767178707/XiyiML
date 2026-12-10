use std::collections::BTreeMap;

use xiyiml::{
    DType, Result, Tensor,
    nn::{Gru, GruCell, Lstm, LstmCell, Module, RecurrentConfig},
    random::Rng,
};

fn values(count: usize, seed: usize) -> Vec<f64> {
    (0..count)
        .map(|i| (((i * 7 + seed * 13) % 41) as f64 - 20.0) / 32.0)
        .collect()
}

fn argument(prefix: &[usize], width: usize, seed: usize, dtype: DType) -> Result<Tensor> {
    let mut shape = prefix.to_vec();
    shape.push(width);
    let tensor = Tensor::new_with_dtype(values(shape.iter().product(), seed), shape, dtype)?;
    tensor.set_requires_grad(true)?;
    Ok(tensor)
}

fn weights(model: &dyn Module, bias: bool, dtype: DType) -> Result<Vec<Tensor>> {
    model.to_dtype(dtype)?;
    let named = model.named_parameters();
    assert_eq!(named.iter().any(|(n, _)| n.ends_with("bias")), bias);
    for (i, (_, t)) in named.iter().enumerate() {
        t.assign(&values(t.numel(), i + 5))?;
    }
    Ok(named.into_iter().map(|(_, t)| t).collect())
}

struct Oracle(BTreeMap<&'static str, Vec<f64>>);

impl Oracle {
    fn new() -> Self {
        Self(
            include_str!("fixtures/gated_recurrent_cpu.txt")
                .lines()
                .filter(|line| !line.starts_with('#'))
                .map(|line| {
                    let (name, row) = line.split_once('|').unwrap();
                    (name, row.split(',').map(|v| v.parse().unwrap()).collect())
                })
                .collect(),
        )
    }

    fn compare(&self, actual: &Tensor, name: String) {
        let tol = if actual.dtype() == DType::F32 {
            3e-5
        } else {
            5e-11
        };
        self.compare_with_tol(actual, name, tol)
    }
    fn compare_with_tol(&self, actual: &Tensor, name: String, tol: f64) {
        let expected = &self.0[name.as_str()];
        assert_eq!(actual.numel(), expected.len(), "{name}");
        for (i, (a, b)) in actual.data().iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "{name}[{i}] {a} vs {b}"
            );
        }
    }

    fn derivatives(&self, name: &str, outputs: &[Tensor], args: &[Tensor]) -> Result<()> {
        let dtype = outputs[0].dtype();
        let mut loss = Tensor::full(&[], 0.0, dtype)?;
        for (i, y) in outputs.iter().enumerate() {
            self.compare(y, format!("{name}.output{i}"));
            loss = loss.add(&y.square()?.sum()?.scale(1.0 / (i + 1) as f64)?)?;
        }
        let mut dot = Tensor::full(&[], 0.0, dtype)?;
        for (i, g) in loss.gradients(args, None, true)?.iter().enumerate() {
            self.compare(g, format!("{name}.grad{i}"));
            let direction = Tensor::new_with_dtype(values(g.numel(), i + 3), g.shape(), dtype)?;
            dot = dot.add(&g.mul(&direction)?.sum()?)?;
        }
        for (i, h) in dot.gradients(args, None, false)?.iter().enumerate() {
            self.compare(h, format!("{name}.hvp{i}"));
        }
        Ok(())
    }
}

fn cells(kind: &str, projection: usize) -> Result<()> {
    let oracle = Oracle::new();
    let hidden = if projection == 0 { 3 } else { projection };
    for (dtype, tag) in [(DType::F32, "float32"), (DType::F64, "float64")] {
        for (layout, prefix) in [("single", &[][..]), ("batch", &[2][..])] {
            for bias in [false, true] {
                let name = format!("{kind}.{layout}.{}.{tag}", usize::from(bias));
                let x = argument(prefix, 2, 0, dtype)?;
                let h = argument(prefix, hidden, 1, dtype)?;
                let mut args = vec![x.clone(), h.clone()];
                let mut rng = Rng::new(7);
                let outputs = if kind == "gru" {
                    let m = GruCell::with_bias(2, 3, bias, &mut rng)?;
                    args.extend(weights(&m, bias, dtype)?);
                    oracle.compare(&m.forward(&x)?, format!("{name}.zero0"));
                    let y = m.forward_with_state(&x, Some(&h))?;
                    assert_eq!(y.shape(), h.shape());
                    vec![y]
                } else {
                    let c = argument(prefix, 3, 2, dtype)?;
                    let m = LstmCell::with_projection_and_bias(2, 3, projection, bias, &mut rng)?;
                    args.push(c.clone());
                    args.extend(weights(&m, bias, dtype)?);
                    oracle.compare(&m.forward(&x)?, format!("{name}.zero0"));
                    let (_, zero_c) = m.forward_with_state(&x, None)?;
                    oracle.compare(&zero_c, format!("{name}.zero1"));
                    let (y, memory) = m.forward_with_state(&x, Some((&h, &c)))?;
                    assert_eq!(y.shape(), h.shape());
                    assert_eq!(memory.shape(), c.shape());
                    vec![y, memory]
                };
                oracle.derivatives(&name, &outputs, &args)?;
            }
        }
    }
    Ok(())
}

#[test]
fn gru_cell_matches_native_with_and_without_bias() -> Result<()> {
    cells("gru", 0)
}
#[test]
fn lstm_cell_matches_native_with_and_without_bias() -> Result<()> {
    cells("lstm", 0)
}
#[test]
fn projected_cell_matches_single_native_projected_time_step() -> Result<()> {
    cells("proj", 2)
}

fn sequences(kind: &str, projection: usize) -> Result<()> {
    let oracle = Oracle::new();
    let hidden = if projection == 0 { 3 } else { projection };
    for (dtype, tag) in [(DType::F32, "float32"), (DType::F64, "float64")] {
        for packed in [true, false] {
            let layout = if packed { "packed" } else { "dense" };
            let name = format!("{kind}.{layout}.0.{tag}");
            let prefix: &[usize] = if packed { &[2, 3] } else { &[3] };
            let state_prefix: &[usize] = if packed { &[4, 2] } else { &[4] };
            let x = argument(prefix, 2, 0, dtype)?;
            let h = argument(state_prefix, hidden, 1, dtype)?;
            let mut args = vec![x.clone(), h.clone()];
            let mut config = RecurrentConfig::new(2, 3);
            config.num_layers = 2;
            config.bidirectional = true;
            config.proj_size = projection;
            let outputs = if kind == "gru" {
                let model = Gru::with_bias(config, false, &mut Rng::new(1))?;
                args.extend(weights(&model, false, dtype)?);
                let (y, last) = if packed {
                    model.forward_with_lengths(&x, &[1, 3], Some(&h))?
                } else {
                    model.forward_with_state(&x, Some(&h))?
                };
                vec![y, last]
            } else {
                let c = argument(state_prefix, 3, 2, dtype)?;
                args.push(c.clone());
                let model = Lstm::with_bias(config, false, &mut Rng::new(1))?;
                args.extend(weights(&model, false, dtype)?);
                let initial = Some((&h, &c));
                let (y, (last, memory)) = if packed {
                    model.forward_with_lengths(&x, &[1, 3], initial)?
                } else {
                    model.forward_with_state(&x, initial)?
                };
                vec![y, last, memory]
            };
            let mut output_shape = prefix.to_vec();
            output_shape.push(2 * hidden);
            assert_eq!(outputs[0].shape(), output_shape);
            assert_eq!(outputs[1].shape(), h.shape());
            oracle.derivatives(&name, &outputs, &args)?;
        }
    }
    Ok(())
}
#[test]
fn bias_free_gru_dense_and_unsorted_packed_match_native() -> Result<()> {
    sequences("gru", 0)
}
#[test]
fn bias_free_lstm_dense_and_unsorted_packed_match_native() -> Result<()> {
    sequences("lstm", 0)
}
#[test]
fn bias_free_projected_lstm_dense_and_unsorted_packed_match_native() -> Result<()> {
    sequences("proj", 2)
}

#[test]
fn invalid_states_and_forget_bias_return_errors() -> Result<()> {
    let mut rng = Rng::new(0);
    let gru = GruCell::with_bias(2, 3, false, &mut rng)?;
    let lstm = LstmCell::with_projection_and_bias(2, 3, 1, false, &mut rng)?;
    let x = Tensor::zeros(&[2])?;
    let h = Tensor::zeros(&[1])?;
    let c = Tensor::zeros(&[3])?;
    assert!(gru.step(&x, &c.unsqueeze(0)?).is_err());
    assert!(gru.step(&x.unsqueeze(0)?, &c).is_err());
    assert!(lstm.step(&x, &h.unsqueeze(0)?, &c).is_err());
    assert!(lstm.step(&x, &h, &h).is_err());
    assert!(lstm.step(&x, &h, &c.to_dtype(DType::F32)?).is_err());
    assert!(lstm.with_forget_bias(1.0).is_err());
    assert!(LstmCell::with_projection_and_bias(2, 3, 3, false, &mut rng).is_err());
    assert!(gru.forward(&Tensor::zeros(&[])?).is_err());
    Ok(())
}

#[test]
fn projected_lstm_autocast_carries_low_hidden_and_full_precision_memory() -> Result<()> {
    use xiyiml::amp::{AutocastConfig, autocast};
    let oracle = Oracle::new();
    for (dtype, tag, tol) in [
        (DType::BF16, "bfloat16", 0.002),
        (DType::F16, "float16", 0.0003),
    ] {
        for packed in [true, false] {
            for supplied in [true, false] {
                let layout = if packed { "packed" } else { "dense" };
                let name = format!("proj.{layout}.0.float32.{tag}.{}", usize::from(supplied));
                let x = argument(if packed { &[2, 3] } else { &[3] }, 2, 0, DType::F32)?;
                let prefix: &[usize] = if packed { &[4, 2] } else { &[4] };
                let h = argument(prefix, 2, 1, DType::F32)?;
                let c = argument(prefix, 3, 2, DType::F32)?;
                let mut config = RecurrentConfig::new(2, 3);
                config.num_layers = 2;
                config.bidirectional = true;
                config.proj_size = 2;
                let model = Lstm::with_bias(config, false, &mut Rng::new(1))?;
                let mut args = vec![x.clone()];
                if supplied {
                    args.extend([h.clone(), c.clone()]);
                }
                args.extend(weights(&model, false, DType::F32)?);
                let state = supplied.then_some((&h, &c));
                let (output, (hidden, memory)) = autocast(
                    AutocastConfig {
                        enabled: true,
                        dtype,
                    },
                    || {
                        if packed {
                            model.forward_with_lengths(&x, &[1, 3], state)
                        } else {
                            model.forward_with_state(&x, state)
                        }
                    },
                )?;
                assert_eq!(
                    [output.dtype(), hidden.dtype(), memory.dtype()],
                    [dtype, dtype, DType::F32]
                );
                let mut loss = Tensor::full(&[], 0.0, DType::F32)?;
                for (i, y) in [output, hidden, memory].into_iter().enumerate() {
                    oracle.compare_with_tol(&y, format!("{name}.output{i}"), tol);
                    loss = loss.add(
                        &y.to_dtype(DType::F32)?
                            .square()?
                            .sum()?
                            .scale(1.0 / (i + 1) as f64)?,
                    )?;
                }
                for (i, g) in loss.gradients(&args, None, false)?.into_iter().enumerate() {
                    oracle.compare_with_tol(&g, format!("{name}.grad{i}"), tol);
                }
            }
        }
    }
    Ok(())
}
