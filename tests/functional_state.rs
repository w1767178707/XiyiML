use std::collections::BTreeMap;
use xiyiml::{
    DType, Result, Tensor,
    func::{FunctionalState, functional_call, stack_module_state, vmap},
    nn::{
        Dropout, Flatten, Gelu, GeluTanh, Identity, LazyLinear, Linear, Module, Relu, Residual,
        Sequential, Sigmoid, Silu, Softmax, SwiGlu, Tanh,
    },
    random::Rng,
};

type State = BTreeMap<String, Tensor>;
type Reference = BTreeMap<&'static str, Vec<f64>>;
fn reference() -> Reference {
    include_str!("fixtures/functional_state_cpu.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (k, v) = line.split_once('|').unwrap();
            (k, v.split(',').map(|v| v.parse().unwrap()).collect())
        })
        .collect()
}
fn close(actual: &Tensor, expected: &[f64]) {
    let tolerance = if actual.dtype() == DType::F64 {
        1e-10
    } else {
        2e-5
    };
    assert_eq!(actual.numel(), expected.len());
    for (a, b) in actual.data().iter().zip(expected) {
        assert!((a - b).abs() <= tolerance * (1. + b.abs()), "{a} vs {b}");
    }
}
fn leaf(data: &[f64], shape: &[usize], dtype: DType) -> Result<Tensor> {
    let t = Tensor::new_with_dtype(data.to_vec(), shape.to_vec(), dtype)?;
    t.set_requires_grad(true)?;
    Ok(t)
}
fn check_derivatives(r: &Reference, prefix: &str, y: &Tensor, args: &[Tensor]) -> Result<()> {
    close(y, &r[format!("{prefix}.out").as_str()]);
    let gradients = y.square()?.sum()?.gradients(args, None, true)?;
    let mut dot = Tensor::full(&[], 0., y.dtype())?;
    for (i, g) in gradients.iter().enumerate() {
        close(g, &r[format!("{prefix}.g{i}").as_str()]);
        dot = dot.add(&g.sum()?.scale((i + 1) as f64 * 0.125)?)?;
    }
    for (i, h) in dot.gradients(args, None, false)?.iter().enumerate() {
        close(h, &r[format!("{prefix}.h{i}").as_str()]);
    }
    Ok(())
}
#[test]
fn tied_partial_replacement_preserves_nonleaf_and_original_graphs() -> Result<()> {
    let r = reference();
    for (tag, dtype) in [("f64", DType::F64), ("f32", DType::F32)] {
        let mut branch = SwiGlu::new(2, 3, 2, &mut Rng::new(7))?;
        branch.value.weight = branch.gate.weight.clone();
        let model = Residual { branch };
        model.to_dtype(dtype)?;
        let prefix = format!("{tag}.tied");
        model
            .branch
            .output
            .weight
            .assign(&r[format!("{prefix}.output").as_str()])?;
        let x = leaf(&r[format!("{prefix}.x").as_str()], &[2, 2], dtype)?;
        let base = leaf(&r[format!("{prefix}.base").as_str()], &[2, 3], dtype)?;
        let replacement = base.scale(0.75)?.transpose(0, 1)?;
        let mut state = State::from([("value.weight".into(), replacement.clone())]);
        let original = model.branch.gate.weight.data();
        let version = model.branch.gate.weight.version();
        let y = functional_call(&model, &state, &x, false)?;
        check_derivatives(
            &r,
            &prefix,
            &y,
            &[x.clone(), base, model.branch.output.weight.clone()],
        )?;
        assert_eq!(model.branch.gate.weight.data(), original);
        assert_eq!(model.branch.gate.weight.version(), version);
        assert!(functional_call(&model, &state, &x, true).is_err());
        state.insert("output.weight".into(), model.branch.output.weight.clone());
        close(&functional_call(&model, &state, &x, true)?, &y.data());
        state.insert("gate.weight".into(), replacement.clone());
        close(&functional_call(&model, &state, &x, true)?, &y.data());
        state.insert("gate.weight".into(), replacement.copy());
        assert!(functional_call(&model, &state, &x, true).is_err());
    }
    Ok(())
}
fn network() -> Result<Sequential> {
    let mut rng = Rng::new(7);
    Ok(Sequential::new()
        .add(Linear::new(2, 3, true, &mut rng)?)
        .add(Tanh)
        .add(Linear::new(3, 2, true, &mut rng)?))
}

#[test]
fn stacked_ensemble_matches_torch_vmap_values_vjp_and_joint_hvp() -> Result<()> {
    let r = reference();
    for (tag, dtype) in [("f64", DType::F64), ("f32", DType::F32)] {
        let models = [network()?, network()?, network()?];
        for (i, model) in models.iter().enumerate() {
            model.to_dtype(dtype)?;
            for (name, tensor) in model.named_parameters() {
                tensor.assign(&r[format!("{tag}.m{i}.{name}").as_str()])?;
            }
        }
        let stack = stack_module_state(&[&models[0], &models[1], &models[2]])?;
        assert_eq!(stack.len(), 3);
        assert!(stack.member(3).is_err());
        assert!(stack.buffers().is_empty());
        let x = leaf(&r[format!("{tag}.tied.x").as_str()], &[2, 2], dtype)?;
        let mut args = vec![x.clone()];
        args.extend(stack.parameters().values().cloned());
        assert!(args[1..].iter().all(|t| t.is_leaf() && t.requires_grad()));
        let y = vmap(
            |values| {
                let member = stack
                    .parameters()
                    .keys()
                    .cloned()
                    .zip(values.iter().cloned())
                    .collect();
                functional_call(&models[0], &member, &x, true)
            },
            &args[1..],
            &[Some(0); 4],
            0,
        )?;
        check_derivatives(&r, &format!("{tag}.ensemble"), &y, &args)?;
        for (i, model) in models.iter().enumerate() {
            let out = functional_call(&models[0], &stack.member(i)?, &x, true)?;
            close(&out, &model.forward(&x)?.data());
        }
        y.sum()?.backward()?;
        assert!(
            models
                .iter()
                .flat_map(|m| m.parameters())
                .all(|t| t.grad().is_none())
        );
        assert!(args[1..].iter().all(|t| t.grad().is_some()));
        let before = stack.parameters()["0.weight"].data();
        models[0].named_parameters()[0].1.assign(&[0.; 6])?;
        assert_eq!(stack.parameters()["0.weight"].data(), before);
    }
    Ok(())
}

#[derive(Debug)]
struct AffineWithBuffer {
    gain: Tensor,
    offset: Tensor,
    count: Tensor,
}
impl Module for AffineWithBuffer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.mul(&self.gain)?.add(&self.offset)
    }
    fn forward_with_state(&self, x: &Tensor, state: &FunctionalState<'_>) -> Result<Tensor> {
        x.mul(state.get("gain")?)?.add(state.get("offset")?)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.gain.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("gain".into(), self.gain.clone())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("offset".into(), self.offset.clone()),
            ("count".into(), self.count.clone()),
        ]
    }
}
#[test]
fn custom_buffer_tensor_graph_and_exact_integer_stacking() -> Result<()> {
    let new = |n| -> Result<_> {
        Ok(AffineWithBuffer {
            gain: Tensor::scalar(2.),
            offset: Tensor::scalar(1.),
            count: Tensor::from_i64(vec![n], vec![])?,
        })
    };
    let a = new(i64::MAX)?;
    let b = new(i64::MIN)?;
    let x = Tensor::scalar(3.);
    let shift = Tensor::parameter(vec![4.], vec![])?;
    let values = State::from([("offset".into(), shift.square()?)]);
    let out = functional_call(&a, &values, &x, false)?;
    assert_eq!(out.item()?, 22.);
    out.backward()?;
    assert_eq!(shift.grad(), Some(vec![8.]));
    assert_eq!(a.offset.item()?, 1.);
    let stack = stack_module_state(&[&a, &b])?;
    assert_eq!(stack.buffers()["count"].data_i64()?, [i64::MAX, i64::MIN]);
    assert!(!stack.parameters()["gain"].requires_grad());
    assert_eq!(stack.member(1)?["count"].data_i64()?, [i64::MIN]);
    assert_eq!(
        functional_call(&a, &stack.member(1)?, &x, true)?.item()?,
        7.
    );
    Ok(())
}
#[test]
fn validation_rejects_typo_shape_dtype_unmaterialized_and_impure_layers() -> Result<()> {
    let x = Tensor::ones(&[2, 2])?;
    let linear = Linear::new(2, 3, true, &mut Rng::new(5))?;
    for (name, wrong) in [
        ("weights", linear.weight.clone()),
        ("weight", x.clone()),
        ("weight", linear.weight.to_dtype(DType::F32)?),
    ] {
        assert!(functional_call(&linear, &State::from([(name.into(), wrong)]), &x, false).is_err());
    }
    let lazy = LazyLinear::new(3, true, 10)?;
    assert!(functional_call(&lazy, &State::new(), &x, false).is_err());
    assert!(!lazy.is_initialized());
    assert!(stack_module_state(&[&lazy]).is_err());
    let stochastic = Sequential::new().add(Relu).add(Dropout::new(0.5, 9)?);
    let before = stochastic.rng_states();
    assert!(functional_call(&stochastic, &State::new(), &x, true).is_err());
    assert_eq!(stochastic.rng_states(), before);
    Ok(())
}
#[test]
fn ensemble_rejects_incompatible_schema_mode_root_and_alias_layout() -> Result<()> {
    assert!(stack_module_state(&[]).is_err());
    assert!(stack_module_state(&[&Relu, &Tanh]).is_err());
    let mut a = network()?;
    let b = network()?;
    a.eval();
    assert!(stack_module_state(&[&a, &b]).is_err());
    a.train();
    b.parameters()[0].set_requires_grad(false)?;
    assert!(stack_module_state(&[&a, &b]).is_err());
    b.parameters()[0].set_requires_grad(true)?;
    b.to_dtype(DType::F32)?;
    assert!(stack_module_state(&[&a, &b]).is_err());
    let mut tied = SwiGlu::new(2, 3, 2, &mut Rng::new(10))?;
    tied.value.weight = tied.gate.weight.clone();
    let untied = SwiGlu::new(2, 3, 2, &mut Rng::new(11))?;
    assert!(stack_module_state(&[&tied, &untied]).is_err());
    let stack = stack_module_state(&[&tied, &tied])?;
    assert_eq!(stack.parameters().len(), 2);
    let x = Tensor::ones(&[3, 2])?;
    close(
        &functional_call(&tied, &stack.member(0)?, &x, true)?,
        &tied.forward(&x)?.data(),
    );
    Ok(())
}
#[test]
fn parameterless_nested_layers_preserve_ordinary_forward() -> Result<()> {
    let model = Sequential::new()
        .add(
            Sequential::new()
                .add(Identity)
                .add(Flatten::default())
                .add(Sigmoid)
                .add(Relu)
                .add(Gelu)
                .add(GeluTanh)
                .add(Silu),
        )
        .add(Softmax::new(1));
    let x = Tensor::new(vec![-1., 2., 3., -0.2], vec![1, 2, 2])?;
    close(
        &functional_call(&model, &State::new(), &x, true)?,
        &model.forward(&x)?.data(),
    );
    let stack = stack_module_state(&[&model, &model])?;
    assert!(stack.member(1)?.is_empty());
    Ok(())
}
