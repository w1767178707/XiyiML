use std::{
    cell::{Cell, RefCell},
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
};
use xiyiml::{
    DType, Result, Tensor,
    autograd::CheckpointModule,
    is_grad_enabled,
    nn::{Dropout, Module, Sequential, Tanh},
    no_grad,
    random::RngState,
};

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 1e-12 * (1.0 + b.abs()),
            "element {i}: {a} != {b}"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    None,
    InvalidOutput,
    Panic,
}

#[derive(Debug)]
struct Stateful {
    counter: Tensor,
    dropout: Dropout,
    training: bool,
    failure: Rc<Cell<Failure>>,
}
impl Stateful {
    fn new(failure: Rc<Cell<Failure>>) -> Result<Self> {
        Ok(Self {
            // Adjacent integers here round to the same f64. Restoration must
            // compare and restore typed I64 values, without a floating detour.
            counter: Tensor::from_i64(vec![1_i64 << 53], vec![])?,
            dropout: Dropout::new(0.5, 29)?,
            training: true,
            failure,
        })
    }
}
impl Module for Stateful {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.counter.assign_tensor(&Tensor::from_i64(
            vec![self.counter.data_i64()?[0] + 1],
            vec![],
        )?)?;
        let output = self.dropout.forward(input)?;
        match self.failure.get() {
            Failure::None => output.square(),
            Failure::InvalidOutput => Tensor::from_i64(vec![7], vec![]),
            Failure::Panic => panic!("intentional checkpoint replay panic"),
        }
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("counter".into(), self.counter.clone())]
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.dropout.rng_states()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.dropout.validate_rng_states(states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.dropout.load_rng_states(states)
    }
    fn train(&mut self) {
        self.training = true;
        self.dropout.train();
    }
    fn eval(&mut self) {
        self.training = false;
        self.dropout.eval();
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

#[test]
fn invalid_initial_output_rolls_back_buffers_rng_and_mode() -> Result<()> {
    let failure = Rc::new(Cell::new(Failure::InvalidOutput));
    let model = CheckpointModule::new(Stateful::new(failure)?);
    let initial_rng = model.rng_states();
    let initial_counter = model.inner().counter.data_i64()?;
    let x = Tensor::parameter(vec![1.0; 8], vec![8])?;
    let error = model.forward(&x).unwrap_err();
    assert!(error.to_string().contains("output must be floating"));
    assert_eq!(model.inner().counter.data_i64()?, initial_counter);
    assert_eq!(model.rng_states(), initial_rng);
    assert!(model.is_training());
    assert!(model.inner().dropout.is_training());
    assert!(x.grad().is_none());
    assert!(is_grad_enabled());
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParameterAction {
    None,
    Assign,
    Replace,
}

#[derive(Debug)]
struct Weight {
    weight: RefCell<Tensor>,
    action: Cell<ParameterAction>,
}
impl Weight {
    fn new() -> Result<Self> {
        Ok(Self {
            weight: RefCell::new(Tensor::parameter(vec![2.0], vec![])?),
            action: Cell::new(ParameterAction::None),
        })
    }
}
impl Module for Weight {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if is_grad_enabled() {
            match self.action.get() {
                ParameterAction::None => {}
                ParameterAction::Assign => self.weight.borrow().assign(&[3.0])?,
                ParameterAction::Replace => {
                    let previous = self.weight.borrow().clone();
                    self.weight
                        .replace(Tensor::parameter(previous.data(), previous.shape())?);
                }
            }
        }
        input.mul(&self.weight.borrow())
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.borrow().clone()]
    }
}

#[test]
fn replacing_parameters_with_equal_values_is_rejected_before_or_during_replay() -> Result<()> {
    for create_graph in [false, true] {
        for during_replay in [false, true] {
            let model = CheckpointModule::new(Weight::new()?);
            let original_weight = model.parameters().remove(0);
            let x = Tensor::parameter(vec![1.5], vec![])?;
            let output = model.forward(&x)?;
            x.set_grad(vec![5.0])?;
            original_weight.set_grad(vec![7.0])?;
            if during_replay {
                model.inner().action.set(ParameterAction::Replace);
            } else {
                model
                    .inner()
                    .weight
                    .replace(Tensor::parameter(original_weight.data(), vec![])?);
            }
            let result = if create_graph {
                output
                    .gradients(std::slice::from_ref(&x), None, true)
                    .map(|_| ())
            } else {
                output.backward()
            };
            let error = result.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("replaced or reordered parameters"),
                "{error}"
            );
            assert_eq!(x.grad().unwrap(), [5.0]);
            assert_eq!(original_weight.grad().unwrap(), [7.0]);
            assert!(model.parameters()[0].grad().is_none());
            assert!(is_grad_enabled());
        }
    }
    Ok(())
}

#[test]
fn replay_parameter_assignment_is_an_error_without_partial_gradient_commits() -> Result<()> {
    for create_graph in [false, true] {
        let model = CheckpointModule::new(Weight::new()?);
        let weight = model.parameters().remove(0);
        let x = Tensor::parameter(vec![1.5], vec![])?;
        let output = model.forward(&x)?;
        x.set_grad(vec![5.0])?;
        weight.set_grad(vec![7.0])?;
        model.inner().action.set(ParameterAction::Assign);
        let result = if create_graph {
            output
                .gradients(std::slice::from_ref(&x), None, true)
                .map(|_| ())
        } else {
            output.backward()
        };
        let error = result.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("modified an explicit input or parameter"),
            "{error}"
        );
        assert_eq!(x.grad().unwrap(), [5.0]);
        assert_eq!(weight.grad().unwrap(), [7.0]);
        assert!(is_grad_enabled());
    }
    Ok(())
}

#[derive(Debug)]
struct FixedBuffers {
    scale: Tensor,
    exact_integer: Tensor,
    flag: Tensor,
}
impl Module for FixedBuffers {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.scale)?.square()
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("scale".into(), self.scale.clone()),
            ("exact_integer".into(), self.exact_integer.clone()),
            ("flag".into(), self.flag.clone()),
        ]
    }
}

#[test]
fn unchanged_typed_buffers_keep_versions_and_direct_constant_higher_order_graphs() -> Result<()> {
    let model = CheckpointModule::new(FixedBuffers {
        scale: Tensor::new(vec![3.0], vec![])?,
        exact_integer: Tensor::from_i64(vec![(1_i64 << 53) + 1], vec![])?,
        flag: Tensor::from_bool(vec![true], vec![])?,
    });
    let versions: Vec<_> = model
        .named_buffers()
        .iter()
        .map(|(_, t)| t.version())
        .collect();
    let x = Tensor::parameter(vec![2.0], vec![])?;
    let output = model.forward(&x)?;
    let first = output
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&first.data(), &[36.0]);
    let second = first
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    close(&second.data(), &[18.0]);
    let current: Vec<_> = model
        .named_buffers()
        .iter()
        .map(|(_, t)| t.version())
        .collect();
    assert_eq!(
        current, versions,
        "unchanged buffers must not be reassigned during replay"
    );
    assert_eq!(model.inner().exact_integer.data_i64()?, [(1_i64 << 53) + 1]);
    assert_eq!(model.inner().flag.dtype(), DType::Bool);
    assert!(model.inner().flag.data_bool()?[0]);
    Ok(())
}

#[test]
fn replay_panics_restore_latest_buffers_rng_mode_and_grad_mode() -> Result<()> {
    for create_graph in [false, true] {
        let failure = Rc::new(Cell::new(Failure::None));
        let mut model = CheckpointModule::new(Stateful::new(failure.clone())?);
        let x = Tensor::parameter(vec![1.0; 8], vec![8])?;
        let output = model.forward(&x)?;
        no_grad(|| model.inner().forward(&x))?;
        model.eval();
        let current_rng = model.rng_states();
        let current_counter = model.inner().counter.data_i64()?;
        x.set_grad(vec![5.0; x.numel()])?;
        failure.set(Failure::Panic);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let scalar = output.sum()?;
            if create_graph {
                scalar
                    .gradients(std::slice::from_ref(&x), None, true)
                    .map(|_| ())
            } else {
                scalar.backward()
            }
        }));
        assert!(caught.is_err(), "the replay must exercise panic unwinding");
        assert_eq!(model.inner().counter.data_i64()?, current_counter);
        assert_eq!(model.rng_states(), current_rng);
        assert!(!model.is_training());
        assert!(!model.inner().dropout.is_training());
        assert_eq!(x.grad().unwrap(), vec![5.0; x.numel()]);
        assert!(is_grad_enabled());
    }
    Ok(())
}

fn mixed_model() -> Result<Sequential> {
    let mut model = Sequential::new().add(Dropout::new(0.5, 31)?).add(Tanh);
    let mut modes = model.named_mode_states();
    modes.iter_mut().find(|(name, _)| name == "0").unwrap().1 = false;
    model.load_mode_states(&modes)?;
    assert!(model.is_training());
    Ok(model)
}

#[test]
fn mixed_mode_replay_uses_original_children_and_restores_later_eval_modes() -> Result<()> {
    for create_graph in [false, true] {
        let mut reference = mixed_model()?;
        let mut model = CheckpointModule::new(mixed_model()?);
        let x = Tensor::parameter(vec![0.2, -0.4, 0.7], vec![3])?;
        let other_x = Tensor::parameter(x.data(), x.shape())?;
        let output = model.forward(&x)?;
        let expected = reference.forward(&other_x)?;
        close(&output.data(), &expected.data());
        assert_eq!(model.named_mode_states(), reference.named_mode_states());
        model.eval();
        reference.eval();
        let current_modes = model.named_mode_states();
        let current_rng = model.rng_states();
        if create_graph {
            let actual = output
                .sum()?
                .gradients(std::slice::from_ref(&x), None, true)?
                .remove(0);
            let expected = expected
                .sum()?
                .gradients(std::slice::from_ref(&other_x), None, true)?
                .remove(0);
            close(&actual.data(), &expected.data());
            close(
                &actual
                    .sum()?
                    .gradients(std::slice::from_ref(&x), None, false)?[0]
                    .data(),
                &expected
                    .sum()?
                    .gradients(std::slice::from_ref(&other_x), None, false)?[0]
                    .data(),
            );
        } else {
            output.sum()?.backward()?;
            expected.sum()?.backward()?;
            close(&x.grad().unwrap(), &other_x.grad().unwrap());
        }
        assert_eq!(model.named_mode_states(), current_modes);
        assert_eq!(model.rng_states(), current_rng);
    }
    Ok(())
}
