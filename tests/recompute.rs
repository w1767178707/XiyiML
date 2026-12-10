use std::{cell::Cell, rc::Rc};
use xiyiml::{
    DType, Error, Result, Tensor,
    autograd::{CheckpointModule, checkpoint},
    is_grad_enabled,
    nn::{BatchNorm1d, Dropout, Module, Sequential, Tanh},
    no_grad,
    random::{Rng, RngState},
    sparse::SparseEmbedding,
};

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "element {i}: {a} != {b}"
        );
    }
}

fn deep_function(input: &Tensor) -> Result<Tensor> {
    let mut value = input.clone();
    for _ in 0..12 {
        value = value.sin()?.add(input)?;
    }
    value.square()?.sum()
}

#[test]
fn pure_checkpoint_discards_intermediates_and_replays_once_per_backward() -> Result<()> {
    let x = Tensor::parameter(vec![0.2, -0.4], vec![2])?;
    let reference = Tensor::parameter(x.data(), x.shape())?;
    let expected = deep_function(&reference)?;
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let output = checkpoint(std::slice::from_ref(&x), move |inputs| {
        count.set(count.get() + 1);
        deep_function(&inputs[0])
    })?;
    assert_eq!(calls.get(), 1);
    assert_eq!(output.graph_node_count(), 2);
    assert!(expected.graph_node_count() > 25);
    close(&output.data(), &expected.data(), 0.0);
    expected.backward()?;
    output.backward()?;
    assert_eq!(calls.get(), 2);
    close(&x.grad().unwrap(), &reference.grad().unwrap(), 1e-12);
    output.backward()?;
    assert_eq!(calls.get(), 3);
    close(
        &x.grad().unwrap(),
        &reference
            .grad()
            .unwrap()
            .iter()
            .map(|v| 2.0 * v)
            .collect::<Vec<_>>(),
        1e-12,
    );
    Ok(())
}

#[test]
fn pure_checkpoint_supports_vector_vjp_and_third_order_derivatives() -> Result<()> {
    let x = Tensor::parameter(vec![0.5, -1.25], vec![2])?;
    let output = checkpoint(std::slice::from_ref(&x), |inputs| inputs[0].powf(4.0))?;
    let seed = Tensor::new(vec![2.0, -0.5], vec![2])?;
    let first = output
        .gradients(std::slice::from_ref(&x), Some(&seed), true)?
        .remove(0);
    close(&first.data(), &[1.0, 3.90625], 1e-12);
    let second = first
        .sum()?
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&second.data(), &[6.0, -9.375], 1e-12);
    let third = second
        .sum()?
        .gradients(std::slice::from_ref(&x), None, false)?
        .remove(0);
    close(&third.data(), &[24.0, 15.0], 1e-12);
    assert!(
        x.grad().is_none(),
        "functional VJPs must not accumulate leaf gradients"
    );
    Ok(())
}

#[test]
fn repeated_explicit_inputs_accumulate_exactly_once_per_argument() -> Result<()> {
    let x = Tensor::parameter(vec![2.0, -3.0], vec![2])?;
    let output = checkpoint(&[x.clone(), x.clone()], |inputs| {
        inputs[0].mul(&inputs[1])?.sum()
    })?;
    assert_eq!(output.item()?, 13.0);
    close(&output.hessian(&x)?.data(), &[2.0, 0.0, 0.0, 2.0], 1e-12);
    output.backward()?;
    close(&x.grad().unwrap(), &[4.0, -6.0], 1e-12);
    Ok(())
}

#[test]
fn optional_vjp_preserves_unused_inputs_and_constant_function_disconnects() -> Result<()> {
    let x = Tensor::parameter(vec![2.0, -3.0], vec![2])?;
    let unused = Tensor::parameter(vec![8.0], vec![])?;
    let output = checkpoint(&[x.clone(), unused.clone()], |inputs| {
        inputs[0].square()?.sum()
    })?;
    let gradients = output.gradients_optional(&[x.clone(), unused.clone()], None, true)?;
    close(&gradients[0].as_ref().unwrap().data(), &[4.0, -6.0], 1e-12);
    assert!(gradients[1].is_none());
    close(
        &gradients[0]
            .as_ref()
            .unwrap()
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        &[2.0, 2.0],
        1e-12,
    );
    assert!(x.grad().is_none());
    assert!(unused.grad().is_none());
    output.backward()?;
    close(&x.grad().unwrap(), &[4.0, -6.0], 1e-12);
    assert!(unused.grad().is_none());
    x.zero_grad();
    let constant = checkpoint(std::slice::from_ref(&x), |_| Tensor::new(vec![7.0], vec![]))?;
    assert!(constant.gradients_optional(std::slice::from_ref(&x), None, false)?[0].is_none());
    constant.backward()?;
    assert!(x.grad().is_none());
    Ok(())
}

#[derive(Debug)]
struct MultiplyWeight {
    weight: Tensor,
    unused: Tensor,
    calls: Rc<Cell<usize>>,
}
impl MultiplyWeight {
    fn new() -> Result<Self> {
        Ok(Self {
            weight: Tensor::parameter(vec![2.0], vec![])?,
            unused: Tensor::parameter(vec![7.0], vec![])?,
            calls: Rc::new(Cell::new(0)),
        })
    }
}
impl Module for MultiplyWeight {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.calls.set(self.calls.get() + 1);
        input.mul(&self.weight)
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.unused.clone()]
    }
}

#[test]
fn module_checkpoint_handles_shared_input_parameter_ancestors_and_unused_parameters() -> Result<()>
{
    let module = MultiplyWeight::new()?;
    let weight = module.weight.clone();
    let unused = module.unused.clone();
    let calls = module.calls.clone();
    let model = CheckpointModule::new(module);
    assert_eq!(model.parameters()[0].id(), weight.id());
    let input = weight.square()?;
    let output = model.forward(&input)?;
    assert_eq!(calls.get(), 1);
    assert_eq!(output.graph_node_count(), 4);
    assert_eq!(output.item()?, 8.0);
    let first = output
        .gradients(std::slice::from_ref(&weight), None, true)?
        .remove(0);
    assert_eq!(calls.get(), 2);
    close(&first.data(), &[12.0], 1e-12);
    let second = first
        .gradients(std::slice::from_ref(&weight), None, true)?
        .remove(0);
    close(&second.data(), &[12.0], 1e-12);
    let third = second
        .gradients(std::slice::from_ref(&weight), None, false)?
        .remove(0);
    close(&third.data(), &[6.0], 1e-12);
    assert!(weight.grad().is_none());
    assert!(unused.grad().is_none());
    output.backward()?;
    assert_eq!(calls.get(), 3);
    close(&weight.grad().unwrap(), &[12.0], 1e-12);
    assert!(
        unused.grad().is_none(),
        "unused parameters must retain undefined gradients"
    );
    Ok(())
}

#[test]
fn checkpoint_respects_f32_and_no_grad_for_pure_functions_and_modules() -> Result<()> {
    let x = Tensor::new_with_dtype(vec![0.25, -0.75], vec![2], DType::F32)?;
    x.set_requires_grad(true)?;
    let output = checkpoint(std::slice::from_ref(&x), |inputs| inputs[0].square())?;
    assert_eq!(output.dtype(), DType::F32);
    output.sum()?.backward()?;
    close(&x.grad().unwrap(), &[0.5, -1.5], 1e-6);
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let detached = no_grad(|| {
        checkpoint(std::slice::from_ref(&x), move |inputs| {
            count.set(count.get() + 1);
            assert!(!is_grad_enabled());
            inputs[0].square()
        })
    })?;
    assert_eq!(calls.get(), 1);
    assert!(!detached.requires_grad());
    assert_eq!(detached.graph_node_count(), 1);
    let model = CheckpointModule::new(MultiplyWeight::new()?);
    model.to_dtype(DType::F32)?;
    let output = no_grad(|| model.forward(&x))?;
    assert_eq!(output.dtype(), DType::F32);
    assert!(!output.requires_grad());
    assert_eq!(model.inner().calls.get(), 1);
    assert!(is_grad_enabled());
    Ok(())
}

fn stochastic_model() -> Result<Sequential> {
    Ok(Sequential::new()
        .add(Dropout::new(0.25, 83)?)
        .add(BatchNorm1d::new(2, 1e-5, 0.2)?)
        .add(Tanh))
}

fn buffers(model: &impl Module) -> Vec<(String, DType, Vec<f64>)> {
    model
        .named_buffers()
        .into_iter()
        .map(|(name, value)| (name, value.dtype(), value.data()))
        .collect()
}

fn state_input() -> Result<Tensor> {
    Tensor::parameter((0..16).map(|i| 0.2 + i as f64 * 0.17).collect(), vec![8, 2])
}

#[test]
fn module_replay_restores_latest_rng_batchnorm_buffers_and_mode() -> Result<()> {
    let mut reference = stochastic_model()?;
    let mut model = CheckpointModule::new(stochastic_model()?);
    let x = state_input()?;
    let other_x = Tensor::parameter(x.data(), x.shape())?;
    let output = model.forward(&x)?;
    let expected = reference.forward(&other_x)?;
    close(&output.data(), &expected.data(), 0.0);
    assert_eq!(buffers(&model), buffers(&reference));
    assert_eq!(model.rng_states(), reference.rng_states());
    // Advance persistent state after the saved forward, then change the mode.
    let later = Tensor::new((0..16).map(|i| i as f64 * -0.3).collect(), vec![8, 2])?;
    no_grad(|| model.inner().forward(&later))?;
    no_grad(|| reference.forward(&later))?;
    model.eval();
    reference.eval();
    // Preserve a deliberate mixed mode: the parent and BatchNorm evaluate,
    // while the Dropout child continues to train.
    let mut current_modes = model.named_mode_states();
    current_modes
        .iter_mut()
        .find(|(name, _)| name == "0")
        .unwrap()
        .1 = true;
    model.load_mode_states(&current_modes)?;
    reference.load_mode_states(&current_modes)?;
    let current_buffers = buffers(&model);
    let current_rng = model.rng_states();
    output.sum()?.backward()?;
    expected.sum()?.backward()?;
    assert!(!model.is_training());
    assert_eq!(model.named_mode_states(), current_modes);
    assert_eq!(buffers(&model), current_buffers);
    assert_eq!(model.rng_states(), current_rng);
    assert_eq!(buffers(&model), buffers(&reference));
    assert_eq!(model.rng_states(), reference.rng_states());
    close(&x.grad().unwrap(), &other_x.grad().unwrap(), 1e-11);
    for (actual, expected) in model.parameters().iter().zip(reference.parameters()) {
        close(&actual.grad().unwrap(), &expected.grad().unwrap(), 1e-11);
    }
    close(
        &no_grad(|| model.forward(&later))?.data(),
        &no_grad(|| reference.forward(&later))?.data(),
        0.0,
    );
    Ok(())
}

#[derive(Debug)]
struct FallibleModel {
    inner: Sequential,
    fail: Rc<Cell<bool>>,
}
impl Module for FallibleModel {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let output = self.inner.forward(input)?;
        if self.fail.get() {
            Err(Error::Autograd("intentional replay failure".into()))
        } else {
            Ok(output)
        }
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.inner.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.inner.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner.named_buffers()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.inner.rng_states()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.inner.validate_rng_states(states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.inner.load_rng_states(states)
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.inner.named_mode_states()
    }
    fn validate_mode_states(&self, states: &[(String, bool)]) -> Result<()> {
        self.inner.validate_mode_states(states)
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.inner.load_mode_states(states)
    }
    fn train(&mut self) {
        self.inner.train();
    }
    fn eval(&mut self) {
        self.inner.eval();
    }
    fn is_training(&self) -> bool {
        self.inner.is_training()
    }
}

#[test]
fn failed_module_replay_restores_state_and_does_not_partially_commit_gradients() -> Result<()> {
    let fail = Rc::new(Cell::new(false));
    let mut model = CheckpointModule::new(FallibleModel {
        inner: stochastic_model()?,
        fail: fail.clone(),
    });
    let x = state_input()?;
    let output = model.forward(&x)?;
    no_grad(|| model.inner().forward(&x))?;
    model.eval();
    let current_buffers = buffers(&model);
    let current_rng = model.rng_states();
    x.set_grad(vec![4.0; x.numel()])?;
    fail.set(true);
    let error = output.sum()?.backward().unwrap_err();
    assert!(error.to_string().contains("intentional replay failure"));
    assert!(!model.is_training());
    assert_eq!(buffers(&model), current_buffers);
    assert_eq!(model.rng_states(), current_rng);
    assert_eq!(x.grad().unwrap(), vec![4.0; x.numel()]);
    assert!(model.parameters().iter().all(|p| p.grad().is_none()));
    assert!(is_grad_enabled());
    // A failed first forward also restores any RNG and buffer updates it made.
    model.train();
    assert!(model.forward(&x).is_err());
    assert!(model.is_training());
    assert_eq!(buffers(&model), current_buffers);
    assert_eq!(model.rng_states(), current_rng);
    Ok(())
}

#[test]
fn checkpoint_rejects_input_mutation_and_changed_replay_values_without_partial_gradients()
-> Result<()> {
    let x = Tensor::parameter(vec![2.0], vec![])?;
    assert!(
        checkpoint(std::slice::from_ref(&x), |inputs| {
            inputs[0].assign(&[3.0])?;
            inputs[0].square()
        })
        .is_err()
    );
    let scale = Rc::new(Cell::new(1.0));
    let replay_scale = scale.clone();
    let output = checkpoint(std::slice::from_ref(&x), move |inputs| {
        inputs[0].scale(replay_scale.get())
    })?;
    x.set_grad(vec![7.0])?;
    scale.set(2.0);
    assert!(
        output
            .backward()
            .unwrap_err()
            .to_string()
            .contains("replay changed output values")
    );
    assert_eq!(x.grad().unwrap(), vec![7.0]);
    let output = checkpoint(std::slice::from_ref(&x), |inputs| inputs[0].square())?;
    x.assign(&[4.0])?;
    assert!(output.backward().is_err());
    assert_eq!(x.grad().unwrap(), vec![7.0]);
    assert!(is_grad_enabled());
    Ok(())
}

#[test]
fn checkpointed_sparse_embedding_keeps_untouched_rows_undefined() -> Result<()> {
    let embedding = SparseEmbedding::new(8, 2, &mut Rng::new(71))?.padding_idx(0)?;
    let model = CheckpointModule::new(embedding.clone());
    let indices = Tensor::from_i64(vec![1, 3, 1, 0], vec![4])?;
    let output = model.forward(&indices)?;
    assert!(embedding.sparse_grad()?.is_none());
    let selected = embedding.row(1)?;
    let untouched = embedding.row(7)?;
    let functional = output
        .sum()?
        .gradients_with_zeros(&[selected, untouched], None, false)?;
    assert_eq!(functional[0].data(), vec![2.0; 2]);
    assert_eq!(functional[1].data(), vec![0.0; 2]);
    assert!(embedding.sparse_grad()?.is_none());
    output.sum()?.backward()?;
    let gradient = embedding.sparse_grad()?.unwrap();
    assert_eq!(gradient.rows(), &[1, 3]);
    assert_eq!(gradient.values().data(), vec![2.0, 2.0, 1.0, 1.0]);
    for row in [0, 2, 4, 5, 6, 7] {
        assert!(
            embedding.row(row)?.grad().is_none(),
            "row {row} was not looked up for gradients"
        );
    }
    embedding.zero_grad();
    assert!(embedding.sparse_grad()?.is_none());
    Ok(())
}

#[test]
fn replay_mutation_is_rejected_even_when_output_values_still_match() -> Result<()> {
    for create_graph in [false, true] {
        let x = Tensor::parameter(vec![2.0], vec![])?;
        let output = checkpoint(std::slice::from_ref(&x), |inputs| {
            if is_grad_enabled() {
                // Detaching also permits the graph replay's non-leaf proxy to be
                // written through its shared storage; the version must catch it.
                inputs[0].detach().assign(&[4.0])?;
                inputs[0].scale(0.5)
            } else {
                Ok(inputs[0].clone())
            }
        })?;
        assert_eq!(output.item()?, 2.0);
        x.set_grad(vec![9.0])?;
        let calls = Rc::new(Cell::new(0));
        let count = calls.clone();
        let _hook = x.register_post_accumulate_grad_hook(move || count.set(count.get() + 1))?;
        let error = if create_graph {
            output
                .gradients_optional(std::slice::from_ref(&x), None, true)
                .unwrap_err()
        } else {
            output.backward().unwrap_err()
        };
        assert!(error.to_string().contains("modified"), "{error}");
        assert_eq!(x.data(), vec![2.0]);
        assert_eq!(x.grad().unwrap(), vec![9.0]);
        assert_eq!(calls.get(), 0);
        assert!(is_grad_enabled());
    }
    Ok(())
}

#[test]
fn nested_checkpoints_support_second_derivatives_and_reject_changed_parameters() -> Result<()> {
    let x = Tensor::parameter(vec![0.5, -1.25], vec![2])?;
    let output = checkpoint(std::slice::from_ref(&x), |inputs| {
        checkpoint(inputs, |inner| inner[0].square())?
            .powf(3.0)?
            .sum()
    })?;
    let expected = x.data();
    close(
        &output.gradients(std::slice::from_ref(&x), None, true)?[0].data(),
        &expected.iter().map(|v| 6.0 * v.powi(5)).collect::<Vec<_>>(),
        1e-12,
    );
    close(
        &output.hessian(&x)?.data(),
        &[
            30.0 * expected[0].powi(4),
            0.0,
            0.0,
            30.0 * expected[1].powi(4),
        ],
        1e-12,
    );
    let inner = MultiplyWeight::new()?;
    let weight = inner.weight.clone();
    let unused = inner.unused.clone();
    let model = CheckpointModule::new(CheckpointModule::new(inner));
    let output = model.forward(&weight.square()?)?;
    close(&output.hessian(&weight)?.data(), &[12.0], 1e-12);
    weight.set_grad(vec![5.0])?;
    let calls = Rc::new(Cell::new(0));
    let count = calls.clone();
    let _hook = weight.register_post_accumulate_grad_hook(move || count.set(count.get() + 1))?;
    weight.assign(&[3.0])?;
    assert!(output.backward().is_err());
    assert!(
        output
            .gradients_optional(std::slice::from_ref(&weight), None, true)
            .is_err()
    );
    assert_eq!(weight.grad().unwrap(), vec![5.0]);
    assert!(unused.grad().is_none());
    assert_eq!(calls.get(), 0);
    Ok(())
}

#[test]
fn malformed_optional_vjps_never_commit_gradients_or_call_hooks() -> Result<()> {
    for bad_count in [false, true] {
        let x = Tensor::parameter(vec![1.0, 2.0], vec![2])?;
        let y = Tensor::parameter(vec![3.0], vec![])?;
        x.set_grad(vec![5.0, 6.0])?;
        y.set_grad(vec![7.0])?;
        let calls = Rc::new(Cell::new(0));
        let mut hooks = Vec::new();
        for parameter in [&x, &y] {
            let count = calls.clone();
            hooks.push(
                parameter.register_post_accumulate_grad_hook(move || count.set(count.get() + 1))?,
            );
        }
        let bad = Tensor::operation_with_optional_vjp(
            vec![0.0],
            vec![],
            DType::F64,
            vec![x.clone(), y.clone()],
            move |_| {
                if bad_count {
                    Ok(vec![Some(vec![1.0; 2])])
                } else {
                    Ok(vec![Some(vec![1.0; 2]), Some(vec![1.0; 2])])
                }
            },
            move |_| {
                if bad_count {
                    Ok(vec![Some(Tensor::ones(&[2])?)])
                } else {
                    // Equal element counts still require the correct scalar shape.
                    Ok(vec![Some(Tensor::ones(&[2])?), Some(Tensor::ones(&[1])?)])
                }
            },
        )?;
        let output = bad.add(&x.square()?.sum()?)?;
        output.retain_grad();
        assert!(output.backward().is_err());
        for create_graph in [false, true] {
            assert!(
                output
                    .gradients_optional(&[x.clone(), y.clone()], None, create_graph)
                    .is_err()
            );
            assert_eq!(x.grad().unwrap(), vec![5.0, 6.0]);
            assert_eq!(y.grad().unwrap(), vec![7.0]);
            assert!(output.grad().is_none());
            assert_eq!(calls.get(), 0);
        }
        assert_eq!(hooks.len(), 2);
    }
    Ok(())
}

#[derive(Debug)]
struct BufferProduct {
    scale: Tensor,
}
impl Module for BufferProduct {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.mul(&self.scale)?.square()?.sum()
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("scale".into(), self.scale.clone())]
    }
}

#[test]
fn unchanged_direct_buffers_remain_valid_for_higher_order_replay_graphs() -> Result<()> {
    let scale = Tensor::new(vec![3.0], vec![])?;
    let original_version = scale.version();
    let model = CheckpointModule::new(BufferProduct {
        scale: scale.clone(),
    });
    let x = Tensor::parameter(vec![2.0, -1.0], vec![2])?;
    let output = model.forward(&x)?;
    let first = output
        .gradients(std::slice::from_ref(&x), None, true)?
        .remove(0);
    close(&first.data(), &[36.0, -18.0], 1e-12);
    close(
        &first
            .sum()?
            .gradients(std::slice::from_ref(&x), None, false)?[0]
            .data(),
        &[18.0, 18.0],
        1e-12,
    );
    close(&output.hessian(&x)?.data(), &[18.0, 0.0, 0.0, 18.0], 1e-12);
    output.backward()?;
    close(&x.grad().unwrap(), &[36.0, -18.0], 1e-12);
    assert_eq!(scale.version(), original_version);
    assert!(scale.grad().is_none());
    Ok(())
}
