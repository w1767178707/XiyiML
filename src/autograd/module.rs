use crate::{Error, Result, Tensor, enable_grad, nn::Module};
use std::collections::{BTreeMap, HashSet};

/// Detached model outputs and first-order gradients. Input slots follow the
/// call order. Parameter keys are the original model's Tensor::id values.
/// Frozen, disconnected and discrete leaves have no gradient.
#[derive(Debug)]
pub struct ModelGradients {
    pub outputs: Vec<Tensor>,
    pub inputs: Vec<Option<Tensor>>,
    pub parameters: BTreeMap<usize, Option<Tensor>>,
}

/// Shared by host VJPs and portable CPU training. A failed call must not
/// consume a dropout stream or a batch of running statistics. Keep parameter
/// storage, gradients and private unregistered state out of this snapshot.
pub fn with_forward_state<T>(
    model: &dyn Module,
    seeds: Option<&[&Tensor]>,
    run: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(seeds) = seeds
        && (seeds.is_empty() || seeds.iter().any(|s| !s.dtype().is_floating()))
    {
        return Err(Error::Autograd(
            "provide one floating gradient per graph output".into(),
        ));
    }
    let mut seen = HashSet::new();
    let mut buffers = Vec::new();
    for (_, tensor) in model.named_buffers() {
        if seen.insert(tensor.id()) {
            let version = tensor.version();
            let saved = crate::no_grad(|| tensor.copy());
            buffers.push((tensor, version, saved));
        }
    }
    let rng = model.rng_states();
    let result = run();
    if result.is_err() {
        let mut restored = Ok(());
        for (tensor, version, saved) in buffers {
            // Even a same-value assignment invalidates previously saved graphs.
            if tensor.version() != version {
                restored = restored.and(tensor.detach().assign_tensor(&saved));
            }
        }
        if !rng.is_empty() && model.rng_states() != rng {
            model.load_rng_states(&rng)?;
        }
        restored?;
    }
    result
}

/// Compute a first-order VJP with one explicit floating seed per output.
/// Detached output ports accept a matching seed but contribute no derivatives.
pub fn seeded_gradients(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[&Tensor],
) -> Result<Vec<Option<Tensor>>> {
    if seeds.len() != outputs.len() || outputs.is_empty() {
        return Err(Error::Autograd(
            "provide one gradient per graph output".into(),
        ));
    }
    let mut roots = Vec::new();
    let mut weights = Vec::new();
    for (output, &seed) in outputs.iter().zip(seeds) {
        if !output.dtype().is_floating() || !seed.dtype().is_floating() {
            return Err(Error::Autograd(
                "outputs and seeds must be floating point".into(),
            ));
        }
        if output.shape_ref() != seed.shape_ref() {
            return Err(Error::InvalidShape(
                "gradient and output shapes must match".into(),
            ));
        }
        if output.requires_grad() {
            roots.push(output.clone());
            weights.push(Some(seed));
        }
    }
    if roots.is_empty() {
        return Ok(vec![None; inputs.len()]);
    }
    super::gradients_optional(&roots, inputs, &weights, false)
}

/// Differentiate one forward pass, treating each input port as an independent
/// variable. Does not change the caller's gradient flags or gradient buffers.
/// Errors restore registered buffers and RNG streams. A successful call
/// keeps the state changes of exactly one forward pass.
pub fn module_vjp(
    model: &dyn Module,
    inputs: &[&Tensor],
    seeds: &[&Tensor],
) -> Result<ModelGradients> {
    with_forward_state(model, Some(seeds), || {
        enable_grad(|| {
            let ports: Vec<_> = inputs.iter().map(|t| t.input_leaf()).collect();
            let mut targets: Vec<_> = ports
                .iter()
                .filter(|x| x.requires_grad())
                .cloned()
                .collect();
            let outputs = model.forward_multi(&ports.iter().collect::<Vec<_>>())?;
            let count = targets.len();
            let mut parameters = BTreeMap::new();
            for p in model.parameters() {
                if parameters.insert(p.id(), None).is_none() && p.requires_grad() {
                    targets.push(p);
                }
            }
            let mut gradients = seeded_gradients(&outputs, &targets, seeds)?.into_iter();
            let inputs = ports
                .iter()
                .map(|x| {
                    if x.requires_grad() {
                        gradients.next().flatten()
                    } else {
                        None
                    }
                })
                .collect();
            for (p, gradient) in targets[count..].iter().zip(gradients) {
                parameters.insert(p.id(), gradient);
            }
            Ok(ModelGradients {
                outputs: outputs.iter().map(Tensor::detach).collect(),
                inputs,
                parameters,
            })
        })
    })
}
