//! Joint model derivatives without allocating a dense Jacobian or Hessian.
use super::{ModelGradients, gradients_optional, with_forward_state};
use crate::{Error, Result, Tensor, enable_grad, nn::Module};
use std::collections::{BTreeMap, HashSet};

/// Directions in input order and unique parameter order. An empty slice
/// denotes zero for the entire group. Omit a single tangent with `None`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelDirection<'a> {
    pub inputs: &'a [Option<&'a Tensor>],
    pub parameters: &'a [Option<&'a Tensor>],
}

fn invalid(msg: &str) -> Error {
    Error::Autograd(msg.into())
}

enum Objective<'a> {
    Jvp,
    Linear(&'a [&'a Tensor]),
    Mse(&'a Tensor),
}

fn same(a: &Tensor, b: &Tensor) -> Result<()> {
    if !a.dtype().is_floating() || a.dtype() != b.dtype() || a.shape_ref() != b.shape_ref() {
        return Err(invalid(
            "expected a floating tangent or seed with matching shape and dtype",
        ));
    }
    Ok(())
}

fn derivatives(
    model: &dyn Module,
    x: &[&Tensor],
    d: &ModelDirection<'_>,
    objective: Objective<'_>,
) -> Result<ModelGradients> {
    let mut seen = HashSet::new();
    let params: Vec<_> = model
        .parameters()
        .into_iter()
        .filter(|p| seen.insert(p.id()))
        .collect();
    if (!d.inputs.is_empty() && d.inputs.len() != x.len())
        || (!d.parameters.is_empty() && d.parameters.len() != params.len())
    {
        return Err(invalid("model direction count mismatch"));
    }
    let inputs: Vec<_> = x.iter().map(|v| v.input_leaf()).collect();
    let mut leaves = vec![];
    let mut tangents = vec![];
    for (values, dirs) in [(&inputs, d.inputs), (&params, d.parameters)] {
        for (i, v) in values.iter().enumerate() {
            let tangent = dirs.get(i).copied().flatten();
            if let Some(t) = tangent {
                same(v, t)?;
                if !v.requires_grad() {
                    return Err(invalid("tangent for a frozen or discrete leaf"));
                }
            }
            if v.requires_grad() {
                leaves.push(v.clone());
                tangents.push(tangent);
            }
        }
    }
    with_forward_state(model, None, || {
        enable_grad(|| {
            let outputs = model.forward_multi(&inputs.iter().collect::<Vec<_>>())?;
            if outputs.is_empty() || outputs.iter().any(|t| !t.dtype().is_floating()) {
                return Err(invalid("expected floating model outputs"));
            }
            let zeros = |v: &Tensor| Tensor::full(v.shape_ref(), 0., v.dtype());
            let mut roots = vec![];
            let mut seeds = vec![];
            let mut probes = vec![];
            match objective {
                Objective::Mse(target) => {
                    let [y] = outputs.as_slice() else {
                        return Err(invalid("MSE requires one output"));
                    };
                    same(y, target)?;
                    if y.requires_grad() {
                        roots.push(y.sub(&target.detach())?.square()?.mean()?);
                    }
                }
                Objective::Linear(weights) => {
                    if weights.len() != outputs.len() {
                        return Err(invalid("provide one seed per output"));
                    }
                    for (y, w) in outputs.iter().zip(weights) {
                        same(y, w)?;
                        if y.requires_grad() {
                            roots.push(y.clone());
                            seeds.push(w.detach());
                        }
                    }
                }
                Objective::Jvp => {
                    for y in &outputs {
                        let p = zeros(y)?;
                        p.set_requires_grad(true)?;
                        if y.requires_grad() {
                            roots.push(y.clone());
                            seeds.push(p.clone());
                        }
                        probes.push(p);
                    }
                }
            }
            let first = if roots.is_empty() || leaves.is_empty() {
                vec![None; leaves.len()]
            } else {
                let refs = if seeds.is_empty() {
                    vec![None; roots.len()]
                } else {
                    seeds.iter().map(Some).collect()
                };
                gradients_optional(&roots, &leaves, &refs, true)?
            };
            // Differentiate the VJP against either its probes (Jv) or the
            // original leaves (Hv). Constant gradients contribute exact zeros.
            let mut live = vec![];
            let mut vectors = vec![];
            for (grad, tangent) in first.iter().zip(tangents) {
                if let (Some(g), Some(t)) = (grad, tangent)
                    && g.requires_grad()
                {
                    live.push(g.clone());
                    vectors.push(Some(t));
                }
            }
            let targets = if probes.is_empty() { &leaves } else { &probes };
            let products = if live.is_empty() {
                vec![None; targets.len()]
            } else {
                gradients_optional(&live, targets, &vectors, false)?
            };
            let mut result = ModelGradients {
                outputs: vec![],
                inputs: vec![],
                parameters: BTreeMap::new(),
            };
            if !probes.is_empty() {
                for (v, y) in products.into_iter().zip(&outputs) {
                    result.outputs.push(if let Some(v) = v {
                        v.detach()
                    } else {
                        zeros(y)?
                    });
                }
                return Ok(result);
            }
            let mut iter = first.into_iter().zip(products);
            let mut unpack = |v: &Tensor| -> Result<Option<Tensor>> {
                if !v.requires_grad() {
                    return Ok(None);
                }
                Ok(match iter.next().unwrap() {
                    (_, Some(t)) => Some(t.detach()),
                    (Some(_), None) => Some(zeros(v)?),
                    _ => None,
                })
            };
            result.outputs = outputs.iter().map(Tensor::detach).collect();
            result.inputs = inputs.iter().map(&mut unpack).collect::<Result<_>>()?;
            for p in &params {
                result.parameters.insert(p.id(), unpack(p)?);
            }
            Ok(result)
        })
    })
}

/// Evaluate one forward and return one Jacobian-vector product per output.
pub fn module_jvp(
    model: &dyn Module,
    inputs: &[&Tensor],
    direction: &ModelDirection<'_>,
) -> Result<Vec<Tensor>> {
    Ok(derivatives(model, inputs, direction, Objective::Jvp)?.outputs)
}
/// Joint HVP of the sum of output dot products with constant seeds.
pub fn module_hessian_vector_product(
    model: &dyn Module,
    inputs: &[&Tensor],
    direction: &ModelDirection<'_>,
    seeds: &[&Tensor],
) -> Result<ModelGradients> {
    derivatives(model, inputs, direction, Objective::Linear(seeds))
}
/// Joint HVP of the mean squared error, including the loss curvature.
pub fn module_mse_hessian_vector_product(
    model: &dyn Module,
    inputs: &[&Tensor],
    direction: &ModelDirection<'_>,
    target: &Tensor,
) -> Result<ModelGradients> {
    derivatives(model, inputs, direction, Objective::Mse(target))
}
