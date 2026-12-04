//! Matrix-free curvature of a scalar objective with multiple tensor arguments.
use super::{
    GradOptions, Linearization, UnusedInput, Vjp, derivatives, invalid, selected_vjp, validate_args,
};
use crate::{Result, Tensor, set_grad_enabled};

fn gradient_pullback<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Tensor, A)>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<(Tensor, Vec<Tensor>, Vjp, A)> {
    let (grad, mut pullback, (value, aux)) = selected_vjp(
        |args| {
            let (value, aux) = f(args)?;
            if value.ndim() != 0 || !value.dtype().is_floating() {
                return Err(invalid("curvature requires a floating scalar objective"));
            }
            let selected = options
                .argnums
                .iter()
                .map(|&i| args[i].clone())
                .collect::<Vec<_>>();
            let gs = derivatives(&value, &selected, &value.ones_like()?, true, options.unused)?;
            Ok((gs, (value, aux)))
        },
        inputs,
        &options.argnums,
    )?;
    // The first derivative may be constant and drop parts of the objective
    // graph. Check those storage versions too when reusing the operator.
    pullback
        .output_versions
        .0
        .push((value.clone(), value.version()));
    pullback
        .output_versions
        .0
        .extend(Tensor::saved_storage_versions(std::slice::from_ref(
            &value,
        ))?);
    if options.create_graph {
        Ok((value, grad, pullback, aux))
    } else {
        Ok((
            value.detach(),
            grad.iter().map(Tensor::detach).collect(),
            pullback,
            aux,
        ))
    }
}

fn check_vector(inputs: &[Tensor], vectors: &[Tensor], options: &GradOptions) -> Result<()> {
    validate_args(inputs, &options.argnums)?;
    if vectors.len() != options.argnums.len()
        || vectors
            .iter()
            .zip(&options.argnums)
            .any(|(v, &i)| v.shape() != inputs[i].shape() || v.dtype() != inputs[i].dtype())
    {
        return Err(invalid(
            "curvature vectors must match selected arguments in order, shape and dtype",
        ));
    }
    Ok(())
}

/// Evaluate a scalar objective once and retain the linearization of its gradient.
/// Returns (value, gradients in argnums order, map). The map's `apply` gives
/// H·v and `apply_transpose` gives Hᵀ·v, including all cross-argument blocks.
/// Building both directions requires differentiable backward rules.
pub fn linearize_gradient(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<(Tensor, Vec<Tensor>, Linearization)> {
    let (value, grad, map, ()) = linearize_gradient_with_aux(|x| Ok((f(x)?, ())), inputs, options)?;
    Ok((value, grad, map))
}

/// Return auxiliary forward diagnostics alongside the reusable curvature map.
/// `create_graph` controls the returned value and first gradients. Each map
/// application takes its own create_graph flag. UnusedInput::Error checks the
/// first derivative; valid zero curvature blocks (e.g. affine terms) stay zero.
pub fn linearize_gradient_with_aux<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Tensor, A)>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<(Tensor, Vec<Tensor>, Linearization, A)> {
    let (value, grad, pullback, aux) = gradient_pullback(f, inputs, options)?;
    let linear = Linearization::new(pullback, UnusedInput::Zero, false)?;
    Ok((value, grad, linear, aux))
}

/// Objective and Hessian-vector product. Vector blocks follow `options.argnums`.
pub fn hvp(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    vectors: &[Tensor],
    options: &GradOptions,
) -> Result<(Tensor, Vec<Tensor>)> {
    check_vector(inputs, vectors, options)?;
    let (value, _, map) = linearize_gradient(f, inputs, options)?;
    Ok((value, map.apply(vectors, options.create_graph)?))
}

/// Objective and vector-Hessian product (Hᵀ·v in column-vector notation).
/// Uses a single reverse pass through the gradient for one direction.
pub fn vhp(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    vectors: &[Tensor],
    options: &GradOptions,
) -> Result<(Tensor, Vec<Tensor>)> {
    check_vector(inputs, vectors, options)?;
    let (value, _, pullback, ()) = gradient_pullback(|x| Ok((f(x)?, ())), inputs, options)?;
    Ok((value, pullback.apply(vectors, options.create_graph)?))
}

/// Diagonal of the scalar objective's Hessian, shaped like each selected input.
/// Evaluates the objective once and requests only each same-argument diagonal
/// element. Runtime still scales with the number of selected input elements.
pub fn hessian_diagonal(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Tensor>> {
    let (_, _, pullback, ()) = gradient_pullback(|x| Ok((f(x)?, ())), inputs, options)?;
    set_grad_enabled(options.create_graph, || {
        let mut diagonal = Vec::with_capacity(pullback.inputs.len());
        for (g, x) in pullback.outputs.iter().zip(&pullback.inputs) {
            if !g.requires_grad() || x.numel() == 0 {
                diagonal.push(x.zeros_like()?);
                continue;
            }
            let mut elements = Vec::new();
            let mut values = Vec::new();
            let mut basis = vec![0.; x.numel()];
            for i in 0..x.numel() {
                basis[i] = 1.;
                let seed = Tensor::new_with_dtype(basis.clone(), x.shape(), x.dtype())?;
                basis[i] = 0.;
                let row = derivatives(
                    g,
                    std::slice::from_ref(x),
                    &seed,
                    options.create_graph,
                    UnusedInput::Zero,
                )?
                .remove(0);
                if options.create_graph {
                    elements.push(row.flatten()?.select(0, i as isize)?);
                } else {
                    values.push(row.value_f64(i)?);
                }
            }
            diagonal.push(if options.create_graph {
                Tensor::stack(&elements, 0)?.reshape(&x.shape())?
            } else {
                Tensor::new_with_dtype(values, x.shape(), x.dtype())?
            });
        }
        Ok(diagonal)
    })
}
