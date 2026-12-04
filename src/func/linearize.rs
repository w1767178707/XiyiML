//! Reuse one primal evaluation and its differentiable pullback for many directions.
use super::{
    GradOptions, UnusedInput, Versions, Vjp, checked_shape, derivatives, invalid, selected_vjp,
    vjp, vjp_with_aux,
};
use crate::{Result, Tensor, set_grad_enabled};

/// A linear map evaluated at fixed primals. Each application computes J·v
/// without re-running the user's function or constructing a dense Jacobian.
/// Retains both derivative graphs; inputs and returned primal outputs must
/// keep their original version until the last application. Mutating a weight
/// saved by the primal graph invalidates both directions of the map. Pass
/// external mutable data explicitly when it is read outside tensor operations.
#[derive(Debug)]
pub struct Linearization {
    primal: Vjp,
    transposed: Vjp,
    saved_versions: Versions,
}

impl Linearization {
    pub(super) fn new(primal: Vjp, unused: UnusedInput, skip_empty_outputs: bool) -> Result<Self> {
        let saved_versions = Versions(Tensor::saved_storage_versions(&primal.outputs)?);
        let zeros = primal
            .outputs
            .iter()
            .map(Tensor::zeros_like)
            .collect::<Result<Vec<_>>>()?;
        // y'(x)^T·s is linear in s. Its pullback maps input directions back
        // to output directions, even when the original function is nonlinear.
        let (_, transposed) = vjp(
            |s| primal.apply_with_unused(s, true, unused, skip_empty_outputs),
            &zeros,
        )?;
        Ok(Self {
            primal,
            transposed,
            saved_versions,
        })
    }

    pub fn apply(&self, tangents: &[Tensor], create_graph: bool) -> Result<Vec<Tensor>> {
        self.primal.check_versions()?;
        self.saved_versions.check()?;
        self.transposed.apply(tangents, create_graph)
    }

    /// Apply the transpose Jᵀ to output directions at the same primal point.
    pub fn apply_transpose(
        &self,
        cotangents: &[Tensor],
        create_graph: bool,
    ) -> Result<Vec<Tensor>> {
        self.saved_versions.check()?;
        self.primal.apply(cotangents, create_graph)
    }

    /// Compute JᵀJ·v, the Gauss–Newton product for half the sum of squared
    /// residuals. Supply the residuals as the function's primary outputs.
    pub fn normal_product(&self, tangents: &[Tensor], create_graph: bool) -> Result<Vec<Tensor>> {
        let projected = self.apply(tangents, create_graph)?;
        self.apply_transpose(&projected, create_graph)
    }
}

/// Linearize a pure, floating, multi-input and multi-output function once.
/// Requires differentiable VJP rules for the part of the graph being linearized.
pub fn linearize(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, Linearization)> {
    let (outputs, linear, ()) = linearize_with_aux(|x| Ok((f(x)?, ())), inputs)?;
    Ok((outputs, linear))
}

/// Linearize only the specified input positions, in the supplied order.
/// Other inputs may be fixed discrete metadata.
pub fn linearize_argnums(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    argnums: &[usize],
) -> Result<(Vec<Tensor>, Linearization)> {
    let (outputs, pullback, ()) = selected_vjp(|args| Ok((f(args)?, ())), inputs, argnums)?;
    Ok((
        outputs,
        Linearization::new(pullback, UnusedInput::Zero, false)?,
    ))
}

/// Like [`linearize`], returning forward diagnostics outside the linear map.
pub fn linearize_with_aux<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, Linearization, A)> {
    let (outputs, pullback, aux) = vjp_with_aux(f, inputs)?;
    Ok((
        outputs,
        Linearization::new(pullback, UnusedInput::Zero, false)?,
        aux,
    ))
}

/// Return the primal values, their directional derivatives, and auxiliary data.
pub fn jvp_with_aux<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    tangents: &[Tensor],
    create_graph: bool,
) -> Result<(Vec<Tensor>, Vec<Tensor>, A)> {
    if inputs.len() != tangents.len()
        || inputs
            .iter()
            .zip(tangents)
            .any(|(x, v)| x.shape() != v.shape() || x.dtype() != v.dtype())
    {
        return Err(invalid(
            "JVP tangents must match input arity, shape and dtype",
        ));
    }
    let (outputs, linear, aux) = linearize_with_aux(f, inputs)?;
    Ok((outputs, linear.apply(tangents, create_graph)?, aux))
}

/// Dense Jacobian blocks computed one input direction at a time. Block axes
/// are output axes followed by input axes. Blocks use the output dtype.
pub fn jacfwd(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Tensor>> {
    Ok(jacfwd_many(|args| Ok(vec![f(args)?]), inputs, options)?.remove(0))
}

/// Multi-output directional Jacobian, indexed by output then selected argument.
/// Scans input basis vectors using a single linearization. Inputs outside
/// `argnums` may include integer or boolean metadata.
pub fn jacfwd_many(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Vec<Tensor>>> {
    Ok(jacfwd_with_aux(|args| Ok((f(args)?, ())), inputs, options)?.0)
}

/// Multi-output [`jacfwd_many`] with auxiliary data from the single forward call.
pub fn jacfwd_with_aux<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<(Vec<Vec<Tensor>>, A)> {
    let (outputs, pullback, aux) = selected_vjp(f, inputs, &options.argnums)?;
    let linear = Linearization::new(pullback, options.unused, true)?;
    let mut result = vec![Vec::with_capacity(options.argnums.len()); outputs.len()];
    set_grad_enabled(options.create_graph, || {
        for (slot, &index) in options.argnums.iter().enumerate() {
            let input = &inputs[index];
            let shapes = outputs
                .iter()
                .map(|out| {
                    let mut shape = out.shape();
                    shape.extend(input.shape());
                    checked_shape(&shape)?;
                    Ok(shape)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut columns = vec![Vec::new(); outputs.len()];
            for column in 0..input.numel() {
                let mut basis = vec![0.; input.numel()];
                basis[column] = 1.;
                let seed = Tensor::new_with_dtype(basis, input.shape(), input.dtype())?;
                let values = derivatives(
                    &linear.transposed.outputs[slot],
                    &linear.transposed.inputs,
                    &seed,
                    options.create_graph,
                    UnusedInput::Zero,
                )?;
                for (cols, v) in columns.iter_mut().zip(values) {
                    cols.push(v);
                }
            }
            for (((blocks, cols), out), shape) in
                result.iter_mut().zip(columns).zip(&outputs).zip(shapes)
            {
                blocks.push(if cols.is_empty() {
                    Tensor::full(&shape, 0., out.dtype())?
                } else {
                    Tensor::stack(&cols, out.ndim())?.reshape(&shape)?
                });
            }
        }
        Ok((result, aux))
    })
}
