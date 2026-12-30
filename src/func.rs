//! Composable function transforms over explicit tensor arguments.
//!
//! Functions must be pure: pass parameters, buffers and random noise explicitly.
//! No transform mutates a module or temporarily replaces its parameter storage.
//! `vmap` is a sequential reference map, not a fused batching-rule engine. JVPs
//! use reverse-over-reverse AD, not a dedicated forward-mode dual-number engine.
use crate::{Error, Result, Tensor, enable_grad, set_grad_enabled};
use std::collections::HashSet;

mod curvature;
mod linearize;
mod module_state;
pub use curvature::{hessian_diagonal, hvp, linearize_gradient, linearize_gradient_with_aux, vhp};
pub use linearize::{
    Linearization, jacfwd, jacfwd_many, jacfwd_with_aux, jvp_with_aux, linearize,
    linearize_argnums, linearize_with_aux,
};
pub use module_state::{
    FunctionalCallOutput, FunctionalState, StackedModuleState, functional_call,
    functional_call_with_buffers, functional_call_with_rng, seeded_rng_states, stack_module_state,
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Treatment of a differentiated argument which the output does not use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnusedInput {
    Zero,
    Error,
}

/// `argnums` are unique positions in the explicit argument list. `create_graph`
/// controls whether the returned derivative itself supports differentiation.
#[derive(Clone, Debug)]
pub struct GradOptions {
    pub argnums: Vec<usize>,
    pub create_graph: bool,
    pub unused: UnusedInput,
}

pub type ValueAndAux = (Tensor, Vec<Tensor>);
pub type ValueAuxAndGrad = (ValueAndAux, Vec<Tensor>);
impl Default for GradOptions {
    fn default() -> Self {
        Self {
            argnums: vec![0],
            create_graph: false,
            unused: UnusedInput::Zero,
        }
    }
}

#[derive(Clone, Debug)]
struct Versions(Vec<(Tensor, u64)>);
impl Versions {
    fn new(tensors: &[Tensor]) -> Self {
        Self(tensors.iter().map(|t| (t.clone(), t.version())).collect())
    }
    fn check(&self) -> Result<()> {
        if self.0.iter().any(|(t, v)| t.version() != *v) {
            return Err(Error::Autograd(
                "function transform inputs or outputs were mutated; use a pure function".into(),
            ));
        }
        Ok(())
    }
}

fn validate_args(inputs: &[Tensor], argnums: &[usize]) -> Result<()> {
    if argnums.is_empty()
        || argnums.iter().any(|&i| i >= inputs.len())
        || argnums.iter().copied().collect::<HashSet<_>>().len() != argnums.len()
    {
        return Err(invalid("argnums must be nonempty, unique and in range"));
    }
    if argnums.iter().any(|&i| !inputs[i].dtype().is_floating()) {
        return Err(invalid("differentiated arguments must have floating dtype"));
    }
    Ok(())
}

/// Distinct differentiable copies make aliased argument *positions* independent
/// for the partial derivative, while identity copy rules preserve outer graphs.
fn prepare(inputs: &[Tensor], argnums: &[usize]) -> Result<Vec<Tensor>> {
    validate_args(inputs, argnums)?;
    let args: Vec<_> = inputs.iter().map(Tensor::copy).collect();
    for &i in argnums {
        if !args[i].requires_grad() {
            args[i].set_requires_grad(true)?;
        }
    }
    Ok(args)
}

fn derivatives(
    output: &Tensor,
    inputs: &[Tensor],
    seed: &Tensor,
    create_graph: bool,
    unused: UnusedInput,
) -> Result<Vec<Tensor>> {
    let values = if output.requires_grad() {
        output.local_gradients(inputs, seed, create_graph)?
    } else {
        vec![None; inputs.len()]
    };
    values
        .into_iter()
        .zip(inputs)
        .map(|(g, input)| {
            let g = match (g, unused) {
                (Some(g), _) => g.to_dtype(input.dtype())?,
                (None, UnusedInput::Zero) => input.zeros_like()?,
                (None, UnusedInput::Error) => {
                    return Err(Error::Autograd(
                        "requested function argument is unused".into(),
                    ));
                }
            };
            Ok(if create_graph { g } else { g.detach() })
        })
        .collect()
}

/// Evaluate a scalar-valued function and its derivatives at selected arguments.
/// Frozen arguments are differentiated using private copies; caller leaf flags,
/// values, versions, `.grad` slots and post-accumulation hooks stay untouched.
/// Outer `no_grad` is overridden during the transform, then restored.
pub fn value_and_grad(
    f: impl Fn(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<(Tensor, Vec<Tensor>)> {
    let ((value, _), gradients) =
        value_and_grad_with_aux(|args| Ok((f(args)?, Vec::new())), inputs, options)?;
    Ok((value, gradients))
}

/// As `value_and_grad`, with tensor auxiliary outputs which do not contribute
/// to the derivative. Their normal forward graphs are retained.
pub fn value_and_grad_with_aux(
    f: impl Fn(&[Tensor]) -> Result<(Tensor, Vec<Tensor>)>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<ValueAuxAndGrad> {
    enable_grad(|| {
        let original = Versions::new(inputs);
        let args = prepare(inputs, &options.argnums)?;
        let copies = Versions::new(&args);
        let (value, aux) = f(&args)?;
        original.check()?;
        copies.check()?;
        if value.ndim() != 0 || !value.dtype().is_floating() {
            return Err(invalid(
                "grad requires a floating scalar (rank-zero) output",
            ));
        }
        let requested = options
            .argnums
            .iter()
            .map(|&i| args[i].clone())
            .collect::<Vec<_>>();
        let seed = value.ones_like()?;
        let gradients = set_grad_enabled(options.create_graph, || {
            derivatives(
                &value,
                &requested,
                &seed,
                options.create_graph,
                options.unused,
            )
        })?;
        Ok(((value, aux), gradients))
    })
}

pub fn grad(
    f: impl Fn(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Tensor>> {
    Ok(value_and_grad(f, inputs, options)?.1)
}

/// Reusable vector-Jacobian pullback. Changing any original argument or returned
/// primal output invalidates it; all `.apply` calls leave leaf gradients intact.
#[derive(Debug)]
pub struct Vjp {
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    original_versions: Versions,
    input_versions: Versions,
    output_versions: Versions,
}
impl Vjp {
    fn check_versions(&self) -> Result<()> {
        self.original_versions.check()?;
        self.input_versions.check()?;
        self.output_versions.check()
    }

    pub fn apply(&self, cotangents: &[Tensor], create_graph: bool) -> Result<Vec<Tensor>> {
        self.apply_with_unused(cotangents, create_graph, UnusedInput::Zero, false)
    }

    fn apply_with_unused(
        &self,
        cotangents: &[Tensor],
        create_graph: bool,
        unused: UnusedInput,
        skip_empty_outputs: bool,
    ) -> Result<Vec<Tensor>> {
        self.check_versions()?;
        if cotangents.len() != self.outputs.len()
            || cotangents
                .iter()
                .zip(&self.outputs)
                .any(|(c, y)| c.shape() != y.shape() || c.dtype() != y.dtype())
        {
            return Err(invalid(
                "VJP cotangent arity, shape and dtype must match outputs",
            ));
        }
        set_grad_enabled(create_graph, || {
            let mut pairs = self
                .outputs
                .iter()
                .zip(cotangents)
                .filter(|(y, _)| !skip_empty_outputs || y.numel() != 0);
            let Some((first, seed)) = pairs.next() else {
                return self.inputs.iter().map(Tensor::zeros_like).collect();
            };
            let mut result = derivatives(first, &self.inputs, seed, create_graph, unused)?;
            for (output, seed) in pairs {
                let gs = derivatives(output, &self.inputs, seed, create_graph, unused)?;
                for (old, contribution) in result.iter_mut().zip(gs) {
                    *old = old.add(&contribution)?;
                }
            }
            Ok(result)
        })
    }
}

/// Run a floating multi-output function once and retain a reusable pullback.
/// All explicit inputs are floating; close over nondifferentiable metadata.
pub fn vjp(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, Vjp)> {
    let (values, pullback, ()) = vjp_with_aux(|x| Ok((f(x)?, ())), inputs)?;
    Ok((values, pullback))
}

/// Evaluate once and return auxiliary data alongside the reusable pullback.
/// Only the explicitly returned primary outputs receive cotangents.
pub fn vjp_with_aux<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
) -> Result<(Vec<Tensor>, Vjp, A)> {
    selected_vjp(f, inputs, &(0..inputs.len()).collect::<Vec<_>>())
}

fn selected_vjp<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    argnums: &[usize],
) -> Result<(Vec<Tensor>, Vjp, A)> {
    enable_grad(|| {
        let original_versions = Versions::new(inputs);
        let args = prepare(inputs, argnums)?;
        let input_versions = Versions::new(&args);
        let (outputs, aux) = f(&args)?;
        original_versions.check()?;
        input_versions.check()?;
        if outputs.is_empty() || outputs.iter().any(|t| !t.dtype().is_floating()) {
            return Err(invalid("VJP needs at least one floating output"));
        }
        let output_versions = Versions::new(&outputs);
        let context = Vjp {
            inputs: argnums.iter().map(|&i| args[i].clone()).collect(),
            outputs: outputs.clone(),
            original_versions,
            input_versions,
            output_versions,
        };
        Ok((outputs, context, aux))
    })
}

fn checked_shape(shape: &[usize]) -> Result<()> {
    if shape.len() > 32 {
        return Err(invalid("derivative output rank exceeds 32"));
    }
    shape.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| invalid("derivative output size overflows"))
    })?;
    Ok(())
}

/// Dense reverse-mode Jacobian blocks in `output_shape + argument_shape` order.
pub fn jacrev(
    f: impl Fn(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Tensor>> {
    Ok(jacrev_many(|args| Ok(vec![f(args)?]), inputs, options)?.remove(0))
}

/// Multi-output Jacobian, indexed `[output][selected_argument]`.
pub fn jacrev_many(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Vec<Tensor>>> {
    Ok(jacrev_with_aux(|args| Ok((f(args)?, ())), inputs, options)?.0)
}

/// Dense multi-output reverse Jacobian with auxiliary data from the primal.
pub fn jacrev_with_aux<A>(
    f: impl FnOnce(&[Tensor]) -> Result<(Vec<Tensor>, A)>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<(Vec<Vec<Tensor>>, A)> {
    enable_grad(|| {
        let (outputs, pullback, aux) = selected_vjp(f, inputs, &options.argnums)?;
        let requested = pullback.inputs;
        set_grad_enabled(options.create_graph, || {
            let mut result = Vec::with_capacity(outputs.len());
            for output in outputs {
                let shapes = requested
                    .iter()
                    .map(|x| {
                        let mut s = output.shape();
                        s.extend(x.shape());
                        checked_shape(&s)?;
                        Ok(s)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut rows = vec![Vec::new(); requested.len()];
                for i in 0..output.numel() {
                    let mut seed = vec![0.; output.numel()];
                    seed[i] = 1.;
                    let seed = Tensor::new_with_dtype(seed, output.shape(), output.dtype())?;
                    let gs = derivatives(
                        &output,
                        &requested,
                        &seed,
                        options.create_graph,
                        options.unused,
                    )?;
                    for (rows, g) in rows.iter_mut().zip(gs) {
                        rows.push(g);
                    }
                }
                result.push(
                    rows.into_iter()
                        .zip(&requested)
                        .zip(shapes)
                        .map(|((rows, x), shape)| {
                            if rows.is_empty() {
                                Tensor::full(&shape, 0., x.dtype())
                            } else {
                                Tensor::stack(&rows, 0)?.reshape(&shape)
                            }
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            Ok((result, aux))
        })
    })
}

/// Dense Hessian blocks `[gradient_argument][differentiated_argument]`.
pub fn hessian(
    f: impl Fn(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    options: &GradOptions,
) -> Result<Vec<Vec<Tensor>>> {
    let inner = GradOptions {
        create_graph: true,
        ..options.clone()
    };
    jacrev_many(|args| grad(&f, args, &inner), inputs, options)
}

/// Multi-input/output JVP using reverse-over-reverse AD and no dense Jacobian.
/// Returns primal outputs and directional derivatives. Graph VJP rules are
/// required; there is deliberately no implicit dense fallback.
pub fn jvp(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    tangents: &[Tensor],
    create_graph: bool,
) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
    let (outputs, directional, ()) =
        jvp_with_aux(|x| Ok((f(x)?, ())), inputs, tangents, create_graph)?;
    Ok((outputs, directional))
}

fn axis(dim: isize, rank: usize) -> Result<usize> {
    let dim = if dim < 0 { dim + rank as isize } else { dim };
    if dim < 0 || dim as usize >= rank {
        return Err(invalid("vmap dimension is outside tensor rank"));
    }
    Ok(dim as usize)
}

/// Sequential reference vectorization over one axis per mapped argument.
/// The function runs once per sample. It must be pure; pass random noise as a
/// mapped argument. Captured RNG/state side effects cannot be intercepted.
/// Empty mapped batches and all-None in_dims are explicitly rejected, because
/// this reference mapper cannot infer output schemas without running a sample.
pub fn vmap(
    mut f: impl FnMut(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
    in_dims: &[Option<isize>],
    out_dim: isize,
) -> Result<Tensor> {
    Ok(vmap_many(|args| Ok(vec![f(args)?]), inputs, in_dims, &[out_dim])?.remove(0))
}

/// Randomness policy for a mapped function using the supplied CPU generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmapRandomness {
    /// Reject any net change to the explicit generator during a mapped call.
    Error,
    /// Start each slice at the same generator state and advance it once.
    Same,
    /// Draw from the stream in mapped sample order.
    Different,
}

/// Map with an explicit RNG. Same requires each slice to finish at the same
/// state (including the cached normal variate). The generator is committed
/// only when all outputs have passed the ordinary vmap checks and stacking.
pub fn vmap_with_rng(
    mut f: impl FnMut(&[Tensor], &mut crate::random::Rng) -> Result<Tensor>,
    inputs: &[Tensor],
    in_dims: &[Option<isize>],
    out_dim: isize,
    rng: &mut crate::random::Rng,
    randomness: VmapRandomness,
) -> Result<Tensor> {
    let mut next = rng.clone();
    let mut shared_end = None;
    let y = vmap(
        |args| {
            if randomness == VmapRandomness::Different {
                return f(args, &mut next);
            }
            let mut lane = rng.clone();
            let out = f(args, &mut lane)?;
            let end = lane.snapshot();
            if randomness == VmapRandomness::Error && end != rng.snapshot() {
                return Err(invalid("randomness is disabled for this vmap"));
            }
            if shared_end.as_ref().is_some_and(|old| old != &end) {
                return Err(invalid(
                    "shared vmap randomness requires identical stream advancement",
                ));
            }
            shared_end = Some(end);
            next = lane;
            Ok(out)
        },
        inputs,
        in_dims,
        out_dim,
    )?;
    *rng = next;
    Ok(y)
}

/// Tuple-output reference map, with one output dimension per tensor.
pub fn vmap_many(
    mut f: impl FnMut(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    in_dims: &[Option<isize>],
    out_dims: &[isize],
) -> Result<Vec<Tensor>> {
    if inputs.len() != in_dims.len() || out_dims.is_empty() {
        return Err(invalid("vmap input/output dimension arity mismatch"));
    }
    let dims = inputs
        .iter()
        .zip(in_dims)
        .map(|(x, d)| d.map(|d| axis(d, x.ndim())).transpose())
        .collect::<Result<Vec<_>>>()?;
    let sizes = inputs
        .iter()
        .zip(&dims)
        .filter_map(|(x, d)| d.map(|d| x.shape()[d]))
        .collect::<Vec<_>>();
    let Some(&batch) = sizes.first() else {
        return Err(invalid("vmap needs a mapped input axis"));
    };
    if batch == 0 || sizes.iter().any(|&n| n != batch) {
        return Err(invalid("vmap needs equal, nonempty mapped input axes"));
    }
    let original = Versions::new(inputs);
    let mut rows = vec![Vec::new(); out_dims.len()];
    let mut schemas = Vec::new();
    let mut result_versions = Vec::new();
    for i in 0..batch {
        let args = inputs
            .iter()
            .zip(&dims)
            .map(|(x, d)| {
                Ok(match d {
                    Some(d) => x.select(*d as isize, i as isize)?.copy(),
                    None => x.copy(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let copied = Versions::new(&args);
        let outputs = f(&args)?;
        original.check()?;
        copied.check()?;
        if outputs.len() != out_dims.len() {
            return Err(invalid(
                "vmap output arity changed or differs from out_dims",
            ));
        }
        if i == 0 {
            schemas = outputs
                .iter()
                .zip(out_dims)
                .map(|(y, &d)| Ok((y.shape(), y.dtype(), axis(d, y.ndim() + 1)?)))
                .collect::<Result<Vec<_>>>()?;
        }
        if outputs
            .iter()
            .zip(&schemas)
            .any(|(y, (shape, dtype, _))| y.shape() != *shape || y.dtype() != *dtype)
        {
            return Err(invalid("vmap output shape/dtype changed between samples"));
        }
        result_versions.push(Versions::new(&outputs));
        for (row, y) in rows.iter_mut().zip(outputs) {
            row.push(y);
        }
    }
    for versions in result_versions {
        versions.check()?;
    }
    rows.iter()
        .zip(schemas)
        .map(|(rows, (_, _, axis))| Tensor::stack(rows, axis))
        .collect()
}

/// Stateless affine transformation with explicit parameters. Unlike a generic
/// module parameter swap, this keeps gradients through optimizer-style updates.
/// A vector weight contracts the last input axis and returns the leading shape.
pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let cast = match bias {
        Some(b) => crate::amp::lower_precision(&[input, weight, b]),
        None => crate::amp::lower_precision(&[input, weight]),
    };
    if let Some(dtype) = cast {
        let cast_bias = bias.map(|b| b.to_dtype(dtype)).transpose()?;
        return crate::amp::disabled(|| {
            linear(
                &input.to_dtype(dtype)?,
                &weight.to_dtype(dtype)?,
                cast_bias.as_ref(),
            )
        });
    }
    let shape = weight.shape_ref();
    if !(1..=2).contains(&shape.len())
        || input.shape_ref().last() != shape.last()
        || input.dtype() != weight.dtype()
        || !weight.dtype().is_floating()
    {
        return Err(invalid(
            "functional linear needs floating [...,in] input and [in] or [out,in] weight of equal dtype",
        ));
    }
    if let [k] = shape {
        // Match the addmm cases that require a matrix weight. The remaining
        // bias shapes must broadcast into the result without expanding it.
        if let Some(b) = bias {
            let vector_bias =
                b.ndim() == 1 || b.shape_ref().iter().filter(|&&n| n != 1).count() == 1;
            if input.ndim() == 2 || (input.is_contiguous() && b.is_contiguous() && vector_bias) {
                return Err(invalid("incompatible bias for a vector linear weight"));
            }
            let leading = &input.shape_ref()[..input.ndim() - 1];
            if b.ndim() > leading.len()
                || b.shape_ref()
                    .iter()
                    .rev()
                    .zip(leading.iter().rev())
                    .any(|(&x, &y)| x != 1 && x != y)
            {
                return Err(invalid("linear bias does not broadcast to the output"));
            }
        }
        let out = if *k != 0 && matches!(input.dtype(), crate::DType::F32 | crate::DType::F64) {
            crate::cpu::linear::affine(input, &weight.unsqueeze(0)?, None, None)?
                .squeeze(Some(-1))?
        } else {
            input.matmul(weight)?
        };
        return match bias {
            Some(b) => out.add(b)?.to_dtype(input.dtype()),
            None => Ok(out),
        };
    }
    if bias.is_some_and(|b| b.shape() != [shape[0]] || b.dtype() != weight.dtype()) {
        return Err(invalid(
            "functional linear bias must have shape [out] and matching dtype",
        ));
    }
    if matches!(input.dtype(), crate::DType::F32 | crate::DType::F64) && !shape.contains(&0) {
        return crate::cpu::linear::affine(input, weight, bias, None);
    }
    let mut out = input.matmul(&weight.transpose(0, 1)?)?;
    if let Some(bias) = bias {
        out = out.add(bias)?;
    }
    Ok(out)
}
