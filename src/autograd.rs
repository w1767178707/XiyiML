//! Functional reverse-mode differentiation and gradient checking.
use crate::{Error, Result, Tensor};
mod activation_storage;
mod higher;
mod module;
pub use higher::{
    ModelDirection, module_hessian_vector_product, module_jvp, module_mse_hessian_vector_product,
};
#[doc(hidden)]
pub use module::with_forward_state;
pub use module::{ModelGradients, module_vjp, seeded_gradients};
mod recompute;
pub use activation_storage::{CompressedActivation, Compression};
pub use recompute::{
    CheckpointModule, CheckpointOptions, checkpoint, checkpoint_module, checkpoint_with_options,
};

/// Sum vector-Jacobian products from several outputs in one reverse pass.
/// Supply one seed per output, using `None` for the unit seed of a scalar.
/// Repeated outputs accumulate their seeds. Shared ancestors run their VJP once.
/// As with [`Tensor::gradients`], unused inputs are errors and leaf gradients
/// are untouched. Set `create_graph` to differentiate the result again.
pub fn gradients(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[Option<&Tensor>],
    create_graph: bool,
) -> Result<Vec<Tensor>> {
    gradients_optional(outputs, inputs, seeds, create_graph)?
        .into_iter()
        .map(|g| g.ok_or_else(|| Error::Autograd("requested input is unused in output".into())))
        .collect()
}

/// Like [`gradients`], returning zero tensors for differentiable unused inputs.
pub fn gradients_with_zeros(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[Option<&Tensor>],
    create_graph: bool,
) -> Result<Vec<Tensor>> {
    gradients_optional(outputs, inputs, seeds, create_graph)?
        .into_iter()
        .zip(inputs)
        .map(|(g, input)| g.map_or_else(|| input.zeros_like(), Ok))
        .collect()
}

/// Like [`gradients`], returning `None` for differentiable unused inputs.
pub fn gradients_optional(
    outputs: &[Tensor],
    inputs: &[Tensor],
    seeds: &[Option<&Tensor>],
    create_graph: bool,
) -> Result<Vec<Option<Tensor>>> {
    if crate::amp::is_autocast_enabled() {
        return crate::amp::disabled(|| gradients_optional(outputs, inputs, seeds, create_graph));
    }
    let _profile = crate::profiler::is_enabled().then(|| {
        crate::profiler::record_operation(
            "autograd::gradients",
            &outputs.iter().collect::<Vec<_>>(),
        )
    });
    crate::set_grad_enabled(create_graph, || {
        Tensor::gradients_impl(outputs, inputs, seeds, create_graph, false)
    })
}

#[derive(Clone, Copy, Debug)]
pub struct GradcheckOptions {
    pub epsilon: f64,
    pub atol: f64,
    pub rtol: f64,
}
impl Default for GradcheckOptions {
    fn default() -> Self {
        Self {
            epsilon: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        }
    }
}
#[derive(Clone, Debug)]
pub struct GradientMismatch {
    pub input: usize,
    pub element: usize,
    pub output: usize,
    pub analytical: f64,
    pub numerical: f64,
}
#[derive(Clone, Debug)]
pub struct GradcheckReport {
    pub checked: usize,
    pub max_absolute_error: f64,
    pub mismatches: Vec<GradientMismatch>,
}
impl GradcheckReport {
    pub fn passed(&self) -> bool {
        self.mismatches.is_empty()
    }
}

struct Restore(Vec<(Tensor, Tensor)>);
impl Drop for Restore {
    fn drop(&mut self) {
        for (target, saved) in &self.0 {
            let _ = target.assign_tensor(saved);
        }
    }
}

/// Compare the full analytical Jacobian against centered finite differences.
/// The callback must be deterministic and must not update model buffers. Input
/// values are restored on success, error, or unwinding; existing graphs become stale.
pub fn gradcheck(
    f: impl Fn() -> Result<Tensor>,
    inputs: &[Tensor],
    options: GradcheckOptions,
) -> Result<GradcheckReport> {
    if !options.epsilon.is_finite()
        || options.epsilon <= 0.0
        || !options.atol.is_finite()
        || options.atol < 0.0
        || !options.rtol.is_finite()
        || options.rtol < 0.0
    {
        return Err(Error::InvalidArgument(
            "invalid gradient check tolerances".into(),
        ));
    }
    if inputs.is_empty()
        || inputs
            .iter()
            .any(|t| !t.is_leaf() || !t.requires_grad() || !t.dtype().is_floating())
    {
        return Err(Error::InvalidArgument(
            "gradcheck requires trainable floating leaves".into(),
        ));
    }
    let restore = Restore(
        inputs
            .iter()
            .map(|t| (t.clone(), t.detach().copy()))
            .collect(),
    );
    let output = f()?;
    let shape = output.shape();
    let jacobians = inputs
        .iter()
        .map(|x| output.jacobian(x, false).map(|j| j.data()))
        .collect::<Result<Vec<_>>>()?;
    let mut report = GradcheckReport {
        checked: 0,
        max_absolute_error: 0.0,
        mismatches: Vec::new(),
    };
    for (input_index, (input, saved)) in restore.0.iter().enumerate() {
        let original = saved.data();
        for element in 0..input.numel() {
            let mut values = original.clone();
            values[element] += options.epsilon;
            input.assign(&values)?;
            let plus = f()?;
            values[element] -= 2.0 * options.epsilon;
            input.assign(&values)?;
            let minus = f()?;
            if plus.shape() != shape || minus.shape() != shape {
                return Err(Error::InvalidShape(
                    "gradcheck output shape changed after perturbation".into(),
                ));
            }
            let plus = plus.data();
            let minus = minus.data();
            for out in 0..output.numel() {
                let numerical = (plus[out] - minus[out]) / (2.0 * options.epsilon);
                let analytical = jacobians[input_index][out * input.numel() + element];
                let error = (numerical - analytical).abs();
                report.checked += 1;
                report.max_absolute_error = report.max_absolute_error.max(error);
                if !analytical.is_finite()
                    || !numerical.is_finite()
                    || error > options.atol + options.rtol * numerical.abs()
                {
                    report.mismatches.push(GradientMismatch {
                        input: input_index,
                        element,
                        output: out,
                        analytical,
                        numerical,
                    });
                }
            }
            input.assign(&original)?;
        }
    }
    Ok(report)
}
