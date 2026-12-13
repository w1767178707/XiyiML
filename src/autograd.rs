//! Research conveniences for checking new differentiable kernels.
use crate::{Error, Result, Tensor};
mod activation_storage;
mod recompute;
pub use activation_storage::{CompressedActivation, Compression};
pub use recompute::{
    CheckpointModule, CheckpointOptions, checkpoint, checkpoint_module, checkpoint_with_options,
};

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
