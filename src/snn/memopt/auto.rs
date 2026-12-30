use super::{CheckpointEstimate, CheckpointPlan, checkpoint_sequence_many, validate_inputs};
use crate::{DType, Error, Result, Tensor, amp};
use std::rc::Rc;

/// A differentiable scan result including the chosen temporal partition.
#[derive(Debug)]
pub struct CheckpointedSequence {
    pub output: Tensor,
    pub states: Vec<Tensor>,
    pub plan: CheckpointPlan,
}

#[derive(Debug, PartialEq)]
struct Signature {
    state_count: usize,
    tensors: Vec<(Vec<usize>, DType, bool)>,
    autocast: amp::AutocastConfig,
}

#[derive(Debug)]
struct Profile {
    signature: Signature,
    estimate: CheckpointEstimate,
    output_frame: Vec<usize>,
}

/// Automatically profile and partition a deterministic time-major training scan.
///
/// The first call runs a one-frame probe on private inputs with gradients enabled.
/// A single profile is cached by frame, state and parameter metadata. Changing
/// duration or budget only reruns the partition search. Pass all trainable tensors
/// explicitly and avoid captured mutable state, randomness or side effects.
/// The budget covers estimated activation storage, not total process memory.
#[derive(Debug)]
pub struct AutoCheckpoint<F> {
    step: Rc<F>,
    profile: Option<Profile>,
}

impl<F> AutoCheckpoint<F>
where
    F: Fn(&Tensor, &[Tensor], &[Tensor]) -> Result<(Tensor, Vec<Tensor>)> + 'static,
{
    pub fn new(step: F) -> Self {
        Self {
            step: Rc::new(step),
            profile: None,
        }
    }

    /// Invalidate the profile after changing the model's cost without changing shapes.
    pub fn clear_profile(&mut self) {
        self.profile = None;
    }

    fn profile(
        &mut self,
        x: &Tensor,
        initial: &[Tensor],
        parameters: &[Tensor],
    ) -> Result<&Profile> {
        validate_inputs(x, initial)?;
        let mut tensors = std::iter::once(x)
            .chain(initial)
            .chain(parameters)
            .map(|t| (t.shape(), t.dtype(), t.requires_grad()))
            .collect::<Vec<_>>();
        let steps = tensors[0].0.remove(0);
        let signature = Signature {
            state_count: initial.len(),
            tensors,
            autocast: amp::autocast_config(),
        };
        if self
            .profile
            .as_ref()
            .is_none_or(|p| p.signature != signature)
        {
            let mut output_frame = Vec::new();
            let estimate =
                CheckpointEstimate::probe(x, initial, parameters, |frame, states, params| {
                    let (y, next) = (self.step)(frame, states, params)?;
                    output_frame.extend(y.shape().into_iter().skip(1));
                    Ok((y, next))
                })?;
            self.profile = Some(Profile {
                signature,
                estimate,
                output_frame,
            });
        }
        let profile = self.profile.as_mut().expect("profile was just initialized");
        profile.estimate.steps = steps;
        Ok(profile)
    }

    /// Preview the cost and warm the cache before using an outer profiler.
    pub fn plan(
        &mut self,
        x: &Tensor,
        initial: &[Tensor],
        parameters: &[Tensor],
        budget_bytes: Option<usize>,
    ) -> Result<CheckpointPlan> {
        self.profile(x, initial, parameters)?
            .estimate
            .plan(budget_bytes)
    }

    /// Choose the lowest estimated peak with `None`, or the fewest chunks fitting
    /// `Some(bytes)`. Full gradients propagate across every chunk boundary.
    pub fn run(
        &mut self,
        x: &Tensor,
        initial: &[Tensor],
        parameters: &[Tensor],
        budget_bytes: Option<usize>,
    ) -> Result<CheckpointedSequence> {
        let step = self.step.clone();
        let profile = self.profile(x, initial, parameters)?;
        let plan = profile.estimate.plan(budget_bytes)?;
        let expected = profile.output_frame.clone();
        let (output, states) =
            checkpoint_sequence_many(x, initial, parameters, plan.chunk, move |chunk, prev, p| {
                let (y, next) = step(chunk, prev, p)?;
                if y.shape().get(1..) != Some(expected.as_slice()) {
                    return Err(Error::InvalidShape(
                        "checkpoint output frame differs from the automatic probe".into(),
                    ));
                }
                Ok((y, next))
            })?;
        Ok(CheckpointedSequence {
            output,
            states,
            plan,
        })
    }
}
