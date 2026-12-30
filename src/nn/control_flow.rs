//! Eager, host-directed control flow. Only executed operations join the tape.
//! A device predicate requires one scalar synchronization. Use a host bool
//! when the condition is already known to avoid that synchronization.
use crate::{Error, Result, Tensor};

/// A Boolean or a single tensor element equal to zero or one.
pub trait Predicate {
    fn resolve(&self) -> Result<bool>;
}

impl Predicate for bool {
    fn resolve(&self) -> Result<bool> {
        Ok(*self)
    }
}

impl Predicate for Tensor {
    fn resolve(&self) -> Result<bool> {
        match self.item()? {
            0. => Ok(false),
            1. => Ok(true),
            _ => Err(Error::InvalidArgument(
                "expected a zero or one predicate".into(),
            )),
        }
    }
}

impl<P: Predicate + ?Sized> Predicate for &P {
    fn resolve(&self) -> Result<bool> {
        P::resolve(*self)
    }
}

/// Evaluate exactly one branch. A tensor predicate is not differentiated.
pub fn cond<T>(
    predicate: impl Predicate,
    when_true: impl FnOnce() -> Result<T>,
    when_false: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if predicate.resolve()? {
        when_true()
    } else {
        when_false()
    }
}

/// State must retain its structure, shape, dtype and device across iterations.
pub trait LoopState {
    fn compatible(&self, next: &Self) -> bool;
}

impl LoopState for Tensor {
    fn compatible(&self, next: &Self) -> bool {
        self.shape_ref() == next.shape_ref() && self.dtype() == next.dtype()
    }
}

impl<T: LoopState> LoopState for Vec<T> {
    fn compatible(&self, next: &Self) -> bool {
        self.len() == next.len() && self.iter().zip(next).all(|(a, b)| a.compatible(b))
    }
}

impl<A: LoopState, B: LoopState> LoopState for (A, B) {
    fn compatible(&self, next: &Self) -> bool {
        self.0.compatible(&next.0) && self.1.compatible(&next.1)
    }
}

/// Return the final state and number of completed steps. Test the condition
/// before each step, including at the limit, so truncation is never silent.
/// Return new tensors from the body. Side effects cannot be rolled back.
pub fn while_loop<S: LoopState, P: Predicate>(
    mut state: S,
    max_steps: usize,
    mut condition: impl FnMut(usize, &S) -> Result<P>,
    mut body: impl FnMut(usize, &S) -> Result<S>,
) -> Result<(S, usize)> {
    let mut step = 0;
    while condition(step, &state)?.resolve()? {
        if step == max_steps {
            return Err(Error::InvalidArgument(format!(
                "while_loop exceeded {max_steps} steps"
            )));
        }
        let next = body(step, &state)?;
        if !state.compatible(&next) {
            return Err(Error::InvalidArgument(format!(
                "while_loop state changed structure, shape, dtype or device at step {step}"
            )));
        }
        state = next;
        step += 1;
    }
    Ok((state, step))
}
