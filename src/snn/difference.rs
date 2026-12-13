//! Temporal differences of functions evaluated on cumulative spike inputs.
use super::online::OnlineState;
use crate::{
    Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module},
};
use std::cell::RefCell;

#[derive(Debug, Clone)]
pub struct DifferenceState<const N: usize> {
    pub inputs: [Tensor; N],
    pub output: Tensor,
}

impl<const N: usize> OnlineState for DifferenceState<N> {
    fn truncated(&self) -> Result<Self> {
        Ok(Self {
            inputs: self.inputs.truncated()?,
            output: self.output.truncated()?,
        })
    }
}
fn invalid() -> Error {
    Error::InvalidShape(
        "expected finite time-major sequences and matching accumulator state".into(),
    )
}
fn valid(t: &Tensor) -> bool {
    t.numel() > 0 && t.dtype().is_floating() && t.data().iter().all(|v| v.is_finite())
}
fn matches(a: &Tensor, b: &Tensor) -> bool {
    a.shape() == b.shape() && a.dtype() == b.dtype()
}

/// Each frame emits f(sum(inputs through t)) minus the previous cumulative output.
/// The first frame includes any constant term of f.
pub fn apply<const N: usize>(
    inputs: [&Tensor; N],
    prior: Option<&DifferenceState<N>>,
    mut op: impl FnMut(&[Tensor; N]) -> Result<Tensor>,
) -> Result<(Tensor, DifferenceState<N>)> {
    let t = inputs
        .first()
        .and_then(|x| x.shape().first().copied())
        .ok_or_else(invalid)?;
    if t == 0
        || inputs
            .iter()
            .any(|x| x.shape().first() != Some(&t) || !valid(x))
    {
        return Err(invalid());
    }
    if let Some(s) = prior
        && (!valid(&s.output)
            || s.inputs
                .iter()
                .zip(inputs)
                .any(|(p, x)| !valid(p) || p.shape() != x.shape()[1..] || p.dtype() != x.dtype()))
    {
        return Err(invalid());
    }
    let mut carried = prior.cloned();
    let mut out = Vec::with_capacity(t);
    for i in 0..t {
        let mut current = Vec::with_capacity(N);
        for (j, x) in inputs.iter().enumerate() {
            let frame = x.select(0, i as isize)?;
            let v = match &carried {
                Some(s) => s.inputs[j].add(&frame)?,
                None => frame.copy(),
            };
            if !valid(&v) {
                return Err(invalid());
            }
            current.push(v);
        }
        let inputs = current.try_into().map_err(|_| invalid())?;
        let y = op(&inputs)?;
        if !valid(&y) {
            return Err(invalid());
        }
        let delta = match &carried {
            Some(s) if matches(&s.output, &y) => y.sub(&s.output)?,
            Some(_) => return Err(invalid()),
            None => y.clone(),
        };
        if !valid(&delta) {
            return Err(invalid());
        }
        out.push(delta);
        carried = Some(DifferenceState { inputs, output: y });
    }
    Ok((Tensor::stack(&out, 0)?, carried.ok_or_else(invalid)?))
}

pub fn product(
    a: &Tensor,
    b: &Tensor,
    s: Option<&DifferenceState<2>>,
) -> Result<(Tensor, DifferenceState<2>)> {
    apply([a, b], s, |[x, y]| x.mul(y))
}
pub fn matmul(
    a: &Tensor,
    b: &Tensor,
    s: Option<&DifferenceState<2>>,
) -> Result<(Tensor, DifferenceState<2>)> {
    apply([a, b], s, |[x, y]| x.matmul(y))
}
/// Masks and attention options refer to a single frame.
pub fn attention(
    qkv: [&Tensor; 3],
    s: Option<&DifferenceState<3>>,
    mask: Option<&Tensor>,
    options: nn::AttentionOptions,
) -> Result<(Tensor, DifferenceState<3>)> {
    apply(qkv, s, |[q, k, v]| {
        nn::scaled_dot_product_attention_with_options(q, k, v, mask, options, None)
    })
}
pub fn multihead(
    module: &nn::MultiheadAttention,
    qkv: [&Tensor; 3],
    s: Option<&DifferenceState<3>>,
    mask: Option<&Tensor>,
    padding: Option<&Tensor>,
    causal: bool,
) -> Result<(Tensor, DifferenceState<3>)> {
    apply(qkv, s, |[q, k, v]| {
        module.forward_qkv(q, k, v, mask, padding, causal)
    })
}

/// Wrap a deterministic frame operator such as Linear, Conv2d, Softmax, LayerNorm or GELU.
#[derive(Debug)]
pub struct TemporalDifference<M> {
    mode: crate::nn::StepMode,
    pub module: M,
    memory: RefCell<Option<DifferenceState<1>>>,
}
impl<M: Module> TemporalDifference<M> {
    pub fn new(module: M) -> Self {
        Self {
            module,
            mode: crate::nn::StepMode::BatchFirst,
            memory: RefCell::default(),
        }
    }
    pub fn reset(&self) {
        self.memory.replace(None);
    }
    pub fn state(&self) -> Option<DifferenceState<1>> {
        self.memory.borrow().clone()
    }
    pub fn detach_state(&self) -> Result<()> {
        let s = self.state().map(|s| s.truncated()).transpose()?;
        self.memory.replace(s);
        Ok(())
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&DifferenceState<1>>,
    ) -> Result<(Tensor, DifferenceState<1>)> {
        apply([x], initial, |[x]| self.module.forward(x))
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (y, s) = self.multi_step_with_state(x, self.state().as_ref())?;
        self.memory.replace(Some(s));
        Ok(y)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.multi_step(&x.unsqueeze(0)?)?;
        y.squeeze(Some(0))
    }
}
impl<M: Module> Module for TemporalDifference<M> {
    sequence_module!(0);
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![("inner".into(), &self.module)]
    }
    fn rng_states(&self) -> Vec<(String, crate::random::RngState)> {
        self.module.rng_states()
    }
    fn load_rng_states(&self, states: &[(String, crate::random::RngState)]) -> Result<()> {
        self.module.load_rng_states(states)
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.module.named_parameters()
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }
    fn validate_initialized(&self) -> Result<()> {
        self.module.validate_initialized()
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        self.module.apply_dtype_preference(dtype)
    }
    fn train(&mut self) {
        self.module.train()
    }
    fn eval(&mut self) {
        self.module.eval()
    }
    fn is_training(&self) -> bool {
        self.module.is_training()
    }
}

impl<M: Module> crate::nn::TemporalMemory for TemporalDifference<M> {
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state()
    }
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        Ok(vec![crate::nn::MemorySlot::from_cell(
            "cumulative",
            &self.memory,
        )])
    }
}

impl<M: Module> TemporalDifference<M> {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        Ok(apply([x], None, |[frame]| match state {
            Some(s) => self.module.forward_with_state(frame, s),
            None => self.module.forward(frame),
        })?
        .0)
    }
}
