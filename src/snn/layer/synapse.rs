use super::*;
use crate::{func, is_grad_enabled};

/// Leaky synapse with spike-gated decay. A trainable filter stores logit(1/tau) in w.
#[derive(Debug)]
pub struct SynapseFilter {
    mode: StepMode,
    inv_tau: f64,
    w: Option<Tensor>,
    memory: RefCell<Option<Tensor>>,
}
impl SynapseFilter {
    pub fn new(tau: f64) -> Result<Self> {
        if !tau.is_finite() || tau <= 1. {
            return Err(invalid("synapse tau must exceed one"));
        }
        Ok(Self {
            inv_tau: tau.recip(),
            w: None,
            mode: StepMode::BatchFirst,
            memory: RefCell::new(None),
        })
    }
    pub fn learnable(tau: f64, dtype: DType) -> Result<Self> {
        let mut cell = Self::new(tau)?;
        let w = Tensor::full(&[], -(tau - 1.).ln(), dtype)?;
        w.set_requires_grad(true)?;
        cell.w = Some(w);
        Ok(cell)
    }
    pub fn w(&self) -> Option<&Tensor> {
        self.w.as_ref()
    }
    pub fn fixed_rate(&self) -> Option<f64> {
        self.w.is_none().then_some(self.inv_tau)
    }
    tensor_stream!();
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(x, initial, None)
    }
    fn run(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let rate = match (&self.w, state) {
            (Some(_), Some(s)) => s.get("w")?.sigmoid()?,
            (Some(w), None) => w.sigmoid()?,
            (None, _) => Tensor::full(&[], self.inv_tau, x.dtype())?,
        };
        integrate(x, initial, &rate, true)
    }
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        Ok(self.run(x, None, state)?.0)
    }
}
impl Module for SynapseFilter {
    sequence_module!(0);
    fn parameters(&self) -> Vec<Tensor> {
        self.w.iter().cloned().collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.w.iter().cloned().map(|w| ("w".into(), w)).collect()
    }
}

/// Channel-summed spatial normalization with a learnable spatial weight.
#[derive(Debug)]
pub struct NeuNorm {
    mode: StepMode,
    pub w: Tensor,
    dims: [usize; 3],
    decay: f64,
    memory: RefCell<Option<Tensor>>,
}
impl NeuNorm {
    pub fn dimensions(&self) -> [usize; 3] {
        self.dims
    }
    pub fn decay(&self) -> f64 {
        self.decay
    }

    pub fn new(
        channels: usize,
        height: usize,
        width: usize,
        k: f64,
        shared: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        let dims = [channels, height, width];
        if dims.contains(&0) || !(0. ..=1.).contains(&k) {
            return Err(invalid(
                "NeuNorm requires positive dimensions and decay in [0, 1]",
            ));
        }
        let d = [if shared { 1 } else { channels }, height, width];
        let w = Tensor::full(&d, 0., DType::F64)?;
        let bound = 1. / ((height * width) as f64).sqrt();
        w.assign(
            &(0..w.numel())
                .map(|_| (rng.uniform() * 2. - 1.) * bound)
                .collect::<Vec<_>>(),
        )?;
        w.set_requires_grad(true)?;
        Ok(Self {
            w,
            dims,
            decay: k,
            mode: StepMode::BatchFirst,
            memory: RefCell::new(None),
        })
    }
    tensor_stream!();
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(x, initial, &self.w)
    }
    fn run(&self, x: &Tensor, initial: Option<&Tensor>, w: &Tensor) -> Result<(Tensor, Tensor)> {
        let s = sequence(x)?;
        if s[2..] != self.dims || x.dtype() != w.dtype() || !x.dtype().is_floating() {
            return Err(shape(
                "NeuNorm expects [time,batch,channels,height,width] matching its weights",
            ));
        }
        let factor = (1. - self.decay) / (self.dims[0] as f64).powi(2);
        let signal = x.sum_dim(2, true)?.scale(factor)?;
        let rate = Tensor::full(&[], self.decay, x.dtype())?;
        let (values, last) = integrate(&signal, initial, &rate, false)?;
        Ok((x.sub(&values.mul(w)?)?, last))
    }
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let w = match state {
            Some(s) => s.get("w")?,
            None => &self.w,
        };
        Ok(self.run(x, None, w)?.0)
    }
}
impl Module for NeuNorm {
    sequence_module!(0);
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.w.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("w".into(), self.w.clone())]
    }
}

fn unroll(args: &[Tensor], gated: bool) -> Result<Tensor> {
    let mut last = args[1].clone();
    let mut sequence = Vec::new();
    for i in 0..args[0].shape()[0] {
        let x = args[0].select(0, i as isize)?;
        last = if gated {
            last.sub(&x.neg()?.add_scalar(1.)?.mul(&last)?.mul(&args[2])?)?
                .add(&x)?
        } else {
            last.mul(&args[2])?.add(&x)?
        };
        sequence.push(last.clone());
    }
    Tensor::stack(&sequence, 0)
}

fn integrate(
    input: &Tensor,
    initial: Option<&Tensor>,
    rate: &Tensor,
    gated: bool,
) -> Result<(Tensor, Tensor)> {
    let dims = sequence(input)?;
    let dtype = input.dtype();
    let scalar = rate.item()?;
    if !dtype.is_floating() || dtype != rate.dtype() || !(0. ..=1.).contains(&scalar) {
        return Err(invalid(
            "synapse requires floating input and matching finite rate",
        ));
    }
    let initial = match initial {
        Some(x) => {
            same_frame(x, &dims[1..], dtype)?;
            x.clone()
        }
        None => Tensor::full(&dims[1..], 0., dtype)?,
    };
    let len = initial.numel();
    let args = vec![input.clone(), initial.clone(), rate.clone()];
    let tracking = is_grad_enabled() && args.iter().any(Tensor::requires_grad);
    let round = |x| super::super::storage_scalar(x, dtype);
    let mut values = input.data();
    let mut last = initial.data();
    let mut trace = if tracking {
        Vec::with_capacity(values.len())
    } else {
        Vec::new()
    };
    for frame in values.chunks_exact_mut(len) {
        for (x, prev) in frame.iter_mut().zip(last.iter_mut()) {
            let gate = if gated { round(1. - *x) } else { 0. };
            let base = if gated { round(gate * *prev) } else { *prev };
            let decay = round(base * scalar);
            if tracking {
                trace.push((*prev, gate, base));
            }
            let v = if gated { round(*prev - decay) } else { decay };
            *x = round(v + *x);
            if !x.is_finite() {
                return Err(invalid("nonfinite synaptic current"));
            }
            *prev = *x;
        }
    }
    if !tracking {
        return Ok((
            Tensor::new_with_dtype(values, dims.clone(), dtype)?,
            Tensor::new_with_dtype(last, dims[1..].to_vec(), dtype)?,
        ));
    }
    let y = Tensor::operation_with_graph(
        values,
        dims,
        args.clone(),
        move |g| {
            let mut carry = vec![0.; len];
            let mut dx = vec![0.; g.len()];
            let mut dr = 0.;
            for (t, frame) in trace.chunks_exact(len).enumerate().rev() {
                let mut step = 0.;
                for (j, &(prev, gate, base)) in frame.iter().enumerate() {
                    let i = t * len + j;
                    let dv = g[i] + carry[j];
                    let d = if gated { -dv } else { dv };
                    step += d * base;
                    let local = d * scalar;
                    dx[i] = if gated { dv - local * prev } else { dv };
                    carry[j] = if gated { dv + local * gate } else { local };
                }
                dr += step;
            }
            Ok(vec![dx, carry, vec![dr]])
        },
        move |g| {
            let (_, vjp) = func::vjp(|a| Ok(vec![unroll(a, gated)?]), &args)?;
            vjp.apply(std::slice::from_ref(g), true)
        },
    )?;
    let v = y.select(0, -1)?;
    Ok((y, v))
}

impl nn::TemporalMemory for SynapseFilter {
    stream_memory!(memory, "current");
}
impl nn::TemporalMemory for NeuNorm {
    stream_memory!(memory, "x");
}
