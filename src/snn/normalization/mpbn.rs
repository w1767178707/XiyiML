use super::*;
#[derive(Debug, Clone, Copy)]
pub struct MpbnConfig {
    pub tau: f64,
    pub decay_input: bool,
    pub neuron: NeuronConfig,
    pub learnable_threshold: bool,
    pub eps: f64,
    pub momentum: f64,
    pub adaptation_momentum: f64,
    pub momentum_decay: f64,
    pub min_momentum: f64,
}
impl Default for MpbnConfig {
    fn default() -> Self {
        Self {
            tau: 2.,
            decay_input: false,
            neuron: Default::default(),
            learnable_threshold: false,
            eps: 1e-5,
            momentum: 0.1,
            adaptation_momentum: 0.1,
            momentum_decay: 0.94,
            min_momentum: 0.005,
        }
    }
}
#[derive(Debug)]
pub struct MpbnLif {
    mode: crate::nn::StepMode,
    base: Neuron,
    norm: Norm,
    cfg: MpbnConfig,
    a: Option<Tensor>,
    momentum: Tensor,
    fold: Option<(bool, bool)>,
    training: bool,
}
impl MpbnLif {
    pub fn new(channels: usize, cfg: MpbnConfig) -> Result<Self> {
        let base = Neuron::lif(cfg.tau, cfg.decay_input, cfg.neuron)?;
        let norm = Norm::new(
            channels,
            TemporalNormConfig {
                eps: cfg.eps,
                momentum: cfg.momentum,
                ..Default::default()
            },
            true,
        )?;
        if [
            cfg.adaptation_momentum,
            cfg.momentum_decay,
            cfg.min_momentum,
        ]
        .into_iter()
        .any(|v| !(0.0..=1.).contains(&v))
            || cfg.min_momentum > cfg.adaptation_momentum
        {
            return Err(invalid());
        }
        let a = cfg
            .learnable_threshold
            .then(|| Tensor::parameter(vec![0.; channels], [channels]))
            .transpose()?;
        Ok(Self {
            mode: crate::nn::StepMode::BatchFirst,
            base,
            norm,
            cfg,
            a,
            momentum: Tensor::new(vec![cfg.adaptation_momentum], [])?,
            fold: None,
            training: true,
        })
    }
    /// Reparameterize the threshold for positive gains. Train mode then adapts
    /// the statistics, while eval uses fixed statistics. Reapply after loading.
    pub fn fold_threshold(&mut self, normalize_residual: bool, running_stats: bool) -> Result<()> {
        if self
            .norm
            .bn
            .weight
            .data()
            .iter()
            .any(|&v| v <= 0. || !v.is_finite())
        {
            return Err(invalid());
        }
        self.fold = Some((normalize_residual, running_stats));
        self.reset();
        Ok(())
    }
    pub fn unfold_threshold(&mut self) {
        self.fold = None;
        self.reset();
    }
    pub fn reset(&self) {
        self.base.reset()
    }
    pub fn detach_state(&self) {
        self.base.detach_state()
    }
    pub fn voltage(&self) -> Option<Tensor> {
        self.base.voltage()
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        let (spikes, v) = self.multi_step_with_state(x, self.voltage().as_ref())?;
        *self.base.voltage.borrow_mut() = Some(v);
        Ok(spikes)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
    pub fn single_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (y, v) = self.multi_step_with_state(&x.unsqueeze(0)?, initial)?;
        Ok((y.squeeze(Some(0))?, v))
    }
    pub fn multi_step_with_state(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(x, initial, None, false)
    }
    pub fn multi_step_trace(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.run(x, initial, None, true)
    }
    fn run(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
        s: Option<&FunctionalState<'_>>,
        trace: bool,
    ) -> Result<(Tensor, Tensor)> {
        self.run_charge(x, initial, s, trace, None)
    }
    pub(crate) fn run_charge(
        &self,
        x: &Tensor,
        initial: Option<&Tensor>,
        s: Option<&FunctionalState<'_>>,
        trace: bool,
        custom: Option<&dyn super::super::base::Charge>,
    ) -> Result<(Tensor, Tensor)> {
        let c = self.norm.bn.num_features();
        let steps = shape(x, c)?;
        let dtype = x.dtype();
        let cfg = self.cfg.neuron.for_dtype(dtype);
        let mut v = self.base.initial_voltage(&x.shape()[1..], dtype, initial)?;
        let charge = self.base.charge(dtype, None)?;
        let charge_params = s.map(|s| s.child("charge"));
        let mut broadcast = vec![1; v.ndim()];
        broadcast[1] = c;
        let child = s.map(|s| s.child("vbn"));
        let mut stage = self.norm.stage(child.as_ref(), self.training)?;
        let base_threshold = match &self.a {
            None => Tensor::full(&[c], cfg.threshold, dtype)?,
            Some(a) => get(s, "a", a, false)?.exp()?,
        };
        if base_threshold.dtype() != dtype
            || base_threshold
                .data()
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || !finite(&v)
        {
            return Err(invalid());
        }
        let threshold = if self.fold.is_some() {
            base_threshold.detach()
        } else {
            base_threshold
        };
        let adapting = self.training && self.fold.is_some();
        let momentum = get(s, "bn_momentum", &self.momentum, adapting)?;
        let mut rate = momentum.item()?;
        if !(0.0..=1.).contains(&rate) {
            return Err(invalid());
        }
        let mut voltages = Vec::with_capacity(if trace { steps } else { 0 });
        let expanded = threshold.reshape(&broadcast)?;
        let reset_threshold = if self.fold.is_some() {
            expanded.clone()
        } else {
            Tensor::full(&[], cfg.threshold, dtype)?
        };
        let y = super::super::functional::multi_step_forward(x, |frame| {
            let h = if let Some(rule) = custom {
                let h = rule.charge(frame, &v, None, charge_params.as_ref())?;
                if h.shape() != v.shape() || h.dtype() != dtype || !finite(&h) {
                    return Err(invalid());
                }
                h
            } else {
                charge.apply(frame, &v, cfg.reset.resting())?
            };
            let spike;
            let mut u;
            if let Some((residual, running)) = self.fold {
                let gamma = stage.weight.as_ref().ok_or_else(invalid)?;
                let beta = stage.bias.as_ref().ok_or_else(invalid)?;
                if gamma.dtype() != dtype || gamma.data().iter().any(|&v| v <= 0. || !v.is_finite())
                {
                    return Err(invalid());
                }
                let st = stage.stats.as_mut().ok_or_else(invalid)?;
                if adapting && h.numel() / c > 1 {
                    let axes: Vec<isize> = (0..h.ndim() as isize).filter(|&i| i != 1).collect();
                    let sample = h.detach();
                    let mu = sample.mean_dims(&axes, false)?;
                    let var = sample.var_dims(&axes, 1, false)?;
                    if running {
                        st.mean = st.mean.scale(1. - rate)?.add(&mu.scale(rate)?)?;
                        st.var = st.var.scale(1. - rate)?.add(&var.scale(rate)?)?;
                        rate = super::super::storage_scalar(
                            (rate * self.cfg.momentum_decay).max(self.cfg.min_momentum),
                            dtype,
                        );
                    } else {
                        st.mean = mu;
                        st.var = var;
                    }
                }
                let sigma = st.var.add_scalar(self.cfg.eps)?.sqrt()?;
                let folded = threshold
                    .sub(beta)?
                    .mul(&sigma)?
                    .div(gamma)?
                    .add(&st.mean)?
                    .reshape(&broadcast)?;
                if !finite(&folded) {
                    return Err(invalid());
                }
                spike = if let Some(rule) = custom {
                    rule.fire(&h, &folded, cfg)?
                } else {
                    cfg.surrogate.spike(&h.sub(&folded)?)?
                };
                u = h;
                if residual {
                    let normalized = u
                        .sub(&st.mean.reshape(&broadcast)?)?
                        .div(&sigma.reshape(&broadcast)?)?
                        .mul(&gamma.reshape(&broadcast)?)?
                        .add(&beta.reshape(&broadcast)?)?;
                    u = Tensor::where_cond(&u.le(&folded)?, &normalized, &u)?;
                }
            } else {
                u = stage.apply(&h)?;
                spike = if let Some(rule) = custom {
                    rule.fire(&u, &expanded, cfg)?
                } else {
                    cfg.surrogate.spike(&u.sub(&expanded)?)?
                };
            }
            v = if let Some(rule) = custom {
                if spike.shape() != v.shape() || spike.dtype() != dtype || !finite(&spike) {
                    return Err(invalid());
                }
                let next = rule.reset_voltage(&u, &spike, &reset_threshold, cfg)?;
                if next.shape() != v.shape() || next.dtype() != dtype {
                    return Err(invalid());
                }
                next
            } else {
                let g = if cfg.detach_reset {
                    spike.detach()
                } else {
                    spike.clone()
                };
                match cfg.reset {
                    Reset::Hard(r) => u.mul(&g.neg()?.add_scalar(1.)?)?.add(&g.scale(r)?)?,
                    Reset::Soft if self.fold.is_some() => {
                        u.sub(&g.mul(&threshold.reshape(&broadcast)?)?)?
                    }
                    Reset::Soft => u.sub(&g.scale(cfg.threshold)?)?,
                }
            };
            if !finite(&v) {
                return Err(invalid());
            }
            if trace {
                voltages.push(v.clone())
            }
            Ok(spike)
        })?;
        if trace {
            v = Tensor::stack(&voltages, 0)?
        }
        stage.check()?;
        stage.commit()?;
        if adapting {
            momentum.assign(&[rate])?
        }
        Ok((y, v))
    }
}
impl Module for MpbnLif {
    sequence_module!(0);

    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|p| p.1).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut list = self.norm.names("vbn.", false);
        if let Some(a) = &self.a {
            list.push(("a".into(), a.clone()));
        }
        list
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut list = self.norm.names("vbn.", true);
        list.push(("bn_momentum".into(), self.momentum.clone()));
        list
    }
    fn train(&mut self) {
        self.training = true
    }
    fn eval(&mut self) {
        self.training = false
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl MpbnLif {
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        Ok(self.run(x, None, state, false)?.0)
    }
}
impl crate::nn::TemporalMemory for MpbnLif {
    fn reset_memory(&self) {
        self.reset();
    }
    fn detach_memory(&self) -> Result<()> {
        self.detach_state();
        Ok(())
    }
    fn memory_slots(&self) -> Result<Vec<crate::nn::MemorySlot<'_>>> {
        self.base.memory_slots()
    }
}
