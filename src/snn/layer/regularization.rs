use super::*;

/// A separate mask per batch example, shared across all its frames.
#[derive(Debug)]
pub struct Dropout {
    mode: StepMode,
    dropout: nn::Dropout,
    channel: bool,
    mask: RefCell<Option<Tensor>>,
}
impl Dropout {
    pub fn probability(&self) -> f64 {
        self.dropout.probability()
    }
    pub fn is_channelwise(&self) -> bool {
        self.channel
    }
    pub fn new(probability: f64, seed: u64) -> Result<Self> {
        if probability >= 1. {
            return Err(invalid(
                "temporal dropout probability must be less than one",
            ));
        }
        Ok(Self {
            dropout: nn::Dropout::new(probability, seed)?,
            channel: false,
            mode: StepMode::BatchFirst,
            mask: RefCell::new(None),
        })
    }
    pub fn channel(probability: f64, seed: u64) -> Result<Self> {
        let mut layer = Self::new(probability, seed)?;
        layer.channel = true;
        Ok(layer)
    }
    pub fn reset(&self) {
        self.mask.replace(None);
    }
    pub fn mask(&self) -> Option<Tensor> {
        self.mask.borrow().as_ref().map(Tensor::copy)
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None, true)
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>, stream: bool) -> Result<Tensor> {
        let dims = sequence(x)?;
        if !x.dtype().is_floating() || (self.channel && dims.len() < 3) {
            return Err(shape(
                "dropout requires floating frames and channel masks require a feature axis",
            ));
        }
        if !self.is_training() {
            return Ok(x.clone());
        }
        let mut mask_shape = dims[1..].to_vec();
        if self.channel {
            mask_shape[2..].fill(1);
        }
        if stream && let Some(mask) = &*self.mask.borrow() {
            same_frame(mask, &mask_shape, x.dtype())?;
            return x.mul(mask);
        }
        let mask = apply(
            &self.dropout,
            &Tensor::full(&mask_shape, 1., x.dtype())?,
            state,
        )?;
        let y = x.mul(&mask)?;
        if stream {
            self.mask.replace(Some(mask));
        }
        Ok(y)
    }
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.run(x, state, false)
    }
}
impl Module for Dropout {
    sequence_module!(0);
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn train(&mut self) {
        self.dropout.train();
        self.reset();
    }
    fn eval(&mut self) {
        self.dropout.eval();
        self.reset();
    }
    fn is_training(&self) -> bool {
        self.dropout.is_training()
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.dropout.rng_states()
    }
    fn load_rng_states(&self, s: &[(String, RngState)]) -> Result<()> {
        self.dropout.load_rng_states(s)?;
        self.reset();
        Ok(())
    }
}

/// Bernoulli connection masks by batch example. Evaluation uses Gaussian Monte Carlo
/// integration of the activation, or the exact linear mean when no activation is used.
#[derive(Debug)]
pub struct DropConnectLinear {
    mode: StepMode,
    pub linear: nn::Linear,
    p: f64,
    invariant: bool,
    samples: usize,
    relu: bool,
    training: bool,
    rng: RefCell<Rng>,
    masks: RefCell<Option<(Tensor, Option<Tensor>)>>,
}
impl DropConnectLinear {
    pub fn new(
        input: usize,
        out: usize,
        bias: bool,
        p: f64,
        invariant: bool,
        seed: u64,
    ) -> Result<Self> {
        if !(0. ..1.).contains(&p) {
            return Err(invalid("dropconnect probability must be in [0,1)"));
        }
        let mut rng = Rng::new(seed);
        let linear = nn::Linear::new(input, out, bias, &mut rng)?;
        Ok(Self {
            linear,
            p,
            invariant,
            samples: 1024,
            relu: true,
            training: true,
            rng: RefCell::new(rng),
            mode: StepMode::BatchFirst,
            masks: RefCell::new(None),
        })
    }
    pub fn with_samples(mut self, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(invalid("dropconnect requires positive sample count"));
        }
        self.samples = n;
        Ok(self)
    }
    pub fn with_relu(mut self, enabled: bool) -> Self {
        self.relu = enabled;
        self
    }
    pub fn reset(&self) {
        self.masks.replace(None);
    }
    pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
        self.multi_step(&x.unsqueeze(0)?)?.squeeze(Some(0))
    }
    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        self.run(&x.transpose(0, 1)?, None, true)?.transpose(0, 1)
    }
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>, stream: bool) -> Result<Tensor> {
        let dims = sequence(x)?;
        let [batch, time, input] = dims.as_slice() else {
            return Err(shape("dropconnect requires [batch,time,features]"));
        };
        if *input != self.linear.in_features() || !x.dtype().is_floating() {
            return Err(shape("invalid dropconnect input"));
        }
        let out = self.linear.out_features();
        let (weight, bias) = if let Some(s) = state {
            (
                s.get("weight")?,
                self.linear
                    .bias
                    .as_ref()
                    .map(|_| s.get("bias"))
                    .transpose()?,
            )
        } else {
            (&self.linear.weight, self.linear.bias.as_ref())
        };
        if x.dtype() != weight.dtype() || bias.is_some_and(|b| b.dtype() != x.dtype()) {
            return Err(invalid("dropconnect dtype mismatch"));
        }
        let activate = |v: Tensor| if self.relu { v.relu() } else { Ok(v) };
        if self.p == 0. {
            return activate(apply(&self.linear, x, state)?);
        }
        let run = |rng: &mut Rng| -> Result<Tensor> {
            if !self.training {
                let mu = apply(&self.linear, x, state)?.scale(1. - self.p)?;
                let b2 = bias.map(Tensor::square).transpose()?;
                let variance = crate::func::linear(&x.square()?, &weight.square()?, b2.as_ref())?
                    .scale(self.p * (1. - self.p))?;
                let mut values = mu.data();
                let track =
                    crate::is_grad_enabled() && (mu.requires_grad() || variance.requires_grad());
                let mut dm = Vec::new();
                let mut dv = Vec::new();
                for (m, v) in values.iter_mut().zip(variance.data()) {
                    if !v.is_finite() || v < 0. || !m.is_finite() {
                        return Err(invalid("nonfinite dropconnect moments"));
                    }
                    let sigma = v.sqrt();
                    let mut total = 0.;
                    let mut count = 0.;
                    let mut noise = 0.;
                    for _ in 0..self.samples {
                        let z = rng.normal();
                        let sample = *m + sigma * z;
                        total += sample.max(0.);
                        if track && sample > 0. {
                            count += 1.;
                            noise += z;
                        }
                    }
                    *m = total / self.samples as f64;
                    if track {
                        dm.push(count / self.samples as f64);
                        dv.push(if sigma == 0. {
                            0.
                        } else {
                            noise / self.samples as f64 * 0.5 / sigma
                        });
                    }
                }
                if track {
                    // Only active counts and their normal sums are needed to replay the VJP.
                    let var = variance.clone();
                    let mean_slope = Tensor::new(dm.clone(), mu.shape())?;
                    let mut coeff = Vec::with_capacity(dv.len());
                    let mut guard = Vec::with_capacity(dv.len());
                    for (&s, v) in dv.iter().zip(var.data()) {
                        coeff.push(s * v.sqrt());
                        guard.push(f64::from(v == 0.));
                    }
                    let coeff = Tensor::new(coeff, mu.shape())?;
                    let guard = Tensor::new(guard, mu.shape())?;
                    return Tensor::operation_with_graph(
                        values,
                        mu.shape(),
                        vec![mu, variance],
                        move |g| {
                            Ok(vec![
                                g.iter().zip(&dm).map(|(x, y)| x * y).collect(),
                                g.iter().zip(&dv).map(|(x, y)| x * y).collect(),
                            ])
                        },
                        move |g| {
                            let sigma = var.to_dtype(DType::F64)?.add(&guard)?.sqrt()?;
                            Ok(vec![
                                g.mul(&mean_slope)?.to_dtype(g.dtype())?,
                                g.mul(&coeff)?.div(&sigma)?.to_dtype(g.dtype())?,
                            ])
                        },
                    );
                }
                return Tensor::new_with_dtype(values, mu.shape(), mu.dtype());
            }
            let rows = if self.invariant { *batch } else { batch * time };
            let mut draw = |s: &[usize]| -> Result<Tensor> {
                let n = s
                    .iter()
                    .try_fold(1usize, |v, &a| v.checked_mul(a))
                    .ok_or_else(|| shape("connection mask size overflow"))?;
                let mut data = Vec::new();
                data.try_reserve_exact(n)
                    .map_err(|_| shape("connection mask exceeds available memory"))?;
                data.extend((0..n).map(|_| f64::from(rng.uniform() >= self.p)));
                Tensor::new_with_dtype(data, s.to_vec(), x.dtype())
            };
            let cache = self.invariant && stream;
            let (wm, bm) = if cache && let Some(masks) = self.masks.borrow().clone() {
                same_frame(&masks.0, &[rows, out, *input], x.dtype())?;
                masks
            } else {
                (
                    draw(&[rows, out, *input])?,
                    bias.map(|_| draw(&[rows, 1, out])).transpose()?,
                )
            };
            let input = x.reshape(&[rows, batch * time / rows, *input])?;
            let mut y = input.bmm(&wm.mul(weight)?.transpose(1, 2)?)?;
            if let (Some(b), Some(mask)) = (bias, &bm) {
                y = y.add(&mask.mul(b)?)?;
            }
            let output = activate(y.reshape(&[*batch, *time, out])?)?;
            if cache {
                self.masks.replace(Some((wm, bm)));
            }
            Ok(output)
        };
        if !self.training && !self.relu {
            return apply(&self.linear, x, state)?.scale(1. - self.p);
        }
        if let Some(s) = state {
            s.with_rng("rng", run)
        } else {
            let mut next = self.rng.borrow().clone();
            let y = run(&mut next)?;
            self.rng.replace(next);
            Ok(y)
        }
    }
    fn fresh(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        self.run(x, state, false)
    }
}
impl Module for DropConnectLinear {
    sequence_module!(1);
    fn parameters(&self) -> Vec<Tensor> {
        self.linear.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.linear.named_parameters()
    }
    fn train(&mut self) {
        self.training = true;
        self.reset();
    }
    fn eval(&mut self) {
        self.training = false;
        self.reset();
    }
    fn is_training(&self) -> bool {
        self.training
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        vec![("rng".into(), self.rng.borrow().snapshot())]
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.validate_rng_states(states)?;
        self.rng.borrow_mut().restore(&states[0].1)?;
        self.reset();
        Ok(())
    }
}

impl nn::TemporalMemory for Dropout {
    fn reset_memory(&self) {
        self.reset();
    }
    fn memory_slots(&self) -> Result<Vec<nn::MemorySlot<'_>>> {
        Ok(vec![nn::MemorySlot::from_cell("mask", &self.mask)])
    }
}
impl nn::TemporalMemory for DropConnectLinear {
    fn reset_memory(&self) {
        self.reset();
    }
    fn memory_slots(&self) -> Result<Vec<nn::MemorySlot<'_>>> {
        Ok(vec![nn::MemorySlot::from_cell("masks", &self.masks)])
    }
}
