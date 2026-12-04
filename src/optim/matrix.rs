//! Matrix optimizers integrated with the ordinary optimizer/state protocol.
//!
//! F32/F64 trainable nonempty leaves only. Muon follows the CPU BF16
//! Newton--Schulz iteration; it does not compute an exact polar decomposition.
//! Rounding/reduction order can differ from native fused kernels. Momentum
//! cycling is not registered, while ordinary group LR schedulers are supported.
use super::*;
use crate::DType;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MuonLrAdjustment {
    #[default]
    Original,
    MatchRmsAdamw,
    SpectralUnclamped,
}
#[derive(Clone, Debug)]
pub struct MuonConfig {
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_coefficients: [f64; 3],
    pub ns_steps: usize,
    pub epsilon: f64,
    pub adjust_lr: MuonLrAdjustment,
}
impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            weight_decay: 0.1,
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: [3.4445, -4.775, 2.0315],
            ns_steps: 5,
            epsilon: 1e-7,
            adjust_lr: MuonLrAdjustment::Original,
        }
    }
}
impl MuonConfig {
    fn vector(&self) -> Vec<f64> {
        vec![
            self.momentum,
            f64::from(self.nesterov),
            self.ns_coefficients[0],
            self.ns_coefficients[1],
            self.ns_coefficients[2],
            self.ns_steps as f64,
            self.epsilon,
            match self.adjust_lr {
                MuonLrAdjustment::Original => 0.,
                MuonLrAdjustment::MatchRmsAdamw => 1.,
                MuonLrAdjustment::SpectralUnclamped => 2.,
            },
        ]
    }
}
#[derive(Clone, Debug)]
pub struct AdafactorConfig {
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub beta2_decay: f64,
    pub epsilon1: Option<f64>,
    pub epsilon2: f64,
    pub clip_threshold: f64,
}
impl Default for AdafactorConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            weight_decay: 0.,
            beta2_decay: -0.8,
            epsilon1: None,
            epsilon2: 1e-3,
            clip_threshold: 1.,
        }
    }
}
impl AdafactorConfig {
    fn vector(&self) -> Vec<f64> {
        vec![
            self.beta2_decay,
            self.epsilon1.unwrap_or(-1.),
            self.epsilon2,
            self.clip_threshold,
        ]
    }
}

fn config(kind: OptimizerKind, c: &[f64]) -> Result<()> {
    if c.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite matrix optimizer configuration"));
    }
    match kind {
        OptimizerKind::Muon if c.len() == 8 => {
            if !(0.0..=1.0).contains(&c[0]) {
                return Err(invalid("Muon momentum must lie in [0,1]"));
            }
            flag(c[1])?;
            positive(c[6], "Muon epsilon")?;
            if c[5] < 0. || c[5] >= 100. || c[5].fract() != 0. || ![0., 1., 2.].contains(&c[7]) {
                return Err(invalid(
                    "Muon needs 0..99 NS steps and a registered LR adjustment",
                ));
            }
            let eps = bf16(vec![c[6]])?[0];
            if !eps.is_finite() || eps <= 0. {
                return Err(invalid("Muon epsilon must remain positive finite in BF16"));
            }
        }
        OptimizerKind::Adafactor if c.len() == 4 => {
            if c[0] > 0. || (c[1] < 0. && c[1] != -1.) || c[2] < 0. || c[3] < 1. {
                return Err(invalid(
                    "invalid Adafactor decay/epsilon/clipping configuration",
                ));
            }
        }
        _ => {
            return Err(invalid(
                "invalid matrix optimizer kind/configuration length",
            ));
        }
    }
    Ok(())
}
fn check_parameters(parameters: &[Tensor], kind: OptimizerKind) -> Result<()> {
    let mut storages = std::collections::HashMap::<usize, Vec<&Tensor>>::new();
    for p in parameters {
        if !p.is_leaf()
            || !p.requires_grad()
            || p.numel() == 0
            || !matches!(p.dtype(), DType::F32 | DType::F64)
            || (kind == OptimizerKind::Muon && p.ndim() != 2)
        {
            return Err(invalid(
                "matrix optimizers require nonempty F32/F64 leaves; Muon requires rank two",
            ));
        }
        storages.entry(p.storage_id()).or_default().push(p);
    }
    for group in storages.values().filter(|g| g.len() > 1) {
        let mut positions = HashSet::new();
        for p in group {
            for i in 0..p.numel() {
                if !positions.insert(p.storage_position(i)) {
                    return Err(invalid("optimizer parameters overlap in storage"));
                }
            }
        }
    }
    Ok(())
}
fn lengths(p: &Tensor, kind: OptimizerKind) -> (usize, usize, usize) {
    if kind == OptimizerKind::Muon {
        return (p.numel(), 0, 0);
    }
    let s = p.shape();
    if s.len() < 2 {
        (0, 0, p.numel())
    } else {
        let m = s[s.len() - 2];
        let n = s[s.len() - 1];
        let batches = p.numel() / m / n;
        (batches * m, batches * n, 0)
    }
}
fn round(x: f64, dtype: DType) -> f64 {
    if dtype == DType::F32 {
        f64::from(x as f32)
    } else {
        x
    }
}
fn bf16(values: Vec<f64>) -> Result<Vec<f64>> {
    let n = values.len();
    Ok(Tensor::new_with_dtype(values, vec![n], DType::BF16)?.data())
}
fn rms(v: &[f64]) -> f64 {
    let max = v.iter().map(|v| v.abs()).fold(0., f64::max);
    if max == 0. {
        0.
    } else {
        max * (v.iter().map(|v| (v / max).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
    }
}
fn norm(v: &[f64], dtype: DType) -> f64 {
    round(rms(v) * (v.len() as f64).sqrt(), dtype)
}

#[derive(Debug)]
struct MatrixEngine {
    parameters: Vec<Tensor>,
    state: OptimizerState,
}
impl MatrixEngine {
    fn new(groups: Vec<ParameterGroup>, kind: OptimizerKind, c: Vec<f64>) -> Result<Self> {
        config(kind, &c)?;
        if groups.is_empty() {
            return Err(invalid("optimizer needs parameter groups"));
        }
        let mut out = Self {
            parameters: vec![],
            state: OptimizerState {
                kind,
                step: 0,
                parameter_steps: vec![],
                learning_rate: groups[0].learning_rate,
                config: c,
                parameter_shapes: vec![],
                first_moments: vec![],
                second_moments: vec![],
                extra_moments: vec![],
                param_groups: vec![],
            },
        };
        for group in groups {
            out.add_group(group)?;
        }
        Ok(out)
    }
    fn add_group(&mut self, group: ParameterGroup) -> Result<()> {
        nonnegative(group.learning_rate, "learning rate")?;
        nonnegative(group.weight_decay, "weight decay")?;
        let p = prepare(group.parameters)?;
        if p.iter()
            .any(|p| self.parameters.iter().any(|q| p.id() == q.id()))
        {
            return Err(invalid("parameter occurs in multiple groups"));
        }
        let mut combined = self.parameters.clone();
        combined.extend(p.iter().cloned());
        check_parameters(&combined, self.state.kind)?;
        let start = self.parameters.len();
        for p in &p {
            let (a, b, c) = lengths(p, self.state.kind);
            self.state.parameter_shapes.push(p.shape());
            self.state.parameter_steps.push(0);
            self.state.first_moments.push(vec![0.; a]);
            self.state.second_moments.push(vec![0.; b]);
            self.state.extra_moments.push(vec![0.; c]);
        }
        self.parameters = combined;
        self.state.param_groups.push(ParameterGroupState {
            parameter_indices: (start..self.parameters.len()).collect(),
            learning_rate: group.learning_rate,
            weight_decay: group.weight_decay,
        });
        Ok(())
    }
    fn validate(&self, s: &OptimizerState) -> Result<()> {
        if s.kind != self.state.kind
            || s.parameter_shapes
                != self
                    .parameters
                    .iter()
                    .map(Tensor::shape)
                    .collect::<Vec<_>>()
        {
            return Err(invalid("matrix optimizer kind/parameter shapes mismatch"));
        }
        config(s.kind, &s.config)?;
        check_parameters(&self.parameters, s.kind)?;
        nonnegative(s.learning_rate, "learning rate")?;
        let n = self.parameters.len();
        if s.parameter_steps.len() != n
            || s.first_moments.len() != n
            || s.second_moments.len() != n
            || s.extra_moments.len() != n
            || s.param_groups.is_empty()
        {
            return Err(invalid("invalid matrix optimizer state lengths"));
        }
        let mut seen = HashSet::new();
        for group in &s.param_groups {
            nonnegative(group.learning_rate, "group learning rate")?;
            nonnegative(group.weight_decay, "group weight decay")?;
            if group.parameter_indices.is_empty()
                || group
                    .parameter_indices
                    .iter()
                    .any(|&i| i >= n || !seen.insert(i))
            {
                return Err(invalid("invalid group membership"));
            }
        }
        if seen.len() != n || s.learning_rate != s.param_groups[0].learning_rate {
            return Err(invalid("incomplete groups or inconsistent learning rate"));
        }
        for (i, p) in self.parameters.iter().enumerate() {
            let (a, b, c) = lengths(p, s.kind);
            let all = s.first_moments[i]
                .iter()
                .chain(&s.second_moments[i])
                .chain(&s.extra_moments[i]);
            if (
                s.first_moments[i].len(),
                s.second_moments[i].len(),
                s.extra_moments[i].len(),
            ) != (a, b, c)
                || s.parameter_steps[i] > s.step
                || all.clone().any(|v| !v.is_finite())
                || all.clone().any(|&v| !p.dtype().can_represent_finite(v))
                || (s.kind == OptimizerKind::Adafactor && all.clone().any(|v| *v < 0.))
                || (s.parameter_steps[i] == 0 && all.clone().any(|v| *v != 0.))
            {
                return Err(invalid("invalid factored moments or counters"));
            }
        }
        Ok(())
    }
    fn set_lr(&mut self, lr: f64) -> Result<()> {
        nonnegative(lr, "learning rate")?;
        for g in &mut self.state.param_groups {
            g.learning_rate = lr;
        }
        self.state.learning_rate = lr;
        Ok(())
    }
    fn set_group_lr(&mut self, index: usize, lr: f64) -> Result<()> {
        nonnegative(lr, "learning rate")?;
        self.state
            .param_groups
            .get_mut(index)
            .ok_or_else(|| invalid("group index out of range"))?
            .learning_rate = lr;
        if index == 0 {
            self.state.learning_rate = lr;
        }
        Ok(())
    }
    fn rates(&self, rates: &[f64], momentums: Option<&[f64]>) -> Result<()> {
        if momentums.is_some()
            || rates.len() != self.state.param_groups.len()
            || rates.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(invalid("unsupported momentum cycling or invalid group LR"));
        }
        Ok(())
    }
    fn step(&mut self) -> Result<()> {
        check_parameters(&self.parameters, self.state.kind)?;
        let gradients = checked_gradients(&self.parameters)?;
        let mut s = self.state.clone();
        s.step = increment(s.step)?;
        let mut candidates = Vec::new();
        let mut targets = Vec::new();
        for group in &s.param_groups {
            for &i in &group.parameter_indices {
                let Some(g) = &gradients[i] else {
                    continue;
                };
                s.parameter_steps[i] = increment(s.parameter_steps[i])?;
                let p = &self.parameters[i];
                let updated = if s.kind == OptimizerKind::Muon {
                    muon(p, g, &mut s.first_moments[i], &s.config, group)?
                } else {
                    adafactor(
                        p,
                        g,
                        &mut s.first_moments[i],
                        &mut s.second_moments[i],
                        &mut s.extra_moments[i],
                        s.parameter_steps[i],
                        &s.config,
                        group,
                    )?
                };
                if updated.iter().any(|&v| !p.dtype().can_represent_finite(v)) {
                    return Err(invalid("optimizer update exceeds parameter dtype"));
                }
                let name = i.to_string();
                targets.push((name.clone(), p.clone()));
                candidates.push((name, Tensor::new_with_dtype(updated, p.shape(), p.dtype())?));
            }
        }
        if s.first_moments
            .iter()
            .chain(&s.second_moments)
            .chain(&s.extra_moments)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite matrix optimizer state"));
        }
        crate::checkpoint::restore_named_tensors(&targets, &candidates)?;
        self.state = s;
        Ok(())
    }
}

fn muon(
    p: &Tensor,
    g: &[f64],
    momentum: &mut [f64],
    c: &[f64],
    group: &ParameterGroupState,
) -> Result<Vec<f64>> {
    let dtype = p.dtype();
    let beta = c[0];
    let mut direction = Vec::with_capacity(g.len());
    for (b, &g) in momentum.iter_mut().zip(g) {
        *b = round(*b + (g - *b) * (1. - beta), dtype);
        direction.push(round(
            if c[1] == 1. { g + (*b - g) * beta } else { *b },
            dtype,
        ));
    }
    let shape = p.shape();
    let (m, n) = (shape[0], shape[1]);
    let mut x = bf16(direction)?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("Muon gradient exceeds BF16 iteration range"));
    }
    let (r, k) = if m > n {
        let mut t = vec![0.; x.len()];
        for i in 0..m {
            for j in 0..n {
                t[j * m + i] = x[i * n + j];
            }
        }
        x = t;
        (n, m)
    } else {
        (m, n)
    };
    let norm = bf16(vec![rms(&x) * (x.len() as f64).sqrt()])?[0];
    let eps = bf16(vec![c[6]])?[0];
    let denom = norm.max(eps);
    x = bf16(x.iter().map(|v| v / denom).collect())?;
    for _ in 0..c[5] as usize {
        let mut gram = vec![0.; r * r];
        for i in 0..r {
            for j in 0..r {
                gram[i * r + j] = (0..k).map(|d| x[i * k + d] * x[j * k + d]).sum();
            }
        }
        gram = bf16(gram)?;
        let mut polynomial = vec![0.; r * r];
        for i in 0..r {
            for j in 0..r {
                polynomial[i * r + j] = c[3] * gram[i * r + j]
                    + c[4]
                        * (0..r)
                            .map(|d| gram[i * r + d] * gram[d * r + j])
                            .sum::<f64>();
            }
        }
        polynomial = bf16(polynomial)?;
        let mut next = vec![0.; x.len()];
        for i in 0..r {
            for j in 0..k {
                next[i * k + j] = c[2] * x[i * k + j]
                    + (0..r)
                        .map(|d| polynomial[i * r + d] * x[d * k + j])
                        .sum::<f64>();
            }
        }
        x = bf16(next)?;
    }
    if m > n {
        let mut t = vec![0.; x.len()];
        for i in 0..m {
            for j in 0..n {
                t[i * n + j] = x[j * m + i];
            }
        }
        x = t;
    }
    let factor = match c[7] {
        0. => (m as f64 / n as f64).max(1.).sqrt(),
        1. => 0.2 * (m.max(n) as f64).sqrt(),
        _ => (m as f64 / n as f64).sqrt(),
    };
    Ok(p.data()
        .iter()
        .zip(x)
        .map(|(&p, update)| {
            round(
                round(p * (1. - group.learning_rate * group.weight_decay), dtype)
                    - group.learning_rate * factor * update,
                dtype,
            )
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn adafactor(
    p: &Tensor,
    g: &[f64],
    rows: &mut [f64],
    cols: &mut [f64],
    variance: &mut [f64],
    step: u64,
    c: &[f64],
    group: &ParameterGroupState,
) -> Result<Vec<f64>> {
    let dtype = p.dtype();
    let one_minus_beta = (step as f64).powf(c[0]);
    let eps = c[1];
    let eps = if eps == -1. {
        if dtype == DType::F32 {
            f64::from(f32::EPSILON)
        } else {
            f64::EPSILON
        }
    } else {
        eps
    };
    let values = p.data();
    let alpha = (norm(&values, dtype) / (values.len() as f64).sqrt()).max(c[2])
        * group.learning_rate.min(1. / (step as f64).sqrt());
    let shape = p.shape();
    let mut estimate = vec![0.; g.len()];
    if shape.len() >= 2 {
        let m = shape[shape.len() - 2];
        let n = shape[shape.len() - 1];
        let batches = g.len() / m / n;
        for b in 0..batches {
            for i in 0..m {
                let v = &g[(b * m + i) * n..(b * m + i + 1) * n];
                let mean = round(round(norm(v, dtype).powi(2), dtype) / n as f64, dtype);
                let slot = &mut rows[b * m + i];
                *slot = round(*slot + (mean - *slot) * one_minus_beta, dtype);
            }
            for j in 0..n {
                let v = (0..m).map(|i| g[(b * m + i) * n + j]).collect::<Vec<_>>();
                let mean = round(round(norm(&v, dtype).powi(2), dtype) / m as f64, dtype);
                let slot = &mut cols[b * n + j];
                *slot = round(*slot + (mean - *slot) * one_minus_beta, dtype);
            }
            let row_mean = round(
                rows[b * m..(b + 1) * m].iter().sum::<f64>() / m as f64,
                dtype,
            )
            .max(eps);
            for i in 0..m {
                for j in 0..n {
                    estimate[(b * m + i) * n + j] = round(
                        round(rows[b * m + i] * cols[b * n + j], dtype) / row_mean,
                        dtype,
                    );
                }
            }
        }
    } else {
        for ((e, v), &g) in estimate.iter_mut().zip(variance).zip(g) {
            let square = round(g * g, dtype);
            *v = round(*v + (square - *v) * one_minus_beta, dtype);
            *e = *v;
        }
    }
    let lower = round(eps * eps, dtype);
    let update = estimate
        .iter()
        .zip(g)
        .map(|(&v, &g)| round(round(1. / v.max(lower).sqrt(), dtype) * g, dtype))
        .collect::<Vec<_>>();
    let denominator = (norm(&update, dtype) / ((update.len() as f64).sqrt() * c[3])).max(1.);
    Ok(values
        .iter()
        .zip(update)
        .map(|(&p, u)| {
            round(
                round(p * (1. - group.learning_rate * group.weight_decay), dtype)
                    - u * (alpha / denominator),
                dtype,
            )
        })
        .collect())
}

#[derive(Debug)]
pub struct Muon {
    inner: MatrixEngine,
}
impl Muon {
    pub fn new(parameters: Vec<Tensor>, learning_rate: f64) -> Result<Self> {
        Self::with_config(
            parameters,
            MuonConfig {
                learning_rate,
                ..Default::default()
            },
        )
    }
    pub fn with_config(parameters: Vec<Tensor>, c: MuonConfig) -> Result<Self> {
        Self::with_groups(
            vec![ParameterGroup::new(
                parameters,
                c.learning_rate,
                c.weight_decay,
            )?],
            c,
        )
    }
    pub fn with_groups(groups: Vec<ParameterGroup>, c: MuonConfig) -> Result<Self> {
        Ok(Self {
            inner: MatrixEngine::new(groups, OptimizerKind::Muon, c.vector())?,
        })
    }
}
#[derive(Debug)]
pub struct Adafactor {
    inner: MatrixEngine,
}
impl Adafactor {
    pub fn new(parameters: Vec<Tensor>, learning_rate: f64) -> Result<Self> {
        Self::with_config(
            parameters,
            AdafactorConfig {
                learning_rate,
                ..Default::default()
            },
        )
    }
    pub fn with_config(parameters: Vec<Tensor>, c: AdafactorConfig) -> Result<Self> {
        Self::with_groups(
            vec![ParameterGroup::new(
                parameters,
                c.learning_rate,
                c.weight_decay,
            )?],
            c,
        )
    }
    pub fn with_groups(groups: Vec<ParameterGroup>, c: AdafactorConfig) -> Result<Self> {
        Ok(Self {
            inner: MatrixEngine::new(groups, OptimizerKind::Adafactor, c.vector())?,
        })
    }
}
macro_rules! optimizer {
    ($name:ident) => {
        impl Optimizer for $name {
            fn parameters(&self) -> &[Tensor] {
                &self.inner.parameters
            }
            fn step(&mut self) -> Result<()> {
                self.inner.step()
            }
            fn learning_rate(&self) -> f64 {
                self.inner.state.learning_rate
            }
            fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
                self.inner.set_lr(lr)
            }
            fn state_dict(&self) -> OptimizerState {
                self.inner.state.clone()
            }
            fn load_state_dict(&mut self, s: &OptimizerState) -> Result<()> {
                self.inner.validate(s)?;
                self.inner.state = s.clone();
                Ok(())
            }
            fn parameter_groups(&self) -> Vec<ParameterGroupState> {
                self.inner.state.param_groups.clone()
            }
            fn set_group_learning_rate(&mut self, index: usize, lr: f64) -> Result<()> {
                self.inner.set_group_lr(index, lr)
            }
            fn add_param_group(&mut self, g: ParameterGroup) -> Result<()> {
                self.inner.add_group(g)
            }
            fn validate_group_hyperparameters(
                &self,
                rates: &[f64],
                momentums: Option<&[f64]>,
            ) -> Result<()> {
                self.inner.rates(rates, momentums)
            }
            fn apply_group_hyperparameters(
                &mut self,
                rates: &[f64],
                momentums: Option<&[f64]>,
            ) -> Result<()> {
                self.inner.rates(rates, momentums)?;
                for (g, &lr) in self.inner.state.param_groups.iter_mut().zip(rates) {
                    g.learning_rate = lr;
                }
                self.inner.state.learning_rate = rates[0];
                Ok(())
            }
        }
    };
}
optimizer!(Muon);
optimizer!(Adafactor);
