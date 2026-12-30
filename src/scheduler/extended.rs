//! Serializable schedules with immutable, recursively encoded configuration.
use super::*;

/// Interpolation used by OneCycle. Cosine is the default PyTorch strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnealStrategy {
    Cosine,
    Linear,
}

/// OneCycle learning-rate configuration. Momentum cycling is deliberately not
/// included: this schedule changes learning rates only (`cycle_momentum=false`).
#[derive(Clone, Copy, Debug)]
pub struct OneCycleConfig {
    pub total_steps: u64,
    pub pct_start: f64,
    pub anneal_strategy: AnnealStrategy,
    pub div_factor: f64,
    pub final_div_factor: f64,
    pub three_phase: bool,
}
impl OneCycleConfig {
    pub fn new(total_steps: u64) -> Self {
        Self {
            total_steps,
            pct_start: 0.3,
            anneal_strategy: AnnealStrategy::Cosine,
            div_factor: 25.0,
            final_div_factor: 10_000.0,
            three_phase: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum CyclicMode {
    Triangular,
    Triangular2,
    ExpRange { gamma: f64 },
}
/// Cyclic learning rates, without momentum cycling or nonserializable callbacks.
#[derive(Clone, Copy, Debug)]
pub struct CyclicConfig {
    pub step_size_up: u64,
    pub step_size_down: u64,
    pub mode: CyclicMode,
}
impl CyclicConfig {
    pub fn new(step_size_up: u64) -> Self {
        Self {
            step_size_up,
            step_size_down: step_size_up,
            mode: CyclicMode::Triangular,
        }
    }
}

fn bad(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
// Configuration counters use exact f64 integers in the existing checkpoint
// representation. Runtime steps continue to be encoded as full u64 integers.
fn exact_integer(v: f64, positive: bool) -> bool {
    v.is_finite()
        && v >= if positive { 1.0 } else { 0.0 }
        && v <= 9_007_199_254_740_991.0
        && v.fract() == 0.0
}
fn scalar_groups(value: f64, count: usize) -> Vec<f64> {
    vec![value; count]
}

impl LrScheduler {
    /// Linear multiplicative factors, initialized at `start_factor`.
    /// Call `apply` once before the first optimizer update.
    pub fn linear(
        optimizer: &impl ScheduleRates,
        start_factor: f64,
        end_factor: f64,
        total_iters: u64,
    ) -> Result<Self> {
        Self::new_initialized(
            optimizer,
            SchedulerKind::Linear,
            vec![start_factor, end_factor, total_iters as f64],
        )
    }
    pub fn polynomial(
        optimizer: &impl ScheduleRates,
        total_iters: u64,
        power: f64,
    ) -> Result<Self> {
        Self::new_initialized(
            optimizer,
            SchedulerKind::Polynomial,
            vec![total_iters as f64, power],
        )
    }
    pub fn constant(optimizer: &impl ScheduleRates, factor: f64, total_iters: u64) -> Result<Self> {
        Self::new_initialized(
            optimizer,
            SchedulerKind::Constant,
            vec![factor, total_iters as f64],
        )
    }
    /// Warm restarts at integer scheduling intervals. Fractional epoch stepping
    /// is not represented by this API; call once per chosen scheduling interval.
    pub fn cosine_warm_restarts(
        optimizer: &impl ScheduleRates,
        t_0: u64,
        t_mult: u64,
        eta_min: f64,
    ) -> Result<Self> {
        Self::new_initialized(
            optimizer,
            SchedulerKind::CosineWarmRestarts,
            vec![t_0 as f64, t_mult as f64, eta_min],
        )
    }
    pub fn one_cycle(
        optimizer: &impl ScheduleRates,
        max_lr: f64,
        config: OneCycleConfig,
    ) -> Result<Self> {
        Self::one_cycle_groups(
            optimizer,
            &scalar_groups(max_lr, optimizer.schedule_rates().len()),
            config,
        )
    }
    /// OneCycle with a maximum rate per group. Apply initial rates before the
    /// first optimizer update, then advance after each update. The generic
    /// trainer's default scheduler interval is an epoch, not an optimizer step.
    pub fn one_cycle_groups(
        optimizer: &impl ScheduleRates,
        max_lrs: &[f64],
        config: OneCycleConfig,
    ) -> Result<Self> {
        let mut values = vec![
            config.total_steps as f64,
            config.pct_start,
            f64::from(config.anneal_strategy == AnnealStrategy::Linear),
            config.div_factor,
            config.final_div_factor,
            f64::from(config.three_phase),
        ];
        values.extend_from_slice(max_lrs);
        let mut out = Self::new(optimizer, SchedulerKind::OneCycle, values)?;
        out.state.base_lrs = max_lrs.iter().map(|v| v / config.div_factor).collect();
        out.initialize()?;
        Ok(out)
    }
    pub fn cyclic(
        optimizer: &impl ScheduleRates,
        base_lr: f64,
        max_lr: f64,
        config: CyclicConfig,
    ) -> Result<Self> {
        let count = optimizer.schedule_rates().len();
        Self::cyclic_groups(
            optimizer,
            &scalar_groups(base_lr, count),
            &scalar_groups(max_lr, count),
            config,
        )
    }
    pub fn cyclic_groups(
        optimizer: &impl ScheduleRates,
        base_lrs: &[f64],
        max_lrs: &[f64],
        config: CyclicConfig,
    ) -> Result<Self> {
        let (mode, gamma) = match config.mode {
            CyclicMode::Triangular => (0.0, 1.0),
            CyclicMode::Triangular2 => (1.0, 1.0),
            CyclicMode::ExpRange { gamma } => (2.0, gamma),
        };
        let mut values = vec![
            config.step_size_up as f64,
            config.step_size_down as f64,
            mode,
            gamma,
        ];
        values.extend_from_slice(base_lrs);
        values.extend_from_slice(max_lrs);
        let mut out = Self::new(optimizer, SchedulerKind::Cyclic, values)?;
        if base_lrs.len() != out.state.base_lrs.len() {
            return Err(bad("cyclic rate count differs from optimizer groups"));
        }
        out.state.base_lrs = base_lrs.to_vec();
        out.initialize()?;
        Ok(out)
    }
    /// Compose fresh schedules, switching at strictly increasing milestones.
    /// All children must be built against the same original optimizer rates.
    /// Plateau and OneCycle are not supported as compositional children.
    pub fn sequential(schedulers: Vec<Self>, milestones: &[u64]) -> Result<Self> {
        Self::compose(schedulers, milestones, SchedulerKind::Sequential)
    }
    /// Apply each child's rate transformation in order at each step, matching
    /// PyTorch ChainedScheduler (including multiplicative initialization).
    pub fn chained(schedulers: Vec<Self>) -> Result<Self> {
        Self::compose(schedulers, &[], SchedulerKind::Chained)
    }
    fn compose(schedulers: Vec<Self>, milestones: &[u64], kind: SchedulerKind) -> Result<Self> {
        let first = schedulers
            .first()
            .ok_or_else(|| bad("scheduler composition is empty"))?;
        let base = first.state.base_lrs.clone();
        let mut config = vec![schedulers.len() as f64];
        if kind == SchedulerKind::Sequential {
            if milestones.len() + 1 != schedulers.len() {
                return Err(bad("sequential requires one milestone per transition"));
            }
            config.extend(milestones.iter().map(|v| *v as f64));
        }
        for child in schedulers {
            if child.state.steps != 0 || child.state.base_lrs != base {
                return Err(bad("compose fresh schedulers with identical base rates"));
            }
            config.push(kind_tag(child.state.kind) as f64);
            config.push(child.state.config.len() as f64);
            config.extend(child.state.config);
        }
        let mut out = Self {
            state: SchedulerState {
                kind,
                steps: 0,
                best: None,
                bad_epochs: 0,
                base_lrs: base.clone(),
                current_lrs: base,
                config,
            },
        };
        out.initialize()?;
        Ok(out)
    }
    fn new_initialized(
        optimizer: &impl ScheduleRates,
        kind: SchedulerKind,
        config: Vec<f64>,
    ) -> Result<Self> {
        let mut out = Self::new(optimizer, kind, config)?;
        out.initialize()?;
        Ok(out)
    }
    fn initialize(&mut self) -> Result<()> {
        validate(&self.state)?;
        self.state.current_lrs = transform(
            self.state.kind,
            &self.state.config,
            &self.state.base_lrs,
            &self.state.base_lrs,
            0,
        )?;
        validate(&self.state)
    }
}

pub(super) fn step_extended(state: &mut SchedulerState) -> Result<()> {
    if matches!(
        state.kind,
        SchedulerKind::OneCycleMomentum | SchedulerKind::CyclicMomentum
    ) {
        let base = super::momentum::base_state(state)?;
        state.current_lrs = transform(
            base.kind,
            &base.config,
            &base.base_lrs,
            &base.current_lrs,
            base.steps,
        )?;
        state.momentums()?;
        return Ok(());
    }
    state.current_lrs = transform(
        state.kind,
        &state.config,
        &state.base_lrs,
        &state.current_lrs,
        state.steps,
    )?;
    Ok(())
}

pub(super) fn validate_extended(state: &SchedulerState) -> Result<()> {
    if matches!(
        state.kind,
        SchedulerKind::OneCycleMomentum | SchedulerKind::CyclicMomentum
    ) {
        return super::momentum::validate(state);
    }
    validate_config(state.kind, &state.config, state.base_lrs.len(), 0)?;
    if state.kind == SchedulerKind::OneCycle && state.steps as f64 > state.config[0] {
        return Err(bad("OneCycle steps exceed total_steps"));
    }
    Ok(())
}

fn kind_tag(kind: SchedulerKind) -> u8 {
    match kind {
        SchedulerKind::Step => 0,
        SchedulerKind::Cosine => 1,
        SchedulerKind::Warmup => 2,
        SchedulerKind::Plateau => 3,
        SchedulerKind::Exponential => 4,
        SchedulerKind::MultiStep => 5,
        SchedulerKind::Linear => 6,
        SchedulerKind::Polynomial => 7,
        SchedulerKind::Constant => 8,
        SchedulerKind::CosineWarmRestarts => 9,
        SchedulerKind::OneCycle => 10,
        SchedulerKind::Cyclic => 11,
        SchedulerKind::Sequential => 12,
        SchedulerKind::Chained => 13,
        SchedulerKind::OneCycleMomentum => 14,
        SchedulerKind::CyclicMomentum => 15,
    }
}
fn parse_kind(tag: f64) -> Result<SchedulerKind> {
    Ok(match tag {
        0.0 => SchedulerKind::Step,
        1.0 => SchedulerKind::Cosine,
        2.0 => SchedulerKind::Warmup,
        4.0 => SchedulerKind::Exponential,
        5.0 => SchedulerKind::MultiStep,
        6.0 => SchedulerKind::Linear,
        7.0 => SchedulerKind::Polynomial,
        8.0 => SchedulerKind::Constant,
        9.0 => SchedulerKind::CosineWarmRestarts,
        11.0 => SchedulerKind::Cyclic,
        12.0 => SchedulerKind::Sequential,
        13.0 => SchedulerKind::Chained,
        _ => return Err(bad("unsupported scheduler composition child")),
    })
}
type Child<'a> = (SchedulerKind, &'a [f64]);
fn children(kind: SchedulerKind, config: &[f64]) -> Result<(&[f64], Vec<Child<'_>>)> {
    let count = *config
        .first()
        .ok_or_else(|| bad("missing scheduler children"))?;
    if !exact_integer(count, true) || count > 256.0 {
        return Err(bad(
            "scheduler composition needs between one and 256 children",
        ));
    }
    let count = count as usize;
    let milestone_count = if kind == SchedulerKind::Sequential {
        count - 1
    } else {
        0
    };
    let milestones = config
        .get(1..1 + milestone_count)
        .ok_or_else(|| bad("missing milestones"))?;
    if milestones.iter().any(|v| !exact_integer(*v, true))
        || milestones.windows(2).any(|v| v[0] >= v[1])
    {
        return Err(bad("sequential milestones must strictly increase"));
    }
    let mut offset = 1 + milestone_count;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let header = config
            .get(offset..offset + 2)
            .ok_or_else(|| bad("truncated scheduler child"))?;
        let child_kind = parse_kind(header[0])?;
        if !exact_integer(header[1], false) || header[1] > 65_536.0 {
            return Err(bad("invalid scheduler child configuration length"));
        }
        offset += 2;
        let end = offset + header[1] as usize;
        let child = config
            .get(offset..end)
            .ok_or_else(|| bad("truncated child configuration"))?;
        out.push((child_kind, child));
        offset = end;
    }
    if offset != config.len() {
        return Err(bad("trailing scheduler child configuration"));
    }
    Ok((milestones, out))
}

fn validate_config(kind: SchedulerKind, c: &[f64], groups: usize, depth: usize) -> Result<()> {
    if depth > 16 || c.len() > 65_536 || c.iter().any(|v| !v.is_finite()) {
        return Err(bad("scheduler composition exceeds configuration limits"));
    }
    let unit_positive = |v: f64| v > 0.0 && v <= 1.0;
    let valid = match kind {
        SchedulerKind::Linear => {
            c.len() == 3
                && unit_positive(c[0])
                && (0.0..=1.0).contains(&c[1])
                && exact_integer(c[2], true)
        }
        SchedulerKind::Polynomial => c.len() == 2 && exact_integer(c[0], true) && c[1] >= 0.0,
        SchedulerKind::Constant => c.len() == 2 && unit_positive(c[0]) && exact_integer(c[1], true),
        SchedulerKind::CosineWarmRestarts => {
            c.len() == 3 && exact_integer(c[0], true) && exact_integer(c[1], true) && c[2] >= 0.0
        }
        SchedulerKind::OneCycle => {
            c.len() == 6 + groups && exact_integer(c[0], true) && c[0] >= 2.0
                && c[1] > 0.0 && c[1] < 1.0 && (c[2] == 0.0 || c[2] == 1.0)
                && c[3] > 0.0 && c[4] > 0.0 && (c[5] == 0.0 || c[5] == 1.0)
                && c[6..].iter().all(|v| *v >= 0.0)
                // Avoid PyTorch's degenerate zero-width warmup/three-phase intervals.
                && c[1] * c[0] != 1.0
                && (c[5] == 0.0 || c[1] < 0.5)
        }
        SchedulerKind::Cyclic => {
            c.len() == 4 + 2 * groups
                && exact_integer(c[0], true)
                && exact_integer(c[1], true)
                && matches!(c[2], 0.0 | 1.0 | 2.0)
                && c[3] > 0.0
                && c[4..4 + groups]
                    .iter()
                    .zip(&c[4 + groups..])
                    .all(|(base, max)| *base >= 0.0 && max >= base)
        }
        SchedulerKind::Sequential | SchedulerKind::Chained => {
            let (_, children) = children(kind, c)?;
            for (kind, child) in children {
                if kind == SchedulerKind::Warmup && child.get(1) == Some(&0.0) {
                    return Err(bad(
                        "zero-factor legacy warmup cannot be composed; use positive LinearLR",
                    ));
                }
                validate_config(kind, child, groups, depth + 1)?;
            }
            true
        }
        _ => {
            let state = SchedulerState {
                kind,
                steps: 0,
                best: None,
                bad_epochs: 0,
                base_lrs: vec![1.0; groups],
                current_lrs: vec![1.0; groups],
                config: c.to_vec(),
            };
            validate(&state).is_ok()
        }
    };
    if valid {
        Ok(())
    } else {
        Err(bad("invalid extended scheduler configuration"))
    }
}

// Learning rates and momentums follow the same phases in opposite directions.
pub(super) fn one_cycle_value(c: &[f64], t: f64, initial: f64, peak: f64, last: f64) -> f64 {
    let end1 = c[1] * c[0] - 1.0;
    let end2 = 2.0 * c[1] * c[0] - 2.0;
    let (a, b, start, end) = if t <= end1 {
        (initial, peak, 0.0, end1)
    } else if c[5] == 1.0 && t <= end2 {
        (peak, initial, end1, end2)
    } else if c[5] == 1.0 {
        (initial, last, end2, c[0] - 1.0)
    } else {
        (peak, last, end1, c[0] - 1.0)
    };
    let t = (t - start) / (end - start);
    if c[2] == 1.0 {
        a + (b - a) * t
    } else {
        b + (a - b) * (1.0 + (std::f64::consts::PI * t).cos()) * 0.5
    }
}

pub(super) fn cyclic_factors(c: &[f64], t: f64) -> (f64, f64) {
    let total = c[0] + c[1];
    let cycle = (1.0 + t / total).floor();
    let x = 1.0 + t / total - cycle;
    let ratio = c[0] / total;
    let height = if x <= ratio {
        x / ratio
    } else {
        (x - 1.0) / (ratio - 1.0)
    };
    let amplitude = match c[2] {
        0.0 => 1.0,
        1.0 => 2.0_f64.powf(1.0 - cycle),
        _ => c[3].powf(t),
    };
    (height, amplitude)
}

fn transform(
    kind: SchedulerKind,
    c: &[f64],
    base: &[f64],
    current: &[f64],
    step: u64,
) -> Result<Vec<f64>> {
    let t = step as f64;
    let scale = |factor: f64| current.iter().map(|v| v * factor).collect();
    Ok(match kind {
        SchedulerKind::Step => scale(if step != 0 && step.is_multiple_of(c[0] as u64) {
            c[1]
        } else {
            1.0
        }),
        SchedulerKind::Exponential => scale(if step == 0 { 1.0 } else { c[0] }),
        SchedulerKind::MultiStep => {
            scale(c[0].powf(c[1..].iter().filter(|v| **v == t).count() as f64))
        }
        SchedulerKind::Linear | SchedulerKind::Warmup => {
            let (start, end, total) = if kind == SchedulerKind::Warmup {
                (c[1], 1.0, c[0])
            } else {
                (c[0], c[1], c[2])
            };
            if step == 0 {
                scale(start)
            } else if t > total {
                current.to_vec()
            } else {
                let previous = start + (end - start) * (t - 1.0) / total;
                if previous == 0.0 {
                    // Legacy warmup permits zero; its standalone base restores a
                    // defined rate, but zero-factor chains would be ambiguous.
                    base.iter()
                        .map(|v| v * (start + (end - start) * t / total))
                        .collect()
                } else {
                    scale((start + (end - start) * t / total) / previous)
                }
            }
        }
        SchedulerKind::Polynomial => {
            if step == 0 || t > c[0] {
                current.to_vec()
            } else {
                scale(((1.0 - t / c[0]) / (1.0 - (t - 1.0) / c[0])).powf(c[1]))
            }
        }
        SchedulerKind::Constant => scale(if step == 0 {
            c[0]
        } else if t == c[1] {
            1.0 / c[0]
        } else {
            1.0
        }),
        SchedulerKind::Cosine => {
            if step == 0 {
                current.to_vec()
            } else if (t - 1.0 - c[0]) % (2.0 * c[0]) == 0.0 {
                current
                    .iter()
                    .zip(base)
                    .map(|(lr, b)| {
                        lr + (b - c[1]) * (1.0 - (std::f64::consts::PI / c[0]).cos()) * 0.5
                    })
                    .collect()
            } else {
                let ratio = (1.0 + (std::f64::consts::PI * t / c[0]).cos())
                    / (1.0 + (std::f64::consts::PI * (t - 1.0) / c[0]).cos());
                current
                    .iter()
                    .map(|lr| c[1] + (lr - c[1]) * ratio)
                    .collect()
            }
        }
        SchedulerKind::CosineWarmRestarts => {
            // Keep cycle boundaries exact even after f64 no longer represents
            // every runtime step. A product is formed only while length <= u64
            // steps, so the validated 53-bit multiplier fits safely in u128.
            let mut length = c[0] as u128;
            let mut elapsed = u128::from(step);
            if c[1] == 1.0 {
                elapsed %= length;
            } else {
                while elapsed >= length {
                    elapsed -= length;
                    length *= c[1] as u128;
                }
            }
            base.iter()
                .map(|b| {
                    c[2] + (b - c[2])
                        * (1.0 + (std::f64::consts::PI * elapsed as f64 / length as f64).cos())
                        * 0.5
                })
                .collect()
        }
        SchedulerKind::OneCycle => {
            if t > c[0] {
                return Err(bad("OneCycle stepped beyond total_steps"));
            }
            c[6..]
                .iter()
                .map(|max| {
                    let initial = max / c[3];
                    let minimum = initial / c[4];
                    one_cycle_value(c, t, initial, *max, minimum)
                })
                .collect()
        }
        SchedulerKind::Cyclic => {
            let groups = base.len();
            let (height, amplitude) = cyclic_factors(c, t);
            c[4..4 + groups]
                .iter()
                .zip(&c[4 + groups..])
                .map(|(b, max)| b + (max - b) * height * amplitude)
                .collect()
        }
        SchedulerKind::Sequential => {
            let (milestones, children) = children(kind, c)?;
            let stage = milestones.partition_point(|v| *v <= t);
            let local = if stage == 0 {
                step
            } else {
                step - milestones[stage - 1] as u64
            };
            let (child, config) = children[stage];
            transform(
                child,
                config,
                base,
                if local == 0 { base } else { current },
                local,
            )?
        }
        SchedulerKind::Chained => {
            let (_, children) = children(kind, c)?;
            let mut rates = current.to_vec();
            for (kind, child) in children {
                rates = transform(kind, child, base, &rates, step)?;
            }
            rates
        }
        SchedulerKind::Plateau => return Err(bad("Plateau cannot be composed")),
        SchedulerKind::OneCycleMomentum | SchedulerKind::CyclicMomentum => {
            return Err(bad("momentum schedules cannot be composed"));
        }
    })
}
