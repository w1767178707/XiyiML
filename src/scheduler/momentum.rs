use super::*;

impl LrScheduler {
    pub fn one_cycle_with_momentum(
        optimizer: &impl Optimizer,
        max_lr: f64,
        config: OneCycleConfig,
        base_momentum: f64,
        max_momentum: f64,
    ) -> Result<Self> {
        let n = optimizer.parameter_groups().len();
        Self::one_cycle_groups_with_momentum(
            optimizer,
            &vec![max_lr; n],
            config,
            &vec![base_momentum; n],
            &vec![max_momentum; n],
        )
    }
    pub fn one_cycle_groups_with_momentum(
        optimizer: &impl Optimizer,
        max_lrs: &[f64],
        config: OneCycleConfig,
        base_momentums: &[f64],
        max_momentums: &[f64],
    ) -> Result<Self> {
        let mut schedule = Self::one_cycle_groups(optimizer, max_lrs, config)?;
        schedule.state.kind = SchedulerKind::OneCycleMomentum;
        schedule.state.config.extend_from_slice(base_momentums);
        schedule.state.config.extend_from_slice(max_momentums);
        validate_for_optimizer(optimizer, &schedule.state)?;
        Ok(schedule)
    }
    pub fn cyclic_with_momentum(
        optimizer: &impl Optimizer,
        base_lr: f64,
        max_lr: f64,
        config: CyclicConfig,
        base_momentum: f64,
        max_momentum: f64,
    ) -> Result<Self> {
        let n = optimizer.parameter_groups().len();
        Self::cyclic_groups_with_momentum(
            optimizer,
            &vec![base_lr; n],
            &vec![max_lr; n],
            config,
            &vec![base_momentum; n],
            &vec![max_momentum; n],
        )
    }
    pub fn cyclic_groups_with_momentum(
        optimizer: &impl Optimizer,
        base_lrs: &[f64],
        max_lrs: &[f64],
        config: CyclicConfig,
        base_momentums: &[f64],
        max_momentums: &[f64],
    ) -> Result<Self> {
        let mut schedule = Self::cyclic_groups(optimizer, base_lrs, max_lrs, config)?;
        schedule.state.kind = SchedulerKind::CyclicMomentum;
        schedule.state.config.extend_from_slice(base_momentums);
        schedule.state.config.extend_from_slice(max_momentums);
        validate_for_optimizer(optimizer, &schedule.state)?;
        Ok(schedule)
    }
}
pub(super) fn base_state(state: &SchedulerState) -> Result<SchedulerState> {
    let n = state.base_lrs.len();
    let (kind, len) = match state.kind {
        SchedulerKind::OneCycleMomentum => (SchedulerKind::OneCycle, 6 + n),
        SchedulerKind::CyclicMomentum => (SchedulerKind::Cyclic, 4 + 2 * n),
        _ => return Err(Error::InvalidArgument("not a momentum schedule".into())),
    };
    if state.config.len() != len + 2 * n {
        return Err(Error::InvalidArgument(
            "invalid momentum scheduler configuration length".into(),
        ));
    }
    let mut base = state.clone();
    base.kind = kind;
    base.config.truncate(len);
    Ok(base)
}
pub(super) fn validate(state: &SchedulerState) -> Result<()> {
    let base = base_state(state)?;
    base.validate()?;
    let n = state.base_lrs.len();
    let offset = base.config.len();
    if state.config[offset..offset + n]
        .iter()
        .zip(&state.config[offset + n..])
        .any(|(&lo, &hi)| !lo.is_finite() || !hi.is_finite() || lo < 0.0 || hi < lo || hi >= 1.0)
    {
        return Err(Error::InvalidArgument(
            "momentum/beta1 bounds must satisfy 0 <= base <= max < 1".into(),
        ));
    }
    Ok(())
}
pub(super) fn bounds(state: &SchedulerState) -> Option<(&[f64], &[f64])> {
    let n = state.base_lrs.len();
    let offset = match state.kind {
        SchedulerKind::OneCycleMomentum => 6 + n,
        SchedulerKind::CyclicMomentum => 4 + 2 * n,
        _ => return None,
    };
    Some((
        &state.config[offset..offset + n],
        &state.config[offset + n..],
    ))
}
fn anneal(a: f64, b: f64, t: f64, linear: bool) -> f64 {
    if linear {
        a + (b - a) * t
    } else {
        b + (a - b) * (1.0 + (std::f64::consts::PI * t).cos()) * 0.5
    }
}
pub(super) fn values(state: &SchedulerState) -> Result<Option<Vec<f64>>> {
    if !matches!(
        state.kind,
        SchedulerKind::OneCycleMomentum | SchedulerKind::CyclicMomentum
    ) {
        return Ok(None);
    }
    validate(state)?;
    let base = base_state(state)?;
    let n = state.base_lrs.len();
    let c = &base.config;
    let low = &state.config[c.len()..c.len() + n];
    let high = &state.config[c.len() + n..];
    let t = state.steps as f64;
    let values = if base.kind == SchedulerKind::OneCycle {
        let end1 = c[1] * c[0] - 1.0;
        low.iter()
            .zip(high)
            .map(|(&lo, &hi)| {
                let (a, b, start, end) = if t <= end1 {
                    (hi, lo, 0.0, end1)
                } else if c[5] == 1.0 && t <= 2.0 * c[1] * c[0] - 2.0 {
                    (lo, hi, end1, 2.0 * c[1] * c[0] - 2.0)
                } else if c[5] == 1.0 {
                    (hi, hi, 2.0 * c[1] * c[0] - 2.0, c[0] - 1.0)
                } else {
                    (lo, hi, end1, c[0] - 1.0)
                };
                anneal(a, b, (t - start) / (end - start), c[2] == 1.0)
            })
            .collect::<Vec<_>>()
    } else {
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
        low.iter()
            .zip(high)
            .map(|(&lo, &hi)| hi - (hi - lo) * height * amplitude)
            .collect()
    };
    if values
        .iter()
        .any(|v| !v.is_finite() || !(0.0..1.0).contains(v))
    {
        return Err(Error::InvalidArgument(
            "momentum/beta1 curve left [0,1)".into(),
        ));
    }
    Ok(Some(values))
}
