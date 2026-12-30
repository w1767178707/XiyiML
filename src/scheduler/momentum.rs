use super::*;

impl LrScheduler {
    pub fn one_cycle_with_momentum(
        optimizer: &impl ScheduleMomentum,
        max_lr: f64,
        config: OneCycleConfig,
        base_momentum: f64,
        max_momentum: f64,
    ) -> Result<Self> {
        let n = optimizer.schedule_rates().len();
        Self::one_cycle_groups_with_momentum(
            optimizer,
            &vec![max_lr; n],
            config,
            &vec![base_momentum; n],
            &vec![max_momentum; n],
        )
    }
    pub fn one_cycle_groups_with_momentum(
        optimizer: &impl ScheduleMomentum,
        max_lrs: &[f64],
        config: OneCycleConfig,
        base_momentums: &[f64],
        max_momentums: &[f64],
    ) -> Result<Self> {
        Self::one_cycle_groups(optimizer, max_lrs, config)?.with_momentum_bounds(
            optimizer,
            SchedulerKind::OneCycleMomentum,
            base_momentums,
            max_momentums,
        )
    }
    pub fn cyclic_with_momentum(
        optimizer: &impl ScheduleMomentum,
        base_lr: f64,
        max_lr: f64,
        config: CyclicConfig,
        base_momentum: f64,
        max_momentum: f64,
    ) -> Result<Self> {
        let n = optimizer.schedule_rates().len();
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
        optimizer: &impl ScheduleMomentum,
        base_lrs: &[f64],
        max_lrs: &[f64],
        config: CyclicConfig,
        base_momentums: &[f64],
        max_momentums: &[f64],
    ) -> Result<Self> {
        Self::cyclic_groups(optimizer, base_lrs, max_lrs, config)?.with_momentum_bounds(
            optimizer,
            SchedulerKind::CyclicMomentum,
            base_momentums,
            max_momentums,
        )
    }
    fn with_momentum_bounds(
        mut self,
        optimizer: &impl ScheduleMomentum,
        kind: SchedulerKind,
        low: &[f64],
        high: &[f64],
    ) -> Result<Self> {
        let n = self.state.base_lrs.len();
        // Once serialized, an extra lower bound is indistinguishable from
        // the first upper bound. Check both slices before joining them.
        if low.len() != n || high.len() != n {
            return Err(Error::InvalidArgument(
                "expected one base and maximum momentum per parameter group".into(),
            ));
        }
        self.state.kind = kind;
        self.state.config.extend_from_slice(low);
        self.state.config.extend_from_slice(high);
        optimizer.validate_momentum_schedule(&self.state)?;
        Ok(self)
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
pub(super) fn values(state: &SchedulerState) -> Result<Option<Vec<f64>>> {
    if !matches!(
        state.kind,
        SchedulerKind::OneCycleMomentum | SchedulerKind::CyclicMomentum
    ) {
        return Ok(None);
    }
    validate(state)?;
    let (low, high) = bounds(state).expect("validated momentum schedule");
    let c = &state.config;
    let t = state.steps as f64;
    let values = if state.kind == SchedulerKind::OneCycleMomentum {
        low.iter()
            .zip(high)
            .map(|(&lo, &hi)| extended::one_cycle_value(c, t, hi, lo, hi))
            .collect::<Vec<_>>()
    } else {
        let (height, amplitude) = extended::cyclic_factors(c, t);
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
