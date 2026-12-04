//! Compatibility with the common trainer protocol. Per-step work remains sparse;
//! parameter enumeration and checkpoint metadata are O(vocabulary).
use super::*;
use crate::optim::{Optimizer, OptimizerKind, OptimizerState, ParameterGroup, ParameterGroupState};

impl SparseAdam {
    fn common_state(&self) -> OptimizerState {
        let n = self.parameters.len();
        let padding = self.state.padding_idx.map(|i| i as u64).unwrap_or(0);
        let mut state = OptimizerState {
            kind: OptimizerKind::SparseAdam,
            step: self.state.step,
            parameter_steps: Vec::with_capacity(n),
            learning_rate: self.learning_rate(),
            config: vec![
                self.state.config.beta1,
                self.state.config.beta2,
                self.state.config.epsilon,
                f64::from(self.state.config.maximize),
                f64::from(self.state.padding_idx.is_some()),
                f64::from(padding as u32),
                f64::from((padding >> 32) as u32),
            ],
            parameter_shapes: self.parameters.iter().map(Tensor::shape).collect(),
            first_moments: Vec::with_capacity(n),
            second_moments: Vec::with_capacity(n),
            extra_moments: vec![Vec::new(); n],
            param_groups: self.common_groups(),
        };
        for row in 0..n {
            if let Some(m) = self.state.rows.get(&row) {
                state.parameter_steps.push(self.state.step);
                state.first_moments.push(m.first.clone());
                state.second_moments.push(m.second.clone());
            } else {
                state.parameter_steps.push(0);
                state.first_moments.push(Vec::new());
                state.second_moments.push(Vec::new());
            }
        }
        state
    }
    fn common_groups(&self) -> Vec<ParameterGroupState> {
        vec![ParameterGroupState {
            parameter_indices: (0..self.parameters.len()).collect(),
            learning_rate: self.learning_rate(),
            weight_decay: 0.0,
        }]
    }
    fn decode_common_state(&self, state: &OptimizerState) -> Result<SparseAdamState> {
        let n = self.parameters.len();
        if state.kind != OptimizerKind::SparseAdam
            || state.parameter_shapes.len() != n
            || state
                .parameter_shapes
                .iter()
                .any(|s| s != &[self.state.shape[1]])
            || state.parameter_steps.len() != n
            || state.first_moments.len() != n
            || state.second_moments.len() != n
            || state.extra_moments.len() != n
            || state.extra_moments.iter().any(|v| !v.is_empty())
            || state.config.len() != 7
            || state.config.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "common SparseAdam state kind, shapes or slots differ",
            ));
        }
        if ![0.0, 1.0].contains(&state.config[3])
            || ![0.0, 1.0].contains(&state.config[4])
            || state.config[5..]
                .iter()
                .any(|v| *v < 0.0 || *v > u32::MAX as f64 || v.fract() != 0.0)
        {
            return Err(invalid(
                "invalid common SparseAdam flags or padding metadata",
            ));
        }
        let raw = state.config[5] as u64 | ((state.config[6] as u64) << 32);
        if state.config[4] == 0.0 && raw != 0 {
            return Err(invalid("absent SparseAdam padding has nonzero metadata"));
        }
        let padding = if state.config[4] == 1.0 {
            Some(usize::try_from(raw).map_err(|_| invalid("padding index exceeds platform"))?)
        } else {
            None
        };
        if padding != self.state.padding_idx || padding != self.embedding.table.padding.get() {
            return Err(invalid("SparseAdam padding binding differs"));
        }
        if state.param_groups.len() != 1
            || state.param_groups[0].parameter_indices != (0..n).collect::<Vec<_>>()
            || state.param_groups[0].weight_decay != 0.0
            || state.param_groups[0].learning_rate != state.learning_rate
        {
            return Err(invalid(
                "SparseAdam requires one complete row group without weight decay",
            ));
        }
        let config = SparseAdamConfig {
            learning_rate: state.learning_rate,
            beta1: state.config[0],
            beta2: state.config[1],
            epsilon: state.config[2],
            maximize: state.config[3] == 1.0,
        };
        config.validate()?;
        let mut rows = BTreeMap::new();
        for row in 0..n {
            let a = &state.first_moments[row];
            let b = &state.second_moments[row];
            let step = state.parameter_steps[row];
            if a.is_empty() && b.is_empty() {
                if step != 0 {
                    return Err(invalid("untouched SparseAdam row has an update counter"));
                }
            } else {
                if state.step == 0
                    || step != state.step
                    || a.len() != self.state.shape[1]
                    || b.len() != self.state.shape[1]
                    || a.iter().chain(b).any(|v| !v.is_finite())
                    || b.iter().any(|v| *v < 0.0)
                    || Some(row) == padding
                {
                    return Err(invalid("invalid common SparseAdam row moments or step"));
                }
                rows.insert(
                    row,
                    SparseAdamRowState {
                        first: a.clone(),
                        second: b.clone(),
                    },
                );
            }
        }
        Ok(SparseAdamState {
            step: state.step,
            shape: self.embedding.shape(),
            dtype: self.embedding.dtype(),
            padding_idx: padding,
            config,
            rows,
        })
    }
    fn checked_sparse_gradient(&self) -> Result<Option<RowSparseGradient>> {
        let Some(g) = self.embedding.sparse_grad()? else {
            return Ok(None);
        };
        if g.values.data().iter().any(|v| !v.is_finite()) {
            return Err(invalid("sparse gradient contains nonfinite values"));
        }
        for &row in &g.rows {
            let p = &self.parameters[row];
            if !p.is_leaf()
                || !p.requires_grad()
                || p.dtype() != self.embedding.dtype()
                || p.shape() != [self.state.shape[1]]
                || p.data().iter().any(|v| !v.is_finite())
            {
                return Err(invalid(
                    "sparse gradient parameter is not a finite compatible trainable row",
                ));
            }
        }
        Ok(Some(g))
    }
    fn assign_sparse_gradients(
        &self,
        gradient: &RowSparseGradient,
        values: Vec<f64>,
    ) -> Result<()> {
        let width = self.state.shape[1];
        for (i, &row) in gradient.rows.iter().enumerate() {
            self.parameters[row].set_grad(values[i * width..(i + 1) * width].to_vec())?;
        }
        Ok(())
    }
}

impl Optimizer for SparseAdam {
    fn parameters(&self) -> &[Tensor] {
        &self.parameters
    }
    fn step(&mut self) -> Result<()> {
        SparseAdam::step(self)
    }
    fn learning_rate(&self) -> f64 {
        SparseAdam::learning_rate(self)
    }
    fn set_learning_rate(&mut self, lr: f64) -> Result<()> {
        SparseAdam::set_learning_rate(self, lr)
    }
    fn state_dict(&self) -> OptimizerState {
        self.common_state()
    }
    fn load_state_dict(&mut self, state: &OptimizerState) -> Result<()> {
        let decoded = self.decode_common_state(state)?;
        SparseAdam::load_state_dict(self, &decoded)
    }
    fn parameter_groups(&self) -> Vec<ParameterGroupState> {
        self.common_groups()
    }
    fn set_group_learning_rate(&mut self, index: usize, lr: f64) -> Result<()> {
        if index != 0 {
            return Err(invalid("SparseAdam has only row parameter group zero"));
        }
        SparseAdam::set_learning_rate(self, lr)
    }
    fn add_param_group(&mut self, _group: ParameterGroup) -> Result<()> {
        Err(invalid(
            "SparseAdam is bound to one embedding table; additional parameter groups are unsupported",
        ))
    }
    fn zero_grad(&mut self) {
        SparseAdam::zero_grad(self)
    }
    fn clip_grad_norm_with_type(&mut self, maximum: f64, p: f64) -> Result<f64> {
        if !maximum.is_finite() || maximum < 0.0 || p.is_nan() || p <= 0.0 {
            return Err(invalid(
                "invalid sparse gradient norm clipping configuration",
            ));
        }
        let Some(g) = self.checked_sparse_gradient()? else {
            return Ok(0.0);
        };
        let values = g.values.data();
        let largest = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let norm = if p.is_infinite() || largest == 0.0 {
            largest
        } else {
            largest
                * values
                    .iter()
                    .map(|v| (v.abs() / largest).powf(p))
                    .sum::<f64>()
                    .powf(1.0 / p)
        };
        if !norm.is_finite() {
            return Err(invalid("sparse gradient norm overflowed"));
        }
        if norm > maximum {
            self.assign_sparse_gradients(
                &g,
                values.into_iter().map(|v| v * (maximum / norm)).collect(),
            )?;
        }
        Ok(norm)
    }
    fn clip_grad_value(&mut self, maximum: f64) -> Result<()> {
        if !maximum.is_finite() || maximum < 0.0 {
            return Err(invalid("invalid sparse gradient clipping value"));
        }
        if let Some(g) = self.checked_sparse_gradient()? {
            let values = g
                .values
                .data()
                .into_iter()
                .map(|v| v.clamp(-maximum, maximum))
                .collect();
            self.assign_sparse_gradients(&g, values)?;
        }
        Ok(())
    }
    fn step_maximize(&mut self) -> Result<()> {
        let old = self.state.config.maximize;
        self.state.config.maximize = true;
        let result = SparseAdam::step(self);
        self.state.config.maximize = old;
        result
    }
}
