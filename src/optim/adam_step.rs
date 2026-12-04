//! Stage only participating parameters. Every read completes before any write,
//! including reads from distinct leaves backed by the same storage.
use super::{Engine, ParameterGroupState, increment, invalid};
use crate::{DType, Result, tensor::ContiguousUpdate};

struct Candidate {
    values: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    maxima: Vec<f64>,
}

struct AdamUpdate<'a> {
    group: &'a ParameterGroupState,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    decoupled: bool,
    first: &'a [f64],
    second: &'a [f64],
    maxima: &'a [f64],
    step: u64,
}

impl AdamUpdate<'_> {
    fn stage<T: Copy + Into<f64>>(
        &self,
        values: &[T],
        gradient: &[f64],
        dtype: DType,
    ) -> Result<Candidate> {
        let mut first = Vec::with_capacity(values.len());
        let mut second = Vec::with_capacity(values.len());
        let lr = self.group.learning_rate;
        let wd = self.group.weight_decay;
        for (((&value, &raw), &m), &v) in
            values.iter().zip(gradient).zip(self.first).zip(self.second)
        {
            let g = if self.decoupled {
                raw
            } else {
                raw + wd * value.into()
            };
            first.push(self.beta1 * m + (1.0 - self.beta1) * g);
            second.push(self.beta2 * v + (1.0 - self.beta2) * g * g);
        }
        if !first.iter().chain(&second).all(|v| v.is_finite()) {
            return Err(invalid("nonfinite Adam gradient or moment"));
        }
        let maxima: Vec<_> = self
            .maxima
            .iter()
            .zip(&second)
            .map(|(a, &b)| a.max(b))
            .collect();
        let variance = if maxima.is_empty() { &second } else { &maxima };
        let c1 = 1.0 - self.beta1.powf(self.step as f64);
        let c2 = 1.0 - self.beta2.powf(self.step as f64);
        let decay = 1.0 - lr * wd;
        let values: Vec<_> = values
            .iter()
            .zip(&first)
            .zip(variance)
            .map(|((&value, &m), &v)| {
                let value = value.into();
                let base = if self.decoupled { value * decay } else { value };
                base - lr * (m / c1) / ((v / c2).sqrt() + self.epsilon)
            })
            .collect();
        if !values.iter().all(|&v| dtype.can_represent_finite(v)) {
            return Err(invalid(
                "Adam update is nonfinite or exceeds the parameter dtype range",
            ));
        }
        Ok(Candidate {
            values,
            first,
            second,
            maxima,
        })
    }
}

impl Engine {
    pub(super) fn adam_step(&mut self, betas: &[f64]) -> Result<()> {
        let next = increment(self.state.step)?;
        let mut updates: Vec<Option<Candidate>> =
            (0..self.parameters.len()).map(|_| None).collect();
        let config = &self.state.config;
        for (group, &beta1) in self.state.param_groups.iter().zip(betas) {
            for &i in &group.parameter_indices {
                let p = &self.parameters[i];
                if !p.is_leaf() || !p.requires_grad() {
                    return Err(invalid("Adam requires finite trainable leaves"));
                }
                let Some(g) = p.grad_slice() else {
                    if !p.all_finite() {
                        return Err(invalid("Adam requires finite trainable leaves"));
                    }
                    continue;
                };
                p.validate_assignment(g.len())?;
                let update = AdamUpdate {
                    group,
                    beta1,
                    beta2: config[1],
                    epsilon: config[2],
                    decoupled: config[4] == 1.0,
                    first: &self.state.first_moments[i],
                    second: &self.state.second_moments[i],
                    maxima: &self.state.extra_moments[i],
                    step: increment(self.state.parameter_steps[i])?,
                };
                let dtype = p.dtype();
                let candidate = if dtype == DType::F32 {
                    p.with_f32_data(|v| update.stage(v, &g, dtype))
                } else {
                    p.with_f64_data(|v| update.stage(v, &g, dtype))
                }?;
                updates[i] = Some(candidate);
            }
        }
        for (i, update) in updates.into_iter().enumerate() {
            let Some(update) = update else { continue };
            let p = &self.parameters[i];
            if p.dtype() == DType::F64 && p.is_contiguous() {
                ContiguousUpdate::F64(update.values).commit(p);
            } else {
                p.assign(&update.values)?;
            }
            self.state.first_moments[i] = update.first;
            self.state.second_moments[i] = update.second;
            self.state.extra_moments[i] = update.maxima;
            self.state.parameter_steps[i] += 1;
        }
        self.state.step = next;
        Ok(())
    }
}
