use super::{ContiguousUpdate, Engine, increment, invalid};
use crate::{DType, Result, Tensor};

struct Update {
    weight: ContiguousUpdate,
    buffer: Option<Vec<f64>>,
}

struct Momentum<'a> {
    rate: f64,
    decay: f64,
    momentum: f64,
    dampening: f64,
    nesterov: bool,
    previous: &'a [f64],
}

impl Momentum<'_> {
    fn stage(&self, parameter: &Tensor) -> Result<Option<Update>> {
        if !parameter.requires_grad() || !parameter.is_leaf() {
            return Err(invalid("SGD needs trainable leaf parameters"));
        }
        let Some(grad) = parameter.grad_slice() else {
            return if parameter.all_finite() {
                Ok(None)
            } else {
                Err(invalid("nonfinite SGD parameter"))
            };
        };
        parameter.validate_assignment(grad.len())?;
        let (weight, buffer) = if parameter.dtype() == DType::F32 {
            let (values, buffer) =
                parameter.with_f32_data(|values| self.calculate(values, &grad, |x| x as f32));
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite SGD update"));
            }
            (ContiguousUpdate::F32(values), buffer)
        } else {
            let (values, buffer) = parameter
                .with_f64_data(|values| self.calculate(values, &grad, std::convert::identity));
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite SGD update"));
            }
            (ContiguousUpdate::F64(values), buffer)
        };
        if buffer.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite SGD momentum"));
        }
        Ok(Some(Update {
            weight,
            buffer: Some(buffer),
        }))
    }

    fn calculate<T: Copy + Into<f64>>(
        &self,
        weights: &[T],
        grad: &[f64],
        cast: impl Fn(f64) -> T,
    ) -> (Vec<T>, Vec<f64>) {
        let adjusted = weights
            .iter()
            .zip(grad)
            .map(|(&w, &g)| g + self.decay * w.into());
        // The first momentum buffer uses the undampened gradient, including
        // when a previously momentum-free group is enabled by its scheduler.
        let buffer: Vec<_> = if self.previous.is_empty() {
            adjusted.clone().collect()
        } else {
            adjusted
                .clone()
                .zip(self.previous)
                .map(|(g, v)| self.momentum * v + (1. - self.dampening) * g)
                .collect()
        };
        let values = if self.nesterov {
            weights
                .iter()
                .zip(adjusted.zip(&buffer))
                .map(|(&w, (g, v))| cast(w.into() - self.rate * (g + self.momentum * v)))
                .collect()
        } else {
            weights
                .iter()
                .zip(&buffer)
                .map(|(&w, v)| cast(w.into() - self.rate * v))
                .collect()
        };
        (values, buffer)
    }
}

impl Engine {
    pub(super) fn contiguous_momentum_step(&mut self, momentums: &[f64]) -> Result<()> {
        let next = increment(self.state.step)?;
        let mut updates: Vec<Option<Update>> = (0..self.parameters.len()).map(|_| None).collect();
        for (group, &momentum) in self.state.param_groups.iter().zip(momentums) {
            for &i in &group.parameter_indices {
                let p = &self.parameters[i];
                updates[i] = if momentum == 0. {
                    p.stage_contiguous_sgd(group.learning_rate, group.weight_decay)?
                        .map(|weight| Update {
                            weight,
                            buffer: None,
                        })
                } else {
                    Momentum {
                        rate: group.learning_rate,
                        decay: group.weight_decay,
                        momentum,
                        dampening: self.state.config[1],
                        nesterov: self.state.config[3] == 1.,
                        previous: &self.state.first_moments[i],
                    }
                    .stage(p)?
                };
                if updates[i].is_some() {
                    increment(self.state.parameter_steps[i])?;
                }
            }
        }
        // Finish every read and validation before writing even overlapping leaves.
        for (i, update) in updates.into_iter().enumerate() {
            if let Some(update) = update {
                update.weight.commit(&self.parameters[i]);
                if let Some(buffer) = update.buffer {
                    self.state.first_moments[i] = buffer;
                }
                self.state.parameter_steps[i] += 1;
            }
        }
        self.state.step = next;
        Ok(())
    }
}
