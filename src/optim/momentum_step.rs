use super::{Candidate, Engine, increment, invalid};
use crate::{DType, Result, Tensor};

struct Momentum<'a> {
    rate: f64,
    decay: f64,
    momentum: f64,
    dampening: f64,
    nesterov: bool,
    previous: &'a [f64],
}

impl Momentum<'_> {
    fn stage(&self, parameter: &Tensor, candidate: &mut Candidate) -> Result<bool> {
        if !parameter.requires_grad() || !parameter.is_leaf() {
            return Err(invalid("SGD needs trainable leaf parameters"));
        }
        let Some(grad) = parameter.grad_slice() else {
            return if parameter.all_finite() {
                Ok(false)
            } else {
                Err(invalid("nonfinite SGD parameter"))
            };
        };
        parameter.validate_assignment(grad.len())?;
        let buffer = &mut candidate.moments[0];
        buffer.resize(grad.len(), 0.);
        if parameter.dtype() == DType::F32 {
            let values = candidate.weight.f32_buffer(grad.len());
            parameter.with_f32_data(|w| self.calculate(w, &grad, values, buffer, |x| x as f32))?;
        } else {
            let values = candidate.weight.f64_buffer(grad.len());
            parameter.with_f64_data(|w| {
                self.calculate(w, &grad, values, buffer, std::convert::identity)
            })?;
        }
        Ok(true)
    }

    fn calculate<T: Copy + Into<f64>>(
        &self,
        weights: &[T],
        grad: &[f64],
        values: &mut [T],
        buffer: &mut [f64],
        cast: impl Fn(f64) -> T,
    ) -> Result<()> {
        let mut finite = true;
        let mut momentum_finite = true;
        assert_eq!(values.len(), weights.len());
        assert_eq!(values.len(), grad.len());
        assert_eq!(values.len(), buffer.len());
        for i in 0..values.len() {
            let w = weights[i].into();
            let g = grad[i] + self.decay * w;
            // The first momentum update uses the undampened gradient.
            let v = if self.previous.is_empty() {
                g
            } else {
                self.momentum * self.previous[i] + (1. - self.dampening) * g
            };
            let delta = if self.nesterov {
                g + self.momentum * v
            } else {
                v
            };
            buffer[i] = v;
            values[i] = cast(w - self.rate * delta);
            finite &= values[i].into().is_finite();
            momentum_finite &= v.is_finite();
        }
        if !finite {
            return Err(invalid("nonfinite SGD update"));
        }
        if !momentum_finite {
            return Err(invalid("nonfinite SGD momentum"));
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn stage_sgd(
        &self,
        updates: &mut [Candidate],
        momentums: impl Iterator<Item = f64>,
    ) -> Result<()> {
        for (group, momentum) in self.state.param_groups.iter().zip(momentums) {
            for &i in &group.parameter_indices {
                let p = &self.parameters[i];
                let candidate = &mut updates[i];
                candidate.active = if momentum == 0. {
                    candidate.moments[0].clear();
                    p.stage_contiguous_sgd(
                        group.learning_rate,
                        group.weight_decay,
                        &mut candidate.weight,
                    )?
                } else {
                    Momentum {
                        rate: group.learning_rate,
                        decay: group.weight_decay,
                        momentum,
                        dampening: self.state.config[1],
                        nesterov: self.state.config[3] == 1.,
                        previous: &self.state.first_moments[i],
                    }
                    .stage(p, candidate)?
                };
                if candidate.active {
                    increment(self.state.parameter_steps[i])?;
                }
            }
        }
        Ok(())
    }
}
