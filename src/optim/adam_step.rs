//! Stage only participating parameters. Every read completes before any write,
//! including reads from distinct leaves backed by the same storage.
use super::{Candidate, Engine, ParameterGroupState, increment, invalid};
use crate::{DType, Result, tensor::ContiguousUpdate};

struct AdamUpdate<'a> {
    group: &'a ParameterGroupState,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    decoupled: bool,
    first: &'a [f64],
    second: &'a [f64],
    maxima: &'a [f64],
    correction: (f64, f64),
}

impl AdamUpdate<'_> {
    fn stage<T: Copy + Into<f64> + Send + Sync>(
        &self,
        values: &[T],
        gradient: &[f64],
        next: &mut [T],
        moments: &mut [Vec<f64>; 3],
        cast: impl Fn(f64) -> T + Sync,
    ) -> Result<()> {
        // Keep the optional maxima buffer out of the ordinary Adam loop so
        // the compiler can vectorize the divisions and square root.
        if self.maxima.is_empty() {
            self.stage_impl::<false, _>(values, gradient, next, moments, cast)
        } else {
            self.stage_impl::<true, _>(values, gradient, next, moments, cast)
        }
    }

    fn stage_impl<const AMSGRAD: bool, T: Copy + Into<f64> + Send + Sync>(
        &self,
        values: &[T],
        gradient: &[f64],
        next: &mut [T],
        moments: &mut [Vec<f64>; 3],
        cast: impl Fn(f64) -> T + Sync,
    ) -> Result<()> {
        let len = values.len();
        let [first, second, maxima] = moments;
        first.resize(len, 0.);
        second.resize(len, 0.);
        maxima.resize(self.maxima.len(), 0.);
        let lr = self.group.learning_rate;
        let wd = self.group.weight_decay;
        let (c1, c2) = self.correction;
        let decay = 1.0 - lr * wd;
        let stage = |start: usize,
                     out: &mut [T],
                     first: &mut [f64],
                     second: &mut [f64],
                     maxima: &mut [f64]| {
            let range = start..start + out.len();
            let weights = &values[range.clone()];
            let grad = &gradient[range.clone()];
            let old_m = &self.first[range.clone()];
            let old_v = &self.second[range.clone()];
            let old_max = if AMSGRAD { &self.maxima[range] } else { &[] };
            let mut moments_ok = true;
            let mut values_ok = true;
            assert_eq!(out.len(), first.len());
            assert_eq!(out.len(), second.len());
            for i in 0..out.len() {
                let w = weights[i].into();
                let g = if self.decoupled {
                    grad[i]
                } else {
                    grad[i] + wd * w
                };
                let m = self.beta1 * old_m[i] + (1.0 - self.beta1) * g;
                let v = self.beta2 * old_v[i] + (1.0 - self.beta2) * g * g;
                first[i] = m;
                second[i] = v;
                moments_ok &= m.is_finite() & v.is_finite();
                let variance = if AMSGRAD {
                    maxima[i] = old_max[i].max(v);
                    maxima[i]
                } else {
                    v
                };
                let base = if self.decoupled { w * decay } else { w };
                let y = cast(base - lr * (m / c1) / ((variance / c2).sqrt() + self.epsilon));
                values_ok &= y.into().is_finite();
                out[i] = y;
            }
            if !moments_ok {
                return Err(invalid("nonfinite Adam gradient or moment"));
            }
            if !values_ok {
                return Err(invalid(
                    "Adam update is nonfinite or exceeds the parameter dtype range",
                ));
            }
            Ok(())
        };
        let capacity = (len / 131_072).min(8);
        if capacity > 1 && crate::cpu::num_threads() > 1 {
            let width = len.div_ceil(capacity.min(crate::cpu::num_threads()));
            let mut peaks = maxima.chunks_mut(width);
            let mut parts: Vec<_> = next
                .chunks_mut(width)
                .zip(first.chunks_mut(width))
                .zip(second.chunks_mut(width))
                .map(|((y, m), v)| (y, m, v, peaks.next().unwrap_or_default()))
                .collect();
            crate::cpu::try_row_groups(&mut parts, 1, 1, 1, |start, block| {
                for (offset, (y, m, v, peak)) in block.iter_mut().enumerate() {
                    stage((start + offset) * width, y, m, v, peak)?;
                }
                Ok(())
            })?;
        } else {
            stage(0, next, first, second, maxima)?;
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn stage_adam(
        &self,
        updates: &mut [Candidate],
        betas: impl Iterator<Item = f64>,
    ) -> Result<()> {
        let config = &self.state.config;
        for (group, beta1) in self.state.param_groups.iter().zip(betas) {
            let mut last_step = 0;
            let mut correction = (0., 0.);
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
                let step = increment(self.state.parameter_steps[i])?;
                if step != last_step {
                    correction = (
                        1. - beta1.powf(step as f64),
                        1. - config[1].powf(step as f64),
                    );
                    last_step = step;
                }
                let update = AdamUpdate {
                    group,
                    beta1,
                    beta2: config[1],
                    epsilon: config[2],
                    decoupled: config[4] == 1.0,
                    first: &self.state.first_moments[i],
                    second: &self.state.second_moments[i],
                    maxima: &self.state.extra_moments[i],
                    correction,
                };
                let dtype = p.dtype();
                let candidate = &mut updates[i];
                if dtype == DType::F32 && p.is_contiguous() {
                    p.with_f32_data(|v| {
                        update.stage(
                            v,
                            &g,
                            candidate.weight.f32_buffer(v.len()),
                            &mut candidate.moments,
                            |x| x as f32,
                        )
                    })
                } else {
                    p.with_f64_data(|v| {
                        update.stage(
                            v,
                            &g,
                            candidate.weight.f64_buffer(v.len()),
                            &mut candidate.moments,
                            std::convert::identity,
                        )
                    })
                }?;
                if dtype != DType::F64
                    && let ContiguousUpdate::F64(data) = &candidate.weight
                    && !data.iter().all(|&x| dtype.can_represent_finite(x))
                {
                    return Err(invalid(
                        "Adam update is nonfinite or exceeds the parameter dtype range",
                    ));
                }
                candidate.active = true;
            }
        }
        Ok(())
    }
}
