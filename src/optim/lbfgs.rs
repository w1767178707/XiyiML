//! Limited-memory BFGS with bracketed strong-Wolfe search for deterministic objectives.
use super::{checked_gradients, increment, invalid, positive, prepare};
use crate::{Result, Tensor};

#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsConfig {
    pub learning_rate: f64,
    pub history_size: usize,
    pub max_iterations: usize,
    pub max_line_search: usize,
    pub tolerance_gradient: f64,
    pub tolerance_change: f64,
}
impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1.0,
            history_size: 100,
            max_iterations: 20,
            max_line_search: 30,
            tolerance_gradient: 1e-7,
            tolerance_change: 1e-9,
        }
    }
}
impl LbfgsConfig {
    fn validate(&self) -> Result<()> {
        positive(self.learning_rate, "LBFGS learning rate")?;
        positive(self.tolerance_gradient, "gradient tolerance")?;
        positive(self.tolerance_change, "change tolerance")?;
        if self.history_size == 0 || self.max_iterations == 0 || self.max_line_search == 0 {
            return Err(invalid("LBFGS limits must be positive"));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsState {
    pub config: LbfgsConfig,
    pub iterations: u64,
    pub parameter_shapes: Vec<Vec<usize>>,
    pub history_s: Vec<Vec<f64>>,
    pub history_y: Vec<Vec<f64>>,
}
/// LBFGS reevaluates its closure multiple times, so use a deterministic full-batch
/// objective with stochastic layers disabled. The closure returns the scalar
/// objective; this optimizer clears gradients and performs backward itself.
#[derive(Debug)]
pub struct Lbfgs {
    parameters: Vec<Tensor>,
    state: LbfgsState,
}
impl Lbfgs {
    pub fn new(parameters: Vec<Tensor>, learning_rate: f64) -> Result<Self> {
        Self::with_config(
            parameters,
            LbfgsConfig {
                learning_rate,
                ..LbfgsConfig::default()
            },
        )
    }
    pub fn with_config(parameters: Vec<Tensor>, config: LbfgsConfig) -> Result<Self> {
        config.validate()?;
        let parameters = prepare(parameters)?;
        let parameter_shapes = parameters.iter().map(Tensor::shape).collect();
        Ok(Self {
            parameters,
            state: LbfgsState {
                config,
                iterations: 0,
                parameter_shapes,
                history_s: vec![],
                history_y: vec![],
            },
        })
    }
    pub fn parameters(&self) -> &[Tensor] {
        &self.parameters
    }
    pub fn zero_grad(&self) {
        for p in &self.parameters {
            p.zero_grad();
        }
    }
    pub fn state_dict(&self) -> LbfgsState {
        self.state.clone()
    }
    pub fn load_state_dict(&mut self, state: &LbfgsState) -> Result<()> {
        state.config.validate()?;
        let length = self.parameters.iter().map(Tensor::numel).sum();
        if state.parameter_shapes
            != self
                .parameters
                .iter()
                .map(Tensor::shape)
                .collect::<Vec<_>>()
            || state.history_s.len() != state.history_y.len()
            || state.history_s.len() > state.config.history_size
        {
            return Err(invalid("incompatible LBFGS state"));
        }
        for (s, y) in state.history_s.iter().zip(&state.history_y) {
            if s.len() != length
                || y.len() != length
                || s.iter().chain(y).any(|v| !v.is_finite())
                || dot(s, y) <= 0.0
            {
                return Err(invalid("invalid LBFGS curvature history"));
            }
        }
        self.state = state.clone();
        Ok(())
    }
    fn flat_values(&self) -> Vec<f64> {
        self.parameters.iter().flat_map(Tensor::data).collect()
    }
    fn assign(&self, values: &[f64]) -> Result<()> {
        let mut offset = 0;
        for p in &self.parameters {
            let values = &values[offset..offset + p.numel()];
            if values.iter().any(|v| !p.dtype().can_represent_finite(*v)) {
                return Err(invalid("LBFGS candidate exceeds the parameter dtype range"));
            }
            offset += p.numel();
        }
        let mut offset = 0;
        for p in &self.parameters {
            p.assign(&values[offset..offset + p.numel()])?;
            offset += p.numel();
        }
        Ok(())
    }
    fn evaluate(&self, closure: &mut impl FnMut() -> Result<Tensor>) -> Result<(f64, Vec<f64>)> {
        self.zero_grad();
        let loss = closure()?;
        let value = loss.item()?;
        if !value.is_finite() {
            return Err(invalid("LBFGS objective must be finite"));
        }
        loss.backward()?;
        let gradients = checked_gradients(&self.parameters)?;
        let flat = self
            .parameters
            .iter()
            .zip(gradients)
            .flat_map(|(p, g)| g.unwrap_or_else(|| vec![0.0; p.numel()]))
            .collect();
        Ok((value, flat))
    }
    /// Return the final objective after up to `max_iterations` internal updates.
    /// Errors roll back parameter values and LBFGS state to the start of the call.
    pub fn step(&mut self, mut closure: impl FnMut() -> Result<Tensor>) -> Result<f64> {
        let original = self.flat_values();
        let original_state = self.state.clone();
        let result = self.run(&mut closure);
        if result.is_err() {
            self.assign(&original)?;
            self.state = original_state;
        }
        self.zero_grad();
        result
    }
    fn run(&mut self, closure: &mut impl FnMut() -> Result<Tensor>) -> Result<f64> {
        let (mut value, mut gradient) = self.evaluate(closure)?;
        let mut x = self.flat_values();
        let config = self.state.config.clone();
        for _ in 0..config.max_iterations {
            if gradient.iter().map(|v| v.abs()).fold(0.0, f64::max) <= config.tolerance_gradient {
                break;
            }
            let mut direction = self.direction(&gradient);
            let mut slope = dot(&gradient, &direction);
            if !slope.is_finite() || slope >= 0.0 {
                direction = gradient.iter().map(|g| -g).collect();
                slope = -dot(&gradient, &gradient);
                self.state.history_s.clear();
                self.state.history_y.clear();
            }
            let mut step = config.learning_rate;
            let mut accepted = None;
            let mut best_armijo = None;
            let mut lower = 0.0;
            let mut lower_value = value;
            let mut upper: Option<f64> = None;
            for _ in 0..config.max_line_search {
                let candidate: Vec<_> = x
                    .iter()
                    .zip(&direction)
                    .map(|(x, d)| x + step * d)
                    .collect();
                if candidate.iter().any(|v| !v.is_finite()) {
                    upper = Some(step);
                    step = (lower + step) * 0.5;
                    continue;
                }
                self.assign(&candidate)?;
                let (f, g) = self.evaluate(closure)?;
                if f > value + 1e-4 * step * slope || (lower > 0.0 && f >= lower_value) {
                    upper = Some(step);
                } else {
                    let derivative = dot(&g, &direction);
                    best_armijo = Some((self.flat_values(), f, g.clone()));
                    if derivative.abs() <= -0.9 * slope {
                        accepted = Some((self.flat_values(), f, g));
                        break;
                    }
                    if derivative >= 0.0 {
                        upper = Some(step);
                    } else {
                        lower = step;
                        lower_value = f;
                    }
                }
                step = upper.map_or(step * 2.0, |upper| (lower + upper) * 0.5);
            }
            if accepted.is_none() {
                accepted = best_armijo;
            }
            let Some((next_x, next_value, next_gradient)) = accepted else {
                self.assign(&x)?;
                break;
            };
            self.assign(&next_x)?;
            let s: Vec<_> = next_x.iter().zip(&x).map(|(a, b)| a - b).collect();
            let y: Vec<_> = next_gradient
                .iter()
                .zip(&gradient)
                .map(|(a, b)| a - b)
                .collect();
            let curvature = dot(&s, &y);
            if curvature > 1e-10 && curvature.is_finite() {
                self.state.history_s.push(s.clone());
                self.state.history_y.push(y);
                if self.state.history_s.len() > config.history_size {
                    self.state.history_s.remove(0);
                    self.state.history_y.remove(0);
                }
            }
            self.state.iterations = increment(self.state.iterations)?;
            let change = (next_value - value).abs();
            x = next_x;
            value = next_value;
            gradient = next_gradient;
            if s.iter().map(|v| v.abs()).fold(0.0, f64::max) <= config.tolerance_change
                || change <= config.tolerance_change
            {
                break;
            }
        }
        Ok(value)
    }
    fn direction(&self, gradient: &[f64]) -> Vec<f64> {
        let mut q = gradient.to_vec();
        let count = self.state.history_s.len();
        let mut alpha = vec![0.0; count];
        for i in (0..count).rev() {
            let s = &self.state.history_s[i];
            let y = &self.state.history_y[i];
            alpha[i] = dot(s, &q) / dot(s, y);
            for (q, y) in q.iter_mut().zip(y) {
                *q -= alpha[i] * y;
            }
        }
        let scale = if count == 0 {
            1.0
        } else {
            let s = &self.state.history_s[count - 1];
            let y = &self.state.history_y[count - 1];
            dot(s, y) / dot(y, y)
        };
        let mut r: Vec<_> = q.iter().map(|q| q * scale).collect();
        for (i, &a) in alpha.iter().enumerate() {
            let s = &self.state.history_s[i];
            let y = &self.state.history_y[i];
            let beta = dot(y, &r) / dot(s, y);
            for (r, s) in r.iter_mut().zip(s) {
                *r += s * (a - beta);
            }
        }
        r.into_iter().map(|v| -v).collect()
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
