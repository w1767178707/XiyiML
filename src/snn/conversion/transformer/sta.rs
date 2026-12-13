use super::super::storage_scalar;
use super::{Encoder, Stage, StageKind, TemporalGraph, invalid, next_id, strict, validate};
use crate::{DType, Result, Tensor, no_grad};

#[derive(Clone, Copy, Debug, Default)]
pub enum StaThreshold {
    Max,
    #[default]
    Mse,
}

/// Calibration settings. Encoder stages cover LayerNorm, GELU and attention.
#[derive(Clone, Copy, Debug)]
pub struct StaConfig {
    pub time_steps: usize,
    pub threshold: StaThreshold,
    pub threshold_scale: f64,
    pub momentum: f64,
    pub eps: f64,
    pub spike_encoder: bool,
    pub spike_linear: bool,
    pub spike_conv2d: bool,
    pub spike_classifier: bool,
}
impl Default for StaConfig {
    fn default() -> Self {
        Self {
            time_steps: 32,
            threshold: StaThreshold::Mse,
            threshold_scale: 1.,
            momentum: 0.1,
            eps: 1e-6,
            spike_encoder: true,
            spike_linear: false,
            spike_conv2d: false,
            spike_classifier: false,
        }
    }
}
impl StaConfig {
    fn validate(self) -> Result<()> {
        if self.time_steps == 0
            || !self.momentum.is_finite()
            || !(0.0..=1.).contains(&self.momentum)
            || !self.threshold_scale.is_finite()
            || self.threshold_scale <= 0.
            || !self.eps.is_finite()
            || self.eps <= 0.
        {
            return Err(invalid("invalid STA configuration"));
        }
        Ok(())
    }
    fn observes(self, s: &Stage<'_>) -> bool {
        match s.kind {
            StageKind::Conv2d => self.spike_conv2d,
            StageKind::Linear => {
                self.spike_linear
                    && (self.spike_classifier
                        || !s
                            .name
                            .split('.')
                            .any(|k| matches!(k, "head" | "heads" | "classifier")))
            }
            StageKind::LayerNorm | StageKind::Gelu | StageKind::Attention => self.spike_encoder,
            _ => false,
        }
    }
    /// Fit signed quantization steps independently for each channel.
    pub fn scales(self, x: &Tensor, axis: usize) -> Result<Tensor> {
        self.validate()?;
        validate(x)?;
        if x.ndim() < 2 || axis >= x.ndim() {
            return Err(invalid("invalid STA channel axis"));
        }
        let dtype = if x.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let round = |v| storage_scalar(v, dtype);
        let shape = x.shape();
        let width = shape[axis];
        let stride = shape[axis + 1..].iter().product::<usize>();
        let values = x.data();
        let mut peak = vec![round(self.eps); width];
        for (i, v) in values.iter().enumerate() {
            let j = i / stride % width;
            peak[j] = peak[j].max(v.abs())
        }
        let t = self.time_steps as f64;
        let mut best = peak.iter().map(|p| round(p / t)).collect::<Vec<_>>();
        if matches!(self.threshold, StaThreshold::Mse) {
            let mut error = vec![f64::INFINITY; width];
            let mut scales = vec![0.; width];
            let mut cost = vec![0.; width];
            for b in 2..=32 {
                for j in 0..width {
                    scales[j] = round(round(peak[j] * b as f64 / 16.).max(round(self.eps)) / t);
                }
                cost.fill(0.);
                for (i, v) in values.iter().enumerate() {
                    let j = i / stride % width;
                    let q = round(round(v / scales[j]).trunc() * scales[j]);
                    let d = round(v - q);
                    cost[j] += round(d * d)
                }
                for j in 0..width {
                    if cost[j] < error[j] {
                        error[j] = cost[j];
                        best[j] = scales[j];
                    }
                }
            }
        }
        if best.iter().any(|s| !s.is_finite() || *s <= 0.) {
            return Err(invalid("STA threshold is unrepresentable"));
        }
        Tensor::new_with_dtype(best, [width], dtype)
    }
}
pub(super) fn spikes(
    x: &Tensor,
    scale: &Tensor,
    axis: usize,
    prior: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let shape = x.shape();
    if shape.get(axis) != Some(&scale.numel()) {
        return Err(invalid("changed STA channel dimension"));
    }
    let eps = match x.dtype() {
        DType::F16 => 2f64.powi(-10),
        DType::BF16 => 2f64.powi(-7),
        DType::F32 => f32::EPSILON as f64,
        _ => f64::EPSILON,
    };
    let mut dims = vec![1; shape.len()];
    dims[axis] = scale.numel();
    let threshold = Tensor::new_with_dtype(
        scale.data().into_iter().map(|v| v.max(eps)).collect(),
        dims,
        x.dtype(),
    )?;
    validate(&threshold)?;
    let mem = if let Some(p) = prior {
        p.add(x)?
    } else {
        x.clone()
    };
    let y = mem.div(&threshold)?.trunc()?.mul(&threshold)?;
    let residual = mem.sub(&y)?;
    validate(&residual)?;
    Ok((y, residual))
}

impl<'a> TemporalGraph<'a> {
    /// Calibrate the unmodified graph from static frame batches. Each sample contains
    /// one tensor per graph input. Configure masks at trace time.
    pub fn calibrate_sta(
        self,
        samples: impl IntoIterator<Item = impl AsRef<[Tensor]>>,
        config: StaConfig,
    ) -> Result<Self> {
        config.validate()?;
        if self.inference_only || self.emitted != 0 {
            return Err(invalid("already quantized"));
        }
        no_grad(|| {
            let mut scales = vec![None::<(usize, Tensor)>; self.stages.len()];
            for sample in samples {
                self.evaluate(sample.as_ref(), |i, stage, y| {
                    if config.observes(stage) {
                        let axis = if stage.kind == StageKind::Conv2d {
                            1
                        } else {
                            y.ndim().saturating_sub(1)
                        };
                        let mut scale = config.scales(&y, axis)?;
                        if let Some((dim, prev)) = &scales[i] {
                            if *dim != axis {
                                return Err(invalid("inconsistent STA activation rank"));
                            }
                            strict(prev, &scale)?;
                            scale = prev
                                .scale(1. - config.momentum)?
                                .add(&scale.scale(config.momentum)?)?;
                        }
                        scales[i] = Some((axis, scale));
                    }
                    Ok(y)
                })?;
            }
            let mut graph = self;
            for (stage, entry) in graph.stages.iter_mut().zip(scales) {
                if let Some((axis, value)) = entry {
                    let scale = value.scale(config.threshold_scale)?;
                    validate(&scale)?;
                    if scale.data().iter().any(|&s| s <= 0.) {
                        return Err(invalid("nonpositive STA threshold"));
                    }
                    stage.encode = Some(Encoder::Sta { scale, axis });
                    graph.emitted += 1;
                }
            }
            if graph.emitted == 0 {
                return Err(invalid("no STA calibration samples or eligible stages"));
            }
            graph.id = next_id();
            graph.calibrated = graph.tracked.iter().map(Tensor::version).collect();
            graph.inference_only = true;
            Ok(graph)
        })
    }
    pub fn sta_scales(&self) -> impl Iterator<Item = (&str, Tensor)> {
        self.stages.iter().filter_map(|s| match &s.encode {
            Some(Encoder::Sta { scale, .. }) => Some((s.name.as_str(), scale.copy())),
            _ => None,
        })
    }
}
