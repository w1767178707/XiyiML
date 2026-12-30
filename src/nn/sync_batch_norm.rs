use super::{
    BatchNorm1d, ChannelNormOptions, Module, batch_counter, batch_norm, channel_shape,
    validate_channel_state,
};
use crate::{Error, Result, Tensor, nn::CpuProcessGroup};

/// Cross-process channel normalization of floating N,C,... tensors. Training
/// reduces per-channel counts, sums and centered squared deviations in f64.
/// Every rank participates in forward and, for differentiable input, backward
/// in the same order. Ranks may have different local sample counts, including zero.
/// Affine parameter gradients remain rank-local until DDP gradient synchronization.
#[derive(Debug)]
pub struct SyncBatchNorm {
    norm: BatchNorm1d,
    group: CpuProcessGroup,
}

impl SyncBatchNorm {
    pub fn new(
        features: usize,
        eps: f64,
        momentum: Option<f64>,
        group: CpuProcessGroup,
    ) -> Result<Self> {
        Ok(Self {
            norm: BatchNorm1d::with_momentum(features, eps, momentum)?,
            group,
        })
    }
    pub fn affine(mut self, enabled: bool) -> Self {
        self.norm = self.norm.affine(enabled);
        self
    }
    pub fn track_running_stats(mut self, enabled: bool) -> Self {
        self.norm = self.norm.track_running_stats(enabled);
        self
    }
    /// Local parameters and running statistics shared with the synchronized layer.
    pub fn local_norm(&self) -> &BatchNorm1d {
        &self.norm
    }
    pub fn process_group(&self) -> &CpuProcessGroup {
        &self.group
    }
}

impl Module for SyncBatchNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let m = &self.norm;
        let shape = x.shape();
        let c = m.features;
        if shape.len() < 2 || shape[1] != c {
            return Err(Error::InvalidShape(
                "SyncBatchNorm expects N,C,... with the configured channel count".into(),
            ));
        }
        let state = m
            .parameters()
            .into_iter()
            .chain(
                m.named_buffers()
                    .into_iter()
                    .filter(|(name, _)| name != "num_batches_tracked")
                    .map(|(_, t)| t),
            )
            .collect::<Vec<_>>();
        let registered = state.iter().collect::<Vec<_>>();
        if crate::amp::norm_input(x, &registered) {
            return crate::amp::disabled(|| {
                self.forward(&x.to_dtype(crate::DType::F32)?)?
                    .to_dtype(x.dtype())
            });
        }
        validate_channel_state(x, c, &registered, true)?;
        let next_count = if m.training && m.track_running {
            Some(
                batch_counter(&m.num_batches_tracked)?
                    .checked_add(1)
                    .ok_or_else(|| Error::InvalidArgument("batch counter overflow".into()))?,
            )
        } else {
            None
        };
        if !m.training || self.group.world_size() == 1 {
            let output = batch_norm(
                x,
                m.track_running.then_some((&m.running_mean, &m.running_var)),
                m.affine.then_some(&m.weight),
                m.affine.then_some(&m.bias),
                ChannelNormOptions {
                    use_input_stats: m.training || !m.track_running,
                    eps: m.eps,
                    momentum: m
                        .momentum
                        .unwrap_or_else(|| next_count.map_or(0.0, |n| 1.0 / n as f64)),
                },
            )?;
            if let Some(n) = next_count {
                m.num_batches_tracked
                    .assign_tensor(&Tensor::from_i64(vec![n], [])?)?;
            }
            return Ok(output);
        }
        let values = x.data();
        let stride = if values.is_empty() {
            1
        } else {
            values.len() / shape[0] / c
        };
        let channel = move |i: usize| (i / stride) % c;
        let mut totals = vec![0.0; c + 1];
        totals[c] = (values.len() / c) as f64;
        for (i, &v) in values.iter().enumerate() {
            totals[channel(i)] += v;
        }
        let track = crate::tensor::is_grad_enabled() && x.requires_grad();
        let label = format!(
            "syncbn/mean/{c}/{:?}/{track}/{:?}/{:?}/{}/{}",
            x.dtype(),
            m.eps,
            m.momentum,
            m.affine,
            m.track_running
        );
        let totals = self.group.sum(&label, &totals)?;
        let count = totals[c];
        if count <= 1.0 {
            return Err(Error::InvalidShape(
                "SyncBatchNorm training needs at least two global values per channel".into(),
            ));
        }
        let mean: Vec<_> = totals[..c].iter().map(|x| x / count).collect();
        let mut squares = vec![0.0; c];
        let mut normalized = values;
        for (i, v) in normalized.iter_mut().enumerate() {
            let k = channel(i);
            *v -= mean[k];
            squares[k] += *v * *v;
        }
        let squares = self.group.sum("syncbn/variance", &squares)?;
        let inverse = squares
            .iter()
            .map(|&s| (s / count + m.eps).sqrt().recip())
            .collect::<Vec<_>>();
        for (i, v) in normalized.iter_mut().enumerate() {
            *v *= inverse[channel(i)];
        }
        let group = self.group.clone();
        let y = Tensor::operation_with_dtype(
            normalized.clone(),
            shape.clone(),
            x.dtype(),
            vec![x.clone()],
            move |g| {
                let mut moments = vec![0.0; 2 * c];
                for (i, &dy) in g.iter().enumerate() {
                    let k = channel(i);
                    moments[k] += dy;
                    moments[c + k] += dy * normalized[i];
                }
                let total = group.sum("syncbn/backward", &moments)?;
                Ok(vec![
                    g.iter()
                        .enumerate()
                        .map(|(i, &dy)| {
                            let k = channel(i);
                            inverse[k]
                                * (dy - total[k] / count - normalized[i] * total[c + k] / count)
                        })
                        .collect(),
                ])
            },
        )?;
        let y = if m.affine {
            let broadcast = channel_shape(shape.len(), c);
            y.mul(&m.weight.reshape(&broadcast)?)?
                .add(&m.bias.reshape(&broadcast)?)?
        } else {
            y
        };
        if let Some(n) = next_count {
            let factor = m.momentum.unwrap_or(1.0 / n as f64);
            let running_mean = m
                .running_mean
                .data()
                .iter()
                .zip(&mean)
                .map(|(&a, &b)| (1.0 - factor) * a + factor * b)
                .collect::<Vec<_>>();
            let running_var = m
                .running_var
                .data()
                .iter()
                .zip(&squares)
                .map(|(&a, &b)| (1.0 - factor) * a + factor * b / (count - 1.0))
                .collect::<Vec<_>>();
            m.running_mean.assign(&running_mean)?;
            m.running_var.assign(&running_var)?;
            m.num_batches_tracked
                .assign_tensor(&Tensor::from_i64(vec![n], vec![])?)?;
        }
        Ok(y)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.norm.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.norm.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.norm.named_buffers()
    }
    fn train(&mut self) {
        self.norm.train();
    }
    fn eval(&mut self) {
        self.norm.eval();
    }
    fn is_training(&self) -> bool {
        self.norm.is_training()
    }
}
