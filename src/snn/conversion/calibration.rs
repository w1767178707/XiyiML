use super::{Calibration, Converted, Pass, invalid, storage_scalar, validate};
use crate::{
    DType, Result, Tensor,
    nn::{self, Module},
    no_grad,
};
use std::collections::HashSet;

fn axis(rank: usize, dim: isize) -> Result<usize> {
    let axis = if dim < 0 { dim + rank as isize } else { dim };
    if axis < 0 || axis as usize >= rank {
        return Err(invalid("channel dimension out of range"));
    }
    Ok(axis as usize)
}

/// A scalar or per-channel voltage multiplier. The dimension is relative to one frame.
#[derive(Debug)]
pub struct ChannelVoltageScaler {
    scale: Tensor,
    channel_dim: isize,
}

impl ChannelVoltageScaler {
    pub fn new(scale: &Tensor, channel_dim: isize) -> Result<Self> {
        if !scale.dtype().is_floating()
            || scale.ndim() > 1
            || scale.numel() == 0
            || scale.data().iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err(invalid(
                "expected a finite positive scalar or vector of voltage scales",
            ));
        }
        Ok(Self {
            scale: scale.detach().copy(),
            channel_dim,
        })
    }

    pub fn scale(&self) -> Tensor {
        self.scale.copy()
    }

    pub fn channel_dim(&self) -> isize {
        self.channel_dim
    }

    pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
        if x.ndim() < 2 || x.shape()[0] == 0 {
            return Err(invalid("expected [T,B,...]"));
        }
        self.scale_frames(x, 1)
    }

    fn scale_frames(&self, x: &Tensor, time_dims: usize) -> Result<Tensor> {
        if !x.dtype().is_floating() {
            return Err(invalid("expected floating input to voltage scaler"));
        }
        let scale = self.scale.to_dtype(x.dtype())?;
        if scale.data().iter().any(|&s| !s.is_finite() || s <= 0.) {
            return Err(invalid("voltage scale outside input dtype range"));
        }
        if scale.ndim() == 0 {
            return x.mul(&scale);
        }
        let c = axis(x.ndim() - time_dims, self.channel_dim)? + time_dims;
        if x.shape()[c] != scale.numel() {
            return Err(invalid("voltage scale count does not match channels"));
        }
        let mut shape = vec![1; x.ndim()];
        shape[c] = scale.numel();
        x.mul(&scale.reshape(&shape)?)
    }
}

impl Module for ChannelVoltageScaler {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.scale_frames(x, 0)
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("scale".into(), self.scale.clone())]
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

#[derive(Debug, Clone)]
pub(super) struct Channels {
    dim: isize,
    pub(super) scales: Vec<f64>,
    pub(super) gains: Vec<f64>,
    dtype: DType,
}

impl Channels {
    pub(super) fn stride(&self, x: &Tensor) -> Result<usize> {
        let shape = x.shape();
        let c = axis(shape.len(), self.dim)?;
        if x.dtype() != self.dtype
            || shape.len() < 2
            || shape[c] != self.scales.len()
            || x.numel() == 0
        {
            return Err(invalid("channel count or dtype changed from calibration"));
        }
        Ok(shape[c + 1..].iter().product())
    }

    fn update(&mut self, x: &Tensor, eps: f64) -> Result<Tensor> {
        let dtype = x.dtype();
        let stat = if dtype == DType::F64 {
            dtype
        } else {
            DType::F32
        };
        let round = |v| storage_scalar(v, stat);
        if self.scales.is_empty() {
            let c = axis(x.ndim(), self.dim)?;
            self.scales.resize(x.shape()[c], 0.);
            self.dtype = dtype;
        }
        let stride = self.stride(x)?;
        let n = self.scales.len();
        let count = (x.numel() / n) as f64;
        let mut overflow = vec![0.; n];
        let mut data = x.data();
        for (c, row) in data.chunks_exact(stride).enumerate() {
            let i = c % n;
            let threshold = self.scales[i];
            let sum = &mut overflow[i];
            for &v in row {
                if !v.is_finite() {
                    return Err(invalid("nonfinite local balancing input"));
                }
                *sum += round((v - threshold).max(0.));
            }
        }
        for (theta, sum) in self.scales.iter_mut().zip(overflow) {
            *theta = round(round(*theta + 2. * round(sum / count)).max(eps));
            if !theta.is_finite() || *theta <= 0. {
                return Err(invalid("invalid local threshold"));
            }
        }
        for (c, row) in data.chunks_exact_mut(stride).enumerate() {
            let limit = storage_scalar(self.scales[c % n], dtype);
            for x in row {
                *x = x.min(limit);
            }
        }
        Tensor::new_with_dtype(data, x.shape(), dtype)
    }

    fn freeze(&mut self) -> Result<()> {
        let stat = if self.dtype == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        for &theta in &self.scales {
            let gain = storage_scalar(storage_scalar(theta.recip(), stat), self.dtype);
            let scale = storage_scalar(theta, self.dtype);
            if !gain.is_finite() || gain <= 0. || !scale.is_finite() || scale <= 0. {
                return Err(invalid(
                    "local threshold or inverse outside activation dtype range",
                ));
            }
            self.gains.push(gain);
        }
        Ok(())
    }
}

/// Streaming calibration. A failed batch leaves earlier estimates intact.
/// Only the current batch and per-site statistics are needed.
#[derive(Debug)]
pub struct Calibrator<'a> {
    net: Converted<'a>,
    mode: Calibration,
    momentum: f64,
    batches: usize,
    dtypes: Vec<DType>,
}
impl<'a> Calibrator<'a> {
    pub(super) fn new(
        mode: Calibration,
        momentum: f64,
        compile: impl FnOnce(&mut Converted<'a>) -> Result<usize>,
    ) -> Result<Self> {
        if !(momentum > 0. && momentum <= 1.) {
            return Err(invalid("calibration momentum must be in (0,1]"));
        }
        let mut net = Converted {
            ops: vec![],
            scales: vec![],
            versions: vec![],
            state: vec![],
            output: 0,
            last_user: vec![0],
            cache: vec![false],
            channels: None,
        };
        no_grad(|| -> Result<()> {
            net.output = compile(&mut net)?;
            if net.scales.is_empty() {
                return Err(invalid("conversion found no ReLU"));
            }
            let mut seen = HashSet::new();
            net.versions.retain(|(t, _)| seen.insert(t.storage_id()));
            if let Calibration::LocalThresholdBalancing { channel_dim, eps } = mode {
                if eps <= 0. || !eps.is_finite() {
                    return Err(invalid("balancing eps must be finite and positive"));
                }
                net.pool_before_spike();
                net.channels = Some(vec![
                    Channels {
                        dim: channel_dim,
                        scales: vec![],
                        gains: vec![],
                        dtype: DType::F64
                    };
                    net.scales.len()
                ]);
            }
            Ok(())
        })?;
        Ok(Self {
            dtypes: vec![DType::F64; net.scales.len()],
            net,
            mode,
            momentum,
            batches: 0,
        })
    }

    pub fn batches(&self) -> usize {
        self.batches
    }

    pub fn observe(&mut self, batch: &Tensor) -> Result<()> {
        self.net.check()?;
        let mut channels = self.net.channels.clone();
        let mut scales = Vec::with_capacity(self.dtypes.len());
        let mut dtypes = Vec::with_capacity(self.dtypes.len());
        no_grad(|| {
            let mut slots = self.net.prepare(batch)?;
            self.net.execute(Pass::All, &mut slots, |i, x, capped| {
                let y = if capped {
                    nn::Relu6.forward(x)?
                } else {
                    x.relu()?
                };
                if self.batches != 0 && self.dtypes[i] != y.dtype() {
                    return Err(invalid(
                        "activation dtype changed between calibration batches",
                    ));
                }
                dtypes.push(y.dtype());
                if let (Some(tables), Calibration::LocalThresholdBalancing { eps, .. }) =
                    (&mut channels, self.mode)
                {
                    let out = tables[i].update(&y, eps)?;
                    scales.push(tables[i].scales.iter().copied().fold(0., f64::max));
                    return Ok(out);
                }
                let estimate = self.mode.observe(&y)?;
                scales.push(if self.batches == 0 {
                    estimate
                } else {
                    (1. - self.momentum) * self.net.scales[i].1 + self.momentum * estimate
                });
                Ok(y)
            })?;
            validate(slots[self.net.output].as_ref().expect("graph output"))
        })?;
        for ((_, current), new) in self.net.scales.iter_mut().zip(scales) {
            *current = new;
        }
        self.net.channels = channels;
        self.dtypes = dtypes;
        self.batches += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Converted<'a>> {
        if self.batches == 0 {
            return Err(invalid("supply calibration batches"));
        }
        self.net.check()?;
        for ((name, scale), dtype) in self.net.scales.iter().zip(self.dtypes) {
            let stored = storage_scalar(*scale, dtype);
            if !stored.is_finite() || stored <= 0. || !scale.recip().is_finite() {
                return Err(invalid(&format!(
                    "no usable positive calibration scale at {name}"
                )));
            }
        }
        if let Some(tables) = &mut self.net.channels {
            for table in tables {
                table.freeze()?;
            }
        }
        Ok(self.net)
    }

    pub fn finish_with(mut self, batches: &[Tensor]) -> Result<Converted<'a>> {
        for x in batches {
            self.observe(x)?;
        }
        self.finish()
    }
}
