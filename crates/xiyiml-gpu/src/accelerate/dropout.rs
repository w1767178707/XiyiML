use super::*;
use std::cell::RefCell;
use xiyiml::snn::layer::Dropout as TemporalDropout;

// Numeric values are shared with dropout.wgsl.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
enum Mode {
    Forward,
    Backward,
    Slope,
}

#[derive(Debug, Clone)]
pub(crate) struct Dropout<'a> {
    source: &'a dyn Module,
    training: bool,
    probability: f64,
    channel: bool,
    mask_axes: Option<fn(usize) -> Result<usize>>,
    alpha: bool,
    pub(crate) stream: Buffer,
    saved: RefCell<Option<Buffer>>,
}

impl<'a> Dropout<'a> {
    pub(super) fn set_training(&mut self, training: bool) {
        self.training = training;
        self.saved.get_mut().take();
    }

    pub(crate) fn belongs_to(&self, source: &dyn Module) -> bool {
        std::ptr::addr_eq(self.source, source)
    }

    pub(crate) fn dense(gpu: &Gpu, source: &'a dyn Module, probability: f64) -> Result<Self> {
        Ok(Self {
            source,
            probability,
            channel: false,
            mask_axes: None,
            alpha: false,
            training: source.is_training(),
            stream: gpu.rng_stream(source)?,
            saved: RefCell::default(),
        })
    }
    pub(crate) fn lower(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<Self>> {
        let mut mask_axes: Option<fn(usize) -> Result<usize>> = None;
        let (source, probability, channel, alpha): (&dyn Module, _, _, _) =
            if let Some(d) = any.downcast_ref::<nn::Dropout>() {
                (d, d.probability(), false, false)
            } else if let Some(d) = any.downcast_ref::<nn::ChannelDropout>() {
                (d, d.probability(), true, false)
            } else if let Some(d) = any.downcast_ref::<nn::Dropout1d>() {
                mask_axes = Some(nn::Dropout1d::mask_axes);
                (d, d.probability(), true, false)
            } else if let Some(d) = any.downcast_ref::<nn::Dropout2d>() {
                mask_axes = Some(nn::Dropout2d::mask_axes);
                (d, d.probability(), true, false)
            } else if let Some(d) = any.downcast_ref::<nn::Dropout3d>() {
                mask_axes = Some(nn::Dropout3d::mask_axes);
                (d, d.probability(), true, false)
            } else if let Some(d) = any.downcast_ref::<nn::AlphaDropout>() {
                (d, d.probability(), false, true)
            } else if let Some(d) = any.downcast_ref::<nn::FeatureAlphaDropout>() {
                (d, d.probability(), true, true)
            } else if let Some(d) = any.downcast_ref::<TemporalDropout>() {
                if d.step_mode() == Some(StepMode::Single) {
                    return Err(invalid(
                        "streaming dropout requires explicit temporal memory",
                    ));
                }
                (d, d.probability(), d.is_channelwise(), false)
            } else {
                return Ok(None);
            };
        Ok(Some(Self {
            source,
            probability,
            channel,
            mask_axes,
            alpha,
            training: source.is_training(),
            stream: gpu.rng_stream(source)?,
            saved: RefCell::default(),
        }))
    }

    pub(crate) fn checkpoint_stream(&self) -> (&Buffer, String) {
        (
            &self.stream,
            format!(
                "dropout/{}/{}/{}/{:?}/{}",
                self.probability,
                self.channel,
                self.alpha,
                self.source.step_mode(),
                self.training
            ),
        )
    }

    pub(crate) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        if self.probability == 0. || self.probability == 1. {
            return Ok(());
        }
        gpu.sync_rng_stream(self.source, &self.stream)
    }

    pub(super) fn run(&self, x: &GpuTensor, reverse: bool) -> Result<GpuTensor> {
        self.apply(
            x,
            if reverse {
                Mode::Backward
            } else {
                Mode::Forward
            },
        )
    }

    // Reuse the draw from the primal. The derivative of alpha dropout
    // excludes its additive shift, even at zero inputs.
    pub(super) fn sampled(&self, x: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let local = self.clone();
        Ok((local.run(x, false)?, local.apply(x, Mode::Slope)?))
    }

    /// Reconstruct the derivative from a tape's seed, without consuming it
    /// or advancing the shared random stream.
    pub(super) fn retained_slope(&self, x: &GpuTensor) -> Result<GpuTensor> {
        self.clone().apply(x, Mode::Slope)
    }

    pub(crate) fn distribution(&self, shape: &[usize], n: usize) -> Result<Option<Distribution>> {
        let mut frame = shape.to_vec();
        let (stride, extent) = if let Some(mode) = self.source.step_mode() {
            if frame.len() < 2 {
                return Err(Error::InvalidShape(
                    "temporal dropout needs batch and time axes".into(),
                ));
            }
            let axis = match mode {
                StepMode::TimeMajor => 0,
                StepMode::BatchFirst => 1,
                StepMode::TimeLast => frame.len() - 1,
                StepMode::Single => {
                    return Err(invalid(
                        "streaming dropout requires explicit temporal memory",
                    ));
                }
            };
            let extent = frame.remove(axis);
            (frame[axis..].iter().product::<usize>(), extent)
        } else {
            (n, 1)
        };
        let spatial = if let Some(axes) = self.mask_axes {
            frame[axes(frame.len())?..].iter().product::<usize>()
        } else if self.channel {
            let min = if self.alpha || self.source.step_mode().is_some() {
                2
            } else {
                3
            };
            if frame.len() < min {
                return Err(Error::InvalidShape("missing channel dropout axes".into()));
            }
            frame[2..].iter().product::<usize>()
        } else {
            1
        };
        if !self.training || self.probability == 0. {
            return Ok(None);
        }
        Ok(Some(Distribution::new(
            self.probability,
            self.alpha,
            n,
            stride,
            extent,
            spatial,
        )))
    }

    fn apply(&self, x: &GpuTensor, mode: Mode) -> Result<GpuTensor> {
        let Some(distribution) = self.distribution(x.shape(), x.numel())? else {
            return if mode == Mode::Slope {
                x.affine(0., 1.)
            } else {
                Ok(x.clone())
            };
        };
        distribution.apply(x, mode, &self.stream, &mut self.saved.borrow_mut())
    }
}

impl Distribution {
    fn new(
        prob: f64,
        is_alpha: bool,
        n: usize,
        stride: usize,
        extent: usize,
        spatial: usize,
    ) -> Self {
        if prob == 1. {
            return Self {
                params: [0; 6],
                scale: 0.,
                alpha: 0.,
                bias: 0.,
            };
        }
        let keep = 1. - prob;
        let cutoff = (keep * (1u64 << 53) as f64).ceil() as u64;
        let alpha = if is_alpha { -1.7580993408473766 } else { 0. };
        let scale = if is_alpha {
            1. / (keep * (1. + prob * alpha * alpha)).sqrt()
        } else {
            keep.recip()
        };
        let bias = -scale * alpha * prob;
        let params = [
            (n / extent / spatial) as u32,
            stride as u32,
            extent as u32,
            spatial as u32,
            if keep == 1. {
                u32::MAX
            } else {
                (cutoff & 0x1f_ffff) as u32
            },
            (cutoff >> 21).min(u32::MAX as u64) as u32,
        ];
        Self {
            params,
            scale,
            alpha,
            bias,
        }
    }

    /// The dense CPU recurrence draws masks in batch-major order, even for
    /// sequence-first inputs. Packed sequences already have the correct order.
    pub(crate) fn recurrent(
        probability: f64,
        n: usize,
        width: usize,
        time_major_batch: Option<usize>,
    ) -> Self {
        let mut dist = Self::new(probability, false, n, n, 1, 1);
        if let Some(batch) = time_major_batch {
            dist.params[1..4].copy_from_slice(&[width as u32, batch as u32, 0]);
        }
        dist
    }

    pub(crate) fn interlayer(
        x: &GpuTensor,
        probability: f64,
        time_major_batch: Option<usize>,
        stream: &Buffer,
        seed: &mut Option<Buffer>,
        reverse: bool,
    ) -> Result<GpuTensor> {
        let dist = Self::recurrent(probability, x.numel(), x.shape()[1], time_major_batch);
        let mode = if reverse {
            Mode::Backward
        } else {
            Mode::Forward
        };
        dist.apply(x, mode, stream, seed)
    }

    fn apply(
        self,
        x: &GpuTensor,
        mode: Mode,
        stream: &Buffer,
        saved: &mut Option<Buffer>,
    ) -> Result<GpuTensor> {
        let Distribution {
            params: header,
            scale,
            alpha,
            bias,
        } = self;
        if scale == 0. {
            return x.scale(0.);
        }
        let gpu = &x.gpu;
        let mut params = [0; 10];
        params[..6].copy_from_slice(&header);
        params[6..].copy_from_slice(&[
            (scale as f32).to_bits(),
            (alpha as f32).to_bits(),
            (bias as f32).to_bits(),
            mode as u32,
        ]);
        let output = gpu.allocate(x.shape())?;
        let groups = (x.numel() as u32).div_ceil(256);
        gpu.record(|enc| {
            let seed = if mode != Mode::Forward {
                saved
                    .take()
                    .ok_or_else(|| invalid("dropout forward missing"))?
            } else {
                let seed = (*gpu.allocate(&[2])?.buffer).clone();
                gpu.dispatch(enc, &gpu.0.dropout[0], &params, &[&seed, stream], [1, 1])?;
                saved.replace(seed.clone());
                seed
            };
            gpu.dispatch(
                enc,
                &gpu.0.dropout[1],
                &params,
                &[&seed, &x.buffer, &output.buffer],
                [groups.min(65535), groups.div_ceil(65535)],
            )?;
            Ok(output)
        })
    }
}

pub(crate) struct Distribution {
    pub params: [u32; 6],
    pub scale: f64,
    pub alpha: f64,
    pub bias: f64,
}
