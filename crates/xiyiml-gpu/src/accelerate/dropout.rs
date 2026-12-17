use super::*;
use std::cell::RefCell;
use xiyiml::snn::layer::Dropout as TemporalDropout;

#[derive(Debug, Clone)]
pub(super) struct Dropout<'a> {
    source: &'a dyn Module,
    probability: f64,
    channel: bool,
    alpha: bool,
    stream: Buffer,
    saved: RefCell<Option<Buffer>>,
}

impl<'a> Dropout<'a> {
    pub(super) fn lower(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<Self>> {
        let (source, probability, channel, alpha): (&dyn Module, _, _, _) =
            if let Some(d) = any.downcast_ref::<nn::Dropout>() {
                (d, d.probability(), false, false)
            } else if let Some(d) = any.downcast_ref::<nn::ChannelDropout>() {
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
        let seed = source.rng_states()[0].1.state;
        let stream = gpu.init(
            &[seed as u32, (seed >> 32) as u32],
            Usage::STORAGE | Usage::COPY_SRC,
        );
        Ok(Some(Self {
            source,
            probability,
            channel,
            alpha,
            stream,
            saved: RefCell::default(),
        }))
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        if !self.source.is_training() || self.probability == 0. || self.probability == 1. {
            return Ok(());
        }
        let mut state = self.source.rng_states();
        state[0].1.state = gpu.readback(
            8,
            |enc, buf| enc.copy_buffer_to_buffer(&self.stream, 0, buf, 0, 8),
            |bytes| Ok(u64::from_le_bytes(bytes.try_into().unwrap())),
        )?;
        self.source.load_rng_states(&state)
    }

    pub(super) fn run(&self, x: &GpuTensor, reverse: bool) -> Result<GpuTensor> {
        let mut frame = x.shape.clone();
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
            (x.numel(), 1)
        };
        let spatial = if self.channel {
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
        let prob = self.probability;
        if !self.source.is_training() || prob == 0. {
            return Ok(x.clone());
        }
        if prob == 1. {
            return x.scale(0.);
        }

        let gpu = &x.gpu;
        let keep = 1. - prob;
        let cutoff = (keep * (1u64 << 53) as f64).ceil() as u64;
        let alpha = if self.alpha { -1.7580993408473766 } else { 0. };
        let scale = if self.alpha {
            1. / (keep * (1. + prob * alpha * alpha)).sqrt()
        } else {
            keep.recip()
        };
        let bias = -scale * alpha * prob;
        let params = [
            (x.numel() / extent / spatial) as u32,
            stride as u32,
            extent as u32,
            spatial as u32,
            if keep == 1. {
                u32::MAX
            } else {
                (cutoff & 0x1f_ffff) as u32
            },
            (cutoff >> 21).min(u32::MAX as u64) as u32,
            (scale as f32).to_bits(),
            (alpha as f32).to_bits(),
            (bias as f32).to_bits(),
            reverse as u32,
        ];
        let output = gpu.allocate(x.shape())?;
        let groups = (x.numel() as u32).div_ceil(256);
        gpu.record(|enc| {
            let seed = if reverse {
                self.saved
                    .take()
                    .ok_or_else(|| invalid("dropout forward missing"))?
            } else {
                let seed = (*gpu.allocate(&[2])?.buffer).clone();
                gpu.dispatch(
                    enc,
                    &gpu.0.dropout[0],
                    &params,
                    &[&seed, &self.stream],
                    [1, 1],
                )?;
                self.saved.replace(Some(seed.clone()));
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
