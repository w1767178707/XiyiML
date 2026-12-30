use super::*;
use std::cell::RefCell;

#[derive(Clone, Debug)]
pub(super) struct RRelu<'a> {
    layer: &'a nn::RRelu,
    training: bool,
    stream: Buffer,
    pub(super) capture: bool,
    slopes: RefCell<Option<GpuTensor>>,
}

impl<'a> RRelu<'a> {
    pub(super) fn new(gpu: &Gpu, layer: &'a nn::RRelu) -> Result<Self> {
        if !(layer.bounds().1 as f32).is_finite() {
            return Err(invalid("RReLU bounds outside F32 range"));
        }
        Ok(Self {
            layer,
            training: layer.is_training(),
            stream: gpu.rng_stream(layer)?,
            capture: false,
            slopes: RefCell::default(),
        })
    }

    pub(super) fn set_training(&mut self, training: bool) {
        self.training = training;
        self.slopes.get_mut().take();
    }

    pub(super) fn checkpoint_stream(&self) -> (&Buffer, String) {
        let (lo, hi) = self.layer.bounds();
        (&self.stream, format!("rrelu/{lo}/{hi}/{}", self.training))
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        gpu.sync_rng_stream(self.layer, &self.stream)
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let (lower, upper) = self.layer.bounds();
        if !self.training {
            return x.activate(Activation::LeakyRelu(((lower + upper) * 0.5) as f32));
        }
        let (output, slopes) = self.sampled(x)?;
        if self.capture {
            self.slopes.replace(Some(slopes));
        }
        Ok(output)
    }

    /// Return the actual sampled slopes, including slopes at exactly zero.
    pub(super) fn sampled(&self, x: &GpuTensor) -> Result<(GpuTensor, GpuTensor)> {
        let (lower, upper) = self.layer.bounds();
        if !self.training {
            let act = Activation::LeakyRelu(((lower + upper) * 0.5) as f32);
            return Ok((x.activate(act)?, x.activation_vjp(act, &x.affine(0., 1.)?)?));
        }
        x.sample_rrelu(lower as f32, (upper - lower) as f32, &self.stream)
    }

    pub(super) fn retained_slope(&self, x: &GpuTensor) -> Result<GpuTensor> {
        if self.training {
            self.slopes
                .borrow()
                .clone()
                .ok_or_else(|| invalid("RReLU forward missing"))
        } else {
            self.backward(x, &x.affine(0., 1.)?)
        }
    }

    pub(super) fn backward(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<GpuTensor> {
        let (lower, upper) = self.layer.bounds();
        if !self.training {
            return x.activation_vjp(Activation::LeakyRelu(((lower + upper) * 0.5) as f32), grad);
        }
        grad.mul(
            &self
                .slopes
                .take()
                .ok_or_else(|| invalid("RReLU forward missing"))?,
        )
    }
}
