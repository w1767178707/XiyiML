use super::*;
use std::cell::RefCell;

#[derive(Clone, Debug)]
pub(super) struct RRelu<'a> {
    layer: &'a nn::RRelu,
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
            stream: gpu.rng_stream(layer)?,
            capture: false,
            slopes: RefCell::default(),
        })
    }

    pub(super) fn checkpoint_stream(&self) -> (&Buffer, String) {
        let (lo, hi) = self.layer.bounds();
        (
            &self.stream,
            format!("rrelu/{lo}/{hi}/{}", self.layer.is_training()),
        )
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        if self.layer.is_training() {
            gpu.sync_rng_stream(self.layer, &self.stream)?;
        }
        Ok(())
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let (lower, upper) = self.layer.bounds();
        if !self.layer.is_training() {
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
        if !self.layer.is_training() {
            let act = Activation::LeakyRelu(((lower + upper) * 0.5) as f32);
            return Ok((x.activate(act)?, x.activation_vjp(act, &x.affine(0., 1.)?)?));
        }
        let gpu = &x.gpu;
        let n = x.numel() as u32;
        let groups = n.div_ceil(256);
        let grid = [groups.min(65535), groups.div_ceil(65535)];
        let offsets = gpu.allocate(&[groups as usize + 2])?;
        let slopes = gpu.allocate(x.shape())?;
        let y = gpu.allocate(x.shape())?;
        let options = gpu.init(
            &[
                n,
                groups,
                (lower as f32).to_bits(),
                ((upper - lower) as f32).to_bits(),
            ],
            Usage::UNIFORM,
        );
        let kernels = &gpu.0.rrelu;
        let ops = [
            gpu.bind(
                &kernels[0],
                &options,
                &[&offsets.buffer, &slopes.buffer, &x.buffer],
                grid,
            )?,
            gpu.bind(
                &kernels[1],
                &options,
                &[&offsets.buffer, &self.stream],
                [1, 1],
            )?,
            gpu.bind(
                &kernels[2],
                &options,
                &[&offsets.buffer, &slopes.buffer, &x.buffer, &y.buffer],
                grid,
            )?,
        ];
        gpu.record(|enc| {
            enc.compute(&ops);
            Ok((y, slopes))
        })
    }

    pub(super) fn backward(&self, x: &GpuTensor, grad: &GpuTensor) -> Result<GpuTensor> {
        let (lower, upper) = self.layer.bounds();
        if !self.layer.is_training() {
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
