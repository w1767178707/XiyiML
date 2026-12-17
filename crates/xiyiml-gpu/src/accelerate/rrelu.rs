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
        let seed = layer.rng_states()[0].1.state;
        let stream = gpu.init(
            &[seed as u32, (seed >> 32) as u32],
            Usage::STORAGE | Usage::COPY_SRC,
        );
        Ok(Self {
            layer,
            stream,
            capture: false,
            slopes: RefCell::default(),
        })
    }

    pub(super) fn sync_rng(&self, gpu: &Gpu) -> Result<()> {
        if self.layer.is_training() {
            let mut state = self.layer.rng_states();
            state[0].1.state = gpu.readback(
                8,
                |enc, buf| enc.copy_buffer_to_buffer(&self.stream, 0, buf, 0, 8),
                |bytes| Ok(u64::from_le_bytes(bytes.try_into().unwrap())),
            )?;
            self.layer.load_rng_states(&state)?;
        }
        Ok(())
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let (lower, upper) = self.layer.bounds();
        if !self.layer.is_training() {
            return x.activate(Activation::LeakyRelu(((lower + upper) * 0.5) as f32));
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
            if self.capture {
                self.slopes.replace(Some(slopes));
            }
            Ok(y)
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
