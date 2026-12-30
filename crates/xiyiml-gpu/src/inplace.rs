//! Mutable tensor operations have an explicit per-handle alias policy.
use super::*;
use crate::cable::CableTensor;

/// How mutable arithmetic and activation methods affect other tensor handles.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum InplaceMode {
    /// Preserve previous values in other handles and recorded programs.
    #[default]
    Isolated,
    /// Write through to clones, contiguous views and recorded input bindings.
    Shared,
}

impl Gpu {
    /// Select the policy for tensors created through this handle. The existing
    /// queue, device and pipelines are reused. Other handles are unaffected.
    #[must_use]
    pub fn with_inplace_mode(&self, mode: InplaceMode) -> Self {
        Self(self.0.clone(), mode)
    }
    pub fn inplace_mode(&self) -> InplaceMode {
        self.1
    }
}

// Shared ReLU and fill write once to each element. Operate on storage words
// to preserve both signed zeros and NaN payloads across F32 and F64.
fn write_words<T: CableTensor>(x: &T, fill: Option<[u32; 2]>) -> Result<()> {
    let gpu = x.gpu();
    let program = gpu.cached_program(
        &gpu.0.inplace,
        ["write_words"],
        &[],
        include_str!("inplace.wgsl"),
    )?;
    let [lo, hi] = fill.unwrap_or_default();
    let config = [
        x.numel() as u32,
        1 + u32::from(T::DOUBLE),
        u32::from(fill.is_some()),
        lo,
        hi,
        0,
        0,
        0,
    ];
    gpu.record(|enc| {
        gpu.dispatch(
            enc,
            &program[0],
            &config,
            &[x.buffer()],
            grid_128(x.numel()),
        )
    })
}

/// Device-side SplitMix64 stream for functional randomized activations.
/// A captured command advances this stream on each replay.
#[derive(Debug)]
pub struct GpuRng {
    gpu: Gpu,
    stream: Buffer,
}

impl Gpu {
    /// Create a stream at an explicit seed, or resume from [GpuRng::state].
    pub fn rng(&self, seed: u64) -> GpuRng {
        GpuRng {
            gpu: self.clone(),
            stream: self.init(
                &[seed as u32, (seed >> 32) as u32],
                Usage::STORAGE | Usage::COPY_SRC,
            ),
        }
    }
}

impl GpuRng {
    pub(super) fn stream_for(
        &mut self,
        tensor: &impl crate::cable::CableTensor,
    ) -> Result<&Buffer> {
        tensor.check(&self.gpu)?;
        Ok(&self.stream)
    }

    /// Synchronize to read the current counter. This is the only host transfer
    /// needed to checkpoint the stream.
    pub fn state(&self) -> Result<u64> {
        self.gpu.readback(
            8,
            |enc, buf| enc.copy_buffer_to_buffer(&self.stream, 0, buf, 0, 8),
            |bytes| Ok(u64::from_le_bytes(bytes.try_into().map_err(backend)?)),
        )
    }
}

macro_rules! mutable_activations {
    ($tensor:ty,$real:ty) => {
        impl $tensor {
            /// Set the policy only on this handle. Subsequent views inherit it.
            pub fn set_inplace_mode(&mut self, mode: InplaceMode) {
                self.gpu.1 = mode;
            }
            pub fn inplace_mode(&self) -> InplaceMode {
                self.gpu.1
            }

            // Loss callbacks borrow values still needed for VJPs. Local
            // arithmetic on a cloned output must not write through the tape.
            pub(crate) fn isolated_view(&self) -> Self {
                let mut view = self.clone();
                view.set_inplace_mode(InplaceMode::Isolated);
                view
            }

            /// Copy into the existing device storage. Clones, reshaped views and
            /// captured commands observe this write in queue order. Contiguous
            /// floating tensors must have identical shape, precision and device.
            pub fn copy_(&mut self, source: &Self) -> Result<()> {
                self.mutable_float()?;
                source.mutable_float()?;
                source.check(&self.gpu)?;
                if source.shape() != self.shape() {
                    return Err(invalid("copy_ requires identical shapes"));
                }
                let src = source.buffer();
                let dst = self.buffer();
                if src == dst {
                    return Ok(());
                }
                if !src.usage().contains(Usage::COPY_SRC) || !dst.usage().contains(Usage::COPY_DST)
                {
                    return Err(invalid("device storage does not support this copy"));
                }
                let bytes = (self.numel() * std::mem::size_of::<$real>()) as u64;
                self.gpu.record(|enc| {
                    enc.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
                    Ok(())
                })
            }

            /// Apply handle operations, then write the result through all aliases.
            /// For example, `x.update_shared(|t| t.relu_())?`. Use a detached
            /// copy first if existing views or recorded inputs must stay unchanged.
            pub fn update_shared(
                &mut self,
                update: impl FnOnce(&mut Self) -> Result<()>,
            ) -> Result<()> {
                self.mutable_float()?;
                let mut next = self.isolated_view();
                update(&mut next)?;
                self.copy_(&next)
            }

            fn mutable_float(&self) -> Result<()> {
                if self.tokens.is_some() {
                    return Err(invalid("mutable activations require floating point values"));
                }
                Ok(())
            }

            fn update_value(&mut self, make: impl FnOnce(&Self) -> Result<Self>) -> Result<()> {
                self.mutable_float()?;
                let gpu = self.gpu.clone();
                gpu.segment(|| {
                    let result = make(self)?;
                    if result.shape() != self.shape() {
                        return Err(invalid("in-place operation cannot expand its destination"));
                    }
                    if self.inplace_mode() == InplaceMode::Shared {
                        self.copy_(&result)
                    } else {
                        *self = result;
                        Ok(())
                    }
                })
            }

            fn update_activation(&mut self, op: Activation<$real>) -> Result<()> {
                if self.inplace_mode() == InplaceMode::Shared {
                    self.mutable_float()?;
                    return self.shared_activation(op);
                }
                self.update_value(|t| t.activate(op))
            }

            /// Add a broadcastable tensor without expanding the destination.
            pub fn add_(&mut self, rhs: &Self) -> Result<()> {
                self.update_value(|x| x.add(rhs))
            }
            pub fn sub_(&mut self, rhs: &Self) -> Result<()> {
                self.update_value(|x| x.sub(rhs))
            }
            pub fn mul_(&mut self, rhs: &Self) -> Result<()> {
                self.update_value(|x| x.mul(rhs))
            }
            pub fn div_(&mut self, rhs: &Self) -> Result<()> {
                self.update_value(|x| x.div(rhs))
            }
            pub fn scale_(&mut self, scale: $real) -> Result<()> {
                self.update_value(|x| x.scale(scale))
            }
            pub fn zero_(&mut self) -> Result<()> {
                self.fill_(0.)
            }
            pub fn fill_(&mut self, value: $real) -> Result<()> {
                self.mutable_float()?;
                let bits = u64::from(value.to_bits());
                let words = Some([bits as u32, (bits >> 32) as u32]);
                if self.inplace_mode() == InplaceMode::Shared {
                    write_words(self, words)
                } else {
                    let next = <Self as CableTensor>::allocate(&self.gpu, self.shape())?;
                    write_words(&next, words)?;
                    *self = next;
                    Ok(())
                }
            }

            /// Replace this handle's values at or below the threshold.
            pub fn threshold_(&mut self, threshold: $real, value: $real) -> Result<()> {
                self.update_activation(Activation::Threshold { threshold, value })
            }

            /// In shared mode this runs a single read-write dispatch without a temporary.
            pub fn relu_(&mut self) -> Result<()> {
                self.mutable_float()?;
                if self.inplace_mode() == InplaceMode::Shared {
                    write_words(self, None)
                } else {
                    self.update_activation(Activation::Relu)
                }
            }

            /// Clamp this handle. Reversed bounds collapse to max.
            pub fn hardtanh_(&mut self, min: $real, max: $real) -> Result<()> {
                self.mutable_float()?;
                if !min.is_finite() || !max.is_finite() {
                    return Err(invalid("expected finite hardtanh bounds"));
                }
                if self.inplace_mode() == InplaceMode::Shared && min < max {
                    return self.shared_activation(Activation::Hardtanh { min, max });
                }
                self.update_value(|t| t.clamp_inplace_value(min.min(max), max))
            }

            /// Replace this handle with its ELU output.
            pub fn elu_(&mut self, alpha: $real) -> Result<()> {
                self.update_activation(Activation::Elu(alpha))
            }

            /// Replace this handle with its SELU output.
            pub fn selu_(&mut self) -> Result<()> {
                self.update_activation(Activation::Selu)
            }

            /// Replace this handle with its CELU output.
            pub fn celu_(&mut self, alpha: $real) -> Result<()> {
                self.update_activation(Activation::Celu(alpha))
            }

            /// Replace this handle with its leaky ReLU output.
            pub fn leaky_relu_(&mut self, negative_slope: $real) -> Result<()> {
                self.update_activation(Activation::LeakyRelu(negative_slope))
            }

            /// Replace this handle with its randomized leaky ReLU output. Training uses
            /// the supplied stream. Evaluation uses the mean slope without any draws.
            pub fn rrelu_(
                &mut self,
                lower: $real,
                upper: $real,
                training: bool,
                rng: &mut GpuRng,
            ) -> Result<()> {
                self.mutable_float()?;
                let stream = rng.stream_for(self)?;
                if !lower.is_finite() || !upper.is_finite() || lower > upper {
                    return Err(invalid("RReLU requires finite ordered bounds"));
                }
                if !training {
                    return self.leaky_relu_(lower * 0.5 + upper * 0.5);
                }
                if !(upper - lower).is_finite() {
                    return Err(invalid("RReLU span is too large"));
                }
                self.update_value(|t| t.draw_rrelu(lower, upper, stream))
            }
        }
    };
}
mutable_activations!(GpuTensor, f32);
mutable_activations!(GpuTensor64, f64);

impl GpuTensor64 {
    fn clamp_inplace_value(&self, min: f64, max: f64) -> Result<Self> {
        self.clamp(min, max)
    }
    fn draw_rrelu(&self, lower: f64, upper: f64, stream: &Buffer) -> Result<Self> {
        self.sample_rrelu64(lower, upper, stream)
    }
}
impl GpuTensor {
    fn clamp_inplace_value(&self, min: f32, max: f32) -> Result<Self> {
        self.map(6, min, max, None)
    }
    fn draw_rrelu(&self, lower: f32, upper: f32, stream: &Buffer) -> Result<Self> {
        Ok(self.sample_rrelu(lower, upper - lower, stream)?.0)
    }
    // Share the same draw order and count/scan kernels with accelerated RReLU layers.
    pub(super) fn sample_rrelu(
        &self,
        lower: f32,
        span: f32,
        stream: &Buffer,
    ) -> Result<(Self, Self)> {
        let gpu = &self.gpu;
        let n = self.numel() as u32;
        let groups = n.div_ceil(256);
        let grid = [groups.min(65535), groups.div_ceil(65535)];
        let offsets = gpu.allocate(&[groups as usize + 2])?;
        let slopes = gpu.allocate(self.shape())?;
        let y = gpu.allocate(self.shape())?;
        let options = gpu.init(
            &[n, groups, lower.to_bits(), span.to_bits()],
            Usage::UNIFORM,
        );
        let kernels = &gpu.0.rrelu;
        let ops = [
            gpu.bind(
                &kernels[0],
                &options,
                &[&offsets.buffer, &slopes.buffer, &self.buffer],
                grid,
            )?,
            gpu.bind(&kernels[1], &options, &[&offsets.buffer, stream], [1, 1])?,
            gpu.bind(
                &kernels[2],
                &options,
                &[&offsets.buffer, &slopes.buffer, &self.buffer, &y.buffer],
                grid,
            )?,
        ];
        gpu.record(|enc| {
            enc.compute(&ops);
            Ok((y, slopes))
        })
    }
}
