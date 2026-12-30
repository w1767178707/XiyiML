//! Optional per-phase rounding and post-reset voltage traces for the GPU scan.
use super::*;

/// Independent rounding policy for time-major spiking neurons.
///
/// Each field accepts F32 (the default), F16 or BF16. Portable WGSL evaluates
/// in F32 and rounds at scan boundaries. This does not require native F16
/// arithmetic. Parameters and their reductions always retain F32 precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpikePrecision {
    /// Voltage saved after reset and restored across steps, including the initial state.
    pub storage: DType,
    /// Current, incoming voltage, pre-threshold charge and reset result.
    pub forward: DType,
    /// Spike and voltage seeds, local slope, charge adjoint, input and recurrent gradients.
    pub backward: DType,
}

impl Default for SpikePrecision {
    fn default() -> Self {
        Self {
            storage: DType::F32,
            forward: DType::F32,
            backward: DType::F32,
        }
    }
}

impl SpikePrecision {
    fn flags(self) -> Result<u32> {
        let code = |dtype| -> Result<u32> {
            match dtype {
                DType::F32 => Ok(0),
                DType::F16 => Ok(1),
                DType::BF16 => Ok(2),
                _ => Err(invalid("spiking precision requires F32, F16 or BF16")),
            }
        };
        Ok(code(self.storage)? | (code(self.forward)? << 2) | (code(self.backward)? << 4))
    }
}

impl GpuNeuron {
    /// Configure all forward, packed and gradient scans of this neuron.
    /// Ordinary tensors are F32 carriers. To retain compact trajectory storage
    /// use [Self::multi_step_trace16].
    pub fn with_precision(mut self, precision: SpikePrecision) -> Result<Self> {
        self.params[21] = precision.flags()?;
        self.precision = precision;
        Ok(self)
    }

    pub fn precision(&self) -> SpikePrecision {
        self.precision
    }

    pub(super) fn precision_kernels(&self) -> Result<&[ComputePipeline; 8]> {
        self.gpu.precise_scan_program()
    }
}

impl Gpu {
    pub(crate) fn precise_scan_program(&self) -> Result<&[ComputePipeline; 8]> {
        self.cached_program(
            &self.0.precise_spikes,
            [
                "spikes",
                "bptt",
                "packed",
                "trace_pair",
                "fused_linear",
                "pack_state8",
                "unpack_state8",
                "fused_weight_grad",
            ],
            &[("flexible_scan", 1.)],
            SCAN,
        )
    }
}

impl GpuNeuron {
    pub(crate) fn project_fused(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        save_charge: bool,
    ) -> Result<(GpuTensor, GpuTensor)> {
        let gpu = &self.gpu;
        gpu.check(weight)?;
        if let Some(b) = bias {
            gpu.check(b)?;
        }
        let (mut params, frame) = self.scan_params(input, initial, None)?;
        let [channels, outputs] = weight.matrix()?;
        if frame.last() != Some(&channels) || bias.is_some_and(|v| v.shape() != [outputs]) {
            return Err(invalid(
                "fused spike projection requires [time,...,input features]",
            ));
        }
        // The projection forward pass has no surrogate or derivative seeds.
        params[8] = save_charge as u32;
        params[9] = channels as u32;
        params[11] = outputs as u32;
        params[12] = bias.is_some() as u32;
        let mut shape = input.shape().to_vec();
        *shape.last_mut().unwrap() = outputs;
        let y = gpu.allocate(&shape)?;
        let v = gpu.allocate(if save_charge { input.shape() } else { &frame })?;
        let groups = params[1] / params[9];
        let op = self.prepare(
            &self.precision_kernels()?[4],
            &params,
            &[
                &input.buffer,
                initial.map_or(&gpu.0.dummy, |v| &v.buffer),
                &y.buffer,
                &v.buffer,
                &weight.buffer,
                bias.map_or(&gpu.0.dummy, |v| &v.buffer),
            ],
            [groups.min(65535), groups.div_ceil(65535)],
        )?;
        gpu.record(|enc| {
            op.encode(enc);
            Ok((y, v))
        })
    }

    /// Read-only use of the exact pre-reset charges before BPTT reuses their storage.
    pub(crate) fn projection_gradients(
        &self,
        charge: &GpuTensor,
        dy: &GpuTensor,
        bias: bool,
    ) -> Result<(GpuTensor, Option<GpuTensor>)> {
        let gpu = &self.gpu;
        let (mut params, _) = self.scan_params(charge, None, None)?;
        let channels = *charge.shape().last().unwrap();
        let outputs = *dy.shape().last().unwrap();
        params[9] = channels as u32;
        params[11] = outputs as u32;
        params[12] = bias as u32;
        let groups = (channels.div_ceil(16) * outputs.div_ceil(8)) as u32;
        let dw = gpu.allocate(&[outputs, channels])?;
        let db = bias.then(|| gpu.allocate(&[outputs])).transpose()?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &self.precision_kernels()?[7],
                &params,
                &[
                    &charge.buffer,
                    &dy.buffer,
                    &dw.buffer,
                    db.as_ref().map_or(&gpu.0.dummy, |b| &b.buffer),
                ],
                [groups.min(65535), groups.div_ceil(65535)],
            )?;
            Ok((dw, db))
        })
    }

    /// Return spikes and every post-reset voltage. Both outputs match
    /// the time-major input shape. The last voltage is the next chunk's seed.
    pub fn multi_step_trace(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor)> {
        self.scan(input, initial, Output::Trace)
    }

    /// Return F32 spikes and a physically packed F16/BF16 voltage trajectory.
    /// Pairs of neighboring neurons write one word per step directly. For
    /// odd-width frames, pack the dense trace in a second GPU dispatch.
    pub fn multi_step_trace16(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
    ) -> Result<(GpuTensor, GpuTensor16)> {
        let dtype = self.precision.storage;
        if dtype == DType::F32 {
            return Err(invalid(
                "compact voltage traces require F16 or BF16 storage",
            ));
        }
        let (mut params, _) = self.scan_params(input, initial, None)?;
        if !params[1].is_multiple_of(2) {
            return self.gpu.segment(|| {
                let (spikes, voltage) = self.multi_step_trace(input, initial)?;
                Ok((spikes, voltage.pack16(dtype)?))
            });
        }
        params[22] = 1;
        self.paired_scan(input, initial.map(|v| &*v.buffer), &params, input.shape())
    }

    /// Carry a compact F16/BF16 voltage state between chunks. The initial
    /// and final states have the shape of a single frame. The device reads
    /// and writes packed words directly, including the odd-channel tail.
    pub fn multi_step_with_state16(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor16>,
    ) -> Result<(GpuTensor, GpuTensor16)> {
        let dtype = self.precision.storage;
        if dtype == DType::F32 {
            return Err(invalid(
                "compact voltage states require F16 or BF16 storage",
            ));
        }
        let (mut params, frame) = self.scan_params(input, None, None)?;
        if let Some(v) = initial {
            v.check(&self.gpu, dtype)?;
            if v.shape() != frame {
                return Err(Error::InvalidShape(
                    "initial state must match one frame".into(),
                ));
            }
            params[7] = 2; // packed initial state
        }
        self.paired_scan(input, initial.map(|v| &v.buffer), &params, &frame)
    }

    fn paired_scan(
        &self,
        input: &GpuTensor,
        initial: Option<&Buffer>,
        params: &Params,
        shape: &[usize],
    ) -> Result<(GpuTensor, GpuTensor16)> {
        let spikes = self.gpu.allocate(input.shape())?;
        let voltage = GpuTensor16::allocate(&self.gpu, shape, self.precision.storage)?;
        let groups = params[1].div_ceil(2 * 128);
        let op = self.prepare(
            &self.precision_kernels()?[3],
            params,
            &[
                &input.buffer,
                initial.unwrap_or(&self.gpu.0.dummy),
                &spikes.buffer,
                &voltage.buffer,
            ],
            [groups.min(65535), groups.div_ceil(65535)],
        )?;
        self.gpu.record(|enc| {
            op.encode(enc);
            Ok((spikes, voltage))
        })
    }

    /// Joint VJP for spikes and post-reset voltage at every step. Both seeds
    /// must have the input shape. Include a terminal objective in the last
    /// frame of `grad_voltage`. Rounding uses straight-through derivatives.
    /// The returned `voltage` contains the entire trajectory.
    pub fn trajectory_vjp(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuTensor>,
        grad_spikes: &GpuTensor,
        grad_voltage: &GpuTensor,
    ) -> Result<SpikeVjp> {
        self.backward(
            input,
            initial,
            grad_spikes,
            Some(grad_voltage),
            Reverse::Standalone(Output::Trace),
        )
    }
}
